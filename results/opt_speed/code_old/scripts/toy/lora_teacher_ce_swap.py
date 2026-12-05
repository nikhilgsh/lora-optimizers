"""Conditioner swap (calibration check d) in the cross-entropy LoRA toy (scripts/toy/lora_teacher_ce.py).

Conditioner construction ported verbatim from scripts/toy/lora_teacher_swap.py (itself a port of
scripts/diag/conditioner_swap.py), with per-module shapes. State: DiMuon trained at batch 16, lr --lr, for --frac of its
run. ḡ = gradient of the held-out KL (n_eval examples, teacher probabilities); Gram = Gauss-Newton of the held-out CE
via a JVP of the logits through all four LoRA factors, ⟨dz, (diag p - p pᵀ) dz'⟩ averaged over --n_gn held-out examples.

    python scripts/toy/lora_teacher_ce_swap.py --out results/lora_teacher_ce/swap.json --lr 1e-2 [toy knobs]
"""
import argparse
import json
import math

import numpy as np
import torch
import torch.nn as nn

from lora_playground.cond_decomp import _damped_pow
from lora_playground.optim import _polar_express as polora_polar
from lora_playground.third_party.dimuon import _conditioner, _polar_express as dimuon_polar
from lora_playground.train import build_optimizer_from_args, build_scheduler, make_parser

import lora_teacher as lt
import lora_teacher_ce as ce


def maxrel(x):
    return x / x.max().clamp_min(1e-30) + 1e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--kl_iters", type=int, default=3)
    ap.add_argument("--n_gn", type=int, default=2048)
    ce.add_args(ap)
    a = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    pb = ce.make_problem(a, dev)
    net = ce.Net(a.d_in, a.d_h, a.V, a.r, 0).to(dev)
    T = a.N // 16
    args = make_parser().parse_args(lt.opt_argv("dimuon", a.k, a.oversample, 100) + [
        "--lr", repr(a.lr), "--max_steps", str(T), "--lr_scheduler_type", "linear", "--warmup_steps", "0",
        "--lora_r", str(a.r), "--lora_alpha", str(a.r), "--no-log_basic_diagnostics"])
    opt, _ = build_optimizer_from_args(args, net, args.optimizer, None, None)
    sched = build_scheduler(args, opt)
    g = torch.Generator(device=dev).manual_seed(7)
    mods = [net.m1, net.m2]

    def batch_loss(B):
        x, p = ce.sample(pb, a, B, g, dev)
        y = torch.multinomial(p, 1, generator=g).squeeze(1)
        return nn.functional.cross_entropy(net.logits(x, pb), y)

    for _ in range(int(a.frac * T)):
        opt.zero_grad(set_to_none=True)
        batch_loss(16).backward()
        opt.step()
        sched.step()
    nm = 2
    s = mods[0].scale
    A0 = [m.lora_A["default"].weight.detach().clone() for m in mods]
    B0 = [m.lora_B["default"].weight.detach().clone() for m in mods]
    opt.zero_grad(set_to_none=True)
    xe, pe = pb["x_eval"], pb["p_eval"]
    (-(pe * torch.log_softmax(net.logits(xe, pb), -1)).sum(-1).mean()).backward()
    gbar = [(m.lora_A["default"].weight.grad.detach().clone(), m.lora_B["default"].weight.grad.detach().clone())
            for m in mods]

    def draw(B):
        opt.zero_grad(set_to_none=True)
        batch_loss(B).backward()
        return [(m.lora_A["default"].weight.grad.detach().clone(), m.lora_B["default"].weight.grad.detach().clone())
                for m in mods]

    builds = {b: [[draw(b) for _ in range(8)] for _ in range(a.reps)] for b in (16, 128)}
    apply_ = [draw(128) for _ in range(8)]
    r = a.r
    xg = xe[:a.n_gn]
    with torch.no_grad():
        pg = torch.softmax(net.logits(xg, pb), -1)

    def logits_of(A1, B1, A2, B2):
        h = xg @ (pb["W1"] + s * B1 @ A1).T
        return h @ (pb["W2"] + s * B2 @ A2).T + pb["b"][None, :]

    prim = (A0[0], B0[0], A0[1], B0[1])

    def gram(dirs):
        dz = []
        for D in dirs:
            tang = (D[0][0], D[0][1], D[1][0], D[1][1])
            _, d = torch.func.jvp(logits_of, prim, tang)
            dz.append(d - (pg * d).sum(-1, keepdim=True))
        Kn = len(dz)
        H = np.zeros((Kn, Kn))
        for j in range(Kn):
            for l in range(Kn):
                H[j, l] = (dz[j] * pg * dz[l]).sum(-1).mean().item()
        return H

    def kl_fit(draws, mu):
        pv = [torch.ones(B0[i].shape[0], device=dev) for i in range(nm)]
        qv = [torch.ones(A0[i].shape[1], device=dev) for i in range(nm)]
        for _ in range(a.kl_iters):
            for i in range(nm):
                CBi = _damped_pow((B0[i].T * maxrel(pv[i])) @ B0[i], -1.0)
                CAi = _damped_pow((A0[i] * maxrel(qv[i])) @ A0[i].T, -1.0)
                q_, p_ = torch.zeros_like(qv[i]), torch.zeros_like(pv[i])
                for d in draws:
                    X = d[i][0] - (mu[i][0] if mu else 0)
                    Y = d[i][1] - (mu[i][1] if mu else 0)
                    q_ += ((CBi @ X) * X).sum(0)
                    p_ += ((Y @ CAi) * Y).sum(1)
                qv[i], pv[i] = q_ / (r * len(draws)), p_ / (r * len(draws))
        return pv, qv

    def lowrank_part(H):
        dg = H.diagonal().clamp_min(1e-30)
        sc = dg.rsqrt()
        lam, V = torch.linalg.eigh(sc[:, None] * H * sc[None, :])
        lam = lam.clamp_min(1e-8)
        kk = min(a.k, lam.numel())
        cand = torch.argsort(lam, descending=True)[:min(kk + a.oversample, lam.numel())]
        idx = cand[torch.argsort(lam[cand] - 1 - lam[cand].log(), descending=True)[:kk]]
        return V[:, idx].contiguous(), lam[idx]

    def K_apply(left, right, X):           # left/right: ("diag", v) | ("dense", M) | ("lr", dis, U, kis)
        def side(op, Y, where):
            k = op[0]
            if k == "diag":
                return op[1][:, None] * Y if where == "L" else Y * op[1][None, :]
            if k == "dense":
                return op[1] @ Y if where == "L" else Y @ op[1]
            dis, U, kis = op[1:]
            if where == "R":
                Z = Y * dis[None, :]
                return Z + ((Z @ U) * kis[None, :]) @ U.T
            Z = dis[:, None] * Y
            return Z + U @ (kis[:, None] * (U.T @ Z))
        return side(left, side(right, X, "R"), "L")

    def KT_apply(left, right, Y):
        def side(op, Z, where):
            k = op[0]
            if k in ("diag", "dense"):
                return side_plain(op, Z, where)
            dis, U, kis = op[1:]
            if where == "R":
                W = Z + ((Z @ U) * kis[None, :]) @ U.T
                return W * dis[None, :]
            W = Z + U @ (kis[:, None] * (U.T @ Z))
            return dis[:, None] * W

        def side_plain(op, Z, where):
            if op[0] == "diag":
                return op[1][:, None] * Z if where == "L" else Z * op[1][None, :]
            return op[1].T @ Z if where == "L" else Z @ op[1].T
        return side(left, side(right, Y, "R"), "L")

    def build(geom, draws, centered):
        mu = [[sum(d[i][sd] for d in draws) / len(draws) for sd in (0, 1)] for i in range(nm)]
        maps = []
        if geom == "dimuon":
            f = math.sqrt(0.1 / 1.9)
            for i in range(nm):
                ms = [f * (draws[0][i][sd] - mu[i][sd]) + (0 if centered else mu[i][sd]) for sd in (0, 1)]
                MA, MB = ms
                maps.append(((("diag", _conditioner(MA[None], -1, 1e-4)[0]), ("diag", _conditioner(MA[None], -2, 1e-4)[0])),
                             (("diag", _conditioner(MB[None], -1, 1e-4)[0]), ("diag", _conditioner(MB[None], -2, 1e-4)[0]))))
            return maps
        pv, qv = kl_fit(draws, mu if centered else None)
        for i in range(nm):
            pd, qd = maxrel(pv[i]), maxrel(qv[i])
            if geom == "polora":
                CB = (B0[i].T * pd) @ B0[i]
                CA = (A0[i] * qd) @ A0[i].T
                maps.append(((("dense", _damped_pow(CB, -0.5)), ("diag", qd.rsqrt())),
                             (("diag", pd.rsqrt()), ("dense", _damped_pow(CA, -0.5)))))
                continue
            CBi = _damped_pow((B0[i].T * pd) @ B0[i], -1.0)
            CAi = _damped_pow((A0[i] * qd) @ A0[i].T, -1.0)
            HA = sum((d[i][0] - (mu[i][0] if centered else 0)).T @ (CBi @ (d[i][0] - (mu[i][0] if centered else 0)))
                     for d in draws)
            HB = sum(((d[i][1] - (mu[i][1] if centered else 0)) @ CAi) @ (d[i][1] - (mu[i][1] if centered else 0)).T
                     for d in draws)
            UA, KA = lowrank_part(0.5 * (HA + HA.T))
            UB, KB = lowrank_part(0.5 * (HB + HB.T))
            Bt = pd.sqrt()[:, None] * B0[i]
            BU = UB.T @ Bt
            CB = Bt.T @ Bt + (BU.T * (KB - 1)) @ BU
            At = A0[i] * qd.sqrt()[None, :]
            AU = At @ UA
            CA = At @ At.T + (AU * (KA - 1)) @ AU.T
            maps.append(((("dense", _damped_pow(CB, -0.5)), ("lr", qd.rsqrt(), UA, KA.rsqrt() - 1)),
                         (("lr", pd.rsqrt(), UB, KB.rsqrt() - 1), ("dense", _damped_pow(CA, -0.5)))))
        return maps

    def polar(geom, X):
        return dimuon_polar(X[None], "fp32")[0] if geom == "dimuon" else polora_polar(X, nsteps=8)

    def onestep(geom, maps):
        dirs = []
        for d in apply_:
            Dd = []
            for i in range(nm):
                pair = []
                for sd in (0, 1):
                    left, right = maps[i][sd]
                    Z = K_apply(left, right, d[i][sd])
                    P = polar(geom, Z if sd == 0 else Z.T)
                    X = KT_apply(left, right, P if sd == 0 else P.T)
                    pair.append(X / X.norm())
                Dd.append(pair)
            tot = math.sqrt(sum(x.pow(2).sum().item() for p in Dd for x in p))
            dirs.append([[x / tot for x in p] for p in Dd])
        g1 = np.array([sum((gbar[i][sd] * D[i][sd]).sum().item() for i in range(nm) for sd in (0, 1)) for D in dirs])
        H = gram(dirs)
        Kn = len(dirs)
        hn =(np.trace(H) - H.sum() / Kn) / (Kn - 1)
        hs = H.sum() / Kn ** 2 - hn / Kn
        G1 = g1.mean()
        return dict(dL=G1 ** 2 / (2 * (hs + hn)), g1=G1, h_sig=hs, h_noise=hn, eta=G1 / (hs + hn))

    res = {}
    for geom in ("dimuon", "polora", "nys"):
        for cen in (False, True):
            vals = {b: [onestep(geom, build(geom, builds[b][k], cen)) for k in range(a.reps)] for b in (16, 128)}
            ratios = {key: [vals[128][k][key] / vals[16][k][key] for k in range(a.reps)]
                      for key in ("dL", "g1", "h_sig", "eta")}
            res[f"{geom}_{'centered' if cen else 'uncentered'}"] = {k: (float(np.mean(v)), float(np.min(v)),
                                                                        float(np.max(v))) for k, v in ratios.items()}
            raw16 = vals[16][0]
            print(geom, "centered" if cen else "uncentered",
                  {k: f"{np.mean(v):.3f} [{np.min(v):.3f},{np.max(v):.3f}]" for k, v in ratios.items()},
                  f"h_noise/h_sig@B16={raw16['h_noise'] / max(raw16['h_sig'], 1e-30):.2f}", flush=True)
    json.dump(dict(args=vars(a), ratios_128_over_16=res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

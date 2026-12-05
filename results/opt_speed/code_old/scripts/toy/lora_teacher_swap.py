"""Conditioner swap (calibration check d) in the LoRA teacher-student toy (scripts/toy/lora_teacher.py).

Ports the construction of scripts/diag/conditioner_swap.py (KL-coupled diagonal fixed point; Nyström rank-k part from
H = mean XᵀC_B⁻¹X / r, whitened, top k+oversample by eigenvalue then k by KL mass; DiMuon momentum-surrogate energies),
uncentered or centered on the build set's mean. State: DiMuon trained at batch 16, lr --lr, for --frac of its run.
Conditioners are built from 8 draws at batch 16 or 128 (--reps replicates) and applied to the SAME 8 batch-128 draws.
Exact toy quantities replace the LLM estimates: ḡ = population gradient, Gram = exact GN of the population loss
(merged dW = s(B dA + dB A), curvature ⟨dW Σ_x, dW'⟩ / (d_out n_mod)).

    python scripts/toy/lora_teacher_swap.py --out results/lora_teacher/swap.json --lr 3e-3
"""
import argparse
import json
import math

import numpy as np
import torch

from lora_playground.cond_decomp import _damped_pow
from lora_playground.optim import _polar_express as polora_polar
from lora_playground.third_party.dimuon import _conditioner, _polar_express as dimuon_polar
from lora_playground.train import build_optimizer_from_args, build_scheduler, make_parser

import lora_teacher as lt


def maxrel(x):
    return x / x.max().clamp_min(1e-30) + 1e-4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, required=True, help="DiMuon lr for the state run (batch 16)")
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--N", type=int, default=64000)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--kl_iters", type=int, default=3)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--oversample", type=int, default=16)
    for name, d in (("n_mod", 4), ("d_in", 256), ("d_out", 128), ("r", 16), ("kstar", 48)):
        ap.add_argument(f"--{name}", type=int, default=d)
    ap.add_argument("--a", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--problem_seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    pb = lt.make_problem(a.n_mod, a.d_in, a.d_out, a.kstar, a.a, a.beta, a.problem_seed, dev)
    model = lt.Toy(a.n_mod, a.d_in, a.d_out, a.r, a.r, 0).to(dev)
    T = a.N // 16
    args = make_parser().parse_args(lt.opt_argv("dimuon", a.k, a.oversample, 100) + [
        "--lr", repr(a.lr), "--max_steps", str(T), "--lr_scheduler_type", "linear", "--warmup_steps", "0",
        "--lora_r", str(a.r), "--lora_alpha", str(a.r), "--no-log_basic_diagnostics"])
    opt, _ = build_optimizer_from_args(args, model, args.optimizer, None, None)
    sched = build_scheduler(args, opt)
    g = torch.Generator(device=dev).manual_seed(7)

    def batch_loss(B):
        z = torch.randn(B, a.d_in, device=dev, generator=g)
        x = (z * pb["sq"][None, :]) @ pb["V"].T
        loss = 0.0
        for m, D in zip(model.mods, pb["Dstar"]):
            y = x @ D.T + a.sigma * torch.randn(B, a.d_out, device=dev, generator=g)
            loss = loss + 0.5 * ((x @ m.dW().T - y) ** 2).mean()
        return loss / len(model.mods)

    for _ in range(int(a.frac * T)):
        opt.zero_grad(set_to_none=True)
        batch_loss(16).backward()
        opt.step()
        sched.step()
    s = model.mods[0].scale
    A0 = [m.lora_A["default"].weight.detach().clone() for m in model.mods]
    B0 = [m.lora_B["default"].weight.detach().clone() for m in model.mods]
    Sig = (pb["V"] * pb["lam"][None, :]) @ pb["V"].T
    nm, dout = a.n_mod, a.d_out
    gbar = []
    for i, (m, D) in enumerate(zip(model.mods, pb["Dstar"])):
        gW = ((m.dW().detach() - D) @ Sig) / (dout * nm)
        gbar.append((s * B0[i].T @ gW, s * gW @ A0[i].T))

    def draw(B):
        opt.zero_grad(set_to_none=True)
        batch_loss(B).backward()
        return [(m.lora_A["default"].weight.grad.detach().clone(), m.lora_B["default"].weight.grad.detach().clone())
                for m in model.mods]

    builds = {b: [[draw(b) for _ in range(8)] for _ in range(a.reps)] for b in (16, 128)}
    apply_ = [draw(128) for _ in range(8)]
    r = a.r

    def kl_fit(draws, mu):
        pv = [torch.ones(dout, device=dev) for _ in range(nm)]
        qv = [torch.ones(a.d_in, device=dev) for _ in range(nm)]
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
        dW = [[s * (B0[i] @ D[i][0] + D[i][1] @ A0[i]) for i in range(nm)] for D in dirs]
        Kn = len(dirs)
        H = np.zeros((Kn, Kn))
        for j in range(Kn):
            for l in range(Kn):
                H[j, l] = sum(((dW[j][i] @ Sig) * dW[l][i]).sum().item() for i in range(nm)) / (dout * nm)
        hn = (np.trace(H) - H.sum() / Kn) / (Kn - 1)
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
            print(geom, "centered" if cen else "uncentered",
                  {k: f"{np.mean(v):.3f} [{np.min(v):.3f},{np.max(v):.3f}]" for k, v in ratios.items()}, flush=True)
    json.dump(dict(args=vars(a), ratios_128_over_16=res), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

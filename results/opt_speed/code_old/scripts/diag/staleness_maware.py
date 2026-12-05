"""Momentum staleness of an M-aware d-side metric: does a P built to reproduce the dense step for the momentum at one
step stay close to the dense step as the momentum changes?

1. From a checkpoint of a one-sided kl-lowrank-polar-lora run, train --steps more steps with its own optimizer
   (WSD lr as the run: hold to hold_frac, then linear), recording the momentum m_A / m_B of the truth layers' pairs
   every --every steps (offset 0 = the checkpoint).
2. For each recorded momentum M_t and each side, score against the dense step at the same M_t (reference metric
   T_ref = a T + b I, damped as the step's diagonal D = a q + b; T = the checkpoint's truth, held fixed, so only the
   momentum changes), all preconditioners built at offset 0 and held fixed:
     current     polon's U, K, D at the checkpoint
     maware512   U2 = orth([X0, R X0]), X0 = R^-1 h0ᵀ, h0 = M_0 D^-1/2 (exact at offset 0, always PD)
     maware256   R̂ = I + E X0 (X0ᵀ E X0)^-1 X0ᵀ E, E = R - I (exact at offset 0 when PD)
     diag        D only
   Score 1 - cos(Δ, Δ_dense).

    python scripts/diag/staleness_maware.py --ckpt <ckpt> --acc a.pt,b.pt --steps 200 --every 10 --out <json>
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import draw_loader, load_frozen, merge  # noqa: E402
from fullmetric_step import cosd, isqrt, step  # noqa: E402
from head_block_score import truth  # noqa: E402


def wsd_lr(ra, t):
    T = ra.max_steps
    h = int(ra.hold_frac * T)
    return ra.lr if t < h else ra.lr * max(0.0, 1 - (t - h) / (T - h)) ** ra.decay_power


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--data_offset", type=int, default=400_000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--save_moms", default="", help="also save the recorded momenta and the step's metric pieces here")
    ap.add_argument("--no_score", action="store_true", help="stop after saving (scoring done elsewhere)")
    ap.add_argument("--save_gstats", default="",
                    help="also save real per-step d-side statistics of the truth layers' pairs here: the running mean of "
                         "g_Aᵀg_A / r and g_B g_Bᵀ / r (the clipped, accumulated factor gradients the optimizer observes) "
                         "at the steps in --gstats_at, and a fresh bias-corrected EMA with --gstats_beta at the last step")
    ap.add_argument("--gstats_at", default="25,50,100,200")
    ap.add_argument("--save_grads", default="",
                    help="also save the per-step factor gradients the optimizer observes (fp32, r x d per side, m_B side "
                         "transposed) for steps >= --record_from, here")
    ap.add_argument("--record_from", type=int, default=0,
                    help="record momenta (every --every steps) only from this offset on (offset 0 always recorded)")
    ap.add_argument("--gstats_beta", type=float, default=0.99)
    a = ap.parse_args()
    from lora_playground.training_kernel import run_one_train_step
    t0 = time.time()
    dev = torch.device("cuda")
    pays = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")]
    names = {int(i): tuple(v) for i, v in pays[0]["meta"]["names"].items()}
    layers = sorted({L for L, _ in names.values()})
    fz = load_frozen(a.ckpt, layers, dev)
    ra, opt, model = fz["ra"], fz["opt"], fz["model"]
    assert ra.lr_scheduler_type == "hold_power", ra.lr_scheduler_type
    step0 = int(opt.pair_state[0]["step"])
    # pieces() reads D as _rdinv(q)^-2 and K as a diagonal: true only for this configuration
    assert (opt.lowrank_refresh_core == "eigh" and opt.lowrank_floor_ref == "diag_max"
            and opt.lowrank_dside_power == 1.0 and opt.head_block_base == "off"), "pieces() assumes polon defaults"
    def pieces():
        """The step's metric pieces now: per (pair, side) D (the diagonal), q (the raw statistic), U, K."""
        out = {}
        for i in names:
            S = opt.pair_state[i]
            idxs = next(ix for ix in opt._lr_groups if i in ix)
            g = opt._lowrank_group(list(idxs))
            Q, P = S["Q"].float(), S["P"].float()
            for side in "AB":
                x, other = (Q, P) if side == "A" else (P, Q)
                D = opt._rdinv(x, partner_trace=other.sum(-1, keepdim=True)).square().reciprocal().double().cpu()
                U, km1, _ = g[side]
                j = list(idxs).index(i)
                out[(i, side)] = dict(D=D, q=x.double().cpu(), U=U[j].double().cpu(), K=km1[j].double().cpu() + 1.0)
            opt._lr_cache = {}
        return out

    fixed = pieces()     # the step's own metric pieces at offset 0 (held fixed)
    moms = {}
    # with --save_moms: the metric polon actually applies at each recorded offset (D, q per offset; U, K stored only
    # when a refresh changed them: live[(i, side)] = list of (first offset, U, K))
    Dlive, live = {}, {k: [(0, v["U"], v["K"])] for k, v in fixed.items()}

    def record(off):
        for i in names:
            S = opt.pair_state[i]
            moms[(off, i, "A")] = S["m_A"].float().cpu().clone()
            moms[(off, i, "B")] = S["m_B"].float().T.cpu().clone()
        if a.save_moms:
            for k, v in (fixed.items() if off == 0 else pieces().items()):
                Dlive[(off,) + k] = (v["D"], v["q"])
                if not torch.equal(v["U"], live[k][-1][1]) or not torch.equal(v["K"], live[k][-1][2]):
                    live[k].append((off, v["U"], v["K"]))

    record(0)
    gst = None
    grads = {}
    if a.save_grads:
        orig_step0 = opt.step
        cnt = {"n": 0}

        def step_and_grab(*args, **kw):
            cnt["n"] += 1
            if cnt["n"] >= a.record_from:
                for i in names:
                    grads[(cnt["n"], i, "A")] = opt.pairs[i][0].grad.float().cpu().clone()
                    grads[(cnt["n"], i, "B")] = opt.pairs[i][1].grad.float().T.cpu().clone()
            return orig_step0(*args, **kw)
        opt.step = step_and_grab
    if a.save_gstats:
        at = sorted(int(x) for x in a.gstats_at.split(","))
        assert at[-1] <= a.steps, (at, a.steps)
        gst = dict(n=0, sum={}, ema={}, snap={}, at=at)
        orig_step = opt.step

        def step_and_record(*args, **kw):         # gradients as the optimizer sees them (after clipping)
            r_ = opt.pairs[next(iter(names))][0].shape[0]
            gst["n"] += 1
            for i in names:
                A, B = opt.pairs[i][0], opt.pairs[i][1]
                for side, g in (("A", A.grad.float()), ("B", B.grad.float().T)):
                    H = g.T @ g / r_
                    k_ = (i, side)
                    gst["sum"][k_] = gst["sum"].get(k_, 0) + H
                    gst["ema"][k_] = a.gstats_beta * gst["ema"].get(k_, 0) + (1 - a.gstats_beta) * H
            if gst["n"] in gst["at"]:
                gst["snap"][gst["n"]] = {k_: (v / gst["n"]).cpu() for k_, v in gst["sum"].items()}
            return orig_step(*args, **kw)
        opt.step = step_and_record
    dl, _ = draw_loader(ra, a.steps, a.data_offset)
    it = iter(dl)
    for n in range(1, a.steps + 1):
        for gp in opt.param_groups:
            gp["lr"] = wsd_lr(ra, step0 + n - 1)
        _, _, it, _ = run_one_train_step(model, opt, it, dl, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=ra.max_grad_norm, device=dev)
        if n % a.every == 0 and n >= a.record_from:
            record(n)
            print(json.dumps({"event": "trained", "step": step0 + n, "sec": round(time.time() - t0)}), flush=True)
    if a.save_grads:
        torch.save(dict(grads=grads, names=names, step0=step0), a.save_grads)
        print(json.dumps({"event": "saved_grads", "path": a.save_grads, "n": len(grads)}), flush=True)
    if gst is not None:
        bc = 1 - a.gstats_beta ** gst["n"]
        os.makedirs(os.path.dirname(os.path.abspath(a.save_gstats)), exist_ok=True)
        torch.save(dict(mean_at=gst["snap"], ema={k_: (v / bc).cpu() for k_, v in gst["ema"].items()},
                        ema_beta=a.gstats_beta, n=gst["n"], names=names, step0=step0), a.save_gstats)
        print(json.dumps({"event": "saved_gstats", "path": a.save_gstats, "n": gst["n"],
                          "snaps": sorted(gst["snap"])}), flush=True)
    if a.save_moms:
        os.makedirs(os.path.dirname(os.path.abspath(a.save_moms)), exist_ok=True)
        torch.save(dict(moms=moms, fixed=fixed, names=names, step0=step0, every=a.every, Dlive=Dlive, live=live),
                   a.save_moms)
        print(json.dumps({"event": "saved_moms", "path": a.save_moms, "n": len(moms)}), flush=True)
        if a.no_score:
            return
    del fz, opt, model
    torch.cuda.empty_cache()
    pay = merge(pays) if len(pays) > 1 else pays[0]
    offs = sorted({o for o, _, _ in moms})
    rows = []
    for i, (L, mod) in sorted(names.items()):
        for side in "AB":
            f = fixed[(i, side)]
            D, q, U, K = (f[x].to(dev) for x in ("D", "q", "U", "K"))
            T, _ = truth(pay, i, side, dev)
            A_ = torch.stack([q, torch.ones_like(q)], 1)
            ca, cb = torch.linalg.lstsq(A_, D.unsqueeze(1)).solution.squeeze(1).tolist()
            dd = D.numel()
            I = torch.eye(dd, dtype=torch.float64, device=dev)
            Tt = ca * T.double() + cb * I
            Wref = isqrt(Tt.float()).double()
            ds = D.sqrt()
            Rw = Tt / ds[:, None] / ds[None, :]
            k = U.shape[1]
            Wcur = (1.0 / ds)[:, None] * (U * (K.rsqrt() - 1)) @ U.T + torch.diag(1.0 / ds)
            M0 = moms[(0, i, side)].double().to(dev)
            Xw = torch.linalg.solve(Rw, (M0 / ds[None, :]).T)
            Ws = {"current": Wcur, "diag": torch.diag(1.0 / ds)}
            if 2 * k < dd:
                U2 = torch.linalg.qr(torch.cat([Xw, Rw @ Xw], 1)).Q
                Kc = U2.T @ Rw @ U2
                wk, Vk = torch.linalg.eigh(0.5 * (Kc + Kc.T))
                Ws["maware512"] = (1.0 / ds)[:, None] * (U2 @ ((Vk * wk.clamp_min(1e-30).rsqrt()) @ Vk.T
                                                              - torch.eye(2 * k, dtype=torch.float64, device=dev))
                                                       @ U2.T) + torch.diag(1.0 / ds)
            E = Rw - I
            EX = E @ Xw
            Vr = torch.linalg.qr(EX).Q
            Cr = Vr.T @ EX @ torch.linalg.solve(Xw.T @ EX, EX.T @ Vr)
            wr, Vc = torch.linalg.eigh(torch.eye(k, dtype=torch.float64, device=dev) + 0.5 * (Cr + Cr.T))
            if wr.min() > 0:
                Ws["maware256"] = (1.0 / ds)[:, None] * (Vr @ ((Vc * wr.rsqrt()) @ Vc.T
                                                               - torch.eye(k, dtype=torch.float64, device=dev))
                                                         @ Vr.T) + torch.diag(1.0 / ds)
            for off in offs:
                M = moms[(off, i, side)].double().to(dev)
                ref = step(M, Wref)
                row = dict(layer=L, module=mod, side=side, d=dd, offset=off, maware256_mineig=wr.min().item(),
                           m_cos0=1 - cosd(M, M0))
                row.update({n_: cosd(step(M, W), ref) for n_, W in Ws.items()})
                rows.append(row)
            print(json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in rows[-1].items()}),
                  flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(ckpt=a.ckpt, step0=step0, rows=rows), open(a.out, "w"), indent=1)
    print(f"STALENESS_OK rows {len(rows)} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

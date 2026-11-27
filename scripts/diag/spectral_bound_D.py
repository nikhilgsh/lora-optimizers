"""Minimize the exact fixed-D bound over the diagonal D: how much of the diagonal gap can ANY diagonal close?

L(D) = min over inertia p and level z of J_w(clip(z, lo_p(b), hi_p(b))), b = eig(D^-1/2 T̃ D^-1/2) (spectral_bound.py:
the exact best small-r surrogate error of diagonal D + any rank-k correction; J_w = 1 - mean(a)/rms(a)).
Here: gradient descent on (log D, log z) at fixed p through eigvalsh (the clip pattern is piecewise constant), with p and z
re-picked exactly (spectral_bound.clip_opt over the p grid) every `repick` iterations; final L(D*) certified the same way.
Starts: polon's D, diag(T̃), and a factor-analysis-style refit Ψ = diag(T̃ - top-k part of T̃) (floored).
Reported per side: L at each start and at its optimum, the finite-r deterministic equivalent (polar_deteq_T) at polon's D
and at the best D*, and how D* relates to polon's D (log-ratio spread, correlation with diag T̃ and with Ψ).

    python scripts/diag/spectral_bound_D.py --only 3.q_proj.B,3.v_proj.A,11.q_proj.B,11.v_proj.A --out <json>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from lora_playground.polar_deteq import polar_deteq_T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import truth  # noqa: E402
from spectral_bound import clip_opt, jw  # noqa: E402


def boxes(b, k, p_):
    """inertia-refined box for b sorted decreasingly (numpy or torch): b_{i+q} <= a_i <= b_{i-p}, q = k - p."""
    d, q_ = b.shape[0], k - p_
    lib = torch if isinstance(b, torch.Tensor) else np
    full = (lambda n, v: torch.full((n,), v, dtype=b.dtype, device=b.device)) if lib is torch else (lambda n, v: np.full(n, v))
    lo = lib.concatenate([b[q_:], full(q_, 1e-12)]) if q_ else b
    hi = lib.concatenate([full(p_, float("inf")), b[:d - p_]]) if p_ else b
    return lo, hi


def exact_L(b_np, k, ps):
    """certified min over p in ps and z: (value, p, z)."""
    best = (np.inf, None, None)
    for p_ in ps:
        v, z = clip_opt(*boxes(b_np, k, p_), jw, n_grid=40, zooms=3)
        if v < best[0]:
            best = (v, p_, z)
    return best


def spec(Tt, logD):
    ds = torch.exp(0.5 * logD)
    return torch.linalg.eigvalsh(Tt / ds[:, None] / ds[None, :]).flip(0).clamp_min(1e-30)


def descend(Tt, logD0, k, ps, iters, lr, repick, log):
    logD = logD0.clone().requires_grad_(True)
    b = spec(Tt, logD.detach()).cpu().numpy()
    v0, p_, z = exact_L(b, k, ps)
    logz = torch.tensor(np.log(z), dtype=Tt.dtype, device=Tt.device, requires_grad=True)
    opt = torch.optim.Adam([logD, logz], lr=lr)
    hist = [(0, v0, p_)]
    for it in range(1, iters + 1):
        b = spec(Tt, logD)
        lo, hi = boxes(b, k, p_)
        a = torch.minimum(torch.maximum(torch.exp(logz), lo), hi)
        J = 1 - a.mean() / torch.sqrt((a * a).mean())
        opt.zero_grad()
        J.backward()
        opt.step()
        with torch.no_grad():
            logD -= logD.mean() - logD0.mean()          # scale invariance of J: pin the mean log D
        if it % repick == 0 or it == iters:
            v, p_, z = exact_L(spec(Tt, logD.detach()).cpu().numpy(), k, ps)
            with torch.no_grad():
                logz.fill_(float(np.log(z)))
            hist.append((it, v, p_))
            if log:
                print(f"    it {it} L {v:.4f} p {p_}", flush=True)
    return logD.detach(), hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/moms8000_every10_live.pt")
    ap.add_argument("--acc", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p1.pt,"
                                     "/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p2.pt")
    ap.add_argument("--only", required=True)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--r", type=int, default=256)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--repick", type=int, default=50)
    ap.add_argument("--starts", default="polon,diagT,fa", help="comma subset of polon,diagT,fa")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, dt = torch.device("cuda"), torch.float64
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    pay = merge([torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")])
    names = {v: k_ for k_, v in mm["names"].items()}
    rows = []
    for spec_ in a.only.split(","):
        t0 = time.time()
        L, mod, side = spec_.split(".")
        i = names[(int(L), mod)]
        fx = mm["fixed"][(i, side)]
        D, q = fx["D"].to(dev, dt), fx["q"].to(dev, dt)
        ca, cb = torch.linalg.lstsq(torch.stack([q, torch.ones_like(q)], 1), D.unsqueeze(1)).solution.squeeze(1).tolist()
        d = D.numel()
        Tt = ca * truth(pay, i, side, dev)[0].to(dt) + cb * torch.eye(d, dtype=dt, device=dev)
        k = min(a.k, d - 16)
        ps = sorted(set(list(range(0, k + 1, max(1, k // 32))) + [k]))
        lam, V = torch.linalg.eigh(Tt)
        top = (V[:, -k:] * lam[-k:]) @ V[:, -k:].T
        psi = (Tt.diagonal() - top.diagonal()).clamp_min(1e-3 * Tt.diagonal().mean())
        starts = {"polon": D.log(), "diagT": Tt.diagonal().log(), "fa": psi.log()}
        run_starts = [n for n in a.starts.split(",")]
        row = dict(layer=int(L), module=mod, side=side, d=d, k=k, starts={})
        best = None
        for n in run_starts:
            l0 = starts[n]
            print(f"  {spec_} start {n}", flush=True)
            logD, hist = descend(Tt, l0, k, ps, a.iters, a.lr, a.repick, True)
            row["starts"][n] = dict(L_start=hist[0][1], L_end=hist[-1][1], p_end=hist[-1][2], hist=hist)
            if best is None or hist[-1][1] < best[1]:
                best = (n, hist[-1][1], logD)
        # finite-r deteq at polon's D and the best D* (at each one's surrogate-optimal spectrum)
        def deteq_at(logD):
            b = spec(Tt, logD).cpu().numpy()
            v, p_, z = exact_L(b, k, ps)
            return float(polar_deteq_T(np.maximum(np.clip(z, *boxes(b, k, p_)), 1e-12), a.r).J)
        ld = best[2]
        r_ = (ld - starts["polon"]).cpu().numpy()
        corr = lambda x, y: float(np.corrcoef(x.cpu().numpy(), y.cpu().numpy())[0, 1])
        row.update(best_start=best[0], L_best=best[1], deteq_polonD=deteq_at(starts["polon"]), deteq_best=deteq_at(ld),
                   logratio_vs_polon=dict(std=float(r_.std()), q05=float(np.quantile(r_, 0.05)), q95=float(np.quantile(r_, 0.95))),
                   corr_logD=dict(polon=corr(ld, starts["polon"]), diagT=corr(ld, starts["diagT"]), fa=corr(ld, starts["fa"])),
                   corr_ratio_vs_diagT_over_polon=corr(ld - starts["polon"], starts["diagT"] - starts["polon"]),
                   corr_ratio_vs_fa_over_polon=corr(ld - starts["polon"], starts["fa"] - starts["polon"]),
                   Dstar=ld.exp().cpu().tolist(), sec=time.time() - t0)
        rows.append(row)
        print(json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in row.items()
                          if k_ not in ("Dstar", "starts")}
                         | {"starts": {n: (round(s["L_start"], 4), round(s["L_end"], 4), s["p_end"])
                                       for n, s in row["starts"].items()}}), flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(rows, open(a.out, "w"), indent=1)
    print(f"SPECTRAL_BOUND_D_OK rows {len(rows)}", flush=True)


if __name__ == "__main__":
    main()

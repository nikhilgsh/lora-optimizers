"""(a) Step-size-free fixed point for min_D L(D) (lowering-only): D_j <- D_j * rho_j^alpha,
rho_j = (diag H²_j / tr H²) / (diag H_j / tr H), H = P C P the leftover part of C = D^-1/2 T̃ D^-1/2 (P projects off the
top-k eigenvectors); stationary iff rho = 1 (the gradient of log S2 - 2 log S1 vanishes). L per iteration.
(b) Sampling-noise bias of diag H² at polon's D: merged-truth diag(H_m²) vs the cross estimate diag(H_1 H_2) from the two
independent truth passes (same P), whose expectation carries no 1/n noise term.

    python scripts/diag/dgrad_fixedpoint.py --only 3.up_proj.B,3.q_proj.B --out <json>
"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import truth  # noqa: E402


def leftover(T, x, k):
    ds = torch.exp(0.5 * x)
    C = T / ds[:, None] / ds[None, :]
    lam, V = torch.linalg.eigh(C)
    return lam, V, ds


def L_of(lam, k):
    lb = lam[:-k]
    return 1 - math.sqrt((k + (lb.sum() ** 2 / (lb ** 2).sum()).item()) / lam.numel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/moms8000_every10_live.pt")
    ap.add_argument("--acc", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p1.pt,"
                                     "/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p2.pt")
    ap.add_argument("--only", required=True)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--alphas", default="0.5,1", help="fixed-point exponents; empty string to skip")
    ap.add_argument("--mm", action="store_true", help="also run the majorize-minimize update")
    ap.add_argument("--mm_alpha", type=float, default=1.0, help="MM over-relaxation in w = D_old/D_new, in (0, 2)")
    ap.add_argument("--skip_noise", action="store_true", help="skip the noise-bias block (b)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, dt = torch.device("cuda"), torch.float64
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    pays = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")]
    pay = merge(pays)
    names = {v: k_ for k_, v in mm["names"].items()}
    rows = []
    for s in a.only.split(","):
        L_, mod, side = s.split(".")
        i = names[(int(L_), mod)]
        fx = mm["fixed"][(i, side)]
        D, q = fx["D"].to(dev, dt), fx["q"].to(dev, dt)
        ca, cb = torch.linalg.lstsq(torch.stack([q, torch.ones_like(q)], 1), D.unsqueeze(1)).solution.squeeze(1).tolist()
        d = D.numel()
        I = torch.eye(d, dtype=dt, device=dev)
        T = ca * truth(pay, i, side, dev)[0].to(dt) + cb * I
        k = min(a.k, d - 16)
        row = dict(side=s, d=d, k=k)
        lam, V, ds = leftover(T, D.log(), k)
        if not a.skip_noise:
            # (b) noise bias at polon's D
            Vb = V[:, :-k]
            P = Vb @ Vb.T
            Hs = []
            for p in pays:
                Tp = ca * truth(p, i, side, dev)[0].to(dt) + cb * I
                Hs.append(P @ (Tp / ds[:, None] / ds[None, :]) @ P)
            Hm = P @ (T / ds[:, None] / ds[None, :]) @ P
            h2m, h2x = (Hm * Hm).sum(1), (Hs[0] * Hs[1]).sum(1)
            rho_m = (h2m / h2m.sum()) / (Hm.diagonal() / Hm.diagonal().sum())
            rho_x = (h2x / h2x.sum()) / (Hm.diagonal() / Hm.diagonal().sum())
            row.update(trH2_merged_over_cross=(h2m.sum() / h2x.sum()).item(),
                       diagH2_ratio_q=torch.quantile(h2m / h2x.clamp_min(1e-30), torch.tensor([.05, .5, .95], dtype=dt, device=dev)).tolist(),
                       corr_logrho_merged_vs_cross=torch.corrcoef(torch.stack([rho_m.log(), rho_x.clamp_min(1e-12).log()]))[0, 1].item())
            del Hs, Hm, P
        # (a) fixed point
        for al in (float(x) for x in a.alphas.split(",") if x):
            x, traj = D.log().clone(), [L_of(lam, k)]
            for _ in range(a.iters):
                lam_, V_, ds_ = leftover(T, x, k)
                Vb_ = V_[:, :-k]
                lb = lam_[:-k]
                dH, dH2 = (Vb_ ** 2) @ lb, (Vb_ ** 2) @ lb ** 2
                rho = (dH2 / dH2.sum()) / (dH / dH.sum())
                x = x + al * rho.clamp_min(1e-6).log()
                x = x - x.mean() + D.log().mean()
                traj.append(L_of(torch.linalg.eigvalsh(T / torch.exp(0.5 * x)[:, None] / torch.exp(0.5 * x)[None, :]), k))
            row[f"fp_alpha{al:g}"] = [round(v, 5) for v in traj]
        if a.mm:
            # majorize-minimize: D_j <- D_j (q_j + z² l_j) / (z (h_j + z l_j)), q = diag H², h = diag H, l = diag U Uᵀ
            x, traj = D.log().clone(), [L_of(lam, k)]
            for it in range(a.iters):
                lam_, V_, _ = leftover(T, x, k)
                Vb_, lb = V_[:, :-k], lam_[:-k]
                h, q_ = (Vb_ ** 2) @ lb, (Vb_ ** 2) @ lb ** 2
                l = (V_[:, -k:] ** 2).sum(1)
                z = (lb ** 2).sum() / lb.sum()
                m_ = (q_ + z * z * l) / (z * (h + z * l))
                if a.mm_alpha != 1.0:
                    # over-relaxation in w = D_old / D_new (the majorizer is a separable quadratic in w, tight at
                    # w0 = 1/z): w_j = w0 + α_j (w*_j - w0), α_j = α capped so w_j >= w0 / 8 (any α_j in (0, 2) descends)
                    w0, ws = 1.0 / z, (h + z * l) / (q_ + z * z * l)
                    dw = ws - w0
                    cap = torch.where(dw < 0, (w0 * (1 - 1 / 8.0)) / (-dw).clamp_min(1e-30), torch.full_like(dw, 2.0))
                    al_j = torch.minimum(torch.full_like(dw, a.mm_alpha), cap.clamp_max(1.999))
                    m_ = 1.0 / (z * (w0 + al_j * dw))
                if it == 0:
                    lr_ = ((q_ / (lb ** 2).sum()) / (h / lb.sum())).log()
                    row["mm_step1_corr_with_fp"] = torch.corrcoef(torch.stack([m_.log(), lr_]))[0, 1].item()
                    row["mm_step1_norm_ratio"] = ((m_.log() - m_.log().mean()).norm() / (lr_ - lr_.mean()).norm()).item()
                x = x + m_.log()
                x = x - x.mean() + D.log().mean()
                traj.append(L_of(torch.linalg.eigvalsh(T / torch.exp(0.5 * x)[:, None] / torch.exp(0.5 * x)[None, :]), k))
            row["mm"] = [round(v, 5) for v in traj]
        rows.append(row)
        print(json.dumps(row), flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(rows, open(a.out, "w"), indent=1)
    print(f"DGRAD_FP_OK rows {len(rows)}", flush=True)


if __name__ == "__main__":
    main()

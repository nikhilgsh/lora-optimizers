"""Lower bound on the T-weighted step error of ANY diagonal + rank-k metric with a given diagonal D (Weyl interlacing).

A = T^1/2 Q̂^-1 T^1/2 and Q̂^-1 = D^-1 + (rank k), so A = B + (rank k), B = T^1/2 D^-1 T^1/2, and Weyl gives, with
eigenvalues sorted decreasingly, b_{i+k} <= a_i <= b_{i-k} (b_{j} = +inf for j < 1, 0 for j > d). The T-weighted error
depends on A's spectrum only (polar_deteq_T), so
  bound(D) = min over a in the boxes of J(a).
Small-r surrogate J_w = 1 - mean(a)/rms(a): maximizing mean/rms is quasi-concave, its KKT point a = clip(z, box) at the
best common level z is the global optimum -> certified bound. Finite r: polar_deteq_T evaluated on the same clip family
(best effort, not certified). Compared, in the same units, with polon, diag (k = 0: equals the bound) and exact
largest-lambda eigenpairs + best scalar level, and with the measured oracles (real momenta).
    python scripts/diag/spectral_bound.py --moms m.pt --acc a.pt,b.pt --geomT_dir results/oracle_window --out <json>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

from lora_playground.metric_oracle import eig_init, filler_form
from lora_playground.polar_deteq import polar_deteq_T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import truth  # noqa: E402


def jw(a):
    return 1 - a.mean() / np.sqrt((a * a).mean())


def clip_opt(lo, hi, f, n_grid=60, zooms=4):
    """min over z of f(clip(z, lo, hi)): log-grid search, then zoom around the best point."""
    top = hi[np.isfinite(hi)].max() if np.isfinite(hi).any() else lo.max() * 10
    a_, b_ = np.log(max(lo[lo > 0].min(), 1e-12)), np.log(max(top, lo.max()) * 2)
    best = (np.inf, None)
    for _ in range(zooms + 1):
        zs = np.exp(np.linspace(a_, b_, n_grid))
        vals = [f(np.clip(z, lo, hi)) for z in zs]
        i = int(np.argmin(vals))
        if vals[i] < best[0]:
            best = (vals[i], zs[i])
        a_, b_ = np.log(zs[max(i - 1, 0)]), np.log(zs[min(i + 1, n_grid - 1)])
        n_grid = 12
    return best

def A_spec(Tt, ds, U, K):
    W = (1.0 / ds)[:, None] * (torch.eye(ds.numel(), dtype=ds.dtype, device=ds.device) + U @ torch.diag(K.rsqrt() - 1) @ U.T)
    return torch.linalg.eigvalsh(W.T @ Tt @ W).clamp_min(1e-30).double().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--geomT_dir", required=True)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--r", type=int, default=256)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--only", default="", help="comma list '<layer>.<module>.<side>'")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    pay = merge([torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")])
    meas = {}
    for L in (3, 11):
        f = os.path.join(a.geomT_dir, f"geomT_step8000_L{L}.json")
        if os.path.exists(f):
            for r_ in json.load(open(f))["rows"]:
                meas[(r_["layer"], r_["module"], r_["side"])] = r_
    rows = []
    for i, (L, mod) in sorted(mm["names"].items()):
        if a.layer is not None and L != a.layer:
            continue
        for side in "AB":
            if a.only and f"{L}.{mod}.{side}" not in a.only.split(","):
                continue
            fx = mm["fixed"][(i, side)]
            D, q, U, K = (fx[x].to(dev) for x in ("D", "q", "U", "K"))
            A_ = torch.stack([q, torch.ones_like(q)], 1)
            ca, cb = torch.linalg.lstsq(A_, D.unsqueeze(1)).solution.squeeze(1).tolist()
            d = D.numel()
            Tt = (ca * truth(pay, i, side, dev)[0] + cb * torch.eye(d, dtype=torch.float64, device=dev)).double()
            ds = D.sqrt().double()
            k = min(a.k, d // 2)
            b = np.sort(torch.linalg.eigvalsh(Tt / ds[:, None] / ds[None, :]).clamp_min(1e-30).cpu().numpy())[::-1]
            # inertia-refined boxes: E with p positive, q = k - p negative eigenvalues => b_{i+q} <= a_i <= b_{i-p}
            # (reachable exactly: synthetic check, residual <= 6e-5); Weyl's box is the loose union bound
            def box(p_):
                q_ = k - p_
                lo = np.concatenate([b[q_:], np.full(q_, 1e-12)]) if q_ else b.copy()
                hi = np.concatenate([np.full(p_, np.inf), b[:d - p_]]) if p_ else b.copy()
                return lo, hi
            ps = sorted(set(list(range(0, k + 1, max(1, k // 64))) + [k]))
            bw, pw = min((clip_opt(*box(p_), jw, n_grid=40, zooms=2)[0], p_) for p_ in ps)
            lo_, hi_ = box(pw)
            _, zstar = clip_opt(lo_, hi_, jw, n_grid=40, zooms=3)
            a_opt = np.clip(zstar, lo_, hi_)
            # finite r: the deterministic equivalent (14-60 s per call at d = 2048-8192) only at the surrogate optimum
            bT = polar_deteq_T(np.maximum(a_opt, 1e-12), a.r).J
            zw, zT = pw, zstar
            Ut, Kt = eig_init(Tt, ds, k, "top")
            cand = {"diag": (ds, U.double(), torch.ones(k, dtype=torch.float64, device=dev)), "polon": (ds, U.double(), K.double()),
                    "eigtop": (ds, Ut, Kt)}
            best_z = min(((jw(A_spec(Tt, *filler_form(ds, Ut, Kt, z))), z) for z in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)))
            row = dict(layer=L, module=mod, side=side, d=d, k=k, bound_w=float(bw), bound_T=float(bT), z_w=float(zw), z_T=float(zT),
                       eigtop_zbest_w=float(best_z[0]), eigtop_zbest=float(best_z[1]),
                       polon_T=float(polar_deteq_T(A_spec(Tt, *cand["polon"]), a.r).J),
                       **{f"{n}_w": float(jw(A_spec(Tt, *f))) for n, f in cand.items()})
            m = meas.get((L, mod, side))
            if m:
                row.update(meas_polon=m["polon"], meas_oracle_q=m["oracle_q"], meas_oracle_hind=m["oracle_hind"], meas_diag=m["diag"])
            rows.append(row)
            print(json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in row.items()}), flush=True)
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump(rows, open(a.out, "w"), indent=1)
    print(f"SPECTRAL_BOUND_OK rows {len(rows)}", flush=True)


if __name__ == "__main__":
    main()

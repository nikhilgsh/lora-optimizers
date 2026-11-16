"""Do a few input (output) coordinates dominate the LoRA momentum, and does that distort the polar step?

For each A-factor momentum M (r x d_in) in a DiMuon checkpoint (B: d_out x r, transposed to r x d_out):
  e_j       = ||M[:, j]||^2, the coordinate energy
  ell_j     = squared norm of column j of polar(M) = diagonal of the projector onto M's row space (sums to r)
  ell_dm_j  = the same for DiMuon's inner input polar(M diag(e/max e + 1e-4)^(-1/4))
Reported per factor: max e / median e, share of sum e in the top 1% of coordinates, coordinate participation
(sum e)^2 / sum e^2 / d, share of sum ell in those top-1% coordinates (uniform = 0.01), and the same for ell_dm.
Usage: python scripts/analysis/momentum_column_outliers.py <optimizer.safetensors> <out.json>
"""
import json
import statistics
import sys

import torch
from safetensors import safe_open


def lev(M):
    _, _, Vh = torch.linalg.svd(M, full_matrices=False)
    return (Vh ** 2).sum(0)


def main(path, out):
    f = safe_open(path, "pt")
    rows = []
    for k in f.keys():
        M = f.get_tensor(k).double()
        if M.ndim != 2:
            continue
        r = min(M.shape)
        side = "A_in" if M.shape[0] == r else "B_out"
        if side == "B_out":
            M = M.T
        d = M.shape[1]
        if d <= r:
            continue
        e = (M ** 2).sum(0)
        top = torch.argsort(e, descending=True)[: max(1, d // 100)]
        ell = lev(M)
        cond = (e / e.max() + 1e-4) ** -0.25
        ell_dm = lev(M * cond)
        rows.append(dict(name=k, side=side, d=d, max_over_median=(e.max() / e.median()).item(),
                         top1pct_energy=(e[top].sum() / e.sum()).item(),
                         coord_pr=(e.sum() ** 2 / (e ** 2).sum() / d).item(),
                         top1pct_leverage=(ell[top].sum() / ell.sum()).item(),
                         top1pct_leverage_dimuon=(ell_dm[top].sum() / ell_dm.sum()).item(),
                         r_over_d=r / d))
    json.dump(rows, open(out, "w"), indent=1)
    cols = ["max_over_median", "top1pct_energy", "coord_pr", "top1pct_leverage", "top1pct_leverage_dimuon", "r_over_d"]
    for side in ["A_in", "B_out"]:
        for d in sorted({x["d"] for x in rows if x["side"] == side}):
            sel = [x for x in rows if x["side"] == side and x["d"] == d]
            med = {c: statistics.median(x[c] for x in sel) for c in cols}
            mx = max(x["max_over_median"] for x in sel)
            print(f"{side:5s} d={d:<5d} n={len(sel):<3d} " + " ".join(f"{c}={med[c]:.3g}" for c in cols)
                  + f" max(max_over_median)={mx:.3g}")


if __name__ == "__main__":
    main(*sys.argv[1:])

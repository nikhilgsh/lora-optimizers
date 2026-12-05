"""Is PoLoRA's query subspace temporally compressible? Reads --dump_query_* output.

For each LoRA pair and side, with X_t in {Z_t = Q^-1 M_tᵀ (d x r), F_t (Aᵀ or B),
M_t (momentum, d x r)} saved every few steps:

  union     stack [X_t0, ..., X_t0+H] (d x r*n), SVD, and report the number of
            left singular directions holding 90 / 95 / 99% of the Frobenius
            energy, raw and with each X_t normalized to unit Frobenius norm
            (so a few large steps cannot make the span look small).
  forward   basis U_k = top-k left singular vectors of the first --fit_steps of
            dumps; on every later dump, miss_k = ||(I - U Uᵀ) X_t||_F / ||X_t||_F.
            This is what a stale O(d k) state would fail to capture.
"""
import argparse
import glob
import json
import os

import torch


def energy_dims(X, fracs=(0.9, 0.95, 0.99)):
    s = torch.linalg.svdvals(X)
    c = torch.cumsum(s.square(), 0) / s.square().sum()
    return {f"k{int(f*100)}": int((c < f).sum()) + 1 for f in fracs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump_dir", required=True)
    ap.add_argument("--windows", default="50,100,300", help="window lengths in steps")
    ap.add_argument("--fit_steps", type=int, default=100)
    ap.add_argument("--ks", default="256,512,1024")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    files = sorted(glob.glob(os.path.join(a.dump_dir, "step_*.pt")))
    dumps = [torch.load(f, map_location="cpu") for f in files]
    steps = [d["step"] for d in dumps]
    every = steps[1] - steps[0]
    ks = [int(x) for x in a.ks.split(",")]
    rows = []
    for i in dumps[0]["pairs"]:
        row = {"pair": i, "steps": [steps[0], steps[-1]], "every": every}
        for side in ("A", "B"):
            pieces = {
                "Z": [d["pairs"][i][f"Z_{side}"] for d in dumps],
                "M": [d["pairs"][i][f"M_{side}"].T if side == "A" else d["pairs"][i][f"M_{side}"] for d in dumps],
                "F": [d["pairs"][i]["A"].T if side == "A" else d["pairs"][i]["B"] for d in dumps],
            }
            row[f"{side}_d"] = pieces["Z"][0].shape[0]
            for name, Xs in pieces.items():
                Xs = [x.to(dev).float() for x in Xs]
                for H in [int(x) for x in a.windows.split(",")]:
                    n = min(len(Xs), H // every + 1)
                    raw = torch.cat(Xs[:n], 1)
                    nrm = torch.cat([x / x.norm().clamp_min(1e-30) for x in Xs[:n]], 1)
                    for tag, X in (("raw", raw), ("norm", nrm)):
                        for kk, v in energy_dims(X).items():
                            row[f"{side}_{name}_H{H}_{tag}_{kk}"] = v
                nfit = a.fit_steps // every + 1
                U, _, _ = torch.linalg.svd(torch.cat([x / x.norm() for x in Xs[:nfit]], 1), full_matrices=False)
                later = Xs[nfit:]
                for k in ks:
                    if k >= U.shape[0] or not later:
                        continue
                    Uk = U[:, :k]
                    miss = [((x - Uk @ (Uk.T @ x)).norm() / x.norm()).item() for x in later]
                    row[f"{side}_{name}_miss_k{k}_mean"] = sum(miss) / len(miss)
                    row[f"{side}_{name}_miss_k{k}_last"] = miss[-1]
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), steps=steps, rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

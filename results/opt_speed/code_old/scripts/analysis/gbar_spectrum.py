"""Small-stable-rank test of the rank-free mean energy ||gbar||^2 (docs/notes/sstar_rank_invariance.md §8, Llama, S=0.036).

The omega probes (lora_playground/assumption_ema.py accum) saved per group the sum over its draws of the dense gradient
G_i of every adapted matrix (key "SGd"). For one rank this script forms two independent half means, gbar_A from groups
0-3 and gbar_B from groups 4-7, and per matrix:
  E_tot    = <gbar_A, gbar_B>                       unbiased estimate of ||gbar_i||^2 (draw noise cancels)
  E_top(k) = <P_k gbar_A Q_k, gbar_B>  for k in 1, 4, 16, with P_k, Q_k the top-k left/right singular subspaces of
             gbar_A: unbiased energy of gbar_B inside the top-k directions found on the other half
and saves the top-4 singular vectors of the full mean, for overlaps between ranks.

Usage: python scripts/analysis/gbar_spectrum.py --groups <dir with group0..7.pt> --out <json>
"""
import argparse
import json
import os

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vecs", default=None, help="path for the top-4 singular vectors (.pt)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    halves = {"A": range(0, 4), "B": range(4, 8)}
    sums, counts, names = {}, {}, None
    for h, gs in halves.items():
        tot, n = None, 0
        for g in gs:
            b = torch.load(os.path.join(a.groups, f"group{g}.pt"), map_location="cpu", mmap=True, weights_only=False)
            names = b["names"]; n += b["n"]
            S = [t.float() for t in b["SGd"]]
            tot = S if tot is None else [x + y for x, y in zip(tot, S)]
            del b
            print(f"loaded group {g}", flush=True)
        sums[h], counts[h] = tot, n
    rows, vecs = [], {}
    for i, nm in enumerate(names):
        A = (sums["A"][i] / counts["A"]).to(dev).double(); B = (sums["B"][i] / counts["B"]).to(dev).double()
        U, s, Vh = torch.linalg.svd(A, full_matrices=False)
        rec = {"name": nm, "shape": list(A.shape), "E_tot": (A * B).sum().item()}
        for k in (1, 4, 16):
            Uk, Vk = U[:, :k], Vh[:k].T
            rec[f"E_top{k}"] = ((Uk.T @ A @ Vk) * (Uk.T @ B @ Vk)).sum().item()
        M = (A * counts["A"] + B * counts["B"]) / (counts["A"] + counts["B"])
        Um, sm, Vm = torch.linalg.svd(M, full_matrices=False)
        rec["sv_top16"] = sm[:16].tolist()
        vecs[nm] = (Um[:, :4].float().cpu(), Vm[:4].float().cpu())
        rows.append(rec)
    tot = {k: sum(r[k] for r in rows) for k in ("E_tot", "E_top1", "E_top4", "E_top16")}
    json.dump({"groups": a.groups, "n": counts, "totals": tot, "per_matrix": rows}, open(a.out, "w"), indent=1)
    if a.vecs:
        torch.save(vecs, a.vecs)
    print("totals", {k: round(v, 6) for k, v in tot.items()},
          "share top1/top4/top16", [round(tot[k] / tot["E_tot"], 3) for k in ("E_top1", "E_top4", "E_top16")])
    print("GBAR_SPECTRUM_OK", a.out)


if __name__ == "__main__":
    main()

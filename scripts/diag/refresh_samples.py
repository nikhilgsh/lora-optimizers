"""How many fresh curvature samples does a metric refresh need?

From a --dump_stream_dir recording (exact per-step EMA inputs), rebuild the
dense metric Q_T = b Q_{T-1} + (1-b) H_t, H_t = g_Aᵀ C_B⁻¹ g_A / r (A side;
B side g_B C_A⁻¹ g_Bᵀ / r), at the last recorded step T. Score, against
damp(Q_T) (structure_kl.damp):
  fresh{s}  damp(mean of the last s samples H_t) -- a refresh that rebuilds the
            metric from s new samples only
  stale     damp(Q at the first recorded step) -- the metric a refresh made
            len(stream) steps earlier would still be using (training calibration:
            a 500-step-old metric kept the gain)
Reported: closed = 1 - KL/KL_diag (head_tail.kl_best_scale), and lambda_max /
lambda_min of the relative spectrum (structured_rotation.tails).
"""
import argparse
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from structure_kl import damp, logdet  # noqa: E402
from structured_rotation import tails  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402

MODS = ["q", "k", "v", "o", "gate", "up", "down"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream_dir", required=True)
    ap.add_argument("--ss", default="1,2,5,10,20,50,100,200")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    files = sorted(glob.glob(os.path.join(a.stream_dir, "step_*.pt")))
    ss = [int(x) for x in a.ss.split(",") if int(x) <= len(files)]
    first = torch.load(files[0], map_location="cpu")
    beta = first["curvature_beta"]
    keys = [(i, s) for i in sorted(first["pairs"]) for s in ("A", "B")]
    Q = {k: first["pairs"][k[0]][f"Cd_{k[1]}_before"].to(dev).float() for k in keys}
    Q0 = {k: v.clone() for k, v in Q.items()}

    def sample(rec, side):
        if side == "A":
            g, Ci = rec["gA"].to(dev).float(), rec["CBinv"].to(dev).float()
            return g.T @ Ci @ g / Ci.shape[0]
        g, Ci = rec["gB"].to(dev).float(), rec["CAinv"].to(dev).float()
        return g @ Ci @ g.T / Ci.shape[0]

    for f in files:                              # pass 1: the EMA truth at the last step
        recs = torch.load(f, map_location="cpu")["pairs"]
        for k in keys:
            Q[k].mul_(beta).add_(sample(recs[k[0]], k[1]), alpha=1 - beta)
    # pass 2: newest first, a running sum snapshotted at each s (never all samples at once)
    run = {k: torch.zeros_like(Q[k]) for k in keys}
    snap = {k: {} for k in keys}
    for c, f in enumerate(reversed(files[-max(ss):]), start=1):
        recs = torch.load(f, map_location="cpu")["pairs"]
        for k in keys:
            run[k].add_(sample(recs[k[0]], k[1]))
            if c in ss:
                snap[k][c] = run[k] / c
    del run
    rows = []
    for k in keys:
        T = damp(Q[k], a.delta)
        ldQ = logdet(T)
        kd = kl_best_scale(T, torch.diag(T.diagonal()), ldQ)
        row = {"pair": k[0], "module": MODS[k[0] % 7], "side": k[1], "d": T.shape[0], "steps": len(files)}
        fits = {"stale": damp(Q0[k], a.delta)}
        for s in ss:
            fits[f"fresh{s}"] = damp(snap[k][s], a.delta)
        for n, S in fits.items():
            row[f"{n}_closed"] = 1 - kl_best_scale(T, S, ldQ) / kd
            row[f"{n}_hi"], row[f"{n}_lo"] = tails(T, 0.5 * (S + S.T))
        rows.append(row)
        print(json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

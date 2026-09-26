"""Summarize kron_headroom.py outputs: held-out NLL gaps in nats per gradient entry.

Each model is taken at its best damping δ on the held-out set (3 candidates).
Columns (all held-out NLL differences, positive = the first model is worse):
  curv    identity  - diag_obs    what the method's diagonal buys over no curvature
  diagA   diag_obs  - dense_obs   diagonal restriction, same factor-gradient estimator
  obs     dense_obs - dense_full  observing Σ̄ only through g_A, g_B
  diagB   diag_full - dense_full  diagonal restriction, full-G estimator
  frac    (diag_obs - dense_full) / (identity - dense_full)   share of the reachable
          KL reduction the method's diagonal leaves on the table
"""
import json
import sys
from collections import defaultdict

MODELS = ("identity", "diag_trained", "diag_obs", "dense_obs", "diag_full", "dense_full")


def best(rows, key):
    return min(r[f"{key}_eval"] for r in rows)


def main(paths):
    for path in paths:
        d = json.load(open(path))
        by_mod = defaultdict(list)
        for r in d["results"]:
            by_mod[r["module"]].append(r)
        print(f"\n{path}  (n_fit={d['args']['n_fit']}, n_eval={d['args']['n_eval']})")
        print(f"{'module':34s} {'curv':>7s} {'diagA':>7s} {'obs':>7s} {'diagB':>7s} {'frac':>6s}")
        agg = defaultdict(list)
        for mod, rows in by_mod.items():
            b = {k: best(rows, k) for k in MODELS}
            row = dict(curv=b["identity"] - b["diag_obs"],
                       diagA=b["diag_obs"] - b["dense_obs"],
                       obs=b["dense_obs"] - b["dense_full"],
                       diagB=b["diag_full"] - b["dense_full"],
                       frac=(b["diag_obs"] - b["dense_full"]) / (b["identity"] - b["dense_full"]))
            short = mod.replace("base_model.model.model.", "").replace("[default]", "")
            print(f"{short:34s} " + " ".join(f"{row[k]:7.3f}" for k in ("curv", "diagA", "obs", "diagB"))
                  + f" {row['frac']:6.2f}")
            kind = short.split(".")[-1]
            for k, v in row.items():
                agg[(kind, k)].append(v)
        print("mean by module type:")
        for kind in sorted({k for k, _ in agg}):
            print(f"  {kind:10s} " + " ".join(
                f"{k}={sum(agg[(kind, k)]) / len(agg[(kind, k)]):.3f}"
                for k in ("curv", "diagA", "obs", "diagB", "frac")))


if __name__ == "__main__":
    main(sys.argv[1:])

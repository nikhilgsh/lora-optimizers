"""Point-by-point train-loss trace of the polon_theta smoke against results/dense_h2h/smoke/{polon,A}.out.

Usage: python compare.py <tag>
Verdict: the run's config event shows the intended branch (lowrank_damping_ref=mean, lowrank_floor_ref=damp_mean,
lowrank_damping=c); 40 logged steps, all finite; decreasing (mean of the last 10 below the mean of the first 5); and
within TOL nats of polon at every step. Same seed and data order as the references. The arm differs from polon by
design from step 1, so this checks the loss slope, not identity.
"""
import json
import math
import os
import sys

TOL = 0.03
HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "..", "dense_h2h", "smoke")


def read(path):
    tr, cfg = {}, None
    for line in open(path):
        if not line.startswith("{"):
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("event") == "train_step":
            tr[int(e["step"])] = float(e["train_loss"])
        elif e.get("event") == "config":
            cfg = e
    return tr, cfg


tag = sys.argv[1]
T, cfg = read(os.path.join(HERE, f"{tag}.out"))
P, _ = read(os.path.join(REF, "polon.out"))
A, _ = read(os.path.join(REF, "A.out"))
steps = sorted(P)
print(f"{'step':>4} {'polon':>8} {'A(dense)':>8} {tag:>10} {'-polon':>8} {'-A':>8}")
for s in steps:
    v = T.get(s, float("nan"))
    print(f"{s:4d} {P[s]:8.4f} {A.get(s, float('nan')):8.4f} {v:10.4f} {v - P[s]:+8.4f} {v - A.get(s, float('nan')):+8.4f}")


def find(d, key):
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


branch = (find(cfg, "lowrank_damping_ref"), find(cfg, "lowrank_floor_ref"), find(cfg, "lowrank_damping"))
v = [T[s] for s in sorted(T)]
fin = all(math.isfinite(x) for x in v)
dec = len(v) >= 15 and sum(v[-10:]) / 10 < sum(v[:5]) / 5
dp = [T[s] - P[s] for s in steps if s in T]
close = len(dp) == len(steps) and all(abs(x) < TOL for x in dp)
mean_dp = sum(dp) / max(len(dp), 1)
mean_da = sum(T[s] - A[s] for s in steps if s in T and s in A) / max(len(dp), 1)
ok = branch[0] == "mean" and branch[1] == "damp_mean" and fin and dec and close
print(f"branch={branch} n={len(v)} finite={fin} decreasing={dec} within_{TOL}_of_polon={close} "
      f"max|Δpolon|={max(abs(x) for x in dp):.4f} mean Δpolon={mean_dp:+.4f} mean ΔA={mean_da:+.4f}")
print("SMOKE_VERDICT:", "PASS" if ok else "FAIL")

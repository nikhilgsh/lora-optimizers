"""Point-by-point train-loss traces of the dense_h2h smoke arms vs polon, timing, memory, δ_eff; prints a verdict.

Usage: python compare.py <smoke dir> polon A D
Verdict (from step 0, same data order, same seed): every arm's trace is finite, decreases (mean of the last 10
logged losses below the first 5), and stays within TOL of polon's at every logged step (the arms differ from polon by
design: δ_eff vs δ from step 1, the dense C from the first refresh, so this is a slope check, not an identity check).
δ_eff: finite, > 0, equal to c · mean / max of the refresh's Td to fp32 rounding.
"""
import json
import math
import os
import sys

TOL = 0.15      # nats, per logged point: a broken step (wrong sign, overscale) separates by >> this within 40 steps

d, arms = sys.argv[1], sys.argv[2:]


def trace(tag):
    out = {}
    for line in open(os.path.join(d, f"{tag}.out")):
        if not line.startswith("{"):
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get("event") == "train_step":
            out[int(e["step"])] = float(e["train_loss"])
    return out


def prof(tag):
    p = json.load(open(os.path.join(d, f"{tag}.prof.json")))
    st = p["steps"]
    steady = [r["wall"] for r in st if "wall" in r and "lowrank_refresh" in r and r["lowrank_refresh"] < 1e-3]
    opt = [r["opt"] for r in st if r.get("lowrank_refresh", 0) < 1e-3 and r["step"] > 2]
    ref = [r["lowrank_refresh"] for r in st if r.get("lowrank_refresh", 0) >= 1e-3]
    dref = [r.get("dense_refresh", 0.0) for r in st if r.get("lowrank_refresh", 0) >= 1e-3]
    return dict(wall=sorted(steady)[len(steady) // 2] if steady else float("nan"),
                opt=sorted(opt)[len(opt) // 2] if opt else float("nan"),
                refresh=max(ref) if ref else 0.0, dense_refresh=max(dref) if dref else 0.0,
                peak_gb=max(r["peak_gb"] for r in st), dde=p["dde"])


T = {a: trace(a) for a in arms}
P = {a: prof(a) for a in arms}
ok = True
base = arms[0]
steps = sorted(T[base])
print("step " + " ".join(f"{a:>9s}" for a in arms) + "  " + " ".join(f"{a}-{base:>5s}" for a in arms[1:]))
for s in steps:
    row = [T[a].get(s, float("nan")) for a in arms]
    print(f"{s:4d} " + " ".join(f"{v:9.4f}" for v in row) + "  " + " ".join(f"{v - row[0]:+9.4f}" for v in row[1:]))
for a in arms:
    v = [T[a][s] for s in sorted(T[a])]
    fin = all(math.isfinite(x) for x in v)
    dec = len(v) >= 15 and sum(v[-10:]) / 10 < sum(v[:5]) / 5
    close = all(abs(T[a][s] - T[base][s]) < TOL for s in steps if s in T[a])
    n = len([s for s in steps if s in T[a]])
    good = fin and dec and close and n == len(steps)
    ok &= good
    pr = P[a]
    print(f"{a}: n={n} finite={fin} decreasing={dec} within_{TOL}_of_{base}={close}  wall_median={pr['wall']:.3f}s "
          f"opt_median={pr['opt']:.3f}s refresh_max={pr['refresh']:.1f}s dense_refresh={pr['dense_refresh']:.1f}s "
          f"peak={pr['peak_gb']:.1f}GB")
    if pr["dde"]:
        r = pr["dde"]
        rel = max(abs(x["dde"] - x["c_mean_over_max"]) / x["c_mean_over_max"] for x in r)
        pos = all(math.isfinite(x["dde"]) and x["dde"] > 0 for x in r)
        by = {}
        for x in r:
            by.setdefault(x["d"], []).append(x["dde"])
        print(f"   δ_eff: {len(r)} side-refreshes, finite&>0={pos}, max rel dev from c·mean/max={rel:.1e}; "
              + ", ".join(f"d={k}: min {min(v):.2e} med {sorted(v)[len(v) // 2]:.2e} max {max(v):.2e}"
                          for k, v in sorted(by.items())))
        ok &= pos and rel < 1e-5
print("SMOKE_VERDICT:", "PASS" if ok else "FAIL")

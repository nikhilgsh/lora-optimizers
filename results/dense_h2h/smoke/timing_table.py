"""Timing summary of profile_run.py records: python timing_table.py <prof.json>...

wall = end of optimizer step t-1 to end of step t (forward/backward + optimizer), median over non-refresh steps > 2;
opt = optimizer.step, median over the same steps; observe = `_lowrank_observe` (sketch + dense EMA) median;
refresh = `_lowrank_refresh` at the refresh step, split into dense_refresh (eigh path) and refit (polon's refit);
amortized at production cadence 200: refresh / 200.
"""
import json
import sys


def med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


print(f"{'run':28s} {'wall':>7s} {'opt':>7s} {'observe':>8s} {'refresh':>8s} {'dense_ref':>9s} {'refit':>7s} "
      f"{'ref/200':>8s} {'peak_GB':>8s} {'n':>3s}")
for f in sys.argv[1:]:
    st = json.load(open(f))["steps"]
    ss = [r for r in st if r["step"] > 2 and r.get("lowrank_refresh", 0) < 1e-3 and "wall" in r]
    rf = [r for r in st if r.get("lowrank_refresh", 0) >= 1e-3]
    R = max((r["lowrank_refresh"] for r in rf), default=0.0)
    DR = max((r.get("dense_refresh", 0.0) for r in rf), default=0.0)
    RM = max((r.get("refresh_members", 0.0) for r in rf), default=0.0)
    print(f"{f.split('/')[-1].replace('.prof.json', ''):28s} {med([r['wall'] for r in ss]):7.3f} "
          f"{med([r['opt'] for r in ss]):7.3f} {med([r.get('lowrank_observe', float('nan')) for r in ss]):8.3f} "
          f"{R:8.2f} {DR:9.2f} {RM:7.2f} {R / 200:8.3f} {max(r['peak_gb'] for r in st):8.1f} {len(ss):3d}")

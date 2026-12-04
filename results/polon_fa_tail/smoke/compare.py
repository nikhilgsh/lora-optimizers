"""Point-by-point train-loss traces of the FA-tail smoke: polon, polon-θ (theta_mean) and fa_tail, all run here on one
card by smoke_cell.sh (same seed and data order).

Usage: python compare.py [prefix]   (tags <prefix>polon, <prefix>theta_mean, <prefix>fa_tail; e.g. bw_ for the Blackwell rerun)
Verdict (fa_tail): the config event shows the intended branch (lowrank_damping_ref=mean, lowrank_floor_ref=fa_tail,
lowrank_fa_tail=True); 40 logged steps, all finite; decreasing (mean of the last 10 below the mean of the first 5);
within TOL nats of polon at every step; one fa_tail_refresh event per side width at each refresh (steps 20, 40) with
min Ψ/θ >= 1. The arm differs from polon by design from step 1, so this checks the loss slope, not identity.
s/step = median wall of steps 3-40 except refresh steps (profile_run.py "wall").
"""
import json
import math
import os
import statistics
import sys

TOL = 0.03
HERE = os.path.dirname(os.path.abspath(__file__))


def read(tag):
    tr, cfg, fa = {}, None, []
    for line in open(os.path.join(HERE, f"{tag}.out")):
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
        elif e.get("event") == "fa_tail_refresh":
            fa.append(e)
    return tr, cfg, fa


def sps(tag):
    rec = json.load(open(os.path.join(HERE, f"{tag}.prof.json")))
    w = [r["wall"] for r in rec["steps"] if "wall" in r and r["step"] >= 3 and r["step"] % 20 != 0]
    return statistics.median(w)


def find(d, key):
    if isinstance(d, dict):
        if key in d:
            return d[key]
        for v in d.values():
            r = find(v, key)
            if r is not None:
                return r
    return None


PRE = sys.argv[1] if len(sys.argv) > 1 else ""
P, _, _ = read(PRE + "polon")
H, _, _ = read(PRE + "theta_mean")
F, cfg, fa = read(PRE + "fa_tail")
steps = sorted(P)
print(f"{'step':>4} {'polon':>8} {'polon-θ':>8} {'fa_tail':>8} {'fa-polon':>9} {'fa-θ':>8}")
for s in steps:
    f, h = F.get(s, float("nan")), H.get(s, float("nan"))
    print(f"{s:4d} {P[s]:8.4f} {h:8.4f} {f:8.4f} {f - P[s]:+9.4f} {f - h:+8.4f}")
for e in fa:
    print("fa_tail_refresh", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in e.items() if k != "event"})
branch = (find(cfg, "lowrank_damping_ref"), find(cfg, "lowrank_floor_ref"), find(cfg, "lowrank_fa_tail"))
v = [F[s] for s in sorted(F)]
fin = len(v) == 40 and all(math.isfinite(x) for x in v)
dec = len(v) >= 15 and sum(v[-10:]) / 10 < sum(v[:5]) / 5
dp = [F[s] - P[s] for s in steps if s in F]
close = len(dp) == len(steps) and all(abs(x) < TOL for x in dp)
ev_ok = {e["step"] for e in fa} == {20, 40} and all(e["psi_min_over_theta"] >= 1 - 1e-5 for e in fa)
mean_dh = sum(F[s] - H[s] for s in steps if s in F and s in H) / max(len(dp), 1)
t = {tag: sps(PRE + tag) for tag in ("polon", "theta_mean", "fa_tail")}
print(f"s/step (median wall, non-refresh steps 3-40): " + ", ".join(f"{k} {x:.3f}" for k, x in t.items())
      + f"; fa_tail / polon = {t['fa_tail'] / t['polon']:.3f}")
ok = branch == ("mean", "fa_tail", True) and fin and dec and close and ev_ok
print(f"branch={branch} n={len(v)} finite={fin} decreasing={dec} within_{TOL}_of_polon={close} refresh_events_ok={ev_ok} "
      f"max|Δpolon|={max(abs(x) for x in dp):.4f} mean Δpolon={sum(dp) / len(dp):+.4f} mean Δθ={mean_dh:+.4f}")
print("SMOKE_VERDICT:", "PASS" if ok else "FAIL")

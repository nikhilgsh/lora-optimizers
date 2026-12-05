"""Per-step stats of recipe_vs_dimuon_timing.py runs (raw_perf): median synced step_sec and optimizer.step time
over steps > WARMUP, excluding Nystrom refresh steps, and the per-step train loss trace.

  python scripts/bench/perf_fixes_stats.py results/timing/raw_perf before after
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

WARMUP = 7
REFRESH_MIN_SEC = 5e-3


def stats(path: Path):
    ev = [json.loads(l) for l in path.read_text().splitlines() if l.startswith("{")]
    t = [e for e in ev if e.get("event") == "optim_step_time" and e["step"] > WARMUP
         and e["refresh_sec"] <= REFRESH_MIN_SEC]
    loss = {e["step"]: e["train_loss"] for e in ev if e.get("event") == "train_step"}
    return {"n": len(t), "step_ms": 1e3 * statistics.median(e["step_sec"] for e in t),
            "optim_ms": 1e3 * statistics.median(e["optim_sec"] for e in t),
            "steps": (min(e["step"] for e in t), max(e["step"] for e in t)), "loss": loss}


def main():
    root, tags = Path(sys.argv[1]), sys.argv[2:]
    S = {}
    for tag in tags:
        for arm in ("recipe_b16", "dimuon_b16"):
            p = root / f"{arm}_{tag}.out"
            if p.exists():
                try:
                    S[(arm, tag)] = stats(p)
                except statistics.StatisticsError:      # run still in its warmup
                    pass
    print(f"{'arm':<12} {'tag':<14} {'n':>3} {'steps':>8} {'step ms':>9} {'optim ms':>9}")
    for (arm, tag), r in S.items():
        print(f"{arm:<12} {tag:<14} {r['n']:>3} {r['steps'][0]:>3}-{r['steps'][1]:<4} {r['step_ms']:>9.1f} {r['optim_ms']:>9.1f}")
    for tag in tags:
        if ("recipe_b16", tag) in S and ("dimuon_b16", tag) in S:
            g = S[("recipe_b16", tag)]["step_ms"] - S[("dimuon_b16", tag)]["step_ms"]
            print(f"gap recipe - DiMuon [{tag}]: {g:+.1f} ms/step")
    for arm in ("recipe_b16", "dimuon_b16"):
        ls = {tag: S[(arm, tag)]["loss"] for tag in tags if (arm, tag) in S}
        if len(ls) > 1:
            steps = sorted(set.intersection(*(set(v) for v in ls.values())))
            print(f"{arm} train loss: " + "; ".join(
                f"{s}: " + "/".join(f"{ls[t][s]:.5f}" for t in ls) for s in steps))


if __name__ == "__main__":
    main()

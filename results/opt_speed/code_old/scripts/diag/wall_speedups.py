"""Wall-clock speedup vs AdamW for the diag + low-rank PoLoRA arms.

wall = step speedup (best lr, 9000 steps, `rotdiag_speedups.step_speedups`) x AdamW s/step /
arm s/step, both step times from ONE benchmark job (`slurm_pending/bench_lowrank_*_v4`:
same card, production flags, steps 100-300 so the step-200 refresh is included), via
`lora_playground.leaderboard.wall_speedup_from_frac`. AdamW's own step speedup is 1 by
definition (the target is its final loss).

    python scripts/diag/wall_speedups.py results/bench/lowrank_h100_v4
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic script
from rotdiag_speedups import step_speedups  # noqa: E402

from lora_playground.leaderboard import wall_speedup_from_frac
from lora_playground.timing import steady_state_s_per_step

# benchmark log -> (training arm whose step speedup it pairs with, note when not an exact match)
PAIRS = {
    "adamw": (None, ""),
    "diag": ("diagonal PoLoRA", ""),
    "k64_r200_compact": ("kl-lowrank k=64 ref50", "step speedup from k=64 refresh 50 fp32 (no ref200 compact run)"),
    "k256_r200_fp32": ("kl-lowrank k=256 ref200", ""),
    "k256_r200_compact": ("kl-lowrank k=256 ref200 compact", ""),
    "k512_r200_compact": ("kl-lowrank k=512 ref200 compact", ""),
    "k1024_r200_compact": ("kl-lowrank k=1024 ref200 compact", ""),
    "k2048_r200_compact": ("kl-lowrank k=2048 ref200 compact", ""),
    "dense_le2048": ("dense P, Q on sides <= 2048 only (refresh 50)", "one lr (3e-2) trained"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench_dir", type=Path)
    ap.add_argument("--lo", type=int, default=100)
    ap.add_argument("--hi", type=int, default=300)
    a = ap.parse_args()
    table = step_speedups()
    t = {}
    for name in PAIRS:
        f = a.bench_dir / f"{name}.log"
        if f.exists():
            try:
                t[name] = steady_state_s_per_step(f, a.lo, a.hi)
            except ValueError:
                pass
    if "adamw" not in t:
        raise SystemExit(f"{a.bench_dir}: no finished AdamW arm")
    gpu = (a.bench_dir / "gpu.txt").read_text().strip() if (a.bench_dir / "gpu.txt").exists() else "?"
    print(f"{a.bench_dir} ({gpu}); AdamW {t['adamw']:.3f} s/step")
    print(f"{'arm':20s} {'s/step':>7s} {'vs AdamW':>9s} {'step speedup':>13s} {'wall speedup':>13s}  note")
    for name, (arm, note) in PAIRS.items():
        if name not in t:
            continue
        if arm is None:
            best = (1.0, None)
        else:
            cells = table.get(arm, {})
            best = max(((s, lr) for lr, (s, _) in cells.items() if s == s), default=(float("nan"), None))
        wall = wall_speedup_from_frac(1.0 / best[0], t[name], t["adamw"]) if best[0] == best[0] else float("nan")
        lr = f" @ lr {best[1]:g}" if best[1] is not None else ""
        print(f"{name:20s} {t[name]:7.3f} {100 * (t[name] / t['adamw'] - 1):+8.1f}% "
              f"{best[0]:12.2f}x {wall:12.2f}x  {note}{lr}")


if __name__ == "__main__":
    main()

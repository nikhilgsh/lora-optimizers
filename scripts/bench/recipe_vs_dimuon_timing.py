"""Per-step wall time and optimizer.step share: Nystrom recipe vs DiMuon, B16 / B128, one GPU.

Each cell re-runs its PRODUCTION command (read from the `config` event of the production log,
so every flag is copied, not retyped) through train_lora.py, with only these overrides:
  * --checkpoint_dir / --resume_from / --checkpoint_keep_last / --checkpoint_every dropped
    (no checkpoint is written or resumed; production writes none in the timed window either);
  * --halt_after_step N  (max_steps, hence the linear lr schedule, stays the production one);
  * --optim_step_timing (+ optional --optim_step_profile_steps) -- lora_playground/optim_step_timing.py.
Cells run sequentially in one process tree, never concurrently on the card.

  python scripts/bench/recipe_vs_dimuon_timing.py run --out_dir results/timing/raw
  python scripts/bench/recipe_vs_dimuon_timing.py report --out_dir results/timing/raw
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

from ml_utils.rootdir import setup_root

ROOT = Path(setup_root(__file__))

# (cell, production log, halt step, profiled optimizer steps)
CELLS = [
    ("dimuon_b16", "logs/lin0_dimuon_llama32_openmath_r256/run_info/logs/log_1.out", 60, "30,31"),
    ("recipe_b16", "logs/mfro_lowrank_lin0_onesided_k256_llama32_openmath_r256_b16/run_info/logs/log_0.out",
     210, "30,31"),
    ("recipe_b128", "logs/mfro_lowrank_lin0_onesided_k256_llama32_openmath_r256_b128/run_info/logs/log_0.out",
     45, "30"),
    ("dimuon_b128", "logs/bsz_dimuon_lin0_llama32_openmath_r256_b128/run_info/logs/log_1.out", 45, "30"),
]
DROP_WITH_VALUE = {"--checkpoint_dir", "--resume_from", "--checkpoint_keep_last", "--checkpoint_every"}
WARMUP_STEPS = 5          # steps 1..5 carry compile / autotune; excluded


def events(path):
    out = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def production_argv(log):
    cfg = next(e for e in events(ROOT / log) if e.get("event") == "config")
    toks = shlex.split(cfg["command"])
    assert toks[0].endswith("train_lora.py"), toks[0]
    argv, i = [], 1
    while i < len(toks):
        if toks[i] in DROP_WITH_VALUE:
            i += 2
            continue
        argv.append(toks[i])
        i += 1
    return argv, cfg


def run(out_dir: Path, only: list[str]):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, log, halt, prof in CELLS:
        if only and name not in only:
            continue
        argv, _ = production_argv(log)
        argv += ["--halt_after_step", str(halt), "--optim_step_timing",
                 "--optim_step_profile_steps", prof,
                 "--optim_step_profile_out", str(out_dir / f"{name}.profile.txt")]
        (out_dir / f"{name}.profile.txt").unlink(missing_ok=True)
        cmd = [sys.executable, "-u", "train_lora.py", *argv]
        print(f"[{name}] {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
        env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=f"/tmp/inductor_{os.environ.get('USER', 'u')}_{name}")
        with open(out_dir / f"{name}.out", "w") as fo, open(out_dir / f"{name}.err", "w") as fe:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=fo, stderr=fe, env=env)
        print(f"[{name}] exit {rc}", flush=True)
        if rc != 0:
            raise SystemExit(rc)


def cell_stats(out_dir: Path, name: str, log: str, prof: str):
    ev = events(out_dir / f"{name}.out")
    cfg = next(e for e in ev if e.get("event") == "config")
    a = cfg["_cli_args"]
    prof_steps = {int(s) for s in prof.split(",") if s}
    t = [e for e in ev if e.get("event") == "optim_step_time"]

    def periodic(s):  # steps that pay production's periodic diagnostics / logging
        return (s % a["optim_diagnostics_every"] == 0 or s % a["merged_step_every"] == 0)

    steady = [e for e in t if e["step"] > WARMUP_STEPS and e["step"] not in prof_steps
              and not periodic(e["step"]) and e["refresh_sec"] == 0.0]
    refresh = [e for e in t if e["refresh_sec"] > 0.0]
    diag = [e for e in t if e["step"] > WARMUP_STEPS and periodic(e["step"]) and e["refresh_sec"] == 0.0]
    med = lambda xs: statistics.median(xs) if xs else float("nan")
    # train loss windows (steps 1-10, 11-20, ...) vs production, same seed / data order / lr schedule
    tl = {e["step"]: e["train_loss"] for e in ev if e.get("event") == "train_step"}
    tl_prod = {e["step"]: e["train_loss"] for e in events(ROOT / log) if e.get("event") == "train_step"}
    return {
        "cell": name, "n_steady": len(steady),
        "step_s": med([e["step_sec"] for e in steady]),
        "step_s_mean": statistics.fmean([e["step_sec"] for e in steady]) if steady else float("nan"),
        "optim_ms": 1e3 * med([e["optim_sec"] for e in steady]),
        "optim_ms_min_max": (1e3 * min(e["optim_sec"] for e in steady), 1e3 * max(e["optim_sec"] for e in steady)),
        "refresh_events": [(e["step"], e["optim_sec"], e["refresh_sec"], e["step_sec"]) for e in refresh],
        "diag_events": [(e["step"], e["optim_sec"], e["step_sec"]) for e in diag],
        "loss": [(s, tl[s], tl_prod.get(s)) for s in sorted(tl)],
        "a": a,
    }


def report(out_dir: Path):
    rows = [cell_stats(out_dir, n, log, prof) for n, log, _, prof in CELLS if (out_dir / f"{n}.out").exists()]
    print(json.dumps([{k: v for k, v in r.items() if k != "a"} for r in rows], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--out_dir", default="results/timing/raw")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out = ROOT / args.out_dir
    if args.cmd == "run":
        run(out, [s for s in args.only.split(",") if s])
    else:
        report(out)


if __name__ == "__main__":
    main()

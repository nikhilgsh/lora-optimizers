"""DiMuon optimizer.step timing: vendored eager step vs the opt-in compiled step (lora_playground.step_compile).

Each cell re-runs the DiMuon PRODUCTION command (argv from the production log's `config` event, as in
scripts/bench/recipe_vs_dimuon_timing.py) with --halt_after_step N and --optim_step_timing, plus the variant's
extra flags. Cells run sequentially, never concurrently on the card.

  python scripts/bench/dimuon_step_compile_timing.py run --out_dir results/timing/raw_dimuon_compile \
      --cells b16,b128 --variants eager,graphs
  python scripts/bench/dimuon_step_compile_timing.py report --out_dir results/timing/raw_dimuon_compile
"""
from __future__ import annotations

import argparse
import os
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

from ml_utils.rootdir import setup_root

ROOT = Path(setup_root(__file__))
sys.path.insert(0, str(ROOT / "scripts" / "bench"))  # bootstrap: sibling bench script, not a package
from recipe_vs_dimuon_timing import DROP_WITH_VALUE, events  # noqa: E402

CELLS = {  # cell: (production log relative to --logs_root, halt step)
    "b16": ("lin0_dimuon_llama32_openmath_r256/run_info/logs/log_1.out", 40),
    "b128": ("bsz_dimuon_lin0_llama32_openmath_r256_b128/run_info/logs/log_1.out", 25),
}
VARIANTS = {
    "eager": [],
    "compile": ["--step_compile"],                                   # per-shape-group graphs, no CUDA graphs
    "whole": ["--step_compile", "--step_compile_mode", "default"],    # all shape groups in ONE graph
    "graphs": ["--step_compile", "--step_compile_mode", "reduce-overhead"],  # ONE graph + CUDA graph replay
}
WARMUP_STEPS = 5   # step 1 is the eager first step (momentum creation); 2..5 carry compile / graph capture
PERIODIC = 100     # production optim_diagnostics_every


def production_argv(log: Path, data_root: Path):
    cfg = next(e for e in events(log) if e.get("event") == "config")
    toks = shlex.split(cfg["command"])
    assert toks[0].endswith("train_lora.py"), toks[0]
    argv, i = [], 1
    while i < len(toks):
        if toks[i] in DROP_WITH_VALUE:
            i += 2
            continue
        if toks[i] == "--data_dir" and not os.path.isabs(toks[i + 1]):
            argv += ["--data_dir", str(data_root / toks[i + 1])]
            i += 2
            continue
        argv.append(toks[i])
        i += 1
    return argv


def run(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for cell in a.cells.split(","):
        log, halt = CELLS[cell]
        for var in a.variants.split(","):
            name = f"{cell}_{var}{a.tag}"
            argv = production_argv(Path(a.logs_root) / log, Path(a.data_root))
            argv += ["--halt_after_step", str(a.halt or halt), "--optim_step_timing", *VARIANTS[var]]
            if a.profile_steps:
                argv += ["--optim_step_profile_steps", a.profile_steps,
                         "--optim_step_profile_out", str(out / f"{name}.profile.txt")]
                (out / f"{name}.profile.txt").unlink(missing_ok=True)
            cmd = [sys.executable, "-u", "train_lora.py", *argv]
            print(f"[{name}] {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
            env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=f"/tmp/inductor_{os.environ.get('USER', 'u')}_{name}")
            with open(out / f"{name}.out", "w") as fo, open(out / f"{name}.err", "w") as fe:
                rc = subprocess.call(cmd, cwd=ROOT, stdout=fo, stderr=fe, env=env)
            print(f"[{name}] exit {rc}", flush=True)
            if rc != 0:
                raise SystemExit(rc)


def report(a):
    out = Path(a.out_dir)
    rows = []
    for f in sorted(out.glob("*.out")):
        t = [e for e in events(f) if e.get("event") == "optim_step_time"]
        steady = [e for e in t if e["step"] > WARMUP_STEPS and e["step"] % PERIODIC != 0 and not e.get("profiled")]
        if not steady:
            continue
        ms = [1e3 * e["optim_sec"] for e in steady]
        ss = [e["step_sec"] for e in steady]
        rows.append((f.stem, len(steady), statistics.median(ms), min(ms), max(ms), statistics.median(ss)))
    print(f"{'cell':<22} {'n':>3} {'opt ms med':>10} {'min':>7} {'max':>7} {'s/step':>7}")
    for r in rows:
        print(f"{r[0]:<22} {r[1]:>3} {r[2]:>10.2f} {r[3]:>7.2f} {r[4]:>7.2f} {r[5]:>7.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--cells", default="b16,b128")
    ap.add_argument("--variants", default="eager,graphs")
    ap.add_argument("--tag", default="")
    ap.add_argument("--halt", type=int, default=0)
    ap.add_argument("--profile_steps", default="")
    ap.add_argument("--logs_root", default=str(ROOT / "logs"))
    ap.add_argument("--data_root", default=str(ROOT))
    a = ap.parse_args()
    run(a) if a.cmd == "run" else report(a)

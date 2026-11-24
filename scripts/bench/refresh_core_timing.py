"""Nystrom refresh core timing, --lowrank_refresh_core eigh vs ns, through the production entry point.

Per core: resume the recipe's step-1125 checkpoint with its production argv (recipe_vs_dimuon_timing.production_argv
of the run's config event, compiled model and compiled step as in the final timing files) plus
--lowrank_refresh_core <core>, run STEPS more steps with --optim_step_timing (synchronized optimizer.step wall per
step), and LORA_PROFILE_FORCE_REFRESH=1126: after step 1126 the timer runs forced refreshes
(_lowrank_refresh(force=True)), each once under the profiler and once unprofiled (the unprofiled wall is the number).
Nothing is written back (no --checkpoint_dir). One card, arms back to back.

  python scripts/bench/refresh_core_timing.py --out_dir results/timing/refresh_core [--steps 20]
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # bootstrap: sibling bench script, not a package
from recipe_vs_dimuon_timing import ROOT, production_argv  # noqa: E402

CKPT_LOG = "logs/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/run_info/logs/log_1.out"
CKPT = "/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1/ckpt_step1125"
FINAL_FLAGS = ["--optim_diagnostics_every", "1000", "--merged_step_every", "1000",
               "--step_compile", "--step_compile_mode", "reduce-overhead"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cores", default="eigh,ns",
                    help="comma list of arms: <core> or <core>@<tag>=<extra flags> (e.g. 'ns@fp32=--lowrank_state fp32')")
    ap.add_argument("--repo", default=str(ROOT), help="checkout to run in (data/, logs/ resolve there)")
    ap.add_argument("--code", default=str(ROOT), help="checkout whose train_lora.py (and, as its sys.path[0], "
                                                      "lora_playground) runs; differs from --repo for a worktree")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for spec in a.cores.split(","):
        core, _, rest = spec.partition("@")
        tag, _, extra = rest.partition("=")
        name = core + (f"_{tag}" if tag else "")
        argv, _ = production_argv(Path(a.repo) / CKPT_LOG)
        for flag in ("--checkpoint_keep_fracs", "--persist_probe_modules"):    # need --checkpoint_dir (dropped)
            if flag in argv:
                i = argv.index(flag)
                del argv[i:i + 2]
        last = 1125 + a.steps
        argv += FINAL_FLAGS + ["--resume_from", CKPT, "--max_steps", str(last), "--halt_after_step", str(last),
                               "--optim_step_timing", "--lowrank_refresh_core", core, *shlex.split(extra)]
        env = dict(os.environ,
                   LORA_CHECKPOINT_IDENTITY="mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1",
                   LORA_PROFILE_DIR=str(out / f"refresh_{name}"), LORA_PROFILE_FORCE_REFRESH="1126",
                   TORCHINDUCTOR_CACHE_DIR=f"/tmp/inductor_{os.environ.get('USER', 'u')}_refresh_core_{name}")
        cmd = [sys.executable, "-u", str(Path(a.code) / "train_lora.py"), *argv]
        print(f"[{name}] {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
        with open(out / f"{name}.out", "w") as fo, open(out / f"{name}.err", "w") as fe:
            rc = subprocess.call(cmd, cwd=a.repo, stdout=fo, stderr=fe, env=env)
        print(json.dumps({"core": name, "exit": rc}), flush=True)


if __name__ == "__main__":
    main()

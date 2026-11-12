"""Run the assumption probe (lora_playground/assumption_probe.py) on a checkpoint, reusing the source run's recorded
command line so model / data / optimizer flags match the run exactly (same flag filtering as update_noise_run.py).

Usage: python scripts/diag/assumption_probe_run.py <source_log> <ckpt_dir> <out.json> <draws>
           [--ema <adapter.safetensors>] [--t2 <n>] [--half <n>] [--accum <k>] [--horizon <T>] [train.py flags ...]
       draws = 0 skips --assumption_probe_draws (e.g. for --assumption_ema_mode accum|t2, passed through).
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

DROP_WITH_VALUE = {"--checkpoint_dir", "--resume_from", "--checkpoint_keep_last", "--checkpoint_every",
                   "--loss_delta_probe_batches", "--optim_diagnostics_every", "--update_noise_draws",
                   "--update_noise_accum", "--update_noise_out", "--weight_ema_betas", "--save_ema_adapter"}
DROP_FLAGS = {"--compile", "--merged_step_spectrum", "--loss_delta_probe_fp32", "--log_basic_diagnostics",
              "--keep_checkpoints", "train_lora.py"}


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("log"); p.add_argument("ckpt"); p.add_argument("out"); p.add_argument("draws")
    p.add_argument("--ema", default=None); p.add_argument("--t2", default="16"); p.add_argument("--half", default="0")
    p.add_argument("--accum", default="4"); p.add_argument("--horizon", default="2000")
    a, extra = p.parse_known_args()   # unknown args go to train.py verbatim (e.g. --assumption_ema_mode ...)
    cmd = next(json.loads(l)["command"] for l in open(a.log) if '"event": "config"' in l)
    toks = [t for t in shlex.split(cmd) if not t.endswith("python")]
    keep, i = [], 0
    while i < len(toks):
        t = toks[i]
        if t in DROP_WITH_VALUE:
            i += 2
            continue
        if t not in DROP_FLAGS:
            keep.append(t)
        i += 1
    argv = [sys.executable, "train_lora.py", *keep, "--no-log_basic_diagnostics", "--merged_step_every", "0",
            "--resume_from", a.ckpt, "--assumption_probe_accum", a.accum, "--assumption_probe_horizon", a.horizon,
            *extra]
    if int(a.draws) > 0:
        argv += ["--assumption_probe_draws", a.draws, "--assumption_probe_out", a.out,
                 "--assumption_probe_t2", a.t2, "--assumption_probe_half", a.half]
    if a.ema:
        argv += ["--assumption_probe_ema_adapter", a.ema]
    print(" ".join(argv), flush=True)
    ident = json.load(open(os.path.join(a.ckpt, "meta.json")))["checkpoint_identity"]
    sys.exit(subprocess.call(argv, env={**os.environ, "LORA_CHECKPOINT_IDENTITY": ident}))


if __name__ == "__main__":
    main()

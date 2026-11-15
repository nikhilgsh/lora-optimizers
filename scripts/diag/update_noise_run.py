"""Run the update-noise probe (lora_playground/update_noise.py) on a checkpoint, reusing the source run's
recorded command line so model / data / optimizer flags match the run exactly.

Usage: python scripts/diag/update_noise_run.py <source_log.out> <ckpt_dir> <out.json> [draws] [accums]
       python scripts/diag/update_noise_run.py <source_log.out> <ckpt_dir> <out.json> --act <n_batches>
         (activation-weighted step size, lora_playground/activation_step.py)
       python scripts/diag/update_noise_run.py <source_log.out> <ckpt_dir> <out.json> --bcurv <draws> <n_ctx> <pair_noise>
         (A-/B-branch Gauss-Newton curvature of the step, lora_playground/branch_curvature.py)
       python scripts/diag/update_noise_run.py <source_log.out> <ckpt_dir> <out.json> --supp <n_microbatches>
         (gradient / noise energy in the LoRA support, lora_playground/support_grad.py)
       python scripts/diag/update_noise_run.py <source_log.out> <ckpt_dir> <out.log> --floor <lr_factor> <steps>
         (loss-floor test: continue the checkpoint at lr x lr_factor for <steps> steps, eval every 50 (eval is ~130 s on an A6000),
          no checkpoints written; the eval events go to stdout / <out.log> is unused)
       python scripts/diag/update_noise_run.py <source_log.out> <ckpt_dir> <out.log> --ema <betas> <steps> <eval_every>
         (EMA floor test: continue the checkpoint at the SAME lr for <steps> steps and, at every eval, also evaluate
          the bias-corrected weight EMA per beta (lora_playground/weight_ema.py, event ema_eval); <out.log> is unused)
"""
import json
import os
import shlex
import subprocess
import sys

DROP_WITH_VALUE = {"--checkpoint_dir", "--resume_from", "--checkpoint_keep_last", "--loss_delta_probe_batches",
                   "--optim_diagnostics_every", "--update_noise_draws", "--update_noise_accum", "--update_noise_out",
                   "--activation_step_batches", "--activation_step_out",
                   "--support_grad_microbatches", "--support_grad_out", "--weight_ema_betas",
                   "--save_adapter_steps", "--save_adapter_dir", "--checkpoint_every"}
DROP_FLAGS = {"--compile", "--merged_step_spectrum", "--loss_delta_probe_fp32", "--log_basic_diagnostics",
              "--keep_checkpoints"}


def main():
    log, ckpt, out = sys.argv[1:4]
    draws = sys.argv[4] if len(sys.argv) > 4 else "16"
    accums = sys.argv[5] if len(sys.argv) > 5 else ("8" if draws == "--act" else "4,1")
    cmd = next(json.loads(l)["command"] for l in open(log) if '"event": "config"' in l)
    toks = shlex.split(cmd)[1:]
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
            "--resume_from", ckpt]
    if draws == "--floor":
        lr = float(next(toks[i + 1] for i, t in enumerate(toks) if t == "--lr"))
        step0 = json.load(open(os.path.join(ckpt, "meta.json")))["step"]
        k = argv.index("--merged_step_every")
        del argv[k:k + 2]   # replaced below; remove the flag and its value only
        argv += ["--resume_override_lr", "--lr", repr(lr * float(accums)), "--max_steps",
                 str(step0 + int(sys.argv[6])), "--eval_every", "50", "--merged_step_every", "10"]
    elif draws == "--ema":
        lr = next(toks[i + 1] for i, t in enumerate(toks) if t == "--lr")
        step0 = json.load(open(os.path.join(ckpt, "meta.json")))["step"]
        k = argv.index("--merged_step_every")
        del argv[k:k + 2]
        argv += ["--resume_override_lr", "--lr", lr, "--max_steps", str(step0 + int(sys.argv[6])),
                 "--eval_every", sys.argv[7], "--merged_step_every", "10", "--weight_ema_betas", accums]
        if len(sys.argv) > 8:                  # optional: save the averaged factors (train.py --save_ema_adapter)
            argv += ["--save_ema_adapter", sys.argv[8]]
    elif draws == "--bcurv":
        # Branch curvature (lora_playground/branch_curvature.py): accums = draws, sys.argv[6] = contexts
        argv += ["--branch_curv_draws", accums, "--branch_curv_ctx", sys.argv[6] if len(sys.argv) > 6 else "16",
                 "--branch_curv_pair_noise", sys.argv[7] if len(sys.argv) > 7 else "1", "--branch_curv_out", out]
    elif draws == "--supp":
        argv += ["--support_grad_microbatches", accums, "--support_grad_out", out]
    elif draws == "--act":
        argv += ["--activation_step_batches", accums, "--activation_step_out", out]
    else:
        argv += ["--update_noise_draws", draws, "--update_noise_accum", accums, "--update_noise_out", out]
    print(" ".join(argv), flush=True)
    # Same checkpoint lineage as the source run, so train.py's resume guard accepts it as a continuation.
    ident = json.load(open(os.path.join(ckpt, "meta.json")))["checkpoint_identity"]
    sys.exit(subprocess.call(argv, env={**os.environ, "LORA_CHECKPOINT_IDENTITY": ident}))


if __name__ == "__main__":
    main()

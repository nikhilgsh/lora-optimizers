"""Write self-contained sbatch files (slurm_pending/) for the S-schedule runs, or a smoke script for an allocation.

Base command: the PoLoRA config of results/s_replay (source logs/e3_cosine_kldiag_llama32_openmath log_09/log_08),
--max_steps 4000, eval every 250, with instrumentation: weight EMA 0.99/0.998, BEMA (paper defaults except
phi=1), merged_step every 50, live adapters at 1000/2000/3000/4000 and resumable checkpoints on ceph.

    python scripts/analysis/s_sched_launch.py sbatch <name> <rank> <partition> <constraint> <hours> <arm args...>
    python scripts/analysis/s_sched_launch.py smoke <out.sh>
"""
from __future__ import annotations

import shlex
import sys
import time

from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
CKPT = "/mnt/ceph/users/nghosh/lora_ckpt/e18_sched"
BASE = ("--model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 "
        "--data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 "
        "--compile --batch_size 4 --grad_accum_steps 4 --lr 5.5e-2 --optimizer kl-diag-polar-lora --seed 0 "
        "--beta1 0.9 --curvature_beta 0.99 --precond_refresh_every 10 --precond_delta 1e-4 --polar_method polar_express "
        "--muon_ns_steps 8 --cw_picard_iters 1 --cw_nesterov --cw_metric_init 1e-12 --cw_rebalance_every 0 "
        "--precond_method gram_ns --higham_iters 8 --log_basic_diagnostics --optim_diagnostics_every 100")
INSTR = "--weight_ema_betas 0.99,0.998 --bema --merged_step_every 50"
HEADER_ENV = ("cd /mnt/home/nghosh/lora\nsource ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl\n"
              "export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1\n")


def command(name, rank, arm, steps=4000, eval_every=250, adapter_steps="1000,2000,3000,4000", ckpt_every=500):
    d = f"{CKPT}/{name}"
    return (f"python -u train_lora.py {BASE} --lora_r {rank} --lora_alpha {rank} --max_steps {steps} "
            f"--eval_every {eval_every} {arm} {INSTR} --save_adapter_steps {adapter_steps} --save_adapter_dir {d}/adapters "
            f"--checkpoint_dir {d}/ckpt --resume_from {d}/ckpt --checkpoint_keep_last 2 --checkpoint_every {ckpt_every}")


def sbatch(name, rank, arm, part="gpu", constraint="a100-80gb", hours=8, eta=4.1):
    return f"""#!/bin/bash
# S-schedule test (results/s_sched, predictions in results/s_sched/predictions.json): {name}
# ETA: {eta}
# TIMING: 2.7 s/step r256 A100 (results/s_replay/replay_r256_lr0.055 train_elapsed 5335 s / 2000 steps) x 4000
#   + 16 evals x 4 (live, EMA 0.99, EMA 0.998, BEMA) x 63 s = 4.1 h on A100 (l40s: x1.3 assumed); --time {hours}h >= 1.5 x ETA
# MAX_STEPS: 4000
#SBATCH -p {part}
#SBATCH --constraint={constraint}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time={hours:02d}:00:00
#SBATCH --job-name={name}
#SBATCH --output=/mnt/home/nghosh/lora/results/s_sched/{name}_%j.out
#SBATCH --error=/mnt/home/nghosh/lora/results/s_sched/{name}_%j.err
{HEADER_ENV}{command(name, rank, arm)}
"""


def smoke():
    lines = ["#!/bin/bash", "# smoke: exact production chain, 40 steps, r256 Ref (linear lr) then r256 A (S schedule)",
             "set -eo pipefail", HEADER_ENV.strip()]
    for name, arm in (("smoke_ref_r256", "--lr_scheduler_type linear"),
                      ("smoke_A_r256", "--lr_scheduler_type constant --cw_step_schedule "
                                       "results/s_sched/schedules/A_linS0.10_T4000.json")):
        cmd = command(name, 256, arm, steps=40, eval_every=20, adapter_steps="20,40", ckpt_every=20)
        cmd = cmd.replace("--merged_step_every 50", "--merged_step_every 10")
        lines.append(f"{cmd} > results/s_sched/smoke/{name}.out 2> results/s_sched/smoke/{name}.err")
    lines.append("echo SMOKE_DONE")
    return "\n".join(lines) + "\n"


def main():
    if sys.argv[1] == "smoke":
        open(sys.argv[2], "w").write(smoke())
        return
    _, _, name, rank, part, constraint, hours, *arm = sys.argv
    path = f"{ROOT}/slurm_pending/{time.strftime('%Y%m%d_%H%M%S')}_{name}.sbatch"
    eta = 4.1 if constraint.startswith("a100") else 5.5  # l40s: assumed ~1.3x A100 step time (unmeasured for PoLoRA)
    open(path, "w").write(sbatch(name, int(rank), " ".join(shlex.quote(a) for a in arm), part, constraint, int(hours), eta))
    print(path)


if __name__ == "__main__":
    main()

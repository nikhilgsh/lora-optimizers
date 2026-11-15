"""A/B branch split of DiMuon's merged step (results/ab_split): schedules, task file, smoke script, pending sbatch.

Arms: dimuon-split-lora, Llama-3.2-1B / OpenMathInstruct-2 / r256, 4000 steps, merged-step size set by a linear
decay S(t) = S0 (4001 - t)/4000 (the format of results/s_sched/schedules/A_linS0.10_T4000.json). Every arm with a
given S0 reads the SAME schedule file. S0 in {S_nat/sqrt2, S_nat, S_nat*sqrt2}, S_nat = 0.054 (DiMuon's natural peak
merged-step median, logs/lin0_dimuon_llama32_openmath_r256 lr 3e-3: max over steps of lr x merged_tangent_over_lr_median
= 0.0536 at step 1600). Splits: per_factor, balanced, fixed_w (w = w* from the omega probe; gated task).
Probe: per_factor at constant S = S_nat to step 1000 (checkpoint kept), then lora_playground/update_noise.py with
per-branch signal fractions (scripts/diag/update_noise_run.py), readout scripts/analysis/ab_split_readout.py wstar.

    python scripts/analysis/ab_split_launch.py schedules
    python scripts/analysis/ab_split_launch.py smoke <out.sh>
    python scripts/analysis/ab_split_launch.py pending           # writes results/ab_split/tasks + slurm_pending/*.sbatch
"""
from __future__ import annotations

import json
import math
import sys
import time

from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
OUT = f"{ROOT}/results/ab_split"
CKPT = "/mnt/ceph/users/nghosh/lora_ckpt/ab_split"
ENV = "/mnt/ceph/users/nghosh/envs/ffcv-pl-rocm"
S_NAT = 0.054
S0S = {"lo": round(S_NAT / math.sqrt(2), 4), "mid": S_NAT, "hi": round(S_NAT * math.sqrt(2), 4)}
T = 4000
BASE = ("--model_name meta-llama/Llama-3.2-1B --data_dir data/openmath_instruct_2_2m_packed_seq2048_llama32 "
        "--data_pipeline_version packed_v1.1 --max_seq_length 2048 --attn_implementation sdpa --device cuda --bf16 "
        "--compile --batch_size 4 --grad_accum_steps 4 --lr 3e-3 --optimizer dimuon-split-lora --seed 0 "
        "--lora_r 256 --lora_alpha 256 --lr_scheduler_type constant --log_basic_diagnostics --optim_diagnostics_every 100")
INSTR = "--weight_ema_betas 0.99,0.998 --merged_step_every 50 --merged_step_spectrum"
HEADER_ENV = (f"cd {ROOT}\nsource ~/miniforge3/etc/profile.d/conda.sh && conda activate {ENV}\n"
              "export HF_HOME=/mnt/home/nghosh/ceph/hf_cache WANDB_MODE=offline PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false\n"
              "export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8\n")


def sched_path(tag):
    return f"results/ab_split/schedules/lin_{tag}_T{T}.json"


def write_schedules():
    import os
    os.makedirs(f"{OUT}/schedules", exist_ok=True)
    steps = [1] + list(range(100, T + 1, 100))
    for tag, s0 in S0S.items():
        json.dump({"stat": "median", "steps": steps, "S": [s0 * (T + 1 - t) / T for t in steps],
                   "note": f"S(t) = {s0} ({T + 1} - t)/{T}, shared by every split at S0 = {s0}"},
                  open(f"{ROOT}/{sched_path(tag)}", "w"), indent=1)
    json.dump({"stat": "median", "steps": [1], "S": [S_NAT], "note": f"constant S = {S_NAT} (omega probe)"},
              open(f"{OUT}/schedules/const_{S_NAT}.json", "w"), indent=1)


def arm_cmd(name, split_args, sched, steps=T, eval_every=250, adapters="1000,2000,3000,4000", ckpt_every=500,
            extra=""):
    d = f"{CKPT}/{name}"
    return (f"python -u train_lora.py {BASE} --max_steps {steps} --eval_every {eval_every} --cw_step_schedule {sched} "
            f"{split_args} {INSTR} --save_adapter_steps {adapters} --save_adapter_dir {d}/adapters "
            f"--checkpoint_dir {d}/ckpt --resume_from {d}/ckpt --checkpoint_keep_last 2 --checkpoint_every {ckpt_every}"
            f" {extra}").strip()


SPLITS = {"pf": "--dms_split per_factor", "bal": "--dms_split balanced"}


def probe_script(name="probe", steps=1000, draws=12, accums="2,4", eval_every=250, out_dir=OUT):
    d = f"{CKPT}/{name}"
    cmd = arm_cmd(name, "--dms_split per_factor", f"results/ab_split/schedules/const_{S_NAT}.json", steps=steps,
                  eval_every=eval_every, adapters=str(steps), ckpt_every=steps, extra="--keep_checkpoints")
    return f"""#!/bin/bash
# omega probe: per_factor at constant S = {S_NAT} to step {steps}, then per-branch update noise at that checkpoint
set -eo pipefail
{HEADER_ENV}mkdir -p {out_dir}
if [ ! -f {out_dir}/{name}_noise.json ]; then
  {cmd} > {out_dir}/{name}_train.out 2> {out_dir}/{name}_train.err
  python -u scripts/diag/update_noise_run.py {out_dir}/{name}_train.out {d}/ckpt/ckpt_step{steps} \\
      {out_dir}/{name}_noise.json {draws} {accums} > {out_dir}/{name}_noise.out 2> {out_dir}/{name}_noise.err
fi
python scripts/analysis/ab_split_readout.py wstar {out_dir}/{name}_noise.json {out_dir}/{name}_train.out {out_dir}/w_star.json
echo PROBE_DONE
"""


def fixedw_script():
    """Gated fixed_w arm: waits for w_star.json; skips (exit 3) when w* is within 0.05 of 0.5 (balanced) or of
    per_factor's realized median w at the probe checkpoint."""
    return f"""#!/bin/bash
# usage: ab_split_fixedw.sh <S0 tag lo|mid|hi>
set -eo pipefail
{HEADER_ENV}tag=$1
for i in $(seq 1 720); do [ -f {OUT}/w_star.json ] && break; sleep 30; done
[ -f {OUT}/w_star.json ] || {{ echo "no w_star.json after 6 h"; exit 4; }}
read -r w skip < <(python -c "import json;d=json.load(open('{OUT}/w_star.json'));print(d['w_star'], int(d['skip_fixed_w']))")
if [ "$skip" = "1" ]; then echo "SKIP fixed_w: w*=$w within 0.05 of an existing arm"; exit 3; fi
name=fw_$tag
case $tag in lo) sched={sched_path('lo')};; mid) sched={sched_path('mid')};; hi) sched={sched_path('hi')};; esac
echo "fixed_w arm w=$w S0 tag=$tag"
{arm_cmd('${name}', '--dms_split fixed_w --dms_w $w', '$sched')}
"""


def smoke():
    sm = f"{OUT}/smoke"
    lines = ["#!/bin/bash", "# smoke: exact production chain (ROCm env, compile, r256, schedule, EMA, spectrum, "
             "adapters, ckpt), 40 steps per split, then a 20-step probe with 2 draws", "set -eo pipefail",
             HEADER_ENV.strip(), f"rm -rf {CKPT}/smoke {sm}", f"mkdir -p {sm}"]
    for name, sa in (("smoke_pf", SPLITS["pf"]), ("smoke_bal", SPLITS["bal"]),
                     ("smoke_fw", "--dms_split fixed_w --dms_w 0.3")):
        cmd = arm_cmd(name, sa, sched_path("hi"), steps=40, eval_every=40, adapters="20,40", ckpt_every=20)
        cmd = cmd.replace("--merged_step_every 50", "--merged_step_every 10").replace(f"{CKPT}/", f"{CKPT}/smoke/")
        lines.append(f"{cmd} > {sm}/{name}.out 2> {sm}/{name}.err")
    pr = probe_script(name="smoke_probe", steps=20, draws=2, accums="2", eval_every=20, out_dir=sm)
    pr = pr.replace(f"{CKPT}/smoke_probe", f"{CKPT}/smoke/smoke_probe")
    body = pr.split(f"mkdir -p {sm}\n", 1)[1].replace("echo PROBE_DONE", "")
    lines.append(body.replace(f"{OUT}/w_star.json", f"{sm}/w_star.json"))
    lines.append(f"python scripts/analysis/ab_split_readout.py smoke {sm}")
    lines.append("echo SMOKE_DONE")
    return "\n".join(lines) + "\n"


def tasks():
    """10 tasks, longest first: 6 arms, the probe, then 3 gated fixed_w arms."""
    out = []
    for tag in ("lo", "mid", "hi"):
        for sp, sa in SPLITS.items():
            name = f"{sp}_{tag}"
            out.append(f"{arm_cmd(name, sa, sched_path(tag))} > {OUT}/{name}.out 2> {OUT}/{name}.err")
    out.append(f"bash scripts/analysis/ab_split_probe.sh > {OUT}/probe_task.out 2> {OUT}/probe_task.err")
    for tag in ("mid", "lo", "hi"):
        out.append(f"bash scripts/analysis/ab_split_fixedw.sh {tag} > {OUT}/fw_{tag}.out 2> {OUT}/fw_{tag}.err")
    return out


def sbatch():
    return f"""#!/bin/bash
# A/B split of DiMuon's merged step (results/ab_split; predictions results/ab_split/predictions.json)
# PURPOSE: decide how DiMuon's merged-step budget should be split between B dA and dB A (H1 signal allocation,
#   H2 balance, H3 indifference) at Llama-3.2-1B openmath r256, 4000 steps, each split bracketed over 3 S0 peaks
# REUSE_CHECK: dimuon-split-lora is new; no run with a merged-step schedule on DiMuon exists
# PREDICTION: results/ab_split/predictions.json
# COST_CUTS: seeds=1 (decision rule uses sigma=0.0017 from the packed AdamW multiseed anchor); steps=4000 (the
#   question's horizon); amortize=one 8-GPU job, 10 tasks streamed, fixed_w arms auto-skip if w* is within 0.05 of
#   an existing arm; one_run=each arm read at 16 evals + adapters at 1000-4000; downscale=no (the question is r256 Llama-1B)
# ETA: 10.5
# TIMING_MEASURED: 3.1 s/step MI300X DiMuon Llama-1B r256 (10.5k tok/s, 32768 tok/step; logs/e1_dimuon_olmo_opc_r256_mi300)
#   per arm 4000 x 3.1 = 3.4 h + 16 evals x 3 (live, EMA 0.99, 0.998) x 107 s (MI300 smoke) = 1.4 h + spectrum ~0.1 h = 5 h;
#   10 tasks on 8 GPUs: fixed_w arms start after the probe (~1.6 h) or after an arm (~5 h) -> ~10.5 h;
#   --time 18h >= 1.5 x 4000 x 3.1 x TASKS_PER_GPU(2)
# MAX_STEPS: 4000
# TASKS_PER_GPU: 2
#SBATCH -p eval
#SBATCH --gpus-per-task=mi300:1
#SBATCH --ntasks=8
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=100G
#SBATCH --time=18:00:00
#SBATCH --job-name=ab_split
#SBATCH --output={OUT}/slurm_%j.out
#SBATCH --error={OUT}/slurm_%j.err
{HEADER_ENV}set -eo pipefail
module load disBatch
disBatch {OUT}/tasks --prefix {OUT}/disbatch
"""


def main():
    if sys.argv[1] == "schedules":
        write_schedules()
    elif sys.argv[1] == "smoke":
        open(f"{ROOT}/scripts/analysis/ab_split_probe.sh", "w").write(probe_script())
        open(f"{ROOT}/scripts/analysis/ab_split_fixedw.sh", "w").write(fixedw_script())
        open(sys.argv[2], "w").write(smoke())
    elif sys.argv[1] == "bracket":
        # one extra S0 for one split, alone on one MI300 (python ab_split_launch.py bracket pf xhi 0.108)
        sp, tag, s0 = sys.argv[2], sys.argv[3], float(sys.argv[4])
        steps = [1] + list(range(100, T + 1, 100))
        json.dump({"stat": "median", "steps": steps, "S": [s0 * (T + 1 - t) / T for t in steps],
                   "note": f"S(t) = {s0} ({T + 1} - t)/{T}; bracketing peak"}, open(f"{ROOT}/{sched_path(tag)}", "w"), indent=1)
        name = f"{sp}_{tag}"
        body = sbatch().split("module load disBatch")[0]
        body = body.replace("--ntasks=8", "--ntasks=1").replace("--job-name=ab_split", f"--job-name=ab_split_{name}")
        body = body.replace("# ETA: 10.5", "# ETA: 3.5").replace("--time=18:00:00", "--time=07:00:00")
        body = body.replace("# TASKS_PER_GPU: 2", "# TASKS_PER_GPU: 1").replace("_%j.out", f"_{name}_%j.out").replace("_%j.err", f"_{name}_%j.err")
        body += f"# bracketing run: {name}, S0 = {s0} (the split's best S0 sat at the grid edge)\n"
        body += f"{arm_cmd(name, SPLITS[sp], sched_path(tag))} > {OUT}/{name}.out 2> {OUT}/{name}.err\n"
        path = f"{ROOT}/slurm_pending/{time.strftime('%Y%m%d_%H%M%S')}_ab_split_{name}.sbatch"
        open(path, "w").write(body)
        print(path)
    elif sys.argv[1] == "pending":
        open(f"{ROOT}/scripts/analysis/ab_split_probe.sh", "w").write(probe_script())
        open(f"{ROOT}/scripts/analysis/ab_split_fixedw.sh", "w").write(fixedw_script())
        open(f"{OUT}/tasks", "w").write("\n".join(tasks()) + "\n")
        path = f"{ROOT}/slurm_pending/{time.strftime('%Y%m%d_%H%M%S')}_ab_split.sbatch"
        open(path, "w").write(sbatch())
        print(path)


if __name__ == "__main__":
    main()

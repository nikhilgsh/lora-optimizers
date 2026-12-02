# Seed spread of final eval loss: Llama-3.2-1B, OpenMathInstruct-2, r256, B16, T=9000

CPU reads of logs only. `seed_groups.py` -> `seed_groups.txt`: runs whose logged command lines differ only in `--seed`
(and output/checkpoint/resume paths), all packed_v1.1. Schedule read from the cfg field, else the command's
`--lr_scheduler_type`; `sched=None` groups predate the field (no schedule flag in the command, i.e. the constant default).
`explore.py` -> `explore.txt`: inventory by (max_steps, grad_accum, schedule, last eval step).

σ = sample std (ddof=1) of the step-9000 eval loss across seeds.

| optimizer | lr | schedule | seeds | final eval losses | σ |
|---|---|---|---|---|---|
| adamw | 3e-4 | lin0 (wsd_linear_1.0, warmup 0) | 0,1,2 | 0.35314, 0.35272, 0.35309 | 2.3e-4 |
| adamw | 1e-4 | constant | 0-4 | 0.38230, 0.38301, 0.38352, 0.38399, 0.38385 | 6.9e-4 |
| kl-shampoo-polar-lora | 1e-2 | constant | 0-3 | 0.36764, 0.36783, 0.36839, 0.36849 | 4.2e-4 |
| kl-diag-polar-lora | 1e-2 | constant | 1-3 | 0.36484, 0.36515, 0.36554 | 3.5e-4 |
| kl-lowrank-polar-lora (polon) | 8e-2 | hold_power wsd50 | 0,1 | 0.34382, 0.34476 | 6.7e-4 |
| kl-lowrank-polar-lora (polon) | 8e-2 | hold_power wsd50 | 0,1 | 0.34409, 0.34490 (other seed-0 group) | 5.8e-4 |

The lin0 AdamW seed 0 ran at commit 1c042a3, seeds 1-2 at ff5892e3. Two kl-diag lr=1e-6/3e-6 pairs (σ < 5e-5) are
far off-optimum and are omitted. No polon lin0 seed pair exists; the δ runs (`results/polon_ablate/run{0,1}.out`,
lr 0.12, `linear`, warmup 0, seed 0) are not under `logs/`.

`paper_plots_lib.SIGMA = workloads._SIGMA = 0.0017` is a proxy (comment at `lora_playground/workloads.py:201`), not
measured at this cell.

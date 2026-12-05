# lora-playground

A controlled playground for comparing LoRA optimizers. Model, data, rank, schedule and eval cadence are held fixed;
each optimizer is measured on held-out loss, throughput and memory. Default workload: `meta-llama/Llama-3.2-1B` on
OpenCoder `opc-sft-stage2`, constant learning rate, no warmup.

Main optimizers:

- **polon** (`--optimizer kl-lowrank-polar-lora`): PoLoRA (msign of the preconditioned direction) with a Nyström
  diagonal + rank-k preconditioner on the wide side, the merged Frobenius step rule, and identity on the rank side.
- **DiMuon** (`--optimizer dimuon-lora`): Muon-style msign with diagonal conditioners.
- Baselines: AdamW (`adamw`), Muon variants, PoLoRA variants, SVD oracles (`--training_mode svd_step_oracle | svd_cumulative_oracle`).

`lora_playground/optim.py` lists every optimizer in `OPTIMIZER_CHOICES`; `build_optimizer()` is the only factory.

## Layout

| path | contents |
|---|---|
| `train_lora.py` | training entry point (wraps `lora_playground/train.py`) |
| `lora_playground/` | optimizers (`optim.py`), compiled steps (`step_compile.py`), Triton kernels (`kernels/`), data, checkpointing, run loader (`loader.py`), plotting, toy models (`toy/`) |
| `scripts/sweep/` | sweep wrappers launched by `slurm_scripts/submit.sh` |
| `scripts/bench/` | optimizer-step timing harness (`optim_step_fast.py`) and kernel microbenches |
| `scripts/diag/`, `scripts/analysis/` | diagnostics and analysis scripts |
| `params/` | sweep specifications (JSON) |
| `tests/` | CPU unit tests; GPU kernel tests skip without CUDA |
| `docs/` | protocol, conventions, plans (`docs/plans/`), notes, theory |
| `notebooks/` | analysis notebooks |
| `paper/` | manuscript sources |
| `results/` | small result files cited by notes; bulky toy outputs are symlinks to cluster storage |

Start with `docs/experimental_protocol.md`, `docs/low_rank_peft_convention.md` (factor orientation: A is (r, d_in),
B is (d_out, r)) and `CLAUDE.md` (conventions).

## Install

```bash
pip install -e . --no-deps   # into an env with torch, transformers, peft, triton
```

Triton kernels in `lora_playground/kernels/` need Triton >= 3.5 for `tl.dot` on Blackwell (sm_120); older Triton
falls back to the torch path.

## Run

Tests:

```bash
python -m pytest tests/test_lora_utils.py tests/test_svd_oracle.py tests/test_train_helpers.py -q
```

One-step smoke on the tiny fixtures:

```bash
python train_lora.py --device cuda --model_name allenai/OLMo-2-0425-1B \
  --train_file tests/fixtures/tiny_code_train.jsonl --eval_file tests/fixtures/tiny_code_eval.jsonl \
  --optimizer adam-lin-lora --max_steps 1 --eval_every 1 --batch_size 1 --grad_accum_steps 1 \
  --max_seq_length 128 --lora_r 4 --lora_alpha 4 --bf16
```

Sweeps: `SWEEP_SCOPE=<tag> SWEEP_PURPOSE="<text>" ./slurm_scripts/submit.sh params/<sweep>.json <group> <n_gpus>`.
Results: `lora_playground.loader.load_runs(where={...})`.

Optimizer-step timing (optimizer only, no forward/backward), in a warm worker:

```bash
scripts/bench/optq.sh <env> <id> -- --arm "name=recipe_b16:<flags>" --steps 30 --warmup 8
```

Per-step overhead history and the current scorecard against the bandwidth floor: `docs/plans/recipe_overhead.md`.

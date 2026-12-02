# lora conventions

## Read first

1. `docs/experimental_protocol.md`, `docs/model_dataset_selection.md` before changing model, data, metrics or smoke settings; dated pipeline history and σ anchors in `docs/experiment_log.md`.
2. `docs/low_rank_peft_convention.md` (factor orientation), `docs/notes/glossary.md`.
3. Paper prose and Overleaf sync rules: `paper/CLAUDE.md` (loads when working under `paper/`).
4. Toy-model work: before designing, calibrating or interpreting a toy, read `docs/notes/toy_models.md` (real-model targets, knob → behaviour map, families F1–F21, open contradictions). When a toy family is added or a knob's effect is measured, update that note in the same pass: setting, files, outcome and verdict. Build toys inside the shared library `lora_playground/toy/` (entry point `scripts/toy/toy.py <name>`, CPU tests under `tests/`), reusing its trainers, batched runners, probes and analysis helpers instead of a standalone script in `scripts/toy/`; extend the library when a toy needs something it lacks.

## Project

LoRA optimizer comparison playground (`modded-nanogpt` style). The goal is **optimizer comparison**, not best-model production: hold all else fixed, measure held-out loss, throughput, memory. Default: `meta-llama/Llama-3.2-1B`, OpenCoder `opc-sft-stage2`, `train_lora.py`; general bases only, never code-specialized. Argparse defaults (`allenai/OLMo-2-0425-1B` + Magicoder) are legacy, always overridden by `--model_name`/`--data_dir`; `--dataset_name` is ignored.

## Where things live

- `train_lora.py` → `lora_playground/train.py`. `lora_playground/optim.py`: optimizers, `OPTIMIZER_CHOICES`, sole factory `build_optimizer()`. `utils.py`: `spdify(M, eps)`, `solve_spd(A, B)`, `solve_sylvester(SB, SA, RHS)` (K·SA + SB·K = RHS), `truncated_svd(matrix, rank)`, `collect_dense_target_weights(model, target_modules)` (`TargetWeight`; `all-linear` excludes `lm_head`), `collect_lora_pairs()`. `lora_playground/spectral.py`: `spectral.sigma_max_power_iter` / `sigma_max_power_iter_batched` / `lambda_max_power_iter_psd_batched`. Plotting: `lora_playground/plotting/` (`lora_playground/plotting/paper_figs.py`). Manifests `lora_playground/manifest.py`, loader `lora_playground/loader.py`. Smoke fixtures `tests/fixtures/`.
- `--training_mode`: **`lora`** (default; PEFT `LoraConfig`; SVD optimizers disallowed), **`svd_step_oracle`** (each Adam step projected to rank r, `SVDStepAdamW`), **`svd_cumulative_oracle`** (displacement from init projected, `SVDCumulativeAdamW`); `docs/plans/full_finetune_svd_low_rank_oracle.md`.
- `log_event()` JSON lines: one `config` (command line, git commit), one `eval` per eval (`eval_loss`, `tokens_per_sec`, `peak_memory_mb`); merged-Frobenius-rule optimizers' basic-diagnostics `optim_step` event carries `eff_lr` (lr; per module type median/q10/q90 of ‖u‖, ‖Δ‖, s, ε_eff = ‖Δ‖/‖u‖ per side; `optim.EFF_LR_FIELDS`).

## Commands

```bash
python -m pytest tests/test_lora_utils.py tests/test_svd_oracle.py tests/test_train_helpers.py -q
python train_lora.py --device cuda --model_name allenai/OLMo-2-0425-1B --train_file tests/fixtures/tiny_code_train.jsonl \
  --eval_file tests/fixtures/tiny_code_eval.jsonl --optimizer adam-lin-lora --max_steps 1 --eval_every 1 \
  --batch_size 1 --grad_accum_steps 1 --max_seq_length 128 --lora_r 4 --lora_alpha 4 --bf16
```
**Conda env** `ffcv-pl` (`source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl`); never install or mutate it, report missing deps.

## Conventions: chat

- **Terse. No walls of text**; result first; one question at a time. **Accept the user's evidence and premises.** (e.g. "k2 is a no-op": do not re-label it "confounded" or demand a re-run).
- **Math discussion is equation-first.** Define each symbol (shape + meaning), then the update as equations. **Don't dump large LaTeX/source blocks in chat, and don't write preview `.tex` files for review.** (short ` ```latex ` snippets only; bare `$...$` / `\cmd` is hook-blocked, use Unicode).

## Conventions: code

- PascalCase optimizer classes, snake_case functions. New optimizer: `optim.py` class, `OPTIMIZER_CHOICES`, `build_optimizer()` branch, `OPTIM_COLORS` + an `OPTIM_FAMILIES` set in `lora_playground/plot_utils.py`. Optimizer math in bf16/fp16 where it holds, float32 only where needed (accumulation, ill-conditioned solves), never float64 (tests may use it as a reference); cast back to param dtype/device. Tests: shapes, dtype/device, residuals, determinism on tiny tensors, CPU-only.
- PEFT orientation A: (r, d_in), B: (d_out, r), output `(alpha/r) * B @ A`. Optimizers read `A.grad`/`B.grad` and keep state in `self.pair_state`, not `self.state` (`Optimizer.state` conflict).
- **`pair_state` keys are serialized.** (`checkpoint.py`; a rename silently strands old checkpoints). Declare `PAIR_STATE_ALIASES = {old: new}` on the class (read by `checkpoint._pair_state_aliases`, applied by `load_checkpoint` as one simultaneous permutation) and test an old-name resume. Class-scoped: `AdamSOAPPolarProductLoRA`'s `L_A`/`R_B`/`Q_A`/`Q_B` never translated. Example: `CurvatureWhitenLoRA.PAIR_STATE_ALIASES`.
- **`CurvatureWhitenLoRA` symbols track the manuscript: `P`/`Q` with subscripts for preconditioner factors, `U` for eigenbases** (`P_A`/`Q_B`, `U_A`/`U_B`; never `L_A`/`R_B`). **What `P` and `Q` ARE, so no one re-derives them wrong:** diagonal, log-det (KL-Shampoo) fit to the **weight-gradient** second moment `Σ̄_t = EMA[vec(G_s)vec(G_s)ᵀ]`, `Σ̄_t ≈ Q⊗P`, via `G_A = BᵀG`, `G_B = GAᵀ`: `q̂ = (1/r)diag(G_Aᵀ C_B⁻¹ G_A)`, `p̂ = (1/r)diag(G_B C_A⁻¹ G_Bᵀ)`, `C_B = BᵀPB`, `C_A = AQAᵀ` (`app:matnormal`). NOT KFAC's `E[bbᵀ]`/`E[xxᵀ]` (needs `vec G(x) = x⊗b`).
- **Spectral-norm rescaling is load-bearing.** Power iteration gives `‖Mᵀv_K‖ ≤ σ_max`, a lower bound that overscales silently. **Fix the under-estimate at the SHARED estimator, never per-call-site.** In `_smax_warm`: floor at `max(row L2 norm, col L2 norm)` (worst overscale `√m`) AND ~8 iterations; floor + deterministic `M·1` cold start suffices. On change: bad-start regression + high-rank GPU smoke (eval loss, `param_l2`, nonfinite grads).
- **No `eigh`/SVD in optimizer paths when a matmul route exists:** `gram_ns_inv_sqrt` for inverse roots, `spectral.py` power iteration (warm `v_init`) for `sigma_max`; `matrix_norm(X, ord=2)` is an SVD.
- **Notebook analysis cells: check `lora_playground/plotting/` first.** (`compare_variants_figure`, `standard_sweep_figure`, `sweep_figure_with_auto_ylim`, `distinct_palette`, `filter_baseline`, `filter_variants`).
- **Mark the optimal learning rate with a same-color filled star, never a ring/circle.** `ax.plot([b],[y],"*", ms=star_ms, color=<series color>, mec="white", mew=0.5, zorder=5)` (`fig3`); no hollow `marker="o"`; the AdamW-crossing dot stays a filled `o`.
- **No plot text may overlap another element — fix it by PLACEMENT, never a masking box, and verify by rendering.** No `bbox`/`framealpha`; **put it in clear space** (`loc="center left", bbox_to_anchor=(1.02, 0.5)`) or **lift it clear of the curves under its own x-footprint** (`_annotate_speedup`; `fig1`/`fig_ood`); `Read` the rendered `.png`; no bare `ax.text`/`ax.annotate`.

## Conventions: experiments

- Fixed across comparisons: model, dataset + split seed, sample counts, LoRA rank/alpha/dropout, target modules, seq length, batch, grad accum, dtype, compile mode, eval cadence. A100 is the hardware baseline; RTX A6000 smokes only.
- **LR schedule: constant, no warmup, no cosine.** (`--lr_scheduler_type constant --warmup_steps 0`): same `(lr, init, optimizer, seed, lora_r, data_pipeline_version, git_commit)` at the same step compares across `max_steps`. **Do NOT invoke "different cosine schedule" or "warmup phase" to explain pilot-vs-full-horizon trajectory discrepancies — neither exists here.**
- **Canonical comparison horizon — depends on data pipeline version:** `unpacked_v0` 2000 steps; `packed_v1` (default) 4000 steps, `--eval_every 200`. Never compare across versions; filter `load_runs(where={"data_pipeline_version": ...})` (`docs/notes/polar_product/data_pipeline_followups.md`, `lora_playground/data.py`).
- **Timing benches: `--optim_diagnostics_every 1` is a trap.** Production `--optim_diagnostics_every 80`; timing cells ≥20 or `--no-log_basic_diagnostics`.
- **Benchmark the PRODUCTION config, not library defaults.** Flags from `scripts/sweep/` (`--precond_method higham`, `--ns_steps`, `--picard_iters`); `build_optimizer` defaults `precond_method="eigh"` (per-pair `_spd_inv_half`, never run in production). Cadence claims cite the **consuming gate's** `file:line`.
- **Use multi-seed AdamW as the workload's σ.** Quote `SIGMA` (`paper/paper_plots.ipynb`), report Δ / σ_AdamW; "within noise" only if |Δ| < 1σ; no "matches"/"saturated"/"within jitter". Anchors: `load_runs(where={"optimizer": "adamw"})` by (model, data_dir, lora_r, max_steps, data_pipeline_version, lr). **A cell mismatch is not grounds to refuse a σ-attribution.**: nearest `packed_v1` anchor; new seeds only if Δ is within ~2× of σ.

## Conventions: sweeps

- Tiers in `slurm_scripts/`: `sbatch_4h.sh`, `sbatch_blackwell.sh` (8h; longer: custom sbatch), `sbatch_12h.sh`, `sbatch_24h.sh`, `sbatch_24h_h100.sh`. **Default to `sbatch_24h.sh` (or 24h-equivalent) for**: r ≥ 128, ≥6000 steps, un-measured family, or priors using >70% of wall. **Per-task `--cpus-per-task`** 8.
- **Sweep `--time` is anchored on a MEASURED per-step cost, not a guessed ETA** (`check_sbatch_wall_buffer.sh`): `# MAX_STEPS: <N>`, `# TASKS_PER_GPU: <N>` (`= ceil(cells / gpus)`), `# TIMING_KEY: <hardware>/<model>/r<N>/<family>/ns<N>/k<N>` (`timing_registry.json`; a **miss BLOCKS**) or `# TIMING_MEASURED: <s_per_step> s/step <source>`; `--time ≥ MAX_STEPS × s_per_step × TASKS_PER_GPU × 1.5`. `s_per_step` is **wall-inclusive**, **hardware-keyed**. **The registry amortizes measurement**: `python -m lora_playground.timing record <log.out> --hardware <hw>`; keys via `lora_playground.timing.lookup(cfg)` / `make_key(...)`; a stored `git_commit` makes the hook *warn* if `optim.py` changed. The 1.5× covers same-pool variance; do not pre-inflate.
- **All sweep wrappers under `scripts/sweep/` MUST wire checkpointing** (`CHECKPOINT_DIR`, `ckpt_args`; `tests/test_sweep_scripts_checkpoint.py`); `--checkpoint_keep_last 2`, `rmtree` on clean finish, latest `ckpt_step{N}` **retains** on NaN-abort/timeout; `NO_CHECKPOINTS=1` opts out.
- Reservations: load the `flatiron-gpu-fleet` skill. **Run `scontrol update` (job resize/shrink) from outside the repo**, `(cd /tmp && scontrol update jobid=<id> ...)` (else `slurm_job_<id>_resize.{sh,csh}` piles up in the repo root).
- `SWEEP_SCOPE="<tags>" SWEEP_PURPOSE="<text>" ./slurm_scripts/submit.sh params/<sweep>.json <group> <n_gpus> [wrapper] [sbatch]`. **Bare `sbatch` invocations bypass the contract — always go through `submit.sh` (or `/disbatch` skill).** **`slurm_scripts/submit.sh` refuses to submit without `SWEEP_SCOPE`**; **`lora_playground.manifest.load_manifests(strict=True)` raises `UntaggedSweepError`** (`strict=False` for ad-hoc); **`tests/test_manifests.py`**.
- **Known scope tags**: `ext_compare`, `muon_family`, `all_optimizers` (**fixed r=16**), `r_extension`, `loraplus_family`, `svd_oracle`, `diagnostics`, `lin_scaled_investigation`, `polar_family`, `winner_rerun`, `pilot`, `legacy`.
- Analysis: `lora_playground.loader.load_runs(where=…)` (equality / membership / predicate); `inventory_runs(logs_root)`. To **exclude an old sweep**, delete its log dir (`merge_runs` is newest-wins).
- **Dirty-tree exclusion keys on `execution_source_dirty`, NOT `git_dirty`.** `git_dirty` (incl. **untracked scratch files**) is audit-only; import-closure dirt (`lora_playground/*.py`, `train_lora.py`, sweep scripts in `execution_source_paths`) needs a commit or `dirty_attestation`; otherwise the run **loads normally**. `check_clean_tree.sh` scopes to the same closure.
- `docs/notes/*.md` numbers come from a re-run cell of `notebooks/sweep_analysis.ipynb` / `notebooks/lin_scaled_investigation.ipynb` or `load_runs`; **NEVER** a hand-typed list of group names. Propose the diff in chat before editing.

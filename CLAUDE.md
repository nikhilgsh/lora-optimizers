# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with this repository.

## Response style

- **Terse. No walls of text**, no recaps, no restated plans, no "honest caveat" preambles. Lead with the result/decision. One question at a time.
- **Don't dump large LaTeX/source blocks in chat, and don't write preview `.tex` files for review.** Chat is the default channel, but fenced ` ```latex ` blocks are for SHORT snippets only — a specific sentence, equation, or a targeted old→new that needs sign-off. For a large edit: discuss the plan and load-bearing wording in prose, get approval, apply directly to the file, and let the user review via `git diff` / the editor — never a wall-of-LaTeX dump or a preview file. (Bare `$...$` / `\cmd` LaTeX in chat prose is hook-blocked; use Unicode inline for math.)
- **Math discussion is equation-first.** Define every symbol on first use (shape + meaning), then write the actual update/derivation as equations. Do NOT describe an update in prose or gesture at "metrics"/"powers of D̄" without the algebra. Show the substitution and the resulting expression — formal results, not hand-waving.
- **LaTeX accent consistency.** Lowercase variables/functions use `\tilde`, `\bar`, `\hat`; uppercase variables use `\widetilde{}`, `\overline{}`, `\widehat{}`. Examples: `\tilde{g}`, `\bar{m}`, `\hat{q}` vs. `\widetilde{G}`, `\overline{\Sigma}`, `\widehat{M}_A`. When a variable has subscripts, put them outside: `\widetilde{G}_A` not `\widetilde{G_A}`.
- Don't oscillate: name where a claim is grounded (paper/code/derivation) before asserting it; if you contradict an earlier claim, say which was wrong and why.
- **Accept the user's evidence and premises.** If the user says the experiments show X (e.g. "k2 is a no-op"), treat X as established. Do NOT re-litigate it, re-label it "confounded"/"unproven", or keep demanding your own re-run to "prove" it. Work forward from their premise.
- **No undefined jargon nouns in paper/notes prose — name the symbol or the plain object.** Banned as standalone nouns: **"core"** (do NOT write "the $r\times r$ cores", "partner-Gram core", "the shared/memoryless core") — say the defined symbol ($C_A$, $C_B$, "the $r\times r$ matrices") or the plain update ("the partner-Gram update", "the family's base update"). Same treatment for any evocative-but-undefined noun ("the bulk", "the head/tail", "mass", "scope", **"partner factor"**, **"gauge"** (bare, say "rescaling" / "the rescaling $(A,B)\mapsto(cA,c^{-1}B)$"; "gauge-invariant" is fine WITH an inline definition, e.g. "not gauge-invariant, that is, its update to $BA$ changes under the rescaling $(A,B)\mapsto(cA,c^{-1}B)$")): bind it to a symbol/formula at first use or use the plain phrase. For the LoRA factors specifically, name the symbol — "$B$ (resp.\ $A$)", not "the partner factor". **"cell"/"cells"** (the workload-registry term for a (model, dataset, rank) experiment combination) is banned in `paper/manuscript/` prose — say "setting" or name the combination plainly ("each model on both corpora"), never "wins in every cell"; it stays fine in code, internal `~/lora` notes, and chat. If a noun names a thing you can point to with a symbol, use the symbol.
- **Paper LaTeX: spectral/operator norm is `\norm{X}_2`, never `\sigma_max(X)`/`\smax(X)`.** A matrix's spectral norm in `paper/manuscript/` uses the `\norm` macro (`\DeclarePairedDelimiter{\norm}{\lVert}{\rVert}`) — e.g. `\norm{A}_2`, `\norm{B\dot A+\dot B A}_2`. Reserve `\smax` **only** for the appendix estimator, where it literally names the top singular value the power iteration estimates. Notation anchor in the symbol list: `\norm{M}_2=\smax(M)`. **In prose call it the "spectral norm", not the "operator norm"** — the paper has committed to the spectral-norm term.
- **Magnitude wording (paper).** The factor step is *set* / *rescaled* to spectral norm $\rho$, and the merged update is *bounded* by $\eta$ (the paper's $\norm{U}_2\le\eta$, `eq:ours-prodcap`). Don't write "pin"/"re-pin", and don't pad with filler like "radius" or "cap" — $\rho$ is the spectral norm the step is set to, $\eta$ the bound.
- **Never frame \methodname{}/the method as "building on", "extending", or "improving" Product Muon (paper).** This inverts the dependency and is inaccurate. Product Muon is a *special case* of \methodname{} — the ablation with curvature metric $=$ identity ($P=I$, $Q=I$) AND magnitude control removed (component ablation, `app:memoryless`) — and the concurrent Product Muon variants (iMuon, LoRA-Muon) are baselines \methodname{} beats, so "builds on Product Muon" cedes novelty to them. The two share ONLY the product-linearized LMO scaffold (the `eq:DeltaW-lin` linearization $+$ subadditive split). Correct framing: state that shared structure, then say \methodname{} *differs* — it sets the direction from a curvature metric (derived from per-sample loss control) and sets the factor-step magnitudes by a separate rule. Product Muon is the foil/special case, never the foundation.
- **No evocative experiment-setting labels in paper prose — name the actual config.** Banned: **"production setting"**, **"hero"** (banned OUTRIGHT in `paper/manuscript/` prose — not just "hero setting/run" but ANY reader-facing use, e.g. never write "Llama-3.2-1B is the hero"; the `fig:hero` LaTeX label name is fine because it renders as "Figure 1", the ban is on prose words only), and the same family the /writing skill bans ("showcase", "the X arm", "production batch"). In the manuscript, say the concrete config instead — "at rank $r=256$ and our batch of $32768$ tokens", "Llama-3.2-1B on math at $r=256$" — or just point at the figure ("Llama-3.2-1B is in \Cref{fig:hero}") — not a framing noun standing in for it. (These shorthand labels are fine in internal `~/lora` notes and chat; the ban is for `paper/manuscript/` prose.)
- **No disclaimers of claims never made (paper).** Don't append "we report this as an empirical correlation, not a mechanism" (or "not a proof"/"not causal") when the prose never asserted that mechanism/proof. State the result plainly and stop. See /writing §3.

## Project Overview

This is a lean LoRA optimizer comparison playground in the style of `modded-nanogpt`. The goal is **optimizer comparison**, not best-model production: hold everything else fixed and measure how LoRA optimizer choices affect held-out loss, throughput, and memory when adapting a general LLM to code.

Default course (paper-aligned): base model `meta-llama/Llama-3.2-1B`, code dataset OpenCoder `opc-sft-stage2`, entry point `train_lora.py`. The paper spans four bases (OLMo-2-1B, Llama-3.2-1B, Qwen2.5-1.5B, Llama-3-8B) × three corpora (OpenCoder code, OpenMathInstruct-2 math, Aya Bengali); the hero setting is Llama-3.2-1B / OpenMathInstruct-2 / r=256. Use general base models only; do not default to code-specialized bases. (`train_lora.py`'s bare argparse defaults remain the legacy `allenai/OLMo-2-0425-1B` + Magicoder, overridden by `--model_name`/`--data_dir` in every sweep and in the paper; the loader resolves the dataset from `--data_dir` and ignores the stale `--dataset_name` default.)

Read `docs/experimental_protocol.md` and `docs/model_dataset_selection.md` before changing model, data, metrics, or smoke-test settings.

## Commands

```bash
# Run unit tests (CPU-only, no GPU needed)
python -m pytest tests/test_lora_utils.py -q
python -m pytest tests/test_svd_oracle.py -q
python -m pytest tests/test_train_helpers.py -q

# Inspect CLI
python train_lora.py --help

# Functional GPU smoke test (use local fixtures to skip dataset download)
python train_lora.py \
  --device cuda \
  --model_name allenai/OLMo-2-0425-1B \
  --train_file tests/fixtures/tiny_code_train.jsonl \
  --eval_file tests/fixtures/tiny_code_eval.jsonl \
  --optimizer adam-lin-lora \
  --max_steps 1 --eval_every 1 \
  --batch_size 1 --grad_accum_steps 1 \
  --max_seq_length 128 --lora_r 4 --lora_alpha 4 --bf16
```

Default local conda environment: `ffcv-pl`. Always set `WANDB_MODE=offline` for W&B runs. Do not install or mutate environments — report missing dependencies.

## Paper manuscript (Overleaf sync)

The paper lives in `paper/manuscript/` (main file `main.tex`), synced to the Overleaf project's git bridge via the `overleaf` remote (`https://git.overleaf.com/<id>`) — direct, no GitHub middleman. A normal `git push origin` does **NOT** update Overleaf. `./paper/sync.sh` is **not** `git subtree`; it syncs the `paper/manuscript/` tree directly with `git commit-tree`/`git merge-tree` (see the script header).

- **Commit manuscript edits first** — `./paper/sync.sh push` ships `HEAD:paper/manuscript` (the committed tree), not the working tree. Then `git push origin main` separately, or use **`./paper/sync.sh publish`** to do both pushes in one call (it refuses if `paper/manuscript/` is dirty, or — like `push` — if Overleaf advanced).
- `push` refuses if Overleaf advanced since the last sync (`refs/sync/overleaf-main` ≠ `overleaf/main`) — run **`./paper/sync.sh pull`** first.
- `pull` does a 3-way merge and **overwrites the working `paper/manuscript/` tree** (no `git merge`, so no `MERGE_HEAD`; conflicts are textual markers only) and advances the sync ref to the Overleaf tip. **Commit any local working-tree edits first** — the overwrite rebuilds the files from `HEAD:paper/manuscript`, so uncommitted edits are silently destroyed (not stashed). You **must** then `git add paper/manuscript && git commit` the merged tree — otherwise the next `push` reverts Overleaf's edits.
- **Git-bridge-outage fallback — the `lora-paper` GitHub mirror.** The Overleaf project also syncs to `git@github.com:nikhilgsh/lora-paper.git` via Overleaf's GitHub integration (added here as the `overleaf-github` remote; the mirror keeps `main.tex`/`references.bib`/etc. at the repo root, matching the `paper/manuscript/` tree). This path is served by different infrastructure than `git.overleaf.com` and stays up during git-bridge outages, so when `./paper/sync.sh pull` cannot reach the bridge (`git.overleaf.com:443` hangs; check `status.overleaf.com/api/v2/components.json` for the `Git Access` component), reconstruct the pull from the mirror:
  - `git fetch overleaf-github`, then 3-way merge with base `refs/sync/overleaf-main`, ours `HEAD:paper/manuscript`, theirs `overleaf-github/main`. Build `ours`/`theirs` as commits parented on the base so `git merge-tree --write-tree` finds the right merge-base (the mirror's history is an independent root, so it shares no ancestor otherwise); extract with `git archive <merged-tree> | tar -x -C paper/manuscript`; verify, then `git add paper/manuscript && git commit`.
  - **To _push_ during an outage, ship through the mirror in reverse** (a normal `sync.sh push` hangs on `git.overleaf.com`). First check the mirror sits at your base: `git fetch overleaf-github`, then `git diff --stat overleaf-github/main HEAD:paper/manuscript` should show only your intended change — if the mirror carries coauthor edits beyond your base, 3-way merge them in first (as above) or the push clobbers them. Then commit your manuscript tree onto the mirror tip and push: `NEW=$(git commit-tree "$(git rev-parse HEAD:paper/manuscript)" -p overleaf-github/main -m "sync: <msg>"); git push overleaf-github $NEW:main` — the mirror keeps files at repo root, so `HEAD:paper/manuscript`'s tree maps straight onto `main`. The edit reaches the **live** project only after you pull the GitHub changes into Overleaf from the UI (Menu → GitHub); the CLI cannot trigger that side, and it works despite the bridge being down because it is the GitHub integration, not `git.overleaf.com`.
  - **Do NOT advance `refs/sync/overleaf-main`** to a mirror commit — it must keep tracking the real `overleaf` remote so a proper `sync.sh pull` reconciles any edits made after the mirror snapshot once the bridge recovers. The mirror reflects Overleaf only as of its last GitHub-sync, which can lag the live project.
- Compile from `paper/manuscript/` with `module load texlive/20240312 && latexmk -pdf -interaction=nonstopmode main.tex` (the pinned TeXLive module is the canonical build — it has fonts like `libertinus` that `tectonic` fetches over the network and so cannot build offline); `conda run -n texlive tectonic --keep-intermediates --synctex main.tex` stays available as a faster cold-build check only for projects with no such fonts. Figure PDFs under `figs/` are tracked (Overleaf needs them); `main.pdf` and LaTeX build artifacts are gitignored.

## Architecture

```
train_lora.py           → thin entry point, calls lora_playground.train.main()
lora_playground/
  train.py              → full training loop, CLI arg parsing, dataset/tokenizer setup
  optim.py              → all optimizer implementations + build_optimizer() factory
  utils.py              → LoRA tensor utilities and SVD helpers
tests/
  fixtures/             → tiny JSONL files for GPU smoke tests
docs/
  experimental_protocol.md
  low_rank_peft_convention.md
  plans/full_finetune_svd_low_rank_oracle.md
```

### Training Modes and Optimizers

`train_lora.py` supports three `--training_mode` values:

- **`lora`** (default): wraps model with PEFT `LoraConfig`; LoRA-aware optimizers operate on `(A, B)` pairs; SVD optimizers are disallowed.
- **`svd_step_oracle`**: unfreezes dense target weights; each Adam step is projected to rank r via truncated SVD before application. Uses `SVDStepAdamW`.
- **`svd_cumulative_oracle`**: same, but accumulated displacement from initialization is projected to rank r, not each step individually. Uses `SVDCumulativeAdamW`.

`OPTIMIZER_CHOICES` in `optim.py` is the registry. `build_optimizer()` is the sole factory; add new optimizers there and register in `OPTIMIZER_CHOICES`.

### LoRA Factor Convention

PEFT convention throughout — A: (r, d_in), B: (d_out, r), adapter output = `(alpha/r) * B @ A`. All optimizer math uses this orientation. See `docs/low_rank_peft_convention.md`.

Custom optimizers collect pairs via `collect_lora_pairs()` in `utils.py` and operate directly on `A.grad`/`B.grad` without going through PyTorch's standard parameter-group mechanics. They store per-pair state in `self.pair_state` (a plain dict) rather than `self.state` to avoid conflicts with `Optimizer.state`.

**`pair_state` keys are serialized.** `checkpoint.py` persists every entry by key, so renaming one strands every checkpoint written before the rename — silently, because load inserts the unknown key and leaves the live buffer at its init value. Renaming a key therefore means declaring the old name in a `PAIR_STATE_ALIASES = {old: new}` class attribute (`checkpoint._pair_state_aliases` reads it off the optimizer, `load_checkpoint` applies it) and adding a test that an old-name checkpoint resumes. The map is scoped to the class deliberately: `AdamSOAPPolarProductLoRA` spells `L_A`/`R_B`/`Q_A`/`Q_B` with its own meanings and must never be translated. Two things the map has to get right — it is applied as one simultaneous permutation, because a name can be retired and current at once (`CurvatureWhitenLoRA`'s old eigenbasis `Q_B` became `U_B` while `Q_B` is now the free Kronecker factor); and an entry only counts as old-schema if it carries an alias key that is not live, which is derived rather than listed. An optimizer that never renamed a key declares nothing and gets an empty map, so it is protected structurally rather than by a guard. `CurvatureWhitenLoRA.PAIR_STATE_ALIASES` is the worked example.

### Key Math Utilities (`utils.py`)

- `spdify(M, eps)` — symmetrizes and adds δI, outputs float32
- `solve_spd(A, B)` — Cholesky solve AX=B
- `solve_sylvester(SB, SA, RHS)` — solves K·SA + SB·K = RHS via eigendecomposition; used by LinLoRA and AdamLinLoRA
- `truncated_svd(matrix, rank)` — Frobenius-optimal rank-r approximation
- `collect_dense_target_weights(model, target_modules)` — collects `TargetWeight` dataclass instances for SVD oracle modes; `all-linear` excludes `lm_head`

### Logging

Every training run emits JSON lines to stdout via `log_event()`: one `config` event at startup (includes full command line and git commit), and one `eval` event per evaluation step with `eval_loss`, `tokens_per_sec`, `peak_memory_mb`, etc.

## Cluster / sbatch conventions

These are the project-specific facts that global skills (`/slurm-submit`, `/disbatch`, `/run-env`) refer back to here.

- **Conda env**: `ffcv-pl` (activate with `source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl`). Do not install or mutate; report missing deps.
- **Wall-tier ladder** (`slurm_scripts/`):
  - `sbatch_4h.sh` — A100 4h
  - `sbatch_blackwell.sh` — Blackwell 8h (small Blackwell jobs only)
  - `sbatch_12h.sh` — A100 12h
  - `sbatch_24h.sh` — A100 24h
  - `sbatch_24h_h100.sh` — H100 24h
  - For Blackwell sweeps needing >8h, write a custom pending sbatch with a longer `--time` and the Blackwell directives copied from `sbatch_blackwell.sh`.
- **Default to `sbatch_24h.sh` (or 24h-equivalent) for**: any sweep at r ≥ 128, any sweep at ≥6000 training steps, any sweep using a new/un-measured optimizer family at production scale, any sweep where prior runs on similar workloads finished in >70% of wall.
- **Sweep `--time` is anchored on a MEASURED per-step cost, not a guessed ETA** (a 9000-step r64 sweep with a 12h wall on a ~3×-low ETA timed out at 98.7%). The contract, enforced by the strengthened `check_sbatch_wall_buffer.sh` hook on any sbatch that invokes `generate_task_file.py`/`disBatch`/`scripts/sweep`:
  - Declare `# MAX_STEPS: <N>` and `# TASKS_PER_GPU: <N>` (`= ceil(cells / gpus)`; 1 when gpus ≥ cells — the serial factor when disBatch streams more tasks than GPUs).
  - Declare a timing basis: `# TIMING_KEY: <hardware>/<model>/r<N>/<family>/ns<N>/k<N>` (looked up in `timing_registry.json`; a **miss BLOCKS**), or inline `# TIMING_MEASURED: <s_per_step> s/step <source>`.
  - The hook requires `--time ≥ MAX_STEPS × s_per_step × TASKS_PER_GPU × 1.5`. The registry `s_per_step` is **wall-inclusive** (eval+diagnostics+checkpoint) and **hardware-keyed**, so the 1.5× covers same-pool node variance — do NOT pre-inflate the stored value.
  - **The registry amortizes measurement**: measure a config once and reuse it. Seed/extend from any completed run's log: `python -m lora_playground.timing record <log.out> --hardware <hw>`. `lora_playground.timing.lookup(cfg)` / `make_key(...)` build the key; the registry stores `git_commit` so the hook *warns* (not blocks) when `optim.py` changed since the measurement.
- **All sweep wrappers under `scripts/sweep/` MUST wire checkpointing** (`--checkpoint_dir`/`--resume_from` via the injected `CHECKPOINT_DIR` env var; canonical `ckpt_args` block in any current wrapper). `tests/test_sweep_scripts_checkpoint.py` enforces this with zero exemptions. Cleanup is automatic in `train.py`: `--checkpoint_keep_last 2` prunes during the run, a clean finish `rmtree`s the dir, and a NaN-abort/timeout **retains** the latest `ckpt_step{N}` so `--resume_from` recovers it. Both `submit.sh` and the disbatch skill's self-contained sbatch template inject `CHECKPOINT_DIR` per task (opt out with `NO_CHECKPOINTS=1`).
- **`rocky9` reservation (Flatiron cluster).** Gates **multiple GPU classes**, not just Blackwell. Every sbatch hitting one of these MUST include `#SBATCH --reservation=rocky9` or the job sits PD with `ReqNodeNotAvail,_UnavailableNodes:workergpuXXX` indefinitely (node state shows `IDLE+RESERVED` or `MIXED+RESERVED`):
  - **Blackwell RTX PRO 6000** (`-p gpu --constraint=rtxblackwell`, workergpu[171-193])
  - **gpuxl H200** (`-p gpuxl --constraint=h200`, workergpu[301-324])
  - **gpuxl H100** (`-p gpuxl --constraint=h100`, workergpu[201-226]) — some nodes
  - **Always check** `scontrol show reservation rocky9` for the live node list before assuming a (partition, constraint) is reservation-free.

  If a job is already PD without the reservation: `scontrol update jobid=<id> reservation=rocky9` — typically starts within seconds. The `-p gpu --constraint=a100` / `-p gpu --constraint=h100_pcie` paths do NOT need this reservation.
- **Per-task `--cpus-per-task`**: 8 for the standard sbatch templates here.

## Coding Conventions

- PascalCase for optimizer classes, snake_case for functions
- New optimizers: add class to `optim.py`, add entry to `OPTIMIZER_CHOICES`, add branch in `build_optimizer()`, register in `OPTIM_COLORS` and at least one `OPTIM_FAMILIES` set in `lora_playground/plot_utils.py` (the orphan-warning fires at notebook startup if you forget the family).
- Optimizer math operates in float32 (cast inputs, cast updates back to param dtype/device before applying)
- **`CurvatureWhitenLoRA` symbols track the manuscript: `P`/`Q` with subscripts for preconditioner factors, `U` for eigenbases** — `r×r` slots `P_A`/`Q_B`, eigh eigenbasis `U_A`/`U_B`. Never `L_A`/`R_B` (those stay `AdamSOAPPolarProductLoRA`'s). A rename agreed in conversation lands in the same edit pass, or the two spellings coexist.
- Tests: shapes, dtype/device behavior, numerical residuals, determinism on tiny tensors; CPU-only for unit tests; GPU required for functional smokes
- **Spectral-norm rescaling is load-bearing.** Any optimizer that divides by an
  estimated `sigma_max` must defend against underestimated denominators.
  Power iteration returns `‖Mᵀv_K‖ ≤ σ_max` for its final iterate, so the
  estimate is a LOWER bound; with a cold, stale, zero, or nearly-orthogonal
  start vector the error is unbounded (`σ̂ ≈ σ₂ ≪ σ₁`), and an under-estimated
  denominator silently overscales updates while all tensor shapes look correct.
  Prefer a guarded batched/block estimator with deterministic starts and
  lower-bound floors. When changing a `sigma_max` estimator or call site, add a
  known-positive regression for a bad start vector and run a high-rank GPU smoke
  that checks eval loss, `param_l2`, and nonfinite gradient counts. The
  no-`sigma_max`-divide arm of the same optimizer passing is not evidence the
  divide arm is safe. **Fix the under-estimate at the SHARED estimator, never
  per-call-site.** The bias is a property of the estimator (start vector,
  iteration count), so it bites EVERY site that divides by `sigma_max` — the
  polar/NS pre-norm AND the final `ρ/σ_max(ΔW)` rescale AND the
  `ρ = lr/(σ_max(A)+σ_max(B))` denominator; patching one site leaves the
  identical bias in the others. Put the guard inside the estimator
  (`_smax_warm`): floor at `max(row L2 norm, col L2 norm)` — a deterministic
  lower bound on `sigma_max` (each row norm is `‖Mᵀe_i‖`) that caps the
  worst-case overscale at `√m`, since `σ_max² ≤ Σ_i ‖row_i‖² ≤ m·max_i‖row_i‖²`
  — AND run enough iterations (~8; short warm starts under-estimate). A
  lower-bound floor alone does not fix the bias drift; you need both. The floor
  plus a single deterministic `M·1` cold start is a sufficient guard; an extra
  one-hot basis-vector fallback is not needed, because it would change the
  estimate only on the measure-zero set (`M≠0` with `M·1=0` exactly), and `M=0`
  returns `0` regardless.
- **Never use a full SVD / `eigh` to get a scalar `sigma_max` (or `lambda_max`).**
  `torch.linalg.matrix_norm(X, ord=2)` is a *full SVD* — it was ~80% of the
  curvature-whiten-polar step (224 SVDs/step, ~30 ms each; killing it gave 4.4×).
  Use the library power-iter — `spectral.sigma_max_power_iter` /
  `sigma_max_power_iter_batched` / `lambda_max_power_iter_psd_batched` (matvec-based,
  warm-startable via a cached `v_init`) — and **do not hand-roll** one (library-first;
  grep `lora_playground/spectral.py` before writing any spectral estimator). Reserve
  SVD/`eigh` for when you genuinely need the full spectrum (e.g. the one-time eigenbasis
  seed in a periodic refresh), never for a single top singular/eigen value.
- **Notebook analysis cells: check `lora_playground/plotting/` first.** Before writing a custom aggregation+plot function for a new comparison cell, grep the plotting package for a primitive that already does it: `compare_variants_figure` (label→extra_where dict, final-vs-lr + best-lr trajectory + summary table with Δσ), `standard_sweep_figure`, `sweep_figure_with_auto_ylim`, `distinct_palette`, `filter_baseline`, `filter_variants`. New comparisons are usually one call into the library plus a small variants dict — not a 100+-line cell that duplicates loader/aggregation/plotting bookkeeping. Add to the library before forking that pattern across multiple cells.
- **Mark the optimal learning rate with a same-color filled star, never a ring/circle.** Match `fig3`/the transfer figure in `lora_playground/plotting/paper_figs.py` (`ax.plot([b],[y],"*", ms=star_ms, color=<series color>, mec="white", mew=0.5, zorder=5)`). The star takes the series' own color. Do not use a hollow `marker="o"` ring (this is distinct from the crossing-point dot that marks where a curve reaches AdamW's loss — that stays a small filled `o`).
- **No plot text may overlap another element — fix it by PLACEMENT, never a masking box, and verify by rendering.** Every text element (annotation, callout, legend, inline label, title) must sit in genuinely empty space, clear of curves, markers, error bands, other text, and the axes frame. A white/semi-opaque `bbox` or `framealpha` legend box is NOT an acceptable fix — it admits the text is over a curve and hides the collision; do not use one to "solve" overlap. Resolve it by moving the text instead: (1) **put it in clear space** — pick the legend `loc`/`bbox_to_anchor` (place it fully OUTSIDE the axes when the panel interior is busy, e.g. `loc="center left", bbox_to_anchor=(1.02, 0.5)` — `fig3`'s rank legend) or the annotation anchor to land in an empty region; (2) **lift it clear of the curves under its own x-footprint** — scan the lines already on the axis and place the label just above the highest one in that x-window, so it clears every curve by construction (`_annotate_speedup` in `lora_playground/plotting/paper_figs.py` does exactly this for the "N× fewer steps" label; `fig1`/`fig_ood` route through it). After writing/editing ANY plotting code you MUST render the figure and `Read` the saved `.png` to confirm nothing collides — you cannot judge overlap from the code. Never hand-place a bare `ax.text`/`ax.annotate` over the plotting area, and never declare a figure done without viewing the rendered image.

## Experiment Rules

Fix across all optimizer comparisons: model name, dataset + split seed, sample counts, LoRA rank/alpha/dropout, target modules, sequence length, batch size, grad accumulation, dtype, compile mode, eval cadence. Use held-out eval loss for hyperparameter selection (never training loss). Hardware comparison baseline is A100; local RTX A6000 is acceptable only for functional smokes, not for timing or optimizer comparisons.

**LR schedule: constant, no warmup, no cosine.** All sweeps in this project use `train.py` defaults `--lr_scheduler_type constant --warmup_steps 0`. The LR shown in the `config` event and per-eval `lr` field is the LR used at every step — `max_steps` does NOT alter the per-step LR. Loss trajectories at the same `(lr, init, optimizer, seed, lora_r, data_pipeline_version, git_commit)` and same step index are directly comparable across runs regardless of each run's `max_steps`. **Do NOT invoke "different cosine schedule" or "warmup phase" to explain pilot-vs-full-horizon trajectory discrepancies — neither exists here.** If two runs at the same step and same params differ in loss, the cause is elsewhere (code change at the git_commit boundary, sampler/dataloader seeding, diagnostics that mutate state, off-by-one in optimizer init) and must be tracked down rather than rationalized via an imagined schedule.

**Canonical comparison horizon — depends on data pipeline version:**

- **`unpacked_v0` (legacy, pre-2026-05-08): 2000 steps.** All historical `lr_sweep_2k`, `optim_compare_high_eta_2k`, and `h*_*_2k` log groups use this horizon. Baseline numbers (AdamW 0.7579 at η=3e-4, adam-lin-lora 0.7564 at η=1e-3, etc.) are at step 2000 under this version.
- **`packed_v1` (current): 4000 steps** with `--eval_every 200`. All chord-tight / polar-product family runs from 2026-05-08 onward use this horizon (`chord_tight_diag_4k_r16r64_blackwell`, `chord_direction_4k_r16r64_blackwell`, `frob_k{1,3}_4k_r16_blackwell`, `adamw_lr_sweep_packed_4k_r16_blackwell`, etc.). Packing roughly halves per-step token density vs the legacy unpacked path, so the step count was doubled to keep total tokens-seen comparable.

Mechanism probes (cosine trajectories, conditioning, etc.) run to the same horizon as the regime. Short pilots (500-step etc.) are reserved for η-ranking-selection only, never for measurement (per the global "match canonical horizon" rule). Do NOT muscle-memory "2k" when working in the `packed_v1` regime — use 4k.

**Data-pipeline boundary (2026-05-08): `unpacked_v0` → `packed_v1`.** New runs default to `packed_v1` (sequence-packed train side, pad-to-max eval, prompt-masked loss). Numbers across versions are NOT comparable — prompt-mask alone changes the loss objective, and packing changes per-step token density. Filter analyses with `load_runs(where={"data_pipeline_version": ...})`. AdamW noise-floor re-anchor under `packed_v1` is mandatory before any new optimizer Δ claim transfers; until then, optimizer-vs-optimizer comparisons must stay within a single version. See `docs/notes/polar_product/data_pipeline_followups.md` and `lora_playground/data.py`.

**Timing benches: `--optim_diagnostics_every 1` is a trap.** `_emit_basic_diagnostics` does a per-pair `B @ dA` matmul on the OUTER `(d_out, d_in)` shape PLUS ~10 `float(tensor)` syncs per pair. At r=256 all-linear (112 pairs) called every step, this adds ~5+ s/step of pure instrumentation — verified to be the entire "15× chord-tight vs AdamW" wall delta. Production sbatches default to `--optim_diagnostics_every 80`; bench cells measuring per-step wall, tok/s, or fraction-of-step MUST use ≥20 (preferably `--no-log_basic_diagnostics`). If a bench needs per-step c-trajectories or similar, run a SECOND non-timing cell with `--optim_diagnostics_every 1` for the trajectory and the timing cell with diagnostics off — do not conflate the two.

**Benchmark the PRODUCTION config, not library defaults.** Any profiling / timing / speed comparison MUST use the exact flags the optimizer's production sweep wrapper passes (grep `scripts/sweep/` for the optimizer — e.g. `--precond_method higham`, `--ns_steps`, `--picard_iters`), NOT `build_optimizer`/argparse defaults. `build_optimizer` defaults `precond_method="eigh"` — a slow per-pair `_spd_inv_half` eigh fallback — while EVERY production chord-tight/polar sweep passes `higham` (a batched, eigh-free refresh). Benchmarking the default silently measures a code path production never runs (it produced a bogus "chord-tight does a 1.1 s per-pair-eigh refresh / curvature-whiten is cheaper" comparison). Either pass the production flags explicitly, or drive the bench through the actual sweep wrapper. When in doubt, print the resolved config (`precond_method`, `ns_steps`, dtype, compile) at the top of every bench. And any *cadence* claim ("Higham refreshes every step", "amortized 1-in-K") must cite the **consuming gate's** `file:line` (e.g. the `if (step-1) % refresh_every == 0:` at `optim.py:5885`), not just the knob's default value or sweep flag — the default tells you the value, only the gate tells you what that value does.

## Sweep manifests — pointer to a mechanically-enforced contract

This section is a **navigation aid**, not the contract itself. The contract is enforced mechanically by three choke points; this doc just tells you where to look when one of them refuses:

1. **`slurm_scripts/submit.sh` refuses to submit without `SWEEP_SCOPE`** — exits non-zero with a list of known scopes. You cannot submit an untagged sweep.
2. **`lora_playground.manifest.load_manifests(strict=True)` raises `UntaggedSweepError`** if any populated log dir lacks a manifest or has empty scope. `strict=False` opts out for ad-hoc exploration.
3. **`tests/test_manifests.py`** walks `logs/` and fails CI on missing/corrupt/empty-scope manifests.

The data flow: `submit.sh` writes `logs/<group>/run_info/meta.json` at submission. Analysis tooling consumes manifests via `lora_playground.loader.load_runs(where=...)` (predicate-based) — never raw directory listings or hand-maintained tuples of group names.

### Loader (current path) — `load_runs(where=…)`

New code uses `lora_playground.loader.load_runs(where=…)`. The `where` dict is one predicate per cfg field; literals match equality, lists/sets/tuples match membership, callables match by predicate. Scope strings are metadata only — they do NOT drive loading. Example:

```python
from lora_playground.loader import load_runs
runs = load_runs(where={"optimizer": ["adam-polar-product-lora", "adamw"], "lora_r": 64})
```

Companion: `inventory_runs(logs_root)` returns a structured audit (orphaned groups, optimizers in logs but missing from `OPTIM_COLORS`, lr-pinning per cell). The audit cell at the top of `sweep_analysis.ipynb` calls it and prints the report — single source of truth for "what could be silently wrong."

To **exclude an old sweep** from analysis, delete its log dir. Newest-wins-on-collision (in `merge_runs`) handles "rerun supersedes old" automatically when the new sweep covers the same configs.

**Dirty-tree exclusion keys on `execution_source_dirty`, NOT `git_dirty`.** A run's cfg carries both. `git_dirty: true` fires for ANY uncommitted change including **untracked scratch files** (e.g. `bench_polar_out/`, ad-hoc logs) — this is audit-only and does **not** exclude the run. The loader's Phase-4 dispatch (`loader.py` `_resolve_effective_commit`, ~line 841) is: if `execution_source_dirty` is false, the run resolves to its `git_commit` and **loads normally** regardless of `git_dirty`. `execution_source_dirty` is true only when the train.py **import-closure** (`lora_playground/*.py`, `train_lora.py`, the sweep/sbatch shell scripts in `execution_source_paths`) has uncommitted changes at submission — that, and only that, requires a commit or a `dirty_attestation` to load. So: untracked scratch files in the tree are harmless to analysis; `submit.sh`'s `check_clean_tree.sh` likewise scopes to the import-closure, not the whole tree. (Stop re-deriving this each session — this paragraph is the answer.)

### Updating docs/notes from sweep data — mandatory provenance

Before writing any numerical claim to `docs/notes/*.md` (final losses, Δ vs baseline, "best η", "pinned/not pinned", leaderboard rows), the source MUST be one of:

1. Re-executing the relevant cell in `notebooks/sweep_analysis.ipynb` or `notebooks/lin_scaled_investigation.ipynb` and reading the actual output.
2. A direct call to `lora_playground.loader.load_runs(where=…)` from a fresh script.

**NEVER** a hand-typed list of group names. Hand-typed lists drift from the manifest and silently miss data, producing phantom "pinned at boundary" / "missing data" claims. If you find yourself writing `groups = ['foo_2k', 'bar_2k', ...]`, stop — call the loader.

All numbers in `docs/notes/*.md` are single-seed at the canonical 2k-step horizon unless explicitly multi-seed. Do NOT use vague significance qualifiers — no "within jitter", no "≈ noise", no arbitrary thresholds (0.5%/1%/etc).

**Use multi-seed AdamW as the workload's σ.** `logs/adamw_multiseed/` (params: `adamw_multiseed.json`, seeds 1-4 at η=3e-4) is the project's noise floor at the canonical 2k-step horizon: **r=16 std ≈ 0.0006 (2σ ≈ 0.0012), r=64 std ≈ 0.0007 (2σ ≈ 0.0014)**. When characterizing optimizer Δ values, compute Δ / σ_AdamW and state σ-units explicitly ("X is 2.3σ above Adam-polar"). Reserve "within noise" for |Δ| < 1σ. Do NOT claim "near-equivalent", "matches", or "saturated" without checking the σ-units. Multi-seed verification of variant optimizers themselves is still deferred — but AdamW's σ is the right anchor for characterizing single-seed variant Δ values.

**`packed_v1` σ — use this, not the 2k numbers above.** AdamW multiseed anchors:
**r=16 σ ≈ 0.00154, r=64 σ ≈ 0.00157** (OLMo-2-1B / magicoder-packed / 4000 steps,
η=3e-4). `SIGMA = 0.0017` in `paper/paper_plots.ipynb` is the conservative rounding
and is the number to quote. Enumerate anchors with `load_runs(where={"optimizer":
"adamw"})` grouped by (model, data_dir, lora_r, max_steps, data_pipeline_version, lr)
— `logs/adamw_multiseed/` is the legacy group, not the only one.

**A cell mismatch is not grounds to refuse a σ-attribution.** No multiseed run exists
at every (model, dataset, rank) and none is needed: quote the nearest `packed_v1`
anchor, name it, report Δ/σ. Do not answer "cannot tell" or propose a fresh
multi-seed sweep — that spends GPU-hours re-deriving what this rule already
approximates. New seeds only when the deciding Δ is within ~2× of σ.

Workflow for `docs/notes/*.md` data-derived edits: pull data via canonical loader → propose concrete diff in chat → user confirms → edit. Never write multi-paragraph data-derived sections in a single unsupervised pass.

**Submitting a sweep:**

```bash
SWEEP_SCOPE="ext_compare,polar_family" \
SWEEP_PURPOSE="E2: AdaMuon-faithful + polar-product geometry" \
./slurm_scripts/submit.sh params/<sweep>.json <group> <n_gpus> [scripts/sweep/sweep_2k_r_diag.sh] [slurm_scripts/sbatch.sh]
```

To exclude an old sweep from analysis, delete its log dir.

**Known scope tags** (one or more, comma-separated):

| scope                      | when to use                                       |
|----------------------------|---------------------------------------------------|
| `ext_compare`              | extension-family optimizer comparison (post-, matrix-, polar-product variants) |
| `muon_family`              | Muon / AdaMuon / ProductMuon variants             |
| `all_optimizers`           | comprehensive optimizer comparison at **fixed r=16** (the reference overlay scope; do NOT tag rank-extension runs with this) |
| `r_extension`              | rank-extension sweeps (r ≠ 16, typically r ∈ {64, 128, 256, …}); kept distinct from `all_optimizers` so the r=16 reference set stays clean |
| `loraplus_family`          | AdamW + LoRA+ B-multiplier sweeps                 |
| `svd_oracle`               | SVD step / cumulative oracle modes                |
| `diagnostics`              | runs whose primary purpose is per-step probes (cos, σ(S), conditioning) |
| `lin_scaled_investigation` | H1–H5 lin/scaled-lora investigation               |
| `polar_family`             | spectral-product polar updates                    |
| `winner_rerun`             | re-run of a known-best config (typically with diagnostics enabled) |
| `pilot`                    | short-step (~500) ranking-selection runs (analysis ignores) |
| `legacy`                   | older sweeps kept for reference; usually excluded |

Schema in `lora_playground/manifest.py`; loader in `lora_playground/loader.py`. **Bare `sbatch` invocations bypass the contract — always go through `submit.sh` (or `/disbatch` skill).**

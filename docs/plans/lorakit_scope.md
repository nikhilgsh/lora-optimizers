# lorakit: scope of a shared LoRA library

Package name: `lorakit`. (`loralib` is taken on PyPI by microsoft/LoRA, with the same import name.)

Goal: one editable-installed package, `~/lorakit`, that holds the LoRA training pieces more than one project
re-implements, in the style of `~/ml_utils` (`src/` layout, `pyproject.toml`, `pip install -e --no-deps`) and
`~/nla` (`nlalib`). Donor: `lora_playground/`. Nothing has moved yet.

## Survey: who trains LoRA adapters

| project | LoRA code | overlap with `lora_playground` |
|---|---|---|
| `~/lora` | `lora_playground/` (PEFT, 39 optimizer classes in `optim.py`, packed_v1 data, resume) | donor |
| `~/moefication` | `src/train_lora_postprune.py` (HF `Trainer`, `get_peft_model`), `src/lora_utils.py` (`build_lora_config`, `apply_init_b`), `src/eval_lora.py` (generation) | PEFT build; packing is concat-and-chunk (`pack_sequences`, documents attend across boundaries), not packed_v1 |
| `~/polora` | public release: `polora/optim.py` (`Polora`, own `collect_lora_pairs`), `polora/utils.py` (power iteration, Polar Express, NS inverse sqrt) | copy of PoLoRA + pair collection; torch-only by design |
| `~/lora-muon-slim` | standalone `ChordTightCleanLoRA` with its own `collect_lora_pairs`, power iteration, Higham | copy of one optimizer + pair collection |
| `~/polora-tanya` | own `LoRALinear` (`lora/module.py`), not PEFT; coauthor repo | none to share (different layer type) |
| `~/mupiler` | no LoRA training; `scripts/sstar_transfer_data.py` only reads `~/lora/logs` | reads run records |

Fused LoRA layers: no `lorakit/` directory exists yet in `~/lora`, any `git worktree list` entry, or `~/lorakit`
at the time of this survey. The layout below reserves `lorakit.layers` for it.

Already shared, so out of lorakit's scope: checkpoint I/O mechanics (`ml_utils.checkpoint`, used by
`checkpoint.py`), JSONL logging (`ml_utils.jsonl_log`), sweep machinery (`ml_utils.staged_sweep`,
`ml_utils.multiqueue`, `ml_utils.param_sweep`, `ml_utils.sbatch_prepcheck`), spectral estimators
(`nlalib.power`; `lora_playground/spectral.py` is a `sys.modules` alias to it).

## 1. What goes in v1, and why

Criterion: generic to any PEFT LoRA run, small, already covered by CPU tests, and either duplicated elsewhere or
needed by the optimizers that move.

| v1 module | donor | what it does | why v1 |
|---|---|---|---|
| `lorakit.pairs` | `utils.collect_lora_pairs`, `collect_lora_pairs_named`, `effective_lora_delta`, `svd_to_lora_factors`, `override_lora_init`, `balance_lora_pair` | enumerate `(A, B)` factor pairs in `named_modules` order; init and gauge helpers | copied three times (polora, lora-muon-slim, lora); every pair optimizer depends on it |
| `lorakit.model` | `training_kernel.build_peft_model`, `block_linear_names`, `_resolve_auto_attn`, `_apply_liger`, `PeftModel` | PEFT wrap, attention fallback, Liger, gradient checkpointing, compile and DDP wrap order, returning `bare_model`/`train_model` | ordering bugs (DDP vs compile vs pair snapshot) were the reason the kernel exists; any second project hits them |
| `lorakit.step` | `training_kernel.run_one_train_step`, `batch_to_device`, `count_tokens`, `distributed.py` | grad-accum inner step, token counting, DDP init and weighted all-reduce | generic, small, tested (`test_training_kernel_zero_token.py`) |
| `lorakit.data` | `data.py` (274 lines, torch only) | `pack_documents`, block-diagonal causal mask, per-doc `position_ids`, `PackingCollator`, `PadToMaxCollator` | no cross-document attention; static shapes for compile; moefication's packing lacks both |
| `lorakit.eval` | `train.evaluate`, `evaluate_rng_neutral` | token-weighted held-out NLL, DDP-reduced, optionally RNG-neutral | ~35 lines today buried in a 3774-line `train.py` |
| `lorakit.checkpoint` | `checkpoint.py` (614 lines, on `ml_utils.checkpoint`) | adapter + `pair_state`/`group_state` save and load, `PAIR_STATE_ALIASES` staged renames, `prune_checkpoints`, `retain_only_checkpoints`, RNG capture | every pair-state optimizer needs resume; the alias logic is subtle and must exist once |
| `lorakit.optim` | curated subset of `optim.py` + `optim_specs.py` / `optim_config.py` + `third_party/dimuon.py` | pair-state base protocol; `CurvatureWhitenLoRA` (PoLoRA, `kl-diag-polar-lora`), `LowRankCurvatureWhitenLoRA` (Nyström, `kl-lowrank-polar-lora`), vendored `Dimuon`, `LoRAPlusAdamW`; declarative `OptimizerSpec` registry | the arms new runs default to; the declarative builder, not the legacy `build_optimizer` (~100 kwargs) |
| `lorakit.compile` | `step_compile.py`, `optim_step_timing.py`, `_step_timer.py` | opt-in `torch.compile` of a whole optimizer step; synced per-step `optim_sec`/`refresh_sec`/`step_sec` timer | depends only on the v1 optimizers; useful for any project timing a LoRA step |
| `lorakit.layers` | fused-LoRA prototype (when it lands) | fused base + low-rank forward/backward | born shared, so no migration cost |

Generic numerics that the moved optimizers call (`spd_inv_sqrt_higham(_batched)`, `spd_frac_power_inv`,
`solve_sylvester`, `solve_spd`, `truncated_svd`, `spdify`, `_batched_polar`) go to `nlalib`, not lorakit, per the
standing NLA rule; lorakit imports them.

## 2. What stays project-local

- `train.py` (argparse, schedule variants, branch/EMA/BEMA probes, diagnostics cadence, config event): the
  experiment driver. It shrinks to calls into lorakit.
- The other ~33 optimizer classes in `optim.py` (polar-product, chord, SOAP, gauge, GaLore, PSI, coupled-core) and
  the legacy `build_optimizer`. Move a class only when a second project uses it.
- UCV adapters (`ucv_layer.py`), SVD-oracle training modes (`SVDStepAdamW`, `SVDCumulativeAdamW`), dense-target
  collection: hooks passed into `lorakit.model.build_peft_model` from `lora`, not branches inside it.
- Run records and analysis: `loader.py`, `run_records.py`, `run_schema.py`, `run_catalog.py`, `manifest.py`
  (scope tags), `workloads.py`, leaderboard, `publication_*`, plotting. Bound to `~/lora/logs` layout and paper.
  Exception: the config/eval event schema gets a documented spec in lorakit so mupiler-style readers stop parsing
  `command` strings.
- Timing registry (`timing.py`, `timing_registry.json`): its key (`ns_steps`, `picard`, optimizer family) is
  this project's cost model and `check_sbatch_wall_buffer.sh` reads the file at the repo root. Revisit when a second
  project wants measured walls; then the generic store goes to `ml_utils`, the key function stays per project.
- Sweep wrappers (`scripts/sweep/*.sh`, `slurm_scripts/`): per-project argv and checkpoint wiring; the generic
  parts are already `ml_utils`.
- Tokenization and dataset formatting (`format_example*`, `tokenize_splits*`, `load_datasets`): dataset-specific.
  Only the packing primitive moves.
- `~/polora` stays standalone (published, torch-only); it may later vendor from lorakit, never import it.

## 3. Package layout and API sketch

```
~/lorakit/
  pyproject.toml      # deps: torch; extras: hf = [peft, transformers], liger
  src/lorakit/
    pairs.py  model.py  step.py  data.py  eval.py  checkpoint.py  compile.py
    optim/__init__.py  base.py  curvature_whiten.py  lowrank.py  dimuon.py (vendored)  lora_plus.py  specs.py  config.py
    layers/            # fused LoRA
  tests/              # CPU-only, tiny tensors
```

```python
from lorakit.model import build_peft_model          # -> PeftModel(bare_model, train_model, ...)
from lorakit.pairs import collect_lora_pairs        # [(A (r, d_in), B (d_out, r)), ...] in named_modules order
from lorakit.optim import build, OptimizerConfig    # build(name, bare_model, OptimizerConfig(lr=...))
from lorakit.data import pack_documents, PackingCollator, PadToMaxCollator
from lorakit.step import run_one_train_step
from lorakit.eval import evaluate
from lorakit.checkpoint import save_checkpoint, load_checkpoint, prune_checkpoints
from lorakit.compile import enable_step_compile, OptimStepTimer
```

Contracts kept from the donor: PEFT orientation (`docs/low_rank_peft_convention.md`), optimizer state in
`self.pair_state` keyed by pair index, `PAIR_STATE_ALIASES` / `PAIR_STATE_ALIAS_STAGES` class attributes. New:
`GROUP_STATE_PERSIST` as an optimizer class attribute, replacing the module-level `_GROUP_STATE_PERSIST` tuple in
`checkpoint.py` that lists one optimizer family's keys.

Each moved `lora_playground` module becomes a `sys.modules` alias to its lorakit module, the pattern already used by
`lora_playground/spectral.py`, so existing imports, private names and monkeypatches keep working.

## 4. Migration order and gating tests

Each step: move, leave the alias, run the gate in env `ffcv-pl`, commit both repos. Equivalence tests compare
against the pre-move commit on tiny tensors (bitwise for eager code).

| step | moves | gate |
|---|---|---|
| 0 | scaffold, `python -m pip install -e ~/lorakit --no-deps` into `ffcv-pl` | `python -c "import lorakit; print(lorakit.__file__)"` resolves to `~/lorakit/src` (risk 5) |
| 1 | `pairs`, `data`, `eval`, `step`, `distributed` | `test_lora_utils.py`, `test_data_pipeline.py`, `test_packed_v1_tokenization.py`, `test_training_kernel_zero_token.py` |
| 2 | `model` (UCV and oracle modes as hooks) | step 1 tests + the CLAUDE.md one-step OLMo command for `lora`, `svd_step_oracle`, and a UCV run; pair order identical to pre-move |
| 3 | provenance: config event records lorakit commit and dirty state; lorakit paths join `execution_source_paths` | `test_execution_scope.py`, `test_execution_scope_check_clean.py`; a dirty lorakit file flips `execution_source_dirty` |
| 4 | `checkpoint` | `test_checkpoint.py`, `test_checkpoint_mu_port.py`, `test_checkpoint_pair_state_renames.py` (with `legacy_checkpoint_be54dfb.py`), `test_sweep_scripts_checkpoint.py`; `read_checkpoint` + key diff on one real on-disk checkpoint written before the move |
| 5 | numerics to `nlalib`; then `optim` subset + `specs`/`config` + vendored Dimuon | `test_optim_factory_equivalence.py`, `test_dimuon_lora.py`, `test_svd_oracle.py`, `nla` tests; old-name resume test per moved class |
| 6 | `compile` | `test_step_compile.py`, `test_optim_step_timing.py`; GPU smoke: 60 steps PoLoRA and DiMuon, loss trace against the pre-move commit, same config |
| 7 | first outside consumer: moefication's LoRA build or eval via `lorakit.model` / `lorakit.eval` | moefication's own LoRA preflight (`scripts/sweep/preflight_lora_run.py`) |

Step 3 precedes the first move of training-path code because once code lives outside `~/lora`, the run's
`git_commit` and the dirty-tree gate no longer cover it.

## 5. Risks

1. **Checkpoint key compatibility.** `pair_state` keys are serialized; a rename strands old checkpoints silently
   (load inserts the unknown key, the live buffer stays at init). Moving a class must not rename a key; any rename
   ships with `PAIR_STATE_ALIASES` and an old-name resume test. Aliases are class-scoped
   (`AdamSOAPPolarProductLoRA`'s `L_A`/`R_B`/`Q_A`/`Q_B` must never translate), and `CurvatureWhitenLoRA` needs its
   staged permutation (`PAIR_STATE_ALIAS_STAGES`) because `Q_B` changed meaning.
2. **Pickled skeletons and pair order.** `optimizer.pkl` and legacy `optimizer.pt` are pickles; any non-tensor object
   from a `lora_playground` module inside them unpickles by module path. The `sys.modules` aliases cover this until
   the last such checkpoint is gone; step 4's real-checkpoint read checks it. `pair_state` is indexed by the order of
   `collect_lora_pairs`, so that order is an API contract.
3. **Provenance gap.** `git_commit`, `execution_source_dirty`, and the timing registry's `optim.py` change warning
   all key on the `~/lora` tree. Without step 3, an uncommitted lorakit edit runs as a clean, reproducible run.
4. **Editable installs.** A uv venv ships no `pip`, so `pip install` may land in the user site. Install with
   `python -m pip` (or `uv pip`) for the target interpreter and check `lorakit.__file__` points into `~/lorakit/src`.
   Reinstalling non-editable silently freezes the source.
5. **Name collision.** PyPI `lorakit` (microsoft/LoRA) is the same import name. An env that already has it, or a
   dependency that pulls it, shadows ours. Check `pip show lorakit` before install; renaming the package is cheap now
   and expensive later.
6. **Per-project envs.** `lora` and `moefication` use conda `ffcv-pl` (torch 2.7, peft 0.15.1, transformers 4.57.1);
   `mupiler` uses a uv `.venv`. Core deps stay torch-only; peft/transformers/liger go in an `hf` extra; install
   `--no-deps` so no env's pins move. `ffcv-pl`'s Triton cannot compile some Blackwell kernels, relevant to
   `lorakit.layers`: gate fused kernels on a capability check, as moefication's `_TRITON_GU_FASTEST_ARCH` does.
7. **Running sweeps.** A move changes the import closure of queued tasks; commit in the same turn and do not move
   modules while a sweep has unstarted tasks (`squeue --me`).

# Named flags for the Nyström sweep wrapper (proposal, not implemented)

`scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh` takes 44 positional arguments. This note proposes replacing them with named flags without breaking any existing params file, task file or resumable run.

## How positionals are bound today

- `slurm_scripts/submit.sh` runs `~/hp_scaling/generate_task_file.py`. It finds every line matching `name=${N:-default}` in the wrapper and binds params-JSON keys to positions **by name**. JSON key order is irrelevant, and the wrapper header's "must match params JSON key order" is wrong. Keys missing from the JSON get the wrapper's default, written out literally into the task line.
- The generator rejects JSON keys the wrapper does not define (`validate_params`).
- `submit.sh` copies the wrapper to `logs/<group>/run_info/sweep.sh`, and the task lines call that copy. A resumed or requeued task therefore runs the wrapper as it was at submission. Editing `scripts/sweep/` does not change an existing group.
- The generator's regex `[^}]+` truncates a nested default. `max_steps=${20:-${MAX_STEPS:-9000}}` becomes the literal `${MAX_STEPS:-9000`, which is the "unclosed brace" error `submit.sh` warns about. Today every params file that omits `max_steps` depends on that check.

## Problems with the positional interface

1. Each new knob appends a position (41–44 in the last few weeks), and each position needs a hand-written header entry, a default, a `case` validation and an argv line. The four always drift apart.
2. Every task line carries all 44 values, so the task line alone does not show which settings a cell chose.
3. The flags whose default is ON are rendered by hand in both polarities (`center_stats`, `merged_fro`, `lowrank_refresh_warmup`, `lowrank_live_spectrum`). A new boolean that is appended only when true would silently keep a default-ON feature enabled.
4. Some positions are inert for the recipe. Position 26 `precond_refresh_every` does nothing under `gram_ns` (see `train.note_inert_refresh_flag`), yet it occupies a slot that batch-size sweeps then scale.

## Proposal

**A. A generic named wrapper, `scripts/sweep/sweep_lowrank_named.sh`.** The params JSON keys become train.py flag names, for example `{"lr": [...], "lowrank_rank": [...], "cw_merged_fro": ["1"]}`. A small Python shim, `lora_playground/sweep_args.py`, owns the translation in one place:

- It reads the train.py parser (`train.make_parser()`), so each key is validated against the real flag set and its type.
- It renders a `BooleanOptionalAction` flag explicitly in both polarities (`--x` / `--no-x`), never append-if-true. A unit test re-parses the generated argv and checks the round trip.
- It holds the recipe's fixed flags (`--polar_method polar_express --muon_ns_steps 8 --cw_picard_iters 1 --cw_nesterov`, compile, data pipeline) as one dict, and a JSON key may override them.
- The env-driven plumbing (CHECKPOINT_DIR, inductor cache, STEP_COMPILE_MODE, branch_from, BRANCH_CHECKPOINT_DIR) stays in bash. That part is about the job, not the cell.

**B. Task generation.** `generate_task_file.py` emits `name=value` pairs: `sweep_lowrank_named.sh lr=1e-1 lowrank_rank=256 ...`. Only the keys the JSON sets are written, so the task line shows what the cell chose. The shim fills every other value from the train.py defaults and the fixed dict, and the `config` event already records the full argv (`_cli_args`). This needs one switch in the generator: named mode when the wrapper declares `# ARGS: named`.

**C. Compatibility.** The 44-positional wrapper stays as it is, frozen. Every existing params file keeps submitting through it, and existing groups resume from their `run_info/sweep.sh` copy either way. New sweeps use the named wrapper. A conversion script maps an old params JSON to the named form: rename the positional names to flag names (`center_stats` → `cw_center_stats`, `merged_fro` → `cw_merged_fro`, `lr_scheduler` → `lr_scheduler_type`, `precond_method` stays), drop `precond_refresh_every` when `precond_method == gram_ns`, and keep the order. To prove equivalence, convert every params/*.json that uses this wrapper and check that the old and new task lines produce the same train.py argv, apart from flag order and the dropped inert flag.

## Open questions

- Should the named wrapper refuse inert flags (for example `precond_refresh_every` under `gram_ns`) or only note them? The proposal is to note them, because refusing breaks converted batch-size sweeps that scale the flag.
- Should `branch_from`, `halt_after_step`, `eval_extra_steps` and `checkpoint_keep_fracs` stay cell parameters (JSON keys) or move to env? They are per-cell today, and analysis reads them from the params file. The proposal is to keep them as keys.

# Overhead fixes: training-loop syncs and recipe-step GEMM precision

Branch `worktree-agent-a5159066934849b41`. Base: `claude/loss-sens-iclr`, fast-forwarded to `9e411325`.
Measured numbers, methods and equivalence tables: section 6 of `results/timing/profile_recipe_vs_dimuon_b16.txt`.

## Per-fix status

| fix | where | flag | equivalence | saving (B16, same card) |
|---|---|---|---|---|
| 1a. global norms: foreach norms, one host read; exact non-finite count from per-tensor norms | `training_kernel._compute_global_norms` | none | bitwise vs the old form at production shapes (CPU test); ≤ 2 ulp asserted in `tests/test_perf_fixes.py` | fix 1 total: −15.3 ms/step recipe, −13.7 ms/step DiMuon |
| 1b. microbatch losses read once per step; token count from the host batch | `training_kernel.run_one_train_step` | none | bitwise by construction (same floats, same summation order), tested | included in fix 1 |
| 2a. group low-rank factors formed once per group (the compiled step dequantized int8 U once per reader) | `_cw_apply_grouped`, `_lowrank_observe(lr=)` | none | bitwise vs `9e411325` on the step-562 checkpoint (step, post-refresh step, sketch) | optimizer.step −0.7 ms |
| 2b. low-rank R^-1/2 applies in low precision | `_lowrank_isqrt` | `--cw_lowp_gemms apply` (bf16) or `apply_fp16` | bf16 fails (min cos 0.99962); fp16 passes (cos 0.999991, norm 9e-6) | none measurable |
| 3a. sketch legacy-probe branch: one batched product instead of a per-member loop | `_lowrank_observe` | none | CPU test vs the per-member form (only old checkpoints reach it) | 0 in production |
| 3b. sketch increment in low precision | `_lowrank_observe` | `sketch` (bf16) or `sketch_fp16` | bf16 marginal fail (0.99990 after refresh); fp16 passes (0.99994) | none measurable |
| 3c. no per-step dequantize of the compact Ny | not changed | none | n/a | none expected: the compiled step fuses `Ny.float()·cb + inc → bf16` into one kernel, and an fp32 accumulator would double the sketch memory |
| 4. merged-fro Grams in bf16 | `merged_fro_step(gram_dtype=)` | `mfro` | passes (only the per-pair scale s moves, ≤ 1.7e-4) | none measurable |

Low-precision GEMMs: with `apply_fp16,sketch_fp16,mfro` together, recipe optimizer.step is 35.9–36.0 ms. The default is 34.5 ms. These products have K = d and small 256 x 256 outputs, so they are reduction-bound, and the added cast and scale passes cost about what the cheaper GEMMs save. Keep the default `''`. The option stays in the code only for re-measurement on other hardware or shapes.

Recipe − DiMuon gap: 12.3–13.7 ms/step before the fixes and 10.7 ms/step after. That change is within run-to-run spread. Fix 1 speeds up both arms equally.

60-step smoke through the compiled production argv: the recipe train loss with all lowp parts on matches the current code within the spread of 8 runs. The 60-step smoke with the default flags did not finish before the allocation was released. Its log is `results/timing/raw_perf/recipe_b16_after60_default.out` (partial). The default path is bitwise-equivalent anyway.

## What remains (not done)

- The gap is now the fp32 msign (`op_polar`, about 9 eager ms) plus elementwise work. Polar Express in bf16, as DiMuon runs it, is the next candidate. It was not requested here.
- The refresh eigh is being replaced by another agent. It was not touched here.
- There is no GPU-side check that `_compute_global_norms` is bitwise on CUDA. foreach_norm and per-tensor norm may differ by about 1 ulp on GPU; the CPU check at production shapes was bitwise. A ready script is `~/.tmp_scripts/gn_check.py`.
- Pre-existing test failures, unrelated and failing on the base too: `tests/test_field_roles.py::test_every_field_recorded_on_disk_carries_a_role` (on-disk lineage) and `tests/test_sweep_scripts_checkpoint.py::test_every_sweep_script_wires_checkpointing` (`drain_adapter_task.sh`).

## How to merge

`git merge worktree-agent-a5159066934849b41` into `claude/loss-sens-iclr`. The branch is a fast-forward of its tip plus the commits named above. Touched files: `lora_playground/{training_kernel,optim,optim_config,train}.py`, `tests/test_perf_fixes.py`, `scripts/bench/perf_fixes_{equiv,stats}.py`, and the results/docs files. Expect a conflict in `optim.py` only if the refresh-eigh agent edits `_lowrank_observe` or `_lowrank_group`. Tests: `python -m pytest -q tests/test_perf_fixes.py tests/test_lowrank_dside_power.py tests/test_checkpoint.py tests/test_optim_factory_equivalence.py`.

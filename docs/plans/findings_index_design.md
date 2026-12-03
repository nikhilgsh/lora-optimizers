# Findings index: design

## Problem
A result the user knows exists cannot be found reliably. Five structural causes:
1. Findings are prose, without a name: polon 0.34405 vs PPCA candidate 0.34546 [F:dside.cand-vs-polon.b16-9k] is restated in
   damped_inverse_case.md:164, theta_handoff.md:34, polar_step_flow.md:942 and :1011.
2. Some results are in no note: the B128 d-side power ½ ladder (logs/mfro_lowrank_wsd50_onesided_k256_dsidep05_*,
   best 0.34680 at lr 0.14 vs 0.34578 for power 1 [F:dside.power-half-vs-1.b128]) appears only as the launch row in handoff_2026-11-23.md:12.
3. Notes go stale silently: damped_inverse_case.md Table C says "running" at step 9000; all four
   results/polon_ablate/run*.out finished.
4. The loader cannot see results outside logs/: 8 of 262 results/<dir>/ have a README; .tmp_alloc runs write
   .out files load_runs does not index; some results exist only on worktree branches.
5. The comparison tuple is implicit: batch/horizon/lr/commit are set in a note's header, absent from the line
   that states the number.

## Format
results/findings_index/findings.jsonl, one JSON object per line, one finding per row.

| field | content |
|---|---|
| id | stable slug <topic>.<what>.<cell>, never renamed or reused |
| claim | one line |
| numbers | {name: value}, values as printed |
| tuple | model, data, rank, batch (global), steps, lr, seed, data_pipeline_version, schedule |
| runs | log groups, .out files, result files; globs; git:<branch>:<path> for other branches |
| commit | git commit(s) of the runs |
| status | established / provisional / refuted / superseded (+ superseded_by) |
| verification | unverified-copy / computed / verified |
| compute | load_runs (where, key, field, step) or jsonl_log (paths, field, step) |
| tags | family, knob, estimator: d-side metric, refresh, damping, estimator: PPCA, ... |
| source | path:line of the note statement |

Notes cite a finding as [F:<id>]. Lookup: `python results/findings_index/find.py <words> --tag X --status Y`.

## Keeping it complete for future findings
- Who/when: the row is added in the same edit in which a note or plan states the result, and the note gets
  [F:<id>]. Superseding sets status/superseded_by on the old row; rows are never deleted.
- Numbers come from the computation: new rows carry `compute`; `check.py --recompute` re-reads through load_runs
  (or the .out log for runs outside logs/) and fails if a stored number differs at its printed precision.
  unverified-copy is only for rows seeded from old notes; upgrading one means adding `compute`.
- Lint (results/findings_index/check.py):
  1. index integrity (unique ids, enums, superseded_by target, source path:line, run paths);
  2. anchor: an unverified-copy row's numbers must appear within ±2 lines of its source line;
  3. notes: a block in docs/notes/**, docs/plans/* that states a result (eval-loss-like 0.2xxx–0.7xxx, signed
     delta, "N σ") must carry [F:<id>]; unknown refs are errors; existing debt is grandfathered per file in
     check_baseline.json as a ratchet (no file may gain unreferenced blocks);
  4. --recompute.
- Where enforced (proposals, not installed): tests/test_findings_index.py runs 1–3 and the jsonl_log part of 4
  in the suite; a pre-commit hook on commits touching docs/ or findings.jsonl; a Stop hook warning when a turn
  edited a note and check.py reports a file above its baseline.

## Open decisions
1. JSONL vs YAML.  2. Ratchet vs strict zero; retire the 181 existing unreferenced blocks now or on touch.
3. Detector breadth (unsigned 0.0xxx deltas: 413 blocks).  4. Whether .tmp_alloc runs must also write under logs/.

# d-side preconditioner redesign: state at handoff (2026-11-28)

Branch `claude/loss-sens-iclr`. Workload throughout: Llama-3.2-1B, OpenMath, LoRA rank 256, batch 16, one seed.
"Polon" is the current optimizer `kl-lowrank-polar-lora` (class `LowRankCurvatureWhitenLoRA`).

## 1. Goal and standing requirements

Redesign polon's d-side metric so that it is simple, cheap and principled, never worse than polon, and closer to the
best a diagonal plus rank-256 metric can do. Requirements set by the user:

- One coherent objective and one rule. Every piece of the algorithm has a justification.
- A measured score is not a justification. A piece is derived, or it is a named choice or open gap.
- No tuned constants; no per-module switches.
- Settled configuration: damping floor is a numerical guard ($10^{-8}$); sketch stride 1; refresh warm-up on.
- First a principled algorithm at whatever cost; reduce cost afterwards.
- A derivation note is audited by an independent adversarial reviewer before it counts as done.
- A loss gap is compared only with a spread measured at the same step.

## 2. The metric and the candidate algorithm

Metric: $Y = D^{-1/2}\,[\,w(I-UU^\top) + U K^{-1} U^\top]\,D^{-1/2}$ with diagonal $D$, $k=256$ orthonormal
directions $U$, one weight $K_i$ per direction, and one level for everything else.

Polon maintains $U$ and $K$ with a Nyström sketch that is recomputed and re-seeded every 200 steps, keeps the
level at 1, and takes $D$ as the damped running average of squared gradients.

The candidate ("tracker", flag `--lowrank_track oi`) replaces the sketch with one update per gradient block:

| piece | rule | status |
|---|---|---|
| weights $K_i$ | running average of each direction's curvature, read before the block | derived from the criterion |
| level | average curvature outside the 256 directions | derived |
| weights at or above the level (`--lowrank_track_floor`) | enforced | derived: without it the criterion has no minimum while the running average is rank-deficient |
| directions | one orthogonal-iteration step per block | fixed point and stability proved; not a descent step in general; lags under drift |
| start (`--lowrank_track_start first`) | from the first block, no sketch | free of the sketch entirely |
| state converted when $D$ changes (`--lowrank_track_rebase`) | on | required for consistency |
| diagonal $D$ | polon's, with the $10^{-8}$ guard | not derived; open (Section 5) |

Criterion: $\Phi(Y;T) = \operatorname{tr}(YT) - \log\det Y$ (the Gaussian likelihood; "linear criterion"). It is linear
in the second moment $T$, so a single gradient block gives an unbiased estimate. The earlier quadratic objective
$\lVert I - T^{1/2} Y T^{1/2}\rVert^2$ needs products of two different steps.

Derivation: `docs/notes/dside_metric_coherent.md`. The older `docs/notes/dside_metric_derivation.md` (quadratic
objective, rule by rule) is superseded and failed its audit; `docs/notes/dside_metric_oracle.md` is older still.

## 3. Training results (600 steps, one seed)

Read-out: `python .claude/worktrees/agent-a1c3f3a9889ae1c9d/.tmp_alloc/coh_readout.py`; logs
`results/dmm_short/<tag>.out`. All arms below ran at damping $10^{-4}$ and stride 2, which is NOT the settled
configuration. The rerun range is the range over four same-seed polon reruns at that step (hardware
nondeterminism; a lower bound on run-to-run spread, not a seed spread).

| step | polon | quadratic level | level + fitted diagonal step | linear level, in-sample | tracker | tracker, first step | tracker, weights ≥ level | tracker, converted $D$ | rerun range |
|---|---|---|---|---|---|---|---|---|---|
| 200 | 0.5130 | 0.5116 | 0.5108 | 0.5096 | 0.5109 | 0.5109 | 0.5111 | 0.5110 | 0.0002 |
| 400 | 0.4853 | 0.4845 | 0.4846 | 0.4823 | 0.4824 | 0.4820 | 0.4823 | 0.4827 | 0.0004 |
| 600 | 0.4689 | 0.4684 | 0.4677 | 0.4655 | 0.4655 | 0.4655 | 0.4654 | 0.4656 | 0.0002 |

Tags: `dgf_polon`, `dgf_lvl`, `dgf_fit`, `kl_k1`, `kl_k3`, `coh_t3`, `coh_t5`, `coh_t6`.

- Every linear-criterion arm ends about 0.0034 below polon. The quadratic-objective arms end 0.0005 to 0.0012 below.
- Level ladder (`coh_l05`, `coh_l20`): the in-sample linear level times 2 ends 0.0017 worse at step 600; times 0.5
  ends 0.0003 better. Loss worsens when the level is raised and is flat below the fitted value.
- Tracker with the criterion's own per-step diagonal (`coh_t2`): non-finite at step 334 (Section 5).
- Fresh-gradient linear level (`kl_k1f`) ends 0.0010 above the in-sample one. Unexplained beyond "its level is higher".
- Cost: the tracker runs at polon's wall time; the fitted diagonal step costs about 30% more.
- `coh_t5` (weights ≥ level) and `coh_t6` (converted $D$) started from the sketch at step 64, not from the first
  block: each is the tracker plus one option, not the candidate minus one. Runs that start from the first block:
  `coh_t3`, `set_cand`.
- With the tracker, the `Jhat_*` values logged by `--lowrank_forward_est` mix the live directions with weights,
  level and diagonal frozen at the last refresh tick; they are not the score of any applied metric.

Full length (9000 steps), dense d-side metric against polon, configuration-matched except the dense flag
(`logs/dmm0_dense_full_…`, `logs/b16r8_polon_…`):

| step | dense | polon | dense − polon |
|---|---|---|---|
| 500 | 0.4644 | 0.4789 | −0.0144 |
| 4000 | 0.3838 | 0.3966 | −0.0128 |
| 7000 | 0.3550 | 0.3596 | −0.0047 |
| 9000 | 0.3444 | 0.3441 | +0.0003 |

No spread exists for this pair at these steps. Dense is NOT a ceiling: it uses the noise-dominated sample average
and polon's learning rate. Current-recipe $k=256$ runs that differ in minor settings end between 0.3438 and 0.3450.
The only $k=512$ runs on disk are in an older recipe (lr 0.01): 0.3561 against 0.3584 for $k=256$.

## 3b. Full Φ algorithm at the settled configuration (δ = 1e-8, stride 1, one seed)

Full Φ = tracker + moment-matching D-step (`--lowrank_track_diag`, commit cbf7ce48: raw running diagonal `oim`,
first nonzero block whitened by its own diagonal). Logs `results/dmm_short/<tag>.out`, `results/phi_b128/`.

| B16 eval loss | 200 | 600 | 1000 |
|---|---|---|---|
| polon `set_polon` | 0.5125 | 0.4687 | 0.4474 |
| candidate `pq_cand` (tracker, polon's D, rebase) | 0.5115 | 0.4644 | 0.4442 |
| candidate without rebase `cand_noreb` | 0.5095 | 0.4643 | 0.4447 |
| full Φ `pq_phi` | 0.5113 | 0.4661 | 0.4456 |

- Same-seed rerun spread (pq_* vs set_*) is 0.0001–0.0004 per step; the D-step costs 0.0012–0.0018 from step 400.
- U storage: bf16 and int8 match fp32 (`set_phi32`, `set_phi_i8`); 4-bit stochastic rounding +0.006 (`set_phi_i4`).
- Orthonormalization: G = XᵀX has median κ 8.5, worst 9654 (`results/orth_ns1/dump`); one-step NS variants
  (ns1, ns1n, ns1r, ns1p) lose orthonormality (‖UᵀU − I‖ ≈ 1); Cholesky-QR and `gramns` hold.
- Cross-scored on identical blocks (`--lowrank_track_shadow`, `xs_cand`, `xs_phi`): Φ's metric scores better on the
  prequential Φ criterion on 69–100% of sides at step 1000 on both trajectories, while training worse. The criterion
  does not rank training loss; overfitting is not the explanation.
- Prequential descent cosine (`--lowrank_track_descent`, `xd_*`): every rule ≈ −5e-4 (overshoot); Φ − candidate
  ≈ +1e-4 at d ≤ 2048, candidate better at d = 8192 late. Does not rank training loss either.
- B128 (1125 steps, lr bracket 0.14/0.2/0.28, best 0.2): Φ − polon −0.0074 at step 125, +0.0016 at 1125; crossover
  near step 500. Asymmetry: polon ran δ = 1e-4 and fp32 momentum, Φ δ = 1e-8 and bf16 momentum.
- Optimizer step profile (`results/opt_profile/`): 204 ms (12.8% of the B16 step, 38% at B4); 58% is the eigh QR
  refresh, apparently dead under one-sided (fix in progress).

## 4. What the studies established

| finding | where |
|---|---|
| Rows within one 256-row block are strongly dependent: 3 to 160 effective rows per block by module; blocks are independent of each other | `results/scale_gap/summary.txt` |
| In-sample scalars are biased by that dependence; no formula in the note predicts the size | same; audit 2 |
| Fresh-gradient scalars have small noise but a 5–17% bias from drift between the fresh window and the running average | same |
| Directions cannot be learned by per-step descent on the quadratic objective: signal-to-noise 0.005 to 0.19 on five of six modules at 43 updates | `results/online_family/summary.txt` |
| A batch direction fit over 100 stored blocks gains about 0.016 on three modules, at large cost; it over-fits on `v_proj.B` | same |
| For independent Gaussian rows, fitting directions from blocks adds nothing beyond the average; sample top eigenvectors are forced for estimators with no preferred direction | `results/eigvec_justification/derivation.md` |
| The polar step's own error (deterministic equivalent, verified against simulation) sits between the quadratic objective and $\Phi$ in asymmetry and does not rank the training arms as training does | `results/step_aware/tables.txt` |
| The quadratic objective does not track training loss: the best-training arm has a worse quadratic score than polon | `kl_readout.py` output |
| Polon's sketch loses 0.016–0.036 (quadratic score) on the `q_proj` modules because each re-seed discards everything outside the 256 directions | `results/refresh_every_step/` |
| Replay yardstick noise: paired differences resolve to 0.005–0.011 on five modules, 0.03 on `v_proj.B` | `results/jx_noise/digest.txt` |

## 5. Open gaps

1. **The diagonal.** Polon's $D$ counts variance twice once the 256 directions are added. The criterion's condition is
   that the model reproduces each coordinate's observed variance. A per-step rule for it (`--lowrank_track_diag`)
   moved calibration toward 1 (0.98 against 0.84 for the plain tracker at step 300) and then went non-finite at step
   334 on 32 modules at once. Suspected cause, unverified: its exponential update overflows on one outlier block. An
   averaging form of the same condition has not been tried.
2. **The criterion.** $\Phi$ is the unique criterion that is linear in $T$, minimized at $T^{-1}$, and unchanged
   under every change of coordinates. The family has only the smaller symmetry of rescaling and reordering
   coordinates, under which an alternative exists that differs only in the diagonal condition. The user has been
   asked, and has not yet answered, whether to adopt $\Phi$ as a stated modelling choice.
3. **The directions step** lags when the target drifts and has no error bound.
4. **The target.** Running average with decay 0.99, or the second moment the next step meets. They differ by more
   than any estimation error measured.
5. **Why lower levels train better.** Not explained by the polar step.
6. **Rank.** Whether $k=256$ leaves headroom to dense is parked.

## 6. Audits

- `dside_metric_derivation.md`: two audits; proofs correct, most "derived" labels unearned. Superseded.
- `dside_metric_coherent.md`: two audits (first version; after three revision rounds). No wrong proof or number;
  labels honest. Does not yet meet the standard, for gaps 1–3 above. The note on the branch is the round-3 version.
  A fourth round (the second audit's findings) was stopped half-applied and is NOT merged: its uncommitted diff is
  saved as `results/impl_audit/note_round4_wip.patch` (unreviewed; its check script was not run). The second
  audit's findings to apply: state the symmetry group in the characterization of $\Phi$ and name the alternative
  criterion under the smaller group; report all three variants of the finite-sample prediction, not only the one
  that matches; bring the tracker's status table in line with the code (Section 7); replace "derive" by "state" for
  the directions step; derive the constraint $K_i\ge\ell$ from well-posedness; state that a minimizer exists on the
  closure.

## 7. In progress at handoff

- Two 1000-step arms at the settled configuration (guard $10^{-8}$, stride 1): `set_polon` (job 7559955) and
  `set_cand` (job 7559954, the candidate of Section 2), both finished; logs `results/dmm_short/set_*.out`.
  Eval loss polon / candidate: step 200 0.5125 / 0.5116, 600 0.4687 / 0.4648, 1000 0.4474 / 0.4442 (candidate
  reaches polon's step-1000 loss at about step 914). No spread exists at this configuration.
- Implementation audit, stopped early: `results/impl_audit/findings.txt` (its scratch scripts beside it). The
  per-update rule is implemented exactly (model covariance within $6.3\times10^{-7}$ of a transcription of the note).
  Differences found, most severe first: (1) every arm but `set_*` at damping $10^{-4}$, stride 2; (2) `coh_t5`,
  `coh_t6` started from the sketch; (3) the note's tracker table describes the sketch start, no constraint and no
  conversion, not the candidate; (4) the first-block start uses an identity prior and an unspecified whitening
  scalar; on A sides with $B=0$ at initialization the second block is whitened by an initialization constant;
  (5) the forward estimate logs a hybrid; (6) the conversion lags one update when applied; (7) at stride 2 the tracker
  silently drops every other block while the diagonal reads all, and no error is raised; (8) the first block never
  enters the low-rank part; (9) unused sketch storage is still allocated and an unused 8-bit $U$ is dequantized each
  step; (10) gradient clipping at 1.0 sits before the estimator (it did not bind at any logged step). Not done: the
  clean launchers `.tmp_launch/dside_clean/`, an error for tracker with stride above 1 (four existing tests pass
  stride 2 and need editing), and a test from the note's equations in `tests/`. Flags verified dead on the
  candidate's path are listed in the findings file.
- Oracle floor under $\Phi$: `scripts/diag/phi_floor.py` is written but was NEVER RUN (not even imported); no
  results exist. The floors on disk (`results/family_floor/`) are for the quadratic objective only. To resume: run
  `python scripts/diag/phi_floor.py run --side 3.v_proj.B` first (smallest module) to debug and time it, then the
  other five modules, then `summary`. Only differences between candidates are estimable from the held-out streams;
  an absolute zero is not, because the held-out average is rank-deficient at width 8192.

## 8. Recommended next steps

1. Read the two 1000-step arms. Then one full-length (9000-step) pair, polon against the candidate, at the settled
   configuration, reporting the speedup curve as well as the final loss. Needs the user's approval.
2. Finish the implementation audit and adopt one clean launcher; every arm in Section 3 ran at the wrong damping
   and stride.
3. Rewrite the diagonal update in averaging form, replay the block at step 334, and rerun that arm.
4. Finish the oracle floor under $\Phi$ so headroom is measured in the criterion the algorithm follows.
5. Settle gap 2 and gap 4 with the user; they are choices.

## 9. Harness changes made this session (live under `~/.claude/hooks/checks/`)

- `throughput.py`: watchdog for idle allocations, pending jobs, subagents behind their declared plan.
- `subagent_plan.py`: a compute subagent brief must declare `UNITS`, `PARALLEL`, `FIRST_RESULT`, `CHECKIN`.
- `subagent_handback.py`: a subagent cannot arm a waiter on Slurm jobs or hand back twice with the same report.
- `spread_step.py`: blocks a reply that compares gaps at several steps with one spread number.
- `~/bin/alloc-request`: allocation requests that work from a worktree.
- Proposed, not applied (`~/.claude/_proposed/`): a timed wake while subagents run; a paragraph injected into
  compute subagents. Known gaps: the scratch directory is shared across subagents; a subagent in a worktree cannot
  file a cancel request.

## 10. Claims withdrawn during the session

- "Polon is near the family's best." False under the quadratic score.
- "Infeasible at batch 16." Each update supplies 256 rows per module; the binding fact is effective rows per block.
- "The polar step forgives over-weighting, which is why lower levels train better." Refuted by `results/step_aware/`.
- "Dense is the ceiling; the gain is speed only." Dense is not a ceiling.
- The six-module "fitted diagonal step" gains in `results/dmm_dirs/` are confounded with exact re-extraction of
  directions.

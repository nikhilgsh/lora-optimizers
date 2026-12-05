# The two d-side rules scored on identical blocks, compared with training's ordering

Exploratory, CPU-only, from existing logs. Each verdict rests on one seed per trajectory: two trajectories per metric and 6–10 logged intervals (100-step means). Script: `results/metric_corr/paired_metrics.py` (`python results/metric_corr/paired_metrics.py [--steps 500-1000 --tag _late]`). Raw rows: `paired_metrics{,_late}.json`. Scope was narrowed by the user: no broad correlation over all columns.

## Takeaways
1. **Prequential Φ (`heldout_phi_profiled`) disagrees with training.** It ranks Φ ahead of the candidate on 78–89% of sides on both trajectories, at every width except an unresolved 512 early on. Its preference for Φ grows sharper after step 500.
2. **Descent cosine (`descent_cos`) mostly disagrees, or is too small to read.** Pooled and at widths 512/2048 it leans to Φ. After step 500 it favours the candidate only at d = 8192 (93–95% of sides), on both trajectories. Its differences (~1e-5) are as large as the level itself: the median `descent_cos` is about -3e-4, a slightly negative cosine.
3. **Cosine to the dense direction (`dense_cos`, Frobenius) agrees with training only on the pooled mean.** The pooled mean favours the candidate (+0.03), but about 70–77% of sides favour Φ. A minority of 2048-A sides (gate/up/q, mean +0.16 to +0.20) carries the mean. The 512 and 8192 widths favour Φ after step 500.
4. **The Td-weighted cosine (`dense_cosT`) disagrees.** It favours Φ pooled and at 512/2048 (2048-A: 99% of sides). It agrees only at 8192 (~70% of sides favour the candidate).
5. **None of the four per-step quality metrics reproduces training's ordering cleanly at every width.** The closest are `descent_cos` and `dense_cosT` at d = 8192 only.

## Training's ordering (target)
Training ranks the candidate ahead of Φ, i.e. `eval_loss(cand) < eval_loss(Φ)`, at steps 600 and 1000, at every lr, and in every shadow pair:

| run pair | lr | step 600 cand / Φ | step 1000 cand / Φ |
|---|---|---|---|
| lr05_* | 0.05 | 0.4606 / 0.4624 | 0.4403 / 0.4416 |
| set_* | 0.08 | 0.4648 / 0.4663 | 0.4442 / 0.4459 |
| lr13_* | 0.13 | 0.4763 / 0.4775 | 0.4563 / 0.4572 |
| xs_* | 0.08 | 0.4646 / 0.4660 | 0.4445 / 0.4456 |
| xd_* | 0.08 | 0.4647 / 0.4660 | 0.4448 / 0.4457 |
| dc_* | 0.08 | 0.4646 / 0.4661 | 0.4445 / 0.4455 |

## Runs used (flags read from each `config` event)
All runs use lr 0.08, `lowrank_track oi`, `lowrank_track_start first`, `lowrank_track_floor`, `lowrank_track_orth cholqr2`, U fp32, and run to step 1000. The main rule is the candidate when `lowrank_track_rebase` is set and Φ (`lowrank_track_diag`) otherwise. The shadow is the other rule, fed the same blocks Z; the step never reads it.

| run | main | shadow | descent | dense_cos (damping) |
|---|---|---|---|---|
| xs_cand / xs_phi | cand / Φ | Φ / cand | off | off |
| xd_cand / xd_phi | cand / Φ | Φ / cand | on | off |
| dc_cand / dc_phi | cand / Φ | Φ / cand | on | on (1e-4) |

## Paired comparison (one table, metrics as rows)
Columns:
- Each cell is the paired difference, cand − Φ, of one `track_oi` column on the same side, block set and interval. On the candidate trajectory this is main − shadow; on the Φ trajectory it is shadow − main.
- `mean ± SE`: mean over all (interval, side) pairs. The SE is taken over intervals, from per-interval means, because sides within one interval are correlated.
- `(a/b)`: the fraction of (interval, side) pairs that favour the candidate (a) or Φ (b), using each metric's own "better" direction.
- Width = d of the side. The 512 width is B only (k/v); 2048 is A (q,k,v,o,gate,up) plus B (q,o,down); 8192 is A (down) plus B (gate,up).

Verdict rule: "agrees" if the mean favours the candidate by more than 2 SE on both trajectories, "disagrees" if it favours Φ the same way, "unresolved" otherwise. "(mean; majority opposite)" means the side majority points the other way on both trajectories.

Each metric's run family is chosen for its "better" direction (Φ lower; cosines higher). Φ is also logged in the xd and dc runs and matches the xs values to 2–3 digits (`paired_table.md`). The descent rows in dc match xd.

| # | metric (better) | runs | width | 100–1000: cand-traj | 100–1000: Φ-traj | 500–1000: cand-traj | 500–1000: Φ-traj | verdict 100–1000 / 500–1000 |
|---|---|---|---|---|---|---|---|---|
| 1 | heldout_phi_profiled (lower) | xs_* | 512 | -8.1e-04 ± 1e-02 (0.49/0.51) | +9.4e-04 ± 1e-02 (0.45/0.55) | +2.1e-02 ± 2e-03 (0.41/0.59) | +2.1e-02 ± 1e-03 (0.36/0.64) | unresolved / disagrees |
| 2 | heldout_phi_profiled (lower) | xs_* | 2048 | +1.1e-01 ± 4e-02 (0.15/0.85) | +1.1e-01 ± 4e-02 (0.15/0.85) | +5.1e-02 ± 8e-04 (0.08/0.92) | +5.4e-02 ± 1e-03 (0.08/0.92) | disagrees / disagrees |
| 3 | heldout_phi_profiled (lower) | xs_* | 8192 | +2.3e-02 ± 7e-03 (0.26/0.74) | +2.5e-02 ± 8e-03 (0.25/0.75) | +2.4e-02 ± 9e-04 (0.03/0.97) | +2.4e-02 ± 7e-04 (0.02/0.98) | disagrees / disagrees |
| 4 | heldout_phi_profiled (lower) | xs_* | all | +7.2e-02 ± 2e-02 (0.22/0.78) | +7.8e-02 ± 2e-02 (0.21/0.79) | +4.1e-02 ± 8e-04 (0.12/0.88) | +4.3e-02 ± 5e-04 (0.11/0.89) | disagrees / disagrees |
| 5 | descent_cos (higher) | xd_* | 512 | -1.6e-04 ± 7e-05 (0.28/0.72) | -1.2e-04 ± 4e-05 (0.30/0.70) | -2.5e-05 ± 1e-05 (0.40/0.60) | -2.2e-05 ± 1e-05 (0.42/0.58) | disagrees / unresolved |
| 6 | descent_cos (higher) | xd_* | 2048 | -2.3e-04 ± 1e-04 (0.31/0.69) | -1.3e-04 ± 4e-05 (0.37/0.63) | -3.5e-05 ± 8e-06 (0.47/0.53) | -4.5e-05 ± 1e-05 (0.51/0.49) | unresolved / disagrees |
| 7 | descent_cos (higher) | xd_* | 8192 | -8.6e-05 ± 8e-05 (0.63/0.37) | +3.6e-06 ± 2e-05 (0.72/0.28) | +2.2e-05 ± 1e-06 (0.93/0.07) | +3.1e-05 ± 1e-06 (0.95/0.05) | unresolved / agrees |
| 8 | descent_cos (higher) | xd_* | all | -1.9e-04 ± 1e-04 (0.38/0.62) | -9.8e-05 ± 4e-05 (0.43/0.57) | -2.1e-05 ± 7e-06 (0.56/0.44) | -2.5e-05 ± 8e-06 (0.59/0.41) | unresolved / disagrees (mean; majority opposite) |
| 9 | dense_cos (higher) | dc_* | 512 | +2.1e-03 ± 6e-03 (0.53/0.47) | +1.5e-03 ± 6e-03 (0.50/0.50) | -7.8e-03 ± 7e-04 (0.41/0.59) | -8.1e-03 ± 5e-04 (0.37/0.63) | unresolved / disagrees |
| 10 | dense_cos (higher) | dc_* | 2048 | +4.5e-02 ± 4e-03 (0.31/0.69) | +4.6e-02 ± 4e-03 (0.31/0.69) | +4.5e-02 ± 5e-03 (0.24/0.76) | +4.6e-02 ± 5e-03 (0.23/0.77) | agrees (mean; majority opposite) / agrees (mean; majority opposite) |
| 11 | dense_cos (higher) | dc_* | 8192 | +4.5e-03 ± 5e-03 (0.29/0.71) | -2.4e-03 ± 6e-03 (0.25/0.75) | -5.0e-03 ± 1e-03 (0.08/0.92) | -1.2e-02 ± 4e-04 (0.03/0.97) | unresolved / disagrees |
| 12 | dense_cos (higher) | dc_* | all | +3.0e-02 ± 3e-03 (0.34/0.66) | +2.9e-02 ± 3e-03 (0.33/0.67) | +2.6e-02 ± 4e-03 (0.23/0.77) | +2.6e-02 ± 3e-03 (0.21/0.79) | agrees (mean; majority opposite) / agrees (mean; majority opposite) |
| 13 | dense_cosT (higher) | dc_* | 512 | -6.4e-03 ± 1e-03 (0.38/0.62) | -6.5e-03 ± 9e-04 (0.37/0.63) | -7.9e-03 ± 5e-04 (0.33/0.67) | -7.7e-03 ± 5e-04 (0.32/0.68) | disagrees / disagrees |
| 14 | dense_cosT (higher) | dc_* | 2048 | -1.5e-02 ± 4e-03 (0.18/0.82) | -1.3e-02 ± 4e-03 (0.19/0.81) | -9.7e-03 ± 4e-04 (0.15/0.85) | -1.0e-02 ± 2e-04 (0.15/0.85) | disagrees / disagrees |
| 15 | dense_cosT (higher) | dc_* | 8192 | +5.4e-03 ± 5e-04 (0.70/0.30) | +5.5e-03 ± 6e-04 (0.73/0.27) | +4.6e-03 ± 2e-04 (0.68/0.32) | +4.3e-03 ± 2e-04 (0.70/0.30) | agrees / agrees |
| 16 | dense_cosT (higher) | dc_* | all | -9.1e-03 ± 2e-03 (0.32/0.68) | -8.0e-03 ± 3e-03 (0.33/0.67) | -6.4e-03 ± 3e-04 (0.29/0.71) | -6.7e-03 ± 2e-04 (0.29/0.71) | disagrees / disagrees |

## Notes
- **Time structure.** Before about step 300, Φ favours the candidate on B sides and Φ on A sides; from step ~500 on it favours Φ everywhere. `descent_cos` crosses over around step 400–500: it favours Φ before and the candidate after, at 8192 and on 2048-B. The training gap opens over the same 200→600 window, so `descent_cos` at d = 8192 is the one metric whose crossover and late sign match training. That is one width and one seed, so it is a lead, not a finding.
- **`dense_cos` by module (500–1000, cand-traj).** 2048-A gate +0.20 (0.38 of sides favour the candidate), up +0.16 (0.38), q +0.07 (0.24), o −0.03 (0.04); 2048-B q −0.07 (0.02); 8192-A down −0.02 (0.05). The heavy tail is a few gate/up/q sides where the candidate is much closer to the dense direction, while most sides are slightly further away. Under the Td weighting, those same 2048-A sides flip to favour Φ on 99–100% of sides.
- **Caveat.** The dense reference in dc uses δ = 1e-4 (`lowrank_dense_damping`), not the arms' 1e-8. `dense_cos` is therefore the cosine to a damped dense direction.
- Not used: broad all-column correlation (dropped on request), plus lr03_* and the other arms, which have no shadow columns.

# Audit: F1/F2/F3 budget-structure runs in the dense path

**Verdict: GO WITH CHANGES.** As written, F1 does not isolate "polon with exact inputs". F3 cannot be built in the dense path as stated. The fixed (θ = 0.1125τ̄, lr 0.2) cell is not B's optimum. Changes C1–C6 are at the end.

## Numbers verified (eval_loss at step 1125)
- Dense runs, `logs/dense_h2h_fast_.../log_{0..7}.out`, commit e6c8132f, B = 4×32, 1125 steps, seed 0, all match the brief:
  - θ = 0.45τ̄ at lr 0.14 / 0.2 / 0.28: 0.34362 / 0.34411 / 0.34715.
  - θ = 0.1125τ̄ at lr 0.2: 0.34310.
  - θ = 1.8τ̄ at lr 0.2: 0.34684.
  - power ½: 0.34502 / 0.34622 / 0.34876.
- Polon, `mfro_..._b128/log_{0,1,2}` (c0dab2b9): 0.34691 / 0.34578 / 0.34743. Rerun `dense_h2h_.../log_8` (1a291298): 0.34595. All match.
- The "same-seed spread 1.1e-4" is the range of four **branch** reruns from step 562 (`PREDICTION.md:28`). It does not measure a full from-scratch run. The full-run polon pair at lr 0.2 differs by 1.7e-4, across two commits.
- Optima in these runs:
  - Polon's lr optimum (0.2) is bracketed.
  - Dense θ = 0.45τ̄ has its best lr at the low edge (0.14).
- Brackets are mid-run, so treat these as provisional. At step 875 (`dense_h2h_bracket_.../log_{0,1,2}`):
  - θ = 0.028τ̄, lr 0.2: 0.35397. B (θ = 0.1125τ̄, lr 0.2): 0.35538. The lower θ leads by 1.4e-3.
  - B at lr 0.14: 0.35319, which beats lr 0.2. B at lr 0.28: 0.35955.
  - So B's θ and lr optima both look unbracketed from below. The "B = 0.3431" target will probably move.
- P2, recomputed from `.../approx_class/rows.json`: ratio median 1.12, **q10–q90 0.10–1.73**, Spearman 0.55.
  - Only 22 sides from layers 5 and 11 were scored. The run was killed (`approx_class_run.log` tail).
  - It clears its kill rule only marginally, and the per-side spread is about 17×.

## Q1. Does F1 equal polon's structure with exact inputs? No. Remaining differences:
1. **Selection.** Polon keeps the k eigenpairs of the *Dw-whitened* R that have the largest KL mass, λ − 1 − log λ (`optim.py:12216`, `lowrank_select="kl"`). That set includes directions with λ < 1. F1 as written keeps the "top-k eigenpairs of T": raw coordinates, largest λ. These are different subspaces.
2. **Coordinates.** Polon's inverse is D^-½(I + U(K⁻¹ − I)Uᵀ)D^-½, with U orthonormal in whitened coordinates. F1 instead puts a raw-orthonormal U next to a D^-½(I − UUᵀ)D^-½ tail. Unless U commutes with D, that is a different matrix, and it may not be the inverse of any PSD metric of the stated form.
3. **Damping (the largest difference).**
   - Polon's only damping is δ = 1e-4·max q on D (`optim.py:2772`, `precond_delta 1e-4`). K is clamped only at 1e-8 (`:12212`).
   - F1 adds θ = 0.1125τ̄ on top of polon's implicit tail damping, which is about 0.24–0.32τ̄ (`rows.json` θ_impl/τ̄ median 0.32; `theta_origin` 0.24). So F1's total damping is about 0.35–0.43τ̄, not polon's.
   - In the dense runs at lr 0.2, θ alone moves loss by 3.7e-3 (0.1125→1.8τ̄). That is ≥ 1e-3, so this difference alone breaks the readout.
4. **Unit-diagonal normalisation.** The dense path renormalises any Td to unit diagonal (`optim.py:6402-6405`) and then applies the *live* D_t = q/max q + δ_eff. So whatever matrix replaces Td, its diagonal is reset to diag(T) + θ.
   - Polon's diag R̂ = 1 + Σ(K_i − 1)U_ji² differs from 1. The handoff measured +44% on the test stream (`optim.py:6299-6301`).
   - That diagonal inflation is exactly the mechanism P2 credits for polon's extra damping. The dense path would erase it.
   - **F3** (flat tail, diagonal ≠ diag T) is distorted the same way.
   - **F2's** diagonal equals diag(T) + θ by construction, so only F2 survives this as specified.
5. **Not differences.** Refresh cadence (200, stagger 1), the frozen-C-with-live-D_t staleness, and the msign / merged-Fro / r-side are shared with polon by design (`optim.py:6284-6293`).
6. **Small remaining differences.**
   - Int8 U (`_qU`, `:11307`).
   - The Nyström + Rayleigh–Ritz residual fill on span(Qg) (`:12199-12202`) against exact eigenpairs.
   - Polon's sketch estimates an EMA of Dw-whitened rows with a stale Dw; Td is an unwhitened EMA. Same rows, same β (`:6273-6276`).
   - These are what "sketch estimation" should mean. Only (a) exact eigenpairs, (b) the same KL selection in Dw coordinates and (c) polon's δ isolate them.

## Q2. Is the readout valid?
- **"F1 ≈ B ⇒ sketch estimation".** Not valid as written, because F1 differs from polon by θ (item 3) and by selection (item 1). F1 ≈ B could simply mean that "θ = 0.1125τ̄ plus k exact directions is enough".
- **"All ≈ polon ⇒ needs tail directions".** Unsound.
  - Only one θ and one lr are tested. A budget structure at its own optimal damping is untested.
  - Tail eigenvectors do not reproduce across data halves. So the dense metric's tail action on stored directions is close to noise-fitting, and its gain more plausibly comes from the tail *level and damping profile*. That is exactly what F2/F3 could capture at the right θ.
  - A null result here cannot distinguish "no budget metric can do it" from "wrong θ".
- **Eigen-ordering in a noisy T.** With an EMA horizon of about 100 steps and k = 256 out of d ≤ 8192, the top-k set near the cutoff is unstable. Polon's KL selection differs anyway. Report the overlap of the F1 and polon subspaces at one refresh (offline, CPU or small GPU).

## Q3. Which θ?
- θ = 0.1125τ̄ is wrong as a single fixed value for these structures:
  - Each structure carries a different implicit damping. F1-style tails add about 0.24–0.32τ̄; F2 adds about 0; F3's flat level is its own.
  - B's θ optimum is likely below 0.1125τ̄ (step-875 evidence above).
- Parametrise by **total effective damping**, θ_tot = θ + θ_impl(structure), computed offline from the Td at one refresh with the P2 formula. Then bracket θ_tot at about {0.03, 0.11, 0.45}τ̄.
- lr: dense arms prefer a lower lr than polon (θ = 0.45τ̄: best at 0.14, the edge). Use lr ∈ {0.14, 0.2} only at the winning θ.

## Q4. Comparability of the "less damping hurts" evidence
- cand +1.41e-3, L1 0.34478 vs polon 0.34405, and δ = 1e-8 at +1.03e-3 all come from **B16, 9000 steps, lr 0.12, constant protocol** (`theta_handoff.md:31-38`, `theta_harmonic_mean.md:220-227`). That is not B128 WSD50 1125.
- They also differ from polon in non-metric knobs: oi tracker vs Nyström, bf16 momentum, ns steps.
- Every gap is below σ_AdamW (1.41e-3 = 0.83σ) and within the 6.7e-4 commit spread.
- θ_d8/θ_polon has median 0.97 (`theta_harmonic_mean.md:207`), so δ = 1e-8 barely reduces damping.
- The notes call this "weak evidence" and say "final loss is flat in damping" (`theta_handoff.md:117`).
- **Not valid** as evidence that less damping hurts within polon's structure, and not comparable to the dense runs.

## Q5. Premise ledger (D = derived, M = measured, A = assumed, X = contradicted)
| # | Premise | Status |
|---|---|---|
| 1 | Dense B beats polon by ~2.7e-3 at one seed | M (logs). σ at B128 not measured; the branch spread underestimates it |
| 2 | B (0.1125τ̄, lr 0.2) is the dense optimum | X, provisional: step 875 favours θ 0.028τ̄ and lr 0.14 |
| 3 | F1 = polon structure with exact inputs | X: Q1 items 1–4 |
| 4 | One θ is fair across structures | X: implicit damping differs by ~0.3τ̄ |
| 5 | Less damping hurts within polon | Not supported: other protocol, sub-σ, δ barely moves θ (Q4) |
| 6 | Dense path can host F1/F3 by replacing Td | X: unit-diagonal and live-D_t renormalisation (`:6402-6405`) |
| 7 | Tail directions are storable signal | X: they do not reproduce across halves. So premises 3–4 decide, not this one |
| 8 | P2 explains polon's damping | M, weak: 22 sides, q10–q90 0.10–1.73 |
| 9 | Offline score s can rank arms | X: failed its calibration gate |

- **Cross-premise conflict.** Premise 5 says less damping hurts. Dense θ 0.1125 < 0.45 < 1.8 (lr 0.2) and the step-875 θ = 0.028τ̄ lead both say less damping helps in the dense family.

## Q6. Cheaper or more decisive design. Changes C1–C6:
- **C1.** Wait for the bracket runs to finish (about 250 steps). Fix (θ_B*, lr_B*) from them, not from (0.1125τ̄, 0.2).
- **C2.** Build F1 faithfully, with a code path that keeps the structure's own diagonal (bypass the D_r renormalisation):
  - same Dw coordinates, same KL selection, Rayleigh–Ritz K, polon's δ = 1e-4 max-ref, lr 0.2.
  - F1 − polon is then pure sketch error.
  - Add a CPU test: with Td = polon's R̂ in Dw coordinates, the operator must equal polon's to float32.
- **C3.** F2 (deflated) is valid in the current path. Run it at θ_B* and at one θ_tot-matched neighbour.
- **C4.** Drop raw-coordinate F3. The raw single-level bulk is the d-side identity, already ranked far behind (`theta_handoff.md` L_noise 1.55e-1 vs 6.29e-2). If kept, use D-whitened PPCA (cand form) + θ, which also needs the C2 path.
- **C5.** Minimal set: F1* (1 run) + F2 at {θ_B*, 4θ_B*} (2 runs). Add an lr neighbour (0.14 or 0.28) only for the best arm within 1e-3 of B*. That is 3–4 runs, not 9.
- **C6.** Before any comparative sentence, measure one same-seed full from-scratch rerun of B or polon, or state that the 1.7e-4 cross-commit polon pair is the only full-run spread.
- **Offline gate before C2.** Overlap of F1* (KL-selected) and raw top-k subspaces at one refresh. If the overlap is high, items 1–2 are moot and C2 can skip the selection change.

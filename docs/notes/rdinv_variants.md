# polora: rdinv variants, paper-figure provenance and release-code history

## Moved from CLAUDE.md (2026-11-16)

### Paper-figure provenance
- `~/lora/paper/paper_plots.ipynb` -- titled "KL-diag protagonist (Polar-LoRA)"; sets `PROTO = {'optimizer': 'kl-diag-polar-lora', 'cw_nesterov': True, 'polar_method': 'polar_express', 'beta1': 0.9, 'precond_method': 'gram_ns', ...}` ("locked kl-diag config").
- `~/lora/paper/paper_figs.ipynb` -- figs 1-3 label the kl-diag arm **"PoLoRA"** (fig1 arms: AdamW, LoRA-RITE, Muon, PoLoRA, iMuon; headline speedup x1.63).
- `adam-polar-product-...-clean` appears 83x in slurm_submitted but is NOT a paper-figure arm.
- `polora.Polora` bit-identical -- confirmed live (max abs diff 2.98e-8 over 8 steps) by `_faithfulness/test_equivalence.py`.

### Schedule and release-code history
- "**PolarExpress schedule is horizon-aware since 2026-07-16** (both repos) ... The PAPER RUNS used the older first-8-of-10 truncated schedule; measured delta old-vs-new: ≤3e-7 relative over 25 steps, loss-identical. The numerics pin (`tests/test_numerics.py`) was regenerated for the new schedule."
- "**Release-code policy (user-mandated, 2026-07-16)** ... Applied in both repos, protagonist paths: ρ's `+eps` removed (ρ = lr/(σ_A+σ_B), now literally Algorithm 1's line), the D-normalization floors flipped from additive `+eps` to `clamp_min(eps)` = the paper's max(‖D‖₂, ε) form, the `_rdinv` ones-fallback and no-op clamps removed earlier. Algorithm 1's box ↔ code is now literal. Pin regenerated after each numerics change; gate re-verified."
- Data loading "Verified for `~/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32`."

### Relative-damping (A) vs (B) -- finding (APPLIES to the headline optimizer)
- Since the paper protagonist = kl-diag-polar = `polora.Polora`, this is IN the headline runs.
- (A) and (B) give the **identical per-step update** (per-pair scale washes out via polar + the sigma_max trust region). Confirmed: 1-step diff = 0.
- They differ ONLY through the slow second-moment EMA. Live realistic-scale full-eval run (jobs 6561753=A, 6561755=B; `AB_{A,B}.jsonl`): A is below B at every checkpoint through step 4000. Gap grew to 0.007627 (~1.84%) at step 2250, then slowly decreased to 0.006082 (~1.55%) at step 4000. This OVERTURNS the earlier 150-step "<0.06%, no growth" read (a short-run over-conclusion). Partly an HP confound: B runs at A's tuned lr 0.01, never re-tuned.
- Per the KL-Shampoo paper, KL→unbiased MLE (≈B), VN→trace-normalized (matrix Adafactor), Frobenius. (A) is MAX-normalized (≈unit-spectral-norm), neither KL nor VN. Justifying (A) PRECISELY REQUIRES exhibiting the valid divergence whose Kronecker-projection gives the max-normalized rule (candidate: a KL/VN projection under a spectral-norm constraint).
- DECISION: not switched. (B) is principled (KL/unbiased) but switching = re-tune + re-run. (A) is empirically ahead here but HP-confounded + open divergence justification. Open experiment: B-only lr sweep {0.0033,0.033,0.1} vs A@0.01 (reuse overnight A@0.01, B@0.01) to test if B at its own lr matches A.

### rdinv-variant investigation -- A vs B vs VN (live; job 6562227)
- Branch `investigate/rdinv-variants` in `~/lora`, commit `b3cb9c9`. Added an `rdinv_variant` knob to `CurvatureWhitenLoRA._rdinv` (+ `optim_config`, `train.py`, `build_optimizer`). Variants = the damping-floor REFERENCE SCALE on the large-side diagonal metric: **A** (shipped/paper): own op-norm, `(x/x_max+δ)^(-1/2)`, floor `δ·x_max`. **B** (raw/unbiased KL gauge): `(x+δ·x_max)^(-1/2)`, SAME op-norm floor. **VN**: `(x+δ·Tr(partner))^(-1/2)`, trace-scaled, per-pair scalar.
- probe: step-1 update identical, diverge step-2+, ~1.5–3% realistic.
- VN at δ=1e-4 is likely over-damped (floor `δ·Tr` ≫ `δ·max`). Matched-δ for VN = a FUTURE run; needs a kl-diag snapshot to measure `Tr/max` of `D_in/D_out`. The existing `lora_playground/snapshot_analysis` snapshots are the AdamPolarProduct (chord-tight) family (pair_state: A,B,m,u,v) -- they LACK `D_in/D_out`, so they can't answer this.
- `build_optimizer` forwarding bug (omitted `rdinv_variant`, silently defaulted to A) fixed + verified (B and VN both reach the optimizer, run clean). Variant A stays bit-identical to the paper (`_faithfulness/test_equivalence.py` = 2.98e-8).
- SWEEP job 6562227 (`rdinv_variants_lr_bw`, Blackwell, 6 cells): B,VN × lr{3e-3,1e-2,3e-2}, δ=1e-4 FIXED (user: no δ tuning yet, lr sweep only). A reused from records (clean protagonist filter → best A lr=0.01 final 0.3644). Notebook: `~/lora/notebooks/rdinv_variants_analysis.ipynb` (loads via canonical loader, splits by rdinv_variant). Monitoring: mu-monitor `rdinv_variants_lr` + jobtrack `~/jobtrack-6562227.log`.
- OPEN theoretical thread (user's "divergence + constraint" idea): whether A's op-norm normalization is a valid-divergence projection under a spectral-norm CONSTRAINT. Anchors: paper `\section{Factor Self-Balancing}` (`‖B‖₂/‖A‖₂→1`, ρ largest at the balanced point → spectral-norm gauge is natural) + Kulis, Sustik, Dhillon 2009 (Bregman matrix-divergence projection ONTO constraint sets). Separable-spectral-Bregman functions (KL/LogDet via `-log λ`, VN via `λ log λ`) do not include max-eigenvalue (not a separable spectral sum), so A is not a plain Bregman projection -- the constraint is the candidate justification.

### Scratch
- "A/B + equivalence harnesses from this investigation live in the session scratchpad, not committed. Latest: `.tmp_scripts/ab_vn_perstep.py` (A/B/VN per-step distinctness), `.tmp_scripts/plot_simple.py` -> `polora/ab_loss.png` (overnight A vs B curve)."

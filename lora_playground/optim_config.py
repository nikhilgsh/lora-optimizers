"""``OptimizerConfig`` — the single source of truth for optimizer hyperparameters.

See ``docs/notes/optimizer_factory_redesign.md``. This dataclass mirrors the
tunable parameters of ``build_optimizer`` exactly (same names, same defaults), so:

  * ``from_namespace(args)`` is a trivial field-by-field copy (the argparse names
    match), and
  * it is logged DIRECTLY as the config event (``asdict(config)``), so the log can
    never drift from what was passed — there is no second hand-maintained list.

Structural constants (``eps``, ``magnitude_rule``, ``operator_type``,
``kl_coupled``, …) are NOT here — they are the optimizer's identity and live in
its ``OptimizerSpec.fixed`` (see ``optim_specs.py``).
"""
from __future__ import annotations

from dataclasses import dataclass, fields, asdict
from typing import Optional


@dataclass(frozen=True)
class OptimizerConfig:
    lr: float

    # Adam / momentum
    beta1: float = 0.9
    beta2: float = 0.999
    weight_decay: float = 0.0

    # preconditioner / damping
    precond_delta: float = 1e-6
    precond_delta_relative: bool = False
    precond_gamma: float = 0.5
    precond_ema_beta: float = 0.99
    # Gram-preconditioner cache refresh cadence. Live for adam-scaled-lora /
    # adam-lin-lora / adam-lin-core-lora / adam-polar-product-lora /
    # adamuon-polar-product-lora. For the curvature-whiten family
    # (CurvatureWhitenLoRA: kl-diag-*, kl-shampoo-*, diag-shampoo-*,
    # curvature-whiten-*) it gates ONLY the QR-eigenbasis refresh and therefore
    # does nothing unless precond_method == "eigh"; the production "gram_ns"
    # path (and "higham") rebuilds S^{-1/2} from the current Gram every step.
    precond_refresh_every: int = 1
    # kl-rotdiag-polar-lora: eigenbasis refresh cadence and the widest side rotated
    # (None = every side). Read only by RotatedCurvatureWhitenLoRA.
    basis_refresh_every: int = 50
    basis_max_dim: Optional[int] = None
    basis_min_dim: Optional[int] = None
    basis_freeze_spectrum: bool = False
    basis_split_k: int = 0
    basis_share: Optional[str] = None
    basis_sketch_rows: int = 0
    basis_nystrom_cols: int = 0
    basis_nystrom_whiten: bool = False
    lowrank_rank: Optional[int] = None
    lowrank_oversample: int = 64
    lowrank_refresh_every: int = 200
    lowrank_live_spectrum: bool = False
    lowrank_stagger: int = 1
    lowrank_refresh_warmup: bool = False
    lowrank_innovation: str = "off"
    lowrank_state: str = "compact"
    basis_rank_k: int = 0
    dump_query_every: int = 0
    dump_query_dir: Optional[str] = None
    dump_query_pairs: Optional[str] = None
    dump_stream_dir: Optional[str] = None
    precond_method: str | None = None  # None → optimizer class's family default (cw=eigh, pp=higham)
    higham_iters: int = 10
    higham_compute_dtype: str = "fp32"
    curvature_beta: float = 0.99
    curvature_whitening: bool = False
    scaled_metric: bool = False
    lora_plus_multiplier: float = 1.0

    # SVD / GaLore (targets-based)
    svd_rank: Optional[int] = None
    svd_niter: int = 4
    galore_update_proj_gap: int = 200
    galore_scale: float = 0.25

    # PSI
    psi_inner_iters: int = 1
    psi_momentum: float = 0.9
    psi_rho: float = 0.01
    psi_momentum_rank: Optional[int] = None

    # Muon / polar
    muon_ns_steps: int = 5
    muon_alpha: int = 16
    muon_rank: int = 16
    polar_norm_dir: str = "frob"
    polar_sigma_power: Optional[float] = None
    polar_method: str = "ns"
    polar_core_remix_alpha: float = 0.0
    ns_form: str = "gram"
    htmuon_p: Optional[float] = None

    # Picard / Anderson
    picard_alpha: float = 1.0
    picard_iters_override: Optional[int] = None
    anderson_m: int = 0
    anderson_reg: float = 1e-10

    # curvature-whiten ablation flags
    # rdinv_variant: reference scale for the relative-damping floor in _rdinv
    # (the large-side diagonal metric). "A" = own op-norm (shipped/paper:
    # (x/x_max+δ)^{-1/2}, floor δ·x_max); "B" = raw/unbiased KL gauge
    # (x+δ·x_max)^{-1/2}, same op-norm floor (= A up to a per-step gauge, but the
    # Q/P EMA diverges because SAinv carries the partner factor's
    # time-varying max); "VN" = von Neumann / matrix Adafactor (x+δ·Tr(partner))^{-1/2},
    # the trace-scaled projection (Wu Lin et al. Table 2, S_a=E[GGᵀ]/Tr(S_b)). δ is
    # NOT comparable across variants (op-norm-relative for A/B, trace-relative for
    # VN). Only "A" reproduces the paper figures; B/VN are the investigation.
    rdinv_variant: str = "A"
    # Decouples the _rdinv (P,Q diagonal-metric) damping floor from precond_delta
    # (which also sets the small-side C_A/C_B inverse-sqrt floor). None -> use
    # precond_delta (coupled). Set it to sweep the diagonal floor alone (e.g. VN's
    # trace-relative δ) while holding the curvature-inverse floor fixed.
    rdinv_delta: float | None = None
    # Init of the diagonal metric EMAs Q/P. "zero" (shipped/paper):
    # step 1 uses the _rdinv identity fallback (the step-one rule). "ones": step 1
    # normalizes to the same identity without the special case, but the EMA carries a
    # decaying β₂ᵗ identity prior through warmup. Identical step-1 update; differs only
    # in the warmup transient. Ablation only — "zero" reproduces the paper figures.
    cw_metric_init: str = "1e-12"
    cw_picard_iters: int = 1
    # Alg 1 line 423 IS the Nesterov look-ahead, so True is the manuscript's
    # algorithm; False is an ablation. The 12 sweep wrappers that deliberately
    # run the no-look-ahead arm now pass --no-cw_nesterov explicitly.
    cw_nesterov: bool = True
    cw_no_radius: bool = False
    cw_no_diag_curv: bool = False
    # Center the curvature statistics: feed (g - EMA mean of g) instead of g into the KL
    # statistic (diagonal Q/P and the kl-lowrank rank-k sketch). kl_coupled paths only.
    cw_center_stats: bool = False
    # What fills the two r x r slots (C_B, C_A): "product" = (B^T P B, A Q A^T),
    # "one-sided" = (I, I), "factorwise" = (P_A, Q_B). None inherits the optimizer
    # spec's pinned diag_metric (product where it is True, factorwise where False)
    # so the default changes no existing arm.
    precond: str | None = None
    # Resume-only diagnostic: consume checkpointed factorwise P_A/Q_B but stop
    # their EMA writes. P,Q, moments, factors, and all other state remain live.
    freeze_factorwise_slots: bool = False
    # How accurately the matrix sign is applied to the whitened momenta — ORTHOGONAL
    # to `precond`. "full" = msign; "diag" approximates the Gram inside it by its
    # diagonal, giving rownorm(Z_A) / colnorm(Z_B) with no r x r inverse sqrt.
    msign: str = "full"
    cw_unpinned: bool = False
    cw_solved_rho: bool = False
    # Frobenius magnitude rule ablation: ||dX||_F = c_X * lr per factor, replacing rho/sigma_max(W).
    cw_fro_magnitude: bool = False
    # Merged Frobenius rule: one per-pair scalar s with ||scale (B dA + dB A)||_F = lr (scale = lora_alpha / r).
    cw_merged_fro: bool = False
    cw_merged_lora_scale: float = 1.0
    # Merged rule on the standard rule's dA, dB (A/B split kept; only the time profile changes). Needs cw_merged_fro.
    cw_merged_keep_split: bool = False
    # CurvatureWhitenLoRA: "qk" = per-attention-head msign of the q_proj / k_proj B direction; "off" = unchanged.
    head_split_msign: str = "off"
    # kl-lowrank-polar-lora: "on" = head-block-diagonal base (q/k/v B, o A sides) under the Nystrom rank-k part.
    head_block_base: str = "off"
    # kl-lowrank-polar-lora: damping floor reference of the d-side metric. "diag_max" = δ·max diag (D = q/q_max + δ);
    # "lambda_max" = M0 + δ·λ_max(M0)·I with M0 the full diag + rank-k metric; "prequential" = M0 + c·I with c per
    # pair side chosen from held-out gradients (no δ).
    lowrank_floor_ref: str = "diag_max"
    # "prequential" only: observe the window sample on every N-th step (1 = every step).
    lowrank_floor_pq_every: int = 1
    # kl-lowrank-polar-lora: net d-side power of the direction. 1 = msign(M S) Sᵀ with S Sᵀ = Q̂^-1 (default);
    # 0.5 = DiMuon's split, S½ = D^-1/4 (I + U(K^-1/4 - I)Uᵀ), S½ S½ᵀ = D^-1/4 R̂^-1/2 D^-1/4.
    lowrank_dside_power: float = 1.0
    # kl-lowrank-polar-lora: comma list of step parts whose GEMMs take bf16 inputs with fp32 accumulation
    # ("" = none, default): apply (low-rank R^-1/2 applies), sketch (sketch increment), mfro (merged-fro Grams).
    cw_lowp_gemms: str = ""
    # kl-lowrank-polar-lora: fold the unwhiten into the whiten (one R̂^-1 apply; msign from Gram factors). Exact algebra.
    cw_fold_apply: bool = False
    # kl-lowrank-polar-lora with cw_merged_fro: keep BᵀB, AAᵀ as running state, re-formed every N steps (0 = off).
    cw_mfro_gram_resync: int = 0
    # kl-lowrank-polar-lora with cw_merged_fro: merged-rule Grams and s every m steps, s / lr reused between (1 = off).
    cw_mfro_s_every: int = 1
    # kl-lowrank-polar-lora: factors, grads and momentum as views into per-shape-group stacked buffers (no gathers).
    cw_stacked_state: bool = False
    cw_momentum_dtype: str = "fp32"
    # kl-lowrank-polar-lora: comma list of memory-pass removals in the step ("" = none): u16 (persistent fp16 U),
    # mfro (unwhiten + merged-rule fusion). Same algebra, fp32 rounding.
    cw_step_fuse: str = ""
    # kl-lowrank-polar-lora, precond one-sided: r-side whitening of the direction. "msign" = msign(M S) (instantaneous
    # Gram); "expected_gram" = L^-1/2 M S with L the EMA of the whitened gradients' r x r Gram plus a held-out ridge.
    cw_rside_whiten: str = "msign"
    # kl-lowrank-polar-lora: Nystrom refresh core. "eigh" = top-k eigenpairs of the l x l Ritz matrix (U, diagonal K);
    # "ns" = eigendecomposition-free: subspace-iteration k-subspace + k x k matrix core and its Gram-NS inverse sqrt.
    lowrank_refresh_core: str = "eigh"
    # kl-lowrank-polar-lora: Nystrom sketch update every s-th step at decay cb^s (1 = every step).
    lowrank_sketch_stride: int = 1
    # kl-lowrank-polar-lora: learned d-side diagonal multiplier, one majorize-minimize step per refresh (the step's
    # diagonal is the damped diagonal times the multiplier); gamma = EMA weight of the majorizer coefficients over refreshes.
    lowrank_diag_mm: bool = False
    lowrank_diag_mm_gamma: float = 0.9
    # kl-lowrank-polar-lora, diagnostic reference: the dense d-side metric in place of the diagonal + rank-k part (a
    # dense fp32 EMA per side and one eigh per side per refresh); damping None = the low-rank path's own δ.
    lowrank_dense_ref: bool = False
    lowrank_dense_damping: float | None = None
    # damping reference ("max": δ relative to max diag Td; "mean": δ_eff = c · mean / max diag Td per member, i.e.
    # θ = c · tr(Td) / d) and power p of the D_t-whitened dense metric (step S Sᵀ = D_t^-1/2 C^-p D_t^-1/2)
    lowrank_dense_damping_ref: str = "max"
    lowrank_dense_power: float = 1.0
    # kl-lowrank-polar-lora, the low-rank path's own damping reference: "max" (default, δ = precond_delta relative to
    # max q, applied as D = q / max q + δ) or "mean": the "lambda_max" closed form M0 + δ_eff I with
    # δ_eff = lowrank_damping · mean(q) / max(q) per member at each refresh (the rank-k estimate of the dense mean mode)
    lowrank_damping_ref: str = "max"
    lowrank_damping: float | None = None
    # with lowrank_damping_ref="mean": estimate T + θ I as a diagonal tail Ψ (floored at θ, refitted by one
    # factor-analysis step per refresh) plus the rank-k head, instead of the closed form M0 + δ_eff I
    lowrank_fa_tail: bool = False
    # with lowrank_dense_ref: also run an unread polon + MM-diagonal shadow sketch and log, at every refresh, the
    # T-weighted step error J_T,w of the polon / polon+MM / diagonal metrics against the run's dense metric.
    lowrank_dense_shadow: bool = False
    # kl-lowrank-polar-lora diagnostic: unbiased forward estimate (later sketch updates' rows, consecutive pairs) of
    # the deployed d-side metric's T-weighted step error and of re-weightings on its basis; one event per refresh.
    lowrank_forward_est: bool = False
    # kl-lowrank-polar-lora: deploy each refresh's (U, K) with the complement's level fitted on the closing interval
    # (w0 = (a - e) / b from consecutive sketch updates; K <- K / level); and the Ritz-pair selection (kl | top).
    lowrank_level_fit: bool = False
    lowrank_select: str = "kl"
    # lowrank_level_fit's rule: "r1p" (the two-atom cone w P + κ U K^-1 Uᵀ, ratio κ / w from its 2 x 2 normal
    # equations) or "ls" (one parameter with K frozen, w = (a - e) / b: not scale closed, for comparison); "kl" (the
    # linear criterion's level, the mean of the complement tr(P C) / (d - k), in-sample at the refresh, with selection
    # by KL mass at that level) or "klf" (the same, the level then re-estimated from the updates after the refresh).
    lowrank_level_rule: str = "r1p"
    # kl-lowrank-polar-lora with lowrank_level_fit and lowrank_select="top": the d-side diagonal is D0 exp(θ d1), d1 the
    # centred log leftover variance of the refresh's fit and θ one scalar per side fitted from the closing interval's
    # rows by the forward estimate of the refit at θ (held-out acceptance); the rank part is refit in those coordinates.
    lowrank_diag_fit: bool = False
    # kl-lowrank-polar-lora: "oi" replaces the sketch and its refreshes (after polon's first refresh at a step >= 64)
    # by the linear criterion's per-update rule: one orthogonal-iteration step of U on β model + (1 - β) block, K by
    # its running average at the pre-block basis, and the trace-conserving level of the complement (K / level deployed).
    lowrank_track: str = "off"
    # lowrank_track="oi" options (optim.py, the section above `_oi_init`): the criterion's per-update diagonal in the
    # curvature-scaled form with its derived stability guard; start at the first sketch update from the flat prior
    # (no sketch, no refresh) instead of polon's refresh at step >= 64; a "track_oi" event every N steps (level,
    # held-out scale, selection scan; 0 = off).
    lowrank_track_diag: bool = False
    lowrank_track_start: str = "sketch"
    lowrank_track_log_every: int = 0
    # DIAGNOSTIC: the level deployed by lowrank_level_rule="kl" times this constant (1 = the rule).
    lowrank_level_scale: float = 1.0
    # lowrank_track="oi": the constrained family K_i >= level (weights below the level are pooled into it, per update).
    lowrank_track_floor: bool = False
    # lowrank_track="oi": re-express (U, K, level) in each block's diagonal before the update (polon's diagonal moves
    # every step; without this the state stays in the coordinates it was accumulated in).
    lowrank_track_rebase: bool = False
    # lowrank_track="oi": deploy the tracked K at level 1 (polon's level) instead of K / ℓ; state unchanged.
    lowrank_track_level_one: bool = False
    lowrank_track_u_dtype: str = "fp32"
    lowrank_track_orth: str = "cholqr2"
    # lowrank_track="oi": a second tracker state updated by another d-side rule from the same blocks, scored by the
    # same prequential criterion and never read by the step ("cand" = floor + rebase, "phi" = floor + diag; "off").
    lowrank_track_shadow: str = "off"
    # lowrank_track="oi" with lowrank_track_log_every > 0: log descent_cos per side for the main rule, the shadow and
    # the raw momentum: the cosine of each rule's d-side update direction at step t with minus the gradient at t + 1
    # (read-only: the step is unchanged).
    lowrank_track_descent: bool = False
    # lowrank_track="oi" with lowrank_track_descent and a lowrank_track_shadow: also keep the dense d-side reference
    # (lowrank_dense_ref's metric on the same rows; lowrank_dense_damping sets its δ) and log per side the cosine of the
    # main / shadow / raw direction with its direction, Frobenius (dense_cos ...) and Td-weighted (dense_cosT ...);
    # read-only.
    lowrank_track_dense_cos: bool = False
    # lowrank_track="oi" with lowrank_track_descent and a lowrank_track_shadow: log per side where the main / shadow /
    # raw d-side directions put their energy (tracked span, model- and Td-weighted cost, top-kappa coordinates);
    # read-only.
    lowrank_track_energy: bool = False
    # DIAGNOSTIC ONLY (per-module rules are banned as a design): lowrank_track="oi" with lowrank_track_diag, a comma
    # list of side widths d; the phi rule (diag D-step, no rebase) runs only on the stores of those widths (resp. on
    # all but those, for _except), every other store runs the cand rule (polon's diagonal with rebase). "" = off.
    lowrank_track_diag_widths: str = ""
    lowrank_track_diag_widths_except: str = ""
    # DIAGNOSTIC ONLY (as above): a comma list of leaf module names (q_proj, ..., down_proj); the phi rule on both
    # sides of every pair of those modules (resp. all others, for _except), the cand rule on both sides of the rest.
    lowrank_track_diag_modules: str = ""
    lowrank_track_diag_modules_except: str = ""
    # with either selection above: the cand stores' tracked-U storage ("" = lowrank_track_u_dtype; fp32 / bf16).
    lowrank_track_cand_u_dtype: str = ""
    # kl-lowrank-polar-lora: damped-inverse d-side metric. "off" (default, polon's step bitwise); "raw" = the step's
    # d-side metric is (T̂ + θ̃ I)^-1; "whitened" = (T̂ + θ' D)^-1, θ' = θ̃ d / tr D. θ̃ (polon units, polon's floor is
    # δ) from damped_theta_rule: "boundary" (no constant; docs/notes/nonmyopic_metric.md (15)), "fixed"
    # (damped_theta_value), "spectral" (damped_G), formed at each sketch refresh (optim.damping_theta).
    damped_placement: str = "off"
    damped_theta_rule: str = "boundary"
    damped_theta_value: float | None = None
    damped_G: float | None = None
    # kl-lowrank-polar-lora: at each refresh replace the sketch's U block Ny_U = EMA[Σ_w U] by its projection onto
    # span(U), U (UᵀU)⁻¹ Uᵀ Ny_U = U EMA[Uᵀ Σ_w U] (the k x k core), dropping the out-of-span part that rotates U;
    # the p Gaussian columns are kept. Same math as a store holding only the core (scripts/diag/sketch_stride.py "core").
    lowrank_core_only: bool = False
    # kl-lowrank-polar-lora: the sketch probe's p random columns G. "gauss" = unit-norm Gaussian from a per-pair
    # torch.Generator (held between steps); "rademacher" = ±1/√d from an integer hash of (pair, side, refresh step,
    # row, column), formed inside the step (traceable, nothing held; scripts/diag/sketch_stride.py "rad" arm).
    lowrank_probe: str = "gauss"
    # kl-lowrank-polar-lora, compact state: bits per stored U entry. 8 = int8 (64-row absmax blocks per column);
    # 4 = 4 bits in the same blocks with 4-bit Shampoo's linear-2 map, two rows packed per byte, plus one Björck step V <- 1.5 V - 0.5 V VᵀV after each
    # dequantization (the raw 4-bit basis is non-orthonormal enough to make I + U(K - 1)Uᵀ indefinite;
    # scripts/diag/sketch_stride.py "q4l2").
    lowrank_u_bits: int = 8
    # kl-lowrank-polar-lora, compact state: storage of the sketch Ny. "dense" = Ny (bf16); "resid8" = an fp32 core
    # C = UᵀNy (k x l) plus the residual R = Ny - U C in int8 (64-row absmax blocks, round-to-nearest), U the stored
    # U (fixed between refreshes). Offline it matches bf16 Ny (scripts/diag/sketch_stride.py "q8resid8"); plain int8
    # Ny does not ("int8_rn").
    lowrank_ny_store: str = "dense"
    # kl-lowrank-polar-lora ablation: comma list of <module>.<A|B> sides (e.g. "q_proj.B,k_proj.B") whose rank-k
    # correction is reset to the identity after every refresh, leaving the diagonal metric alone on those sides.
    lowrank_off_sides: str = ""
    # kl-lowrank-polar-lora: "basis" = one U per group of A sides reading the same input (q/k/v_proj, gate/up_proj of a
    # layer), members keep their own diagonal and eigenvalues; "basis_resid" also shares the sketch residual on the U
    # columns (loss-exact emulation; storage still per member).
    lowrank_share: str = "off"
    # GEMM operand precision of the Gram-space PolarExpress msign (optim.msign_gram_shared): the curvature-whiten
    # family's paired msign (_polar_pair) and dimuon-lora under dimuon_msign="gram". "fp32" = unchanged.
    msign_precision: str = "fp32"
    # dimuon-lora: "vendored" = third_party.dimuon._polar_express (fp16, its own 5 steps; unchanged), "gram" = the
    # recipe's routine (optim.msign_gram_shared) at muon_ns_steps iterations and msign_precision.
    dimuon_msign: str = "vendored"
    # Re-factor every pair into the balanced gauge (B'ᵀB' = A'A'ᵀ, same BA) every K
    # steps; 0 = off. CurvatureWhitenLoRA protagonist path only.
    cw_rebalance_every: int = 0
    # r-side switch (CurvatureWhitenLoRA, precond=product): steps t > S run precond=one-sided. None = off.
    cw_rside_switch_step: int | None = None
    # Decoupled r side (CurvatureWhitenLoRA): estimator / direction slots product|identity (None = precond's),
    # and what the switch at cw_rside_switch_step changes: both | direction | ramp (over cw_rside_ramp_steps).
    cw_rside_estimator: str | None = None
    cw_rside_direction: str | None = None
    cw_rside_switch_kind: str = "both"
    cw_rside_ramp_steps: int = 0
    # Path to a realized merged-step schedule JSON (CurvatureWhitenLoRA cw_step_schedule).
    cw_step_schedule: str | None = None
    cw_factor_a: float = 0.0
    cw_factor_b: float = 0.0
    # dimuon-split-lora (lora_playground/dimuon_split.py): A/B branch split of the merged step and the
    # B-branch energy share for split='fixed_w'. The merged-step schedule is cw_step_schedule.
    dms_split: str = "per_factor"
    dms_w: float = 0.5
    dms_balance_gain: float = 1.0   # split='balance_w': w_i = clip(1/2 + gain * delta_i, 0.02, 0.98)
    # Pre-polar (H) dump — the matrices msign is applied to, saved for the
    # offline approximate-LMO scores in lora_playground.lmo_diagnostics.
    # OFF at 0. Diagnostic only: the update is unchanged.
    dump_pre_polar_dir: Optional[str] = None
    dump_pre_polar_every: int = 0
    dump_pre_polar_pairs: Optional[str] = None
    dump_pre_polar_max_pairs: int = 6

    # SOAP
    soap_beta: float = 0.95
    soap_refresh_every: int = 1

    # SSC (spectral soft clip)
    ssc_c: Optional[float] = None
    ssc_nsteps: int = 10
    ssc_kappa: Optional[float] = None
    ssc_kappa_refresh_every: int = 1
    ssc_kappa_warmup_steps: int = 5
    ssc_kappa_solver: str = "eigvalsh"
    ssc_kappa_bisect_iters: int = 3
    ssc_kappa_cache_share_picard: bool = False
    ssc_kappa_cache_ema_beta: Optional[float] = None
    ssc_kappa_bisect_mode: str = "sequential"
    ssc_kappa_bisect_nsteps_eval: Optional[int] = None
    ssc_kappa_cross_group_eigvalsh: bool = True
    ssc_kappa_diagnose_eigvalsh: bool = False
    ssc_kappa_diagnose_start_step: int = 1
    ssc_kappa_diag_ema_beta: Optional[float] = None

    # diagnostics / debug
    log_basic_diagnostics: bool = False
    log_heavy_diagnostics: bool = False
    optim_diagnostics_every: int = 20
    log_non_finite: bool = False
    log_non_finite_start_step: int = 1
    debug_optimizer_state: bool = False
    debug_optimizer_state_every: int = 1
    debug_optimizer_state_start_step: int = 1
    debug_snapshot_dir: Optional[str] = None
    debug_snapshot_limit: int = 8
    debug_abort_on_non_finite: bool = False

    @classmethod
    def from_namespace(cls, args) -> "OptimizerConfig":
        """Populate from an argparse Namespace (or any attr-bag). Field names match
        the CLI flag dests, so this is a direct copy of the present fields."""
        kw = {}
        for f in fields(cls):
            if hasattr(args, f.name):
                kw[f.name] = getattr(args, f.name)
        if "lr" not in kw:
            kw["lr"] = getattr(args, "learning_rate", None)
        return cls(**kw)

    def as_event(self) -> dict:
        """The config-event payload — the config object IS the log (no re-listing)."""
        return asdict(self)


# Field-name set for the generic builder's auto-forward (excludes lr, which is
# passed positionally, and the targets-only svd_rank which the builder routes).
CONFIG_FIELDS = {f.name for f in fields(OptimizerConfig)}


# constructor-kwarg name  ->  OptimizerConfig field name (when they differ).
# `betas` and `picard_iters` are special-cased in the builder (see optim_specs).
ALIAS = {
    "ns_steps": "muon_ns_steps",
    "delta": "precond_delta",
    "lr_b_multiplier": "lora_plus_multiplier",
    "diagnostics_every": "optim_diagnostics_every",
    "alpha": "muon_alpha",
    "rank": "muon_rank",
    "gamma": "precond_gamma",
    "ema_beta": "precond_ema_beta",
    "update_proj_gap": "galore_update_proj_gap",
    "scale": "galore_scale",
    "center_stats": "cw_center_stats",
}

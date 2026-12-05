"""Shared LoRA optimizer diagnostics.

Tier-1 diagnostics that depend **only on the factor tensors (A, B)** — not on any
optimizer-internal state — so every LoRA optimizer can emit them identically.
Historically these lived inline inside ``AdamPolarProductLoRA.step()`` and were
therefore absent from every other optimizer (notably ``CurvatureWhitenLoRA`` /
kl-shampoo). They belong here.

Tier-2 diagnostics (whitened-direction spectra, AWC, the σ_max estimate gap)
need the optimizer's intermediate tensors and stay in the optimizer, fed through
an explicit call — there is no clean way to share those without a callback, and
the callback is the honest boundary.

PEFT factor convention (see docs/low_rank_peft_convention.md):
A ∈ (r, d_in), B ∈ (d_out, r), adapter ΔW = (α/r) B A.
"""

import torch

# Keys produced by ``factor_diagnostics`` — used to fill NaN consistently on the
# error path so per-pair records keep a stable key set (the aggregator in
# ``_emit_optim_diagnostics`` reads keys from the first record).
FACTOR_DIAG_KEYS = (
    "balance_resid",
    "norm_A", "norm_B",
    "nrank_A_1e3", "nrank_A_1e2", "nrank_B_1e3", "nrank_B_1e2",
    "stable_rank_A", "stable_rank_B",
    "sigma_max_A", "sigma_max_B", "sigma_ratio",
    "sigma_min_A", "sigma_min_B", "ba_sigma_max", "ba_sigma_min", "ba_cond", "ba_fro",
)


def factor_diagnostics(A, B):
    """Tier-1 factor-only diagnostics for one LoRA pair (A, B).

    Pure function of the two factor tensors; returns a flat ``dict`` of
    float/int stats suitable for per-pair median/min/max aggregation by
    ``_emit_optim_diagnostics``. Costs one r×r matmul + one r×r ``eigvalsh``
    per factor — negligible at the diagnostic cadence even for r=256.

    Fields:

    - ``balance_resid`` — relative Frobenius gap ‖AAᵀ − BᵀB‖_F / max(‖AAᵀ‖,‖BᵀB‖).
      The GL(r) gauge (A, B) → (R⁻¹A, BR) leaves the adapter BA fixed but moves
      the factor conditioning; the *balanced* representative satisfies AAᵀ = BᵀB
      (BaLoRA, Castin et al. 2026, arXiv:2605.31484 — under the paper↔repo factor
      swap). 0 ⇒ on the balanced manifold. Larger values can indicate that the
      current factor representative is far from balanced, but the link to LR
      sensitivity is an empirical hypothesis that must be checked against runs.
    - ``norm_{A,B}`` = ‖A‖_F, ‖B‖_F — useful because PEFT's default zero-B init
      starts far from the balanced manifold, so the residual alone can saturate.
    - ``stable_rank_{A,B}`` = Σσ² / σ_max²  (computed as Σλ / λ_max of the r×r
      Gram, whose eigenvalues λ = σ²).
    - ``nrank_{A,B}_{1e3,1e2}`` = #{ σ² > τ · σ_max² }, τ ∈ {1e-3, 1e-2}
      (numerical rank at two thresholds).
    - ``sigma_max_{A,B}`` = σ_max(A), σ_max(B) — the very quantities the chord/
      Spectron rescale ρ = η/(σ_max(A)+σ_max(B)) divides by, so logging them lets
      the balance↔σ_max-fragility link be tested directly from logs.
    - ``sigma_min_{A,B}`` = σ_min(A), σ_min(B), the r-th singular values.
    - ``ba_sigma_{max,min}``, ``ba_cond`` — the extreme nonzero singular values of the
      adapter product BA and their ratio, from the r×r matrix (AAᵀ)^½ BᵀB (AAᵀ)^½, whose
      eigenvalues are σ²(BA). Gauge-invariant, unlike the factor-wise fields.
    - ``ba_fro`` = ‖BA‖_F = sqrt(tr(AAᵀ BᵀB)), the adapter's total size in weight space.
    """
    A_f = A.detach().float()
    B_f = B.detach().float()
    rec = {
        "norm_A": float(A_f.norm()),
        "norm_B": float(B_f.norm()),
    }
    try:
        G_A = A_f @ A_f.T          # (r, r) = A Aᵀ   (eigs = σ²(A))
        G_B = B_f.T @ B_f          # (r, r) = Bᵀ B   (eigs = σ²(B))
        gA_fro = float(G_A.norm())
        gB_fro = float(G_B.norm())
        rec["balance_resid"] = float(
            (G_A - G_B).norm() / max(gA_fro, gB_fro, 1e-30))
        eigA_raw, V_A = torch.linalg.eigh(G_A)
        eigA = eigA_raw.clamp_min(0.0)
        eigB = torch.linalg.eigvalsh(G_B).clamp_min(0.0)
        smax_A = float(eigA.max())     # = σ_max(A)²
        smax_B = float(eigB.max())
        rec["nrank_A_1e3"] = int((eigA > 1e-3 * smax_A).sum())
        rec["nrank_A_1e2"] = int((eigA > 1e-2 * smax_A).sum())
        rec["nrank_B_1e3"] = int((eigB > 1e-3 * smax_B).sum())
        rec["nrank_B_1e2"] = int((eigB > 1e-2 * smax_B).sum())
        rec["stable_rank_A"] = float(eigA.sum() / (smax_A + 1e-30))
        rec["stable_rank_B"] = float(eigB.sum() / (smax_B + 1e-30))
        rec["sigma_max_A"] = float(smax_A ** 0.5)
        rec["sigma_max_B"] = float(smax_B ** 0.5)
        # per-pair gauge coordinate σ_max(A)/σ_max(B); aggregate (min/median/max across
        # pairs) is the RIGHT gauge-balance stat — ratio-of-medians ≠ median-of-ratios.
        rec["sigma_ratio"] = float(smax_A ** 0.5 / (smax_B ** 0.5 + 1e-30))
        rec["sigma_min_A"] = float(eigA.min() ** 0.5)
        rec["sigma_min_B"] = float(eigB.min() ** 0.5)
        GA_half = (V_A * eigA.sqrt()) @ V_A.T
        eigBA = torch.linalg.eigvalsh(GA_half @ G_B @ GA_half).clamp_min(0.0)
        rec["ba_sigma_max"] = float(eigBA.max() ** 0.5)
        rec["ba_sigma_min"] = float(eigBA.min() ** 0.5)
        rec["ba_cond"] = float((eigBA.max() / eigBA.min().clamp_min(1e-30)) ** 0.5)
        rec["ba_fro"] = float((G_A * G_B).sum().clamp_min(0.0) ** 0.5)
    except torch._C._LinAlgError:
        for k in FACTOR_DIAG_KEYS:
            rec[k] = float("nan")
    return rec


@torch.no_grad()
def snapshot_lora_factors(pairs):
    """Copy (A, B) of every LoRA pair before an optimizer step (for merged_step_norms)."""
    return [(A.detach().clone(), B.detach().clone()) for A, B in pairs]


@torch.no_grad()
def merged_step_norms(pairs, pre):
    """Per-pair ||B dA + dB A||_F of the step just applied, any optimizer.

    ``pairs`` are the live (A, B) after the step, ``pre`` their copies before it, so
    dA = A - A_pre, dB = B - B_pre, and the tangent product step uses the pre-step
    factors (same definition as optim._finite_step_product_diagnostics' tangent_step_norm,
    raw factors, no alpha/r). Computed from r x r Grams; one host sync for all pairs.
    """
    out = []
    for (A, B), (A0, B0) in zip(pairs, pre):
        A0f, B0f = A0.float(), B0.float()
        dA, dB = A.float() - A0f, B.float() - B0f
        dA_g, dB_g = dA @ dA.T, dB.T @ dB
        sq = ((B0f.T @ B0f) * dA_g).sum() + (dB_g * (A0f @ A0f.T)).sum() \
            + 2.0 * torch.trace((B0f.T @ dB) @ (A0f @ dA.T))
        out.append(sq.clamp_min(0.0).sqrt())
    return torch.stack(out).cpu().tolist() if out else []


@torch.no_grad()
def merged_step_parts(pairs, pre):
    """Per-pair (||dB A0||_F^2, ||B0 dA||_F^2) of the step just applied: the two first-order pieces of
    U = B0 dA + dB A0 (raw factors, as merged_step_norms). Their split says which factor's step carries U.
    From r x r Grams; one host sync for all pairs."""
    out = []
    for (A, B), (A0, B0) in zip(pairs, pre):
        A0f, B0f = A0.float(), B0.float()
        dA, dB = A.float() - A0f, B.float() - B0f
        out.append(torch.stack([((dB.T @ dB) * (A0f @ A0f.T)).sum(), ((B0f.T @ B0f) * (dA @ dA.T)).sum()]))
    return torch.stack(out).cpu().tolist() if out else []


@torch.no_grad()
def adapter_norms(pairs):
    """Per-pair ||B A||_F of the current adapter (raw factors, no alpha/r, as merged_step_norms).
    B starts at zero, so this is the displacement of the merged weight from the base. From r x r Grams:
    ||BA||_F^2 = sum((B^T B) * (A A^T)); one host sync for all pairs."""
    out = []
    for A, B in pairs:
        Af, Bf = A.float(), B.float()
        out.append(((Bf.T @ Bf) * (Af @ Af.T)).sum().clamp_min(0.0).sqrt())
    return torch.stack(out).cpu().tolist() if out else []

@torch.no_grad()
def merged_step_spectra(pairs, pre):
    """Exact singular values of each pair's first-order merged step U = B0 dA + dB A0.

    U = [B0, dB] @ [dA; A0] has rank <= 2r, so with thin QRs [B0, dB] = Q1 R1 and
    [dA; A0]^T = Q2 R2, U = Q1 (R1 R2^T) Q2^T and sigma(U) = sigma(R1 R2^T), a (2r x 2r) SVD.
    Returns one descending float32 CPU tensor per pair."""
    out = []
    for (A, B), (A0, B0) in zip(pairs, pre):
        A0f, B0f = A0.float(), B0.float()
        dA, dB = A.float() - A0f, B.float() - B0f
        _, R1 = torch.linalg.qr(torch.cat([B0f, dB], dim=1))
        _, R2 = torch.linalg.qr(torch.cat([dA, A0f], dim=0).T)
        M = R1 @ R2.T
        try:
            # .cpu() inside the try: CUDA reports a non-converged SVD asynchronously, so without the sync the
            # LinAlgError surfaces later at the caller's .item(), outside this guard, and kills training.
            sv = torch.linalg.svdvals(M).cpu()
        except torch.linalg.LinAlgError:
            # Degenerate (e.g. a near-zero step); ROCm's SVD can fail to converge where CUDA's does not.
            # Diagnostics must never kill training: retry in float64 on CPU, else report NaN.
            try:
                sv = torch.linalg.svdvals(M.double().cpu()).float()
            except torch.linalg.LinAlgError:
                sv = torch.full((min(M.shape),), float("nan"))
        out.append(sv.cpu())
    return out


@torch.no_grad()
def factor_update_geometry(pairs, pre):
    """Per-pair factor geometry of the step just applied (any optimizer), for the r-side spectrum-collapse test
    (docs/notes/polar_product/r16_metric_slot_investigation.md, "Where the optimizer states diverge" and
    "Late same-state measurement"). From the PRE-step factors A0 (r x d_in), B0 (d_out x r) and the applied
    dA = A - A0, dB = B - B0:

    - stable_rank_{A,B} = tr G / lambda_max(G), G_A = A0 A0^T, G_B = B0^T B0 (as factor_diagnostics);
    - balance_resid = ||G_A - G_B||_F / max(||G_A||_F, ||G_B||_F) (as factor_diagnostics);
    - weak_share_{A,B}: share of the factor step's energy in the bottom r/2 singular modes of the factor,
      ||U_lo^T dA||_F^2 / ||dA||_F^2 with U_lo the eigenvectors of G_A for its r/2 smallest eigenvalues
      (A's left singular vectors), and ||dB V_lo||_F^2 / ||dB||_F^2 with V_lo from G_B (B's right singular
      vectors) -- the note's "update energy in weak modes" (bottom 8 of r=16) at any r.
    r x r eigendecompositions in float64 on CPU (float32 CUDA eigh fails on near-degenerate Grams at r256);
    the projections run on the factors' device. Returns a list of dicts (nan where a Gram is zero)."""
    out, projs = [], []
    for (A, B), (A0, B0) in zip(pairs, pre):
        A0f, B0f = A0.float(), B0.float()
        dA, dB = A.float() - A0f, B.float() - B0f
        r = A0f.shape[0]
        GA = (A0f @ A0f.T).double().cpu()
        GB = (B0f.T @ B0f).double().cpu()
        rec = {}
        for side, G in (("A", GA), ("B", GB)):
            ev, V = torch.linalg.eigh(0.5 * (G + G.T))
            lmax = float(ev[-1])
            rec[f"stable_rank_{side}"] = float(ev.clamp_min(0).sum()) / lmax if lmax > 0 else float("nan")
            rec[f"_V_{side}"] = V[:, : r // 2] if lmax > 0 else None
        nA, nB = float(GA.norm()), float(GB.norm())
        rec["balance_resid"] = float((GA - GB).norm()) / max(nA, nB, 1e-300)
        VA, VB = rec.pop("_V_A"), rec.pop("_V_B")
        zero = torch.zeros((), device=dA.device)
        projs.append(torch.stack([
            (VA.to(dA.device, torch.float32).T @ dA).square().sum() if VA is not None else zero - 1,
            dA.square().sum(),
            (dB @ VB.to(dB.device, torch.float32)).square().sum() if VB is not None else zero - 1,
            dB.square().sum()]))
        out.append(rec)
    if projs:
        P = torch.stack(projs).double().cpu()
        for rec, (pa, na, pb, nb) in zip(out, P.tolist()):
            rec["weak_share_A"] = pa / na if (pa >= 0 and na > 0) else float("nan")
            rec["weak_share_B"] = pb / nb if (pb >= 0 and nb > 0) else float("nan")
    return out

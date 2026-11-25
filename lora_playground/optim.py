import json
import math
import os
import statistics

import torch
from torch.optim import AdamW, Optimizer, SGD

from .utils import (
    collect_lora_pairs,
    collect_lora_pairs_named,
    collect_ucv_triples,
    f_lorsum,
    lorsum,
    solve_spd,
    solve_sylvester,
    spd_frac_power_inv,
    spd_inv_sqrt_higham,
    spdify,
    truncated_svd,
)
from ._step_timer import maybe_time
from .constructor_introspection import forwardable_constructor_parameters
from .optim_diagnostics import factor_diagnostics
from .lora_rite import LoRARite  # noqa: F401  (registered via optim_specs as "lora-rite")


# Init parameters that are construction inputs, not algorithmic state — the
# model itself, parameter collections, adapter selectors. Excluded from
# optimizer_config_dict because they don't distinguish algorithmic behavior
# across runs. Add a name here only if it's a constructor wiring input, not
# a hyperparameter.
_CONFIG_DICT_SKIP = frozenset({
    "self", "model", "targets", "pairs", "lora_pairs", "lora_modules",
    "params", "param_groups", "adapter_name",
})

# Aliases for params whose attribute is stored under a different name (e.g.
# `betas` tuple stored as separate `beta1, beta2` attrs). Each entry maps
# the __init__ param name to a callable extracting the value from `self`.
def _extract_lr(opt):
    """torch.optim.Optimizer stores lr inside param_groups, not as self.lr."""
    defaults = getattr(opt, "defaults", None)
    if defaults and "lr" in defaults:
        return defaults["lr"]
    groups = getattr(opt, "param_groups", None)
    if groups:
        return groups[0].get("lr")
    return getattr(opt, "lr", None)


def _extract_betas(opt):
    """Return the betas the optimizer actually stored and will execute."""
    beta1 = getattr(opt, "beta1", None)
    beta2 = getattr(opt, "beta2", None)
    attribute_betas = (
        (beta1, beta2) if beta1 is not None and beta2 is not None else None
    )
    groups = getattr(opt, "param_groups", None)
    group_betas = [tuple(group["betas"]) for group in (groups or ())
                   if "betas" in group]
    if group_betas and any(value != group_betas[0]
                           for value in group_betas[1:]):
        raise ValueError(
            f"{type(opt).__name__} has group-specific betas that cannot be "
            "represented by optimizer_config_dict"
        )
    if group_betas:
        if attribute_betas is not None and attribute_betas != group_betas[0]:
            raise ValueError(
                f"{type(opt).__name__} beta attributes disagree with its "
                "parameter groups"
            )
        return group_betas[0]
    if attribute_betas is not None:
        return attribute_betas
    defaults = getattr(opt, "defaults", None)
    if defaults and "betas" in defaults:
        return tuple(defaults["betas"])
    return (beta1, beta2)


_CONFIG_DICT_ALIASES = {
    "betas": _extract_betas,
    "lr": _extract_lr,
    # Stored as `self._higham_compute_dtype` (None or torch.float16) — invert
    # the conversion back to the "fp32"/"fp16" string the __init__ accepts.
    "higham_compute_dtype": lambda opt: (
        "fp16"
        if getattr(opt, "_higham_compute_dtype", None) is not None
        else "fp32"
    ),
    # third_party.imuon_muon.Muon takes `muon_params` / `adamw_params` — the two
    # PARAMETER LISTS it splits the model across, not hyperparameters. They are
    # not stored as attributes (and vendored code is not ours to change), and the
    # tensors themselves are neither json-safe nor meaningful provenance. Record
    # the split's SHAPE instead: how many tensors went to each side, which is the
    # part a later reader would actually want to check.
    # third_party.dimuon.Dimuon stores two torch.dtype kwargs; record them by name.
    "state_dtype": lambda opt: str(opt.state_dtype).removeprefix("torch."),
    "momentum_dtype": lambda opt: str(opt.momentum_dtype).removeprefix("torch."),
    "muon_params": lambda opt: _muon_group_size(opt, "muon"),
    "adamw_params": lambda opt: _muon_group_size(opt, "adamw"),
}


def _muon_group_size(opt, which: str) -> int | None:
    """Number of params Muon assigned to its `muon` or `adamw` side.

    Muon tags each param in ``self.state[p]["use_muon"]``
    (third_party/imuon_muon.py:216,219) — per-PARAM state, not a param_group
    key — so the split is recoverable without the optimizer having stored the
    constructor lists.
    """
    want = (which == "muon")
    state = getattr(opt, "state", None)
    if not state:
        return None
    n = 0
    for grp in getattr(opt, "param_groups", []):
        for p in grp.get("params", []):
            flag = state.get(p, {}).get("use_muon")
            if flag is None:
                continue
            if bool(flag) is want:
                n += 1
    return n


def _is_json_safe(v) -> bool:
    if v is None or isinstance(v, (bool, int, str)):
        return True
    if isinstance(v, float):
        return math.isfinite(v)
    if isinstance(v, (list, tuple)):
        return all(_is_json_safe(x) for x in v)
    return False


# ─── shared effective-config resolvers ────────────────────────────────────────
#
# `_polar_pipeline._polar_op` short-circuits across `polar_sigma_power` and
# `polar_method`. Two consumers need the resolved truth: the runtime dispatch
# inside `_polar_op` (which method to actually call) and the per-run cfg event
# `optimizer_effective` block (which method to record on disk). Both call the
# resolver below — single source of truth, no drift surface.
def resolve_effective_inner_polar(
    polar_sigma_power,
    polar_method,
    *,
    optimizer_class_name=None,
):
    """Resolve the canonical name of the polar operator for given kwargs.

    Returns one of:
      {"method": "svd_exact",     "label": "svd_exact"}
      {"method": "sigma_power",   "sigma_power": float,
                                  "label": "sigma_power(p=<float>)"}
      {"method": "ns_hybrid",     "label": "ns_hybrid"}
      {"method": "polar_express", "label": "polar_express"}
      {"method": "ns",            "label": "ns"}
      None  — no polar pipeline applies for this optimizer

    Precedence (highest first):
      polar_sigma_power == 0.0   → svd_exact
      polar_sigma_power != None  → sigma_power(p=…)
      polar_method ∈ {ns, ns_hybrid, polar_express} → that string
      optimizer_class_name implies a polar-product variant → "ns" (legacy
        fallback for cfgs missing polar_method; the runtime always sets it)
      otherwise → None
    """
    psp = polar_sigma_power
    if psp is not None and psp != "None":
        try:
            psp_f = float(psp)
        except (TypeError, ValueError):
            psp_f = None
        if psp_f is not None:
            if psp_f == 0.0:
                return {"method": "svd_exact", "label": "svd_exact"}
            return {
                "method": "sigma_power",
                "sigma_power": psp_f,
                "label": f"sigma_power(p={psp_f})",
            }
    if polar_method in {"ns", "ns_hybrid", "polar_express", "ssc"}:
        return {"method": polar_method, "label": polar_method}
    if optimizer_class_name:
        norm = optimizer_class_name.lower().replace("_", "").replace("-", "")
        if "polarproduct" in norm:
            return {"method": "ns", "label": "ns"}
    return None


def optimizer_effective_config(opt) -> dict:
    """Call `opt.effective_config()` if the method exists, else return {}.

    Module-level helper rather than a base-class method — `torch.optim.Optimizer`
    is third-party and we don't monkey-patch it. Project-owned subclasses that
    define short-circuit precedence (currently the AdamPolarProductLoRA family
    and the Gauge variants) implement `effective_config(self) -> dict`.
    """
    fn = getattr(opt, "effective_config", None)
    return fn() if callable(fn) else {}


def optimizer_config_dict(opt) -> dict:
    """Resolved-hyperparameter snapshot of ``opt`` via MRO introspection.

    Walks the same project-owned constructor chain used by the declarative
    factory; for each forwardable parameter not in ``_CONFIG_DICT_SKIP``, looks
    up the matching attribute on ``opt`` (with ``_CONFIG_DICT_ALIASES``
    overriding for split-storage cases). Returns a flat dict of JSON-safe
    values plus ``_optim_class`` for traceability.

    Convention enforcement: every optimizer in OPTIMIZER_CHOICES must store
    each non-skipped __init__ param as an attribute of the same name (or via
    an alias). The unit test in `tests/test_optimizer_config_dict.py` walks
    OPTIMIZER_CHOICES and fails if any param is unrecorded — that's how we
    keep this from going stale as new optimizers ship.
    """
    out = {
        "_optim_class": type(opt).__name__,
        # The shared constructor walker excludes lr because the declarative
        # factory passes it explicitly. Provenance still records the unscaled
        # base lr; defaults is authoritative for multi-group LoRA+.
        "lr": _extract_lr(opt),
    }
    for param in forwardable_constructor_parameters(type(opt)):
        name = param.name
        if name in _CONFIG_DICT_SKIP:
            continue
        if name in _CONFIG_DICT_ALIASES:
            value = _CONFIG_DICT_ALIASES[name](opt)
        elif hasattr(opt, name):
            value = getattr(opt, name)
        else:
            # Fallback for torch/HF optimizer wrappers (LoRAPlusAdamW, the HF
            # Adafactor wrapper, plain SGD) that store kwargs in param_groups
            # rather than as instance attrs. param_groups[0] holds the default
            # values for that group; defaults dict on the base Optimizer also
            # mirrors them.
            groups = getattr(opt, "param_groups", None)
            defaults = getattr(opt, "defaults", None)
            if groups and name in groups[0]:
                value = groups[0][name]
            elif defaults and name in defaults:
                value = defaults[name]
            else:
                raise ValueError(
                    f"{type(opt).__name__} does not expose constructor "
                    f"parameter {name!r}; store it as an attribute or add a "
                    "_CONFIG_DICT_ALIASES extractor"
                )
        if not _is_json_safe(value):
            raise TypeError(
                f"{type(opt).__name__} constructor parameter {name!r} has "
                f"non-JSON-safe value {value!r}"
            )
        out[name] = value
    return out


# σ_max primitives live in lora_playground.spectral now. These names are
# re-exported here as thin aliases so the hundreds of call sites below
# don't churn. See `docs/notes/sigma_max_estimation.md` for the design.
#
# IMPORTANT: keep `_sigma_max_chol_eigvalsh` pointing at `sigma_max_krylov_chol`
# even though the default eps changed (1e-12 → 1e-6) — call sites do not
# pass `eps` explicitly, so they pick up the new default. The old 1e-12 was
# below the bf16-accumulation noise floor and caused Cholesky failure on h100;
# the new default is principled (~1 decade above the noise floor).
from .spectral import (
    sigma_max_power_iter as _sigma_max_power_iter,
    sigma_max_power_iter_batched as _sigma_max_power_iter_batched,
    sigma_max_krylov_chol as _sigma_max_chol_eigvalsh,
    sigma_max_power_iter_nonsym as _sigma_max_power_iter_nonsym,
    sigma_max_warm_power_iter_unfactored as _sigma_max_warm_power_iter_unfactored,
    lambda_max_power_iter_psd_batched,
)


def _spd_inv_half(H, eps, method="eigh", higham_iters=10, eps_relative=False):
    """Dispatch (H + eps_eff·I)^{-1/2}: 'eigh' uses spd_frac_power_inv; 'higham'
    uses Newton-Schulz. When eps_relative=True, the effective damping is
    eps·λ_max(H) (σ_max-relative) instead of absolute eps."""
    if method == "eigh":
        eps_eff = eps
        if eps_relative:
            # Cheap λ_max via 3 power iters (matches the higham path's
            # internal estimate); inexpensive at r ≤ 256.
            n = H.shape[-1]
            v = torch.ones(n, dtype=H.dtype, device=H.device)
            v = v / v.norm().clamp(min=1e-30)
            for _ in range(3):
                v = H @ v
                nv = v.norm().clamp(min=1e-30)
                v = v / nv
            eps_eff = float(eps) * float(nv)
        return spd_frac_power_inv(H, gamma=0.5, eps=eps_eff)
    if method == "higham":
        return spd_inv_sqrt_higham(H, n_iters=higham_iters, eps=eps,
                                    eps_relative=eps_relative)
    raise ValueError(f"Unknown precond_method '{method}' (expected 'eigh' or 'higham').")


def _adamw_side_step(grad, m_raw, v_raw, beta1, beta2, eps, step, lr):
    """Side-channel AdamW step on raw `grad`. Mutates `m_raw`, `v_raw` in place
    and returns -lr * m̂/(√v̂+ε) — i.e. what plain AdamW would apply at this
    step given the same lr. Used by H1 diagnostics to compare against the
    geometrically-preconditioned step that the host optimizer applies.
    """
    g32 = grad.detach().to(dtype=torch.float32)
    m_raw.mul_(beta1).add_(g32, alpha=1.0 - beta1)
    v_raw.mul_(beta2).addcmul_(g32, g32, value=1.0 - beta2)
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    m_hat = m_raw / bc1
    v_hat = v_raw / bc2
    return -lr * m_hat / (v_hat.sqrt() + eps)


def _frob_cos(a, b):
    af = a.detach().to(torch.float32).flatten()
    bf = b.detach().to(torch.float32).flatten()
    na = float(af.norm())
    nb = float(bf.norm())
    if na < 1e-30 or nb < 1e-30:
        return float("nan")
    return float((af @ bf) / (na * nb))


def _spd_eig_extremes(M):
    # eigvalsh can fail (LinAlgError, code 257) on near-degenerate Gram matrices;
    # this is a side-channel diagnostic, so degrade to NaN instead of killing the
    # training run.
    try:
        ev = torch.linalg.eigvalsh(M.to(torch.float32))
    except torch._C._LinAlgError:
        return float("nan"), float("nan")
    return float(ev[0]), float(ev[-1])


def _gram_eig_extremes_from_factor(X):
    # λ(XᵀX) = σ(X)². Routing through svdvals(X) avoids forming the Gram
    # (which squares condition number) and is robust where eigvalsh(XᵀX)
    # fails on near-degenerate spectra.
    try:
        sv = torch.linalg.svdvals(X.to(torch.float32))
    except torch._C._LinAlgError:
        return float("nan"), float("nan")
    return float(sv[-1] ** 2), float(sv[0] ** 2)


def _svd_col_basis(X, rel_tol=1e-6):
    try:
        U, S, _ = torch.linalg.svd(X.to(torch.float32), full_matrices=False)
    except torch._C._LinAlgError:
        return None
    if S.numel() == 0:
        return U[:, :0]
    threshold = rel_tol * float(S[0])
    keep = S > threshold
    return U[:, keep]


def _finite_step_product_diagnostics(A_f, B_f, dA, dB, eps=1e-30):
    """Rank-r diagnostics for the finite LoRA product dB @ dA.

    All norms are computed from skinny factors and r x r cores; this avoids
    materializing a dense d_out x d_in update.
    """
    A_f = A_f.detach().to(torch.float32)
    B_f = B_f.detach().to(torch.float32)
    dA = dA.detach().to(torch.float32)
    dB = dB.detach().to(torch.float32)

    dA_gram = dA @ dA.T
    dB_gram = dB.T @ dB
    A_gram = A_f @ A_f.T
    B_gram = B_f.T @ B_f

    second_sq = torch.sum(dB_gram * dA_gram).clamp_min(0.0)
    second_norm = second_sq.sqrt()

    bdA_sq = torch.sum(B_gram * dA_gram).clamp_min(0.0)
    dBA_sq = torch.sum(dB_gram * A_gram).clamp_min(0.0)
    cross = torch.trace((B_f.T @ dB) @ (A_f @ dA.T))
    tangent_sq = (bdA_sq + dBA_sq + 2.0 * cross).clamp_min(0.0)
    tangent_norm = tangent_sq.sqrt()

    out = {
        "finite_step_norm": float(second_norm),
        "tangent_step_norm": float(tangent_norm),
        "finite_step_to_tangent": float(second_norm / (tangent_norm + eps)),
        # the two product branches of the linearized step: ||B dA||_F, ||dB A||_F and the
        # Frobenius cosine between B dA and dB A
        "branch_A_norm": float(bdA_sq.sqrt()),
        "branch_B_norm": float(dBA_sq.sqrt()),
        "branch_cos": float(cross / (bdA_sq.sqrt() * dBA_sq.sqrt() + eps)),
    }

    try:
        _, rB = torch.linalg.qr(dB, mode="reduced")
        _, rA = torch.linalg.qr(dA.T, mode="reduced")
        sv = torch.linalg.svdvals(rB @ rA.T)
        if sv.numel() == 0 or float(sv[0]) <= eps:
            out["finite_step_spectral_norm"] = 0.0
            out["finite_step_stable_rank"] = 0.0
        else:
            out["finite_step_spectral_norm"] = float(sv[0])
            out["finite_step_stable_rank"] = float((sv * sv).sum() / (sv[0] * sv[0] + eps))
    except torch._C._LinAlgError:
        out["finite_step_spectral_norm"] = float("nan")
        out["finite_step_stable_rank"] = float("nan")

    qB = _svd_col_basis(B_f)
    qA = _svd_col_basis(A_f.T)
    if qB is None or qA is None:
        out["finite_step_new_new_frac"] = float("nan")
    else:
        if qB.numel() == 0:
            dB_perp_gram = dB_gram
        else:
            proj_dB = qB.T @ dB
            dB_perp_gram = dB_gram - proj_dB.T @ proj_dB
        if qA.numel() == 0:
            dA_perp_gram = dA_gram
        else:
            proj_dA = dA @ qA
            dA_perp_gram = dA_gram - proj_dA @ proj_dA.T
        new_new_sq = torch.sum(dB_perp_gram * dA_perp_gram).clamp_min(0.0)
        new_new_frac = (new_new_sq / (second_sq + eps)).clamp(0.0, 1.0)
        out["finite_step_new_new_frac"] = float(new_new_frac)
    return out


def _skinny_product_fro_inner(X, Y, U, V):
    """Batched Frobenius inner product ``<X @ Y, U @ V>`` without dense products."""
    return ((X.transpose(-2, -1) @ U) * (Y @ V.transpose(-2, -1))).sum(
        dim=(-2, -1))


def _skinny_tangent_fro_inner(B, A, dA_x, dB_x, dA_y, dB_y):
    """``<B dA_x + dB_x A, B dA_y + dB_y A>`` from r x r cores."""
    return (
        _skinny_product_fro_inner(B, dA_x, B, dA_y)
        + _skinny_product_fro_inner(B, dA_x, dB_y, A)
        + _skinny_product_fro_inner(dB_x, A, B, dA_y)
        + _skinny_product_fro_inner(dB_x, A, dB_y, A)
    )


def _skinny_tangent_fro_norm(B, A, dA, dB):
    """Frobenius norm of the first-order product update, without forming it."""
    return _skinny_tangent_fro_inner(B, A, dA, dB, dA, dB).clamp_min(0.0).sqrt()


def _skinny_tangent_cosine(B, A, dA_x, dB_x, dA_y, dB_y, eps=1e-30):
    """Cosine between two first-order LoRA product updates."""
    inner = _skinny_tangent_fro_inner(B, A, dA_x, dB_x, dA_y, dB_y)
    nx = _skinny_tangent_fro_norm(B, A, dA_x, dB_x)
    ny = _skinny_tangent_fro_norm(B, A, dA_y, dB_y)
    return (inner / (nx * ny).clamp_min(eps)).clamp(-1.0, 1.0)


def _skinny_tangent_singular_values(B, A, dA, dB):
    """Exact nonzero spectrum of ``B dA + dB A`` from a rank-2r core.

    A full SVD is intentional here because the diagnostic needs the complete
    allocation, not only the top singular value. The dense product update is
    never materialized.
    """
    left = torch.cat((B, dB), dim=-1)
    right_t = torch.cat((dA, A), dim=-2)
    _, left_r = torch.linalg.qr(left, mode="reduced")
    _, right_r = torch.linalg.qr(right_t.transpose(-2, -1), mode="reduced")
    return torch.linalg.svdvals(left_r @ right_r.transpose(-2, -1))


def _factor_update_cosine(dA_x, dB_x, dA_y, dB_y, eps=1e-30):
    """Cosine in the direct-sum factor space ``(dA, dB)``."""
    inner = (dA_x * dA_y).sum(dim=(-2, -1)) + (dB_x * dB_y).sum(dim=(-2, -1))
    nx2 = (dA_x * dA_x).sum(dim=(-2, -1)) + (dB_x * dB_x).sum(dim=(-2, -1))
    ny2 = (dA_y * dA_y).sum(dim=(-2, -1)) + (dB_y * dB_y).sum(dim=(-2, -1))
    return (inner / (nx2 * ny2).clamp_min(eps).sqrt()).clamp(-1.0, 1.0)


def _effective_factor_step(A_pre, B_pre, dA, dB, A_dtype, B_dtype):
    """Replay the exact production cast/add and return FP32 endpoint deltas."""
    A_native = A_pre.to(dtype=A_dtype)
    B_native = B_pre.to(dtype=B_dtype)
    A_post = A_native.clone()
    B_post = B_native.clone()
    # Mirror _cw_apply_grouped exactly: cast the update first, then perform the
    # in-place add in parameter dtype.  Subtract FP32 endpoints only afterward.
    A_post.add_(dA.to(dtype=A_dtype))
    B_post.add_(dB.to(dtype=B_dtype))
    return A_post.float() - A_native.float(), B_post.float() - B_native.float()


def _effective_step_shadow_stats(
        A_pre, B_pre, directions, A_dtype, B_dtype,
        heldout_gA=None, heldout_gB=None, eps=1e-30):
    """Compare ideal FP32 shadow steps with parameter-dtype effective steps."""
    stats = {}
    effective_directions = {}
    n_A = A_pre.shape[-2] * A_pre.shape[-1]
    n_B = B_pre.shape[-2] * B_pre.shape[-1]
    for label, (dA, dB) in directions.items():
        dA_eff, dB_eff = _effective_factor_step(
            A_pre, B_pre, dA, dB, A_dtype, B_dtype)
        effective_directions[label] = (dA_eff, dB_eff)
        changed_A = (dA_eff != 0).sum(dim=(-2, -1))
        changed_B = (dB_eff != 0).sum(dim=(-2, -1))
        ideal_factor_norm = (
            dA.square().sum(dim=(-2, -1))
            + dB.square().sum(dim=(-2, -1))
        ).clamp_min(0.0).sqrt()
        effective_factor_norm = (
            dA_eff.square().sum(dim=(-2, -1))
            + dB_eff.square().sum(dim=(-2, -1))
        ).clamp_min(0.0).sqrt()
        ideal_tangent_norm = _skinny_tangent_fro_norm(B_pre, A_pre, dA, dB)
        effective_tangent_norm = _skinny_tangent_fro_norm(
            B_pre, A_pre, dA_eff, dB_eff)
        stats.update({
            f"shadow_effective_changed_frac_A_{label}": changed_A.float() / n_A,
            f"shadow_effective_changed_frac_B_{label}": changed_B.float() / n_B,
            f"shadow_effective_changed_frac_factor_{label}": (
                (changed_A + changed_B).float() / (n_A + n_B)),
            f"shadow_effective_factor_cos_{label}": _factor_update_cosine(
                dA_eff, dB_eff, dA, dB, eps=eps),
            f"shadow_effective_factor_norm_ratio_{label}": (
                effective_factor_norm / ideal_factor_norm.clamp_min(eps)),
            f"shadow_effective_tangent_cos_{label}": _skinny_tangent_cosine(
                B_pre, A_pre, dA_eff, dB_eff, dA, dB, eps=eps),
            f"shadow_effective_tangent_norm_ratio_{label}": (
                effective_tangent_norm / ideal_tangent_norm.clamp_min(eps)),
        })
        if heldout_gA is not None and heldout_gB is not None:
            stats[f"shadow_heldout_predicted_loss_change_effective_{label}"] = (
                (heldout_gA * dA_eff).sum(dim=(-2, -1))
                + (heldout_gB * dB_eff).sum(dim=(-2, -1))
            )
    return stats, effective_directions


def _latent_mode_shadow_stats(A, B, gA, gB, directions,
                              heldout_gA=None, heldout_gB=None, eps=1e-30):
    """Decompose gradient demand and candidate updates in factor singular modes.

    The weak modes are the bottom half of the current singular spectrum of
    each factor.  The decomposition is exact in factor space: ``U_A.T @ X``
    for A-shaped tensors and ``X @ V_B`` for B-shaped tensors preserve both
    Frobenius energy and inner products.
    """
    eig_A, U_A = torch.linalg.eigh(A @ A.transpose(-2, -1))
    eig_B, V_B = torch.linalg.eigh(B.transpose(-2, -1) @ B)
    n_weak = max(1, A.shape[-2] // 2)

    def _A_modes(X):
        return U_A.transpose(-2, -1) @ X

    def _B_modes(X):
        return X @ V_B

    def _weak_fraction(X, *, side):
        modes = _A_modes(X) if side == "A" else _B_modes(X)
        weak = (modes[:, :n_weak] if side == "A"
                else modes[..., :n_weak])
        return weak.square().sum(dim=(-2, -1)) / modes.square().sum(
            dim=(-2, -1)).clamp_min(eps)

    stats = {
        "shadow_factor_energy_weak_frac_A": (
            eig_A[:, :n_weak].sum(dim=-1) / eig_A.sum(dim=-1).clamp_min(eps)),
        "shadow_factor_energy_weak_frac_B": (
            eig_B[:, :n_weak].sum(dim=-1) / eig_B.sum(dim=-1).clamp_min(eps)),
        "shadow_train_grad_weak_frac_A": _weak_fraction(gA, side="A"),
        "shadow_train_grad_weak_frac_B": _weak_fraction(gB, side="B"),
    }
    if heldout_gA is not None and heldout_gB is not None:
        stats.update({
            "shadow_heldout_grad_weak_frac_A": _weak_fraction(
                heldout_gA, side="A"),
            "shadow_heldout_grad_weak_frac_B": _weak_fraction(
                heldout_gB, side="B"),
        })
        heldout_A = _A_modes(heldout_gA)
        heldout_B = _B_modes(heldout_gB)

    for label, (dA, dB) in directions.items():
        stats[f"shadow_update_weak_frac_A_{label}"] = _weak_fraction(
            dA, side="A")
        stats[f"shadow_update_weak_frac_B_{label}"] = _weak_fraction(
            dB, side="B")
        if heldout_gA is not None and heldout_gB is not None:
            update_A = _A_modes(dA)
            update_B = _B_modes(dB)
            weak = (
                (heldout_A[:, :n_weak] * update_A[:, :n_weak]).sum(
                    dim=(-2, -1))
                + (heldout_B[..., :n_weak] * update_B[..., :n_weak]).sum(
                    dim=(-2, -1))
            )
            total = ((heldout_A * update_A).sum(dim=(-2, -1))
                     + (heldout_B * update_B).sum(dim=(-2, -1)))
            stats[f"shadow_heldout_predicted_loss_change_weak_{label}"] = weak
            stats[f"shadow_heldout_predicted_loss_change_strong_{label}"] = (
                total - weak)
    return stats


def _small_slot_microbatch_moments(gA_micro, gB_micro, Q_inv, P_inv,
                                   eps=1e-30):
    """Direct equal-microbatch P_A/Q_B moments for a read-only shadow.

    ``gA_micro`` has shape ``(G, N, r, d_in)`` and ``gB_micro`` has shape
    ``(G, N, d_out, r)``.  The production accumulation convention gives every
    one of the G microbatch slots weight 1/G; skipped zero-token slots are
    represented by zero gradients rather than removed.  Q/P are held fixed at
    their stored lagged values, isolating only the two small-side targets.
    """
    if gA_micro.ndim != 4 or gB_micro.ndim != 4:
        raise ValueError("microbatch factor gradients must have four dimensions")
    if gA_micro.shape[:2] != gB_micro.shape[:2]:
        raise ValueError("A/B microbatch gradient axes do not match")
    if gA_micro.shape[0] < 1:
        raise ValueError("at least one microbatch gradient is required")

    mean_A = gA_micro.mean(dim=0)
    mean_B = gB_micro.mean(dim=0)
    centered_A = gA_micro - mean_A.unsqueeze(0)
    centered_B = gB_micro - mean_B.unsqueeze(0)
    d_in = gA_micro.shape[-1]
    d_out = gB_micro.shape[-2]

    def _PA(moment_grads):
        return (
            (moment_grads * Q_inv.unsqueeze(0).unsqueeze(2))
            @ moment_grads.transpose(-2, -1)
        ).mean(dim=0) / d_in

    def _QB(moment_grads):
        return (
            moment_grads.transpose(-2, -1)
            @ (moment_grads * P_inv.unsqueeze(0).unsqueeze(-1))
        ).mean(dim=0) / d_out

    PA_uncentered = _PA(gA_micro)
    QB_uncentered = _QB(gB_micro)
    PA_centered = _PA(centered_A)
    QB_centered = _QB(centered_B)
    PA_mean_outer = (
        (mean_A * Q_inv.unsqueeze(1)) @ mean_A.transpose(-2, -1)
    ) / d_in
    QB_mean_outer = (
        mean_B.transpose(-2, -1) @ (mean_B * P_inv.unsqueeze(-1))
    ) / d_out

    def _identity_stats(uncentered, centered, mean_outer):
        residual = uncentered - centered - mean_outer
        residual_abs = residual.flatten(1).norm(dim=1)
        residual_rel = (
            residual_abs / uncentered.flatten(1).norm(dim=1).clamp_min(eps)
        )
        trace_share = (
            mean_outer.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            / uncentered.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps)
        )
        return residual_abs, residual_rel, trace_share

    PA_abs, PA_rel, PA_share = _identity_stats(
        PA_uncentered, PA_centered, PA_mean_outer)
    QB_abs, QB_rel, QB_share = _identity_stats(
        QB_uncentered, QB_centered, QB_mean_outer)
    return {
        "mean_A": mean_A,
        "mean_B": mean_B,
        "P_A_uncentered": PA_uncentered,
        "P_A_centered": PA_centered,
        "P_A_mean_outer": PA_mean_outer,
        "Q_B_uncentered": QB_uncentered,
        "Q_B_centered": QB_centered,
        "Q_B_mean_outer": QB_mean_outer,
        "small_slot_P_A_moment_identity_abs_residual": PA_abs,
        "small_slot_P_A_moment_identity_rel_residual": PA_rel,
        "small_slot_P_A_mean_outer_trace_share": PA_share,
        "small_slot_Q_B_moment_identity_abs_residual": QB_abs,
        "small_slot_Q_B_moment_identity_rel_residual": QB_rel,
        "small_slot_Q_B_mean_outer_trace_share": QB_share,
    }


def _skinny_quadratic_stats(dA, dB, n_iters=16, eps=1e-30):
    """Frobenius norm, sigma estimate and stable rank of ``dB @ dA``.

    This is the same target as ``finite_step_stable_rank`` above.  The explicit
    ``d_out x d_in`` product is never materialized.
    """
    from .spectral import lambda_max_power_iter_psd_batched

    # QR reduces the product to an r x r core with the same nonzero singular
    # values.  The shared PSD estimator uses a bundle of deterministic starts;
    # unlike the single-start factored PI, it cannot fail merely because
    # dB @ dA annihilates an all-ones start.  No d_out x d_in matrix or full
    # SVD/eigh is formed.
    _, rB = torch.linalg.qr(dB, mode="reduced")
    _, rA = torch.linalg.qr(dA.transpose(-2, -1), mode="reduced")
    core = rB @ rA.transpose(-2, -1)
    fro_sq = core.square().sum(dim=(-2, -1)).clamp_min(0.0)
    sigma_sq, _ = lambda_max_power_iter_psd_batched(
        core.transpose(-2, -1) @ core, n_iters=n_iters, eps=eps)
    sigma = sigma_sq.clamp_min(0.0).sqrt()
    sigma = torch.where(fro_sq <= eps, torch.zeros_like(sigma), sigma)
    rank_bound = min(core.shape[-2], core.shape[-1])
    stable_rank_raw = fro_sq / sigma_sq.clamp_min(eps)
    rank_bound_hit = stable_rank_raw > float(rank_bound) * (1.0 + 1e-5)
    stable_rank = stable_rank_raw.clamp(max=float(rank_bound))
    return fro_sq.sqrt(), sigma, stable_rank, rank_bound_hit


def _chord_update_opnorm_power_iter(A_f, B_f, dA, dB, n_iters=8):
    """Estimate ‖(B+dB)(A+dA) - BA‖₂ without materializing the dense update.

    The chord update is represented as a single skinny product

        ΔW = [B+dB, -B] @ [A+dA; A],

    then estimated by plain power iteration on that product structure. This
    intentionally avoids QR, Cholesky, eig/SVD, and the dense d_out × d_in
    chord matrix; each iteration is only low-rank matvecs through the factors.
    """
    A_f = A_f.detach().to(torch.float32)
    B_f = B_f.detach().to(torch.float32)
    dA = dA.detach().to(torch.float32)
    dB = dB.detach().to(torch.float32)
    left = torch.cat((B_f + dB, -B_f), dim=-1)
    right = torch.cat((A_f + dA, A_f), dim=-2)
    sigma, _ = _sigma_max_warm_power_iter_unfactored(
        left, right, n_iters=n_iters,
    )
    return sigma


def _is_main_process() -> bool:
    """Return True on rank 0 (single-process always). Used to gate the
    JSONL emissions in this module so they don't duplicate under DDP."""
    try:
        from .distributed import is_main
        return is_main()
    except Exception:
        return True


def _emit_non_finite_chain(step_count, intermediates, pair_names_in_group,
                           group_global_indices):
    """Emit a single `non_finite_intermediate` event at the end of a step if
    ANY intermediate in the optimizer's computation chain went non-finite.
    For each affected intermediate, lists which pair indices (global) carry
    the non-finite values. First emission per run pinpoints where in the
    chain the NaN was born.

    `intermediates` is a dict {name: tensor_or_scalar_or_None}. Tensors are
    expected to be either:
      - shape (N, ...): batched per pair in the group; we reduce all-but-
        the-first dim with isfinite.all and report pair-local indices.
      - shape (N,): per-pair scalar.
      - shape (): scalar (group-wide).
    """
    if not _is_main_process():
        return None
    pair_local_bad = {}    # {name: [local_idx, ...]}
    scalar_bad = {}         # {name: True} for group-wide scalars
    for name, t in intermediates.items():
        if t is None:
            continue
        if not isinstance(t, torch.Tensor):
            t = torch.as_tensor(t)
        if t.numel() == 0:
            continue
        finite = torch.isfinite(t)
        if t.dim() == 0:
            if not bool(finite):
                scalar_bad[name] = True
        elif t.dim() == 1:
            mask = ~finite
            if mask.any():
                pair_local_bad[name] = mask.nonzero(as_tuple=True)[0].tolist()
        else:
            mask = (~finite).flatten(1).any(dim=1)
            if mask.any():
                pair_local_bad[name] = mask.nonzero(as_tuple=True)[0].tolist()
    if not pair_local_bad and not scalar_bad:
        return None
    # Translate per-intermediate local indices → global pair info.
    where = {}
    for name, local_idxs in pair_local_bad.items():
        where[name] = [
            {"local": int(li),
             "global": int(group_global_indices[li]),
             "pair_name": pair_names_in_group[li]
                 if li < len(pair_names_in_group) else f"pair_{li}"}
            for li in local_idxs
        ]
    for name in scalar_bad:
        where[name] = "group_scalar"
    payload = {
        "event": "non_finite_intermediate",
        "step": int(step_count),
        "where": where,
    }
    print(json.dumps(payload, sort_keys=True, default=float), flush=True)
    return where


def _emit_sigma_guard_event(step_count, *, site, side, n, guard_info,
                            pair_names_in_group, group_global_indices):
    """Emit when a σmax safety guard activates in a debug run.

    The event is causal instrumentation: it distinguishes "the guarded helper
    ran" from "the guard actually changed a dangerous denominator." It is only
    called from debug-gated paths because the `.any().item()` checks synchronize.
    """
    if not _is_main_process() or not guard_info:
        return None
    hit_mask = guard_info.get("guard_hit")
    if hit_mask is None:
        return None
    hit_mask = hit_mask.detach()
    if not bool(hit_mask.any().item()):
        return None

    def _count(name):
        t = guard_info.get(name)
        return int(t.detach().sum().item()) if isinstance(t, torch.Tensor) else 0

    local_idxs = hit_mask.nonzero(as_tuple=True)[0].tolist()
    where = [
        {"local": int(li),
         "global": int(group_global_indices[li]),
         "pair_name": pair_names_in_group[li]
             if li < len(pair_names_in_group) else f"pair_{li}"}
        for li in local_idxs
    ]
    raw = guard_info.get("sigma_raw")
    floor = guard_info.get("sigma_floor")
    payload = {
        "event": "sigma_max_guard_hit",
        "step": int(step_count),
        "site": str(site),
        "side": str(side),
        "n": int(n) if n is not None else -1,
        "n_pairs": int(hit_mask.numel()),
        "n_hit": int(hit_mask.sum().item()),
        "ones_fallback_count": _count("ones_fallback"),
        "warm_start_fallback_count": _count("warm_start_fallback"),
        "iter_fallback_count": _count("iter_fallback"),
        "floor_count": _count("floor"),
        "where": where,
    }
    if isinstance(raw, torch.Tensor) and isinstance(floor, torch.Tensor):
        raw_hit = raw.detach()[hit_mask]
        floor_hit = floor.detach()[hit_mask]
        payload.update({
            "sigma_raw_min": float(raw_hit.min().item()),
            "sigma_raw_max": float(raw_hit.max().item()),
            "sigma_floor_min": float(floor_hit.min().item()),
            "sigma_floor_max": float(floor_hit.max().item()),
            "floor_over_raw_max": float(
                (floor_hit / raw_hit.clamp_min(1e-30)).max().item()
            ),
        })
    print(json.dumps(payload, sort_keys=True, default=float), flush=True)
    return payload


def _emit_non_finite_event(step_count, pair_index, pair_name,
                           where, last_diag):
    """Emit one JSONL `non_finite_detected` event identifying a LoRA pair
    that has non-finite entries in one of its tensors at the *start* of an
    optimizer step. `where` is a dict `{tensor_name: bool}` indicating
    which tensors went bad (A/B/grad_A/grad_B). `last_diag` is the
    previous step's per-pair diagnostic record (or None). Always emitted
    on rank 0 — this is a fault signal, not a probe."""
    if not _is_main_process():
        return
    payload = {
        "event": "non_finite_detected",
        "step": int(step_count),
        "pair_index": int(pair_index),
        "pair_name": pair_name,
        "where": where,
        "prev_diag": last_diag,
    }
    print(json.dumps(payload, sort_keys=True, default=float), flush=True)


def _tensor_absmax_by_pair(t):
    if t is None:
        return None
    if not isinstance(t, torch.Tensor) or t.numel() == 0:
        return None
    return t.detach().abs().flatten(1).amax(dim=1)


def _tensor_norm_by_pair(t):
    if t is None:
        return None
    if not isinstance(t, torch.Tensor) or t.numel() == 0:
        return None
    return t.detach().flatten(1).norm(dim=1)


def _tensor_finite_by_pair(t):
    if t is None:
        return None
    if not isinstance(t, torch.Tensor) or t.numel() == 0:
        return None
    return torch.isfinite(t.detach()).flatten(1).all(dim=1)


def _json_list_from_tensor(t):
    if t is None:
        return None
    if not isinstance(t, torch.Tensor):
        return t
    t_cpu = t.detach().cpu()
    if t_cpu.dtype == torch.bool:
        return [bool(x) for x in t_cpu.reshape(-1).tolist()]
    return [float(x) for x in t_cpu.reshape(-1).tolist()]


def _emit_optimizer_pair_stats(step_count, group_id, group_global_indices,
                               pair_names_in_group, stats):
    """Emit per-pair scalar debug telemetry for one shape group."""
    if not _is_main_process():
        return
    payload = {
        "event": "optimizer_pair_stats",
        "step": int(step_count),
        "group_id": int(group_id),
        "pair_indices": [int(i) for i in group_global_indices],
        "pair_names": list(pair_names_in_group),
        "stats": {
            k: _json_list_from_tensor(v)
            for k, v in stats.items()
            if v is not None
        },
    }
    print(json.dumps(payload, sort_keys=True, default=float), flush=True)


# Per-pair norms that are also reported as a root-sum-square over pairs (``<key>_rss``):
# the Frobenius norm of the concatenation of all adapted layers, e.g. the global merged
# step sqrt(Σ_ℓ ||B_ℓ dA_ℓ + dB_ℓ A_ℓ||_F²) from ``product_tangent_over_lr``.
_RSS_DIAG_KEYS = frozenset({"product_tangent_over_lr", "tangent_step_norm", "ba_fro"})


# Per-pair fields written as full per-layer arrays (event ``optim_pairs``) every
# ``_PAIR_DUMP_EVERY`` steps, so cross-field per-layer quantities can be formed offline
# without the median-pairing problem of the aggregate event.
_PAIR_DUMP_EVERY = 500
_PAIR_DUMP_KEYS = ("branch_A_over_lr", "branch_B_over_lr", "branch_cos", "product_tangent_over_lr",
                   "sigma_min_A", "sigma_min_B", "sigma_max_A", "sigma_max_B",
                   "ba_sigma_min", "ba_sigma_max", "ba_fro", "cw_rho", "cw_sigma_A", "cw_sigma_B",
                   "norm_A", "norm_B", "stable_rank_A", "stable_rank_B")


def _emit_optim_diagnostics(step_count, per_pair_records, event="optim_step", metadata=None):
    """Aggregate per-pair diagnostic records and emit one JSONL `optim_step` event.

    Each record is a flat dict of float-valued stats; we report median/min/max
    across pairs to keep log size bounded, plus a root-sum-square for the
    norms in ``_RSS_DIAG_KEYS``.
    """
    if not per_pair_records:
        return
    keys = list(per_pair_records[0].keys())
    payload = {"event": str(event), "step": int(step_count), "n_pairs": len(per_pair_records)}
    if metadata:
        payload.update(metadata)
    for k in keys:
        vals = [r[k] for r in per_pair_records if r[k] == r[k]]  # drop NaN
        if not vals:
            payload[k + "_median"] = float("nan")
            continue
        payload[k + "_median"] = statistics.median(vals)
        payload[k + "_min"] = min(vals)
        payload[k + "_max"] = max(vals)
        if k in _RSS_DIAG_KEYS:
            payload[k + "_rss"] = math.sqrt(sum(v * v for v in vals))
    if _is_main_process():
        print(json.dumps(payload, sort_keys=True), flush=True)
        if event == "optim_step" and int(step_count) % _PAIR_DUMP_EVERY == 0 and _is_main_process():
            pairs = {k: [r.get(k, float("nan")) for r in per_pair_records]
                     for k in _PAIR_DUMP_KEYS if k in per_pair_records[0]}
            print(json.dumps({"event": "optim_pairs", "step": int(step_count), **pairs}), flush=True)


def _emit_batched_optim_diagnostics(
        step_count, stat_batches, event, metadata=None, sum_keys=()):
    """Aggregate batched device tensors with one host synchronization.

    Heavy diagnostics can carry tens of fields over 100+ LoRA pairs. Calling
    ``float(cuda_tensor)`` per field and pair serializes the GPU thousands of
    times, so concatenate all shape groups and copy one field-by-pair matrix.
    """
    if not stat_batches:
        return
    keys = list(stat_batches[0].keys())
    if any(set(batch) != set(keys) for batch in stat_batches):
        raise ValueError("diagnostic shape groups emitted different field sets")
    matrix = torch.cat(
        [torch.stack([batch[key].reshape(-1) for key in keys], dim=0)
         for batch in stat_batches],
        dim=1,
    ).detach().to(torch.float32).cpu()
    payload = {
        "event": str(event),
        "step": int(step_count),
        "n_pairs": int(matrix.shape[1]),
    }
    if metadata:
        payload.update(metadata)
    for row, key in enumerate(keys):
        vals = [float(v) for v in matrix[row].tolist() if v == v]
        if not vals:
            payload[key + "_median"] = float("nan")
            continue
        payload[key + "_median"] = statistics.median(vals)
        payload[key + "_min"] = min(vals)
        payload[key + "_max"] = max(vals)
        if key in sum_keys:
            payload[key + "_sum"] = sum(vals)
    if _is_main_process():
        print(json.dumps(payload, sort_keys=True), flush=True)

# What fills CurvatureWhitenLoRA's two r x r slots (C_B, C_A). See the `precond`
# block in CurvatureWhitenLoRA.__init__ for the equations; the four branches share
# one (P, Q), one set of p/q updates, and one magnitude rule, and differ only here.
PRECOND_CHOICES = {"product", "one-sided", "factorwise", "factorwise-diag"}
# "factorwise-diag" is "factorwise" with the two r x r slots held DIAGONAL: the
# same EMA of the factor's own whitened gradients, but only its diagonal is
# accumulated and inverted. It is the third point on the slot-structure axis --
# full r x r (factorwise), diagonal (this), identity (one-sided) -- and strictly
# cheaper than factorwise at both ends: the accumulation is a row-wise sum of
# squares, O(r d), rather than an r x r outer product, O(r^2 d); and the inverse
# square root is an elementwise rsqrt rather than a Gram Newton-Schulz.

# Raw-EMA init for the FREE r x r Kronecker factors P_A, Q_B that `precond
# ="factorwise"` fits (the `L_A`/`R_B` pair_state buffers on that branch only).
# The analogue of the paper's p = q = ε·1 (`app:init`): small enough that the
# lambda_max normalization at consume maps it to exactly the identity metric on
# step 1 with no statistical prior. Deliberately NOT `cw_metric_init`, which
# selects the diagonal p, q init and admits values that are wrong for a free
# matrix factor -- see the allocation site in CurvatureWhitenLoRA.__init__.
RR_FREE_INIT_EPS = 1e-12

# How accurately the matrix sign is applied to the whitened momenta
#   Z_A = C_B^-1/2 Mhat_A Q^-1/2   (wide: r x d_in)
#   Z_B = P^-1/2 Mhat_B C_A^-1/2   (tall: d_out x r)
# ORTHOGONAL to `PRECOND_CHOICES`: that one picks the curvature structure, this
# one picks how much spectral mixing happens inside the LMO direction.
#   full  msign(Z_A) = (Z_A Z_A^T)^-1/2 Z_A          — the r x r inverse sqrt
#   diag  approximate that Gram by its diagonal, so
#         U_A = Diag(diag(Z_A Z_A^T))^-1/2 Z_A = rownorm(Z_A)
#         U_B = Z_B Diag(diag(Z_B^T Z_B))^-1/2      = colnorm(Z_B)
# `diag` is the RACS-style simplification: a rowwise sum of squares, an rsqrt and
# a multiply, with no r x r matmul or inverse square root anywhere. Combined with
# precond="one-sided" the whole direction is O(rd) rather than O(r^2 d).
MSIGN_CHOICES = {"full", "diag"}

# Algorithm 1 line 436's epsilon: dX = -rho * D / max(||D||_2, eps). Fixed by the
# manuscript at 1e-12 (main.tex:684, app:init) and not tunable, so it is a module
# constant like _POLAR_EXPRESS_SAFETY rather than a constructor knob. Distinct
# from CurvatureWhitenLoRA.eps (1e-8), which is the SOAP Adam denominator,
# _direction_op's relative floor and cw_solved_rho's quadratic clamp. Also
# distinct from spectral.py's `sigma_floor`, a data-dependent degenerate-vector
# guard that shares only the name.
_ALG1_MAGNITUDE_FLOOR = 1e-12

OPTIMIZER_CHOICES = {
    "adamw",
    "adafactor",
    "lin-lora",
    "scaled-lora",
    "adam-scaled-lora",
    "adam-lin-lora",
    "adam-lin-core-lora",
    "curvature-whiten-lora",
    "curvature-whiten-polar-lora",
    "kl-shampoo-lora",
    "kl-shampoo-polar-lora",
    "kl-diag-lora",
    "kl-diag-polar-lora",
    "kl-rotdiag-polar-lora",
    "kl-lowrank-polar-lora",
    "kl-diag-polar-flatout-lora",
    "kl-diag-flatout-lora",
    "diag-shampoo-lora",
    "diag-shampoo-polar-lora",
    "adam-scaled-lora-post",
    "adam-lin-lora-post",
    "adam-scaled-lora-matrix",
    "adam-lin-lora-matrix",
    "polar-product-lora",
    "adam-polar-product-lora",
    "adam-polar-product-lora-coupled",
    "adam-polar-product-lora-coupled-endrms",
    "adam-polar-product-lora-coupled-exact-chord",
    "adam-polar-product-lora-coupled-spectral-chord",
    "adam-polar-product-lora-coupled-spectral-chord-tight",
    "adam-polar-product-lora-coupled-spectral-chord-tight-clean",
    "adam-polar-product-lora-coupled-spectral-chord-tight-clean-full-fw",
    "adam-polar-product-lora-coupled-spectral-chord-tight-no-rho",
    "adam-polar-product-lora-coupled-spectral-chord-tight-exact",
    "adam-polar-product-lora-coupled-spectral-chord-tight-no-whitening",
    "adam-polar-product-lora-coupled-spectral-chord-direction",
    "adam-soap-polar-product-lora",
    "adafactor-polar-product-lora",
    "sign-momentum-polar-product-lora",
    "adam-clip-product-lora",
    "adam-clip-product-lora-coupled",
    "adam-clip-product-lora-coupled-endrms",
    "adam-polar-product-lora-gauge",
    "adam-polar-product-lora-gauge-coupled",
    "adam-polar-product-lora-clip-gauge",
    "adam-polar-product-lora-clip-gauge-coupled",
    "polar-coupled-core-lora",
    "polar-coupled-core-imbalance-scalar-lora",
    "polar-coupled-core-imbalance-lora",
    "polar-coupled-core-imbalance-restore-lora",
    "polar-coupled-core-balanced-scalar-lora",
    "polar-coupled-core-state-rebalanced-lora",
    "polar-coupled-core-sign-lora",
    "polar-coupled-core-sign-rebalanced-lora",
    "polar-coupled-core-factor-adam-lora",
    "polar-coupled-core-factor-adam-rebalanced-lora",
    "muon-coupled-core-lora",
    "muon-coupled-core-imbalance-scalar-lora",
    "muon-coupled-core-imbalance-lora",
    "muon-coupled-core-balanced-scalar-lora",
    "muon-coupled-core-state-rebalanced-lora",
    "muon-coupled-core-sign-lora",
    "muon-coupled-core-sign-rebalanced-lora",
    "adamuon-polar-product-lora",
    "adamuon-lora",
    "muon-lora",
    "dimuon-lora",  # Dimuon VENDORED & run verbatim (third_party/dimuon.py; github.com/catid/dimuon, anpaure/dimuon)
    "dimuon-split-lora",  # DiMuon + merged-step schedule (cw_step_schedule) + A/B split (dms_split, dms_w); dimuon_split.py
    "dimuon-rwhite-lora",  # DiMuon d side + r-side whitener C_B=BᵀPB / C_A=AQAᵀ at power 1/2 in+out msign (dimuon_rwhite.py)
    "dimuon-fhm-lora",  # DiMuon d side + r-side whitener from stored momentum F_A = M_A diag(q)^-1 M_Aᵀ, q = online KL diag (dimuon_rwhite.py fhm_kl; offline rs_fhm_h)
    "dimuon-fhm-dm-lora",  # as dimuon-fhm-lora with q, p = DiMuon momentum energies (dimuon_rwhite.py fhm_dm)
    "dimuon-dside-lora",  # DiMuon ablation: r-side diagonal conditioner = identity (dimuon_dside.py)
    "dimuon-white-lora",  # DiMuon + partner-Gram whitening, balanced merged terms; lr = merged Frobenius tau (dimuon_white.py)
    "imuon-lora",   # authors' iMuon reference VENDORED & run verbatim (third_party/imuon_muon.py) — not our reimpl
    "lora-rite",    # faithful PORT of authors' official LoRA-RITE impl, algorithm unchanged (lora_rite.py)
    "product-muon-lora",
    "adam-muon-lora",
    "adam-product-muon-lora",
    "muon-adam-lora",
    "diag-scaled-lora",
    "kron-grad-lora",
    "psi-lora",
    "galore-adamw",
    "sgd",
    "sgd-m",
    "svd-step-adamw",
    "svd-cumulative-adamw",
    "adam-ucv-core-lora",
}

class ScaledLoRA(Optimizer):
    """
    ScaledLoRA: Preconditioned gradient descent for LoRA (A, B) tensors.

    Applies gradient descent with preconditioning matrices derived from the current
    LoRA factors. The update is:
        ΔA = -lr * S_B^{-1} ∇_A
        ΔB = -lr * ∇_B S_A^{-1}
    where S_A = A A^T + δ I and S_B = B^T B + δ I.
    """
    def __init__(self, model, lr=2e-4, delta=1e-6, adapter_name=None):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta

    @torch.no_grad()
    def step(self, closure=None):
        """
        ScaledLoRA update step.

        For each pair:
            A ∈ ℝ^{r×d_in}, B ∈ ℝ^{d_out×r}
        Gradients:
            ∇_A ∈ ℝ^{r×d_in}, ∇_B ∈ ℝ^{d_out×r}

        Computes preconditioned updates using S_A and S_B.
        Everything is cast to float32 for numerical stability.
        """
        if closure is not None:
            with torch.enable_grad():
                closure()

        lr = self.param_groups[0]["lr"]

        for A, B in self.pairs:  # A ∈ ℝ^{r×d_in}, B ∈ ℝ^{d_out×r}
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for ScaledLoRA update.")

            gA = A.grad          # ∇_A ∈ ℝ^{r×d_in}
            gB = B.grad          # ∇_B ∈ ℝ^{d_out×r}

            # Compute preconditioning matrices: S_A = A A^T + δ I, S_B = B^T B + δ I
            SB = spdify(B.T @ B, self.delta)       # S_B ∈ ℝ^{r×r}
            SA = spdify(A @ A.T, self.delta)       # S_A ∈ ℝ^{r×r}

            # Preconditioned gradient updates: ΔB = -lr * ∇_B S_A^{-1}
            dB = -lr * solve_spd(SA, gB.T).T       # ΔB ∈ ℝ^{d_out×r}

            # ΔA = -lr * S_B^{-1} ∇_A
            dA = -lr * solve_spd(SB, gA)           # ΔA ∈ ℝ^{r×d_in}

            # Apply the update, cast back to parameter dtype/device
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.add_(dA.to(dtype=A.dtype, device=A.device))
            A.grad.zero_()
            B.grad.zero_()

class LinLoRA(Optimizer):
    """
    LinLoRA: Linearized least-squares update for LoRA (A, B) tensors.

    Linearizes the LoRA product BA around the current factors to compute a
    coupled update for both matrices. Solves for a correction matrix K ∈ ℝ^{r×r}
    via the Sylvester equation:
        S_B K + K S_A = -lr * (∇_A A^T),
    where S_A = A A^T + δ I and S_B = B^T B + δ I. Then applies:
        ΔA = -S_B^{-1} (lr * ∇_A + K A)
        ΔB = -(lr * ∇_B + B K) S_A^{-1}
    """
    def __init__(self, model, lr=2e-4, delta=1e-6, adapter_name=None):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta

    @torch.no_grad()
    def step(self, closure=None):
        """
        LinLoRA update step via Sylvester equation.

        For each pair:
            A ∈ ℝ^{r×d_in}, B ∈ ℝ^{d_out×r}
        Gradients:
            ∇_A ∈ ℝ^{r×d_in}, ∇_B ∈ ℝ^{d_out×r}

        Solves: S_B K + K S_A = -lr * (∇_A A^T) for K ∈ ℝ^{r×r},
        then updates A and B using the linearized corrections.
        """
        if closure is not None:
            with torch.enable_grad():
                closure()

        lr = self.param_groups[0]["lr"]

        for A, B in self.pairs:  # A ∈ ℝ^{r×d_in}, B ∈ ℝ^{d_out×r}
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for LinLoRA update.")

            gA = A.grad          # ∇_A ∈ ℝ^{r×d_in}
            gB = B.grad          # ∇_B ∈ ℝ^{d_out×r}

            # δ is a numerical regularizer for near-singular grams, not the
            # minimizer of a damped factor-space surrogate — see
            # docs/notes/polar_product/theory.md (Case 1, "Damped surrogate").
            SB = spdify(B.T @ B, self.delta)       # S_B ∈ ℝ^{r×r}
            SA = spdify(A @ A.T, self.delta)       # S_A ∈ ℝ^{r×r}
            RHS = -lr * (gA @ A.T).float()         # RHS = -lr * (∇_A A^T) ∈ ℝ^{r×r}

            # Solve Sylvester equation: S_B K + K S_A = RHS for K ∈ ℝ^{r×r}
            K = solve_sylvester(SB, SA, RHS)       # K ∈ ℝ^{r×r}

            # Update B: ΔB = -(lr * ∇_B + B K) S_A^{-1}
            termB = (lr * gB + B @ K.to(dtype=B.dtype)).float()   # ℝ^{d_out×r}
            dB = -solve_spd(SA, termB.T).T                        # ΔB ∈ ℝ^{d_out×r}

            # Update A: ΔA = -S_B^{-1} (lr * ∇_A + K A)
            termA = (lr * gA + K.to(dtype=A.dtype) @ A).float()   # ℝ^{r×d_in}
            dA = -solve_spd(SB, termA)                            # ΔA ∈ ℝ^{r×d_in}

            # Apply the update, cast back to parameter dtype/device
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.add_(dA.to(dtype=A.dtype, device=A.device))
            A.grad.zero_()
            B.grad.zero_()


class AdamLinLoRA(Optimizer):
    """
    AdamLinLoRA: Adam-preconditioned version of LinLoRA.

    Applies Adam optimization to the linearized preconditioned gradients computed by LinLoRA.
    For each LoRA pair (A, B):
        1. Solves Sylvester equation: S_B K + K S_A = -(∇_A A^T) for K ∈ ℝ^{r×r}
        2. Computes preconditioned gradients:
            v_A = S_B^{-1} (∇_A + K A)
            v_B = (∇_B + B K) S_A^{-1}
        3. Applies Adam updates using exponential moving averages (m, v):
            m_t = β₁ m_{t-1} + (1-β₁) v_t
            v_t = β₂ v_{t-1} + (1-β₂) v_t²
            Δθ = -lr * m̂_t / (√v̂_t + ε)
    where S_A = A A^T + δ I and S_B = B^T B + δ I.

    NOTE — implementation does not match the principled "Adam version of LinLoRA".
    The Sylvester step here runs on raw gradients (compatibility holds, RHS is
    well-defined), but downstream Adam is applied independently to (v_A, v_B) as
    factor tensors. Independent factor-Adam is gauge-dependent — the LoRA
    variational problem is invariant under (ΔA, ΔB) → (ΔA + S A, ΔB - B S), but
    independent (m_A, v_A, m_B, v_B) state is not. The principled "Adam of
    LinLoRA" maintains momentum/RMS in core/tangent space (Frobenius restriction
    of variant 2 in docs/notes/polar_product/theory.md §6) and solves the
    Sylvester on the EMA core covector. This implementation is kept as an
    empirical baseline; reinterpret leaderboard standing accordingly.
    """
    def __init__(self, model, lr=2e-4, betas=(0.9, 0.999), delta=1e-6, eps=1e-8, adapter_name=None, scaled_metric=False, lora_plus_multiplier=1.0, log_basic_diagnostics=False, log_heavy_diagnostics=False, diagnostics_every=20, precond_refresh_every=1):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.eps = eps
        self.beta1, self.beta2 = betas
        self.scaled_metric = scaled_metric
        self.lora_plus_multiplier = lora_plus_multiplier
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every
        self.precond_refresh_every = precond_refresh_every

        # Initialize state: first and second moments for each (A, B) pair
        # Use pair_state to avoid conflicts with PyTorch's Optimizer.state
        self.pair_state = {}
        self.gammas = []
        for i, (A, B) in enumerate(pairs):
            entry = {
                'm_A': torch.zeros_like(A, dtype=torch.float32),
                'v_A': torch.zeros_like(A, dtype=torch.float32),
                'm_B': torch.zeros_like(B, dtype=torch.float32),
                'v_B': torch.zeros_like(B, dtype=torch.float32),
                'step': 0,
            }
            if log_basic_diagnostics:
                # Side-channel raw-grad Adam state for cosine comparison vs the
                # geometrically-preconditioned step actually applied. Only
                # allocated when diagnostics are enabled.
                entry['m_A_raw'] = torch.zeros_like(A, dtype=torch.float32)
                entry['v_A_raw'] = torch.zeros_like(A, dtype=torch.float32)
                entry['m_B_raw'] = torch.zeros_like(B, dtype=torch.float32)
                entry['v_B_raw'] = torch.zeros_like(B, dtype=torch.float32)
            self.pair_state[i] = entry

            r, d_in = A.shape
            if scaled_metric:
                self.gammas.append((d_in / r) ** 0.5)
            else:
                self.gammas.append(1.0)

    @torch.no_grad()
    def step(self, closure=None):
        """
        AdamLinLoRA update step.

        For each pair (A, B):
            1. Solve Sylvester equation for correction matrix K
            2. Compute linearized preconditioned gradients
            3. Update first moments: m ← β₁ m + (1-β₁) v
            4. Update second moments: v ← β₂ v + (1-β₂) v²
            5. Bias-correct and apply: Δθ = -lr * m̂ / (√v̂ + ε)
        """
        if closure is not None:
            with torch.enable_grad():
                closure()

        lr = self.param_groups[0]["lr"]
        diag_records = [] if self.log_basic_diagnostics else None

        for i, ((A, B), gamma) in enumerate(zip(self.pairs, self.gammas)):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for AdamLinLoRA update.")

            state = self.pair_state[i]
            state['step'] += 1
            
            gA = A.grad          # ∇_A ∈ ℝ^{r×d_in}
            gB = B.grad          # ∇_B ∈ ℝ^{d_out×r}

            # Regularized Gram matrices: S_A = A A^T + δ I, S_B = B^T B + δ I.
            # Cache eigendecomp (for Sylvester solve) and Cholesky factor (for
            # the two solve_spd calls); refresh every K steps. K=1 reproduces
            # the original per-step behavior.
            need_refresh = (state['step'] - 1) % self.precond_refresh_every == 0
            if need_refresh:
                SB = spdify(B.T @ B, self.delta)
                SA = spdify(A @ A.T, self.delta)
                state['evalA'], state['QA'] = torch.linalg.eigh(SA)
                state['evalB'], state['QB'] = torch.linalg.eigh(SB)
                state['LA'] = torch.linalg.cholesky(SA)
                state['LB'] = torch.linalg.cholesky(SB)
                if self.log_basic_diagnostics:
                    state['SA_eig_extremes'] = (float(state['evalA'][0]), float(state['evalA'][-1]))
                    state['SB_eig_extremes'] = (float(state['evalB'][0]), float(state['evalB'][-1]))
            evalA, QA = state['evalA'], state['QA']
            evalB, QB = state['evalB'], state['QB']
            LA, LB = state['LA'], state['LB']

            RHS = -gamma * (gA @ A.T).float()              # RHS = -(∇_A A^T) ∈ ℝ^{r×r} [no lr]

            # Solve Sylvester equation: S_B K + (γ² S_A) K^T = RHS via cached eigendecomps.
            # eigh(c·M) shares Q with eigh(M); eigenvalues scale by c, so multiply evalA by γ².
            T_syl = QB.T @ RHS @ QA                                         # (r, r)
            denom = evalB[:, None] + (gamma ** 2) * evalA[None, :]          # (r, r)
            K = QB @ (T_syl / denom) @ QA.T                                 # (r, r)

            # Compute preconditioned gradients (without lr factor)
            # precond_B = (∇_B + B K) S_A^{-1}
            termB = (gB + (1. / gamma) * B @ K.to(dtype=B.dtype)).float()   # ℝ^{d_out×r}
            precond_B = torch.cholesky_solve(termB.T, LA).T                 # ∈ ℝ^{d_out×r}

            # precond_A = S_B^{-1} (∇_A + K A)
            termA = (gA + gamma * K.to(dtype=A.dtype) @ A).float()          # ℝ^{r×d_in}
            precond_A = torch.cholesky_solve(termA, LB)                     # ∈ ℝ^{r×d_in}

            # Update first moment: m_t = β₁ m_{t-1} + (1-β₁) v_t
            state['m_A'].mul_(self.beta1).add_(precond_A, alpha=1 - self.beta1)
            state['m_B'].mul_(self.beta1).add_(precond_B, alpha=1 - self.beta1)

            # Update second moment: v_t = β₂ v_{t-1} + (1-β₂) v_t²
            state['v_A'].mul_(self.beta2).addcmul_(precond_A, precond_A, value=1 - self.beta2)
            state['v_B'].mul_(self.beta2).addcmul_(precond_B, precond_B, value=1 - self.beta2)

            # Bias correction
            bias_correction1 = 1 - self.beta1 ** state['step']
            bias_correction2 = 1 - self.beta2 ** state['step']
            
            m_hat_A = state['m_A'] / bias_correction1
            m_hat_B = state['m_B'] / bias_correction1
            v_hat_A = state['v_A'] / bias_correction2
            v_hat_B = state['v_B'] / bias_correction2

            # Adam update: Δθ = -m̂ / (√v̂ + ε)
            dA = -lr * m_hat_A / (v_hat_A.sqrt() + self.eps)
            dB = -self.lora_plus_multiplier * lr * m_hat_B / (v_hat_B.sqrt() + self.eps)

            if self.log_basic_diagnostics:
                # H1 probe: side-compute the plain-AdamW step on the same raw
                # gradient (independent m,v state), then compare directions.
                dA_raw = _adamw_side_step(
                    gA, state['m_A_raw'], state['v_A_raw'],
                    self.beta1, self.beta2, self.eps, state['step'], lr,
                )
                dB_raw = _adamw_side_step(
                    gB, state['m_B_raw'], state['v_B_raw'],
                    self.beta1, self.beta2, self.eps, state['step'], lr,
                )
                # SA/SB extremes from cached eigenvalues (free; computed at refresh).
                sa_min, sa_max = state['SA_eig_extremes']
                sb_min, sb_max = state['SB_eig_extremes']
                # cos_pre_*: cos(geometric direction, raw gradient) — measures
                # how much the geometric solve rotates the gradient BEFORE
                # Adam touches it. Distinguishes "weak geometry" (cos_pre ≈ 1
                # → S^{-1} near-identity on this gradient) from "geometry
                # erased by Adam's √v̂" (cos_pre < 1, cos_post ≈ 1).
                diag_records.append({
                    "cos_A": _frob_cos(dA, dA_raw),
                    "cos_B": _frob_cos(dB, dB_raw),
                    "cos_pre_A": _frob_cos(precond_A, gA),
                    "cos_pre_B": _frob_cos(precond_B, gB),
                    "norm_dA_lin": float(dA.detach().to(torch.float32).norm()),
                    "norm_dA_raw": float(dA_raw.detach().norm()),
                    "norm_dB_lin": float(dB.detach().to(torch.float32).norm()),
                    "norm_dB_raw": float(dB_raw.detach().norm()),
                    "norm_gA": float(gA.detach().to(torch.float32).norm()),
                    "norm_gB": float(gB.detach().to(torch.float32).norm()),
                    "norm_precond_A": float(precond_A.detach().to(torch.float32).norm()),
                    "norm_precond_B": float(precond_B.detach().to(torch.float32).norm()),
                    "norm_A": float(A.detach().to(torch.float32).norm()),
                    "norm_B": float(B.detach().to(torch.float32).norm()),
                    "SA_min": sa_min, "SA_max": sa_max,
                    "SB_min": sb_min, "SB_max": sb_max,
                })

            # Apply the update, cast back to parameter dtype/device
            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            if self.log_basic_diagnostics and st['step'] % self.diagnostics_every == 0:
                self._last_cw_diag_records.append(self._cw_diag_record(
                    A_post=A,
                    B_post=B,
                    A_pre=A.detach().float() - dA.detach().float(),
                    B_pre=B.detach().float() - dB.detach().float(),
                    dA=dA,
                    dB=dB,
                    lr=lr,
                    rho=rho,
                    sigma_A=sA,
                    sigma_B=sB,
                    sigma_WA=sWA,
                    sigma_WB=sWB,
                ))
            A.grad.zero_()
            B.grad.zero_()

        if self.log_basic_diagnostics and diag_records:
            step_count = self.pair_state[0]['step']
            if step_count % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count, diag_records)

def _foreach_add_cast(params, upd):
    """params[j].add_(upd[j].to(params[j].dtype, params[j].device)) for every j, as one
    multi-tensor add when every param already shares upd's dtype and device (the
    per-pair cast is then a no-op), else per pair."""
    if all(p.dtype == upd.dtype and p.device == upd.device for p in params):
        torch._foreach_add_(params, list(upd.unbind(0)))
    else:
        for p, u in zip(params, upd.unbind(0)):
            p.add_(u.to(dtype=p.dtype, device=p.device))


MERGED_FRO_FLOOR_FRAC = 1e-2   # merged_fro_step: denominator floor as a fraction of ||B dA||_F + ||dB A||_F
MFRO_FP16C_SCALE = 2.0 ** 7    # merged_fro_step gram_dtype="fp16c": prescale of the unit-Frobenius directions


def _gram_mm(x, y, dtype):
    """x @ y in fp32 for an r x r Gram-type product: dtype None = fp32 operands (TF32 as the caller's flags);
    torch.bfloat16 = bf16 operands; torch.float16 = fp16 operands with each operand scaled per matrix by
    1 / max|.| first (every entry <= 1, so each output entry is bounded by the contraction length, < 65504 for
    d <= 65504) and the scales multiplied back in fp32. Accumulation is fp32 in every case."""
    if dtype is None:
        return x @ y
    if dtype == torch.float16:
        sx = x.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
        sy = y.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
        return ((x / sx).half() @ (y / sy).half()).float() * (sx * sy)
    return (x.to(dtype) @ y.to(dtype)).float()


def merged_fro_step(A, B, WA, WB, lr, scale=1.0, lora_plus=1.0, floor_frac=MERGED_FRO_FLOOR_FRAC, factor_norm="fro",
                    gram_dtype=None, state=None):
    """Merged Frobenius magnitude rule for stacked LoRA pairs A (n, r, d_in), B (n, d_out, r) and pre-magnitude
    directions WA (n, r, d_in), WB (n, d_out, r):
        dA = WA / ||WA||_F,   dB = lora_plus * WB / ||WB||_F,          (factor_norm="fro")
        dA = WA,              dB = lora_plus * WB                      (factor_norm="keep": the given relative
                                                                        magnitudes of WA, WB are kept; one common s)
        s  = lr / max(||scale (B dA + dB A)||_F, floor_frac * scale (||B dA||_F + ||dB A||_F)),
    returned as (-s dA, -s dB, s, floor_bound). The merged norm comes from r x r Grams, never the d_out x d_in matrix:
        ||B dA + dB A||_F^2 = <BᵀB, dA dAᵀ> + <dBᵀdB, A Aᵀ> + 2 <Bᵀ dB, dA Aᵀ>.
    The relative floor stops cancellation between the two terms from blowing s up; at B = 0 the update is dB A
    alone and the floor is inactive. A pair with both terms zero takes no step (s = 0). `lr` may be a python float
    or a per-pair object supporting `lr / tensor` (the toy runner's PerCellLR).
    gram_dtype: dtype of the six r x r Grams' inputs (None = float32; torch.bfloat16 = bf16 inputs; torch.float16 =
    fp16 inputs, each operand max-scaled per pair (`_gram_mm`); fp32 accumulation, the Grams and everything after
    them in fp32). Only s moves: dA, dB are formed in fp32.
    state: None, or a dict of running Grams {"BtB": (n, r, r), "AAt": (n, r, r)} (fp32) equal to BᵀB, AAᵀ of the
    PRE-step A, B. They replace two of the six Grams and are advanced in place to the post-step factors from
    products the rule forms anyway (ΔA = -s dA, ΔB = -s dB):
        BᵀB <- BᵀB - s (Bᵀ dB + dBᵀ B) + s² dBᵀ dB,   AAᵀ <- AAᵀ - s (dA Aᵀ + A dAᵀ) + s² dA dAᵀ.
    Exact in exact arithmetic; the caller re-forms them from the factors periodically (rounding of the factor
    storage dtype and of these products accumulates).
    gram_dtype="fp16c" (factor_norm "fro" only): dA dAᵀ and dBᵀ dB from fp16 operands with the constant prescale
    MFRO_FP16C_SCALE = 2^7 on the unit-Frobenius directions (no max pass, so the cast fuses into the normalizing
    kernel): every entry of a unit-Frobenius matrix's Gram is <= 1, so the fp16 products are <= 2^14; the LoRA+
    multiplier and the scale come back in fp32. The two cross Grams stay fp32."""
    tiny = torch.finfo(torch.float32).tiny
    WA, WB, A, B = WA.float(), WB.float(), A.float(), B.float()
    dAdAt = dBtdB = None
    if gram_dtype == "fp16c":
        if factor_norm != "fro":
            raise ValueError("merged_fro_step gram_dtype='fp16c' needs factor_norm='fro'")
        sg = MFRO_FP16C_SCALE
        uA = WA / torch.linalg.vector_norm(WA, dim=(-2, -1), keepdim=True).clamp_min(tiny)
        uB = WB / torch.linalg.vector_norm(WB, dim=(-2, -1), keepdim=True).clamp_min(tiny)
        dA, dB = uA, lora_plus * uB
        hA, hB = (uA * sg).half(), (uB * sg).half()
        dAdAt = (hA @ hA.transpose(-2, -1)).float() * (1.0 / (sg * sg))
        dBtdB = (hB.transpose(-2, -1) @ hB).float() * (lora_plus * lora_plus / (sg * sg))
        gram_dtype = None                                               # the cross Grams: fp32
    elif factor_norm == "fro":
        dA = WA / torch.linalg.vector_norm(WA, dim=(-2, -1), keepdim=True).clamp_min(tiny)
        dB = lora_plus * WB / torch.linalg.vector_norm(WB, dim=(-2, -1), keepdim=True).clamp_min(tiny)
    elif factor_norm == "keep":
        dA, dB = WA, lora_plus * WB
    else:
        raise ValueError(f"factor_norm must be 'fro' or 'keep', got {factor_norm!r}")
    mm = lambda x, y: _gram_mm(x, y, gram_dtype)
    if state is None:
        BtB = mm(B.transpose(-2, -1), B)                              # (n, r, r)
        AAt = mm(A, A.transpose(-2, -1))
    else:
        BtB, AAt = state["BtB"], state["AAt"]
    if dAdAt is None:
        dAdAt = mm(dA, dA.transpose(-2, -1))
        dBtdB = mm(dB.transpose(-2, -1), dB)
    BtdB = mm(B.transpose(-2, -1), dB)
    dAAt = mm(dA, A.transpose(-2, -1))
    s, hit = _merged_fro_tail(BtB, AAt, dAdAt, dBtdB, BtdB, dAAt, lr, scale, floor_frac, state)
    return -s.view(-1, 1, 1) * dA, -s.view(-1, 1, 1) * dB, s, hit


def _merged_fro_tail(BtB, AAt, dAdAt, dBtdB, BtdB, dAAt, lr, scale, floor_frac, state):
    """merged_fro_step's r x r part: s and the floor flag from the six Grams, and the running-Gram state advance."""
    tiny = torch.finfo(torch.float32).tiny
    t1 = (BtB * dAdAt).sum((-2, -1))                                  # ||B dA||^2
    t2 = (dBtdB * AAt).sum((-2, -1))                                  # ||dB A||^2
    t3 = (BtdB * dAAt).sum((-2, -1))                                  # <B dA, dB A>
    sq = (t1 + t2 + 2 * t3).clamp_min(0)
    nrm = scale * sq.sqrt()
    floor = floor_frac * scale * (t1.clamp_min(0).sqrt() + t2.clamp_min(0).sqrt())
    hit = nrm < floor
    den = torch.maximum(nrm, floor)
    live = den > 0
    s = torch.where(live, lr / den.clamp_min(tiny), torch.zeros_like(den))
    if state is not None:
        sv = s.view(-1, 1, 1)
        state["BtB"].add_(sv.square() * dBtdB - sv * (BtdB + BtdB.transpose(-2, -1)))
        state["AAt"].add_(sv.square() * dAdAt - sv * (dAAt + dAAt.transpose(-2, -1)))
    return s, hit


def merged_fro_step_wgram(A, B, WA, WB, lr, scale=1.0, lora_plus=1.0, floor_frac=MERGED_FRO_FLOOR_FRAC,
                          state=None, gram_pair=None, w_scale=None):
    """merged_fro_step (factor_norm="fro") with the unit directions never formed: the Grams come from W itself,
        G_A = W_A W_Aᵀ,  ||W_A||_F² = tr G_A,  dA dAᵀ = G_A / ||W_A||²,  dA Aᵀ = (W_A Aᵀ) / ||W_A||
    (B mirrors, with the LoRA+ multiplier), and the update is returned as -(s / ||W_A||) W_A. Same algebra as
    merged_fro_step(gram_dtype=None); the d-sized passes are the two Gram products per side and the update, with
    no Frobenius-norm reduction and no materialized dA = W_A / ||W_A||. A zero W takes no step on that factor (as
    W / max(||W||, tiny) = 0 does).
    gram_pair (cw_step_fuse "mgram"): a function (X, U) -> (X Xᵀ, X U) evaluated in ONE kernel over X's d tiles
    (`kernels.fold_2pass.pass1`, TF32): per side the self Gram and the cross product with the factor come from one
    read of W (X = W_A, U = Aᵀ; X = W_Bᵀ, U = B), the self Gram's lower tiles mirrored instead of computed. A tuple
    (pair_A, pair_B) gives each side its own function (cw_step_fuse "mgram16": per-side operand scales).
    w_scale (cw_step_fuse "mgram16w"): (s_A, s_B), (n,) powers of two; WA, WB are then fp16 holding W s (read as is
    by gram_pair, which returns the unscaled Grams), and the update divides the scale back out."""
    if w_scale is None:
        WA, WB = WA.float(), WB.float()
    A, B = A.float(), B.float()
    if gram_pair is not None:
        gpA, gpB = gram_pair if isinstance(gram_pair, tuple) else (gram_pair, gram_pair)
        GA, HA = gpA(WA, A.transpose(-2, -1))                           # W_A W_Aᵀ, W_A Aᵀ
        GB, HB = gpB(WB.transpose(-2, -1), B)                           # W_Bᵀ W_B, W_Bᵀ B
    else:
        GA = WA @ WA.transpose(-2, -1)
        GB = WB.transpose(-2, -1) @ WB
    nA = GA.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(0).sqrt()
    nB = GB.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(0).sqrt()
    iA = torch.where(nA > 0, 1.0 / nA.clamp_min(torch.finfo(torch.float32).tiny), torch.zeros_like(nA))
    iB = torch.where(nB > 0, lora_plus / nB.clamp_min(torch.finfo(torch.float32).tiny), torch.zeros_like(nB))
    va, vb = iA.view(-1, 1, 1), iB.view(-1, 1, 1)
    if state is None:
        BtB = B.transpose(-2, -1) @ B
        AAt = A @ A.transpose(-2, -1)
    else:
        BtB, AAt = state["BtB"], state["AAt"]
    dAdAt = GA * va.square()
    dBtdB = GB * vb.square()
    if gram_pair is not None:
        BtdB = HB.transpose(-2, -1) * vb
        dAAt = HA * va
    else:
        BtdB = (B.transpose(-2, -1) @ WB) * vb
        dAAt = (WA @ A.transpose(-2, -1)) * va
    s, hit = _merged_fro_tail(BtB, AAt, dAdAt, dBtdB, BtdB, dAAt, lr, scale, floor_frac, state)
    sv = s.view(-1, 1, 1)
    if w_scale is not None:
        va, vb = va / w_scale[0].view(-1, 1, 1), vb / w_scale[1].view(-1, 1, 1)
    return -(sv * va) * WA, -(sv * vb) * WB, s, hit


def _head_split_dims(model, adapter_name, pairs):
    """head_split_msign="qk": per pair, the attention head_dim h for q_proj / k_proj pairs
    (0 elsewhere), from the model config (num_attention_heads, num_key_value_heads,
    head_dim or hidden_size / num_attention_heads). Raises if no config is found, no q/k
    pair exists, or a pair's d_out is not heads x head_dim."""
    import re
    cfg = None
    for obj in (model, getattr(model, "base_model", None),
                getattr(getattr(model, "base_model", None), "model", None)):
        c = getattr(obj, "config", None) if obj is not None else None
        if c is not None and getattr(c, "num_attention_heads", None):
            cfg = c
            break
    if cfg is None:
        raise ValueError("head_split_msign needs a model config with num_attention_heads.")
    n_q = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", None) or n_q)
    h = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // n_q)
    named = collect_lora_pairs_named(model, adapter_name)
    if len(named) != len(pairs) or any(a is not A or b is not B for (a, b, _), (A, B) in zip(named, pairs)):
        raise ValueError("head_split_msign: named LoRA pairs do not match the optimizer's pairs.")
    dims = []
    for _, B, name in named:
        m = re.search(r"(?:^|\.)(q_proj|k_proj)(?:\[|$)", name)
        if m is None:
            dims.append(0)
            continue
        heads = n_q if m.group(1) == "q_proj" else n_kv
        if B.shape[0] != heads * h:
            raise ValueError(f"head_split_msign: {name} d_out={B.shape[0]} != {heads} heads x {h}")
        dims.append(h)
    if not any(dims):
        raise ValueError("head_split_msign='qk' found no q_proj / k_proj LoRA pair.")
    return dims


def _head_block_layout(model, adapter_name, pairs):
    """head_block_base="on": per pair, {side: head_dim} for the head-structured d sides --
    the OUTPUT side (B, d_out = heads x head_dim) of q_proj / k_proj / v_proj and the INPUT
    side (A, d_in = num_attention_heads x head_dim) of o_proj -- and {} for every other pair.
    Heads from the model config (num_attention_heads; num_key_value_heads for k / v; head_dim
    or hidden_size / num_attention_heads). Raises if no config is found, no such pair exists,
    or a side's width is not heads x head_dim."""
    import re
    cfg = None
    for obj in (model, getattr(model, "base_model", None),
                getattr(getattr(model, "base_model", None), "model", None)):
        c = getattr(obj, "config", None) if obj is not None else None
        if c is not None and getattr(c, "num_attention_heads", None):
            cfg = c
            break
    if cfg is None:
        raise ValueError("head_block_base needs a model config with num_attention_heads.")
    n_q = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", None) or n_q)
    h = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // n_q)
    named = collect_lora_pairs_named(model, adapter_name)
    if len(named) != len(pairs) or any(a is not A or b is not B for (a, b, _), (A, B) in zip(named, pairs)):
        raise ValueError("head_block_base: named LoRA pairs do not match the optimizer's pairs.")
    out = []
    for A, B, name in named:
        m = re.search(r"(?:^|\.)(q_proj|k_proj|v_proj|o_proj)(?:\[|$)", name)
        if m is None:
            out.append({})
            continue
        mod = m.group(1)
        side, width, heads = (("A", A.shape[1], n_q) if mod == "o_proj"
                              else ("B", B.shape[0], n_q if mod == "q_proj" else n_kv))
        if width != heads * h:
            raise ValueError(f"head_block_base: {name} side {side} width {width} != {heads} heads x {h}")
        out.append({side: h})
    if not any(out):
        raise ValueError("head_block_base='on' found no q/k/v/o_proj LoRA pair.")
    return out


def head_block_damped_isqrt(Hraw, qdiag, delta, power=-0.5, fp64_retry=True, V=None):
    """The head-block base's damped metric blocks and a power of them, the block analogue of
    `_rdinv` variant "A" ((x/x_max + δ)^-1/2 on the diagonal):

        H̃_b = H_b / x_max + δ I,   H_b = the raw h x h block with its diagonal set to qdiag's,
        x_max = max(qdiag)  (the diagonal's own normalizer, so diag(H̃) = the diagonal base D),

    returned as H̃^power (power -1/2 or 1/2), symmetric, via a batched eigh in fp32 of
    H_b / x_max (PSD) with eigenvalues clamped at 0 before adding δ. A block whose smallest
    eigenvalue is below -1e-4 (fp32 rounding is ~1e-6 here) is redone in fp64; an fp64 failure
    raises. Hraw: (..., nh, h, h); qdiag: (..., nh*h). Where x_max < 1e-30 (an uninitialized
    factor) the result is the identity, as `_rdinv` returns ones. With V (a held eigenbasis,
    (..., nh, h, h)) no eigh runs: the eigenvalues are the Rayleigh quotients diag(Vᵀ H V)
    (SOAP's stale-basis / live-spectrum split; exact when V diagonalizes H, e.g. h = 1).
    Returns (H̃^power, eigenvalues of H̃ (..., nh, h), V)."""
    *lead, nh, h, _ = Hraw.shape
    qd = qdiag.float().reshape(*lead, nh, h)
    xmax = qd.flatten(-2).amax(-1).view(*lead, 1, 1, 1).clamp_min(1e-30)
    Hn = Hraw.float().clone()
    Hn.diagonal(dim1=-2, dim2=-1).copy_(qd)
    Hn = 0.5 * (Hn + Hn.transpose(-2, -1)) / xmax
    if V is not None:
        lam = (V * (Hn @ V)).sum(-2)
        bad = torch.zeros((), dtype=torch.bool)
    else:
        lam, V = torch.linalg.eigh(Hn)
        bad = lam[..., 0] < -1e-4
    if bool(bad.any()):
        if not fp64_retry:
            raise torch.linalg.LinAlgError("head_block_base: a block is indefinite")
        l64, V64 = torch.linalg.eigh(Hn.double())
        if bool((l64[..., 0] < -1e-6 * l64[..., -1].abs().clamp_min(1.0)).any()):
            raise torch.linalg.LinAlgError(
                f"head_block_base: indefinite block in fp64, min eig {l64[..., 0].min().item():.3e}")
        lam = torch.where(bad.unsqueeze(-1), l64.float(), lam)
        V = torch.where(bad.unsqueeze(-1).unsqueeze(-1), V64.float(), V)
    lam_d = lam.clamp_min(0.0) + delta
    out = (V * lam_d.pow(power).unsqueeze(-2)) @ V.transpose(-2, -1)
    zero = (qd.flatten(-2).amax(-1) < 1e-30).view(*lead, 1, 1, 1)
    eye = torch.eye(h, dtype=out.dtype, device=out.device)
    return torch.where(zero, eye, out), torch.where(zero.squeeze(-1), torch.ones_like(lam_d), lam_d), V


def head_block_raw_pow(Hraw, qdiag, floor, power):
    """The sketch's (unnormalized) whitening base at a refresh: the raw block H_b with its
    diagonal set to qdiag's, eigenvalues clamped at `floor` (..., 1) (the diagonal path's
    raw.clamp_min(floor)), to `power`. Hraw (..., nh, h, h), qdiag (..., nh*h)."""
    *lead, nh, h, _ = Hraw.shape
    Hn = Hraw.float().clone()
    Hn.diagonal(dim1=-2, dim2=-1).copy_(qdiag.float().reshape(*lead, nh, h))
    Hn = 0.5 * (Hn + Hn.transpose(-2, -1))
    lam, V = torch.linalg.eigh(Hn)
    fl = floor.reshape(*lead, 1, 1)
    if bool((lam[..., 0] < -1e-4 * lam[..., -1].abs()).any()):
        l64, V64 = torch.linalg.eigh(Hn.double())
        lam, V = l64.float(), V64.float()
    lam = torch.maximum(lam, fl.expand_as(lam))
    return (V * lam.pow(power).unsqueeze(-2)) @ V.transpose(-2, -1)


class CurvatureWhitenLoRA(Optimizer):
    """SOAP-on-momentum in the affordable S⊗D curvature basis.

    The strongest curvature preconditioner one can AFFORD for a LoRA factor
    (r×d, r≪d) is a Kronecker product: a FULL r×r matrix on the small side (r²
    is affordable) and a DIAGONAL on the large side (d×d is not). Each index is
    preconditioned exactly once — "most powerful affordable, non-redundant":

        z_A  =  SOAP(m_A; C_B ⊗ Q)               (A: r×d_in)
        z_B  =  SOAP(m_B; P ⊗ C_A)               (B: d_out×r)
        ΔA   ∝  C_B^{-1/2} · z_A · Q^{-1/2}
        ΔB   ∝  P^{-1/2} · z_B · C_A^{-1/2}

    where m̂ is bias-corrected momentum and the curvature factors are EMAs
    (decay ``curvature_beta``):
        C_B = EMA(g_A g_Aᵀ) ∈ ℝ^{r×r}     Q = EMA(diag(g_Aᵀ g_A)) ∈ ℝ^{d_in}
        C_A = EMA(g_Bᵀ g_B) ∈ ℝ^{r×r}     P = EMA(diag(g_B g_Bᵀ)) ∈ ℝ^{d_out}

    The small-side inverse-sqrt ``S_r^{-1/2} = Q Λ^{-1/2} Qᵀ`` is formed from the
    eigenbasis Q of S_r, maintained CHEAPLY by SOAP's warm-started power-iteration
    + QR (Vyas et al. 2024, Alg 4; first refresh = full eigh), refreshed every
    ``precond_refresh_every`` steps, batched across pairs — with eigenvalues
    λ_i = qᵢᵀ S_r qᵢ (Rayleigh quotient). So the SOAP QR machinery is reused purely
    as the efficient route to S_r^{-1/2}.

    ``precond_refresh_every`` IS THE CADENCE OF THAT QR REFRESH AND NOTHING ELSE.
    It is read at exactly ONE site in this class — the eigenbasis-refresh gate in
    ``step()`` — and that gate is guarded by ``precond_method == "eigh"``. The
    production sweeps run ``precond_method="gram_ns"`` (``scripts/sweep/sweep_protagonist_*.sh``
    default to ``gram_ns``), where ``S_r^{-1/2}`` is rebuilt from the CURRENT Gram
    every single step by ``gram_ns_inv_sqrt`` and no eigenbasis is carried at all,
    so the knob is inert; the same is true of ``precond_method="higham"``. Only the
    ``"eigh"`` path has a preconditioner that can go stale. Verified by trajectory:
    K=1 and K=10 are bitwise identical under ``gram_ns``/``higham`` and differ under
    ``eigh``. Do NOT read a nonzero ``precond_refresh_every`` in a production config
    (or in a sweep wrapper's ``--precond_refresh_every 10``) as evidence that this
    optimizer reuses a stale preconditioner — see ``_cw_apply_grouped`` for the
    state that is stale (the diagonal metric ``Q``/``P``, by one step).

    Both inverse-sqrts use RELATIVE damping ``(λ/λ_max + δ)^{-1/2}`` with
    δ=``delta`` (caps conditioning at ~1/δ, controlling weak-direction
    amplification); a still-zero factor (early steps) falls back to identity.
    S_r and D set only the SHAPE (anisotropy); the step scale follows the
    chord-tight-clean convention so lr matches the curvature baselines exactly.
    lr is a spectral trust-region budget: ρ = lr / (σ_max(A) + σ_max(B)), and
    each per-factor update is rescaled to σ_max(ΔA) = ρ (σ_max via warm-started
    power iteration, NOT eigh). This is the same lr meaning as the chord-tight
    A/B arms, so the harmonious curve drops into the same lr grid.

    The SOAP part is Adam in the eigenbasis of the Kronecker curvature estimate:
    Q_r on the small side and the coordinate basis on the large diagonal side.
    ``v_A`` / ``v_B`` are elementwise EMAs of the rotated gradients, not inverse
    eigenvalues. ``use_polar`` optionally replaces z by polar(z) before the
    outer curvature whitening, giving a direct "SOAP inner, chord-tight outer"
    ablation. ``precond_delta_relative`` is accepted for factory compatibility
    (damping here is always relative).

    ── CANONICAL SPEC: paper/manuscript/main.tex Algorithm 1 (`alg:ours`). ──
    That algorithm is the source of truth for the protagonist's update math
    (whiten → polar → unwhiten + operator-norm radius ρ=η/(σmax(A)+σmax(B))).
    THIS class is the IMPLEMENTATION; it realizes that math via an EIGENBASIS
    (Q diagonalises the small-side curvature S_r), so the in-code form looks like
    ``Q @ (m / √λ) @ Qᵀ …`` — that is the eigenbasis realization of Alg 1's
    ``C_A^{-1/2} φ(C_A^{-1/2} M̂_A Q^{-1/2}) Q^{-1/2}``, NOT a different update.
    Branches: the protagonist (`diag-shampoo-polar` + `cw_nesterov`) runs the
    ``soap_v=False`` closed-form-Shampoo path; ``soap_v=True`` is the SOAP-v̂ EMA
    variant (a different arm). When describing the METHOD or its ablations, cite
    Alg 1 — do NOT paraphrase from these eigenbasis fragments.
    """

    # CHECKPOINT COMPATIBILITY. `pair_state` keys are SERIALIZED verbatim, so a
    # bare rename strands every checkpoint written before it — silently, because
    # load inserts the unknown key and leaves the live buffer at its init value.
    # `checkpoint._pair_state_aliases` reads this map and `load_checkpoint`
    # applies it. Old name left, current name right.
    #
    # Applied as ONE SIMULTANEOUS PERMUTATION, never key by key: `Q_B` is both a
    # retired name (the eigh eigenbasis, now `U_B`) and a CURRENT one (the free
    # Kronecker factor allocated below), so a key-at-a-time rewrite would drop
    # the old eigenbasis tensor into the free-factor slot.
    #
    # Scoped to THIS class deliberately: AdamSOAPPolarProductLoRA carries
    # pair_state keys spelled 'L_A'/'R_B'/'Q_A'/'Q_B' that mean its own things
    # and must not be translated. Drop an entry only when no resumable
    # checkpoint still uses it.
    PAIR_STATE_ALIASES = {
        'L_A': 'P_A',   # r x r slot, now the free Kronecker factor P_A
        'R_B': 'Q_B',   # r x r slot, now the free Kronecker factor Q_B
        'Q_A': 'U_A',   # eigh eigenbasis
        'Q_B': 'U_B',   # eigh eigenbasis
        'D_in': 'Q',    # input-side diagonal metric
        'D_out': 'P',   # output-side diagonal metric
    }
    # The `Q_B` key changed meaning in the first rename.  Keep the later P/Q
    # rename in a separate stage so a checkpoint from the intermediate schema
    # does not mistake its live free-factor Q_B for the retired eigenbasis Q_B.
    PAIR_STATE_ALIAS_STAGES = (
        {
            'L_A': 'P_A',
            'R_B': 'Q_B',
            'Q_A': 'U_A',
            'Q_B': 'U_B',
        },
        {
            'D_in': 'Q',
            'D_out': 'P',
        },
    )

    # Revision 2 is the post-7792797 factorwise free-slot initialization and
    # normalization semantics recorded by the versioned run schema.
    IMPLEMENTATION_REVISION = 2

    _hb_on = False      # head_block_base (LowRankCurvatureWhitenLoRA only)
    # cw_lowp_gemms: parts of the step whose GEMMs take bf16/fp16 inputs (LowRankCurvatureWhitenLoRA only; empty = fp32/TF32)
    _lowp_parts = frozenset()

    def __init__(self, model, lr=2e-4, betas=(0.9, 0.999), delta=1e-3, eps=1e-8,
                 curvature_beta=0.99, use_polar=False, ns_steps=5,
                 polar_method="ns", precond_method="eigh", higham_iters=10,
                 precond_delta_relative=False, adapter_name=None,
                 lora_plus_multiplier=1.0, log_basic_diagnostics=False,
                 log_heavy_diagnostics=False, diagnostics_every=20,
                 precond_refresh_every=10, kl_coupled=False, soap_v=True,
                 diag_metric=False, cw_picard_iters=1, flat_outer=False,
                 cw_nesterov=None, cw_no_radius=False, cw_no_diag_curv=False,
                 cw_unpinned=False, cw_solved_rho=False, cw_fro_magnitude=False, cw_merged_fro=False, cw_merged_lora_scale=1.0, cw_merged_keep_split=False, cw_rebalance_every=0, cw_step_schedule=None,
                 precond=None, freeze_factorwise_slots=False, msign="full",
                 cw_factor_a=0.0, cw_factor_b=0.0,
                 rdinv_variant="A", rdinv_delta=None, cw_metric_init="1e-12",
                 dump_pre_polar_dir=None, dump_pre_polar_every=0,
                 dump_pre_polar_pairs=None, dump_pre_polar_max_pairs=6,
                 cw_small_side=True, center_stats=False, cw_rside_switch_step=None,
                 cw_rside_estimator=None, cw_rside_direction=None, cw_rside_switch_kind="both",
                 cw_rside_ramp_steps=0, head_split_msign="off", msign_precision="fp32"):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.eps = eps
        # head_split_msign (default "off" = unchanged): "qk" replaces the B-side msign of the q_proj
        # and k_proj pairs by a per-attention-head msign over each head's (head_dim x r) row block
        # of z_B (`_head_split_B`); every other pair, the A side, the metric and the magnitude rule
        # are unchanged. Head layout from the model config (`_head_split_dims`).
        if head_split_msign not in {"off", "qk"}:
            raise ValueError(f"head_split_msign must be 'off' or 'qk', got {head_split_msign!r}")
        self.head_split_msign = str(head_split_msign)
        self._head_split_dim = ([0] * len(pairs) if self.head_split_msign == "off"
                                else _head_split_dims(model, adapter_name, pairs))
        self._head_split_marker_pending = self.head_split_msign != "off"
        # cw_small_side: when r exceeds a layer's width, do the product-metric
        # whitening on the d x d side instead of the rank-deficient r x r Gram
        # (see `_small_side_sides`). Inert for every pair with r <= min(d_in, d_out).
        self.cw_small_side = bool(cw_small_side)
        # Alg 1 line 436's epsilon: dX = -rho * D / max(||D||_2, eps). The
        # manuscript states eps = 1e-12 (main.tex:684, app:init); self.eps is
        # 1e-8 and is ALSO the SOAP Adam denominator, _direction_op's relative
        # floor and cw_solved_rho's quadratic clamp, where 1e-8 is right. One
        # name cannot carry both values, so the magnitude clamp gets its own.
        self.alg1_magnitude_floor = _ALG1_MAGNITUDE_FLOOR
        self.delta = float(delta)            # relative damping for the inverse-sqrts
        self.beta1, self.beta2 = betas
        self.curvature_beta = float(curvature_beta)
        self.use_polar = bool(use_polar)
        self.ns_steps = int(ns_steps)
        if polar_method not in {"ns", "polar_express"}:
            raise ValueError(
                f"CurvatureWhitenLoRA polar_method must be 'ns' or 'polar_express', "
                f"got {polar_method!r}")
        self.polar_method = str(polar_method)
        if self.head_split_msign != "off" and not (self.use_polar and msign == "full"
                                                   and self.polar_method == "polar_express"):
            raise ValueError("head_split_msign requires use_polar, msign='full' and polar_method='polar_express'.")
        # Small-side Shampoo inverse-sqrt S^{-1/2} method, computed fresh every step
        # on the small-side Gram (form-once: S^{-1} = S^{-1/2} @ S^{-1/2}):
        #   'eigh'     = the QR eigenbasis (SOAP Alg 4, the validated default);
        #   'gram_ns'  = Polar-Express Gram Newton–Schulz (`gram_ns_inv_sqrt`) — fp32,
        #                eigh-free, exact every step (no stale eigenbasis); ~wall-parity
        #                with the amortized eigh path at production cadence, not a
        #                speedup (inverse_sqrt_variant_plan.md);
        #   'higham'   = coupled-Iannazzo NS (`spd_inv_sqrt_higham_batched`), kept
        #                for the A/B retiming (needs ≥16 iters to converge).
        # The NS methods need soap_v=False (the SOAP v̂ path consumes the eigenbasis
        # itself, which NS does not produce). Only the grouped/batched step supports
        # the NS methods; the per-pair reference path stays eigh.
        if precond_method not in {"eigh", "higham", "gram_ns"}:
            raise ValueError(
                f"precond_method must be 'eigh', 'gram_ns', or 'higham', got {precond_method!r}")
        if precond_method != "eigh" and soap_v:
            raise ValueError(f"precond_method={precond_method!r} requires soap_v=False (the SOAP "
                             "v̂ path needs the eigenbasis the NS methods do not produce).")
        self.precond_method = str(precond_method)
        self.higham_iters = int(higham_iters)
        self.precond_delta_relative = bool(precond_delta_relative)
        self.lora_plus_multiplier = lora_plus_multiplier
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every
        # precond_refresh_every: QR-eigenbasis refresh cadence. APPLIES ONLY WHEN
        # precond_method == "eigh". It has exactly one reader in this class, the
        # eigenbasis-refresh gate at the end of step() (search
        # `self.precond_method == "eigh" and (`), which is itself guarded on "eigh".
        # Under the PRODUCTION precond_method="gram_ns" (and under "higham") the
        # small-side inverse-sqrt S^{-1/2} is recomputed from the current Gram EVERY
        # step, no eigenbasis is stored, and this value CHANGES NOTHING — K=1 and
        # K=10 give bitwise-identical trajectories there. The `--precond_refresh_every 10`
        # that every scripts/sweep/sweep_protagonist_*.sh passes is therefore a no-op
        # for those runs; it is kept only so the eigh reference path stays comparable.
        self.precond_refresh_every = int(precond_refresh_every)
        # KL-Shampoo-LoRA mode (soap_curvature_whitening.md exp 5). When
        # kl_coupled, the curvature factors are accumulated by the coupled KL
        # fixed point (Prop 4) — each Gram whitens g by the OTHER factor's
        # inverse before forming, with 1/d normalizers — instead of the
        # one-sided EMA(gg^T)/diag(g^T g). When not soap_v, the SOAP elementwise
        # v̂ is dropped and the inner core is the closed-form Shampoo whitening
        # S^{-1/2} m̂ D^{-1/2} (same operator as the outer sandwich, polar in
        # between). The two together are KL-Shampoo-LoRA; defaults reproduce the
        # SOAP-curvature class unchanged.
        self.kl_coupled = bool(kl_coupled)
        # center_stats: feed (g - EMA mean of g) instead of g into the curvature statistics
        # (diagonal Q/P EMAs and, in LowRankCurvatureWhitenLoRA, the rank-k sketch). The
        # uncentered second moment is gbar gbarᵀ + Sigma/B; at large batch the mean term
        # inflates the top eigenvalues of the low-rank metric (conditioner swap,
        # results/noise_geometry/swap_centered.json). The mean is an EMA with the same
        # decay as the statistic (curvature_beta), bias-corrected. The update direction
        # still uses the momentum of the raw gradient. Off = bit-identical.
        self.center_stats = bool(center_stats)
        if self.center_stats and not self.kl_coupled:
            raise ValueError('center_stats requires kl_coupled=True (the coupled KL statistic path)')
        self.soap_v = bool(soap_v)
        # Option (b) of kl_shampoo_polar_derivation.md §"Cross-coupling": commit to
        # the single global diagonal metric (P, Q). The small-side
        # curvature is then the conjugate-diagonal-weighted geometric Gram,
        # matrices are C_B = Bᵀ P B and C_A = A Q Aᵀ (recomputed each step),
        # in place of the dense KL S_curv. The diagonal KL coupling is unchanged
        # but now whitens by M⁻¹, so the whole step is a consistent single-metric
        # two-sided program with an exact cross term (vs the mixed-metric option a).
        # Requires kl_coupled=True (it reuses the Q/P EMAs).
        # `precond` (see the block below for the three branches) resolves to
        # `diag_metric` HERE, before the validations that read it — otherwise an
        # explicit `--precond factorwise` on a spec that pins diag_metric=True would
        # pass a check against the pinned value and then run with the resolved one.
        #
        # The default is None = "whatever this optimizer's spec pinned", NOT
        # "product". Five specs pin diag_metric=False (curvature-whiten-lora,
        # curvature-whiten-polar-lora, kl-shampoo-lora, kl-shampoo-polar-lora,
        # kl-diag-polar-flatout-lora / kl-diag-flatout-lora); a "product" default
        # would silently flip every one of them to the partner-Gram slots. So None
        # reads the branch OFF diag_metric instead of writing it.
        if precond is not None and precond not in PRECOND_CHOICES:
            raise ValueError(
                f"precond must be one of {sorted(PRECOND_CHOICES)} or None "
                f"(inherit the spec's diag_metric); got {precond!r}.")
        if precond == "product":
            diag_metric = True
        elif precond in ("factorwise", "factorwise-diag"):
            diag_metric = False
        # one-sided leaves `diag_metric` as the spec pinned it: with both slots held
        # at identity neither slot-formation path runs, so it goes unread.
        self.diag_metric = bool(diag_metric)
        # Name the branch even when it was inherited, so diagnostics and the run cfg
        # record which of the three actually ran rather than a None. `rr_identity`
        # is a read-only property off this, not a second stored copy.
        self.precond = precond or ("product" if self.diag_metric else "factorwise")
        # r-side switch (None = off): optimizer steps t <= S run the resolved `product`
        # branch, steps t > S the `one-sided` branch (C_B = C_A = I_r in the direction AND
        # the estimator). The d-side P, Q, momentum and any low-rank sketch carry on
        # untouched; the product branch keeps no persistent r x r state (its slots are
        # recomputed from A, B each step), so nothing needs transporting at the switch.
        # The branch is a function of the (checkpointed) pair step counter alone, so a
        # resume on either side of S lands on the right branch. S = 0 is one-sided from
        # step 1; S >= max_steps never switches.
        self.cw_rside_switch_step = None if cw_rside_switch_step is None else int(cw_rside_switch_step)
        self._rside_switched = False       # refreshed from the step counter in step()
        self._rside_marker_pending = False
        if self.cw_rside_switch_step is not None:
            if self.cw_rside_switch_step < 0:
                raise ValueError("cw_rside_switch_step must be >= 0.")
            if self.precond != "product" or soap_v or flat_outer or cw_picard_iters != 1:
                raise ValueError("cw_rside_switch_step switches product -> one-sided; it requires the "
                                 "resolved precond='product', soap_v=False, flat_outer=False, "
                                 f"cw_picard_iters=1 (got precond={self.precond!r}).")
        # Decoupled r side (all None/"both"/0 = off: the branch is exactly `precond`'s).
        # The slots (C_B, C_A) enter two formulas, and these flags choose each separately:
        #   DIRECTION  ΔA = −η C_B^{-p_d} msign(C_B^{-p_d} M_A Q^{-1/2}) Q^{-1/2}   (B mirrors)
        #   ESTIMATOR  q̂ = (1/r) diag(G_Aᵀ C_B^{-2 p_e} G_A),  p̂ = (1/r) diag(G_B C_A^{-2 p_e} G_Bᵀ)
        # (the estimator also feeds the low-rank sketch). p = 1/2 is the product branch's
        # C^{-1/2} / C^{-1}; p = 0 is the exact identity (one-sided's code path, no matmul by
        # I). `cw_rside_estimator` / `cw_rside_direction` in {product, identity} set the
        # base p_e / p_d (default: what `precond` implies). With a switch step S (precond
        # product), steps t > S change them by `cw_rside_switch_kind`:
        #   both       p_d = p_e = 0                  (the hard switch above)
        #   direction  p_d = 0, p_e stays 1/2          (product estimator, identity direction)
        #   ramp       p_d = p_e = p(t) = (1/2) max(0, 1 - (t-S)/R),  R = cw_rside_ramp_steps
        # A fractional p is C_d^{-p} with C_d = C + δ λ_max(C) I (the gram_ns path's damping)
        # through one fp64 eigh (nlalib.spd.damped_inv_power); the estimator uses its
        # square, as the product branch uses PAh @ PAh.
        if cw_rside_estimator not in (None, "product", "identity"):
            raise ValueError(f"cw_rside_estimator must be product/identity/None, got {cw_rside_estimator!r}")
        if cw_rside_direction not in (None, "product", "identity"):
            raise ValueError(f"cw_rside_direction must be product/identity/None, got {cw_rside_direction!r}")
        if cw_rside_switch_kind not in ("both", "direction", "ramp"):
            raise ValueError(f"cw_rside_switch_kind must be both/direction/ramp, got {cw_rside_switch_kind!r}")
        self.cw_rside_estimator = cw_rside_estimator
        self.cw_rside_direction = cw_rside_direction
        self.cw_rside_switch_kind = str(cw_rside_switch_kind)
        self.cw_rside_ramp_steps = int(cw_rside_ramp_steps or 0)
        if (self.cw_rside_switch_kind == "ramp") != (self.cw_rside_ramp_steps > 0):
            raise ValueError("cw_rside_ramp_steps >= 1 goes with cw_rside_switch_kind='ramp' and only with it "
                             f"(got kind={self.cw_rside_switch_kind!r}, R={self.cw_rside_ramp_steps}).")
        if self.cw_rside_switch_kind != "both" and self.cw_rside_switch_step is None:
            raise ValueError("cw_rside_switch_kind other than 'both' needs cw_rside_switch_step.")
        self._rside_decoupled = (cw_rside_estimator is not None or cw_rside_direction is not None
                                 or self.cw_rside_switch_kind != "both")
        if self._rside_decoupled:
            bad = [k for k, ok in (("precond in product/one-sided", self.precond in ("product", "one-sided")),
                                   ("kl_coupled", kl_coupled), ("diag_metric", self.diag_metric),
                                   ("soap_v=False", not soap_v), ("flat_outer=False", not flat_outer),
                                   ("cw_picard_iters=1", cw_picard_iters == 1),
                                   ("precond_method=gram_ns", self.precond_method == "gram_ns"),
                                   ("cw_unpinned=False", not cw_unpinned)) if not ok]
            if bad:
                raise ValueError("cw_rside_estimator/direction/switch_kind require " + ", ".join(bad))
            if self.cw_rside_switch_step is not None and (
                    cw_rside_estimator == "identity" or cw_rside_direction == "identity"):
                raise ValueError("a switch starts from the product r side: leave cw_rside_estimator/direction "
                                 "unset (or product) with cw_rside_switch_step.")
        self._rr_t = 0                    # optimizer step counter as of the current step()
        self._rr_marker_pending = False   # [cw_rside] marker, printed from the branch that ran
        self._rr_prev_p = None
        self.freeze_factorwise_slots = bool(freeze_factorwise_slots)
        if self.freeze_factorwise_slots and self.precond != "factorwise":
            raise ValueError(
                "freeze_factorwise_slots requires precond='factorwise'; "
                f"resolved precond={self.precond!r}.")
        # ORTHOGONAL to `precond` (see MSIGN_CHOICES and `_direction_op`): how
        # accurately the matrix sign is applied, not what curvature is applied.
        if msign not in MSIGN_CHOICES:
            raise ValueError(
                f"msign must be one of {sorted(MSIGN_CHOICES)}; got {msign!r}.")
        if msign == "diag" and not use_polar:
            raise ValueError(
                "msign='diag' selects HOW the matrix sign is applied, so it needs "
                "use_polar=True (an optimizer that applies one at all). On a "
                "no-msign spec it would silently do nothing.")
        self.msign = msign
        # msign_precision: GEMM operand precision of the paired PolarExpress msign (`_polar_pair`);
        # "fp32" (default) is the unchanged path. Half precision reaches only `_polar_pair`, so a
        # configuration that routes the polar elsewhere is refused rather than left silently fp32.
        if msign_precision not in MSIGN_PRECISIONS:
            raise ValueError(f"msign_precision must be one of {MSIGN_PRECISIONS}, got {msign_precision!r}")
        if msign_precision != "fp32" and not (use_polar and polar_method == "polar_express"
                                              and msign == "full" and head_split_msign == "off"):
            raise ValueError("msign_precision != 'fp32' applies to the paired PolarExpress msign only: needs "
                             "use_polar, polar_method='polar_express', msign='full', head_split_msign='off'")
        self.msign_precision = str(msign_precision)
        # fp16k: whether the Triton kernels run, decided once here (outside any traced step)
        self._msign_kernel = None
        if self.msign_precision == "fp16k":
            from lora_playground.kernels import triton_dot_ok
            self._msign_kernel = torch.cuda.is_available() and triton_dot_ok(torch.cuda.current_device())
        if rdinv_variant not in {"A", "B", "VN"}:
            raise ValueError(f"rdinv_variant must be 'A', 'B', or 'VN', got {rdinv_variant!r}")
        if rdinv_variant == "VN" and not diag_metric:
            raise ValueError("rdinv_variant='VN' (partner-trace damping) requires "
                             "diag_metric=True (the Q/P diagonal metric whose "
                             "partner traces it references).")
        self.rdinv_variant = str(rdinv_variant)
        # rdinv_delta DECOUPLES the _rdinv (P,Q diagonal-metric) damping floor from
        # self.delta (which also sets the small-side C_A/C_B gram_ns inverse-sqrt floor).
        # None -> use self.delta (coupled, original behavior). Set it to vary the
        # diagonal floor (e.g. VN's δ·Tr) while holding the curvature-inverse floor fixed.
        self.rdinv_delta = None if rdinv_delta is None else float(rdinv_delta)
        # cw_metric_init selects the init of the diagonal metric EMAs Q and P.
        # All choices give an identical step-1 update; they differ only in warmup.
        #   <float ε> (DEFAULT "1e-12"): P₀=Q₀=εI. The shipped init. ε is DECOUPLED from the
        #     damping δ and lives on the RAW curvature scale (~1e-7 in production), so a tiny
        #     ε ≪ that is prior-free AND branch-free (xmax=ε>1e-30, so the _rdinv step-one
        #     fallback never fires). Validated to reproduce zero-init to ≤5e-4 across all four
        #     paper models and over a long horizon. δ=1e-4 is a NORMALIZED-metric floor — the
        #     wrong scale for the raw init, which is why "delta" fails (below).
        #   "zero" (legacy ablation): D=0, so step 1 hits the _rdinv xmax≈0 fallback → identity
        #     (the "step-one rule" branch); from step 2 the (1-β₂) EMA scale cancels under the
        #     max-normalization. Behaviorally == the tiny-ε default; kept for reference.
        #   "delta" (ablation): D=δI (ε=δ=1e-4). δ ≫ the ~1e-7 curvature, so the uniform prior
        #     swamps the metric through warmup — behaves like "ones", NOT zero (+0.019 loss).
        #   "ones" (ablation): D=1 (ε=1), a strong identity prior (strength 1/(1-β₂)≈100) — a
        #     warmup transient that measurably hurts. See notebooks/cw_metric_init_analysis.ipynb.
        self.cw_metric_init = str(cw_metric_init)
        if self.cw_metric_init not in {"zero", "ones", "delta"}:
            try:
                self._metric_init_eps = float(self.cw_metric_init)
            except ValueError:
                raise ValueError(
                    f"cw_metric_init must be 'zero'/'ones'/'delta' or a float ε, got {cw_metric_init!r}")
            if self._metric_init_eps < 0:
                raise ValueError(f"cw_metric_init ε must be ≥ 0, got {self._metric_init_eps}")
        else:
            self._metric_init_eps = None  # resolved from the named mode at the pair loop
        # diag_metric reuses the Q/P EMAs as the single global diagonal metric.
        # With kl_coupled=True those diagonals are the KL coupled fixed point (Prop 4);
        # with kl_coupled=False they are plain grad-energy EMAs (the diag-shampoo arm).
        # Both are valid — C_B = Bᵀ P B is recomputed each step
        # either way; only the diagonal accumulation rule differs.
        # Picard block-coordinate depth (cross-coupling). k=1 is the single-block
        # step (no cross-term). k>=2 corrects the simultaneous-step coupling via the
        # diagonal cross-term (kl_shampoo_polar_derivation.md §Cross-coupling) and is
        # only defined for the kl path (the cross-term uses the Q/P diagonals).
        # flat_outer: skip the un-whiten, so the direction is whatever the inner
        # whitening produced rather than C^{-1/2}(.)Q^{-1/2} applied to it a second
        # time. Both polar settings are meaningful arms:
        #   use_polar=True  -> D_A = msign(C_B^{-1/2} Mhat_A Q^{-1/2}); op-norm 1 by
        #     construction, so the rho/sigma_max rescale is a no-op.
        #   use_polar=False -> D_A = C_B^{-1/2} Mhat_A Q^{-1/2}; the metric applied
        #     ONCE, at half power. This is the standard Shampoo/Adafactor whitening,
        #     and it is the control for the no-msign arm: dropping msign from the
        #     protagonist also doubles the metric's power (the inner and outer halves
        #     compose to C_B^{-1} Mhat_A Q^{-1}), so without this arm "no msign" and
        #     "over-preconditioned" are confounded.
        self.flat_outer = bool(flat_outer)
        self.cw_picard_iters = int(cw_picard_iters)
        if self.cw_picard_iters < 1:
            raise ValueError("cw_picard_iters must be >= 1.")
        if self.cw_picard_iters > 1 and self.soap_v:
            raise ValueError("cw_picard_iters>1 is only defined for the kl path (soap_v=False).")
        # Nesterov lookahead on the momentum fed to the whiten→polar→unwhiten core
        # (Muon convention: orthogonalize ĝ + β₁·m rather than m̂). Ablation only —
        # the Shampoo lineage this curvature whitening inherits from uses plain EMA
        # momentum (~/SOAP, Meta distributed_shampoo); Muon uses Nesterov. The
        # operator-norm rescale ρ/σmax(W) normalizes magnitude, so this changes only
        # the momentum DIRECTION (no lr recalibration). Defined for the closed-form
        # Shampoo core (soap_v=False); the SOAP-v̂ arm keeps plain EMA.
        # None = "unset": take Alg 1 line 423's look-ahead, which is the
        # manuscript's algorithm, EXCEPT on the soap_v path where it is undefined
        # (that branch has no closed-form Shampoo core to feed). An EXPLICIT True
        # alongside soap_v is still a caller error and still raises -- silently
        # ignoring it would hide a real misconfiguration.
        self.cw_nesterov = (not self.soap_v) if cw_nesterov is None else bool(cw_nesterov)
        if self.cw_nesterov and self.soap_v:
            raise ValueError(
                "cw_nesterov=True is only defined for the soap_v=False "
                "(closed-form Shampoo) path; pass cw_nesterov=False or leave it "
                "unset.")
        # LEGACY ABLATION (−adaptive-radius): ρ=lr (flat) instead of the adaptive
        # ρ=lr/(σmax(A)+σmax(B)). IMPORTANT: the σ_max(W) pin is KEPT, so this does NOT
        # remove magnitude control — the magnitude-rule ablation is `cw_unpinned` (true-scale
        # roots + no σ_max(W) rescale = the LoRA-Muon step). Retired from the paper
        # (2026-06-12); kept dormant for back-compat. Default False = protagonist.
        self.cw_no_radius = bool(cw_no_radius)
        # ABLATION (−Shampoo / no diagonal curvature): force the relative-damped input/
        # output diagonals to identity (Q_isqrt=P_isqrt=1). On the diag_metric path this makes
        # C_A=BᵀB, C_B=AAᵀ (the bare partner-Grams, i.e. P=Q=I in skeleton Alg 1) and drops
        # the input/output diagonal whitening — a partner-Gram-whitened polar (iMuon-like).
        # Tests whether the two-sided diagonal Shampoo curvature helps. Requires diag_metric.
        self.cw_no_diag_curv = bool(cw_no_diag_curv)
        if self.cw_no_diag_curv and not self.diag_metric:
            raise ValueError("cw_no_diag_curv requires diag_metric=True (the protagonist path).")
        # ── `precond`: what fills the two r x r slots (C_B, C_A) ────────────────
        # ONE selector with three branches. Note the name collision with
        # `precond_method` above, which is unrelated (it picks the inverse-sqrt
        # ALGORITHM: eigh / gram_ns / higham).
        #
        #                       C_B                C_A
        #   product        B^T P B            A Q A^T        <- PoLoRA
        #   one-sided      I_r                I_r
        #   factorwise     P_A                Q_B
        #
        # All three share ONE (P, Q) on the d-sides: the p, q updates
        #   qhat = (1/r) diag(G_A^T C_B^-1 G_A),  phat = (1/r) diag(G_B C_A^-1 G_B^T)
        # are the same equations in every branch, differing only through which
        # (C_B, C_A) they whiten by. Everything downstream — whiten -> msign ->
        # unwhiten, the spectral normalization, and the magnitude rule
        # rho = eta/(sigma_max(A) + sigma_max(B)) — is shared verbatim.
        #
        # `one-sided` puts the identity in the ESTIMATOR as well as the direction:
        #   qhat = (1/r) diag(G_A^T G_A),   phat = (1/r) diag(G_B G_B^T)
        #   D_A  = msign(Mhat_A Q^-1/2) Q^-1/2,   D_B = P^-1/2 msign(P^-1/2 Mhat_B)
        # This is what the retired `cw_no_rr_precond` got wrong: it overrode only
        # the direction's whiteners and left the p, q updates whitening by the real
        # C_A/C_B, so P and Q were still fit as the product branch fits them. Note a
        # scalar slot cI would cancel from the DIRECTION exactly (msign is
        # scale-invariant and the rho/sigma_max rescale removes c^-1/2) but NOT from
        # the estimator, which is why the identity has to be exact there rather than
        # left to the damped inverse-sqrt of I.
        #
        # `factorwise` is the "no product structure" branch: the slots hold r x r
        # EMAs fitted from the factor gradients themselves rather than through the
        # partner factor,
        #   P_A <- beta2 P_A + (1-beta2)/d_in  * G_A Q^-1 G_A^T
        #   Q_B <- beta2 Q_B + (1-beta2)/d_out * G_B^T P^-1 G_B
        # and it is the only branch whose slots are persistent optimizer state (the
        # product branch recomputes its slots from A, B each step). These are the
        # P_A/Q_B buffers, which every branch already allocates.
        # Resolved above (before the diag_metric validations): `self.precond`,
        # `self.rr_identity`, and `diag_metric` as this branch's implementation
        # detail — it selects between recomputing the slots from the partner factor
        # (product) and EMA-ing them from the factor's own gradients (factorwise).
        # ABLATION (−pin / the LoRA-Muon step): remove the operator-norm magnitude rule
        # entirely. Two coupled changes vs the protagonist: (1) TRUE-SCALE inverse-sqrt
        # (eps_relative=False) instead of the λ_max-relative damping — the relative damping is
        # justified BY the pin (the σ_max(W) rescale reabsorbs its √λ scale), so dropping the
        # pin without restoring true scale gives a magnitude artifact; (2) skip the σ_max(W)
        # rescale, applying dX = −η·W raw. With cw_no_diag_curv this is the bare partner-Gram
        # decoupled sandwich = LoRA-Muon Alg 1 / iMuon Cor 4.1. UNSTABLE at B=0 (the whitener
        # is singular there); run with --lora_init_b symmetric. Requires the true-scale-capable
        # gram_ns path (the protagonist's inverse-sqrt).
        self.cw_unpinned = bool(cw_unpinned)
        if self.cw_unpinned and self.precond_method != "gram_ns":
            raise ValueError(
                "cw_unpinned requires precond_method='gram_ns' (the true-scale inverse-sqrt "
                f"path); got {self.precond_method!r}.")
        # SOLVED magnitude rule (ported from the GPT-opt pretraining study,
        # gptopt/optim/polora_attn.py solved_rho, commit be25e6e): keep the
        # whole direction pipeline, but size the common factor magnitude ρ so
        # the FULL merged budget is spent instead of triangle-inequality slack.
        # With unit-σ_max directions U_A, U_B (σ_max(dA)=c_A·ρ, σ_max(dB)=c_B·ρ),
        #   Δ(BA) = ρ·L + ρ²·c_A c_B·U_B U_A  exactly,  L = c_A·B U_A + c_B·U_B A,
        # and ‖U_B U_A‖₂ ≤ 1, so the positive root of ρ·t + ρ²·c_A c_B = η with
        # t = ‖L‖₂ MEASURED (sum-of-products power iter; L never formed) keeps
        # the certificate ‖Δ(BA)‖₂ ≤ η while eliminating the σ_max(A)+σ_max(B)
        # slack. No clamp needed: ρ ≤ √(η/(c_A c_B)) even as t → 0. Replaces the
        # bound ρ = η/(c_A σ_B + c_B σ_A) after the Picard loop; incompatible
        # with the two ablations that remove the magnitude rule it re-sizes.
        self.cw_solved_rho = bool(cw_solved_rho)
        if self.cw_solved_rho and (self.cw_unpinned or self.cw_no_radius):
            raise ValueError(
                "cw_solved_rho re-sizes the operator-norm magnitude rule; it is "
                "incompatible with cw_unpinned/cw_no_radius (which remove it).")
        # ABLATION (Frobenius magnitude rule, DiMuon-style): replace the spectral-norm rule
        #   dX = -c_X rho W_X / sigma_max(W_X),  rho = eta / (c_A sigma_max(B) + c_B sigma_max(A))
        # by a fixed per-factor Frobenius norm
        #   dX = -c_X eta W_X / ||W_X||_F,
        # i.e. no adaptive radius and no sigma_max(W) rescale; every factor step has ||dX||_F = c_X eta
        # (DiMuon's rule up to its shape constant, which the lr absorbs). The direction W_X is unchanged.
        self.cw_fro_magnitude = bool(cw_fro_magnitude)
        if self.cw_fro_magnitude and (self.cw_unpinned or self.cw_no_radius or self.cw_solved_rho):
            raise ValueError("cw_fro_magnitude replaces the magnitude rule; incompatible with "
                             "cw_unpinned/cw_no_radius/cw_solved_rho.")
        # ABLATION (merged Frobenius rule, merged_fro_step): the pre-magnitude directions W_A, W_B (whitened
        # polar) are normalized to unit Frobenius norm, the LoRA+ multiplier is applied to the B direction, and one
        # per-pair scalar s = eta / ||scale (B dA + dB A)||_F (scale = lora_alpha / r, dB dA excluded) multiplies
        # both. Replaces the radius, the sigma_max(W) pin and any rank factor as the magnitude rule.
        self.cw_merged_fro = bool(cw_merged_fro)
        self.cw_merged_lora_scale = float(cw_merged_lora_scale)
        self.merged_fro_floor_hits = None   # per pair: steps where the cancellation floor bound (tensor, no sync)
        self.merged_fro_steps = None
        # LORA_DUMP_MFRO_S=<path> (eager steps only; off by default): `_mfro_s_dump` appends per step, per pair,
        # the merged rule's s, hit, ||W_A||, ||W_B|| and the Gram inner products it is formed from, fresh and with
        # BᵀB, AAᵀ lagged to the last multiple of m (MFRO_DUMP_LAGS), for offline reuse analysis.
        self._mfro_dump_path = os.environ.get("LORA_DUMP_MFRO_S") or None
        self._mfro_dump_cache = {}
        if self.cw_merged_fro and (self.cw_unpinned or self.cw_no_radius or self.cw_fro_magnitude
                                   or self.cw_solved_rho or cw_step_schedule is not None):
            raise ValueError("cw_merged_fro is incompatible with cw_unpinned/cw_no_radius/cw_fro_magnitude/"
                             "cw_solved_rho/cw_step_schedule.")
        # ABLATION of the merged rule's A/B split (requires cw_merged_fro): feed merged_fro_step the STANDARD rule's
        # dA = c_A rho W_A / sigma_max(W_A), dB = lora_plus c_B rho W_B / sigma_max(W_B) with factor_norm="keep", so
        # the standard rule's dA : dB magnitude ratio is kept and only the per-pair time profile changes
        # (||scale (B dA + dB A)||_F = lr exactly).
        self.cw_merged_keep_split = bool(cw_merged_keep_split)
        if self.cw_merged_keep_split and not self.cw_merged_fro:
            raise ValueError("cw_merged_keep_split requires cw_merged_fro.")
        # Gauge rebalancing (0 = off). Every K steps, after the update, re-factor each
        # pair so B'A' = BA and B'ᵀB' = A'A'ᵀ (utils.balance_lora_pair), transporting
        # m_A, m_B as the factor gradients transform. P, Q describe the weight
        # gradient and are left as they are. Only the protagonist path is supported:
        # the eigh path's stored eigenbases U_A/U_B and the SOAP second moments are
        # gauge-dependent state this does not transport.
        self.cw_rebalance_every = int(cw_rebalance_every)
        if self.cw_rebalance_every < 0:
            raise ValueError("cw_rebalance_every must be >= 0.")
        if self.cw_rebalance_every:
            bad = [n for n, ok in {"diag_metric": self.diag_metric, "soap_v=False": not self.soap_v,
                                   "precond_method!=eigh": self.precond_method != "eigh",
                                   "class=CurvatureWhitenLoRA": type(self) is CurvatureWhitenLoRA}.items()
                   if not ok]
            if bad:
                raise ValueError("cw_rebalance_every requires " + ", ".join(bad))
        self._last_rebalance = None
        # Realized merged-step schedule (None = off). A JSON file {"stat": "median"|"rss",
        # "steps": [...], "S": [...]}: after the step is formed, one global multiplier m_t
        # rescales every pair's (dA, dB) so that the chosen statistic of the per-pair merged
        # step ||B dA + dB A||_F over pairs equals S(t) (linear interpolation in step,
        # clamped at the end; steps before the first entry are left unscaled). Direction,
        # A/B split and layer allocation are unchanged;
        # the per-pair diagnostics inside the step report the step BEFORE m_t.
        self.cw_step_schedule = cw_step_schedule
        self._step_schedule = None
        if cw_step_schedule:
            with open(cw_step_schedule) as fh:
                sch = json.load(fh)
            if sch.get("stat") not in ("median", "rss", "each"):
                raise ValueError("cw_step_schedule stat must be 'median', 'rss' or 'each'")
            if sch.get("factor_norm", "spectral") not in ("spectral", "fro"):
                raise ValueError("cw_step_schedule factor_norm must be 'spectral' or 'fro'")
            st_ = [float(x) for x in sch["steps"]]; S_ = [float(x) for x in sch["S"]]
            if len(st_) != len(S_) or len(st_) < 1 or any(b <= a for a, b in zip(st_, st_[1:])) or min(S_) <= 0:
                raise ValueError("cw_step_schedule needs increasing steps and positive S of equal length")
            if type(self) is not CurvatureWhitenLoRA or not self.diag_metric or self.soap_v:
                raise ValueError("cw_step_schedule requires the kl-diag-polar-lora protagonist path")
            self._step_schedule = (sch["stat"], st_, S_)
            # factor_norm 'fro': the factor directions W_A, W_B are normalized by their Frobenius norm
            # instead of sigma_max before the merged step is rescaled (no spectral norm of W in the step).
            self._sched_factor_fro = sch.get("factor_norm", "spectral") == "fro"
        self._sched_buf = []
        self._last_step_schedule = None
        # Per-factor shape scaling (sweep knob). c_A = (r/d_in)^a, c_B = (d_out/r)^b,
        # folded into the operator-norm radius so the merged product cap stays η:
        #   ρ = η / (c_A·σmax(B) + c_B·σmax(A)),  σmax(dA)=c_A·ρ,  σmax(dB)=c_B·ρ.
        # (0,0) is bit-identical to the protagonist (equal radius). Named rules are
        # points in (a,b): Keller (0, 1/2), Codex-rowspace (1/4, 1/2), MuP (1/2, 1/2).
        # The max(1,·) of Keller/MuP is inert for LoRA shapes (r<d_in, d_out>r always),
        # so it collapses to a fixed a — no separate clamp needed. Only the ratio
        # c_A/c_B matters (the product cap removes the common scale).
        self.cw_factor_a = float(cw_factor_a)
        self.cw_factor_b = float(cw_factor_b)

        # Q starts as identity → step 1 is plain Adam (no rotation), since the
        # eigenbasis must be built from gradients STRICTLY BEFORE the step it is
        # used in (Alg 3 updates L/R/Q after the weight step). First eigh seed
        # happens after step 1. Grams are zero-initialized (Alg 3 EMA).
        self._q_initialized = False
        # Diagonal-metric (Q/P) initial fill value — see cw_metric_init above.
        if self._metric_init_eps is not None:
            _minit_val = self._metric_init_eps          # explicit float ε → P₀=Q₀=εI
        elif self.cw_metric_init == "ones":
            _minit_val = 1.0
        elif self.cw_metric_init == "delta":
            _minit_val = self.delta if self.rdinv_delta is None else self.rdinv_delta
        else:  # "zero"
            _minit_val = 0.0
        self.pair_state = {}
        # precond="one-sided" (no decoupled r-side, not the eigh path): P_A, Q_B are pinned to I every step and
        # U_A, U_B are read only by precond_method="eigh", so all four slots of every pair alias ONE r x r identity
        # per (r, device) and the step skips their write-back (112 pairs x 4 x r^2 fp32 = 112 MB at r = 256).
        self._rr_slots_shared = (self.precond == "one-sided" and not self._rside_decoupled
                                 and self.precond_method != "eigh")
        _rr_shared = {}
        for i, (A, B) in enumerate(pairs):
            r, d_in = A.shape
            d_out = B.shape[0]
            eye = torch.eye(r, dtype=torch.float32, device=A.device)
            if self._rr_slots_shared:
                eye = _rr_shared.setdefault((r, A.device), eye)
            self.pair_state[i] = {
                'm_A': torch.zeros_like(A, dtype=torch.float32),   # momentum
                'm_B': torch.zeros_like(B, dtype=torch.float32),
                **({'gmean_A': torch.zeros_like(A, dtype=torch.float32),   # center_stats: EMA mean of g_A
                    'gmean_B': torch.zeros_like(B, dtype=torch.float32)}
                   if center_stats else {}),
                # SOAP second moments in the S⊗D eigenbasis. The D side is
                # diagonal, so its eigenbasis is the coordinate basis. Allocated
                # ONLY on the soap_v branch that writes them: they are model-sized,
                # checkpoint.py persists every pair_state key, and on a soap_v=False
                # run they are provably all-zero -- 45.1 MB of a 94.1 MB checkpoint
                # measured on a live r=16 job.
                # small (r) side: full r×r curvature, whitened via its eigenbasis.
                #
                # ── ONE BUFFER, TWO DIFFERENT OBJECTS. ───────────────────────
                # precond="factorwise": these are the FREE Kronecker factors
                # P_A, Q_B of Sigma_A ~ Q (x) P_A and Sigma_B ~ Q_B (x) P. They
                # are fitted, they are persistent EMA state, and — exactly like
                # the paper's p, q (`app:init`, eq:ours-klcoupling) — they carry
                # the (a P_A, a^-1 q) rescaling degeneracy, so they are held RAW
                # here and NORMALIZED to lambda_max = 1 where they are consumed.
                # Init is `RR_FREE_INIT_EPS · I` (an ε·I, NOT I): the
                # normalization maps it to exactly the identity metric on step 1
                # while leaving essentially no statistical prior, whereas a raw I
                # would inject an O(1) identity prior decaying only as beta2^t
                # (~100 steps at beta2=0.99). Decoupled from `cw_metric_init`,
                # which selects the DIAGONAL p, q init and admits values ("ones",
                # "zero") that are wrong here: 1.0 is the O(1) prior just
                # described, and 0.0 leaves lambda_max = 0 with no normalized
                # representative at all.
                # precond="product": the buffer instead holds C_B = BᵀPB and
                # C_A = AQAᵀ, which are NOT free factors — they are induced from
                # the already-normalized P, Q and the current A, B, so they are
                # true-scale relatively damped and never independently
                # normalized (`app:damping`). The product branch overwrites the
                # buffer from A, B every step, so its init value is inert; it is
                # kept zero-filled, as before.
                # precond="one-sided": pinned to exactly I every step; init inert.
                'P_A': (eye * RR_FREE_INIT_EPS if self.rr_factorwise else eye if self._rr_slots_shared
                        else torch.zeros((r, r), dtype=torch.float32, device=A.device)),
                'Q_B': (eye * RR_FREE_INIT_EPS if self.rr_factorwise else eye if self._rr_slots_shared
                        else torch.zeros((r, r), dtype=torch.float32, device=A.device)),
                # large side: diagonal curvature = EMA of per-column / per-row
                # gradient energy.
                'Q': torch.full((d_in,), _minit_val, dtype=torch.float32, device=A.device),
                'P': torch.full((d_out,), _minit_val, dtype=torch.float32, device=B.device),
                'U_A': eye if self._rr_slots_shared else eye.clone(),
                'U_B': eye if self._rr_slots_shared else eye.clone(),
                'step': 0,
            }
            if self.soap_v:
                st_i = self.pair_state[i]
                st_i['v_A'] = torch.zeros_like(A, dtype=torch.float32)
                st_i['v_B'] = torch.zeros_like(B, dtype=torch.float32)

        # ── Pre-polar (H) dump: OFF unless dump_pre_polar_every > 0. ─────────
        # Writes the matrices handed to msign — zA/zB at the _polar_ns_guarded
        # call sites — so the approximate-LMO scores in
        # lora_playground.lmo_diagnostics can be computed OFFLINE on the
        # matrices this optimizer actually forms. Nothing about the update
        # changes; the dump reads zA/zB and returns.
        self.dump_pre_polar_every = int(dump_pre_polar_every or 0)
        self.dump_pre_polar_dir = str(dump_pre_polar_dir) if dump_pre_polar_dir else None
        # Stored as same-named attributes so `optimizer_config_dict` records them —
        # they select WHICH pairs were dumped, so a dump artifact is not
        # interpretable without them. `test_optimizer_config_dict` enforces the
        # convention; these two were the only __init__ params missing it.
        self.dump_pre_polar_pairs = dump_pre_polar_pairs
        self.dump_pre_polar_max_pairs = int(dump_pre_polar_max_pairs)
        if self.dump_pre_polar_every > 0 and not self.dump_pre_polar_dir:
            raise ValueError("dump_pre_polar_every > 0 requires dump_pre_polar_dir.")
        self._dump_pair_names = None
        self._dump_pair_idxs = None
        if self.dump_pre_polar_every > 0:
            names = [nm for _, _, nm in collect_lora_pairs_named(model, adapter_name)]
            if len(names) != len(pairs):
                # Fall back to positional labels rather than mislabelling a pair.
                names = [f"pair_{i}" for i in range(len(pairs))]
            self._dump_pair_names = names
            if dump_pre_polar_pairs:
                wanted = [s.strip() for s in str(dump_pre_polar_pairs).split(",") if s.strip()]
                sel = [i for i, nm in enumerate(names) if any(w in nm for w in wanted)]
                if not sel:
                    raise ValueError(
                        f"dump_pre_polar_pairs={dump_pre_polar_pairs!r} matched no LoRA "
                        f"pair; available names include {names[:4]}")
            else:
                # Evenly-spaced stride over all pairs: spans early/late layers and
                # both projection shapes without hand-listing module names.
                k = max(1, min(int(dump_pre_polar_max_pairs), len(names)))
                step_i = max(1, len(names) // k)
                sel = list(range(0, len(names), step_i))[:k]
            self._dump_pair_idxs = set(sel)
            os.makedirs(self.dump_pre_polar_dir, exist_ok=True)

    @staticmethod
    def _sym(M):
        return 0.5 * (M + M.transpose(-2, -1))

    def _maybe_dump_pre_polar(self, step, global_idxs, zA, zB):
        """Save the pre-msign matrices for the selected pairs at this step.

        ``global_idxs`` maps the leading axis of ``zA``/``zB`` to pair indices
        (the shape group's ``idxs``); pass ``[i]`` with 3-D single-pair tensors
        from the per-pair path. One ``.pt`` per (step, pair) holding fp32 zA/zB —
        fp32 because the rho scores this feeds are ratios near 1 and fp16's ~3
        decimal digits would sit on top of the differences being measured.
        """
        if self.dump_pre_polar_every <= 0 or not self._dump_pair_idxs:
            return
        if step % self.dump_pre_polar_every != 0:
            return
        for local, gi in enumerate(global_idxs):
            if gi not in self._dump_pair_idxs:
                continue
            name = self._dump_pair_names[gi]
            path = os.path.join(
                self.dump_pre_polar_dir,
                f"step{int(step):07d}_pair{int(gi):03d}.pt")
            torch.save({
                "step": int(step),
                "pair_index": int(gi),
                "pair_name": name,
                "zA": zA[local].detach().to(torch.float32).cpu(),
                "zB": zB[local].detach().to(torch.float32).cpu(),
                "optimizer_hparams": {
                    "lr": self.param_groups[0]["lr"],
                    "delta": self.delta,
                    "beta1": self.beta1,
                    "curvature_beta": self.curvature_beta,
                    "precond_method": self.precond_method,
                    "polar_method": self.polar_method,
                    "ns_steps": self.ns_steps,
                    "cw_picard_iters": self.cw_picard_iters,
                    "diag_metric": self.diag_metric,
                },
            }, path)

    def _rdinv(self, x, partner_trace=None):
        """Relative-damped inverse-sqrt of a nonneg tensor along its last dim.
        The damping floor's REFERENCE SCALE is what the variant selects:

          "A" (shipped/paper): (x/x_max + δ)^{-1/2}  — floor δ·x_max (op-norm).
          "B" (raw/unbiased KL gauge): (x + δ·x_max)^{-1/2}  — same op-norm floor,
              raw representation (= A·x_max^{-1/2}; diverges from A only via the slow
              Q/P EMA, which carries the partner factor's time-varying max).
          "VN" (von Neumann = matrix Adafactor): (x + δ·Tr(partner))^{-1/2}  — floor
              δ·Tr(partner), the trace-scaled projection of Wu Lin et al. Table 2
              (S_a = E[GGᵀ]/Tr(S_b)). Needs ``partner_trace`` (the partner factor's
              diagonal sum, a per-pair scalar); falls back to the op-norm floor if
              absent (non-diagonal whitening paths, which VN does not target).

        Returns ones where x_max≈0 (uninitialized factor → no whitening; the
        Frobenius rescale then yields a plain momentum step). NOTE: δ is NOT
        comparable across variants — for A/B it is relative to the op-norm, for VN
        relative to the trace, so VN's floor is ~Tr/x_max larger at the same δ."""
        v = self.rdinv_variant
        d = self.delta if self.rdinv_delta is None else self.rdinv_delta
        xmax = x.amax(dim=-1, keepdim=True)
        if v == "B":
            out = (x + d * xmax).clamp_min(1e-30).rsqrt()
        elif v == "VN":
            if partner_trace is None:
                out = (x + d * xmax).clamp_min(1e-30).rsqrt()
            else:
                out = (x + d * partner_trace).clamp_min(1e-30).rsqrt()
        else:  # "A" — shipped / paper protagonist
            out = (x / xmax.clamp_min(1e-30) + d).rsqrt()
        return torch.where(xmax < 1e-30, torch.ones_like(out), out)

    def _rdinv_side(self, idxs, side, x, partner_trace=None):
        """The step's D^-1/2 on one shape group's d side ("A": Q, "B": P): `_rdinv` here;
        LowRankCurvatureWhitenLoRA overrides it for lowrank_floor_ref="lambda_max"."""
        return self._rdinv(x, partner_trace=partner_trace)

    # LowRankCurvatureWhitenLoRA lowrank_dside_power=0.5 (see `_dside_diag` there); off for every other class.
    _dside_half = False

    def _dside_diag(self, Q_isqrt, P_isqrt):
        """The d-side diagonals the direction's whiten / unwhiten apply: D^-1/2 here (the same tensors)."""
        return Q_isqrt, P_isqrt

    def _cw_diag_record(self, *, A_post, B_post, A_pre, B_pre, dA, dB,
                        lr, rho, sigma_A, sigma_B, sigma_WA, sigma_WB):
        """Diagnostics for one curvature-whiten step.

        Factor diagnostics are computed after applying the update, matching the
        historical KL logging location. Product-step diagnostics use the
        pre-step factors because they describe the actual just-applied update
        map: B dA + dB A + dB dA.
        """
        rec = factor_diagnostics(A_post, B_post)
        rec.update(_finite_step_product_diagnostics(A_pre, B_pre, dA, dB))
        lr_f = float(lr)
        tangent = rec.get("tangent_step_norm", float("nan"))
        finite = rec.get("finite_step_norm", float("nan"))
        rec.update({
            "norm_dA": float(dA.detach().to(torch.float32).norm()),
            "norm_dB": float(dB.detach().to(torch.float32).norm()),
            "cw_rho": float(rho),
            "cw_sigma_A": float(sigma_A),
            "cw_sigma_B": float(sigma_B),
            "cw_sigma_WA": float(sigma_WA),
            "cw_sigma_WB": float(sigma_WB),
            "product_tangent_over_lr": float(tangent / max(lr_f, 1e-30)),
            "branch_A_over_lr": float(rec.get("branch_A_norm", float("nan")) / max(lr_f, 1e-30)),
            "branch_B_over_lr": float(rec.get("branch_B_norm", float("nan")) / max(lr_f, 1e-30)),
            "product_finite_over_lr": float(finite / max(lr_f, 1e-30)),
        })
        return rec

    @torch.no_grad()
    def _apply_step_schedule(self):
        """Rescale this step's (dA, dB) by one global m_t so the chosen statistic of the
        per-pair merged step hits the schedule (see cw_step_schedule)."""
        stat, st_, S_ = self._step_schedule
        t = float(self.pair_state[0]['step'])
        if t < st_[0]:
            # before the schedule's first entry the step is left as PoLoRA formed it
            self._sched_buf = []
            self._last_step_schedule = {"step": int(t), "stat": stat, "target": None,
                                        "unscaled": None, "multiplier": 1.0}
            return
        if t <= st_[0]:
            target = S_[0]
        elif t >= st_[-1]:
            target = S_[-1]
        else:
            k = next(k for k in range(1, len(st_)) if st_[k] >= t)
            w = (t - st_[k - 1]) / (st_[k] - st_[k - 1])
            target = (1.0 - w) * S_[k - 1] + w * S_[k]
        norms = torch.cat([n.reshape(-1) for _, _, _, n in self._sched_buf])
        if stat == "each":
            # every pair's merged step is rescaled to the target on its own; the logged
            # multiplier and unscaled size are the medians over pairs
            cur = float(norms.median())
            m = target / max(cur, 1e-30)
            for idxs, dA, dB, n in self._sched_buf:
                mj = target / n.reshape(-1).clamp_min(1e-30)
                for j, i in enumerate(idxs):
                    A_, B_ = self.pairs[i]
                    A_.add_((float(mj[j]) - 1.0) * dA[j].to(dtype=A_.dtype, device=A_.device))
                    B_.add_((float(mj[j]) - 1.0) * dB[j].to(dtype=B_.dtype, device=B_.device))
            self._sched_buf = []
            self._last_step_schedule = {"step": int(t), "stat": stat, "target": target, "unscaled": cur,
                                        "multiplier": m, "unscaled_min": float(norms.min()),
                                        "unscaled_max": float(norms.max())}
            return
        cur = float(norms.median()) if stat == "median" else float(norms.square().sum().sqrt())
        m = target / max(cur, 1e-30)
        for idxs, dA, dB, _ in self._sched_buf:
            for j, i in enumerate(idxs):
                A_, B_ = self.pairs[i]
                A_.add_((m - 1.0) * dA[j].to(dtype=A_.dtype, device=A_.device))
                B_.add_((m - 1.0) * dB[j].to(dtype=B_.dtype, device=B_.device))
        self._sched_buf = []
        self._last_step_schedule = {"step": int(t), "stat": stat, "target": target,
                                    "unscaled": cur, "multiplier": m}

    @torch.no_grad()
    def _rebalance_pairs(self):
        """Re-factor every pair into the balanced gauge (see cw_rebalance_every)."""
        from .utils import balance_lora_pair
        n_bal, max_err = 0, 0.0
        for i, (A, B) in enumerate(self.pairs):
            st = self.pair_state[i]
            out = balance_lora_pair(A, B, st['m_A'], st['m_B'])
            if out["balanced"]:
                n_bal += 1
                max_err = max(max_err, out["rel_err_BA"])
                for k in [k for k in st if k.startswith('v_sigma')]:
                    del st[k]
        self._last_rebalance = {"step": int(self.pair_state[0]['step']),
                                "n_balanced": n_bal, "n_pairs": len(self.pairs),
                                "max_rel_err_BA": max_err}

    @torch.no_grad()
    def step(self, closure=None):
        self._validate_factorwise_shadow_config()
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        cb = self.curvature_beta
        b1, eps = self.beta1, self.eps
        pairs = self.pairs
        n = len(pairs)

        # Require grads, then bump the (uniform) step counter for every pair.
        for A, B in pairs:
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for CurvatureWhitenLoRA update.")
        for i in range(n):
            self.pair_state[i]['step'] += 1
        if self.cw_rside_switch_step is not None:
            switched = int(self.pair_state[0]['step']) > self.cw_rside_switch_step
            if switched and not self._rside_switched:
                self._rside_marker_pending = True    # cleared inside the one-sided branch
            self._rside_switched = switched
        if self.cw_rside_switch_step is not None or self._rside_decoupled:
            # [cw_rside] marker: on this instance's first step (so a resumed branch proves its
            # branch), whenever (p_d, p_e) changes, and every 25 steps of a ramp.
            self._rr_t = int(self.pair_state[0]['step'])
            pp = self._rr_p()
            ramping = 0.0 < pp[0] < 0.5
            if self._rr_prev_p is None or pp != self._rr_prev_p or (ramping and self._rr_t % 25 == 0):
                self._rr_marker_pending = True
            self._rr_prev_p = pp

        # The per-pair Kronecker/eigenbasis update, run either as a grouped
        # batched pass (default — one set of bmm/batched-NS/batched-σ_max per
        # shape group) or a reference per-pair loop. Both use the SAME blessed
        # primitives (spectral.sigma_max_power_iter_batched + _newton_schulz_batched),
        # so they agree to batched-vs-looped float reduction order
        # (tests/test_curvature_whiten_batched.py); the grouped pass is the fast one.
        self._last_cw_diag_records = []
        self._last_cw_shadow_batches = []
        self._last_cw_heldout_directions = {}
        _timer = getattr(self, "_step_timer", None)
        if _timer: _timer.start("cw_pairstep")
        if self.cw_mfro_gram_resync:
            self._mfro_gram_sync()
        if self.cw_mfro_s_every > 1:
            self._mfro_s_alloc()
            self._mfro_reuse = bool(self._mfro_s_ready
                                    and int(self.pair_state[0]['step']) % self.cw_mfro_s_every != 0)
        if getattr(self, "cw_stacked_state", False):
            self._stk_check()
        if self._step_compiled is not None:
            self._cw_apply_grouped_compiled(lr, cb, b1, eps)
        else:
            self._cw_apply_grouped(lr, cb, b1, eps)
        if self.cw_mfro_s_every > 1 and not self._mfro_reuse:
            self._mfro_s_ready = True
        if _timer: _timer.stop()
        if self._step_schedule is not None:
            self._apply_step_schedule()
        if self.cw_rebalance_every and self.pair_state[0]['step'] % self.cw_rebalance_every == 0:
            if _timer: _timer.start("cw_rebalance")
            self._rebalance_pairs()
            if _timer: _timer.stop()

        # ── Refresh the eigenbasis for the NEXT step. First refresh = ONE eigh
        # to seed Q (Alg 4 init); thereafter ONE warm-started power-iteration +
        # QR step (Alg 4: Q ← QR(L@Q)), every `precond_refresh_every`, batched
        # across pairs. eigh is too slow to run per refresh in production (~8× the
        # QR cost at r=256); the step's eigenvalues come from the cheap Rayleigh
        # diagonal above, not a fresh eigh.
        #
        # THIS IS THE ONLY READER OF `self.precond_refresh_every` IN THIS CLASS,
        # and the `precond_method == "eigh"` conjunct below is what makes the knob
        # dead in production: production runs precond_method="gram_ns", whose
        # branch in _cw_apply_grouped rebuilds S^{-1/2} from the current Gram every
        # step and never stores a Q, so this whole block is skipped and
        # `precond_refresh_every` has no effect (ditto "higham"). A stale
        # preconditioner exists ONLY on the "eigh" path. ──────────────────────
        step_count = self.pair_state[0]['step']
        if self.precond_method == "eigh" and (
                (not self._q_initialized) or (step_count % self.precond_refresh_every == 0)):
            if _timer: _timer.start("cw_refresh")
            PA_stack = torch.stack([self.pair_state[i]['P_A'] for i in range(n)])
            QB_stack = torch.stack([self.pair_state[i]['Q_B'] for i in range(n)])
            if not self._q_initialized:
                UA = torch.linalg.eigh(self._sym(PA_stack))[1]
                UB = torch.linalg.eigh(self._sym(QB_stack))[1]
                self._q_initialized = True
            else:
                UA_prev = torch.stack([self.pair_state[i]['U_A'] for i in range(n)])
                UB_prev = torch.stack([self.pair_state[i]['U_B'] for i in range(n)])
                UA = torch.linalg.qr(PA_stack @ UA_prev)[0]
                UB = torch.linalg.qr(QB_stack @ UB_prev)[0]
            for i in range(n):
                self.pair_state[i]['U_A'] = UA[i]
                self.pair_state[i]['U_B'] = UB[i]
            if _timer: _timer.stop()

        # Tier-1 factor diagnostics (shared library): balance_resid /
        # stable_rank / σ_max, emitted as one `optim_step` event at the
        # diagnostics cadence. kl-shampoo (this class) previously logged no
        # optimizer-internal diagnostics, so the balance ↔ σ_max-fragility link
        # was un-instrumented on exactly the optimizer that NaNs via σ_max
        # under-estimation. Pure (A, B) function — see lora_playground.optim_diagnostics.
        if self.log_basic_diagnostics and step_count % self.diagnostics_every == 0:
            records = self._last_cw_diag_records
            if not records:
                records = [factor_diagnostics(A, B) for (A, B) in self.pairs]
            _emit_optim_diagnostics(step_count, records)
        if self._last_cw_shadow_batches:
            heldout_keys = tuple(
                key
                for key in self._last_cw_shadow_batches[0]
                if key.startswith("shadow_heldout_predicted_loss_change_")
            )
            _emit_batched_optim_diagnostics(
                step_count,
                self._last_cw_shadow_batches,
                event="cw_shadow_step",
                metadata={
                    "fresh_semantics": "P_A/Q_B include g_t using Q_(t-1),P_(t-1); Q/P history unchanged",
                    "identity_semantics": "P_A=Q_B=I with factorwise Q/P history; not a one-sided trajectory",
                    "small_slot_semantics": (
                        "direct equal-microbatch P_A/Q_B moments using stored lagged "
                        "Q/P; no EMA blend and not a coherent centered full-metric optimizer"
                    ),
                },
                sum_keys=heldout_keys,
            )

    # ── Opt-in compiled step ────────────────────────────────────────────────
    # None = the eager step (the default; nothing below runs). enable_step_compile
    # sets it to torch.compile(self._cw_apply_grouped): one traced graph for the
    # whole per-group update, removing the per-op Python dispatch that dominates
    # small shapes (the CE LoRA toy). The step counter, the eigh refresh, the
    # rebalance, the diagnostics and the low-rank refresh stay eager in step().
    _step_compiled = None
    # Static-step compiled mode (enable_step_compile(static_step=...)): the step counter value the
    # traced body sees; None = read the real counter (eager, and the non-static compiled step).
    _graph_step = None
    _static_step = False
    _compile_cudagraphs = False
    # Balance probe capture (lora_playground/balance_probe.py): None = off (the default; nothing below reads or
    # writes it). Set to a dict before an EAGER step and _cw_apply_grouped fills {pair index: entry} with the
    # pre-polar matrices zA, zB and the conditioners the step used (_balance_capture_conds). Read-only on the
    # update: every captured tensor is a clone, so the step is bitwise unchanged.
    _balance_capture = None

    def _balance_capture_conds(self, idxs, whA, whB, Q_isqrt, P_isqrt, small_side, inn):
        """Fill the capture with each pair's conditioners: L_A = whA(I_r) (r x r, A's left), R_B = whB(I_r) (r x r,
        B's right), q = Q^-1/2 (d_in, A's right), p = P^-1/2 (d_out, B's left), and for a low-rank d side
        (LowRankCurvatureWhitenLoRA) the per-pair (U_A, K_A^-1/2 - 1, U_B, K_B^-1/2 - 1) of N = I + U (K^-1/2 - I) Uᵀ.
        Paths whose direction is not L Phi(L M R) R with these maps are marked unsupported."""
        why = ("soap_v" if self.soap_v else "flat_outer" if self.flat_outer else "no polar" if not self.use_polar
               else "small_side" if small_side else "innovation" if inn is not None
               else "picard_iters>1" if self.cw_picard_iters > 1 else None)
        n, r = len(idxs), self.pairs[idxs[0]][0].shape[0]
        lowrank = self._lowrank_group(idxs) if (self.diag_metric and why is None) else None
        if why is None:
            dev = Q_isqrt.device
            eye = torch.eye(r, dtype=torch.float32, device=dev).expand(n, r, r).contiguous()
            LA, RB = whA(eye), whB(eye)
        for j, i in enumerate(idxs):
            ent = self._balance_capture.setdefault(i, {})
            if why is not None:
                ent["unsupported"] = why
                continue
            ent.update(L_A=LA[j].detach().clone(), R_B=RB[j].detach().clone(), q=Q_isqrt[j].detach().clone(),
                       p=P_isqrt[j].detach().clone(), lowrank=None)
            if lowrank is not None:
                UA, _, kA = lowrank["A"]
                UB, _, kB = lowrank["B"]
                ent["lowrank"] = tuple(x[j].detach().clone() for x in (UA, kA, UB, kB))

    def enable_step_compile(self, mode=None, fullgraph=False, backend="inductor", dynamic=None,
                            static_step=None, cuda_graph=False):
        """Compile the per-step numeric body (`_cw_apply_grouped`).

        Differences from the eager step, all confined to the compiled path:
          * the lr enters as a float32 tensor (a python float, or a per-pair vector
            from an object with `as_tensor(device)`), so a changing schedule does
            not recompile;
          * the non-finite polar fallback is branch-free (`_polar_ns_guarded`);
          * eager prefill of anything the trace cannot hold (`_compile_prefill`).
        Inductor fuses elementwise chains, so results agree with the eager step to
        float rounding, not bitwise. Off by default; call once after construction
        and after any checkpoint load (a load replaces the state tensors the
        compiled graph was built on).

        static_step (default: on for the CUDA-graph modes "reduce-overhead" /
        "max-autotune"): the trace never reads the step counter, so ONE graph serves
        every step and a CUDA graph is recorded once and replayed, rather than
        re-recorded per counter value. The counter only gates host-side work
        (optimizer diagnostics, pre-polar dumps, the factorwise shadow); a step on
        which any of that is due, or on which a balance capture is armed, runs the
        eager body instead (`_compiled_step_needs_eager`). Configs whose traced math
        would read the counter or store graph outputs across steps are refused
        (`_static_step_unsupported`).

        cuda_graph: the static step is captured into a torch.cuda.CUDAGraph and replayed (`_cg_step`); the compile
        mode is then the Inductor default (the manual graph replaces reduce-overhead's graph trees, which cannot
        nest in a capture). Refused where the traced body reads host state that changes between steps
        (`_cuda_graph_unsupported`)."""
        if getattr(self, "head_split_msign", "off") != "off":
            raise ValueError("head_split_msign is eager-only: the compiled optimizer step is not supported "
                             "(run with STEP_COMPILE_MODE=off / no --step_compile).")
        if getattr(self, "head_block_base", "off") != "off":
            raise ValueError("head_block_base is eager-only: the compiled optimizer step is not supported "
                             "(run with STEP_COMPILE_MODE=off / no --step_compile).")
        if cuda_graph:
            why = self._cuda_graph_unsupported()
            if why:
                raise ValueError(f"cuda_graph compiled optimizer step does not support {why}")
            mode = None if mode in ("reduce-overhead", "max-autotune") else mode
            static_step = True
        cudagraphs = mode in ("reduce-overhead", "max-autotune")
        self._static_step = cudagraphs if static_step is None else bool(static_step)
        if self._static_step:
            why = self._static_step_unsupported()
            if why:
                raise ValueError(f"static-step compiled optimizer step does not support {why}")
        self._cuda_graph = bool(cuda_graph)
        self._cg_drop()
        self._cg_warm = set()
        self._step_compiled = torch.compile(self._cw_apply_grouped, mode=mode, fullgraph=fullgraph,
                                            backend=backend, dynamic=dynamic)
        self._compile_reset()
        self._compile_warm = False
        self._compile_mode = mode
        self._compile_cudagraphs = cudagraphs
        return self

    def _static_step_unsupported(self):
        """Reason a static-step (step-counter-free) trace would change the update, or None.
        Bias correction 1/(1 - b^t) is the only counter-dependent number in the traced math;
        cw_nesterov does not use it. The others store per-step tensors on the host side."""
        checks = (
            (self.soap_v, "soap_v (bias-corrected second moment)"),
            (not self.cw_nesterov, "cw_nesterov=False (bias-corrected momentum)"),
            (self.kl_coupled and self.center_stats, "center_stats (counter-dependent centering)"),
            (self.cw_solved_rho, "cw_solved_rho (stores v_L by reassignment)"),
            (self._step_schedule is not None, "cw_step_schedule (host-side buffer of step tensors)"),
            (getattr(self, "lowrank_innovation", "off") == "previous", "lowrank_innovation='previous'"),
            (getattr(self, "dump_stream_dir", None), "dump_stream_dir"),
            (os.environ.get("LORA_SMAX_DEBUG") == "1", "LORA_SMAX_DEBUG=1"),
        )
        bad = [why for cond, why in checks if cond]
        return ", ".join(bad) or None

    def _cuda_graph_unsupported(self):
        """Reason a captured step would replay stale host state, or None. The graph holds every address the body
        reads (stacked state: the factors, grads and momenta are fixed buffers) and every python value it was traced
        with; the configs below change one of those between steps."""
        checks = (
            (not getattr(self, "cw_stacked_state", False), "cw_stacked_state off (the pair grads are not fixed buffers)"),
            (getattr(self, "_sk_batched", False), "sketch_batched (a per-step slot index in the trace)"),
            (getattr(self, "_pq_on", False), "lowrank_floor_ref='prequential'"),
            (getattr(self, "_lf_on", False), "lowrank_floor_ref='lambda_max'"),
            (getattr(self, "_hb_on", False), "head_block_base"),
            (getattr(self, "_rsw_on", False), "cw_rside_whiten"),
            (getattr(self, "cw_rside_switch_step", None) is not None, "cw_rside_switch (a per-step ramp)"),
            (getattr(self, "_rside_decoupled", False), "cw_rside_estimator / cw_rside_direction"),
            (int(os.environ.get("WORLD_SIZE", "1")) > 1, "DDP"),
        )
        bad = [why for cond, why in checks if cond]
        return ", ".join(bad) or None

    # cuda_graph state: the captured graphs per control-flow key (`_cg_key`; empty = capture on the next plain
    # step of that key), their memory pool (kept across re-captures) and the keys whose compiled variant has run
    # ungraphed once since enable_step_compile.
    _cuda_graph = False
    _cg = None
    _cg_pool = None
    _cg_warm = frozenset()

    def _cg_drop(self):
        """Something the graphs were captured on may have changed (a refresh, a checkpoint load, an eager body):
        re-capture on the next plain step of each key."""
        self._cg = {}

    def _cg_key(self):
        """The host-side control flow the traced step branches on: cw_mfro_s_every's reuse step (merged-rule
        Grams and s skipped) vs recompute step. One graph is held per key, so alternating steps only replay."""
        return bool(self._mfro_reuse)

    def _cg_body(self, lr_t, cb, b1, eps):
        self._graph_step = -1          # the trace never reads the counter (see enable_step_compile)
        try:
            self._step_compiled(lr_t, cb, b1, eps)
        finally:
            self._graph_step = None
        for g in self._stk.values():
            g["gA"].zero_(); g["gB"].zero_()

    def _cg_step(self, lr_t, cb, b1, eps):
        """The static compiled step through the manual CUDA graph. The first plain step after enable_step_compile
        runs ungraphed (compile, Triton first launches, cuBLAS workspace: none of it can run under capture); the
        next one is captured -- capture records without running, so it is then replayed -- and every later plain
        step only replays. lr_t is the persistent `_lr_buf`, refilled outside the graph."""
        key = self._cg_key()
        if self._cg is None:
            self._cg = {}
        g = self._cg.get(key)
        if g is None:
            if key not in self._cg_warm:      # this key's compiled variant (a dynamo guard on the key) first runs here
                self._cg_body(lr_t, cb, b1, eps)
                self._cg_warm = set(self._cg_warm) | {key}
                return
            if self._cg_pool is None:
                self._cg_pool = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self._cg_pool):
                self._cg_body(lr_t, cb, b1, eps)
            self._cg[key] = g
        g.replay()

    def _compiled_step_needs_eager(self):
        """Static-step mode: whether THIS step must run the eager body, because host-side
        work keyed on the step counter is due (the counter was already bumped)."""
        t = int(self.pair_state[0]['step'])
        if self.log_basic_diagnostics and t % self.diagnostics_every == 0:
            return True
        if self.log_heavy_diagnostics and self.precond == "factorwise" and t % self.diagnostics_every == 0:
            return True
        if self.dump_pre_polar_every > 0 and self._dump_pair_idxs and t % self.dump_pre_polar_every == 0:
            return True
        return self._balance_capture is not None

    def _mark_static(self):
        """CUDA graphs replay only when every tensor the graph mutates has a fixed
        address: the factors and the optimizer state are updated in place, so mark
        them static (the grads, new every step, are zeroed outside the graph)."""
        for A, B in self.pairs:
            torch._dynamo.mark_static_address(A)
            torch._dynamo.mark_static_address(B)
        for st in self.pair_state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    torch._dynamo.mark_static_address(v)
        for store in getattr(self, "_lr_store", {}).values():
            for v in store.values():
                if isinstance(v, torch.Tensor):
                    torch._dynamo.mark_static_address(v)
        for g in getattr(self, "_stk", {}).values():
            for v in g.values():
                torch._dynamo.mark_static_address(v)
        if getattr(self, "grad_scale_buf", None) is not None:
            torch._dynamo.mark_static_address(self.grad_scale_buf)
        for g in getattr(self, "_mfro_grams", {}).values():
            for v in g.values():
                torch._dynamo.mark_static_address(v)
        for g in getattr(self, "_mfro_s", {}).values():
            for v in g.values():
                torch._dynamo.mark_static_address(v)
        for v in getattr(self, "_fold_amax", {}).values():
            torch._dynamo.mark_static_address(v)
        for b in getattr(self, "_sk_bufs", {}).values():
            for v in b.values():
                torch._dynamo.mark_static_address(v)
        for v in (self.merged_fro_floor_hits, self.merged_fro_steps, getattr(self, "_lr_buf", None)):
            if isinstance(v, torch.Tensor):
                torch._dynamo.mark_static_address(v)

    # cw_mfro_gram_resync (LowRankCurvatureWhitenLoRA): running BᵀB, AAᵀ per shape group for merged_fro_step's
    # `state`, re-formed exactly from the factors every `cw_mfro_gram_resync` steps (and whenever missing).
    # The dict is a plain instance attribute (set in LowRankCurvatureWhitenLoRA.__init__): dynamo cannot trace a
    # __dict__.setdefault, and the resulting graph break ran the whole compiled step eagerly.
    cw_mfro_gram_resync = 0

    # cw_mfro_s_every m (LowRankCurvatureWhitenLoRA): the merged rule's W-side Grams and s run on steps t % m == 0
    # only; in between the update is -(s_last lr_t / ||W_A||) W_A (B: LoRA+ multiplier), s_last = s / lr of the
    # last recompute step per pair (`_mfro_s`, fixed buffers), ||W|| from one reduction over W. The decision is
    # host-side (`_mfro_reuse`, set in step() from the counter), so the traced step holds two variants and the
    # CUDA graph two graphs (`_cg_key`). On reuse steps the running BᵀB, AAᵀ (cw_mfro_gram_resync) are not
    # advanced: the advance needs the step's cross Grams Bᵀ dB, dA Aᵀ, which are what the reuse skips. The state
    # then lags the factors by the reuse steps' increments until the next exact resync; recompute steps still add
    # their own exact increment (the formula uses only that step's s and Grams).
    cw_mfro_s_every = 1
    _mfro_reuse = False
    _mfro_s_ready = False

    def _mfro_s_alloc(self):
        """Host-side: per shape group, the fixed s / lr and floor-flag buffers (allocated once)."""
        if self._mfro_s:
            return
        dev = self.pairs[0][0].device
        groups = {}
        for i, (A, B) in enumerate(self.pairs):
            groups.setdefault((A.shape[1], B.shape[0]), []).append(i)
        for idxs in groups.values():
            self._mfro_s[tuple(idxs)] = {"s": torch.zeros(len(idxs), device=dev),
                                         "hit": torch.zeros(len(idxs), dtype=torch.bool, device=dev)}

    def _mfro_s_store(self, idxs, s, hit, lr):
        """Recompute step: keep s / lr (lr-free, so reuse steps follow the schedule) and the floor flag."""
        b = self._mfro_s[tuple(idxs)]
        if isinstance(lr, torch.Tensor):
            b["s"].copy_(torch.where(lr > 0, s / lr.clamp_min(torch.finfo(torch.float32).tiny), torch.zeros_like(s)))
        else:
            b["s"].copy_(s / lr if lr > 0 else torch.zeros_like(s))
        b["hit"].copy_(hit)

    def _mfro_s_reuse_step(self, idxs, WA, WB, lr):
        """Reuse step: dA = -(s_last lr / ||W_A||) W_A, dB = -(s_last lr lora_plus / ||W_B||) W_B; a zero W takes
        no step on that factor (as merged_fro_step_wgram)."""
        tiny = torch.finfo(torch.float32).tiny
        b = self._mfro_s[tuple(idxs)]
        s = b["s"] * lr
        WA, WB = WA.float(), WB.float()
        nA = torch.linalg.vector_norm(WA, dim=(-2, -1))
        nB = torch.linalg.vector_norm(WB, dim=(-2, -1))
        iA = torch.where(nA > 0, 1.0 / nA.clamp_min(tiny), torch.zeros_like(nA))
        iB = torch.where(nB > 0, self.lora_plus_multiplier / nB.clamp_min(tiny), torch.zeros_like(nB))
        return -(s * iA).view(-1, 1, 1) * WA, -(s * iB).view(-1, 1, 1) * WB, s, b["hit"]

    MFRO_DUMP_LAGS = (2, 4, 8)
    MFRO_DUMP_PROBES = (4, 8, 16)

    @torch.no_grad()
    def _mfro_s_dump(self, idxs, A, B, WA, WB, s, hit, lr):
        """LORA_DUMP_MFRO_S diagnostic (eager only): one JSON line per shape group per step with, per pair, the
        rule's s and floor flag, ||W_A||, ||W_B||, the merged-norm terms t1 = ||B dA||², t2 = ||dB A||²,
        t3 = <B dA, dB A> (all re-formed here in fp32 from the factors and W), s_check (s recomputed from them),
        and for each m in MFRO_DUMP_LAGS the t1, t2 with BᵀB, AAᵀ taken from step t0 = the last step with
        t % m == 0 (t3 and the W Grams stay fresh); the diagonal-rule terms (S1) and the Hutchinson terms (S2) below."""
        A, B, WA, WB = A.float(), B.float(), WA.float(), WB.float()
        t = int(self.pair_state[idxs[0]]['step'])
        lp, sc = float(self.lora_plus_multiplier), self.cw_merged_lora_scale
        lr_v = lr.item() if isinstance(lr, torch.Tensor) else float(lr)
        nA = WA.flatten(-2).norm(dim=-1).clamp_min(torch.finfo(torch.float32).tiny)
        nB = WB.flatten(-2).norm(dim=-1).clamp_min(torch.finfo(torch.float32).tiny)
        dA, dB = WA / nA.view(-1, 1, 1), lp * WB / nB.view(-1, 1, 1)
        BtB, AAt = B.transpose(-2, -1) @ B, A @ A.transpose(-2, -1)
        dAdAt, dBtdB = dA @ dA.transpose(-2, -1), dB.transpose(-2, -1) @ dB
        t3 = ((B.transpose(-2, -1) @ dB) * (dA @ A.transpose(-2, -1))).sum((-2, -1))
        t1, t2 = (BtB * dAdAt).sum((-2, -1)), (dBtdB * AAt).sum((-2, -1))
        nrm = sc * (t1 + t2 + 2 * t3).clamp_min(0).sqrt()
        floor = MERGED_FRO_FLOOR_FRAC * sc * (t1.clamp_min(0).sqrt() + t2.clamp_min(0).sqrt())
        rec = {"step": t, "pairs": list(idxs), "lr": lr_v, "scale": sc, "floor_frac": MERGED_FRO_FLOOR_FRAC,
               "s": s.float().tolist(), "hit": hit.tolist(), "nA": nA.tolist(), "nB": nB.tolist(),
               "t1": t1.tolist(), "t2": t2.tolist(), "t3": t3.tolist(),
               "s_check": (lr_v / torch.maximum(nrm, floor)).tolist(), "lag": {}}
        # S1 (diagonal rule): each contraction by the product of the Grams' diagonals; off-diagonal mass fractions
        dg = lambda X: X.diagonal(dim1=-2, dim2=-1)
        BtdB, dAAt = B.transpose(-2, -1) @ dB, dA @ A.transpose(-2, -1)
        off = lambda X: ((X - torch.diag_embed(dg(X))).flatten(-2).norm(dim=-1) / X.flatten(-2).norm(dim=-1)
                         .clamp_min(torch.finfo(torch.float32).tiny))
        rec.update(t1d=(dg(BtB) * dg(dAdAt)).sum(-1).tolist(), t2d=(dg(dBtdB) * dg(AAt)).sum(-1).tolist(),
                   t3d=(dg(BtdB) * dg(dAAt)).sum(-1).tolist(), off_dAdAt=off(dAdAt).tolist(), off_BtB=off(BtB).tolist())
        # S2 (Hutchinson): M = B dA + dB A = L R, L = [B, dB], R = [dA; A]; ||M||² = tr(G_L G_R) and
        # ||MᵀM||_F² = tr((G_L G_R)²) with G_L = LᵀL, G_R = R Rᵀ (2r x 2r, from the six Grams); likewise for
        # B dA (tr((BᵀB dA dAᵀ)²)) and dB A (tr((dBᵀdB AAᵀ)²)). Plus one simulated draw of p Gaussian probes in
        # d_in space (p = MFRO_DUMP_PROBES, nested prefixes) estimating t1, t2, t3 with shared probes.
        GL = torch.cat([torch.cat([BtB, BtdB], -1), torch.cat([BtdB.transpose(-2, -1), dBtdB], -1)], -2)
        GR = torch.cat([torch.cat([dAdAt, dAAt], -1), torch.cat([dAAt.transpose(-2, -1), AAt], -1)], -2)
        tr2 = lambda X: (X * X.transpose(-2, -1)).sum((-2, -1))
        rec.update(trMM2=tr2(GL @ GR).tolist(), trMM2_1=tr2(BtB @ dAdAt).tolist(), trMM2_2=tr2(dBtdB @ AAt).tolist())
        g = torch.Generator(device=A.device).manual_seed(12345 + t)
        om = torch.randn(A.shape[-1], max(self.MFRO_DUMP_PROBES), generator=g, device=A.device)
        Bu, dBv = B @ (dA @ om), dB @ (A @ om)                       # (n, d_out, p)
        e1, e2, e3 = Bu.square().sum(-2), dBv.square().sum(-2), (Bu * dBv).sum(-2)   # (n, p)
        rec["hutch"] = {str(q): {"t1": e1[:, :q].mean(-1).tolist(), "t2": e2[:, :q].mean(-1).tolist(),
                                 "t3": e3[:, :q].mean(-1).tolist()} for q in self.MFRO_DUMP_PROBES}
        for m in self.MFRO_DUMP_LAGS:
            key = (tuple(idxs), m)
            c = self._mfro_dump_cache.get(key)
            if c is None or t % m == 0:
                c = self._mfro_dump_cache[key] = {"t0": t, "BtB": BtB.clone(), "AAt": AAt.clone()}
            rec["lag"][str(m)] = {"t0": c["t0"], "t1": (c["BtB"] * dAdAt).sum((-2, -1)).tolist(),
                                  "t2": (dBtdB * c["AAt"]).sum((-2, -1)).tolist()}
        with open(self._mfro_dump_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    @torch.no_grad()
    def _mfro_gram_sync(self):
        """Host-side, before the (possibly compiled) step: re-form each group's running BᵀB, AAᵀ from the
        pre-step factors, in place (fixed addresses for the CUDA graph) once they exist."""
        t = int(self.pair_state[0]['step'])
        if self._mfro_grams and t % self.cw_mfro_gram_resync != 0:
            return
        groups = {}
        for i, (A, B) in enumerate(self.pairs):
            groups.setdefault((A.shape[1], B.shape[0]), []).append(i)
        for idxs in groups.values():
            A = torch.stack([self.pairs[i][0].detach().float() for i in idxs])
            B = torch.stack([self.pairs[i][1].detach().float() for i in idxs])
            BtB, AAt = B.transpose(-2, -1) @ B, A @ A.transpose(-2, -1)
            g = self._mfro_grams.get(tuple(idxs))
            if g is None:
                self._mfro_grams[tuple(idxs)] = {"BtB": BtB, "AAt": AAt}
            else:
                g["BtB"].copy_(BtB); g["AAt"].copy_(AAt)

    def _compile_reset(self):
        """Drop eager caches held for the compiled step (LowRankCurvatureWhitenLoRA)."""
        return None

    def _fold_needs_eager(self):
        return False

    def _compile_prefill(self):
        """Eager work done before each compiled step. Base class: the merged-rule floor
        counters, allocated here rather than lazily inside the trace, so the graph
        updates one fixed buffer in place."""
        if self.cw_merged_fro and self.merged_fro_floor_hits is None:
            dev = self.pairs[0][0].device
            self.merged_fro_floor_hits = torch.zeros(len(self.pairs), device=dev)
            self.merged_fro_steps = torch.zeros(len(self.pairs), device=dev)

    def _cw_apply_grouped_compiled(self, lr, cb, b1, eps):
        dev = self.pairs[0][0].device
        static = getattr(self, "_static_step", False)
        if isinstance(lr, torch.Tensor):
            lr_t = lr
        elif hasattr(lr, "as_tensor"):
            lr_t = lr.as_tensor(dev)
        elif static:
            # one persistent buffer (a fill_ launch, no host-to-device copy of a new tensor); refilled only when the
            # lr moves (a constant schedule launches nothing ahead of the step)
            if getattr(self, "_lr_buf", None) is None:
                self._lr_buf = torch.zeros((), dtype=torch.float32, device=dev)
                self._lr_buf_val = None
            if getattr(self, "_lr_buf_val", None) != float(lr):
                self._lr_buf.fill_(float(lr))
                self._lr_buf_val = float(lr)
            lr_t = self._lr_buf
        else:
            lr_t = torch.tensor(float(lr), dtype=torch.float32, device=dev)
        self._compile_prefill()
        if not self._compile_warm or self._fold_needs_eager():
            # First step eager (same branch-free math): it creates the lazily-keyed state
            # (warm-start vectors) as ordinary tensors, which the graph then updates in place.
            self._cw_apply_grouped(lr_t, cb, b1, eps)
            self._compile_warm = True
            self._cg_drop()
            if self._compile_mode in ("reduce-overhead", "max-autotune"):
                self._mark_static()
            return
        if static and self._compiled_step_needs_eager():
            self._cw_apply_grouped(lr_t, cb, b1, eps)
            self._cg_drop()
            return
        if static and self._cuda_graph:
            if isinstance(lr, torch.Tensor) or hasattr(lr, "as_tensor"):
                raise ValueError("cuda_graph compiled step needs a python-float lr (a fresh tensor each step)")
            self._cg_step(lr_t, cb, b1, eps)
            return
        if static:
            if self._compile_cudagraphs:
                torch.compiler.cudagraph_mark_step_begin()
            self._graph_step = -1          # the trace never reads the counter (see enable_step_compile)
            try:
                self._step_compiled(lr_t, cb, b1, eps)
            finally:
                self._graph_step = None
        else:
            self._step_compiled(lr_t, cb, b1, eps)
        if getattr(self, "cw_stacked_state", False):
            for g in self._stk.values():
                g["gA"].zero_(); g["gB"].zero_()
        else:
            torch._foreach_zero_([p.grad for A, B in self.pairs for p in (A, B)])

    def _factor_scales(self, r, d_in, d_out):
        """Per-factor shape coefficients (c_A, c_B) from the (a, b) exponents.

        c_A = (r/d_in)^a (compression side), c_B = (d_out/r)^b (expansion side).
        (0,0) → (1, 1). Returns python floats (shape-derived, constant per group).
        """
        a, b = self.cw_factor_a, self.cw_factor_b
        c_A = 1.0 if a == 0.0 else (r / d_in) ** a
        c_B = 1.0 if b == 0.0 else (d_out / r) ** b
        return c_A, c_B

    def _smax_warm(self, M, states, key, n_warm=3):
        """Warm-started batched σ_max with per-pair v_init caching.

        M: (N, p, q); `states`: list of N pair-state dicts. Caches the converged
        top singular vector under `key` and reuses it as v_init next step. The
        top direction is near-stationary across a step (weights move slowly; the
        update direction is correlated step-to-step), so warm n_iters=3 ≈ cold
        n_iters=8 (tests/test_sigma_max_power_iter.py::
        test_warm_start_beats_cold_start_at_same_n_iters). First call per key
        cold-starts (8 iters). The estimator floors its result at the largest
        row/col L2 norm of M (a deterministic lower bound on σ_max), so any
        warm-start under-estimation cannot overscale the chord rescale."""
        from .spectral import sigma_max_power_iter_batched as _smax_b
        cached = [st.get(key) for st in states]
        vi = torch.stack(cached) if all(c is not None for c in cached) else None
        # Always run the full iteration count (the warm v_init only accelerates
        # convergence). The prior warm n_iters=3 chronically UNDER-estimated σ_max
        # by ~10-25% across every call site (zA/zB/WA/WB/A/B; SMAXDBG diagnostic),
        # which overscales the rescale (dA = ρ/σ̂·WA) and compounds into a NaN —
        # worst on the polar arm, whose orthogonalized WA has a flat spectrum that
        # single-vector power iteration tracks poorly.
        s, v = _smax_b(M, v_init=vi, n_iters=int(os.environ.get("LORA_SMAX_NITERS", "8")))
        if vi is not None and self._step_compiled is not None and (
                torch.compiler.is_compiling() or self._static_step):
            # compiled step: write in place, so the cache never holds a graph output
            # (a CUDA-graph replay overwrites those). Static-step mode does the same on its
            # eager steps, so the cached tensors the graph was recorded on stay the live ones.
            for j, st in enumerate(states):
                st[key].copy_(v[j])
        else:
            for j, st in enumerate(states):
                st[key] = v[j].detach()
        if os.environ.get("LORA_SMAX_DEBUG") == "1":
            # Diagnostic only: compare the warm estimate against the true σ_max
            # (full SVD) and flag gross under-estimates per call site, to locate
            # which _smax_warm site overscales before a NaN. Inert without the env.
            with torch.no_grad():
                true = torch.linalg.matrix_norm(M.detach().float(), ord=2).flatten()
                sf = s.detach().flatten()
                ratio = sf / (true + 1e-30)
                i = int(ratio.argmin()); mn = float(ratio[i])
                if mn < 0.9:
                    step = states[0].get("step", -1) if states else -1
                    print(f"SMAXDBG step={step} key={key} min_ratio={mn:.4f} "
                          f"warm={float(sf[i]):.5g} true={float(true[i]):.5g}", flush=True)
        return s

    def _multi_moment_smax(self, W):
        """Su eq-12 multi-moment UPPER bound on sigma_max:
        s_hat = sqrt[(S2 + sqrt((m-1)(m*S4 - S2^2))) / m], S2=||W||_F^2,
        S4=||W W^T||_F^2, m=min(rows,cols). Exact on a flat spectrum, ~1 pass over W
        (vs power iter's ~2*n_iters). A guaranteed upper bound (s_hat >= sigma_max ->
        never overscales the rescale), tight when the spectrum is near-flat (the polar
        output). Used at the WA/WB rescale sites under LORA_MULTIMOMENT_RESCALE=1."""
        p, q = W.shape[-2], W.shape[-1]
        m = min(p, q)
        G = W @ W.transpose(-2, -1) if p <= q else W.transpose(-2, -1) @ W
        S2 = G.diagonal(dim1=-2, dim2=-1).sum(-1)
        S4 = (G * G).sum(dim=(-2, -1))
        disc = ((m - 1) * (m * S4 - S2 * S2)).clamp_min(0.0)
        return torch.sqrt(((S2 + torch.sqrt(disc)) / m).clamp_min(0.0))

    def _polar_poly_batched(self, X):
        """Dispatch the spectral nonlinearity on a σ_max-normalized batch ``X``.

        ``polar_method='ns'`` → cubic-Muon Newton–Schulz (the legacy hardcoded
        path); ``'polar_express'`` → Amsel et al. (2505.16932) quintic-Remez
        polar. ``X`` is already normalized by ``_polar_ns_guarded`` so both use
        ``pre_norm='none'``. NOTE ns=5 is a PARTIAL polar; a true full polar
        needs ns≥8 or PolarExpress≥6 (see reference_full_polar_iteration_floor).
        """
        if self.polar_method == "polar_express":
            return _polar_express_gram_batched(
                X, nsteps=self.ns_steps, dtype=torch.float32, pre_norm="none")
        return _newton_schulz_gram_batched(
            X, nsteps=self.ns_steps, dtype=torch.float32, pre_norm="none",
            safety_factor=1.0)

    @property
    def rr_identity(self) -> bool:
        """True on the `precond="one-sided"` branch, where both r x r slots
        (C_B, C_A) are held at the exact identity. Derived rather than stored so
        there is one definition of the branch, not two that can drift.

        With `cw_rside_switch_step` S set (precond="product") it is also True on the
        optimizer steps t > S: `_rside_switched` is recomputed from the pair step
        counter at the top of every step() (a plain bool, so a compiled step guards
        on it once rather than on the step value)."""
        if getattr(self, "_rside_decoupled", False):
            return self._rr_p() == (0.0, 0.0)
        return self.precond == "one-sided" or getattr(self, "_rside_switched", False)

    def _rr_p(self):
        """(p_d, p_e): the exponents of the r-side slots in the direction (C^{-p_d}) and the
        estimator (C^{-2 p_e}); 0.5 = product, 0.0 = exact identity (see __init__)."""
        one = self.precond == "one-sided" or getattr(self, "_rside_switched", False) and (
            getattr(self, "cw_rside_switch_kind", "both") == "both")
        if not getattr(self, "_rside_decoupled", False):
            return (0.0, 0.0) if one else (0.5, 0.5)
        base_one = self.precond == "one-sided"
        pd = 0.0 if (self.cw_rside_direction or ("identity" if base_one else "product")) == "identity" else 0.5
        pe = 0.0 if (self.cw_rside_estimator or ("identity" if base_one else "product")) == "identity" else 0.5
        S, t = self.cw_rside_switch_step, self._rr_t
        if S is not None and t > S:
            kind = self.cw_rside_switch_kind
            if kind == "both":
                pd = pe = 0.0
            elif kind == "direction":
                pd = 0.0
            else:
                pd = pe = 0.5 * max(0.0, 1.0 - (t - S) / self.cw_rside_ramp_steps)
        return pd, pe

    def _rr_frac_power(self, C, p):
        """C_d^{-p}, C_d = C + δ λ_max(C) I: the damping gram_ns_inv_sqrt(eps_relative=True)
        applies at p = 1/2, through nlalib's fp64 eigh (rel_damp = δ λ_max n / tr C)."""
        from nlalib.spd import damped_inv_power
        from .spectral import lambda_max_power_iter_psd_batched
        if p == 0.0:     # exactly I (an eigh would give U Uᵀ = I only to rounding)
            return torch.eye(C.shape[-1], dtype=C.dtype, device=C.device).expand_as(C).clone()
        Cs = self._sym(C).float()
        n = Cs.shape[-1]
        lam, _ = lambda_max_power_iter_psd_batched(Cs, n_iters=8)
        lam = lam.reshape(Cs.shape[:-2])
        tr = Cs.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)
        rel = (self.delta * lam).clamp_min(1e-12) * n / tr
        return damped_inv_power(Cs, p, rel).to(C.dtype)

    def _print_rr_marker(self, idxs, S, whA, PAinv):
        """[cw_rside] marker from inside the step: the exponents in force AND what the step's
        objects are for the group's first pair: ‖whA(I) − I‖_F/√r (0 = identity direction
        whitener ran) and ‖PAinv − I‖_F/√r (0 = identity estimator ran)."""
        pd, pe = self._rr_p()
        dw = ew = float("nan")       # small-side groups: not an r x r map
        if whA is not None and PAinv is not None:
            r = PAinv.shape[-1]
            eye = torch.eye(r, dtype=PAinv.dtype, device=PAinv.device)
            dw = (whA(eye.unsqueeze(0).expand(PAinv.shape[0], r, r).contiguous())[0] - eye).norm().item() / r ** 0.5
            ew = (PAinv[0] - eye).norm().item() / r ** 0.5
        tag = lambda p, sq: ("I" if p == 0.0 else ("C^-1/2" if not sq else "C^-1") if p == 0.5
                             else f"C^-{(2 * p if sq else p):.4f}")
        print(f"[cw_rside] step={int(S[idxs[0]]['step'])} p_dir={pd:.4f} p_est={pe:.4f} "
              f"direction={tag(pd, False)} estimator={tag(pe, True)} "
              f"|whA(I)-I|/sqrt(r)={dw:.4g} |PAinv-I|/sqrt(r)={ew:.4g} "
              f"(switch_step={self.cw_rside_switch_step} kind={self.cw_rside_switch_kind} "
              f"R={self.cw_rside_ramp_steps} est_flag={self.cw_rside_estimator} dir_flag={self.cw_rside_direction})",
              flush=True)

    @property
    def rr_est_identity(self) -> bool:
        """The estimator's slots are the exact identity (q̂ = (1/r) diag(G_Aᵀ G_A))."""
        if getattr(self, "_rside_decoupled", False):
            return self._rr_p()[1] == 0.0
        return self.rr_identity

    @property
    def rr_factorwise(self) -> bool:
        """True on either factorwise branch: the r x r slots are filled from an
        EMA of the factor's own gradients rather than from A, B (product) or
        held at the identity (one-sided). Both variants share every code path
        except how much of that EMA is kept -- see `rr_diagonal`."""
        return self.precond in ("factorwise", "factorwise-diag")

    @property
    def rr_diagonal(self) -> bool:
        """True on `precond="factorwise-diag"`, where the slots keep only their
        diagonal. Derived rather than stored so there is one definition of the
        branch."""
        return self.precond == "factorwise-diag"

    def _small_side_sides(self, idxs, r, d_in, d_out):
        """Which factor sides of this shape group whiten on the SMALL (d x d) side.

        On the product branch the A-side whitener is built from the r x r Gram
        C_B = B̃ᵀB̃ with B̃ = P^{1/2} B (d_out x r), and the B-side one from
        C_A = Ã Ãᵀ with Ã = A Q^{1/2} (r x d_in). When r > d_out, C_B has rank
        <= d_out, so (C_B + δλ_max I)^{-1/2} multiplies the r - d_out null
        directions by (δλ_max)^{-1/2}: any momentum there (left over from
        earlier B's, or rounding) dominates W_A, and under TF32 the Gram-form
        Newton-Schulz iterations on the near-singular inputs diverge.

        The small-side form restricts the whitener to range(B̃ᵀ) by the
        push-through identity B̃ᵀ f(B̃B̃ᵀ) = f(B̃ᵀB̃) B̃ᵀ, with K_B = B̃B̃ᵀ
        (d_out x d_out) and K_B^{-1} := (K_B + δλ_max I)^{-1}:

            z_A = K_B^{-1} B̃ M̂_A Q^{-1/2}            (d_out x d_in)
            W_A = B̃ᵀ K_B^{-1} msign(z_A) Q^{-1/2}     (r x d_in)

        which equals the r x r path with the whitener C_B^{1/2}(C_B+δλ_max)^{-1}
        = V diag(σ/(σ²+δλ_max)) Vᵀ  (B̃ = U diag(σ) Vᵀ) in place of
        (C_B+δλ_max)^{-1/2}: identical up to a factor σ/(σ²+δλ_max)^{1/2} per
        range direction (→1 for σ² ≫ δλ_max) and ZERO on null(B̃). The KL
        coupling uses the square of the same whitener, so p, q stay coherent with
        the step. Mirror for the B side when r > d_in (K_A = ÃᵀÃ).

        Gated to the paths where the identity holds as written: product
        (diag_metric) slots, gram_ns inverse-sqrt, closed-form (soap_v=False)
        core, a direction operator that commutes with an orthogonal factor on the
        small side (full msign or none), and no low-rank / innovation hooks.
        """
        if not self.cw_small_side or r <= min(d_in, d_out):
            return False, False
        base = CurvatureWhitenLoRA
        ok = (self.diag_metric and self.precond == "product"
              and self.precond_method == "gram_ns" and not self.soap_v
              and not self.flat_outer
              and (not self.use_polar or self.msign == "full")
              and type(self)._lowrank_group is base._lowrank_group
              and type(self)._innovation is base._innovation
              and type(self)._lowrank_observe is base._lowrank_observe)
        if not ok:
            return False, False
        return d_out < r, d_in < r

    # ── Low-rank metric hooks (no-ops here; LowRankCurvatureWhitenLoRA) ──────
    def _lowrank_group(self, idxs):
        return None

    def _lowrank_observe(self, idxs, gA, PAinv, gB, QBinv, cb, lr=None, want_sq=False):
        return None

    def _innovation(self, idxs, **kw):
        return None

    def _split_direction_op(self, Z, states, key, side):
        """``_direction_op``, or a head/tail split of it when every state in the
        batch carries ``polar_head_<side>`` (a 0/1 mask over the d coordinates:
        columns of the r x d_in Z_A, rows of the d_out x r Z_B)::

            msign(Z m_H) + msign(Z m_T),   m_T = 1 - m_H.

        Zeroed columns (rows) stay zero under msign, so each term acts on its own
        coordinates only. Nothing sets the mask in this class (no-op); see
        RotatedCurvatureWhitenLoRA.basis_split_k.
        """
        masks = [st.get(f"polar_head_{side}") for st in states]
        if all(m is None for m in masks):
            return self._direction_op(Z, states, key, side)
        if any(m is None for m in masks):
            raise RuntimeError(f"polar head mask set on only some {side} sides of a batch")
        mh = torch.stack(masks).to(Z.dtype)
        mh = mh.unsqueeze(1) if side == 'A' else mh.unsqueeze(-1)
        return (self._direction_op(Z * mh, states, key + '_head', side)
                + self._direction_op(Z * (1 - mh), states, key + '_tail', side))

    def _direction_op(self, Z, states, key, side):
        """The LMO direction operator applied to a whitened momentum batch.

        ``msign="full"``  → ``msign(Z)``, the true matrix sign (gram-NS polar).
        ``msign="diag"``  → the RACS-style simplification: approximate the Gram
        inside the matrix sign by its diagonal. For the WIDE A side
        (``Z_A`` is r x d_in, so ``msign(Z_A) = (Z_A Z_Aᵀ)^{-1/2} Z_A``)::

            U_A = Diag(diag(Z_A Z_Aᵀ))^{-1/2} Z_A = rownorm(Z_A)

        and for the TALL B side (``msign(Z_B) = Z_B (Z_Bᵀ Z_B)^{-1/2}``)::

            U_B = Z_B Diag(diag(Z_Bᵀ Z_B))^{-1/2} = colnorm(Z_B)

        i.e. a sum of squares, an rsqrt and a multiply — no r x r matmul and no
        inverse square root. `side` is 'A' (normalize rows) or 'B' (columns).

        The two operators differ in what they can fix. ``msign`` makes the small
        side exactly orthonormal (``U Uᵀ = I``); row normalization equalizes row
        LENGTHS but leaves the pairwise row correlations alone, so
        ``U_A U_Aᵀ`` is the matrix of row cosine similarities rather than I. The
        gap is not assumed small — that is the empirical question the arm asks,
        and it is settled by held-out loss, not by agreement with ``msign``.

        Degenerate rows/columns are floored RELATIVE to the largest in the same
        matrix, matching the eps_relative convention used by the inverse-sqrt
        paths: an exactly-zero row carries no momentum in that rank direction,
        and must not become an unbounded direction on division.
        """
        if self.msign == "full":
            return self._polar_ns_guarded(Z, states, key)
        dim = -1 if side == "A" else -2
        n = Z.pow(2).sum(dim=dim, keepdim=True).sqrt()
        floor = n.amax(dim=(-2, -1), keepdim=True) * self.eps
        return Z / n.clamp_min(floor).clamp_min(torch.finfo(Z.dtype).tiny)

    def _polar_ns_guarded(self, Z, states, key):
        """Scale-invariant polar of a batch ``Z`` (N,p,q) via gram-NS, guarded
        against a σ_max UNDER-estimate.

        The spectral-norm-law failure (CLAUDE.md): a stale/cold warm start vector
        can miss ``Z``'s top singular direction, so the warm σ_max under-estimates;
        ``Z / σ̂`` then enters the Newton–Schulz far above its convergence basin
        and diverges to NaN (the KL-coupled curvature shifts the spectrum enough
        to trigger this; CPU repro in tests/test_kl_shampoo_lora.py). Two layers:

          1. The shared estimator (``sigma_max_power_iter_batched``, reached via
             ``_smax_warm``) floors the warm σ_max at the largest row/column L2
             norm — a valid LOWER bound on σ_max, so a stale estimate can't be
             grossly small. In the healthy case the iterated estimate already
             dominates the floor (preserving the batched↔per-pair equivalence
             the NS scale-invariance gives); the floor only binds when the warm
             estimate is pathological.
          2. Frobenius finiteness fallback: any non-finite NS output is recomputed
             from the Frobenius-normalized input. σ_max ≤ ‖·‖_F, so that input is
             guaranteed in-basin. φ is scale-invariant, so the fallback changes
             only NS convergence speed, never the polar target.

        PolarExpress exception (Amsel et al. 2505.16932 §3.3, Algorithm 1 ln 10):
        the quintic-Remez polynomials are derived for an input rescaled so its
        singular values lie in [ℓ, u] with u=1. Per Thm 3.3 / §3.3 the lower
        bound is forgiving — "the method converges for any ℓ∈(0,u], and even an
        order of magnitude error only delays convergence by a few iterations" —
        but VIOLATING the upper bound (σ>1) detonates the iteration. Offline on
        real snapshot momenta this is a CLIFF: σ_out=1 exactly when input σ_max
        ≤ u, fully non-finite at a ≥3% σ_max UNDER-estimate (no finite-but-
        overscaled window). Even the floored warm σ_max under-estimates by ~3.3×
        median at r=256, so an estimate-based denominator would detonate most
        pairs every step. The paper's own prescription is the fix: "a trivial
        upper bound is given by ‖M‖_F ... we therefore rescale M by ‖M‖_F and
        set u=1." So normalize the PolarExpress path by the Frobenius norm (a
        GUARANTEED upper bound, σ_max ≤ ‖·‖_F), removing the σ_max-accuracy
        dependence entirely;
        the loose lower bound only costs a couple iters (PE6 already gives σ_out=1,
        verified). The strict-below-u margin (§3.4's x→p_t(x/1.01) round-off trick)
        is supplied downstream by ``_polar_express_gram_batched``'s default
        safety_factor=1.05, so the polynomial sees σ_max ≤ 1/1.05 < 1. Cubic
        Newton–Schulz keeps the tight σ_max denominator (it needs σ≈1 to converge
        at ns=5/8 and degrades, not detonates, on over-compressed input). The
        finiteness fallback stays as defense-in-depth for the cubic path.

        Under PolarExpress the σ_max estimate is not read (its warm vector, cached
        under ``key``, has no other reader), and the fallback's input Z/‖Z‖_F IS the
        first pass's input, so it could only recompute the same output: both are
        skipped, which also drops the host sync ``bool(bad.any())`` (the compiled
        step already returned ``out`` here).
        """
        eps = self.eps
        if self.polar_method == "polar_express":
            s = Z.flatten(1).norm(dim=1)                              # ‖·‖_F ≥ σ_max (no detonation)
            return self._polar_poly_batched(Z / (s.view(-1, 1, 1) + eps))
        s = self._smax_warm(Z, states, key)          # (N,) warm σ_max, floored in the estimator
        Xn = Z / (s.view(-1, 1, 1) + eps)
        out = self._polar_poly_batched(Xn)
        bad = ~torch.isfinite(out.flatten(1)).all(dim=1)             # (N,) per-matrix
        if self._step_compiled is not None:
            # Compiled step (enable_step_compile): the same fallback without the
            # host sync `bool(bad.any())`, which would split the graph: the
            # Frobenius-normalized polar is formed for every matrix and selected
            # where the first pass was non-finite.
            fro = Z.flatten(1).norm(dim=1).view(-1, 1, 1)
            return torch.where(bad.view(-1, 1, 1), self._polar_poly_batched(Z / (fro + eps)), out)
        if bool(bad.any()):
            fro = Z[bad].flatten(1).norm(dim=1).view(-1, 1, 1)
            Xf = Z[bad] / (fro + eps)                                # σ_max ≤ 1 guaranteed
            out = out.clone()
            out[bad] = self._polar_poly_batched(Xf)
        return out

    def _polar_pair_ok(self, zA, zB, states):
        """Whether both sides' direction op is the plain PolarExpress polar (full msign, no
        head/tail split) on matrices with a common small side, so `_polar_pair` applies."""
        return (self.msign == "full" and self.polar_method == "polar_express"
                and min(zA.shape[-2:]) == min(zB.shape[-2:])
                and not any(f"polar_head_{s}" in st for st in states for s in ("A", "B")))

    def _polar_pair(self, zA, zB):
        """`_polar_ns_guarded` (PolarExpress branch) on both sides at once: each side is
        Frobenius-normalized on its own, and the r x r Gram iterations of the two run as one
        batch (`_polar_express_gram_multi`). msign_precision != "fp32": half-precision GEMM operands
        (`msign_gram_shared`, the routine DiMuon runs under dimuon_msign="gram")."""
        outA, outB = msign_gram_shared((zA, zB), self.ns_steps, self.msign_precision, self.eps,
                                       kernel=self._msign_kernel)
        return outA, outB

    def _head_split_B(self, zB_pre, zB_out, idxs):
        """head_split_msign: for the pairs of this shape group with a head layout
        (``_head_split_dim[i] = h > 0``: q_proj / k_proj), replace the B-side direction
        msign(Z_B) (Z_B: d_out x r, the whitened momentum `_cw_apply_grouped` feeds the
        polar) by the per-head msign over its row blocks,

            [msign(Z_B[0:h]); msign(Z_B[h:2h]); ...],   each block h x r,

        each block Frobenius-normalized on its own then PolarExpress (`_polar_ns_guarded`'s
        polar_express branch), so every head block has all h singular values 1. Rows of the
        other pairs keep ``zB_out``. Downstream (un-whiten, merged_fro_step's Frobenius
        normalization of W_B and its single per-pair scale s) is unchanged, so the total
        merged step size is set exactly as before."""
        hd = [self._head_split_dim[i] for i in idxs]
        sel = [j for j, h in enumerate(hd) if h]
        if not sel:
            return zB_out
        h = hd[sel[0]]
        if any(hd[j] != h for j in sel):
            raise RuntimeError(f"head_split_msign: mixed head_dim {sorted(set(hd[j] for j in sel))} in one shape group")
        Z = zB_pre[sel]                                   # (s, d_out, r)
        ns, d, r = Z.shape
        Zh = Z.reshape(ns * (d // h), h, r)
        Xh = Zh / (Zh.flatten(1).norm(dim=1).view(-1, 1, 1) + self.eps)
        Oh = self._polar_poly_batched(Xh)                 # (ns * H, h, r), rows orthonormal
        if self._head_split_marker_pending and not torch.compiler.is_compiling():
            self._head_split_marker(idxs[sel[0]], Oh[: d // h])
        out = zB_out.clone()
        out[sel] = Oh.reshape(ns, d, r).to(zB_out.dtype)
        return out

    def _head_split_marker(self, gi, Oh):
        """One-time proof the head-split branch ran: per-head singular values of the
        first q/k pair's direction blocks (sqrt of the h x h Gram's eigenvalues)."""
        self._head_split_marker_pending = False
        with torch.no_grad():
            sv = torch.linalg.eigvalsh(Oh.float() @ Oh.float().transpose(-2, -1)).clamp_min(0).sqrt()
        print(f"[head_split_msign] pair={gi} heads={Oh.shape[0]} head_dim={Oh.shape[1]} "
              f"per-head sv min={sv.amin().item():.4f} max={sv.amax().item():.4f} "
              f"head0 sv[:4]={[round(v, 4) for v in sv[0, :4].tolist()]}", flush=True)

    def _validate_factorwise_shadow_config(self):
        """Fail closed when the heavy factorwise shadow is not the paper path.

        The shadow deliberately mirrors one fixed production branch instead of
        becoming a second general optimizer implementation.  Keep this guard at
        the beginning of ``step`` so an unsupported probe cannot partially
        mutate optimizer state before failing.
        """
        if not (self.log_heavy_diagnostics and self.precond == "factorwise"):
            return
        required = {
            "kl_coupled": self.kl_coupled,
            "soap_v=False": not self.soap_v,
            "precond_method=gram_ns": self.precond_method == "gram_ns",
            "polar_method=polar_express": self.polar_method == "polar_express",
            "use_polar": self.use_polar,
            "msign=full": self.msign == "full",
            "cw_picard_iters=1": self.cw_picard_iters == 1,
            "cw_nesterov": self.cw_nesterov,
            "flat_outer=False": not self.flat_outer,
            "cw_unpinned=False": not self.cw_unpinned,
            "cw_solved_rho=False": not self.cw_solved_rho,
            "cw_fro_magnitude=False": not self.cw_fro_magnitude,
            "cw_merged_fro=False": not self.cw_merged_fro,
            "cw_no_radius=False": not self.cw_no_radius,
            "cw_rebalance_every=0": not self.cw_rebalance_every,
            "cw_no_diag_curv=False": not self.cw_no_diag_curv,
            "multimoment_rescale=False": os.environ.get("LORA_MULTIMOMENT_RESCALE", "0") != "1",
        }
        failed = [name for name, ok in required.items() if not ok]
        if failed:
            raise ValueError(
                "factorwise heavy diagnostics are a fixed production-path shadow; "
                "unsupported settings: " + ", ".join(failed))

    def _cw_shadow_direction(self, *, PAh, QBh, mhatA, mhatB, Q_isqrt, P_isqrt,
                             cA, cB, rho, v_sigma_WA, v_sigma_WB):
        """Pure fixed-path counterfactual direction for the factorwise probe."""
        from .spectral import sigma_max_power_iter_batched as _smax_b

        zA = (PAh @ mhatA) * Q_isqrt.unsqueeze(1)
        zB = (mhatB @ QBh) * P_isqrt.unsqueeze(-1)

        # Exact production PolarExpress input normalization, without the
        # cache-warming _smax_warm call whose value PolarExpress does not use.
        def _polar_express(Z):
            fro = Z.flatten(1).norm(dim=1).view(-1, 1, 1)
            out = self._polar_poly_batched(Z / (fro + self.eps))
            bad = ~torch.isfinite(out.flatten(1)).all(dim=1)
            if bool(bad.any()):
                out = out.clone()
                out[bad] = self._polar_poly_batched(Z[bad] / (fro[bad] + self.eps))
            return out

        zA = _polar_express(zA)
        zB = _polar_express(zB)
        WA = (PAh @ zA) * Q_isqrt.unsqueeze(1)
        WB = (zB @ QBh) * P_isqrt.unsqueeze(-1)
        n_iters = int(os.environ.get("LORA_SMAX_NITERS", "8"))
        sWA, _ = _smax_b(WA, v_init=v_sigma_WA, n_iters=n_iters)
        sWB, _ = _smax_b(WB, v_init=v_sigma_WB, n_iters=n_iters)
        dA = -(cA * rho / sWA.clamp_min(self.alg1_magnitude_floor)).view(
            -1, 1, 1) * WA
        dB = -self.lora_plus_multiplier * (
            cB * rho / sWB.clamp_min(self.alg1_magnitude_floor)
        ).view(-1, 1, 1) * WB
        return dA, dB

    def _cw_shadow_factorwise_records(
            self, *, t, cb, PA_raw, QB_raw, PA_lag, QB_lag, PAh_lag, QBh_lag,
            gA, gB, Aw, Bw, mhatA, mhatB, Q_isqrt, P_isqrt, cA, cB, rho,
            dA_lag, dB_lag, v_sigma_WA, v_sigma_WB,
            A_dtype, B_dtype,
            heldout_gA=None, heldout_gB=None,
            microbatch_gA=None, microbatch_gB=None,
            captured_aggregate_gA=None, captured_aggregate_gB=None):
        """Compare lagged, current-gradient and identity small-side metrics.

        ``identity`` is a one-step counterfactual under factorwise-trained
        Q/P history.  It is not a trajectory-equivalent one-sided run.
        Everything here is out-of-place and all spectral cache outputs are
        discarded.
        """
        from .spectral import lambda_max_power_iter_psd_batched as _lmax_b

        r, d_in, d_out = gA.shape[1], gA.shape[2], gB.shape[1]
        Q_inv = Q_isqrt.square()
        P_inv = P_isqrt.square()
        PA_fresh_raw = (
            cb * PA_raw
            + ((1.0 - cb) / d_in)
            * ((gA * Q_inv.unsqueeze(1)) @ gA.transpose(-2, -1))
        )
        QB_fresh_raw = (
            cb * QB_raw
            + ((1.0 - cb) / d_out)
            * (gB.transpose(-2, -1) @ (gB * P_inv.unsqueeze(-1)))
        )
        eye = torch.eye(r, dtype=PA_raw.dtype, device=PA_raw.device).expand_as(PA_raw)
        if t == 1:
            PA_fresh = eye
            QB_fresh = eye
        else:
            lam_PA, _ = _lmax_b(self._sym(PA_fresh_raw), n_iters=8)
            lam_QB, _ = _lmax_b(self._sym(QB_fresh_raw), n_iters=8)
            PA_fresh = PA_fresh_raw / lam_PA.view(-1, 1, 1).clamp_min(1e-30)
            QB_fresh = QB_fresh_raw / lam_QB.view(-1, 1, 1).clamp_min(1e-30)

        PAh_fresh = gram_ns_inv_sqrt(
            self._sym(PA_fresh), nsteps=self.higham_iters,
            eps=self.delta, eps_relative=True)
        QBh_fresh = gram_ns_inv_sqrt(
            self._sym(QB_fresh), nsteps=self.higham_iters,
            eps=self.delta, eps_relative=True)
        dA_fresh, dB_fresh = self._cw_shadow_direction(
            PAh=PAh_fresh, QBh=QBh_fresh, mhatA=mhatA, mhatB=mhatB,
            Q_isqrt=Q_isqrt, P_isqrt=P_isqrt, cA=cA, cB=cB, rho=rho,
            v_sigma_WA=v_sigma_WA, v_sigma_WB=v_sigma_WB)
        dA_identity, dB_identity = self._cw_shadow_direction(
            PAh=eye, QBh=eye, mhatA=mhatA, mhatB=mhatB,
            Q_isqrt=Q_isqrt, P_isqrt=P_isqrt, cA=cA, cB=cB, rho=rho,
            v_sigma_WA=v_sigma_WA, v_sigma_WB=v_sigma_WB)

        small_slot_directions = {}
        small_slot_stats = {}
        if microbatch_gA is not None or microbatch_gB is not None:
            if microbatch_gA is None or microbatch_gB is None:
                raise ValueError("incomplete factor microbatch-gradient payload")
            moments = _small_slot_microbatch_moments(
                microbatch_gA, microbatch_gB, Q_inv, P_inv)

            def _normalized_direct_slot(slot):
                lam, _ = _lmax_b(self._sym(slot), n_iters=8)
                normalized = slot / lam.view(-1, 1, 1).clamp_min(1e-30)
                return torch.where(
                    (lam > 1e-30).view(-1, 1, 1), normalized, eye)

            PA_uncentered = _normalized_direct_slot(moments["P_A_uncentered"])
            QB_uncentered = _normalized_direct_slot(moments["Q_B_uncentered"])
            PA_centered = _normalized_direct_slot(moments["P_A_centered"])
            QB_centered = _normalized_direct_slot(moments["Q_B_centered"])
            PAh_uncentered = gram_ns_inv_sqrt(
                self._sym(PA_uncentered), nsteps=self.higham_iters,
                eps=self.delta, eps_relative=True)
            QBh_uncentered = gram_ns_inv_sqrt(
                self._sym(QB_uncentered), nsteps=self.higham_iters,
                eps=self.delta, eps_relative=True)
            PAh_centered = gram_ns_inv_sqrt(
                self._sym(PA_centered), nsteps=self.higham_iters,
                eps=self.delta, eps_relative=True)
            QBh_centered = gram_ns_inv_sqrt(
                self._sym(QB_centered), nsteps=self.higham_iters,
                eps=self.delta, eps_relative=True)
            small_slot_directions["small_slot_uncentered"] = (
                self._cw_shadow_direction(
                    PAh=PAh_uncentered, QBh=QBh_uncentered,
                    mhatA=mhatA, mhatB=mhatB,
                    Q_isqrt=Q_isqrt, P_isqrt=P_isqrt,
                    cA=cA, cB=cB, rho=rho,
                    v_sigma_WA=v_sigma_WA, v_sigma_WB=v_sigma_WB)
            )
            small_slot_directions["small_slot_centered"] = (
                self._cw_shadow_direction(
                    PAh=PAh_centered, QBh=QBh_centered,
                    mhatA=mhatA, mhatB=mhatB,
                    Q_isqrt=Q_isqrt, P_isqrt=P_isqrt,
                    cA=cA, cB=cB, rho=rho,
                    v_sigma_WA=v_sigma_WA, v_sigma_WB=v_sigma_WB)
            )
            small_slot_stats.update({
                key: value for key, value in moments.items()
                if key.startswith("small_slot_")
            })
            if captured_aggregate_gA is not None and captured_aggregate_gB is not None:
                small_slot_stats.update({
                    "small_slot_microbatch_mean_A_rel_error": (
                        (moments["mean_A"] - captured_aggregate_gA).flatten(1).norm(dim=1)
                        / captured_aggregate_gA.flatten(1).norm(dim=1).clamp_min(1e-30)
                    ),
                    "small_slot_microbatch_mean_B_rel_error": (
                        (moments["mean_B"] - captured_aggregate_gB).flatten(1).norm(dim=1)
                        / captured_aggregate_gB.flatten(1).norm(dim=1).clamp_min(1e-30)
                    ),
                })

        tangent_norms = {
            "lagged": _skinny_tangent_fro_norm(Bw, Aw, dA_lag, dB_lag),
            "fresh": _skinny_tangent_fro_norm(Bw, Aw, dA_fresh, dB_fresh),
            "identity": _skinny_tangent_fro_norm(Bw, Aw, dA_identity, dB_identity),
        }
        quadratic = {
            "lagged": _skinny_quadratic_stats(dA_lag, dB_lag),
            "fresh": _skinny_quadratic_stats(dA_fresh, dB_fresh),
            "identity": _skinny_quadratic_stats(dA_identity, dB_identity),
        }
        tangent_spectra = {
            "lagged": _skinny_tangent_singular_values(Bw, Aw, dA_lag, dB_lag),
            "fresh": _skinny_tangent_singular_values(Bw, Aw, dA_fresh, dB_fresh),
            "identity": _skinny_tangent_singular_values(
                Bw, Aw, dA_identity, dB_identity),
        }
        for label, (dA_probe, dB_probe) in small_slot_directions.items():
            tangent_norms[label] = _skinny_tangent_fro_norm(
                Bw, Aw, dA_probe, dB_probe)
            quadratic[label] = _skinny_quadratic_stats(dA_probe, dB_probe)
            tangent_spectra[label] = _skinny_tangent_singular_values(
                Bw, Aw, dA_probe, dB_probe)

        amp_PA_lag, _ = _lmax_b(self._sym(PAh_lag), n_iters=8)
        amp_QB_lag, _ = _lmax_b(self._sym(QBh_lag), n_iters=8)
        amp_PA_fresh, _ = _lmax_b(self._sym(PAh_fresh), n_iters=8)
        amp_QB_fresh, _ = _lmax_b(self._sym(QBh_fresh), n_iters=8)
        rel_PA = ((PA_fresh - PA_lag).flatten(1).norm(dim=1)
                  / PA_lag.flatten(1).norm(dim=1).clamp_min(1e-30))
        rel_QB = ((QB_fresh - QB_lag).flatten(1).norm(dim=1)
                  / QB_lag.flatten(1).norm(dim=1).clamp_min(1e-30))
        factor_cos_fresh = _factor_update_cosine(
            dA_fresh, dB_fresh, dA_lag, dB_lag)
        factor_cos_identity = _factor_update_cosine(
            dA_identity, dB_identity, dA_lag, dB_lag)
        tangent_cos_fresh = _skinny_tangent_cosine(
            Bw, Aw, dA_fresh, dB_fresh, dA_lag, dB_lag)
        tangent_cos_identity = _skinny_tangent_cosine(
            Bw, Aw, dA_identity, dB_identity, dA_lag, dB_lag)
        factor_cos_fresh_identity = _factor_update_cosine(
            dA_fresh, dB_fresh, dA_identity, dB_identity)
        tangent_cos_fresh_identity = _skinny_tangent_cosine(
            Bw, Aw, dA_fresh, dB_fresh, dA_identity, dB_identity)

        stats = {
            "shadow_factor_cos_fresh_lagged": factor_cos_fresh,
            "shadow_factor_cos_identity_lagged": factor_cos_identity,
            "shadow_factor_cos_fresh_identity": factor_cos_fresh_identity,
            "shadow_tangent_cos_fresh_lagged": tangent_cos_fresh,
            "shadow_tangent_cos_identity_lagged": tangent_cos_identity,
            "shadow_tangent_cos_fresh_identity": tangent_cos_fresh_identity,
            "shadow_factor_identity_cos_gain_fresh_minus_lagged": (
                factor_cos_fresh_identity - factor_cos_identity),
            "shadow_tangent_identity_cos_gain_fresh_minus_lagged": (
                tangent_cos_fresh_identity - tangent_cos_identity),
            "shadow_tangent_fro_ratio_fresh_lagged": (
                tangent_norms["fresh"] / tangent_norms["lagged"].clamp_min(1e-30)),
            "shadow_tangent_fro_ratio_identity_lagged": (
                tangent_norms["identity"] / tangent_norms["lagged"].clamp_min(1e-30)),
            "shadow_PA_consumed_fresh_rel_change": rel_PA,
            "shadow_QB_consumed_fresh_rel_change": rel_QB,
            "shadow_PA_invroot_amp_est_lagged": amp_PA_lag,
            "shadow_PA_invroot_amp_est_fresh": amp_PA_fresh,
            "shadow_PA_invroot_amp_ratio_fresh_lagged": (
                amp_PA_fresh / amp_PA_lag.clamp_min(1e-30)),
            "shadow_QB_invroot_amp_est_lagged": amp_QB_lag,
            "shadow_QB_invroot_amp_est_fresh": amp_QB_fresh,
            "shadow_QB_invroot_amp_ratio_fresh_lagged": (
                amp_QB_fresh / amp_QB_lag.clamp_min(1e-30)),
        }
        stats.update(small_slot_stats)
        for label, (dA_probe, dB_probe) in small_slot_directions.items():
            stats[f"small_slot_factor_cos_{label.removeprefix('small_slot_')}_lagged"] = (
                _factor_update_cosine(dA_probe, dB_probe, dA_lag, dB_lag))
            stats[f"small_slot_tangent_cos_{label.removeprefix('small_slot_')}_lagged"] = (
                _skinny_tangent_cosine(
                    Bw, Aw, dA_probe, dB_probe, dA_lag, dB_lag))
            stats[f"small_slot_tangent_fro_ratio_{label.removeprefix('small_slot_')}_lagged"] = (
                tangent_norms[label] / tangent_norms["lagged"].clamp_min(1e-30))
        for side, amp_lag, amp_fresh in (
                ("PA", amp_PA_lag, amp_PA_fresh),
                ("QB", amp_QB_lag, amp_QB_fresh)):
            stats[f"shadow_{side}_lambda_min_normalized_est_lagged"] = (
                amp_lag.square().reciprocal() - self.delta).clamp_min(0.0)
            stats[f"shadow_{side}_lambda_min_normalized_est_fresh"] = (
                amp_fresh.square().reciprocal() - self.delta).clamp_min(0.0)
        for label in tangent_norms:
            _, sigma, stable_rank, rank_bound_hit = quadratic[label]
            tangent_sv_sq = tangent_spectra[label].square()
            stats[f"shadow_tangent_fro_{label}"] = tangent_norms[label]
            stats[f"shadow_tangent_stable_rank_{label}"] = (
                tangent_sv_sq.sum(dim=-1)
                / tangent_sv_sq[..., 0].clamp_min(1e-30))
            stats[f"shadow_quadratic_sigma_block_pi_{label}"] = sigma
            stats[f"shadow_quadratic_stable_rank_block_pi_{label}"] = stable_rank
            stats[f"shadow_quadratic_rank_bound_guard_hit_{label}"] = rank_bound_hit
        sr_lagged = quadratic["lagged"][2]
        sr_fresh = quadratic["fresh"][2]
        sr_identity = quadratic["identity"][2]
        stats["shadow_quadratic_sr_identity_distance_delta_fresh_minus_lagged"] = (
            (sr_fresh - sr_identity).abs() - (sr_lagged - sr_identity).abs())
        directions = {
            "lagged": (dA_lag, dB_lag),
            "fresh": (dA_fresh, dB_fresh),
            "identity": (dA_identity, dB_identity),
            **small_slot_directions,
        }
        effective_stats, _ = _effective_step_shadow_stats(
            Aw, Bw, directions, A_dtype, B_dtype,
            heldout_gA=heldout_gA, heldout_gB=heldout_gB)
        stats.update(effective_stats)
        if heldout_gA is not None and heldout_gB is not None:
            for label, (dA_probe, dB_probe) in directions.items():
                stats[f"shadow_heldout_predicted_loss_change_{label}"] = (
                    (heldout_gA * dA_probe).sum(dim=(-2, -1))
                    + (heldout_gB * dB_probe).sum(dim=(-2, -1))
                )
        stats.update(_latent_mode_shadow_stats(
            Aw, Bw, gA, gB, directions,
            heldout_gA=heldout_gA, heldout_gB=heldout_gB))
        return stats, directions

    def _cw_apply_grouped(self, lr, cb, b1, eps):
        """The curvature-whiten update: one set of bmm / batched-NS /
        batched-σ_max per (d_in, d_out) shape group. P_A/Q_B are r×r for every
        pair, so the eigenbasis refresh in step() stays global.

        The ONLY implementation. A second, per-pair one used to sit beside this
        as "the equivalence oracle", and it silently implemented a different
        algorithm: it read neither `precond_method` nor `cw_unpinned` nor
        LORA_MULTIMOMENT_RESCALE, so under the production `gram_ns` inverse-sqrt
        it applied only the DIAGONAL of the r×r curvature. Every equivalence
        test left `precond_method` at its `eigh` default, so the oracle had
        never validated a production config. Batching correctness is now
        checked directly, by `tests/conftest.assert_companion_independent`:
        a pair's update must be bit-identical alone and beside a
        shape-identical companion, which is the property a stray reduction
        across the batch axis actually breaks."""
        from collections import defaultdict
        from .spectral import sigma_max_power_iter_batched as _smax_b
        beta2 = self.beta2
        S, pairs = self.pair_state, self.pairs
        timer = getattr(self, "_step_timer", None)
        mm_rescale = os.environ.get("LORA_MULTIMOMENT_RESCALE", "0") == "1"
        groups = defaultdict(list)
        for i, (A, B) in enumerate(pairs):
            groups[(A.shape[1], B.shape[0])].append(i)
        for idxs in groups.values():
            t = S[idxs[0]]['step'] if self._graph_step is None else self._graph_step
            bc1 = 1.0 - b1 ** t
            bc2 = 1.0 - beta2 ** t
            if timer: timer.start("op_gather")   # stack 112 pairs' grads/factors/state into 3 shape-group tensors + momentum EMA
            stk = self._stk.get(tuple(idxs)) if getattr(self, "cw_stacked_state", False) else None
            if stk is not None:     # cw_stacked_state: the factors, grads and momentum ARE these buffers
                # grad_scale_buf: the trainer's clip coefficient (1 otherwise), multiplied in where the grads are read
                gA, gB = stk["gA"] * self.grad_scale_buf, stk["gB"] * self.grad_scale_buf
                Aw, Bw = stk["A"], stk["B"]
                if stk["mA"].dtype == torch.float32:
                    mA = stk["mA"].mul_(b1).add_(gA, alpha=1.0 - b1)
                    mB = stk["mB"].mul_(b1).add_(gB, alpha=1.0 - b1)
                else:       # cw_momentum_dtype="bf16": fp32 update, rounded store, unrounded use
                    mA = stk["mA"].float().mul_(b1).add_(gA, alpha=1.0 - b1)
                    mB = stk["mB"].float().mul_(b1).add_(gB, alpha=1.0 - b1)
                    stk["mA"].copy_(mA)
                    stk["mB"].copy_(mB)
            else:
                gA = torch.stack([pairs[i][0].grad.float() for i in idxs])
                gB = torch.stack([pairs[i][1].grad.float() for i in idxs])
                Aw = torch.stack([pairs[i][0].detach().float() for i in idxs])
                Bw = torch.stack([pairs[i][1].detach().float() for i in idxs])
                mA = torch.stack([S[i]['m_A'] for i in idxs]).float().mul_(b1).add_(gA, alpha=1.0 - b1)
                mB = torch.stack([S[i]['m_B'] for i in idxs]).float().mul_(b1).add_(gB, alpha=1.0 - b1)
            # PA_raw/QB_raw alias the RAW stacked buffers. On the factorwise
            # branch `PA`/`QB` are rebound below to lambda_max-normalized copies
            # for the step to consume, while the EMA update and the write-back
            # keep using PA_raw/QB_raw -- otherwise the in-place `PA.mul_(cb)`
            # would divide the accumulated history by a fresh lambda_max every
            # step and silently change the effective beta2. On the product and
            # one-sided branches PA/QB are replaced wholesale (recomputed Gram,
            # pinned identity) and these aliases go unread.
            # One-sided (not factorwise): the slots are replaced by the pinned identity
            # below and the raw stacks would go unread, so they are not formed.
            if self.rr_factorwise or not self.rr_identity:
                PA = PA_raw = torch.stack([S[i]['P_A'] for i in idxs])
                QB = QB_raw = torch.stack([S[i]['Q_B'] for i in idxs])
            else:
                PA = PA_raw = QB = QB_raw = None
            if self.soap_v:
                vA = torch.stack([S[i]['v_A'] for i in idxs])
                vB = torch.stack([S[i]['v_B'] for i in idxs])
            # ── Q / P ARE STALE BY ONE STEP. ──────────────────────────
            # These two diagonals build the entire update below:
            # Q_isqrt/P_isqrt -> Q_dmp/P_dmp -> the small-side Grams
            # PA/QB on the diag_metric path, the whitening, and the Picard cross.
            # What is read here is the curvature EMA over g_1..g_{t-1} ONLY. The
            # current step's gradient g_t is folded in at the very END of this
            # method — lines 2143-2144 (kl_coupled branch) and 2151-2152 (else
            # branch) — i.e. AFTER dA/dB have been formed and applied. So the
            # metric the step-t update sees EXCLUDES g_t.
            # Contrast the momentum above (lines 1887-1888): mA/mB DO include
            # g_t before they are used. The lag is on the metric only, and it is
            # the real staleness in this optimizer — `precond_refresh_every` is
            # NOT (it is dead outside precond_method="eigh"; see step()).
            # ─────────────────────────────────────────────────────────────────
            Q = torch.stack([S[i]['Q'] for i in idxs])
            P = torch.stack([S[i]['P'] for i in idxs])
            if timer: timer.stop()
            _eigh = (self.precond_method == "eigh")
            if _eigh:
                UA = torch.stack([S[i]['U_A'] for i in idxs])
                UB = torch.stack([S[i]['U_B'] for i in idxs])
                UAt = UA.transpose(-2, -1); UBt = UB.transpose(-2, -1)
            # Relative-damped inverse square roots of the single diagonal metric,
            # used by the self small-side
            # Gram, the whitening, and the Picard cross, coherently.
            if self.cw_no_diag_curv:  # −Shampoo: Q=P=I → C_A=AAᵀ, C_B=BᵀB
                Q_isqrt = torch.ones_like(Q); P_isqrt = torch.ones_like(P)
            else:
                Q_isqrt = self._rdinv_side(idxs, "A", Q, partner_trace=P.sum(dim=-1, keepdim=True))
                P_isqrt = self._rdinv_side(idxs, "B", P, partner_trace=Q.sum(dim=-1, keepdim=True))
            Q_dmp = Q_isqrt.square().reciprocal()
            P_dmp = P_isqrt.square().reciprocal()
            _Qw, _Pw = self._dside_diag(Q_isqrt, P_isqrt)     # direction's d-side diagonals (lowrank_dside_power)
            if self._hb_on:     # head-block base: H̃^-1/2 of this group's head sides (head_block_base)
                self._hb_prepare(idxs, Q, P)
            ss_A, ss_B = self._small_side_sides(
                idxs, Aw.shape[-2], Aw.shape[-1], Bw.shape[-2])
            if self.rr_identity:
                if self._rside_marker_pending and self._step_compiled is None:
                    self._rside_marker_pending = False
                    print(f"[cw_rside_switch] step={int(S[idxs[0]]['step'])} switch_step="
                          f"{self.cw_rside_switch_step}: one-sided r-side branch ran "
                          f"(C_B = C_A = I_r; precond={self.precond!r} for steps <= "
                          f"{self.cw_rside_switch_step})", flush=True)
                # precond="one-sided": C_B = C_A = I_r. Nothing forms the slots and
                # nothing EMAs them (see the KL update below); PA/QB are pinned to
                # the identity so the Rayleigh path and the write-back stay
                # shape-correct and idempotent. A read-only broadcast view: nothing on
                # this branch writes into PA/QB (the EMA buffers are PA_raw/QB_raw).
                _r = Aw.shape[-2]
                _dt = S[idxs[0]]['P_A'].dtype
                PA = QB = torch.eye(_r, dtype=_dt, device=Aw.device).expand(len(idxs), _r, _r)
            elif self.diag_metric:
                # Option (b): small-side curvature = conjugate-diagonal-weighted
                # geometric Gram, recomputed each step (replaces the dense S_curv
                # EMA). C_B = Bᵀ P B and C_A = A Q Aᵀ from the same
                # damped diagonals the cross uses (metric coherence). Downstream
                # Rayleigh eigenvalues / QR refresh / whitening and the diagonal KL
                # coupling are unchanged; the write-back of P_A/Q_B below stores M so
                # the eigenbasis refresh tracks it.
                if timer: timer.start("op_curv_gram")   # C_B=BᵀPB, C_A=AQAᵀ
                if ss_A:    # r > d_out: K_B = B̃B̃ᵀ (d_out x d_out), B̃ = P^{1/2}B
                    Bt_ss = P_isqrt.reciprocal().unsqueeze(-1) * Bw
                    KB_ss = Bt_ss @ Bt_ss.transpose(-2, -1)
                else:
                    PA = Bw.transpose(-2, -1) @ (P_dmp.unsqueeze(-1) * Bw)
                if ss_B:    # r > d_in: K_A = ÃᵀÃ (d_in x d_in), Ã = A Q^{1/2}
                    At_ss = Aw * Q_isqrt.reciprocal().unsqueeze(1)
                    KA_ss = At_ss.transpose(-2, -1) @ At_ss
                else:
                    QB = (Aw * Q_dmp.unsqueeze(1)) @ Aw.transpose(-2, -1)
                _lr = self._lowrank_group(idxs)
                if _lr is not None:     # + the rank-k terms of Bᵀ P̂ B and A Q̂ Aᵀ
                    PA = PA + self._lowrank_gram(_lr, "B", Bw, P_dmp)
                    QB = QB + self._lowrank_gram(_lr, "A", Aw, Q_dmp)
                if timer: timer.stop()
            else:
                # precond="factorwise": PA/QB hold the FREE Kronecker factors
                # P_A, Q_B of Sigma_A ~ Q (x) P_A and Sigma_B ~ Q_B (x) P, as RAW
                # EMA buffers. Normalize to lambda_max = 1 here, at consume, for
                # the reason the paper normalizes p, q (the Normalization
                # paragraph, eq:ours-klcoupling): the Kronecker model sees only
                # Q (x) P_A, so (a P_A, a^-1 q) is the same model, the direction
                # is invariant under it but qhat_t(a P_A) = a^-1 qhat_t(P_A) is
                # not, and without this the estimator EMA reweights its own
                # history by a drifting scale.
                #
                # Normalized HERE and not after the EMA update below: rescaling
                # the buffer in place would divide the accumulated history by a
                # fresh lambda_max every step, which changes the effective decay
                # instead of leaving beta2 to set it. The buffer stays raw; only
                # what the step consumes is normalized.
                #
                # Product's C_B = BᵀPB / C_A = AQAᵀ get NO such normalization
                # (they are the `elif` above): they are induced from the already
                # normalized P, Q and the current A, B rather than independently
                # fitted, so their scale is part of the pullback geometry and
                # `app:damping` relative-damps them at true scale.
                if timer: timer.start("op_rr_normalize")   # lambda_max(P_A), lambda_max(Q_B) for the free-factor normalization
                if self.rr_diagonal:
                    # For a diagonal PSD slot lambda_max is exactly its largest
                    # diagonal entry; do not run a dense power iteration.
                    lamLA = PA.diagonal(dim1=-2, dim2=-1).amax(dim=-1)
                    lamRB = QB.diagonal(dim1=-2, dim2=-1).amax(dim=-1)
                else:
                    from .spectral import lambda_max_power_iter_psd_batched as _lmax_b
                    lamLA, _ = _lmax_b(self._sym(PA), n_iters=8)
                    lamRB, _ = _lmax_b(self._sym(QB), n_iters=8)
                PA = PA / lamLA.reshape(-1, 1, 1).clamp_min(1e-30)
                QB = QB / lamRB.reshape(-1, 1, 1).clamp_min(1e-30)
                if timer: timer.stop()
            if timer: timer.start("cw_basis_proj")
            # Relative-damped inverse-sqrt factors (-1/2 power) for the small (λ)
            # and large (D) sides; needed by both the outer sandwich and the
            # KL-Shampoo inner core. evA/evB are the Rayleigh eigenvalues of the
            # curvature in the current eigenbasis.
            # S_A^{-1/2}, S_B^{-1/2} applied as closures _whA/_whB; S_A^{-1}, S_B^{-1}
            # as PAinv_full/QBinv_full. eigh: Q diag(λ^{-1/2}) Qᵀ from the QR
            # eigenbasis + Rayleigh λ. higham: the batched Newton–Schulz inverse-sqrt
            # of the small-side Gram directly (form-once: S^{-1} = S^{-1/2} @ S^{-1/2}).
            PAh = QBh = None
            if self.rr_identity:
                # C_B = C_A = I: the whiteners and their squares are the identity, so
                # skip the inverse-sqrt entirely (it is the dominant per-step cost).
                # The identity must be EXACT here, not the damped inverse-sqrt of I:
                # a scalar slot cI cancels from the direction (msign is scale-invariant
                # and the ρ/σ_max rescale removes c^{-1/2}) but NOT from the p, q
                # updates below, which read PAinv_full/QBinv_full unnormalized and
                # would carry c into the metric.
                def _whA(x): return x
                def _whB(x): return x
                PAinv_full = PA        # already pinned to I above
                QBinv_full = QB
            elif _eigh:
                evA = (UA * (PA @ UA)).sum(dim=1)
                evB = (UB * (QB @ UB)).sum(dim=1)
                lamA = self._rdinv(evA); lamB = self._rdinv(evB)
                def _whA(x): return UA @ ((UAt @ x) * lamA.unsqueeze(-1))
                def _whB(x): return ((x @ UB) * lamB.unsqueeze(1)) @ UBt
                PAinv_full = UA @ ((lamA * lamA).unsqueeze(-1) * UAt)
                QBinv_full = UB @ ((lamB * lamB).unsqueeze(-1) * UBt)
            elif self.precond_method == "gram_ns":
                # Polar-Express Gram Newton–Schulz (gram_ns_inv_sqrt docstring). fp32,
                # eigh-free, fresh every step (no stale eigenbasis); ~wall-parity with
                # the amortized eigh/QR path at production cadence, not a speedup.
                # THIS IS THE PRODUCTION PATH, and it recomputes PAh/QBh from the
                # CURRENT PA/QB on EVERY step — so `precond_refresh_every` (which only
                # gates the eigh QR refresh in step()) is inert here regardless of what
                # the config or the sweep wrapper's `--precond_refresh_every 10` says.
                # eps_relative=True (NOT precond_delta_relative): the eigh path's
                # `_rdinv` damps the NORMALIZED eigenvalues (x/x_max+δ) — i.e. an
                # unconditional δ·λ_max relative floor — so the NS drop-in must do
                # the same to match. The per-pair λ_max scale `_rdinv` also carries
                # washes out (polar is scale-invariant; the σ_max radius rescale
                # removes it), leaving the damping the only thing that must agree.
                if timer: timer.start("op_invsqrt")   # small-side S^{-1/2} via Gram NS (+ form S^{-1})
                # cw_unpinned (−pin / LoRA-Muon step): TRUE-SCALE damping (eps_relative=False) so
                # the whitener carries the native (S+δI)^{-1/2} magnitude, not the λ_max-relative
                # √λ scale the σ_max(W) pin would reabsorb. (With cw_no_diag_curv the curvature
                # coupling that also reads PAinv_full=SAh² is off, so the only effect is the
                # whitener magnitude; with curvature on it shifts the coupling damping negligibly.)
                _wh_rel = not self.cw_unpinned
                if self.rr_diagonal:
                    # A diagonal slot inverts elementwise: no Gram Newton-Schulz,
                    # and the whitening is a row (A) / column (B) rescale rather
                    # than an r x r matmul. Damping matches the matrix path's
                    # convention -- relative to the largest diagonal entry, which
                    # for a diagonal matrix IS its largest eigenvalue.
                    pa_d = PA.diagonal(dim1=-2, dim2=-1).clamp_min(0.0)
                    qb_d = QB.diagonal(dim1=-2, dim2=-1).clamp_min(0.0)
                    if _wh_rel:
                        pa_d = pa_d + self.delta * pa_d.amax(dim=-1, keepdim=True)
                        qb_d = qb_d + self.delta * qb_d.amax(dim=-1, keepdim=True)
                    else:
                        pa_d = pa_d + self.delta
                        qb_d = qb_d + self.delta
                    pa_h = pa_d.rsqrt()
                    qb_h = qb_d.rsqrt()
                    def _whA(x, _h=pa_h): return _h.unsqueeze(-1) * x
                    def _whB(x, _h=qb_h): return x * _h.unsqueeze(-2)
                    # The r x r forms the coupling path and the diagnostics read.
                    PAh = torch.diag_embed(pa_h)
                    QBh = torch.diag_embed(qb_h)
                    PAinv_full = torch.diag_embed(pa_h * pa_h)
                    QBinv_full = torch.diag_embed(qb_h * qb_h)
                elif not (ss_A or ss_B):
                    PAh = gram_ns_inv_sqrt(
                        self._sym(PA), nsteps=self.higham_iters, eps=self.delta,
                        eps_relative=_wh_rel)
                    QBh = gram_ns_inv_sqrt(
                        self._sym(QB), nsteps=self.higham_iters, eps=self.delta,
                        eps_relative=_wh_rel)
                    def _whA(x): return PAh @ x
                    def _whB(x): return x @ QBh
                    PAinv_full = PAh @ PAh
                    QBinv_full = QBh @ QBh
                else:
                    # Small-side whitening (`_small_side_sides`) on the side(s)
                    # where r exceeds the width; the other side is unchanged.
                    if ss_A:
                        KBh_ss = gram_ns_inv_sqrt(
                            self._sym(KB_ss), nsteps=self.higham_iters, eps=self.delta,
                            eps_relative=_wh_rel)
                        KBinv_ss = KBh_ss @ KBh_ss
                        PAh = PAinv_full = None
                    else:
                        PAh = gram_ns_inv_sqrt(
                            self._sym(PA), nsteps=self.higham_iters, eps=self.delta,
                            eps_relative=_wh_rel)
                        PAinv_full = PAh @ PAh
                    if ss_B:
                        KAh_ss = gram_ns_inv_sqrt(
                            self._sym(KA_ss), nsteps=self.higham_iters, eps=self.delta,
                            eps_relative=_wh_rel)
                        KAinv_ss = KAh_ss @ KAh_ss
                        QBh = QBinv_full = None
                    else:
                        QBh = gram_ns_inv_sqrt(
                            self._sym(QB), nsteps=self.higham_iters, eps=self.delta,
                            eps_relative=_wh_rel)
                        QBinv_full = QBh @ QBh
                    # _whA/_whB map INTO the space msign acts on; _unA/_unB map back.
                    if ss_A:
                        def _whA(x): return KBinv_ss @ (Bt_ss @ x)
                        def _unA(z): return Bt_ss.transpose(-2, -1) @ (KBinv_ss @ z)
                    else:
                        def _whA(x): return PAh @ x
                        _unA = _whA
                    if ss_B:
                        def _whB(x): return (x @ At_ss) @ KAinv_ss
                        def _unB(z): return (z @ KAinv_ss) @ At_ss.transpose(-2, -1)
                    else:
                        def _whB(x): return x @ QBh
                        _unB = _whB
                if timer: timer.stop()
            else:  # "higham" — coupled Iannazzo/Denman–Beavers (needs ≥16 iters;
                   # under-converged at the default 10. Kept for the A/B retiming).
                from .utils import spd_inv_sqrt_higham_batched
                PAh = spd_inv_sqrt_higham_batched(
                    self._sym(PA), n_iters=self.higham_iters, eps=self.delta,
                    eps_relative=True)
                QBh = spd_inv_sqrt_higham_batched(
                    self._sym(QB), n_iters=self.higham_iters, eps=self.delta,
                    eps_relative=True)
                def _whA(x): return PAh @ x
                def _whB(x): return x @ QBh
                PAinv_full = PAh @ PAh
                QBinv_full = QBh @ QBh
            # Decoupled r side (cw_rside_estimator / _direction / switch_kind; see __init__):
            # replace the direction's whiteners and/or the estimator's C^-1 by C^-p / I.
            # (p_d, p_e) = (1/2, 1/2) leaves the product objects above untouched.
            if getattr(self, "_rside_decoupled", False) and not self.rr_identity:
                pd, pe = self._rr_p()
                if (pd, pe) != (0.5, 0.5):
                    if ss_A or ss_B:
                        raise ValueError("cw_rside_estimator/direction/switch_kind do not support the "
                                         "small-side (r > width) path")
                    XA = XB = None
                    if pd == 0.0:
                        def _whA(x): return x
                        def _whB(x): return x
                    elif pd != 0.5:
                        XA = self._rr_frac_power(PA, pd)
                        XB = self._rr_frac_power(QB, pd)
                        def _whA(x, _X=XA): return _X @ x
                        def _whB(x, _X=XB): return x @ _X
                    if pe == 0.0:
                        PAinv_full = torch.eye(PA.shape[-1], dtype=PA.dtype, device=PA.device).expand_as(PA).clone()
                        QBinv_full = torch.eye(QB.shape[-1], dtype=QB.dtype, device=QB.device).expand_as(QB).clone()
                    elif pe != 0.5:
                        if pe == pd:
                            PAinv_full = XA @ XA
                            QBinv_full = XB @ XB
                        else:
                            PAinv_full = self._rr_frac_power(PA, 2.0 * pe)
                            QBinv_full = self._rr_frac_power(QB, 2.0 * pe)
            # Current-sample innovation (LowRankCurvatureWhitenLoRA): the step's metric
            # gains the newest rank-r EMA term; returns replacement r x r whiteners
            # (whA, whB) and the d-side whiten / unwhiten maps (A_in, A_out, B_in, B_out).
            # PAinv_full/QBinv_full stay the history ones, so the EMA updates below are
            # unchanged.
            _inn = self._innovation(
                idxs, gA=gA, gB=gB, Aw=Aw, Bw=Bw, PA=PA, QB=QB, PAh=PAh, QBh=QBh, Q=Q, P=P, Q_isqrt=Q_isqrt, P_isqrt=P_isqrt, cb=cb)
            if _inn is not None:
                _whA, _whB = _inn["whA"], _inn["whB"]
            # SOAP v̂ EMA (state update, once) — only the SOAP-curvature arm.
            if self.soap_v:
                gA_basis = UAt @ gA
                gB_basis = gB @ UB
                vA.mul_(beta2).addcmul_(gA_basis, gA_basis, value=1.0 - beta2)
                vB.mul_(beta2).addcmul_(gB_basis, gB_basis, value=1.0 - beta2)
            else:
                if self.cw_nesterov:
                    # Lookahead (mA/mB already updated this step); mirror of per-pair.
                    # No bias correction: 1/bc1 is washed out by polar + σ_max(W) rescale.
                    mhatA = mA.mul(b1).add(gA, alpha=1.0 - b1)
                    mhatB = mB.mul(b1).add(gB, alpha=1.0 - b1)
                else:
                    mhatA = mA / bc1; mhatB = mB / bc1
            grp = [S[i] for i in idxs]
            shadow_due = (
                self.log_heavy_diagnostics
                and self.precond == "factorwise"
                and t % self.diagnostics_every == 0
            )
            if shadow_due:
                A_dtypes = {pairs[i][0].dtype for i in idxs}
                B_dtypes = {pairs[i][1].dtype for i in idxs}
                if len(A_dtypes) != 1 or len(B_dtypes) != 1:
                    raise ValueError(
                        "factorwise shadow shape group mixes parameter dtypes")
                shadow_A_dtype = next(iter(A_dtypes))
                shadow_B_dtype = next(iter(B_dtypes))
                cached_WA = [st.get('v_sigma_WA') for st in grp]
                cached_WB = [st.get('v_sigma_WB') for st in grp]
                shadow_v_WA = (torch.stack(cached_WA).detach().clone()
                               if all(v is not None for v in cached_WA) else None)
                shadow_v_WB = (torch.stack(cached_WB).detach().clone()
                               if all(v is not None for v in cached_WB) else None)
                heldout_grads = getattr(self, "_heldout_factor_grads", None)
                heldout_gA = (torch.stack([heldout_grads[i][0] for i in idxs])
                              if heldout_grads is not None else None)
                heldout_gB = (torch.stack([heldout_grads[i][1] for i in idxs])
                              if heldout_grads is not None else None)
                microbatch_payload = getattr(
                    self, "_factor_microbatch_grads", None)
                if microbatch_payload is not None:
                    microbatch_records = microbatch_payload["grads"]
                    microbatch_gA = torch.stack([
                        torch.stack([record[i][0] for i in idxs])
                        for record in microbatch_records
                    ])
                    microbatch_gB = torch.stack([
                        torch.stack([record[i][1] for i in idxs])
                        for record in microbatch_records
                    ])
                    aggregate_records = microbatch_payload["aggregate_grads"]
                    captured_aggregate_gA = torch.stack([
                        aggregate_records[i][0] for i in idxs])
                    captured_aggregate_gB = torch.stack([
                        aggregate_records[i][1] for i in idxs])
                else:
                    microbatch_gA = microbatch_gB = None
                    captured_aggregate_gA = captured_aggregate_gB = None
            # σ_max(A), σ_max(B) and ρ are loop-invariant (factors don't move until
            # the update is applied after the loop), so compute them once.
            # The σ_max estimates σ_max(A), σ_max(B), σ_max(W_A), σ_max(W_B) feed only ρ and the
            # standard rule's dA = -c_A ρ/σ_max(W_A) W_A (mirror dB). The merged Frobenius rule
            # (not keep_split) recomputes dA, dB from W_A, W_B alone (merged_fro_step), so at
            # cw_picard_iters = 1 those four estimates (8 power iterations each) are read only by
            # the diagnostics record, the factorwise shadow and cw_solved_rho; skip them otherwise.
            diag_due = self.log_basic_diagnostics and t % self.diagnostics_every == 0
            need_sigma = not (self.cw_merged_fro and not self.cw_merged_keep_split
                              and self.cw_picard_iters == 1 and not self.cw_solved_rho
                              and not shadow_due and not diag_due)
            sA = sB = sWA = sWB = None
            if need_sigma:
                if timer: timer.start("op_sigmax_radius")   # σ_max(A),σ_max(B) for the operator-norm radius ρ
                sA = self._smax_warm(Aw, grp, 'v_sigma_A')
                sB = self._smax_warm(Bw, grp, 'v_sigma_B')
                if timer: timer.stop()
            # c_A, c_B: per-factor shape scaling folded into ρ (shape-constant within
            # the group); merged cap ρ(c_A·σmax(B)+c_B·σmax(A))=η preserved.
            cA, cB = self._factor_scales(Aw.shape[-2], Aw.shape[-1], Bw.shape[-2])
            # cw_no_radius: plain η per group. Keep ρ a (ngroups,) tensor (not a
            # python float) so the per-group ρ[j] in the diagnostic record below and
            # the broadcast cA·ρ/σ rescale both stay shape-correct.
            rho = (None if not need_sigma
                   else torch.full_like(sB, float(lr)) if (self.cw_no_radius or self.cw_unpinned)
                   else lr / (cA * sB + cB * sA))
            # No §2.5 pre-rescale: the σ_max momentum-normalization diluted the cross
            # by √(stable_rank) of the whitened momentum (σ_max=1 base has Frobenius
            # √sr ≫ 1), so k≥2 collapsed onto k=1. The cross is added to the raw
            # momentum. (The raw cross/momentum ratio ∝ 1/‖G‖ — loss-scale-dependent,
            # but far larger than the σ_max-diluted version on high-rank factors.)
            # ── Picard block-coordinate loop (cw_picard_iters). k=1 ⇒ the cross-term
            # is never formed (iter 0) ⇒ bit-identical to the pre-Picard step. For
            # k≥2 each iter adds the cross-coupling correction (Jacobi)
            #   g̃_A = m̂_A + (1/η)·Bᵀ P dB A Q   (mirror for B)
            # from kl_shampoo_polar_derivation.md §Cross-coupling (Prop 3): the
            # full-space diagonals P,Q at power 1 — exact for diag_metric
            # (option b), mixed-metric for dense kl (option a). Reassociated to stay
            # in the skinny r×d factors (no dense d_out×d_in). Magnitude is re-pinned
            # (ρ-rescale) every iter, so each dA/dB fed forward is at physical scale
            # and there is no cross-iter normalization drift to track.
            dA = torch.zeros_like(gA)
            dB = torch.zeros_like(gB)
            # The group's low-rank d-side factors (U, K - 1, K^-1/2 - 1), formed ONCE here and read by the whiten,
            # the unwhiten and the sketch update. A traced (compiled) step has no cross-call cache, so each
            # `_lowrank_group` call there re-dequantized the compact int8 U; the eager path read its cache, so
            # the values are the same tensors either way.
            _lrg = self._lowrank_group(idxs) if self.diag_metric else None
            if timer: timer.start("cw_picard")
            for _pic in range(self.cw_picard_iters):
                _fold = False
                if self.soap_v:
                    zA = UA @ ((UAt @ (mA / bc1)) / ((vA / bc2).sqrt() + self.eps))
                    zB = (((mB / bc1) @ UB) / ((vB / bc2).sqrt() + self.eps)) @ UBt
                else:
                    if _pic == 0:
                        inA = mhatA; inB = mhatB
                    else:
                        cross_A = ((Bw.transpose(-2, -1) @ (P_dmp.unsqueeze(-1) * dB)) @ Aw) * Q_dmp.unsqueeze(1)
                        cross_B = P_dmp.unsqueeze(-1) * (Bw @ ((dA * Q_dmp.unsqueeze(1)) @ Aw.transpose(-2, -1)))
                        inA = mhatA + (1.0 / lr) * cross_A
                        inB = mhatB + (1.0 / lr) * cross_B
                    # cw_fold_apply (LowRankCurvatureWhitenLoRA): msign is Gram-form, msign(z) = q(z zᵀ) z, so the
                    # unwhiten folds into the whiten: with a = S m̂ D, z = a R̂^-1/2, y = a R̂^-1 (A side),
                    #   W = S msign(z) R̂^-1/2 D = S q(z zᵀ) y D,
                    # z and y from one projection P = a U and one batched expansion [P C; P C2] Uᵀ (C = K^-1/2 - I,
                    # C2 = 2C + C UᵀU C), the Gram from z itself, and msign's restart Gram in r x r space
                    # (`msign_gram_shared` with the output operand Y, the routine DiMuon calls). B mirrors.
                    _fold = (_pic == 0 and getattr(self, "_fold_on", False) and _lrg is not None
                             and self._balance_capture is None and self._polar_pair_ok(inA, inB, grp))
                    _w16s = None        # cw_step_fuse mgram16w: W's fp16 scales (s_A, s_B) when W is fp16
                    if _fold:
                        if timer: timer.start("op_fold")
                        aA = _whA(inA) * _Qw.unsqueeze(1)
                        aB = _whB(inB) * _Pw.unsqueeze(-1)
                        _fm = "mfro" in self._fuse_parts
                        gcorr = None
                        if "fold_2pass" in self._lowp_parts and "fold_x1" in self._lowp_parts \
                                and torch.compiler.is_compiling():
                            # fold_x1: the stale scales without an amax pass; pass 1 returns max|a s| per row and the
                            # stored max|a| = max|a s| / s (s a power of two: exact), as `_fold_ascale` stores it
                            sA = self._fold_ascale(idxs, "A", None)
                            sB = self._fold_ascale(idxs, "B", None)
                            _w16s = ((self._mgram16_xscale(idxs, "A"), self._mgram16_xscale(idxs, "B"))
                                     if "mgram16w" in self._fuse_parts else None)   # W fp16 from pass 2 (traced)
                            WA, WB = self._fold_2pass_W(_lrg, aA * sA, aB * sB, sA, sB, _Qw, _Pw, _whA, _whB,
                                                        amax_keys=((tuple(idxs), "A"), (tuple(idxs), "B")),
                                                        w16=_w16s)
                        elif "fold_2pass" in self._lowp_parts:    # neither z nor y formed (see __init__)
                            sA = self._fold_ascale(idxs, "A", aA)
                            sB = self._fold_ascale(idxs, "B", aB)
                            if "mgram16w" in self._fuse_parts and torch.compiler.is_compiling():
                                # W written fp16 by pass 2, scaled by last step's ||W||_F (`_mgram16_pair`)
                                _w16s = (self._mgram16_xscale(idxs, "A"), self._mgram16_xscale(idxs, "B"))
                                WA, WB = self._fold_2pass_W(_lrg, aA * sA, aB * sB, sA, sB, _Qw, _Pw, _whA, _whB,
                                                            w16=_w16s)
                            else:
                                WA, WB = self._fold_2pass_W(_lrg, aA * sA, aB * sB, sA, sB, _Qw, _Pw, _whA, _whB)
                                if "mgram16w" in self._fuse_parts:    # eager: the current ||W||_F scale, cast here
                                    _w16s = (self._mgram16_xscale(idxs, "A", WA),
                                             self._mgram16_xscale(idxs, "B", WB.transpose(-2, -1)))
                                    WA = (WA * _w16s[0].view(-1, 1, 1)).half()
                                    WB = (WB * _w16s[1].view(-1, 1, 1)).half()
                        elif "fold_zfree" in self._lowp_parts:    # z never formed: Gram a aᵀ + P C2 Pᵀ (see __init__)
                            sA = self._fold_ascale(idxs, "A", aA)
                            sB = self._fold_ascale(idxs, "B", aB)
                            zA, yA, cA = self._lowrank_y_h(_lrg, "A", aA * sA, self._fold_fused,
                                                          self._fold_zfree_kernel)
                            zB, yB, cB = self._lowrank_y_h(_lrg, "B", aB * sB, self._fold_fused,
                                                          self._fold_zfree_kernel)
                            gcorr = (cA, cB)
                        elif "fold_fp16" in self._lowp_parts:     # exact power-of-two scales, removed below
                            sA = self._fold_ascale(idxs, "A", aA)
                            sB = self._fold_ascale(idxs, "B", aB)
                            # cw_step_fuse "mfro": y leaves the kernel that forms it already scaled by D / s
                            # (W = msign(z) y D / s comes out of msign's output product)
                            zA, yA = self._lowrank_zy_h(_lrg, "A", aA * sA, self._fold_fused,
                                                        yscale=(_Qw.unsqueeze(1) / sA) if _fm else None)
                            zB, yB = self._lowrank_zy_h(_lrg, "B", aB * sB, self._fold_fused,
                                                        yscale=(_Pw.unsqueeze(-1) / sB) if _fm else None)
                        else:
                            sA = sB = None
                            zA, yA = self._lowrank_zy(_lrg, "A", aA)
                            zB, yB = self._lowrank_zy(_lrg, "B", aB)
                            if _fm:
                                yA = yA * _Qw.unsqueeze(1); yB = yB * _Pw.unsqueeze(-1)
                        if "fold_2pass" in self._lowp_parts:
                            pass
                        elif gcorr is not None:      # fold_zfree: fp32 msign on a with the k-sized Gram correction
                            oA, oB = msign_gram_shared((zA, zB), self.ns_steps, self.msign_precision, self.eps,
                                                       Ys=(yA, yB), gram_corr=gcorr,
                                                       gram_kernel=self._fold_zfree_kernel,
                                                       restart_mode=("r" if "fold_rrestart" in self._lowp_parts else
                                                                     "none" if "fold_norestart" in self._lowp_parts
                                                                     else "d"))
                            if sA is not None:
                                oA = oA / sA; oB = oB / sB
                            WA = _whA(oA) * _Qw.unsqueeze(1)
                            WB = _whB(oB) * _Pw.unsqueeze(-1)
                        elif _fm:
                            # cw_step_fuse "mfro" (one-sided: _whA/_whB are the identity): the unwhiten's column
                            # (A) / row (B) scaling and the fold_fp16 scale ride on msign's output operand,
                            # W = msign(z) (y D / s) -- y was scaled where it was formed, no pass over o
                            WA, WB = msign_gram_shared((zA, zB), self.ns_steps, self.msign_precision, self.eps,
                                                       Ys=(yA, yB), kernel=self._msign_kernel)
                        else:
                            oA, oB = msign_gram_shared((zA, zB), self.ns_steps, self.msign_precision, self.eps,
                                                       Ys=(yA, yB), kernel=self._msign_kernel)
                            if sA is not None:
                                oA = oA / sA; oB = oB / sB
                            WA = _whA(oA) * _Qw.unsqueeze(1)
                            WB = _whB(oB) * _Pw.unsqueeze(-1)
                        if timer: timer.stop()
                    else:
                        if timer: timer.start("op_whiten")      # z = S^{-1/2} m̂ D^{-1/2}
                        zA = _whA(inA) * _Qw.unsqueeze(1)
                        zB = _whB(inB) * _Pw.unsqueeze(-1)
                        if _lrg is not None:
                            _lr = _lrg
                            if self._hb_on:     # head-block base on q/k/v B and o A sides (head_block_base)
                                zA = self._hb_apply(idxs, "A", _whA(inA), zA)
                                zB = self._hb_apply(idxs, "B", _whB(inB), zB)
                            zA = self._lowrank_isqrt(_lr, "A", zA)
                            zB = self._lowrank_isqrt(_lr, "B", zB)
                        if _inn is not None:     # the innovated metric's d-side whitening
                            zA = _inn["A_in"](_whA(inA)); zB = _inn["B_in"](_whB(inB))
                        if timer: timer.stop()
                if not _fold:
                    if _pic == 0:
                        # H for the approximate-LMO scores: the matrix msign is about
                        # to be applied to, at Picard iteration 0 only (k>=2 re-forms
                        # zA/zB with the cross-coupling correction).
                        self._maybe_dump_pre_polar(t, idxs, zA, zB)
                        if not torch.compiler.is_compiling() and self._balance_capture is not None:
                            for j, i in enumerate(idxs):     # pre-polar matrices (balance_probe.cw_conds)
                                self._balance_capture[i] = {"zA": zA[j].detach().clone(), "zB": zB[j].detach().clone()}
                    if self.use_polar:
                        if timer: timer.start("op_polar")       # matrix-sign φ(z) via Gram NS (Frobenius pre-norm for PolarExpress + a cache-warming σ_max)
                        # Small-side z has a different shape than the r-side z, so its
                        # warm σ_max start vector is cached under its own key.
                        zB_pre = zB
                        if getattr(self, "_rsw_on", False):
                            # cw_rside_whiten="expected_gram" (LowRankCurvatureWhitenLoRA): the expected r x r Gram
                            # L^-1/2 replaces msign's instantaneous one (_rsw_core).
                            zA, zB = self._rsw_core(idxs, zA, zB, gA, gB, Q_isqrt, P_isqrt)
                        elif self._polar_pair_ok(zA, zB, grp):
                            zA, zB = self._polar_pair(zA, zB)
                        else:
                            zA = self._split_direction_op(
                                zA, grp, 'v_sigma_zA_ss' if ss_A else 'v_sigma_zA', 'A')
                            zB = self._split_direction_op(
                                zB, grp, 'v_sigma_zB_ss' if ss_B else 'v_sigma_zB', 'B')
                        if self.head_split_msign != "off":     # q/k B sides: per-head msign (head_split_msign)
                            zB = self._head_split_B(zB_pre, zB, idxs)
                        if timer: timer.stop()
                    if self.flat_outer:
                        # flat_outer: skip the un-whiten (flat-spectrum probe).
                        WA, WB = zA, zB
                    else:
                        if timer: timer.start("op_unwhiten")    # W = S^{-1/2} φ(z) D^{-1/2}
                        if _inn is not None:
                            WA = _inn["A_out"](_whA(zA)); WB = _inn["B_out"](_whB(zB))
                        elif _lrg is not None:
                            _lr = _lrg
                            if self._hb_on:     # W = R̂^-1/2 φ(z) H̃^-1/2 on the head sides (head_block_base)
                                VA = self._lowrank_isqrt(_lr, "A", _whA(zA))
                                VB = self._lowrank_isqrt(_lr, "B", _whB(zB))
                                WA = self._hb_apply(idxs, "A", VA, VA * Q_isqrt.unsqueeze(1))
                                WB = self._hb_apply(idxs, "B", VB, VB * P_isqrt.unsqueeze(-1))
                            else:
                                WA = self._lowrank_isqrt(_lr, "A", _whA(zA)) * _Qw.unsqueeze(1)
                                WB = self._lowrank_isqrt(_lr, "B", _whB(zB)) * _Pw.unsqueeze(-1)
                        elif ss_A or ss_B:
                            WA = _unA(zA) * Q_isqrt.unsqueeze(1)
                            WB = _unB(zB) * P_isqrt.unsqueeze(-1)
                        else:
                            WA = _whA(zA) * Q_isqrt.unsqueeze(1)
                            WB = _whB(zB) * P_isqrt.unsqueeze(-1)
                        if timer: timer.stop()
                if need_sigma:     # else merged_fro_step below forms dA, dB from W_A, W_B
                    if timer: timer.start("op_sigmax_rescale")  # σ_max(W_A),σ_max(W_B) for the ρ/σ_max operator-norm rescale
                    if mm_rescale:
                        sWA = self._multi_moment_smax(WA)
                        sWB = self._multi_moment_smax(WB)
                    else:
                        sWA = self._smax_warm(WA, grp, 'v_sigma_WA')
                        sWB = self._smax_warm(WB, grp, 'v_sigma_WB')
                    if self.cw_fro_magnitude:
                        # Frobenius rule: rho = eta, divide by ||W||_F (see __init__).
                        rho = torch.full_like(sB, float(lr))
                        sWA = WA.float().flatten(-2).norm(dim=-1).to(sWA.dtype)
                        sWB = WB.float().flatten(-2).norm(dim=-1).to(sWB.dtype)
                    if self._step_schedule is not None and self._sched_factor_fro:
                        sWA = WA.float().flatten(-2).norm(dim=-1).to(sWA.dtype)
                        sWB = WB.float().flatten(-2).norm(dim=-1).to(sWB.dtype)
                    if timer: timer.stop()
                    if self.cw_unpinned:
                        # −pin: apply dX = −η·W RAW (no σ_max(W) rescale) = the family-core native
                        # magnitude (‖Ȧ‖₂ ∝ 1/σ_min(B), unbounded at small B — needs symmetric init).
                        dA = -(cA * rho).view(-1, 1, 1) * WA
                        dB = -self.lora_plus_multiplier * (cB * rho).view(-1, 1, 1) * WB
                    else:
                        dA = -(cA * rho / sWA.clamp_min(self.alg1_magnitude_floor)).view(-1, 1, 1) * WA
                        dB = -self.lora_plus_multiplier * (cB * rho / sWB.clamp_min(self.alg1_magnitude_floor)).view(-1, 1, 1) * WB
            if timer: timer.stop()
            if not torch.compiler.is_compiling() and self._balance_capture is not None:
                self._balance_capture_conds(idxs, _whA, _whB, Q_isqrt, P_isqrt, ss_A or ss_B, _inn)
            if self.cw_solved_rho:
                # Solved magnitude (see __init__): rescale the final dA, dB by
                # the positive root c of  c·s_lin + c²·q̄ = η  with
                # s_lin = ‖B dA + dB A‖₂ measured at the current bound-ρ scale
                # and q̄ = lpm·c_A c_B·ρ² ≥ ‖dB dA‖₂, i.e. ρ_new = c·ρ solves
                # ρ_new·t + ρ_new²·(lpm·c_A c_B) = η with t = s_lin/ρ. Stable
                # root form 2η/(s+√(s²+4q̄η)) — no cancellation at q̄η ≪ s², and
                # q̄ → 0 degrades gracefully to the exact-linear rescale η/s.
                # Post-loop placement is exact for production cw_picard_iters=1;
                # at k≥2 the in-loop cross-terms still see bound-ρ steps.
                if timer: timer.start("op_solved_rho")
                from .spectral import sigma_max_power_iter_prodsum_batched as _smax_ps
                cached = [st.get('v_L') for st in grp]
                vi = torch.stack(cached) if all(c is not None for c in cached) else None
                s_lin, v_L = _smax_ps(Bw, dA, dB, Aw, v_init=vi, n_iters=8)
                for j, st in enumerate(grp):
                    st['v_L'] = v_L[j].detach()
                q_bar = (self.lora_plus_multiplier * cA * cB) * rho * rho
                c_sc = (2.0 * lr) / (s_lin + (s_lin * s_lin + 4.0 * q_bar * lr).sqrt()
                                     ).clamp_min(self.eps)
                dA = dA * c_sc.view(-1, 1, 1)
                dB = dB * c_sc.view(-1, 1, 1)
                rho = rho * c_sc  # diagnostics record the solved ρ
                if timer: timer.stop()
            if self.cw_merged_fro:
                # merged Frobenius rule (see __init__ and merged_fro_step): unit-Frobenius directions W_A, W_B
                # (LoRA+ multiplier on B before s), one per-pair s = lr / ||scale (B dA + dB A)||_F
                if self._mfro_reuse:            # cw_mfro_s_every: last recompute step's s / lr, fresh ||W||
                    dA, dB, s_m, hit = self._mfro_s_reuse_step(idxs, WA, WB, lr)
                elif self.cw_merged_keep_split:   # the standard rule's dA, dB (LoRA+ already in dB), one common s
                    dA, dB, s_m, hit = merged_fro_step(Aw, Bw, -dA, -dB, lr, self.cw_merged_lora_scale,
                                                       1.0, MERGED_FRO_FLOOR_FRAC, factor_norm="keep")
                elif "mfro" in getattr(self, "_fuse_parts", ()):     # cw_step_fuse "mfro": Grams from W
                    dA, dB, s_m, hit = merged_fro_step_wgram(
                        Aw, Bw, WA, WB, lr, self.cw_merged_lora_scale, self.lora_plus_multiplier,
                        MERGED_FRO_FLOOR_FRAC,
                        state=(self._mfro_grams[tuple(idxs)] if self.cw_mfro_gram_resync else None),
                        gram_pair=self._mgram_fn(Aw, idxs, (self._mfro_grams[tuple(idxs)]
                                                            if self.cw_mfro_gram_resync else None), _w16s),
                        w_scale=_w16s)
                else:
                    dA, dB, s_m, hit = merged_fro_step(
                        Aw, Bw, WA, WB, lr, self.cw_merged_lora_scale, self.lora_plus_multiplier,
                        MERGED_FRO_FLOOR_FRAC,
                        gram_dtype=(torch.bfloat16 if "mfro" in self._lowp_parts
                                    else torch.float16 if "mfro_fp16" in self._lowp_parts
                                    else "fp16c" if "mfro_fp16c" in self._lowp_parts else None),
                        state=(self._mfro_grams[tuple(idxs)] if self.cw_mfro_gram_resync else None))
                if self.cw_mfro_s_every > 1 and not self._mfro_reuse:
                    self._mfro_s_store(idxs, s_m, hit, lr)
                if self.merged_fro_floor_hits is None or self.merged_fro_floor_hits.device != hit.device:
                    self.merged_fro_floor_hits = torch.zeros(len(self.pairs), device=hit.device)
                    self.merged_fro_steps = torch.zeros(len(self.pairs), device=hit.device)
                # the group's pair indices on the device, built once: a fresh host-to-device
                # copy every step blocked the host until the queued kernels finished. A traced
                # (compiled) step bakes the indices into the graph as a constant instead: dynamo
                # cannot trace the __dict__ cache (fullgraph error, else a graph break).
                if self._step_compiled is not None and torch.compiler.is_compiling():
                    ix = torch.as_tensor(idxs, device=hit.device)
                else:
                    ix_cache = self.__dict__.setdefault("_merged_fro_ix", {})
                    ix = ix_cache.get((tuple(idxs), hit.device))
                    if ix is None:
                        ix = ix_cache[(tuple(idxs), hit.device)] = torch.as_tensor(idxs, device=hit.device)
                self.merged_fro_floor_hits.index_add_(0, ix, hit.float())
                self.merged_fro_steps.index_add_(0, ix, torch.ones_like(hit, dtype=torch.float32))
                if (self._mfro_dump_path is not None and not torch.compiler.is_compiling()
                        and not self.cw_merged_keep_split):
                    self._mfro_s_dump(idxs, Aw, Bw, WA, WB, s_m, hit, lr)
                rho = s_m  # diagnostics record the per-pair scale
            if shadow_due:
                shadow_stats, shadow_directions = self._cw_shadow_factorwise_records(
                        t=t,
                        cb=cb,
                        PA_raw=PA_raw,
                        QB_raw=QB_raw,
                        PA_lag=PA,
                        QB_lag=QB,
                        PAh_lag=PAh,
                        QBh_lag=QBh,
                        gA=gA,
                        gB=gB,
                        Aw=Aw,
                        Bw=Bw,
                        mhatA=mhatA,
                        mhatB=mhatB,
                        Q_isqrt=Q_isqrt,
                        P_isqrt=P_isqrt,
                        cA=cA,
                        cB=cB,
                        rho=rho,
                        dA_lag=dA,
                        dB_lag=dB,
                        v_sigma_WA=shadow_v_WA,
                        v_sigma_WB=shadow_v_WB,
                        A_dtype=shadow_A_dtype,
                        B_dtype=shadow_B_dtype,
                        heldout_gA=heldout_gA,
                        heldout_gB=heldout_gB,
                        microbatch_gA=microbatch_gA,
                        microbatch_gB=microbatch_gB,
                        captured_aggregate_gA=captured_aggregate_gA,
                        captured_aggregate_gB=captured_aggregate_gB,
                    )
                self._last_cw_shadow_batches.append(shadow_stats)
                if heldout_gA is not None:
                    for j, i in enumerate(idxs):
                        self._last_cw_heldout_directions[i] = {
                            "A_pre": Aw[j].detach(),
                            "B_pre": Bw[j].detach(),
                            **{
                                label: (dA_probe[j].detach(), dB_probe[j].detach())
                                for label, (dA_probe, dB_probe)
                                in shadow_directions.items()
                            },
                        }
            if timer: timer.start("cw_curv_grams")
            if self.kl_coupled:
                if self.center_stats:
                    # LAGGED mean: center g_t by m_{t-1} (bias-corrected), then update m_t.
                    # Step 1 (m_0 = 0) is uncentered; excluding g_t avoids the self-inclusion
                    # bias E[(g - m_t)^2] < Sigma and the zero statistic at step 1.
                    gmA_prev = torch.stack([S[i]['gmean_A'] for i in idxs])
                    gmB_prev = torch.stack([S[i]['gmean_B'] for i in idxs])
                    if int(t) > 1:
                        _bcm = 1.0 - cb ** (int(t) - 1)
                        gA_st = gA - gmA_prev / _bcm
                        gB_st = gB - gmB_prev / _bcm
                    else:
                        gA_st, gB_st = gA, gB
                    gmA = gmA_prev.mul(cb).add_(gA, alpha=1.0 - cb)
                    gmB = gmB_prev.mul(cb).add_(gB, alpha=1.0 - cb)
                else:
                    gA_st, gB_st = gA, gB
                # Coupled KL fixed point (Prop 4): each Gram whitens g by the
                # OTHER factor's relative-damped inverse before forming, with 1/d
                # normalizers — the streaming flip-flop toward the matrix-normal
                # MLE. Q_isqrt² and P_isqrt² are the diagonal inverses.
                # At warmup the factors are zero ⇒ _rdinv returns ones ⇒ identity
                # whitening ⇒ first alternation is one-sided Shampoo.
                r = gA_st.shape[1]; d_in = gA_st.shape[2]; d_out = gB_st.shape[1]
                Q_inv = Q_isqrt.square()
                P_inv = P_isqrt.square()
                PAinv = PAinv_full
                QBinv = QBinv_full
                # The freeze guards the WHOLE block, not each sub-branch: both
                # the diagonal and the full path write the same P_A/Q_B slots,
                # and the ablation is about whether those slots keep updating.
                if self.rr_factorwise and not self.freeze_factorwise_slots:
                    if self.rr_diagonal:
                        # Only the diagonal of the same outer products. Written
                        # into the diagonal of the r x r buffer so the state
                        # shape, and every checkpoint of it, is unchanged.
                        #   diag((gA_st Q^-1) gA_st^T)_k = sum_j gA_st[k,j]^2 Q^-1[j]
                        #   diag(gB_st^T (P^-1 gB_st))_k = sum_i gB_st[i,k]^2 P^-1[i]
                        # O(r d) rather than the O(r^2 d) matmul, and the result
                        # needs no Gram Newton-Schulz to invert.
                        PA_raw.mul_(cb)
                        QB_raw.mul_(cb)
                        PA_diag = ((gA_st * gA_st) * Q_inv.unsqueeze(1)).sum(dim=2)
                        QB_diag = ((gB_st * gB_st) * P_inv.unsqueeze(-1)).sum(dim=1)
                        PA_raw.diagonal(dim1=-2, dim2=-1).add_(
                            PA_diag, alpha=(1.0 - cb) / d_in)
                        QB_raw.diagonal(dim1=-2, dim2=-1).add_(
                            QB_diag, alpha=(1.0 - cb) / d_out)
                    else:
                        PA_raw.mul_(cb).add_((gA_st * Q_inv.unsqueeze(1)) @ gA_st.transpose(-2, -1),
                                         alpha=(1.0 - cb) / d_in)
                        QB_raw.mul_(cb).add_(gB_st.transpose(-2, -1) @ (gB_st * P_inv.unsqueeze(-1)),
                                         alpha=(1.0 - cb) / d_out)
                if self.rr_est_identity:
                    # C_B = C_A = I, so PAinv/QBinv are the identity and the two
                    # bmms below are `I @ gA_st` and `gB_st @ I`. Skip them: at r=256 the
                    # matmul form costs N·r²·(d_in+d_out) MACs per step against
                    # N·r·(d_in+d_out) for the sum of squares — an r-fold waste on
                    # every step of every one-sided run. Same expression as the
                    # non-coupled branch below, for the same reason.
                    # Low-rank d-side sketch (LowRankCurvatureWhitenLoRA; a no-op here):
                    # PAinv/QBinv are the pinned identities. cw_step_fuse "sketch_sq": the sketch's
                    # projection kernel also returns the two column sums of squares below (None otherwise).
                    want_sq = "sketch_sq" in getattr(self, "_fuse_parts", ())
                    sqs = (self._lowrank_observe(idxs, gA_st, PAinv, gB_st, QBinv, cb, lr=_lrg, want_sq=True)
                           if want_sq else None)
                    if sqs is None:
                        sqs = ((gA_st * gA_st).sum(dim=1), (gB_st * gB_st).sum(dim=2))
                    Q.mul_(cb).add_(sqs[0], alpha=(1.0 - cb) / r)
                    P.mul_(cb).add_(sqs[1], alpha=(1.0 - cb) / r)
                    if not want_sq:
                        self._lowrank_observe(idxs, gA_st, PAinv, gB_st, QBinv, cb, lr=_lrg)
                elif self.rr_diagonal:
                    PAinv_diag = PAinv.diagonal(dim1=-2, dim2=-1)
                    QBinv_diag = QBinv.diagonal(dim1=-2, dim2=-1)
                    Q.mul_(cb).add_(
                        (gA_st.square() * PAinv_diag.unsqueeze(-1)).sum(dim=1),
                        alpha=(1.0 - cb) / r)
                    P.mul_(cb).add_(
                        (gB_st.square() * QBinv_diag.unsqueeze(1)).sum(dim=2),
                        alpha=(1.0 - cb) / r)
                elif ss_A or ss_B:
                    # diag(g_Aᵀ Wh_A² g_A) with Wh_A² = B̃ᵀ K_B^{-2} B̃ on the small
                    # side: the column norms² of K_B^{-1} B̃ g_A (mirror for p).
                    if ss_A:
                        HA = KBinv_ss @ (Bt_ss @ gA_st)
                        Q.mul_(cb).add_(HA.square().sum(dim=1), alpha=(1.0 - cb) / r)
                    else:
                        Q.mul_(cb).add_((gA_st * (PAinv @ gA_st)).sum(dim=1), alpha=(1.0 - cb) / r)
                    if ss_B:
                        HB = (gB_st @ At_ss) @ KAinv_ss
                        P.mul_(cb).add_(HB.square().sum(dim=2), alpha=(1.0 - cb) / r)
                    else:
                        P.mul_(cb).add_((gB_st * (gB_st @ QBinv)).sum(dim=2), alpha=(1.0 - cb) / r)
                else:
                    Q.mul_(cb).add_((gA_st * (PAinv @ gA_st)).sum(dim=1), alpha=(1.0 - cb) / r)
                    P.mul_(cb).add_((gB_st * (gB_st @ QBinv)).sum(dim=2), alpha=(1.0 - cb) / r)
                    self._lowrank_observe(idxs, gA_st, PAinv, gB_st, QBinv, cb, lr=_lrg)
            else:
                # diag_metric recomputes PA/QB from the diagonals each step (above), so
                # do NOT clobber them with a Gram EMA — only accumulate the plain diagonals.
                if self.rr_factorwise and not self.freeze_factorwise_slots:
                    if self.rr_diagonal:
                        PA_raw.mul_(cb)
                        QB_raw.mul_(cb)
                        PA_raw.diagonal(dim1=-2, dim2=-1).add_(
                            (gA * gA).sum(dim=2), alpha=1.0 - cb)
                        QB_raw.diagonal(dim1=-2, dim2=-1).add_(
                            (gB * gB).sum(dim=1), alpha=1.0 - cb)
                    else:
                        PA_raw.mul_(cb).add_(gA @ gA.transpose(-2, -1), alpha=1.0 - cb)
                        QB_raw.mul_(cb).add_(gB.transpose(-2, -1) @ gB, alpha=1.0 - cb)
                # Q and P stay live under the freeze: the ablation is about the
                # r x r slots, not the whole metric.
                Q.mul_(cb).add_((gA * gA).sum(dim=1), alpha=1.0 - cb)
                P.mul_(cb).add_((gB * gB).sum(dim=2), alpha=1.0 - cb)
            if timer: timer.stop()
            if self._rr_marker_pending and self._step_compiled is None:
                self._rr_marker_pending = False
                self._print_rr_marker(idxs, S, None if (ss_A or ss_B) else _whA, PAinv_full)
            # What goes back into the P_A/Q_B buffers. factorwise: the RAW EMA
            # just accumulated above (never the lambda_max-normalized copy the
            # step consumed -- writing that back would rescale the whole history
            # every step). product: the Gram recomputed from A, B this step, so
            # the eigh eigenbasis refresh in step() tracks it. one-sided: the
            # pinned identity, idempotent.
            PA_st, QB_st = ((PA_raw, QB_raw) if self.rr_factorwise
                            else (PA, QB))
            if self._step_schedule is not None:
                # per-pair ||B dA + dB A||_F from r x r Grams of the pre-step factors
                dAf, dBf = dA.float(), dB.float()
                Af, Bf = Aw.float(), Bw.float()
                t2 = ((Bf.transpose(-2, -1) @ Bf) * (dAf @ dAf.transpose(-2, -1))).sum((-2, -1)) \
                    + ((dBf.transpose(-2, -1) @ dBf) * (Af @ Af.transpose(-2, -1))).sum((-2, -1)) \
                    + 2.0 * ((Bf.transpose(-2, -1) @ dBf) * (dAf @ Af.transpose(-2, -1))).sum((-2, -1))
                self._sched_buf.append((list(idxs), dA, dB, t2.clamp_min(0.0).sqrt()))
            # Write-back as multi-tensor (foreach) ops over the group's pairs: one launch per
            # state tensor kind instead of one per pair. Elementwise and per pair, so the
            # values are bitwise those of the per-pair add_/copy_.
            As = [pairs[i][0] for i in idxs]
            Bs = [pairs[i][1] for i in idxs]
            if stk is not None:
                if diag_due:            # the diagnostic record reads the pre-step factors below
                    Aw, Bw = Aw.clone(), Bw.clone()
                stk["A"].add_(dA)
                stk["B"].add_(dB)
            else:
                _foreach_add_cast(As, dA)
                _foreach_add_cast(Bs, dB)
            if diag_due:
                for j, i in enumerate(idxs):
                    self._last_cw_diag_records.append(self._cw_diag_record(
                        A_post=As[j],
                        B_post=Bs[j],
                        A_pre=Aw[j],
                        B_pre=Bw[j],
                        dA=dA[j],
                        dB=dB[j],
                        lr=lr,
                        rho=rho[j],
                        sigma_A=sA[j],
                        sigma_B=sB[j],
                        sigma_WA=sWA[j],
                        sigma_WB=sWB[j],
                    ))
            grp_copy = ([] if stk is not None else [('m_A', mA), ('m_B', mB)]) + [('Q', Q), ('P', P)]
            if self.soap_v:
                grp_copy += [('v_A', vA), ('v_B', vB)]
            # A small-side group never forms the r x r Gram; its (write-only
            # on the product+gram_ns path) slot keeps its stored value.
            if not ss_A and not self._rr_slots_shared:      # shared slots already hold the pinned I
                grp_copy.append(('P_A', PA_st))
            if not ss_B and not self._rr_slots_shared:
                grp_copy.append(('Q_B', QB_st))
            if self.kl_coupled and self.center_stats:
                grp_copy += [('gmean_A', gmA), ('gmean_B', gmB)]
            for key, src in grp_copy:
                torch._foreach_copy_([S[i][key] for i in idxs], list(src.unbind(0)))
            if not (self._step_compiled is not None and torch.compiler.is_compiling()):
                if stk is not None:
                    stk["gA"].zero_(); stk["gB"].zero_()
                else:
                    torch._foreach_zero_([p.grad for p in As + Bs])     # compiled: zeroed after the graph



class RotatedCurvatureWhitenLoRA(CurvatureWhitenLoRA):
    """CurvatureWhitenLoRA with P, Q diagonal in an ADAPTIVE basis.

    P = R_B diag(p) R_Bᵀ and Q = R_A diag(q) R_Aᵀ, with R_A (d_in x d_in) and
    R_B (d_out x d_out) orthogonal. Because msign commutes with orthogonal
    factors, the dense-(P, Q) update equals the unmodified diagonal step run on
    the rotated factors and gradients,
        Ā = A R_A,  B̄ = R_Bᵀ B,  ḡ_A = g_A R_A,  ḡ_B = R_Bᵀ g_B,
    rotated back: dA = dĀ R_Aᵀ, dB = R_B dB̄. So this class rotates into the
    basis, calls CurvatureWhitenLoRA.step() unchanged (its p, q, momentum and
    r x r state all live in the rotated coordinates), and maps the UPDATE back
    (A is never round-tripped through the rotation, so no drift accumulates).

    The basis is refreshed every `basis_refresh_every` steps to the eigenvectors
    of a dense EMA of the same coupled KL statistic the diagonal fits,
        Q_d <- b Q_d + (1-b)/r g_Aᵀ C_B⁻¹ g_A,   P_d <- b P_d + (1-b)/r g_B C_A⁻¹ g_Bᵀ,
    with p, q reset to its eigenvalues and the momentum re-expressed in the new
    basis. Before the first refresh R = I, i.e. the step is the diagonal one.
    Refreshing every step makes (P, Q) the dense fit; refreshing rarely keeps a
    stale basis with a live diagonal. `basis_max_dim` leaves any side wider than
    it diagonal (R = I, no dense state), as Shampoo-style max_precond_dim caps do;
    `basis_min_dim` leaves any side narrower than it diagonal.
    `basis_freeze_spectrum` also freezes the diagonal of every rotated side
    between refreshes at the eigenvalues the refresh set, so the metric
    R diag(q) Rᵀ equals the dense EMA at the refresh and is held fixed until
    the next one (the whole metric is stale, not just its basis).
    `basis_split_k` > 0 keeps, on each rotated side, the k largest-eigenvalue
    directions of the dense metric (chosen at each refresh) as a head with their
    live spectrum, sets the remaining tail's diagonal to its mean every step (an
    isotropic tail, so the tail step does not depend on the basis inside the
    complement), and takes the matrix sign of head and tail separately:
    msign(Z m_H) + msign(Z m_T) (see _split_direction_op).

    `basis_share="input_streams"` rotates only the A (input) sides of modules
    that read the same activations -- per layer, q/k/v (attention input) and
    gate/up (MLP input) -- and gives each such stream ONE basis: one dense EMA
    per stream, fed by every member's statistic gAᵀC_B⁻¹gA/r normalized by that
    member's running trace, eigendecomposed at each refresh. Each member keeps
    its own live diagonal and momentum in the shared basis; at a refresh both
    are carried into the new basis (q_new = diag(Tᵀ diag(q_old) T), T = R_oldᵀ
    R_new). Every other side stays diagonal. (Each member stores its own copy of
    R so checkpoints restore it; the design needs one per stream.)

    Memory: two d x d matrices per rotated side (R and its dense EMA). This is a
    ceiling experiment, not a lightweight optimizer.
    """

    _SHARE_STREAMS = {"q_proj": "attn_in", "k_proj": "attn_in", "v_proj": "attn_in",
                      "gate_proj": "mlp_in", "up_proj": "mlp_in"}

    def __init__(self, model, *args, basis_refresh_every=50, basis_max_dim=None,
                 basis_min_dim=None, basis_freeze_spectrum=False, basis_split_k=0,
                 basis_share=None, basis_sketch_rows=0, basis_nystrom_cols=0,
                 basis_nystrom_whiten=False,
                 basis_rank_k=0, dump_query_every=0, dump_query_dir=None,
                 dump_query_pairs=None, dump_stream_dir=None, **kwargs):
        super().__init__(model, *args, **kwargs)
        if not (self.kl_coupled and not self.soap_v and self.use_polar):
            raise ValueError("RotatedCurvatureWhitenLoRA supports the kl-coupled, "
                             "soap_v=False, use_polar=True (kl-diag-polar) branch only.")
        if self.rr_identity or self.rr_factorwise:
            raise ValueError("RotatedCurvatureWhitenLoRA supports precond='product' only.")
        if self.cw_picard_iters != 1 or self.rdinv_variant != "A" or self.flat_outer:
            raise ValueError("RotatedCurvatureWhitenLoRA requires cw_picard_iters=1, "
                             "rdinv_variant='A', flat_outer=False.")
        self.basis_refresh_every = int(basis_refresh_every)
        if self.basis_refresh_every < 1:
            raise ValueError("basis_refresh_every must be >= 1")
        self.basis_max_dim = None if basis_max_dim is None else int(basis_max_dim)
        self.basis_min_dim = None if basis_min_dim is None else int(basis_min_dim)
        self.basis_freeze_spectrum = bool(basis_freeze_spectrum)
        self.basis_split_k = int(basis_split_k)
        if self.basis_split_k and (self.basis_freeze_spectrum or int(basis_rank_k)):
            raise ValueError("basis_split_k is not combined with basis_freeze_spectrum / basis_rank_k")
        # 0 = use the dense EMA as is. k > 0 = truncate it at each refresh to
        # diagonal + rank k (see _truncate_diag_lowrank) before taking the basis:
        # an emulation of a diag + low-rank metric that still holds dense state.
        self.basis_rank_k = int(basis_rank_k)
        # Diagnostic dump (scripts/diag/query_union.py): every `dump_query_every`
        # steps, for the listed pair indices, save A, B, the momenta M_A, M_B in
        # original coordinates, and the dense-metric queries Z_A = Q^-1 M_Aᵀ,
        # Z_B = P^-1 M_B (damped as the step damps them). Nothing about the update
        # changes. Stored as same-named attributes so optimizer_config_dict
        # records them.
        self.dump_query_every = int(dump_query_every or 0)
        self.dump_query_dir = str(dump_query_dir) if dump_query_dir else None
        self.dump_query_pairs = dump_query_pairs
        if self.dump_query_every > 0 and not self.dump_query_dir:
            raise ValueError("dump_query_every > 0 requires dump_query_dir")
        # Streaming dump (scripts/diag/action_replay.py): EVERY step, for the
        # dump_query_pairs, save the exact inputs of the dense-EMA update -- raw
        # factor gradients g_A, g_B and the damped r x r inverses C_B^-1, C_A^-1
        # the update used -- plus the pre-step factors and the post-step momenta,
        # all in original coordinates. The first streamed step also saves the
        # dense statistics Cd_A, Cd_B before that step's update, so offline
        # Q_t = b Q_{t-1} + (1-b)/r g_Aᵀ C_B^-1 g_A is rebuilt exactly.
        self.dump_stream_dir = str(dump_stream_dir) if dump_stream_dir else None
        self._stream_started = False
        # 0 = keep the dense EMA Cd (d x d). l > 0 = replace it by an l-row
        # exponentially weighted frequent-directions sketch Sk (l x d) of the same
        # EMA plus its exact diagonal Dg (O(l d + d) state); the refresh
        # reconstructs Q_sk = Skᵀ Sk + Diag(Dg - diag(Skᵀ Sk))_+ in place of Cd.
        self.basis_sketch_rows = int(basis_sketch_rows or 0)
        # 0 = off. l > 0 = replace the dense EMA by a Nyström sketch: a probe
        # Om (d x l, orthonormal) and the exact EMA action Ny = Q Om, plus the exact
        # diagonal Dg. At a refresh, Q_hat = Nyström(Ny, Om) + Diag(Dg - diag)_+
        # stands in for Cd; then Om is re-seeded to [top-k eigenvectors of Q_hat |
        # l - k Gaussian columns] and Ny = Q_hat Om (k = basis_rank_k).
        self.basis_nystrom_cols = int(basis_nystrom_cols or 0)
        # Whitened Nyström: samples and probes live in Dw^-1/2 coordinates, Dw the
        # exact diagonal at the last refresh (fixed in between; ones before the first).
        self.basis_nystrom_whiten = bool(basis_nystrom_whiten)
        if (self.basis_sketch_rows or self.basis_nystrom_cols) and (
                basis_share or self.dump_stream_dir or self.dump_query_every):
            raise ValueError("sketch estimators are not combined with basis_share / stream / query dumps")
        if self.basis_sketch_rows and self.basis_nystrom_cols:
            raise ValueError("choose one of basis_sketch_rows / basis_nystrom_cols")
        self.basis_share = basis_share or None
        self._share_groups = {}          # stream key -> [pair index], owner first
        if self.basis_share is not None:
            if self.basis_share != "input_streams":
                raise ValueError(f"unknown basis_share {basis_share!r}")
            if (self.basis_max_dim is not None or self.basis_min_dim is not None or self.basis_split_k
                    or self.basis_rank_k or self.basis_freeze_spectrum or self.dump_stream_dir
                    or self.dump_query_every):
                raise ValueError("basis_share is not combined with the other basis_* / dump options")
            import re as _re
            names = [nm for _, _, nm in collect_lora_pairs_named(model)]
            if len(names) != len(self.pairs):
                raise RuntimeError("named LoRA pairs do not line up with the optimizer's pairs")
            for i, nm in enumerate(names):
                m = _re.search(r"layers\.(\d+)\..*?\b(\w+_proj)\b", nm)
                if m and m.group(2) in self._SHARE_STREAMS:
                    self._share_groups.setdefault((int(m.group(1)), self._SHARE_STREAMS[m.group(2)]), []).append(i)
            if not self._share_groups:
                raise ValueError("basis_share found no layers.<i>.<q|k|v|gate|up>_proj LoRA modules")
            for key, idxs in self._share_groups.items():
                dims = {self.pairs[i][0].shape[1] for i in idxs}
                if len(dims) != 1:
                    raise ValueError(f"stream {key} mixes input widths {dims}")
            self._share_member = {i: key for key, idxs in self._share_groups.items() for i in idxs}
            for key, idxs in self._share_groups.items():
                d = self.pairs[idxs[0]][0].shape[1]
                dev = self.pairs[idxs[0]][0].device
                for i in idxs:
                    st = self.pair_state[i]
                    st["R_A"] = torch.eye(d, dtype=torch.float32, device=dev)
                    st["sc_A"] = torch.zeros((), dtype=torch.float32, device=dev)
                self.pair_state[idxs[0]]["Cd_A"] = torch.zeros((d, d), dtype=torch.float32, device=dev)
        else:
            self._share_member = {}
        for i, (A, B) in enumerate(self.pairs):
            if self.basis_share is not None:
                break
            st = self.pair_state[i]
            for side, d in (("A", A.shape[1]), ("B", B.shape[0])):
                if ((self.basis_max_dim is None or d <= self.basis_max_dim)
                        and (self.basis_min_dim is None or d >= self.basis_min_dim)):
                    st[f"R_{side}"] = torch.eye(d, dtype=torch.float32, device=A.device)
                    if self.basis_sketch_rows:
                        ell = min(self.basis_sketch_rows, d)
                        st[f"Sk_{side}"] = torch.zeros((ell, d), dtype=torch.float32, device=A.device)
                        st[f"Dg_{side}"] = torch.zeros(d, dtype=torch.float32, device=A.device)
                    elif self.basis_nystrom_cols:
                        ell = min(self.basis_nystrom_cols, d)
                        g = torch.Generator(device="cpu").manual_seed(1000 * i + (0 if side == "A" else 1))
                        Om = torch.linalg.qr(torch.randn(d, ell, generator=g))[0].to(A.device)
                        st[f"Om_{side}"] = Om
                        st[f"Ny_{side}"] = torch.zeros((d, ell), dtype=torch.float32, device=A.device)
                        st[f"Dg_{side}"] = torch.zeros(d, dtype=torch.float32, device=A.device)
                        if self.basis_nystrom_whiten:
                            st[f"Dw_{side}"] = torch.ones(d, dtype=torch.float32, device=A.device)
                    else:
                        st[f"Cd_{side}"] = torch.zeros((d, d), dtype=torch.float32, device=A.device)

    @staticmethod
    def _fd_update(Sk, Z, cb):
        """One exponentially weighted frequent-directions step on the sketch
        Sk (l x d): stack [sqrt(cb) Sk; sqrt(1-cb) Z] and keep its top l right
        singular directions shrunk by the (l+1)-th squared singular value
        (Liberty 2013). Z (r x d) is this step's sample factor, H = Zᵀ Z. With
        l >= d nothing is shrunk and SkᵀSk is the EMA exactly."""
        ell = Sk.shape[0]
        Y = torch.cat([Sk * cb ** 0.5, Z * (1.0 - cb) ** 0.5])
        G = Y @ Y.T
        ev, U = torch.linalg.eigh(0.5 * (G + G.T))
        ev, U = ev.flip(0).clamp_min(0), U.flip(1)
        cut = ev[ell] if ev.numel() > ell else ev.new_zeros(())
        keep = (ev[:ell] - cut).clamp_min(0)
        V = (U[:, :ell].T @ Y) / ev[:ell].clamp_min(1e-30).sqrt().unsqueeze(1)
        Sk.copy_(keep.sqrt().unsqueeze(1) * V)

    @staticmethod
    def _nystrom(Y, Om):
        """Fixed-rank PSD Nyström reconstruction from Y = Q Om (Tropp, Yurtsever,
        Udell & Cevher 2017): a small shift nu for stability, C = chol(Omᵀ Y_nu),
        F = Y_nu C^-T = U S Vᵀ, Q_low = U (S² - nu)_+ Uᵀ."""
        nu = 1e-6 * Y.norm()
        Yn = Y + nu * Om
        Bm = Om.T @ Yn
        C = torch.linalg.cholesky(0.5 * (Bm + Bm.T))
        F = torch.linalg.solve_triangular(C, Yn.T, upper=False).T
        U, S, _ = torch.linalg.svd(F, full_matrices=False)
        return (U * (S.square() - nu).clamp_min(0)) @ U.T

    def _sketch_sample(self, st, side, g, Ci, cb, r):
        """Fold H = gᵀ Ci g / r (A side, g = g_A) or g Ci gᵀ / r (B side, g = g_Bᵀ
        passed in) into the side's sketch and exact diagonal."""
        K = torch.linalg.cholesky(0.5 * (Ci + Ci.T))
        Z = K.T @ g / r ** 0.5                     # r x d, Zᵀ Z = gᵀ Ci g / r
        if self.basis_nystrom_cols:
            Om = st[f"Om_{side}"]
            Zw = Z * st[f"Dw_{side}"].rsqrt().unsqueeze(0) if self.basis_nystrom_whiten else Z
            st[f"Ny_{side}"].mul_(cb).add_(Zw.T @ (Zw @ Om), alpha=1.0 - cb)
        else:
            self._fd_update(st[f"Sk_{side}"], Z, cb)
        st[f"Dg_{side}"].mul_(cb).add_(Z.square().sum(0), alpha=1.0 - cb)

    def _damped_inv_rr(self, C):
        lam, _ = lambda_max_power_iter_psd_batched(C.unsqueeze(0), n_iters=16)
        C = 0.5 * (C + C.T) + self.delta * lam.clamp_min(1e-30) * torch.eye(
            C.shape[0], dtype=C.dtype, device=C.device)
        return torch.cholesky_inverse(torch.linalg.cholesky(C))

    def _damped_diag(self, x):
        m = x.max()
        return torch.ones_like(x) if m <= 0 else x / m + self.delta

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("RotatedCurvatureWhitenLoRA does not support a closure.")
        cb = self.curvature_beta
        saved = []
        stream = {} if self.dump_stream_dir else None
        stream_pairs = ({int(x) for x in str(self.dump_query_pairs).split(",")}
                        if self.dump_query_pairs else set(range(len(self.pairs))))
        share_acc = {}                   # stream key -> this step's normalized mean statistic
        for i, (A, B) in enumerate(self.pairs):
            st = self.pair_state[i]
            RA, RB = st.get("R_A"), st.get("R_B")
            r = A.shape[0]
            for side, k in (("A", "Q"), ("B", "P")):
                head = st.get(f"polar_head_{side}")
                if head is not None:      # isotropic tail: its diagonal -> its mean
                    tail = head == 0
                    st[k][tail] = st[k][tail].mean()
            Af, Bf = A.detach().float(), B.detach().float()
            gA, gB = A.grad.float(), B.grad.float()
            Abar = Af @ RA if RA is not None else Af
            Bbar = RB.T @ Bf if RB is not None else Bf
            # dense coupled-KL EMA, whitened by the other side's current metric
            pt, qt = self._damped_diag(st["P"]), self._damped_diag(st["Q"])
            if i in self._share_member:
                C_B = Bbar.T @ (pt.unsqueeze(1) * Bbar)
                H = (gA.T @ self._damped_inv_rr(C_B)) @ gA / r
                st["sc_A"].mul_(cb).add_(H.diagonal().sum(), alpha=1.0 - cb)
                key = self._share_member[i]
                acc = share_acc.setdefault(key, torch.zeros_like(H))
                acc.add_(H / (st["sc_A"].clamp_min(1e-30) * len(self._share_groups[key])))
            elif RA is not None:
                C_B = Bbar.T @ (pt.unsqueeze(1) * Bbar)
                CBi = self._damped_inv_rr(C_B)
                X = gA.T @ CBi
                if stream is not None and i in stream_pairs:
                    rec = stream.setdefault(i, {})
                    rec.update(gA=gA.detach().cpu().clone(), CBinv=CBi.cpu().clone(),
                               A=Af.cpu().clone(), B=Bf.cpu().clone())
                    if not self._stream_started:
                        rec["Cd_A_before"] = st["Cd_A"].cpu().clone()
                if self.basis_sketch_rows or self.basis_nystrom_cols:
                    self._sketch_sample(st, "A", gA, CBi, cb, r)
                else:
                    st["Cd_A"].mul_(cb).add_(X @ gA, alpha=(1.0 - cb) / r)
            if RB is not None:
                C_A = (Abar * qt) @ Abar.T
                CAi = self._damped_inv_rr(C_A)
                X = gB @ CAi
                if stream is not None and i in stream_pairs:
                    rec = stream.setdefault(i, {})
                    rec.update(gB=gB.detach().cpu().clone(), CAinv=CAi.cpu().clone())
                    if not self._stream_started:
                        rec["Cd_B_before"] = st["Cd_B"].cpu().clone()
                if self.basis_sketch_rows or self.basis_nystrom_cols:
                    self._sketch_sample(st, "B", gB.T, CAi, cb, r)
                else:
                    st["Cd_B"].mul_(cb).add_(X @ gB.T, alpha=(1.0 - cb) / r)
            saved.append((A.detach().clone(), B.detach().clone(),
                          Abar.clone(), Bbar.clone()))
            A.data.copy_(Abar.to(A.dtype)); B.data.copy_(Bbar.to(B.dtype))
            A.grad.copy_((gA @ RA if RA is not None else gA).to(A.grad.dtype))
            B.grad.copy_((RB.T @ gB if RB is not None else gB).to(B.grad.dtype))

        # The parent folds this step's gradient into Q/P at the END of its step
        # (after forming the direction), so restoring afterwards is an exact freeze.
        # pair_state step counts completed steps; a refresh has happened once it
        # reaches basis_refresh_every (refresh runs after step % K == 0).
        frozen = {}
        if self.basis_freeze_spectrum and self.pair_state[0]["step"] >= self.basis_refresh_every:
            for i in range(len(self.pairs)):
                st = self.pair_state[i]
                frozen[i] = {k: st[k].clone() for side, k in (("A", "Q"), ("B", "P"))
                             if f"R_{side}" in st}

        for key, acc in share_acc.items():
            Cd = self.pair_state[self._share_groups[key][0]]["Cd_A"]
            Cd.mul_(cb).add_(acc, alpha=1.0 - cb)

        super().step()

        for i, keep in frozen.items():
            for k, v in keep.items():
                self.pair_state[i][k].copy_(v)

        for i, (A, B) in enumerate(self.pairs):
            st = self.pair_state[i]
            RA, RB = st.get("R_A"), st.get("R_B")
            A0, B0, Abar, Bbar = saved[i]
            dA = A.detach().float() - Abar
            dB = B.detach().float() - Bbar
            A.data.copy_((A0.float() + (dA @ RA.T if RA is not None else dA)).to(A.dtype))
            B.data.copy_((B0.float() + (RB @ dB if RB is not None else dB)).to(B.dtype))

        step = self.pair_state[0]["step"]
        if stream is not None:
            for i, rec in stream.items():
                st = self.pair_state[i]
                RA, RB = st.get("R_A"), st.get("R_B")
                rec["M_A"] = (st["m_A"].float() @ RA.T if RA is not None else st["m_A"].float()).cpu()
                rec["M_B"] = (RB @ st["m_B"].float() if RB is not None else st["m_B"].float()).cpu()
            os.makedirs(self.dump_stream_dir, exist_ok=True)
            torch.save({"step": step, "curvature_beta": cb, "delta": self.delta, "pairs": stream},
                       os.path.join(self.dump_stream_dir, f"step_{step:06d}.pt"))
            self._stream_started = True
        if self.dump_query_every > 0 and step % self.dump_query_every == 0:
            self._dump_queries(step)
        if step % self.basis_refresh_every == 0:
            self._refresh_bases()

    @torch.no_grad()
    def _dump_queries(self, step):
        idxs = ([int(x) for x in str(self.dump_query_pairs).split(",")]
                if self.dump_query_pairs else range(len(self.pairs)))
        out = {"step": step, "delta": self.delta, "pairs": {}}
        for i in idxs:
            A, B = self.pairs[i]
            st = self.pair_state[i]
            rec = {"A": A.detach().float().cpu(), "B": B.detach().float().cpu()}
            for side, dkey, mkey in (("A", "Q", "m_A"), ("B", "P", "m_B")):
                R = st.get(f"R_{side}")
                mbar = st[mkey].float()
                qt = self._damped_diag(st[dkey].float())
                if side == "A":      # m̄_A = M_A R_A;  Z_A = R diag(1/q̃) Rᵀ M_Aᵀ = R (m̄_Aᵀ / q̃)
                    M = mbar @ R.T if R is not None else mbar
                    Zbar = mbar.T / qt.unsqueeze(1)
                    Z = R @ Zbar if R is not None else Zbar
                else:                # m̄_B = R_Bᵀ M_B;  Z_B = R (m̄_B / p̃)
                    M = R @ mbar if R is not None else mbar
                    Zbar = mbar / qt.unsqueeze(1)
                    Z = R @ Zbar if R is not None else Zbar
                rec[f"M_{side}"] = M.cpu()
                rec[f"Z_{side}"] = Z.cpu()
            out["pairs"][i] = rec
        os.makedirs(self.dump_query_dir, exist_ok=True)
        torch.save(out, os.path.join(self.dump_query_dir, f"step_{step:06d}.pt"))

    @torch.no_grad()
    def _refresh_bases(self):
        for key, idxs in self._share_groups.items():
            Cd = self.pair_state[idxs[0]]["Cd_A"]
            if not torch.isfinite(Cd).all() or Cd.abs().max() == 0:
                continue
            _, V = torch.linalg.eigh(0.5 * (Cd + Cd.T))
            for i in idxs:
                st = self.pair_state[i]
                T = st["R_A"].T @ V
                st["m_A"].copy_(st["m_A"] @ T)
                st["Q"].copy_((T * T).T @ st["Q"])      # diag(Tᵀ diag(q) T)
                st["R_A"].copy_(V)
        for i, (A, B) in enumerate(self.pairs):
            if i in self._share_member:
                continue            # its A side was refreshed with its stream; B stays diagonal
            st = self.pair_state[i]
            for side, diag_key, m_key in (("A", "Q", "m_A"), ("B", "P", "m_B")):
                R = st.get(f"R_{side}")
                if R is None:
                    continue
                if self.basis_sketch_rows:
                    Sk, Dg = st[f"Sk_{side}"], st[f"Dg_{side}"]
                    Cd = Sk.T @ Sk
                    Cd = Cd + torch.diag((Dg - Cd.diagonal()).clamp_min(0))
                elif self.basis_nystrom_cols:
                    Dg = st[f"Dg_{side}"]
                    if Dg.abs().max() == 0:
                        continue
                    Cd = self._nystrom(st[f"Ny_{side}"], st[f"Om_{side}"])
                    if self.basis_nystrom_whiten:
                        sw = st[f"Dw_{side}"].sqrt()
                        Cd = sw.unsqueeze(1) * Cd * sw.unsqueeze(0)
                    Cd = Cd + torch.diag((Dg - Cd.diagonal()).clamp_min(0))
                    ell = st[f"Om_{side}"].shape[1]
                    if self.basis_nystrom_whiten:        # re-base the whitening on the current diagonal
                        st[f"Dw_{side}"].copy_(Dg.clamp_min(Dg.max() * 1e-12 + 1e-30))
                        sr = st[f"Dw_{side}"].rsqrt()
                        Cw = sr.unsqueeze(1) * Cd * sr.unsqueeze(0)
                    else:
                        Cw = Cd
                    V = torch.linalg.eigh(0.5 * (Cw + Cw.T))[1]
                    kk = min(self.basis_rank_k or ell, ell)
                    g = torch.Generator(device="cpu").manual_seed(1000 * i + (0 if side == "A" else 1)
                                                                 + 7919 * int(st["step"]))
                    extra = torch.randn(Cd.shape[0], ell - kk, generator=g).to(Cd.device)
                    Om = torch.linalg.qr(torch.cat([V[:, -kk:], extra], 1))[0]
                    st[f"Om_{side}"].copy_(Om)
                    st[f"Ny_{side}"].copy_(Cw @ Om)
                else:
                    Cd = st[f"Cd_{side}"]
                if not torch.isfinite(Cd).all() or Cd.abs().max() == 0:
                    continue
                C = 0.5 * (Cd + Cd.T)
                if 0 < self.basis_rank_k < C.shape[0]:
                    C = self._truncate_diag_lowrank(C, self.basis_rank_k)
                evals, V = torch.linalg.eigh(C)
                T = R.T @ V           # old-basis -> new-basis change of coordinates
                if side == "A":       # m_A lives as (r x d_in) in the basis: m̄ = m R
                    st[m_key].copy_(st[m_key] @ T)
                else:                 # m_B lives as (d_out x r): m̄ = Rᵀ m
                    st[m_key].copy_(T.T @ st[m_key])
                st[diag_key].copy_(evals.clamp_min(0))
                R.copy_(V)
                if 0 < self.basis_split_k < C.shape[0]:
                    head = torch.zeros_like(evals)
                    head[torch.argsort(evals, descending=True)[:self.basis_split_k]] = 1.0
                    st[f"polar_head_{side}"] = head

    @staticmethod
    def _truncate_diag_lowrank(C, k):
        """Diagonal + rank-k approximation of a PSD matrix C, in the KL sense.

        With D = diag(C), whiten M = D^-1/2 C D^-1/2 and rescale it to unit
        geometric-mean eigenvalue (the Kronecker scale is free). Each eigenpair
        contributes f(lam) = lam - 1 - log(lam) to KL(N(0, C) || N(0, D)); keep
        the k with the largest f and set the rest to 1:
            C_k = g D^1/2 (I + V_k (Lam_k - I) V_kᵀ) D^1/2.
        Same construction as scripts/diag/kron_onestep.py:lowrank_family.
        """
        d = C.diagonal().clamp_min(1e-30)
        s = d.rsqrt()
        lam, V = torch.linalg.eigh(s.unsqueeze(1) * C * s.unsqueeze(0))
        lam = lam.clamp_min(1e-12)
        g = lam.log().mean().exp()
        lam_n = lam / g
        idx = torch.argsort(lam_n - 1 - lam_n.log(), descending=True)[:k]
        Vk = V[:, idx]
        Mk = torch.eye(C.shape[0], dtype=C.dtype, device=C.device) + (Vk * (lam_n[idx] - 1)) @ Vk.T
        h = d.sqrt()
        return g * h.unsqueeze(1) * Mk * h.unsqueeze(0)


class LowRankCurvatureWhitenLoRA(CurvatureWhitenLoRA):
    """PoLoRA with a diagonal + rank-k metric per side, applied in O(r d k).

    Each side's metric (Q on d_in for A, P on d_out for B) is
        Q̂ = D^1/2 (I + U (K - I) Uᵀ) D^1/2,    Uᵀ U = I_k,
    D = PoLoRA's own relative-damped diagonal (Q_dmp / P_dmp, live every step),
    U (d x k) and K (k x k) re-estimated every `lowrank_refresh_every` steps and
    fixed in between. Nothing d x d is formed. With R̂^s = I + U (K^s - I) Uᵀ
    and the factor L = D^1/2 R̂^1/2 (L Lᵀ = Q̂),
        C_A = A Q̂ Aᵀ = Ã Ãᵀ + (Ã U)(K - I)(Ã U)ᵀ,    Ã = A D^1/2,
        z_A = (C_B^-1/2 M̂_A D^-1/2) R̂^-1/2,   W_A = (C_B^-1/2 msign(z_A) R̂^-1/2) D^-1/2,
    which equals PoLoRA's msign(C_B^-1/2 M̂ Q̂^-1/2) Q̂^-1/2 direction exactly
    (L⁻ᵀ = Q̂^-1/2 O with O orthogonal, and msign(X O) = msign(X) O); the B side
    mirrors it on the left. With U empty (before the first refresh) the step is
    kl-diag-polar-lora's.

    Estimator (scripts/diag/nystrom_lowrank.py, the re-seeded whitened variant):
    per side a probe Om (d x l, l = k + p) and Ny = R Om, the EMA of the
    statistic H = gᵀ C⁻¹ g / r in coordinates whitened by Dw (the raw diagonal at
    the last refresh), fed through its r x d factor. At a refresh: the rank-l
    Nyström reconstruction F Fᵀ of R, its Rayleigh-Ritz matrix
    Kf = Fᵀ(FFᵀ + Diag(res))F-form on span(F), the k eigenpairs with the largest
    KL mass lam - 1 - log lam give U and K; then Dw is re-based, Om re-seeded to
    [U | fresh Gaussian columns] and Ny = R̂ Om. Per side the rank is capped at
    k = min(lowrank_rank, d // 2) and the probe width at l = min(k + p, d).

    Persistent state per side: U (d k), K (k), the sketch Ny (d l), the random probe
    columns G (d p), and O(d) diagonals; nothing else survives a step (the probe
    [U | G] is never materialized, and U is stored once, stacked per shape group).
    With lowrank_state="compact" (the default) U is stored int8 with per-64-row
    scales, Ny is bf16, and G is not stored: it is regenerated from the pair's
    refresh step `gstep`.

    The inherited `precond_refresh_every` has no effect here unless
    precond_method="eigh" (see CurvatureWhitenLoRA); the rank-k part's cadence is
    `lowrank_refresh_every`.

    Damping floor (`lowrank_floor_ref`). "diag_max" (default): D = q/q_max + δ, a floor
    δ·max(diag) under the rank-k part, which no longer bounds the spectrum once the rank-k
    part lifts λ_max(M) above max diag. "lambda_max": with D0 = q/q_max (undamped) and
    M0 = D0^1/2 R̂ D0^1/2 (R̂ the realized rank-k factor, X^-2 for X = I + U(K^-1/2 - I)Uᵀ,
    exactly R̂ when Uᵀ U = I), the step applies
        M' = M0 + c I,   c = δ·λ_max(M0),
    in the same closed form: M' = Dc^1/2 (I + V Λ Vᵀ) Dc^1/2 with Dc = D0 + c, E = D0/Dc,
    V = E^1/2 Qu, R̂ = I + Qu Λ Quᵀ (Quᵀ Qu = I) -- exact, because Dc^1/2 (I - E) Dc^1/2 = c I.
    V is re-orthonormalized into U' = E^1/2 U T (T k x k) with spectrum K', so the step keeps
    the I + U'(K' - I)U'ᵀ form. λ_max(M0) (power iteration, warm-started), T and K' are
    refitted at each refresh of the pair, with E and c held between refreshes (as U, K are):
    the step at t applies (D0_t + c)^1/2 (I + U'(K' - I)U'ᵀ)(D0_t + c)^1/2, equal to M0 + c I
    at D0_t = D0 of the last refresh. With no rank-k part (K = 1) λ_max(M0) = max D0 = 1 and
    the step is the "diag_max" one.
    """

    def __init__(self, model, *args, lowrank_rank=None, lowrank_oversample=64,
                 lowrank_refresh_core="eigh",
                 lowrank_refresh_every=200, lowrank_live_spectrum=False,
                 lowrank_stagger=1, lowrank_innovation="off", lowrank_state="compact",
                 lowrank_refresh_warmup=False, lowrank_refresh_basis="cholqr",
                 dump_stream_dir=None, dump_query_pairs=None, head_block_base="off",
                 lowrank_floor_ref="diag_max", lowrank_floor_pq_every=1, cw_rside_whiten="msign",
                 lowrank_dside_power=1.0, cw_lowp_gemms="", cw_fold_apply=False, cw_mfro_gram_resync=0,
                 cw_stacked_state=False, cw_momentum_dtype="fp32", cw_step_fuse="", cw_mfro_s_every=1,
                 lowrank_sketch_stride=1, lowrank_core_only=False, **kwargs):
        # Core-only sketch (see optim_config.lowrank_core_only): applied in `_refresh_members` to pairs with an
        # estimated U (nref > 0); U is fixed between a pair's refreshes, so projecting the accumulated U block at the
        # refresh equals accumulating only the k x k core Uᵀ Σ_w U.
        self.lowrank_core_only = bool(lowrank_core_only)
        # Sketch stride s: the Nystrom sketch Ny takes this step's increment only on steps t with t % s == 0, at decay
        # cb^s and weight 1 - cb^s (the EMA's horizon in steps is unchanged); the diagonal Q / P EMA still updates every
        # step. 1 = every step (bitwise the unstrided step). The gate `_sk_on` is a host bool set in step() before the
        # body runs, so a compiled body has one trace per value (and, under the manual CUDA graph, one graph each).
        self.lowrank_sketch_stride = int(lowrank_sketch_stride)
        if self.lowrank_sketch_stride < 1:
            raise ValueError(f"lowrank_sketch_stride must be >= 1, got {lowrank_sketch_stride}")
        self._sk_on = True
        super().__init__(model, *args, **kwargs)
        # cw_lowp_gemms: comma list of step parts whose GEMMs take low-precision inputs with fp32 accumulation
        # ("" = none, the default: every product fp32 under TF32). "apply" (bf16) or "apply_fp16" (fp16, per-pair
        # max-scaled): the low-rank R^-1/2 applies before and after msign (_lowrank_isqrt); "sketch" (bf16) or
        # "sketch_fp16" (fp16, per-pair max-scaled): the sketch increment Zwᵀ[Zw U | Zw G] (_lowrank_observe);
        # "mfro" (bf16): the r x r Grams of the merged-Frobenius magnitude rule (merged_fro_step).
        # "fold_fp16" (needs cw_fold_apply): the fold's two d-sized products in fp16 (`_lowrank_zy_h`).
        # "mfro_fp16c": merged_fro_step's dA dAᵀ, dBᵀ dB in fp16 with a constant prescale (gram_dtype="fp16c").
        # "sketch_fused": the sketch EMA per step as two kernels that never form Z, Zw or the increment
        # (lora_playground.kernels.sketch.sketch_update; Blackwell: 3.87 -> 3.07 ms bf16 Ny, 6.34 -> 3.54 ms fp32 Ny).
        # "sketch_batched": the sketch EMA staged per step (g dw in bf16 + a small r x l factor) and folded into Ny
        # every SKETCH_BATCH_M steps by one GEMM (lora_playground.kernels.sketch; exact: the EMA is linear); Ny is
        # flushed before any reader (a due refresh, a checkpoint save).
        # "fold_fused" (needs fold_fp16): the fold's expansion and its z, y epilogue as one Triton kernel per side
        # (lora_playground.kernels.fold_expand); used only where Triton's tl.dot compiles on the GPU (decided once,
        # here), else the same arithmetic unfused.
        # "fold_zfree" (needs fold_fp16): the fold never forms z = a R̂^-1/2. msign's Gram z zᵀ = a R̂^-1 aᵀ is formed
        # as a aᵀ + P C2 Pᵀ (P = a U), its restart Gram as (Q a)(Q a)ᵀ + (Q P) C2 (Q P)ᵀ, both by Triton tensor-core
        # kernels at tf32x3 (lora_playground.kernels.gram; plain TF32 is too inaccurate once the two terms cancel),
        # and the expansion forms y alone. Refused on a GPU where Triton's tl.dot does not compile.
        # Equivalence on a production checkpoint: scripts/bench/perf_fixes_equiv.py.
        parts = frozenset(x for x in str(cw_lowp_gemms or "").replace(" ", "").split(",") if x)
        bad = parts - {"apply", "apply_fp16", "sketch", "sketch_fp16", "sketch_fp16c", "mfro", "mfro_fp16",
                       "mfro_fp16c", "fold_fp16", "fold_fused", "sketch_batched",
                       "sketch_fused", "fold_zfree", "fold_rrestart", "fold_norestart", "fold_2pass", "fold_x1",
                       "restart_h2"}
        if bad:
            raise ValueError(f"cw_lowp_gemms: unknown part(s) {sorted(bad)}; choose from apply, apply_fp16, sketch, "
                             "sketch_fp16, sketch_fp16c, mfro, mfro_fp16, mfro_fp16c, fold_fp16, fold_fused, "
                             "sketch_batched, sketch_fused, fold_zfree, fold_rrestart, fold_norestart, fold_2pass, "
                             "fold_x1, restart_h2")
        if len(parts & {"mfro", "mfro_fp16", "mfro_fp16c"}) > 1:
            raise ValueError("cw_lowp_gemms: 'mfro', 'mfro_fp16', 'mfro_fp16c' are alternatives; pass one")
        if len(parts & {"sketch", "sketch_fp16", "sketch_fp16c", "sketch_batched", "sketch_fused"}) > 1:
            raise ValueError("cw_lowp_gemms: 'sketch', 'sketch_fp16', 'sketch_fp16c', 'sketch_batched', "
                             "'sketch_fused' are alternatives; pass one")
        for x in ("apply", "sketch", "mfro"):
            if {x, x + "_fp16"} <= parts:
                raise ValueError(f"cw_lowp_gemms: '{x}' (bf16) and '{x}_fp16' are alternatives; pass one")
        self._lowp_parts = parts
        self.cw_lowp_gemms = ",".join(sorted(parts))
        if "fold_fused" in parts and "fold_fp16" not in parts:
            raise ValueError("cw_lowp_gemms 'fold_fused' requires 'fold_fp16'")
        self._sk_batched = "sketch_batched" in parts
        self._sk_fused = "sketch_fused" in parts
        self._sk_pending = 0         # steps staged since the last flush
        self._sk_slot = 0            # this step's staging slot (host-side; a constant inside the traced step)
        self._sk_bufs = {}           # (gkey, side) -> {"GD": (n, m r, d) bf16, "Wst": (n, m r, l) fp32}
        self._fold_fused = False
        if "fold_fused" in parts and torch.cuda.is_available():
            from lora_playground.kernels import triton_dot_ok
            self._fold_fused = triton_dot_ok(torch.cuda.current_device())
        if "fold_zfree" in parts and "fold_fp16" not in parts:
            raise ValueError("cw_lowp_gemms 'fold_zfree' requires 'fold_fp16'")
        # "fold_rrestart" / "fold_norestart" (need fold_zfree): msign's restart Gram in r x r space (c² Q G Qᵀ) / no
        # restart (restart_mode of `_polar_express_gram_multi`); numerics probes for a two-pass fold
        if parts & {"fold_rrestart", "fold_norestart"} and "fold_zfree" not in parts:
            raise ValueError("cw_lowp_gemms 'fold_rrestart' / 'fold_norestart' require 'fold_zfree'")
        if {"fold_rrestart", "fold_norestart"} <= parts:
            raise ValueError("cw_lowp_gemms: 'fold_rrestart' and 'fold_norestart' are alternatives; pass one")
        # "fold_2pass" (needs fold_fp16, fold_zfree, fold_rrestart): neither z nor y is formed. Pass 1 reads a once
        # per pair for a aᵀ and P = a U together (tf32x3); msign iterates on G = a aᵀ + P C2 Pᵀ with the r x r
        # restart and returns Q_total; pass 2 reads a and U once for W = (Q a + (Q P C2) Uᵀ) D / s, the unwhiten
        # diagonal and the fold scale in its epilogue (kernels.fold_2pass). Off-GPU the same steps as torch
        # products, with pass 2 as fold_zfree's arithmetic (y's fp16 expansion, then Q y).
        if "fold_2pass" in parts and not {"fold_fp16", "fold_zfree", "fold_rrestart"} <= parts:
            raise ValueError("cw_lowp_gemms 'fold_2pass' requires 'fold_fp16', 'fold_zfree' and 'fold_rrestart'")
        # "fold_x1" (needs fold_2pass): in the traced step the next step's max|a| comes out of pass 1's diagonal Gram
        # tiles (`kernels.fold_2pass.pass1` rowmax) instead of an amax over a. With a read by that amax as well as by
        # the scaled cast, Inductor realized a and stored the scaled a once per kernel reading it (pass 1, pass 2);
        # without it the momentum update, the scale and one store of the scaled a are one pointwise kernel. Same
        # values, same stale scales as fold_2pass; eager steps are unchanged.
        if "fold_x1" in parts and "fold_2pass" not in parts:
            raise ValueError("cw_lowp_gemms 'fold_x1' requires 'fold_2pass'")
        # "restart_h2" (needs fold_2pass, msign_precision fp16k): the fp16k msign's r-space restart Q_r G0 Q_rᵀ by two
        # `kernels.gram.bmm_h2` products (Q_r is exactly fp16: two fp16 tensor-core products on a power-of-two-scaled
        # fp16 head / tail split of the fp32 operand) instead of `bmm` at tf32x3 (three TF32 products). ~fp32 both.
        self._fold_zfree_kernel = False     # CPU: the same Grams as torch products (fp32, the tests' path)
        if "fold_zfree" in parts and torch.cuda.is_available():
            from lora_playground.kernels import triton_dot_ok
            self._fold_zfree_kernel = triton_dot_ok(torch.cuda.current_device())
            if not self._fold_zfree_kernel:
                raise ValueError("cw_lowp_gemms 'fold_zfree' needs a Triton whose tl.dot compiles on this GPU (its "
                                 "Grams cancel; a TF32 torch fallback is ~10x less accurate)")
        # Refresh: how the orthonormal basis of the Nyström factor's range is formed (same
        # math, see _refresh_members). "cholqr" (default): Cholesky-QR of F. "eigh": the
        # original thin SVD of F through eigh(FᵀF), kept as the reference.
        if lowrank_refresh_basis not in {"cholqr", "eigh"}:
            raise ValueError(f"lowrank_refresh_basis must be cholqr/eigh, got {lowrank_refresh_basis!r}")
        self.lowrank_refresh_basis = str(lowrank_refresh_basis)
        # Refresh core: how the l x l Rayleigh-Ritz matrix Kfull becomes the step's rank-k part
        # (see _refresh_members). "eigh" (default): its eigenpairs, top k by KL mass -> U (d x k)
        # orthonormal, K (k) diagonal. "ns": no eigendecomposition -- a k-dim subspace Z of span(Qg)
        # by warm-started subspace iteration on (Kfull^1/2 - Kfull^-1/2)^2, U = Qg Z, and the
        # compressed core Kc = Zᵀ Kfull Z kept as a k x k matrix with Kh = Kc^-1/2 from the Gram
        # Newton-Schulz (gram_ns_inv_sqrt); the step applies I + U (Kc - I) Uᵀ and I + U (Kh - I) Uᵀ.
        if lowrank_refresh_core not in {"eigh", "ns"}:
            raise ValueError(f"lowrank_refresh_core must be eigh/ns, got {lowrank_refresh_core!r}")
        self.lowrank_refresh_core = str(lowrank_refresh_core)
        self._core_mat = self.lowrank_refresh_core == "ns"
        if self._core_mat and self.lowrank_refresh_basis != "cholqr":
            raise ValueError("lowrank_refresh_core='ns' needs lowrank_refresh_basis='cholqr' (the eigh basis is an eigh)")
        if self._core_mat and (lowrank_live_spectrum or lowrank_innovation != "off"
                               or lowrank_floor_ref != "diag_max"
                               or float(lowrank_dside_power) != 1.0):
            raise ValueError("lowrank_refresh_core='ns' (matrix core) supports lowrank_live_spectrum=False, "
                             "lowrank_innovation='off', lowrank_floor_ref='diag_max', lowrank_dside_power=1 only (those read a diagonal K)")
        if not (self.kl_coupled and not self.soap_v and self.use_polar and self.diag_metric):
            raise ValueError("LowRankCurvatureWhitenLoRA supports the kl-diag-polar product branch only.")
        # Streaming dump (scripts/diag/refresh_samples.py): EVERY step, for the
        # dump_query_pairs (default all), save the exact inputs of the curvature EMA the
        # sketch tracks -- g_A with the C_B^-1 it is whitened by, g_B with C_A^-1 -- as
        # step_<n>.pt in kl-rotdiag-polar-lora's layout. No dense statistic exists here,
        # so no Cd_<side>_before is written: offline the EMA starts at zero. Nothing
        # about the update changes.
        self.dump_stream_dir = str(dump_stream_dir) if dump_stream_dir else None
        self.dump_query_pairs = dump_query_pairs
        self._stream_pairs = ({int(x) for x in str(dump_query_pairs).split(",")}
                              if dump_query_pairs else None)
        self._stream = None
        # precond: "product" (PoLoRA's C_B = Bᵀ P̂ B, C_A = A Q̂ Aᵀ) or "one-sided"
        # (C_B = C_A = I_r everywhere: the r x r whitening and the estimator's C⁻¹ both become
        # the identity, so the sketch observes Z_A = g_A / √r, Z_B = g_Bᵀ / √r). The d-side
        # diag + rank-k metric is unchanged on both branches.
        if self.rr_factorwise or self.cw_picard_iters != 1 or self.flat_outer:
            raise ValueError("LowRankCurvatureWhitenLoRA requires precond in {'product', 'one-sided'}, "
                             "cw_picard_iters=1, flat_outer=False.")
        # Default k = r (the LoRA rank): with the compact state the rank-k part then costs
        # ~(3.06 k + 128)/r bytes per LoRA parameter, so PoLoRA's total state is ~AdamW's.
        if lowrank_rank is None:
            ranks = {A.shape[0] for A, _ in self.pairs}
            if len(ranks) != 1:
                raise ValueError(f"lowrank_rank=None (k = r) needs one LoRA rank, got {sorted(ranks)}")
            lowrank_rank = ranks.pop()
        self.lowrank_rank = int(lowrank_rank)
        self.lowrank_oversample = int(lowrank_oversample)
        self.lowrank_refresh_every = int(lowrank_refresh_every)
        # Live spectrum: between refreshes, keep K = diag(Uᵀ R U) as an EMA of the
        # projected samples (lam_i <- b lam_i + (1-b) ||X̃ u_i||²), the stale-basis /
        # fast-spectrum split of SOAP, instead of freezing it at the refresh value.
        self.lowrank_live_spectrum = bool(lowrank_live_spectrum)
        # Stagger: shape groups' pairs are refreshed in `lowrank_stagger` phases spread
        # over each refresh period (pair i at steps = (i mod S) * (period // S) mod period),
        # so a refresh's temporary workspace and latency are 1/S of refreshing everything
        # at once. 1 = every pair at the same step (the original schedule).
        self.lowrank_stagger = int(lowrank_stagger)
        # Refresh warmup: before the first periodic refresh, also refresh every pair at
        # steps 1, 2, 4, 8, ... (< lowrank_refresh_every), so the rank-k part is active from
        # the start of the run instead of K = I until step lowrank_refresh_every (18% of a
        # 1125-step run at the default 200). Off = the original schedule.
        self.lowrank_refresh_warmup = bool(lowrank_refresh_warmup)
        if self.lowrank_rank < 0 or self.lowrank_refresh_every < 1 or self.lowrank_stagger < 1:
            raise ValueError("lowrank_rank must be >= 0; lowrank_refresh_every, lowrank_stagger >= 1")
        # Innovation: the step's metric is the history plus the newest EMA term exactly,
        #   Q̃_t = β Q̂_{t-1} + (1-β) X_tᵀ X_t,   X_t = C_B^-1/2 g_A / √r   (r x d_in),
        # the rank-r sample whose diagonal the Q EMA already folds in (P mirrors it with
        # X = (g_B C_A^-1/2)ᵀ / √r). Nothing is stored: "current" uses this step's sample;
        # "previous" uses the last step's (a control: a sample that is not built from the
        # gradient being preconditioned). "off" is the history-only metric. With
        # lowrank_rank = 0 the history is the diagonal alone.
        if lowrank_innovation not in {"off", "current", "previous"}:
            raise ValueError(f"lowrank_innovation must be off/current/previous, got {lowrank_innovation!r}")
        self.lowrank_innovation = str(lowrank_innovation)
        # State layout. "fp32": U, the sketch Ny and the probe columns G in fp32. "compact": U stored
        # int8 with one fp32 scale per 64 rows of each column (dequantized once per step per
        # shape group; offline, 0.6% median change in the direction against 55% for dropping
        # U), and G not stored at all but regenerated each step from a per-pair CUDA
        # generator seeded by (pair, side, step of its last refresh), and Ny stored bf16
        # (updates formed in fp32, rounded once). At k = 256 on Llama-3.2-1B this cuts the
        # extra state from 1.68 to ~0.6 GiB. Its probe values differ from "fp32"'s.
        if lowrank_state not in {"fp32", "compact"}:
            raise ValueError(f"lowrank_state must be 'fp32' or 'compact', got {lowrank_state!r}")
        self.lowrank_state = str(lowrank_state)
        self._compact = self.lowrank_state == "compact"
        self._lr_cache = {}
        if self.lowrank_innovation != "off" and (
                self.precond_method != "gram_ns" or self.cw_unpinned or self.rdinv_variant != "A"
                or self.cw_no_diag_curv or self.rr_identity
                or self.cw_rside_switch_step is not None or self._rside_decoupled):
            raise ValueError("lowrank_innovation requires precond_method='gram_ns', rdinv_variant='A', "
                             "precond='product', and the pinned, curvature-on step")
        if self.lowrank_stagger > self.lowrank_refresh_every:
            raise ValueError("lowrank_stagger must not exceed lowrank_refresh_every")
        # Storage: one stacked tensor per (shape group, side) -- the same grouping the
        # step uses -- so the step reads U, K without copying; pair_state holds VIEWS of
        # them (checkpoints save compact clones of the views and restore by copy_ into
        # them). Per side: U (d x k), K (k), the sketch Ny = R Om (d x l), the whitening
        # diagonal Dw (d), a refresh counter, and only the random part G (d x p) of the
        # probe Om = [U | G] (storing all of Om duplicated U). Before a pair's first
        # refresh U is a random orthonormal basis and K = 1: R̂ = I + U (K - I) Uᵀ = I, so
        # the step is the diagonal one, and [U | G] is already a full-rank probe.
        groups = {}
        for i, (A, B) in enumerate(self.pairs):
            groups.setdefault((A.shape[1], B.shape[0]), []).append(i)
        self._lr_groups = {tuple(idxs): key for key, idxs in groups.items()}
        self._lr_store = {}
        for (d_in, d_out), idxs in (groups.items() if self.lowrank_rank > 0 else ()):
            dev = self.pairs[idxs[0]][0].device
            n = len(idxs)
            for side, d in (("A", d_in), ("B", d_out)):
                k = min(self.lowrank_rank, d // 2)
                ell = min(k + self.lowrank_oversample, d)
                U0 = torch.linalg.qr(torch.stack(
                    [self._probe_columns(i, side, -1, d, k) for i in idxs]).to(dev))[0]
                store = {
                    "nref": torch.zeros((n,), dtype=torch.int64, device=dev),
                    "K": torch.ones((n, k), dtype=torch.float32, device=dev),
                    "Ny": torch.zeros((n, d, ell), device=dev,
                                      dtype=torch.bfloat16 if self._compact else torch.float32),
                    "Dw": torch.ones((n, d), dtype=torch.float32, device=dev),
                }
                if self._compact:
                    store["Uq"], store["Us"] = self._q8(U0)
                    store["gstep"] = torch.zeros((n,), dtype=torch.int64, device=dev)
                    names = ("Uq", "Us", "K", "Ny", "Dw", "gstep", "nref")
                else:
                    store["U"] = U0.contiguous()
                    store["G"] = torch.stack([self._probe_columns(i, side, 0, d, ell - k)
                                              for i in idxs]).to(dev)
                    names = ("U", "K", "Ny", "Dw", "G", "nref")
                if self._core_mat:     # k x k cores Kc, Kh = Kc^-1/2 (I = no rank-k part yet)
                    eye_k = torch.eye(k, dtype=torch.float32, device=dev).expand(n, k, k)
                    store["Kc"], store["Kh"] = eye_k.clone(), eye_k.clone()
                    names = names + ("Kc", "Kh")
                self._lr_store[((d_in, d_out), side)] = store
                for j, i in enumerate(idxs):
                    st = self.pair_state[i]
                    for name in names:
                        st[f"lr{name}_{side}"] = store[name][j]
        self._hb_init(model, kwargs.get("adapter_name"), head_block_base)
        # "prequential": observe the window sample (moments a1..a3, or the first window's CV fold sums) only on
        # steps t with t % lowrank_floor_pq_every == 0 (1 = every step). The Newton step reads the window only
        # through the ratios a2/a1, a3/a1, so a phase-subsampled window leaves them unchanged in expectation.
        self.lowrank_floor_pq_every = int(lowrank_floor_pq_every)
        if self.lowrank_floor_pq_every < 1:
            raise ValueError(f"lowrank_floor_pq_every must be >= 1, got {lowrank_floor_pq_every!r}")
        if self.lowrank_floor_pq_every != 1 and lowrank_floor_ref != "prequential":
            raise ValueError("lowrank_floor_pq_every applies to lowrank_floor_ref='prequential' only")
        self._pq_skipped = False      # this step was not sampled (set by _pq_observe, read by _pq_select_cv)
        self._lf_init(lowrank_floor_ref)
        self._rsw_init(cw_rside_whiten)
        self._dside_init(lowrank_dside_power)
        self._fold_init(cw_fold_apply)
        # cw_momentum_dtype: storage dtype of m_A / m_B ("fp32" default; "bf16" as DiMuon: the new momentum is formed
        # in fp32 from the stored one and used unrounded for this step; only the stored copy is rounded)
        if cw_momentum_dtype not in ("fp32", "bf16"):
            raise ValueError(f"cw_momentum_dtype must be 'fp32' or 'bf16', got {cw_momentum_dtype!r}")
        self.cw_momentum_dtype = cw_momentum_dtype
        if cw_momentum_dtype == "bf16":
            for st in self.pair_state.values():
                for key in ("m_A", "m_B"):
                    if key in st:
                        st[key] = st[key].to(torch.bfloat16)
        self._stacked_init(cw_stacked_state)
        self._fuse_init(cw_step_fuse)
        self.cw_mfro_gram_resync = int(cw_mfro_gram_resync or 0)
        self._mfro_grams = {}
        self._fold_amax = {}        # fold_fp16: per (group, side) last step's max|a| per pair (see _fold_ascale)
        if self.cw_mfro_gram_resync:
            bad = [why for cond, why in (
                (self.cw_mfro_gram_resync < 0, "cw_mfro_gram_resync >= 0"),
                (not self.cw_merged_fro or self.cw_merged_keep_split, "cw_merged_fro without cw_merged_keep_split"),
                (self.cw_rebalance_every, "cw_rebalance_every=0 (it rewrites A, B outside the step)"),
                (self._step_schedule is not None, "no cw_step_schedule"),
            ) if cond]
            if bad:
                raise ValueError("cw_mfro_gram_resync requires " + ", ".join(bad))
        self.cw_mfro_s_every = int(cw_mfro_s_every or 1)
        self._mfro_s = {}           # cw_mfro_s_every: per group {"s": s / lr, "hit"} of the last recompute step
        self._mfro_s_ready = False
        if self.cw_mfro_s_every != 1:
            bad = [why for cond, why in (
                (self.cw_mfro_s_every < 1, "cw_mfro_s_every >= 1"),
                (not self.cw_merged_fro or self.cw_merged_keep_split, "cw_merged_fro without cw_merged_keep_split"),
            ) if cond]
            if bad:
                raise ValueError("cw_mfro_s_every requires " + ", ".join(bad))
        self._warm_linalg()

    SKETCH_FP16_PRESCALE = 2.0 ** -4        # LORA_ZW_STATS reference only (the old constant prescale)
    SKETCH_FP16_TARGET_LOG2 = -2            # sketch_fp16c: per-pair scale maps last step's max|Zw| to <= 2^-2
    SKETCH_BATCH_M = 4                      # sketch_batched: steps staged per flush

    # ── cw_stacked_state: no per-step gather / scatter ─────────────────────────────────────────────────────
    # Per shape group, the factors A, B, their grads and the momentum m_A, m_B live in one stacked fp32 buffer
    # each; every pair's parameter (.data), .grad and pair_state m_A / m_B are views into them. The step reads the
    # buffers directly, updates the momentum and the factors in place (one op per group instead of a stack and a
    # foreach scatter of each per-pair tensor), and zeroes the grads in place. zero_grad never sets the pair grads
    # to None (autograd then accumulates into the views; `_stk_check` verifies that before every step).
    # Checkpoints are unaffected: pair_state holds views (saved as their own elements) and the restore copies
    # into them; the model's load_state_dict copies into the parameter views.
    def _stacked_init(self, on):
        self.cw_stacked_state = bool(on)
        self._stk = {}
        if not self.cw_stacked_state:
            return
        bad = [why for cond, why in (
            (int(os.environ.get("WORLD_SIZE", "1")) > 1, "a single process (DDP owns the grads)"),
            (self.soap_v, "soap_v off"),
            (self.cw_rebalance_every, "cw_rebalance_every=0"),
            (self._step_schedule is not None, "no cw_step_schedule"),
            (any(p.dtype != torch.float32 for A, B in self.pairs for p in (A, B)), "fp32 LoRA factors"),
        ) if cond]
        if bad:
            raise ValueError("cw_stacked_state requires " + ", ".join(bad))
        groups = {}
        for i, (A, B) in enumerate(self.pairs):
            groups.setdefault((A.shape[1], B.shape[0]), []).append(i)
        S = self.pair_state
        self.grad_scale_buf = torch.ones((), dtype=torch.float32, device=self.pairs[0][0].device)
        with torch.no_grad():
            for idxs in groups.values():
                g = {"A": torch.stack([self.pairs[i][0].detach() for i in idxs]).contiguous(),
                     "B": torch.stack([self.pairs[i][1].detach() for i in idxs]).contiguous(),
                     "mA": torch.stack([S[i]["m_A"] for i in idxs]).contiguous(),
                     "mB": torch.stack([S[i]["m_B"] for i in idxs]).contiguous()}
                g["gA"], g["gB"] = torch.zeros_like(g["A"]), torch.zeros_like(g["B"])
                for j, i in enumerate(idxs):
                    A, B = self.pairs[i]
                    A.data, B.data = g["A"][j], g["B"][j]
                    S[i]["m_A"], S[i]["m_B"] = g["mA"][j], g["mB"][j]
                self._stk[tuple(idxs)] = g
        self._stk_attach()

    def _stk_attach(self):
        for idxs, g in self._stk.items():
            for j, i in enumerate(idxs):
                A, B = self.pairs[i]
                A.grad, B.grad = g["gA"][j], g["gB"][j]

    def _stk_check(self):
        """Every pair's .data, .grad and m_A/m_B must still be the buffer views (a set_to_none, a .data swap or a
        state reassignment would silently detach them: the step would then read stale buffers). The views'
        addresses are cached (`_stk_ptrs`): indexing the buffers per view per step cost ~0.8 ms of host time."""
        ptrs = getattr(self, "_stk_ptrs", None)
        if ptrs is None or ptrs[0] is not self._stk:
            names = ("A", "B", "gA", "gB", "mA", "mB")
            ptrs = self._stk_ptrs = (self._stk, [(i, tuple(g[k][j].data_ptr() for k in names))
                                                 for idxs, g in self._stk.items() for j, i in enumerate(idxs)])
        P, S = self.pairs, self.pair_state
        for i, want in ptrs[1]:
            A, B = P[i]
            st = S[i]
            gA, gB = A.grad, B.grad
            if (gA is None or gB is None
                    or (A.data_ptr(), B.data_ptr(), gA.data_ptr(), gB.data_ptr(), st["m_A"].data_ptr(),
                        st["m_B"].data_ptr()) != want):
                raise RuntimeError(f"cw_stacked_state: pair {i} detached from its stacked buffer")

    def stacked_param_grad_buffers(self):
        """(factor buffers, grad buffers) for the trainer's global norms and clip (`training_kernel._stacked_buffers`),
        or None when the state is not stacked or a view was detached."""
        if not getattr(self, "cw_stacked_state", False):
            return None
        try:
            self._stk_check()
        except RuntimeError:
            return None
        return ([b for g in self._stk.values() for b in (g["A"], g["B"])],
                [b for g in self._stk.values() for b in (g["gA"], g["gB"])])

    def zero_grad(self, set_to_none=True):
        """cw_stacked_state: zero the stacked grad buffers in place and keep the pair grads attached as views
        (set_to_none would make autograd allocate fresh grads outside the buffers)."""
        if not getattr(self, "cw_stacked_state", False):
            return super().zero_grad(set_to_none=set_to_none)
        for g in self._stk.values():
            g["gA"].zero_(); g["gB"].zero_()
        self._stk_attach()

    # ── cw_step_fuse: removals of d-sized memory passes from the step, each default off ──────────────────────
    # "u16": a persistent fp16 copy of the compact int8 U per store ("Uh"), refreshed only where U changes
    #        (`_set_U`: a refresh, a migration; `after_checkpoint_load`), served as the step's `<side>_h16`. The
    #        step otherwise dequantizes int8 -> fp16 over every pair-side's d x k U each step. Bitwise the same
    #        values (the copy is the same `_dq8(...).half()`); costs 2 bytes per U entry of device memory, not
    #        checkpointed (rebuilt from the int8 U).
    # "mfro": W comes straight out of msign's output product (the unwhiten diagonal and the fold_fp16 scale on
    #         its operand y), and the merged rule takes its Grams and ||W||_F from W itself
    #         (`merged_fro_step_wgram`): no o-sized rescale pass, no norm reduction, no materialized unit direction
    #         or fp16 Gram operand. Same algebra; the self Grams are fp32/TF32 instead of mfro_fp16c's fp16.
    # "sketch_g": the sketch_fused kernels read the stacked gradient buffers (stk["gA"], stk["gB"]) directly and take
    #         the clip coefficient s on their r x l W (as s²), so the compiled step no longer materializes s g for the
    #         opaque op: Inductor wrote it twice per side (one copy per kernel launch), 2 x 4 bytes per gradient
    #         entry of writes per step. Same algebra; equal to the s g form to fp32 rounding (bitwise at s = 1).
    # "sketch_wide": the sketch's projection Y0 = g dw [U | G] by one program per r-block over all l columns
    #         (kernels.sketch._project_wide: each g tile loaded once, not once per 64-column block). Same TF32
    #         products and fp32 accumulation; the summation order differs.
    # "sketch_sq": with sketch_wide, the projection kernel also emits the column sums of squares the one-sided Q / P
    #         EMA reads ((g * g).sum over r), so that reduction no longer reads g a third time. Same sums, a
    #         different summation order.
    # "mgram": with "mfro", the merged rule's per-side Grams W Wᵀ and W Fᵀ (F = A, or Bᵀ) in one kernel that reads
    #          W once per tile pair and computes only the self Gram's upper tiles (`merged_fro_step_wgram`
    #          gram_pair), in place of four TF32 cuBLAS products. TF32 as before; summation order only.
    # "mgram_split": with "mgram", that kernel's d range is cut into s slices, each reduced into its own partial and
    #          the partials summed in slice order (`kernels.fold_2pass.pass1` split), s per side shape picked to fill
    #          the SMs (`_mgram_split`). TF32 products as "mgram"; summation order only.
    # "fcore": with cw_fold_apply, the fold's R̂^-1 core C2 (2C + C UᵀU C with lowrank_refresh_core "ns", its diag(c)
    #          form otherwise) is kept per store ("Fsq") and re-formed only after something wrote U, K, Kc or Kh (a
    #          refresh or migration via `_set_U`, a checkpoint load): `_fcore_sync` at the start of step(), eager, in the
    #          step's matmul precision, the same expression as the per-step one: bitwise the eager step (and the CPU
    #          compiled one); a GPU compiled step formed C2 in its own Inductor kernels, so there the two differ at
    #          rounding, below the 1-ulp gradient-perturbation floor (scripts/bench/optim_step_fast.py --compare).
    #          Not checkpointed (rebuilt from the loaded state). Off with lowrank_live_spectrum (K moves every step).
    # "mgram16": with "mgram", that kernel's operands in fp16 instead of TF32 (`kernels.mgram16.pair16`: fp32 tiles
    #          scaled per pair by a power of two and cast in registers, fp32 accumulation, scales removed exactly).
    #          fp16 mma runs ~2x TF32 on these shapes on RTX PRO 6000; both carry a 10-bit mantissa. W's scale is
    #          from LAST step's ||W||_F (the trace of the Gram this kernel returned; `_mgram16_pair`), the factor's
    #          from the running AAᵀ / BᵀB trace (cw_mfro_gram_resync) or the factor itself.
    # "mgram16w": with "mgram16" and cw_lowp_gemms fold_2pass, pass 2 writes W in fp16 (already times that scale,
    #          folded into its Q, rounded at the store), so the Gram kernel reads 2 bytes per W entry instead of 4 and
    #          the update reads W in fp16 (-(s / (||W||_F scale)) W16). W carries fp16's rounding into the update.
    # "pass2_fp16x3" / "pass2_fp16x2": with cw_lowp_gemms fold_2pass, pass 2's d-sized product Q a on fp16 mma instead
    #          of tf32x3, on the side shapes with d >= PASS2_FP16_MIN_D (RTX PRO 6000, recipe_b16 pass 2 kernel,
    #          scripts/bench/mgram16_micro.py --pass2: fp16x3 0.27 -> 0.25 ms at d = 2048, 0.98 -> 0.84 at d = 8192,
    #          slower at d = 512). Q (per-pair power-of-two scale) split hi + lo, a split too (x3) or rounded once
    #          (x2) (`kernels.fold_2pass.pass2`).
    FUSE_PARTS = ("u16", "mfro", "mgram", "mgram_split", "mgram16", "mgram16w", "pass2_fp16x3", "pass2_fp16x2",
                  "sketch_g", "sketch_wide", "sketch_sq", "fcore")
    PASS2_FP16_MIN_D = 2048

    def _fuse_init(self, cw_step_fuse):
        parts = {p.strip() for p in str(cw_step_fuse or "").split(",") if p.strip()}
        unknown = parts - set(self.FUSE_PARTS)
        if unknown:
            raise ValueError(f"cw_step_fuse: unknown part(s) {sorted(unknown)}; choose from {self.FUSE_PARTS}")
        self._fuse_parts = parts
        self.cw_step_fuse = ",".join(p for p in self.FUSE_PARTS if p in parts)
        if "u16" in parts:
            bad = [why for cond, why in (
                (self.lowrank_rank <= 0, "lowrank_rank > 0"),
                (self._lf_on, "lowrank_floor_ref != 'lambda_max' (the step's U is then a refit, not the stored U)"),
                (not ({"fold_fp16", "sketch_fp16c"} & self._lowp_parts),
                 "cw_lowp_gemms with fold_fp16 or sketch_fp16c (the fp16 U's readers)"),
            ) if cond]
            if bad:
                raise ValueError("cw_step_fuse 'u16' requires " + ", ".join(bad))
            for st in self._lr_store.values():
                st["Uh"] = self._u16_of(st)
        if "mfro" in parts:
            bad = [why for cond, why in (
                (not self._fold_on, "cw_fold_apply"),
                (not self.cw_merged_fro or self.cw_merged_keep_split, "cw_merged_fro without cw_merged_keep_split"),
                (not self.rr_identity, "precond one-sided (W = o * diagonal, no r x r whitener)"),
                (self.cw_solved_rho, "cw_solved_rho off"),
                (self._step_schedule is not None, "no cw_step_schedule"),
                (self.msign_precision not in ("fp32", "fp16k"),
                 "msign_precision fp32 or fp16k (W is msign's scaled output operand, returned in fp32 by both)"),
                (self._fold_fused, "cw_lowp_gemms without fold_fused (its kernel writes y)"),
                ("fold_zfree" in self._lowp_parts and "fold_2pass" not in self._lowp_parts,
                 "cw_lowp_gemms without fold_zfree unless with fold_2pass (fold_zfree's y has no mfro scale)"),
                (bool(self._lowp_parts & {"mfro", "mfro_fp16", "mfro_fp16c"}),
                 "cw_lowp_gemms without mfro / mfro_fp16 / mfro_fp16c (the Grams come from W, TF32 as the "
                 "caller's flags)"),
            ) if cond]
            if bad:
                raise ValueError("cw_step_fuse 'mfro' requires " + ", ".join(bad))
        for part in ("sketch_g", "sketch_wide", "sketch_sq"):
            if part in parts:
                bad = [why for cond, why in (
                    (not getattr(self, "_sk_fused", False), "cw_lowp_gemms with sketch_fused (the kernels it changes)"),
                    (part == "sketch_sq" and "sketch_wide" not in parts, "sketch_wide (its kernel forms the sums)"),
                    (part == "sketch_sq" and not self.rr_est_identity,
                     "precond one-sided (the Q / P EMA it feeds is the plain sum of squares)"),
                    (part == "sketch_g" and not self.cw_stacked_state, "cw_stacked_state (the buffers it reads)"),
                    (part == "sketch_g" and self.center_stats, "center_stats off (the sketch then reads s g itself)"),
                ) if cond]
                if bad:
                    raise ValueError(f"cw_step_fuse '{part}' requires " + ", ".join(bad))
        self._fcore_on = "fcore" in parts
        self._fcore_dirty = True
        if self._fcore_on:
            bad = [why for cond, why in (
                (not self._fold_on, "cw_fold_apply"),
                (self.lowrank_live_spectrum, "lowrank_live_spectrum off (K moves every step)"),
            ) if cond]
            if bad:
                raise ValueError("cw_step_fuse 'fcore' requires " + ", ".join(bad))
            for st in self._lr_store.values():
                st["Fsq"] = torch.zeros_like(st["UtU"])
        if "mgram" in parts and "mfro" not in parts:
            raise ValueError("cw_step_fuse 'mgram' requires 'mfro' (it forms mfro's Grams)")
        if "mgram_split" in parts and "mgram" not in parts:
            raise ValueError("cw_step_fuse 'mgram_split' requires 'mgram' (it splits that kernel's d range)")
        if "mgram16" in parts and "mgram" not in parts:
            raise ValueError("cw_step_fuse 'mgram16' requires 'mgram' (it changes that kernel's operand precision)")
        for part in ("pass2_fp16x3", "pass2_fp16x2"):
            if part in parts and "fold_2pass" not in self._lowp_parts:
                raise ValueError(f"cw_step_fuse '{part}' requires cw_lowp_gemms fold_2pass (its pass 2)")
        if "mgram16w" in parts and ("mgram16" not in parts or "fold_2pass" not in self._lowp_parts):
            raise ValueError("cw_step_fuse 'mgram16w' requires 'mgram16' and cw_lowp_gemms fold_2pass (pass 2 "
                             "writes W)")
        self._sm_count = (torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
                          if "mgram_split" in parts and torch.cuda.is_available() else 0)

    def _u16_of(self, st, js=None):
        """fp16 U of a store (all members, or the rows `js`, a device index tensor): exactly the `_dq8(...).half()`
        (compact) or `U.half()` (fp32 state) the step would form."""
        if not self._compact:
            return st["U"].half() if js is None else st["U"].index_select(0, js).half()
        d = st["Ny"].shape[1]
        if js is None:
            return self._dq8(st["Uq"], st["Us"], d).half()
        return self._dq8(st["Uq"].index_select(0, js), st["Us"].index_select(0, js), d).half()

    def _u16_sync(self, st):
        if "Uh" in st:
            st["Uh"].copy_(self._u16_of(st))

    # ── cw_fold_apply: one R̂^-1 apply instead of two R̂^-1/2 applies (see the fold branch of the step) ──
    def _fold_init(self, cw_fold_apply):
        self._fold_on = bool(cw_fold_apply)
        self.cw_fold_apply = self._fold_on
        if not self._fold_on:
            if "fold_fp16" in self._lowp_parts:
                raise ValueError("cw_lowp_gemms 'fold_fp16' requires cw_fold_apply")
            if "restart_h2" in self._lowp_parts:
                raise ValueError("cw_lowp_gemms 'restart_h2' requires cw_fold_apply with fold_2pass")
            return
        if "restart_h2" in self._lowp_parts and not ("fold_2pass" in self._lowp_parts
                                                      and self.msign_precision == "fp16k"):
            raise ValueError("cw_lowp_gemms 'restart_h2' requires fold_2pass and msign_precision 'fp16k' (it changes "
                             "the fp16k msign's r-space restart products)")
        bad = [why for cond, why in (
            (self.lowrank_rank <= 0, "lowrank_rank > 0"),
            (not self.diag_metric, "the diagonal metric"),
            (self._lf_on, "lowrank_floor_ref != 'lambda_max'"),
            (self.lowrank_innovation != "off", "lowrank_innovation='off'"),
            (self._hb_on, "head_block_base='off'"),
            (getattr(self, "_rsw_on", False), "cw_rside_whiten='msign'"),
            (self.cw_picard_iters != 1, "cw_picard_iters=1"),
            (not self.use_polar or self.flat_outer, "the full msign direction (use_polar, not flat_outer)"),
            (self.msign != "full" or self.polar_method != "polar_express", "msign='full', polar_method='polar_express'"),
            (self.msign_precision not in ("fp32", "fp16", "fp16k"), "msign_precision 'fp32', 'fp16' or 'fp16k'"),
            ("fold_zfree" in self._lowp_parts and self.msign_precision != "fp32"
             and not ("fold_2pass" in self._lowp_parts and self.msign_precision == "fp16k"),
             "msign_precision 'fp32' with cw_lowp_gemms fold_zfree ('fp16k' too with fold_2pass)"),
            (self.head_split_msign != "off", "head_split_msign='off'"),
            (self.soap_v, "soap_v off"),
            (self.dump_pre_polar_every > 0, "dump_pre_polar_every=0"),
            (bool(self._lowp_parts & {"apply", "apply_fp16"}),
             "cw_lowp_gemms without apply / apply_fp16 (the fold's apply is fp32/TF32)"),
        ) if cond]
        if bad:
            raise ValueError("cw_fold_apply requires " + ", ".join(bad))
        for s in self._lr_store.values():
            s["UtU"] = self._utu(self._U(s))

    @staticmethod
    def _utu(U):
        """UᵀU (n, k, k) in fp32 with TF32 off: the fold's R̂^-1 core 2C + C UᵀU C is exact only with the U the step
        applies (the compact int8 U is not orthonormal), and C reaches ~1/sqrt(δ), so UᵀU - I must not carry
        TF32's 1e-3 rounding."""
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            return U.transpose(-2, -1) @ U
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev

    def _fold_refresh_utu(self, s):
        if "UtU" in s:
            s["UtU"].copy_(self._utu(self._U(s)))
        self._fcore_dirty = True      # U moved (`_set_U`) or the state was loaded: "fcore" re-forms C2 next step

    _fcore_on = False
    _fcore_dirty = True

    def _fold_core(self, s):
        """The fold's R̂^-1 core C2 (n, k, k) of a store: 2C + C UᵀU C, C = Kh - I ("ns" core), else
        diag(2c) + diag(c) UᵀU diag(c), c = K^-p/2 - 1. One expression for the per-step form and the "fcore" copy."""
        if self._core_mat:
            eye = torch.eye(s["Kc"].shape[-1], dtype=s["Kc"].dtype, device=s["Kc"].device)
            C = s["Kh"] - eye
            return 2.0 * C + C @ s["UtU"] @ C
        c = self._dside_kpow(s["K"]) - 1.0
        return torch.diag_embed(2.0 * c) + c.unsqueeze(-1) * s["UtU"] * c.unsqueeze(-2)

    def _fcore_sync(self):
        """cw_step_fuse "fcore": re-form every store's C2 after a write to U / K / Kc / Kh (eager, in place, so a
        captured CUDA graph keeps reading the same buffer). The refresh and a load mark it through
        `_fold_refresh_utu` (every U write goes through `_set_U`; the K / Kc / Kh writes of a refresh follow its
        `_set_U`, and this runs at the next step's start, after all of them)."""
        if not (self._fcore_on and self._fcore_dirty):
            return
        with torch.no_grad():
            for s in self._lr_store.values():
                s["Fsq"].copy_(self._fold_core(s))
        self._fcore_dirty = False

    @staticmethod
    def _lowrank_zy(lr, side, a):
        """(z, y) = (a R̂^-1/2, a R̂^-1) on the right for A (a: r x d) / (R̂^-1/2 a, R̂^-1 a) on the left for B
        (a: d x r), from one projection P = a U and one batched expansion: R̂^-1/2 = I + U C Uᵀ and
        R̂^-1 = I + U C2 Uᵀ (C2 = 2C + C UᵀU C, exact for the applied U even when UᵀU != I)."""
        U, _, kmh = lr[side]
        C2 = lr[side + "_sq"]
        k = U.shape[-1]
        if side == "A":
            P = a @ U                                                       # r x k
            PC = (P @ kmh) if kmh.dim() == 3 else P * kmh.unsqueeze(1)
            E = torch.cat([PC, P @ C2], -2) @ U.transpose(-2, -1)           # 2r x d
            r = a.shape[-2]
            return a + E[..., :r, :], a + E[..., r:, :]
        P = U.transpose(-2, -1) @ a                                         # k x r
        CP = (kmh @ P) if kmh.dim() == 3 else kmh.unsqueeze(-1) * P
        E = U @ torch.cat([CP, C2 @ P], -1)                                 # d x 2r
        r = a.shape[-1]
        return a + E[..., :r], a + E[..., r:]

    MGRAM16_TARGET_LOG2 = 8     # mgram16: operands scaled to ||X s||_F <= 2^8 (|entries| <= 2^8, RMS ~2^8 / sqrt(r d))

    def _mgram_fn(self, A, idxs=None, state=None, w_scale=None):
        """cw_step_fuse "mgram": the (X Xᵀ, X U) one-kernel pair for merged_fro_step_wgram, or None (torch
        products). On the GPU kernel path when r is a multiple of the 64 tile; else the torch reference pair.
        "mgram16" (given the group's idxs): a (pair_A, pair_B) tuple of fp16-operand pairs (`_mgram16_pair`)."""
        if "mgram" not in self._fuse_parts:
            return None
        from lora_playground.kernels import fold_2pass as F2
        r = A.shape[-2]
        k = bool(self._fold_zfree_kernel) and r % 64 == 0
        # 128 x 128 tiles, 8 warps where r allows (recipe_b16, r = 256: step median 24.12 vs 24.51 ms with 64 x 64)
        bm, nw = (128, 8) if r % 128 == 0 else (64, 4)
        if "mgram16" in self._fuse_parts and idxs is not None:
            sms = self._sm_count
            sp = ((lambda X, U: self._mgram_split(X.shape[0], r, U.shape[-1], X.shape[-1], bm, sms))
                  if "mgram_split" in self._fuse_parts and k else (lambda X, U: 1))
            return tuple(self._mgram16_pair(idxs, side, state, k, bm, nw, sp, None if w_scale is None else xs)
                         for side, xs in zip(("A", "B"), w_scale or (None, None)))
        if "mgram_split" in self._fuse_parts and k:
            sms = self._sm_count
            return lambda X, U: F2.pass1(X, U, kernel=k, precision="tf32", BM=bm, num_warps=nw,
                                         split=self._mgram_split(X.shape[0], r, U.shape[-1], X.shape[-1], bm, sms))
        return lambda X, U: F2.pass1(X, U, kernel=k, precision="tf32", BM=bm, num_warps=nw)

    def _mgram16_xscale(self, idxs, side, X=None):
        """mgram16w: W's fp16 scale for pass 2's output. Traced step: from last step's stored ||W||_F (updated by
        `_mgram16_pair`); eager (X = W in the small-side orientation): the current ||W||_F, stored."""
        key, t, fl = (tuple(idxs), "mg" + side), self.MGRAM16_TARGET_LOG2, self.FOLD_FP16_FLOOR
        if X is not None:
            cur = X.float().square().sum((-2, -1)).sqrt().clamp_min(fl)
            buf = self._fold_amax.get(key)
            if buf is None:
                buf = self._fold_amax[key] = cur.clone()
            else:
                buf.copy_(cur)
            m = cur
        else:
            m = self._fold_amax.get(key)
            if m is None:
                raise RuntimeError("mgram16w: scale buffer missing inside the traced step (an eager step creates it)")
        return torch.exp2(t - torch.ceil(torch.log2(m.clamp_min(fl))))

    def _mgram16_pair(self, idxs, side, state, kernel, bm, nw, split_of, xs=None):
        """cw_step_fuse "mgram16": the (X Xᵀ, X U) pair of one side (X = W_A, U = Aᵀ; X = W_Bᵀ, U = B) with fp16
        operands (`kernels.mgram16.pair16`). Per-pair power-of-two scales 2^(t - ceil(log2 m)), t =
        MGRAM16_TARGET_LOG2. For X, m = ||W||_F of the PREVIOUS step, from the trace of the Gram returned (no extra
        read of W in the traced step), stored with the fold_fp16 magnitudes so `_fold_needs_eager` keeps the step
        eager while a stored m sits at the floor (a zero W); |X s| <= 2^t ||W_now||_F / ||W_prev||_F, so fp16 holds
        unless ||W||_F grows ~256x in one step. An eager step uses the current ||W||_F. For U, m = ||F||_F of the
        current factor, from the running Gram's trace when `state` is given (else one read of the factor). The
        scales come back exactly (fp32 epilogue). xs (mgram16w): X is already fp16 W xs (pass 2 wrote it); the
        kernel reads it as is and the traced step stores ||W||_F from the returned Gram as above."""
        from lora_playground.kernels.mgram16 import pair16
        key, t, fl = (tuple(idxs), "mg" + side), self.MGRAM16_TARGET_LOG2, self.FOLD_FP16_FLOOR

        def sc(m):
            return torch.exp2(t - torch.ceil(torch.log2(m.clamp_min(fl))))

        def pair(X, U):
            if state is not None:
                mu = state["AAt" if side == "A" else "BtB"].diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(0).sqrt()
            else:
                mu = U.square().sum((-2, -1)).sqrt()
            buf = self._fold_amax.get(key)
            if xs is not None:
                G, H = pair16(X, U, xs, sc(mu), kernel=kernel, BM=bm, num_warps=nw, split=split_of(X, U))
                if torch.compiler.is_compiling():
                    buf.copy_(G.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(0).sqrt().clamp_min(fl))
                return G, H
            if not torch.compiler.is_compiling():
                cur = X.square().sum((-2, -1)).sqrt().clamp_min(fl)
                if buf is None:
                    self._fold_amax[key] = cur.clone()
                else:
                    buf.copy_(cur)
                return pair16(X, U, sc(cur), sc(mu), kernel=kernel, BM=bm, num_warps=nw, split=split_of(X, U))
            if buf is None:
                raise RuntimeError("mgram16: scale buffer missing inside the traced step (an eager step creates it)")
            G, H = pair16(X, U, sc(buf), sc(mu), kernel=kernel, BM=bm, num_warps=nw, split=split_of(X, U))
            buf.copy_(G.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(0).sqrt().clamp_min(fl))
            return G, H
        return pair

    @staticmethod
    def _mgram_split(n, r, k, d, bm, sms, min_slice=1024, max_split=4):
        """cw_step_fuse "mgram_split": the slice count s in 1..max_split whose active programs
        A = n s (T(T+1)/2 + T k / bm), T = r / bm (the lower Gram tiles exit at once), fill the last of the
        ceil(A / sms) waves best, among s with slices of at least min_slice columns; ties to the smaller s.
        recipe_b16 on RTX PRO 6000 (188 SMs, bm 128): n 32 -> s 2 (d 2048), 4 (d 8192), 1 (d 512); n 16 -> s 1
        (d 2048), 3 (d 8192)."""
        t = r // bm
        per = t * (t + 1) // 2 + t * (k // bm)
        best, beff = 1, -1.0
        for s in range(1, max_split + 1):
            if s > 1 and d // s < min_slice:
                break
            a = n * s * per
            eff = a / (-(-a // sms) * sms) if sms else 0.0
            if eff > beff + 1e-9:
                best, beff = s, eff
        return best

    def _sketch_stage_group(self, idxs, gA, gB, Ks, lr, cb, want_sq=False):
        """sketch_batched: stage this step's sketch increment of one shape group (both sides) into slot _sk_slot.
        Z = Kᵀ g / sqrt(r) is never formed (lora_playground.kernels.sketch)."""
        from lora_playground.kernels.sketch import sketch_stage, sketch_update
        m = self.SKETCH_BATCH_M
        traced = torch.compiler.is_compiling()
        if getattr(self, "_sk_fused", False):
            fp = getattr(self, "_fuse_parts", ())
            gs = None
            stk = self._stk.get(tuple(idxs)) if "sketch_g" in fp else None
            if stk is not None:     # gA = s stk["gA"], gB = s stk["gB"]: read the buffers, s on W (see FUSE_PARTS)
                gA, gB, gs = stk["gA"], stk["gB"], self.grad_scale_buf
            sqs = []
            for side, g, K in (("A", gA, None if Ks is None else Ks[0]),
                               ("B", gB.transpose(-2, -1), None if Ks is None else Ks[1])):
                s = self._store(idxs, side)
                out = sketch_update(s["Ny"], g.float(), s["Dw"].rsqrt(), K, lr[side][0], self._G(s, idxs, side),
                                    cb, check=not traced, gs=gs, wide="sketch_wide" in fp, sq=want_sq)
                if want_sq:     # column sums of squares of the g passed (raw under sketch_g: times s²)
                    sqs.append(out[1] if gs is None else out[1] * (gs * gs))
            return tuple(sqs) if want_sq else None
        for side, g, K in (("A", gA, None if Ks is None else Ks[0]),
                           ("B", gB.transpose(-2, -1), None if Ks is None else Ks[1])):
            s = self._store(idxs, side)
            key = (self._lr_groups[tuple(idxs)], side)
            bufs = self._sk_bufs.get(key)
            n, r, d = g.shape
            ell = s["Ny"].shape[-1]
            if bufs is None:
                if traced:
                    raise RuntimeError("sketch_batched: staging buffers missing inside the traced step")
                bufs = self._sk_bufs[key] = {
                    "GD": torch.zeros(n, m * r, d, device=g.device, dtype=torch.bfloat16),
                    "Wst": torch.zeros(n, m * r, ell, device=g.device, dtype=torch.float32)}
            U = lr[side][0]
            sketch_stage(bufs["GD"], bufs["Wst"], self._sk_slot, g.float(), s["Dw"].rsqrt(), K, U,
                         self._G(s, idxs, side), cb, check=not traced and not self._fold_fused)

    @torch.no_grad()
    def _sketch_flush_pending(self):
        """Fold the staged steps into Ny (all groups and sides); a no-op with nothing staged."""
        j = getattr(self, "_sk_pending", 0)
        if not j:
            return
        from lora_playground.kernels.sketch import sketch_flush
        cb = self.curvature_beta ** self.lowrank_sketch_stride     # the decay the staged steps were weighted with
        for (gkey, side), bufs in self._sk_bufs.items():
            s = self._lr_store[(gkey, side)]
            r = bufs["GD"].shape[1] // self.SKETCH_BATCH_M
            sketch_flush(s["Ny"], bufs["GD"], bufs["Wst"], j, r, cb)
        self._sk_pending = 0

    def before_checkpoint_save(self):
        """Called by checkpoint.save_checkpoint: Ny must be exact in the saved state."""
        self._sketch_flush_pending()

    def _cg_key(self):
        """The base key (cw_mfro_s_every's reuse flag) plus lowrank_sketch_stride's host gate `_sk_on`: the body is
        traced once per value of each, and one manual CUDA graph is held per (reuse, sketch-on) pair."""
        return (super()._cg_key(), bool(self._sk_on))

    FOLD_FP16_FLOOR = 1e-20     # floor on the stored max|a| (an all-zero pair keeps a finite scale)

    def _fold_ascale(self, idxs, side, a, target_log2=0):
        """fold_fp16: per-pair power-of-two scale 2^-ceil(log2 m) for the fold input a, m = max|a| of the PREVIOUS
        step (msign is invariant to a's scale; the caller removes it exactly at the unwhiten). A stale m lets the
        cast fuse into the kernel that forms a; with |a 2^-ceil(log2 m)| <= max|a_now| / m, the projection a U is
        bounded by sqrt(d) max|a_now| / m (U's columns are unit), so fp16 holds unless max|a| grows ~700x in one
        step at d = 8192. An eager step (the first step, diagnostic steps) uses the CURRENT max|a| (exact) and
        stores it. A stored m at the floor means a was all zero (every A side at step 1: LoRA starts at B = 0), and
        a stale scale from it overflows the next step's cast; `_fold_needs_eager` keeps the step eager until every
        stored m is above the floor."""
        key = (tuple(idxs), side)
        if a is None:     # traced, the caller stores max|a| itself (cw_lowp_gemms fold_x1)
            buf = self._fold_amax.get(key)
            if buf is None:
                raise RuntimeError("fold_fp16: scale buffer missing inside the traced step (an eager step creates it)")
            return torch.exp2(target_log2 - torch.ceil(torch.log2(buf))).view(-1, 1, 1)
        cur = a.abs().amax(dim=(-2, -1)).clamp_min(self.FOLD_FP16_FLOOR)
        buf = self._fold_amax.get(key)
        if not torch.compiler.is_compiling():
            if buf is None:
                buf = self._fold_amax[key] = cur.clone()
            else:
                buf.copy_(cur)
            return torch.exp2(target_log2 - torch.ceil(torch.log2(cur))).view(-1, 1, 1)
        if buf is None:
            raise RuntimeError("fold_fp16: scale buffer missing inside the traced step (an eager step creates it)")
        sc = torch.exp2(target_log2 - torch.ceil(torch.log2(buf))).view(-1, 1, 1)
        buf.copy_(cur)
        return sc

    def _fold_needs_eager(self):
        """fold_fp16: True while a stored max|a| sits at the floor (see `_fold_ascale`); one host read per step
        until it first clears, never after."""
        if getattr(self, "_fold_amax_ok", False) or not ({"fold_fp16", "sketch_fp16c"}
                                                         & set(getattr(self, "_lowp_parts", ()))
                                                         or "mgram16" in getattr(self, "_fuse_parts", ())):
            return False
        if not self._fold_amax:
            return True
        ok = bool(torch.stack([v.min() for v in self._fold_amax.values()]).min().item() > self.FOLD_FP16_FLOOR)
        self._fold_amax_ok = ok
        return not ok

    @staticmethod
    def _lowrank_zy_h(lr, side, a, fused=False, yscale=None):
        """`_lowrank_zy` with the two d-sized products in fp16 (fp32 accumulation): a (already scaled so |a| is
        O(1), `_fold_ascale`) and U cast to fp16; the k x k core products P C, P C2 in fp32; their rows (A) /
        columns (B) scaled by powers of two to max 1 before the expansion's fp16 cast and multiplied back in fp32
        (the expansion output is then bounded by sqrt(k)). The residual a stays fp32.
        yscale (broadcastable to y): y is returned multiplied by it, in the kernel that forms y (cw_step_fuse
        "mfro"). Forming z and y as the two halves of one (n, 2, ., .) tensor so a is read once was measured
        SLOWER on Blackwell under torch 2.7 and 2.13 (Inductor then splits it worse), so z and y stay separate."""
        U16 = lr[side + "_h16"]
        kmh = lr[side][2]
        C2 = lr[side + "_sq"]
        p2 = lambda x, dim: torch.exp2(torch.ceil(torch.log2(x.abs().amax(dim=dim, keepdim=True).clamp_min(1e-30))))
        if side == "A":
            P = (a.half() @ U16).float()                                    # r x k
            PC = (P @ kmh) if kmh.dim() == 3 else P * kmh.unsqueeze(1)
            M = torch.cat([PC, P @ C2], -2)                                 # 2r x k
            sm = p2(M, -1)
            r = a.shape[-2]
            if fused:                   # expansion + epilogue in one kernel: E never reaches memory
                from lora_playground.kernels.fold_expand import fold_expand
                M16 = (M / sm).half()
                z, y = fold_expand(a.contiguous(), M16[:, :r], sm[:, :r], M16[:, r:], sm[:, r:], U16, check=False)
                return z, (y if yscale is None else y * yscale)
            E = ((M / sm).half() @ U16.transpose(-2, -1)).float() * sm      # 2r x d
            y = a + E[..., r:, :]
            return a + E[..., :r, :], (y if yscale is None else y * yscale)
        P = (U16.transpose(-2, -1) @ a.half()).float()                      # k x r
        CP = (kmh @ P) if kmh.dim() == 3 else kmh.unsqueeze(-1) * P
        M = torch.cat([CP, C2 @ P], -1)                                     # k x 2r
        sm = p2(M, -2)
        r = a.shape[-1]
        if fused:
            from lora_playground.kernels.fold_expand import fold_expand_left
            M16 = (M / sm).half()
            z, y = fold_expand_left(a.contiguous(), M16[..., :r], sm[..., :r], M16[..., r:], sm[..., r:], U16,
                                    check=False)
            return z, (y if yscale is None else y * yscale)
        E = (U16 @ (M / sm).half()).float() * sm                            # d x 2r
        y = a + E[..., r:]
        return a + E[..., :r], (y if yscale is None else y * yscale)

    @staticmethod
    def _lowrank_y_h(lr, side, a, fused=False, kernel=False):
        """fold_zfree: `_lowrank_zy_h` without z. Returns (a, y, (V, W)): a itself (msign's Gram operand), y = a R̂^-1
        (A side; R̂^-1 a for B) by the fp16 expansion of `_lowrank_zy_h`, and the Gram correction in a's small-side
        orientation (r x k), W = a U (A) / aᵀ U (B) and V = W C2, so that z zᵀ = a aᵀ + V Wᵀ (A) / zᵀ z = aᵀ a + V Wᵀ
        (B) with z = a R̂^-1/2: R̂^-1/2 R̂^-1/2 = R̂^-1 = I + U C2 Uᵀ. W and V are formed from the fp32 U at ~fp32
        accuracy (kernel: tf32x3 Triton products; else torch fp32): msign's Gram adds V Wᵀ to a aᵀ, which it cancels by
        up to ~20x on the recipe's operands, and a W from the fp16 U doubled the step's max error vs the fp64 reference
        on the step-562 checkpoint (scripts/bench/perf_fixes_equiv.py)."""
        U, U16 = lr[side][0], lr[side + "_h16"]
        C2 = lr[side + "_sq"]
        p2 = lambda x, dim: torch.exp2(torch.ceil(torch.log2(x.abs().amax(dim=dim, keepdim=True).clamp_min(1e-30))))
        aS = a if side == "A" else a.transpose(-2, -1)                      # r x d
        if kernel:
            from lora_playground.kernels.gram import bmm
            W = bmm(aS, U.float())                                          # r x k
            V = bmm(W, C2.float())                                          # C2 symmetric: W C2
        else:
            W = aS @ U.float()
            V = W @ C2.float()
        if side == "A":
            sm = p2(V, -1)
            M16 = (V / sm).half()
            if fused:
                from lora_playground.kernels.fold_expand import fold_expand
                _, y = fold_expand(a.contiguous(), None, None, M16, sm, U16, check=False)
            else:
                y = a + (M16 @ U16.transpose(-2, -1)).float() * sm
            return a, y, (V, W)
        My = V.transpose(-2, -1)                                            # k x r: C2 Uᵀ a
        sm = p2(My, -2)
        M16 = (My / sm).half()
        if fused:
            from lora_playground.kernels.fold_expand import fold_expand_left
            _, y = fold_expand_left(a.contiguous(), None, None, M16, sm, U16, check=False)
        else:
            y = a + (U16 @ M16).float() * sm
        return a, y, (V, W)

    def _fold_2pass_W(self, lr, aA, aB, sA, sB, Qw, Pw, whA, whB, amax_keys=None, w16=None):
        """cw_lowp_gemms fold_2pass: W_A, W_B of the fold with neither z nor y formed. aA (n, r, d_in), aB (n, d_out, r)
        carry the fold_fp16 scales sA, sB (n, 1, 1). Per side in the small-side orientation X (aA; aBᵀ, a view):
        (G0, P) = (X Xᵀ, X U) in one pass (`kernels.fold_2pass.pass1`, tf32x3), V = P C2, G = G0 + V Pᵀ
        (symmetrized), msign's iteration on G returning Q_total (restart in r x r space), then
        W = (Q / s) X + ((Q / s) V) Uᵀ, times the unwhiten diagonal (`pass2`; the A side's columns by Q_w, the B
        side's rows by P_w, written as (n, d_out, r)). A non-identity r-side whitener (rr_identity off) is applied
        after pass 2 instead, as the fold_zfree path does.
        amax_keys (cw_lowp_gemms fold_x1, traced): the `_fold_amax` keys of the A and B sides; pass 1 also returns
        each row's max|a s| (`kernels.fold_2pass.pass1`, rowmax) and the stored max|a| becomes max|a s| / s. w16 (cw_step_fuse mgram16w, rr_identity): per side (n,)
        powers of two; pass 2 then writes W w16 in fp16 (the scale folded into Q, exact)."""
        from lora_playground.kernels import fold_2pass as F2
        kern = self._fold_zfree_kernel
        # LORA_F2_DIAG (diagnostic, eager steps only): comma list of "qa_tf32" (pass 2's Q a in TF32, not tf32x3;
        # "qa_fp16x3" / "qa_fp16x2": fp16 split forms at every d), "gram64"
        # (G0 + V Pᵀ summed in fp64), "ref2" (pass 2 as fold_zfree's arithmetic, torch)
        diag = set() if torch.compiler.is_compiling() else set(os.environ.get("LORA_F2_DIAG", "").split(","))
        Xs, Gs, Vs = [], [], []
        for side, X in (("A", aA), ("B", aB.transpose(-2, -1))):
            U = lr[side][0].float()
            k1 = kern and X.shape[-2] % 64 == 0 and U.shape[-1] % 64 == 0
            if amax_keys is not None:
                left = side == "B"
                Xb = aB if left else aA
                G0, P, rmax = F2.pass1(Xb, U, kernel=k1, left=left, rowmax=True)
                X = Xb.transpose(-2, -1) if left else Xb
                s = sB if left else sA
                self._fold_amax[amax_keys[1 if left else 0]].copy_(
                    (rmax.amax(-1) / s.view(-1)).clamp_min(self.FOLD_FP16_FLOOR))
            else:
                G0, P = F2.pass1(X, U, kernel=k1)
            C2 = lr[side + "_sq"].float()
            if kern:
                from lora_playground.kernels.gram import bmm
                V = bmm(P, C2)                                          # C2 symmetric: P C2
                if "gram64" in diag:
                    G = (G0.double() + V.double() @ P.double().transpose(-2, -1)).float()
                else:
                    G = G0 + bmm(V, P.transpose(-2, -1))
            else:
                V = P @ C2
                G = G0 + V @ P.transpose(-2, -1)
            Xs.append(X); Gs.append(0.5 * (G + G.transpose(-2, -1))); Vs.append(V)
        p16k = self.msign_precision == "fp16k"
        QA, QB = msign_gram_shared((aA, aB), self.ns_steps, "fp16k" if p16k else "fp32", self.eps, grams_in=Gs,
                                   return_q=True, gram_kernel=kern and not p16k, restart_mode="r",
                                   kernel=(self._msign_kernel and kern) if p16k else None,
                                   restart_h2="restart_h2" in self._lowp_parts)
        QA = QA / sA
        QB = QB / sB
        out = []
        for side, X, Q, V, D, wh, left in (("A", Xs[0], QA, Vs[0], Qw, whA, False),
                                           ("B", Xs[1], QB, Vs[1], Pw, whB, True)):
            U16 = lr[side + "_h16"]
            k2 = kern and X.shape[-2] % 64 == 0 and U16.shape[-1] % 64 == 0 and "ref2" not in diag
            # cw_step_fuse pass2_fp16x3 / pass2_fp16x2: Q a on fp16 mma (split hi + lo) where d >= PASS2_FP16_MIN_D
            p2h = ("fp16x3" if "pass2_fp16x3" in self._fuse_parts else
                   "fp16x2" if "pass2_fp16x2" in self._fuse_parts else None)
            prec = ("tf32" if "qa_tf32" in diag else "fp16x3" if "qa_fp16x3" in diag else
                    "fp16x2" if "qa_fp16x2" in diag else
                    p2h if (p2h and X.shape[-1] >= self.PASS2_FP16_MIN_D) else "tf32x3")
            if self.rr_identity and w16 is not None:
                ws = w16[0 if side == "A" else 1].view(-1, 1, 1)
                out.append(F2.pass2(Q * ws, X, V, U16, colscale=D.float().contiguous(), kernel=k2, left=left,
                                    precision=prec, out_dtype=torch.float16))
            elif self.rr_identity:
                out.append(F2.pass2(Q, X, V, U16, colscale=D.float().contiguous(), kernel=k2, left=left,
                                    precision=prec))
            else:
                o = wh(F2.pass2(Q, X, V, U16, kernel=k2, left=left, precision=prec))
                out.append(o * (D.unsqueeze(1) if not left else D.unsqueeze(-1)))
        return out[0], out[1]

    @staticmethod
    def _lowrank_isq2(lr, side, a):
        """Apply R̂^-1 (the square of `_lowrank_isqrt`'s operator X = I + U C Uᵀ): X² = I + U C2 Uᵀ with
        C2 = 2C + C UᵀU C (lr["<side>_sq"], k x k), on the right for A (a: r x d), on the left for B (a: d x r).
        cw_lowp_gemms "apply" / "apply_fp16": the two d-sized products take low-precision inputs as in
        `_lowrank_isqrt`; the k x k core product is fp32."""
        U = lr[side][0]
        C2 = lr[side + "_sq"]
        Ul = lr.get(side + "_lp")
        if Ul is not None:
            lp = Ul.dtype
            sc = (a.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30) if lp == torch.float16 else None)
            az = a if sc is None else a / sc
            if side == "A":
                c = ((az.to(lp) @ Ul).float() @ C2)
                if lp == torch.float16:
                    cs = c.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
                    corr = ((c / cs).to(lp) @ Ul.transpose(-2, -1)).float() * cs
                else:
                    corr = (c.to(lp) @ Ul.transpose(-2, -1)).float()
            else:
                c = C2 @ (Ul.transpose(-2, -1) @ az.to(lp)).float()
                if lp == torch.float16:
                    cs = c.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
                    corr = (Ul @ (c / cs).to(lp)).float() * cs
                else:
                    corr = (Ul @ c.to(lp)).float()
            return a + (corr if sc is None else corr * sc)
        if side == "A":
            return a + ((a @ U) @ C2) @ U.transpose(-2, -1)
        return a + U @ (C2 @ (U.transpose(-2, -1) @ a))

    # ── damping floor relative to λ_max of the full metric (lowrank_floor_ref) ──
    # State per side, stacked per shape group like U, K (pair_state views lrF*_<side>, serialized):
    # Fl λ_max(M0) at the last refit (1 before any), FK K' (k), FT T (k x k), Fv the power
    # iteration's warm vector (d), Fn the refresh count `nref` the refit belongs to (a checkpoint
    # without this state, or one written with the floor off, refits at the first step).
    LF_POWER_ITERS = 30
    # dtype of the refit's d x k^2 Gram / matvec inputs (None = float32, the default). bf16 inputs were measured
    # no faster (the refit's cost is its batched k x k eighs) and looser: λ_max off by ~1e-2, the floor held only to
    # ~1e-2 at δ = 1e-4 and to 0.6 c at δ = 1e-6; kept as a switch for re-measuring that only.
    LF_GRAM_DTYPE = None

    def _lf_init(self, lowrank_floor_ref):
        if lowrank_floor_ref not in {"diag_max", "lambda_max", "prequential"}:
            raise ValueError("lowrank_floor_ref must be 'diag_max', 'lambda_max' or 'prequential', "
                             f"got {lowrank_floor_ref!r}")
        self.lowrank_floor_ref = str(lowrank_floor_ref)
        # "prequential" applies M0 + c I in the same closed form, with c chosen per pair side by data (_pq_*)
        self._lf_on = self.lowrank_floor_ref in ("lambda_max", "prequential") and self.lowrank_rank > 0
        self._pq_on = False
        self._lf_tag = None
        if self.lowrank_floor_ref == "prequential" and self.lowrank_rank <= 0:
            raise ValueError("lowrank_floor_ref='prequential' requires lowrank_rank > 0")
        if self.lowrank_floor_ref == "diag_max":
            return
        if (self.lowrank_innovation != "off" or self._hb_on or self.rdinv_variant != "A"
                or self.cw_no_diag_curv):
            raise ValueError("lowrank_floor_ref='lambda_max' requires lowrank_innovation='off', "
                             "head_block_base='off', rdinv_variant='A' and the diagonal curvature on")
        if not self._lf_on:      # lowrank_rank = 0: no rank-k part, λ_max(M0) = max D0 = 1
            return
        for idxs, gkey in self._lr_groups.items():
            for side in ("A", "B"):
                s = self._lr_store[(gkey, side)]
                n, d, k = len(idxs), s["Dw"].shape[1], s["K"].shape[1]
                dev = s["K"].device
                s["Fl"] = torch.ones((n,), dtype=torch.float32, device=dev)
                s["FK"] = torch.ones((n, k), dtype=torch.float32, device=dev)
                s["FT"] = torch.eye(k, dtype=torch.float32, device=dev).repeat(n, 1, 1)
                s["Fv"] = torch.zeros((n, d), dtype=torch.float32, device=dev)
                s["Fn"] = torch.zeros((n,), dtype=torch.int64, device=dev)
                for j, i in enumerate(idxs):
                    for name in ("Fl", "FK", "FT", "Fv", "Fn"):
                        self.pair_state[i][f"lr{name}_{side}"] = s[name][j]
        self._pq_init()

    def _lf_delta(self):
        return self.delta if self.rdinv_delta is None else self.rdinv_delta

    def _lf_c(self, s):
        """The store's per-pair ridge c (n,): δ·λ_max(M0) ("lambda_max"), or the selected c ("prequential")."""
        return s["Pc"] if self._pq_on else self._lf_delta() * s["Fl"]

    def adapt_checkpoint_tensor(self, i, key, v, cur):
        """Called by checkpoint.apply_checkpoint for a pair-state tensor whose saved shape differs from this run's.
        A resume with a smaller lowrank_oversample p' < p: the sketch Ny = EMA[R_t] [U | G] has independent
        columns, so its first k + p' columns are exactly the sketch with probe G[:, :p']. Returns the slice (and
        makes `_gen_columns` regenerate G as the first p' of the checkpoint's p columns), or None (no adaptation)."""
        side = key[-1]
        if not (key in (f"lrNy_{side}", f"lrG_{side}") and side in "AB" and v.dim() == 2 and cur.dim() == 2
                and v.shape[0] == cur.shape[0] and v.shape[1] > cur.shape[1]):
            return None
        k = self.pair_state[i][f"lrK_{side}"].shape[0]
        p_ckpt = v.shape[1] - (k if key.startswith("lrNy") else 0)
        prev = getattr(self, "_probe_draw_p", None)
        if prev is not None and prev != p_ckpt:
            raise ValueError(f"checkpoint oversample differs across pairs ({prev} vs {p_ckpt} at pair {i} {key})")
        if v.shape[1] - p_ckpt + self.lowrank_oversample != cur.shape[1] and key.startswith("lrNy"):
            return None     # ell clipped at d: not a plain oversample change
        self._probe_draw_p = p_ckpt
        return v[:, :cur.shape[1]].clone()

    def after_checkpoint_load(self):
        """Called by checkpoint.apply_checkpoint. A checkpoint written with lowrank_floor_ref="lambda_max"
        carries lrF*_<side> state; resuming it with "diag_max" would silently change the step's metric
        mid-run, so it raises unless env LOWRANK_FLOOR_ALLOW_DROP=1 (the state is then discarded)."""
        self._cg_drop()                         # the load may have replaced tensors a captured step reads
        self._core_after_load()
        self._pq_after_load()
        self._rsw_after_load()
        self._lr_cache.clear()                  # a dequantized U cached before the load is stale
        for s in self._lr_store.values():       # the loaded U (copied into the store views) -> its UᵀU, fp16 copy
            self._fold_refresh_utu(s)
            self._u16_sync(s)
        self._mfro_grams.clear()                # re-formed from the loaded factors at the next step
        self._mfro_s_ready = False              # cw_mfro_s_every: the next step recomputes s
        if self._lf_on:
            return
        found = sorted({k for st in self.pair_state.values() for k in st if k.startswith("lrF")})
        if not found:
            return
        if os.environ.get("LOWRANK_FLOOR_ALLOW_DROP") == "1":
            for st in self.pair_state.values():
                for k in found:
                    st.pop(k, None)
            return
        raise ValueError(
            f"checkpoint carries lowrank_floor_ref='lambda_max' state ({', '.join(found[:5])}...) but this run has "
            f"lowrank_floor_ref={self.lowrank_floor_ref!r}: resume with --lowrank_floor_ref lambda_max, or set "
            "LOWRANK_FLOOR_ALLOW_DROP=1 to discard it and switch the floor to diag_max.")

    def _core_after_load(self):
        """lowrank_refresh_core: an "ns" checkpoint (lrKc_/lrKh_ entries) cannot resume an "eigh" run (its K is
        not the step's operator); an "eigh" checkpoint resumes an "ns" run exactly as Kc = diag(K), Kh = diag(K^-1/2)
        on the pairs it refreshed (their cores are still I after the load)."""
        if not self._core_mat:
            found = sorted({k for st in self.pair_state.values() for k in st if k.startswith(("lrKc_", "lrKh_"))})
            if found:
                raise ValueError(f"checkpoint carries lowrank_refresh_core='ns' state ({', '.join(found[:4])}...); "
                                 "resume with --lowrank_refresh_core ns")
            return
        for s in self._lr_store.values():
            k = s["K"].shape[1]
            eye = torch.eye(k, dtype=torch.float32, device=s["Kc"].device)
            ident = (s["Kc"] - eye).abs().flatten(1).amax(-1) == 0
            conv = ident & (s["nref"] > 0)
            if bool(conv.any()):
                Kd = s["K"].clamp_min(1e-8)
                s["Kc"].copy_(torch.where(conv.view(-1, 1, 1), torch.diag_embed(Kd), s["Kc"]))
                s["Kh"].copy_(torch.where(conv.view(-1, 1, 1), torch.diag_embed(Kd.rsqrt()), s["Kh"]))
        self._fcore_dirty = True
        self._lr_cache = {}

    def _lf_esqrt(self, Dw, c):
        """E^1/2 = (D0/(D0 + c))^1/2 with D0 = Dw/max Dw (the diagonal of the last refresh), c (n,) = _lf_c."""
        D0 = Dw / Dw.amax(-1, keepdim=True).clamp_min(1e-30)
        return (D0 / (D0 + c.unsqueeze(-1))).sqrt()

    def _rdinv_side(self, idxs, side, x, partner_trace=None):
        """lowrank_floor_ref="lambda_max": (q/q_max + c)^-1/2 with the pair's c = δ·λ_max(M0)."""
        if not self._lf_on:
            return self._rdinv(x, partner_trace=partner_trace)
        c = self._lf_c(self._store(idxs, side)).unsqueeze(-1)
        xmax = x.amax(dim=-1, keepdim=True)
        out = (x / xmax.clamp_min(1e-30) + c).rsqrt()
        return torch.where(xmax < 1e-30, torch.ones_like(out), out)

    @torch.no_grad()
    def _lf_refit(self, s, js, D0=None):
        """Refit Fl, FK, FT (and Fv, Fn) for store members js from the stored U, K, Dw.
        ``D0`` (len(js) x d), offline only: the undamped diagonal to refit at instead of Dw/max Dw."""
        from .spectral import lambda_max_power_iter_psd_op_batched as _lmax_op
        jt = torch.tensor(js, device=s["K"].device)
        # float32 throughout, as the refresh; TF32 is switched off for the refit's matmuls (the K' near the floor
        # come out of 1 + s with s ≈ -1, which TF32-rounded Grams would swamp).
        tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        try:
            U = self._U(s).index_select(0, jt).float()                            # n x d x k
            K = s["K"].index_select(0, jt).float().clamp_min(1e-30)
            Dw = s["Dw"].index_select(0, jt)
            if D0 is None:
                D0 = Dw / Dw.amax(-1, keepdim=True).clamp_min(1e-30)
            D0 = D0.to(U.device).float()
            # realized R̂ = X^-2, X = I + U Φ Uᵀ, Φ = K^-1/2 - 1; U = Qu Ru (Gram Cholesky), X = I + Qu S Quᵀ,
            # R̂ = I + Qu Lr Quᵀ = I + U A Uᵀ with A = Ru^-1 Lr Ru^-ᵀ
            lp = self.LF_GRAM_DTYPE

            def mm(a, b):        # the d x k^2 products; LF_GRAM_DTYPE (e.g. bf16) inputs, fp32 result
                return a @ b if lp is None else (a.to(lp) @ b.to(lp)).float()
            G = mm(U.transpose(-2, -1), U)
            Ru = torch.linalg.cholesky(0.5 * (G + G.transpose(-2, -1))).transpose(-2, -1)  # G = Ruᵀ Ru
            S = (Ru * (K.rsqrt() - 1.0).unsqueeze(-2)) @ Ru.transpose(-2, -1)
            sg, Ws = torch.linalg.eigh(0.5 * (S + S.transpose(-2, -1)))
            Lr = (Ws * ((1.0 + sg).clamp_min(1e-12).pow(-2) - 1.0).unsqueeze(-2)) @ Ws.transpose(-2, -1)
            Rinv = torch.linalg.solve_triangular(Ru, torch.eye(Ru.shape[-1], dtype=Ru.dtype, device=Ru.device)
                                                 .expand_as(Ru), upper=True)
            A = Rinv @ Lr @ Rinv.transpose(-2, -1)
            A = 0.5 * (A + A.transpose(-2, -1))
            sq = D0.sqrt().unsqueeze(-1)

            def apply(V):                                                         # M0 V
                W = sq * V
                return sq * (W + mm(U, A @ mm(U.transpose(-2, -1), W)))
            if self._pq_on:     # "prequential": c is selected from data (_pq_select); no λ_max power iteration
                lmax, v = s["Fl"].index_select(0, jt), s["Fv"].index_select(0, jt)
                c = s["Pc"].index_select(0, jt)
            else:
                diag = D0 * (1.0 + (mm(U, A) * U).sum(-1))
                lmax, v = _lmax_op(apply, diag, n_iters=self.LF_POWER_ITERS,
                                   v_init=s["Fv"].index_select(0, jt).float(), return_vec=True)
                c = self._lf_delta() * lmax
            e = D0 / (D0 + c.unsqueeze(-1))
            Ge = mm(U.transpose(-2, -1), e.unsqueeze(-1) * U)                    # Uᵀ E U
            Gv = Rinv.transpose(-2, -1) @ Ge @ Rinv                                # (E^1/2 Qu)ᵀ (E^1/2 Qu)
            sv, Wg = torch.linalg.eigh(0.5 * (Gv + Gv.transpose(-2, -1)))
            keep = sv > 1e-6 * sv.amax(-1, keepdim=True)
            sv_h = torch.where(keep, sv.clamp_min(0).sqrt(), torch.zeros_like(sv))
            sv_ih = torch.where(keep, sv.clamp_min(1e-30).rsqrt(), torch.zeros_like(sv))
            WgS = Wg * sv_h.unsqueeze(-2)
            T = WgS.transpose(-2, -1) @ Lr @ WgS                                   # V Λ Vᵀ = Qv T Qvᵀ
            st_, Wt = torch.linalg.eigh(0.5 * (T + T.transpose(-2, -1)))
            FT = Rinv @ ((Wg * sv_ih.unsqueeze(-2)) @ Wt)
            FK = (1.0 + st_).clamp_min(1e-30)
        finally:
            torch.set_float32_matmul_precision(tf32[1])
            torch.backends.cuda.matmul.allow_tf32 = tf32[0]
        s["Fl"].index_copy_(0, jt, lmax)
        s["FK"].index_copy_(0, jt, FK)
        s["FT"].index_copy_(0, jt, FT)
        s["Fv"].index_copy_(0, jt, v)
        s["Fn"].index_copy_(0, jt, s["nref"].index_select(0, jt))
        for key in [key for key in self._lr_cache if key[0] == "grp"]:      # U', K' changed
            del self._lr_cache[key]

    @torch.no_grad()
    def _lf_sync(self):
        """Refit pairs whose floor state is behind their refresh count (a checkpoint without it).
        Host reads only when a store's Fn / nref changed since the last check."""
        if not self._lf_on:
            return
        tag = tuple((s["Fn"]._version, s["nref"]._version) for s in self._lr_store.values())
        if tag == self._lf_tag:
            return
        for s in self._lr_store.values():
            nref, fn = s["nref"].tolist(), s["Fn"].tolist()
            js = [j for j, (a, b) in enumerate(zip(nref, fn)) if a > 0 and a != b]
            if js:
                self._lf_refit(s, js)
        self._lf_tag = tuple((s["Fn"]._version, s["nref"]._version) for s in self._lr_store.values())

    # ── prequential ridge (lowrank_floor_ref="prequential") ───────────────────────
    # The step applies M_c = M0 + c I per pair side (the "lambda_max" closed form, Dc = D0 + c, U' = E^1/2 U T, K'),
    # with c in absolute D0 units (max D0 = 1) chosen by held-out Gaussian likelihood, no anchor and no grid:
    #   J(c) = log det M_c + d log(tr(M_c⁻¹ H) / d),   H = Σ_s X_sᵀ X_s,  X_s = g_A / √r (A), g_Bᵀ / √r (B)
    # (-2 log-lik per row of N(0, κ M_c) at the best scale κ). H is ALWAYS data the metric was not built from:
    #  * first window (pair side not yet refreshed; the metric is diagonal): two-fold cross-validation on alternate
    #    steps. Per fold f the exact sufficient statistic is h_f = Σ_{s in f} diag(X_sᵀ X_s) (d) and the fold's
    #    diagonal D_f = h_f / max h_f; J_CV(c) = Σ_f n_f' [Σ log(D_f + c) + d log Σ_i h_f',i / (D_f,i + c)], f' the
    #    other fold, minimized every step from the second observed step on.
    #  * after: prequential. The stored M0 (frozen between refreshes; M_c0 = the realized closed form at the
    #    refresh's D0) is scored on the steps since the refresh that built it. Per step (two applications of M_c0⁻¹)
    #      a1 += tr(M_c0⁻¹ X_sᵀX_s) = T(c0),   a2 += tr(M_c0⁻² X_sᵀX_s) = -T'(c0),   a3 += tr(M_c0⁻³ X_sᵀX_s) = T''/2
    #    and at the refresh one exact Newton step on J in x = log c (_pq_select; log det derivatives closed form
    #    from U', K'), clipped to ±PQ_MAX_STEP. Over refreshes this
    #    walks c to a stationary point of the held-out J. (tr(M_c⁻¹ H) at ARBITRARY c has no compact c-free
    #    statistic -- its rank-k part needs X D_c⁻¹ U for each c -- hence one local step per window.) Then the
    #    Nystrom refresh runs and _lf_refit forms U', K' of the NEW M0 at the selected c (c does not enter U, K: the
    #    sketch is whitened by the raw diagonal Dw).
    # The window sample needs the step's gradient (read eagerly after the compiled or eager step body), so precond
    # must be one-sided (X is exactly the sample the estimator observes). State per side (stacked per shape group,
    # pair_state views lrP*_<side>): Pc c (n), Pn window step count, Pm (a1, a2, a3) (n, 3), Ph / Pk the first
    # window's fold sums (n, 2, d) and fold counts (n, 2).
    PQ_NUM_ULPS = 4.0      # numerics floor c >= 4 eps32 (D0 units): the refit's K' = c/(D0 + c) along M0's null
    #                        directions comes out of 1 + s, which fp32 resolves only to ~eps32 (not a damping knob)
    PQ_MAX_STEP = math.log(10.0)   # trust region of the refresh's Newton step in log c: one decade per refresh
    PQ_SCAN_PER_E = 1.0    # first window's CV line search: bracketing scan density in log c (points per e-fold)
    PQ_GOLDEN_ITERS = 20   # and its golden-section refinement: a 2 e-fold bracket shrinks to ~2e-4 e-folds

    def _pq_init(self):
        self._pq_on = self.lowrank_floor_ref == "prequential"
        if not self._pq_on:
            return
        if self.lowrank_rank <= 0:
            raise ValueError("lowrank_floor_ref='prequential' requires lowrank_rank > 0")
        if not self.rr_est_identity or self.lowrank_live_spectrum or self.center_stats:
            raise ValueError("lowrank_floor_ref='prequential' requires precond='one-sided' (the window sample is "
                             "g/√r, the estimator's own), lowrank_live_spectrum=False (M0 frozen between refreshes) "
                             "and center_stats=False")
        self._pq_cnum = self.PQ_NUM_ULPS * torch.finfo(torch.float32).eps
        self._pq_filled = False
        self._pq_marker = True
        self._pq_last = {}
        for idxs, gkey in self._lr_groups.items():
            for side in ("A", "B"):
                s = self._lr_store[(gkey, side)]
                n, d = len(idxs), s["Dw"].shape[1]
                dev = s["K"].device
                s["Pc"] = torch.full((n,), float("nan"), dtype=torch.float32, device=dev)   # filled by _pq_fill
                s["Pn"] = torch.zeros((n,), dtype=torch.float32, device=dev)
                s["Pm"] = torch.zeros((n, 3), dtype=torch.float32, device=dev)
                s["Ph"] = torch.zeros((n, 2, d), dtype=torch.float32, device=dev)
                s["Pk"] = torch.zeros((n, 2), dtype=torch.float32, device=dev)
                for j, i in enumerate(idxs):
                    for name in ("Pc", "Pn", "Pm", "Ph", "Pk"):
                        self.pair_state[i][f"lr{name}_{side}"] = s[name][j]

    @torch.no_grad()
    def _pq_fill(self):
        """c for pair sides that have none (NaN): a fresh run starts at the numerics floor c_num (no ridge until the
        first cross-validated choice); a run resumed from a "lambda_max" checkpoint continues at its c = δ·λ_max
        (U', K' were refit at it); one resumed from "diag_max" (no floor state, refit at the first step) at its
        floor scale δ (max D0 = 1)."""
        if not self._pq_on or self._pq_filled:
            return
        self._pq_filled = True
        for s in self._lr_store.values():
            c = s["Pc"]
            prior = torch.where(s["Fn"] > 0, self._lf_delta() * s["Fl"],
                                torch.where(s["nref"] > 0, torch.full_like(c, self._lf_delta()),
                                            torch.full_like(c, self._pq_cnum)))
            c.copy_(torch.where(torch.isnan(c), prior, c).clamp_min(self._pq_cnum))

    def _pq_after_load(self):
        """Prequential state (lrP*) restored into a run that would ignore it raises (as the floor state does), unless
        LOWRANK_FLOOR_ALLOW_DROP=1. In a prequential run, fill c where the checkpoint had none."""
        if self._pq_on:
            self._pq_filled = False
            self._pq_fill()
            return
        found = sorted({k for st in self.pair_state.values() for k in st if k.startswith("lrP")})
        if not found:
            return
        if os.environ.get("LOWRANK_FLOOR_ALLOW_DROP") == "1":
            for st in self.pair_state.values():
                for k in found:
                    st.pop(k, None)
            return
        raise ValueError(
            f"checkpoint carries lowrank_floor_ref='prequential' state ({', '.join(found[:5])}...) but this run has "
            f"lowrank_floor_ref={self.lowrank_floor_ref!r}: resume with --lowrank_floor_ref prequential, or set "
            "LOWRANK_FLOOR_ALLOW_DROP=1 to discard it.")

    def _pq_argmin(self, f, lo, hi):
        """Per-row argmin over x ∈ [lo, hi] (n,) of f: (n, S) -> (n, S): a scan at PQ_SCAN_PER_E points per unit of
        x brackets the minimum, golden-section search refines it. No host read beyond the scan size."""
        rng = (hi - lo).clamp_min(1e-6)
        S = int(math.ceil(float(rng.max()) * self.PQ_SCAN_PER_E)) + 1
        t = torch.linspace(0.0, 1.0, S, device=lo.device, dtype=lo.dtype)
        xs = lo.unsqueeze(-1) + rng.unsqueeze(-1) * t
        F = torch.nan_to_num(f(xs), nan=float("inf"))
        k = F.argmin(-1, keepdim=True)
        bx, bF = xs.gather(1, k), F.gather(1, k)
        a, b = xs.gather(1, (k - 1).clamp_min(0)), xs.gather(1, (k + 1).clamp_max(S - 1))
        g = (math.sqrt(5.0) - 1.0) / 2.0

        def fv(x):
            return torch.nan_to_num(f(x), nan=float("inf"))
        x1, x2 = b - g * (b - a), a + g * (b - a)
        f1, f2 = fv(x1), fv(x2)
        for _ in range(self.PQ_GOLDEN_ITERS):
            left = f1 < f2                           # minimum in [a, x2]
            b = torch.where(left, x2, b)
            a = torch.where(left, a, x1)
            xn = torch.where(left, b - g * (b - a), a + g * (b - a))
            fn = fv(xn)
            x2, f2, x1, f1 = (torch.where(left, x1, xn), torch.where(left, f1, fn),
                              torch.where(left, xn, x2), torch.where(left, fn, f2))
        xm = 0.5 * (a + b)
        fm = fv(xm)
        return torch.where(fm <= bF, xm, bx).squeeze(-1)

    @torch.no_grad()
    def _pq_observe(self):
        """Before the step body (it zeroes the gradients): add this step's sample to every pair side's window (fold
        sums before the first refresh, moments at the current c after it)."""
        self._pq_skipped = False
        if not self._pq_on:
            return
        self._pq_fill()
        N = self.lowrank_floor_pq_every
        if N > 1 and (int(self.pair_state[0]["step"]) + 1) % N:      # the step about to be taken is not sampled
            self._pq_skipped = True
            return
        stores = [(idxs, gkey, side) for idxs, gkey in self._lr_groups.items() for side in ("A", "B")]
        flags = torch.stack([torch.stack([(s["nref"] == 0).any(), (s["nref"] > 0).any()])
                             for s in (self._lr_store[(g, sd)] for _, g, sd in stores)]).tolist()   # one host read
        tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        try:
            for (idxs, gkey, side), (any_first, any_later) in zip(stores, flags):
                grads = [self.pairs[i][0 if side == "A" else 1].grad for i in idxs]
                if any(g is None for g in grads):
                    continue
                s = self._lr_store[(gkey, side)]
                r = self.pairs[idxs[0]][0].shape[0]
                X = torch.stack([g.float() for g in grads])
                X = (X if side == "A" else X.transpose(-2, -1)) / r ** 0.5                        # n x r x d
                if any_first:
                    self._pq_observe_cv(s, X, s["nref"] == 0)
                if any_later:
                    self._pq_observe_moments(s, X, s["nref"] > 0)
        finally:
            torch.set_float32_matmul_precision(tf32[1])
            torch.backends.cuda.matmul.allow_tf32 = tf32[0]

    def _pq_observe_cv(self, s, X, first):
        colsq = X.square().sum(-2)                                                              # n x d
        fold = torch.nn.functional.one_hot((s["Pk"].sum(-1).round().long() % 2), 2).to(colsq.dtype)
        w = fold * first.to(colsq.dtype).unsqueeze(-1)                                          # n x 2
        s["Ph"].add_(w.unsqueeze(-1) * colsq.unsqueeze(1))
        s["Pk"].add_(w)

    @torch.no_grad()
    def _pq_select_cv(self):
        """After the step body: re-select c on the sides still in their first window (two-fold CV, see above).
        Skipped on steps _pq_observe did not sample (lowrank_floor_pq_every): the CV data, hence its argmin, is
        unchanged."""
        if not self._pq_on or self._pq_skipped:
            return
        stores = list(self._lr_store.values())
        has = torch.stack([s["Pk"].sum() > 0 for s in stores]).tolist()      # one host read
        for s, h in zip(stores, has):
            if h:                             # a side with fold data (refreshed sides were reset to 0)
                self._pq_cv_store(s, s["nref"] == 0)

    def _pq_cv_store(self, s, first):
        h, nk = s["Ph"], s["Pk"]
        d = h.shape[-1]
        hmax = h.amax(-1)
        ok = first & (nk > 0).all(-1) & (hmax > 0).all(-1)
        Dn = h / hmax.clamp_min(1e-30).unsqueeze(-1)

        def J(x):                                                                               # x: n x S
            c = x.exp().unsqueeze(-1)
            tot = 0.0
            for fa, fb in ((0, 1), (1, 0)):          # metric from fold fa, scored on fold fb
                Da = Dn[:, fa].unsqueeze(1) + c
                T = (h[:, fb].unsqueeze(1) / Da).sum(-1)
                tot = tot + nk[:, fb].unsqueeze(-1) * (Da.log().sum(-1) + d * T.clamp_min(1e-30).log())
            return tot
        lo = torch.full_like(s["Pc"], math.log(self._pq_cnum))
        hi = (Dn.sum(-1).amax(-1) / torch.finfo(torch.float32).eps).log()
        c = self._pq_argmin(J, lo, hi).exp().clamp_min(self._pq_cnum)
        s["Pc"].copy_(torch.where(ok, c, s["Pc"]))

    def _pq_apply_ops(self, s, jt=None):
        """(c0 (n,), Dc^-1/2 (n,d), U' (n,d,k), 1/K' - 1 (n,k)) of the stored M_c0 = M0 + c0 I at the refresh D0:
        M_c0⁻¹ = Dc^-1/2 (I + U'(1/K' - 1)U'ᵀ) Dc^-1/2 (U' orthonormal by _lf_refit's construction)."""
        sel = (lambda t: t) if jt is None else (lambda t: t.index_select(0, jt))
        c0 = sel(s["Pc"])
        Dw = sel(s["Dw"])
        D0 = Dw / Dw.amax(-1, keepdim=True).clamp_min(1e-30)
        Up = (self._lf_esqrt(Dw, c0).unsqueeze(-1) * sel(self._U(s)).float()) @ sel(s["FT"])
        return c0, (D0 + c0.unsqueeze(-1)).rsqrt(), Up, sel(s["FK"]).reciprocal() - 1.0

    def _pq_observe_moments(self, s, X, later):
        """a1 = tr(M_c0⁻¹ XᵀX) = <X, Y1>, a2 = tr(M_c0⁻² XᵀX) = |Y1|², a3 = tr(M_c0⁻³ XᵀX) = <Y1, Y2>,
        Y1 = X M_c0⁻¹, Y2 = Y1 M_c0⁻¹ (two applications)."""
        c0, dis, Up, kap = self._pq_apply_ops(s)

        def app(Z):
            W = Z * dis.unsqueeze(1)
            W = W + ((W @ Up) * kap.unsqueeze(1)) @ Up.transpose(-2, -1)
            return W * dis.unsqueeze(1)
        Y1 = app(X)
        a = torch.stack([(X * Y1).sum((-2, -1)), Y1.square().sum((-2, -1)), (Y1 * app(Y1)).sum((-2, -1))], -1)
        lm = later.to(a.dtype)
        s["Pm"].add_(lm.unsqueeze(-1) * a)
        s["Pn"].add_(lm)

    @torch.no_grad()
    def _pq_select(self, s, js, step):
        """At a refresh of store members js, before the Nystrom refit: one Newton step in x = log c on the closing
        window's prequential J (pair sides refreshed at least once, with observations), then reset the window.
        J(c) = log det M_c + d log T(c), T(c) = tr(M_c⁻¹ H); at c0 the window sums give T = a1, T' = -a2,
        T'' = 2 a3 exactly; the log det derivatives are exact too: ld' = tr(M_c0⁻¹), ld'' = -|M_c0⁻¹|_F², from
        M_c0⁻¹ = Dc⁻¹ + W κ Wᵀ, W = Dc^-1/2 U'. With r1 = a2/a1, r2 = a3/a1:
            J_x = c (ld' - d r1),   J_xx = J_x + c² (ld'' + d (2 r2 - r1²)),
            x ← x - J_x/J_xx (J_xx > 0), else x - sign(J_x)·PQ_MAX_STEP (J non-convex in log c there),
        the step clipped to ±PQ_MAX_STEP. (Without a3, the one-node model 2 r2 ≈ 2 r1² under-estimates J_xx and is
        negative near the optimum whenever M_c's spectrum is spread, so it overshoots: a planted c* was left by a
        full decade.)"""
        if not self._pq_on:
            return
        jt = torch.tensor(js, device=s["K"].device)
        ok = (s["nref"].index_select(0, jt) > 0) & (s["Pn"].index_select(0, jt) > 0)
        tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        try:
            if bool(ok.any()):
                c0, dis, Up, kap = self._pq_apply_ops(s, jt)
                dinv = dis.square()                                                     # Dc⁻¹ (n, d)
                W = dis.unsqueeze(-1) * Up                                              # Dc^-1/2 U' (n, d, k)
                WDW = W.transpose(-2, -1) @ (dinv.unsqueeze(-1) * W)                   # Wᵀ Dc⁻¹ W
                WW = W.transpose(-2, -1) @ W
                l1 = dinv.sum(-1) + (kap * WW.diagonal(dim1=-2, dim2=-1)).sum(-1)
                KW = kap.unsqueeze(-1) * WW
                l2 = -(dinv.square().sum(-1) + 2.0 * (kap * WDW.diagonal(dim1=-2, dim2=-1)).sum(-1)
                       + (KW * KW.transpose(-2, -1)).sum((-2, -1)))
                a = s["Pm"].index_select(0, jt)
                r1 = a[:, 1] / a[:, 0].clamp_min(1e-30)                                 # -T'/T
                r2 = a[:, 2] / a[:, 0].clamp_min(1e-30)                                 # T''/(2T)
                d = dinv.shape[-1]
                Jx = c0 * (l1 - d * r1)
                Jxx = Jx + c0 * c0 * (l2 + d * (2.0 * r2 - r1 * r1))
                mx = self.PQ_MAX_STEP
                dx = torch.where(Jxx > 0, -Jx / Jxx.clamp_min(1e-30), -torch.sign(Jx) * mx).clamp(-mx, mx)
                cn = (c0 * dx.exp()).clamp_min(self._pq_cnum)
                cn = torch.where(ok & torch.isfinite(cn), cn, c0)
                s["Pc"].index_copy_(0, jt, cn)
                self._pq_last[(id(s), step)] = (c0, cn)
                if self._pq_marker:      # proof the branch ran: one line at the first prequential selection
                    self._pq_marker = False
                    print(f"[lowrank_floor_ref=prequential] refresh@{step} d={d} c0={c0[0].item():.3e} "
                          f"-> c={cn[0].item():.3e} (J_x={Jx[0].item():.3e} J_xx={Jxx[0].item():.3e}, "
                          f"window steps={int(s['Pn'][js[0]].item())})", flush=True)
        finally:
            torch.set_float32_matmul_precision(tf32[1])
            torch.backends.cuda.matmul.allow_tf32 = tf32[0]
        for name in ("Pm", "Pn", "Ph", "Pk"):
            s[name].index_fill_(0, jt, 0.0)

    @torch.no_grad()
    def applied_dside_factors(self, i, side):
        """(D, U, K) on CPU, fp32: the step applies D^1/2 (I + U(K - I)Uᵀ) D^1/2 on pair i's `side`
        (U: d x k, None without a rank-k part). The scoring hook for offline checks
        (scripts/diag/metric_vs_truth.used_state)."""
        if self._core_mat:
            raise NotImplementedError("applied_dside_factors returns a diagonal K; lowrank_refresh_core='ns' has a "
                                      "k x k core (use realized_dside_metric)")
        S = self.pair_state[i]
        Q, P = S["Q"].float(), S["P"].float()
        x, other = (Q, P) if side == "A" else (P, Q)
        for idxs, _ in self._lr_groups.items():
            if i in idxs:
                j = list(idxs).index(i)
                D = self._rdinv_side(list(idxs), side, x.unsqueeze(0),
                                     partner_trace=other.sum(-1, keepdim=True).unsqueeze(0))[0]
                g = self._lowrank_group(list(idxs))
                self._lr_cache = {}
                if g is None:
                    break
                U = g[side][0][j]
                K = (self._store(list(idxs), side)["FK" if self._lf_on else "K"][j])
                return D.square().reciprocal().cpu(), U.float().cpu(), K.float().cpu()
        D = self._rdinv(x, partner_trace=other.sum(-1, keepdim=True))
        return D.square().reciprocal().cpu(), None, None

    # ── r-side whitening of the one-sided direction (cw_rside_whiten) ─────────────────────────────────
    # "msign" (default): the step's direction core is msign(Z), Z = M S the d-side-whitened momentum (A: r x d_in,
    # S S^T = R^-1 the diag + rank-k metric's inverse; B mirrored), so W = msign(Z) S^T = (M R^-1 M^T)^-1/2 M R^-1,
    # whitened on the r side by the INSTANTANEOUS Gram of the momentum.
    # "expected_gram": the EXPECTED r x r Gram replaces it,
    #     A:  W_A = L_A^-1/2 Z_A S_A^T = L_A^-1/2 M_A R_A^-1,   L_A = (1/d_in)  E[Z_g Z_g^T] + c_A I,  Z_g = G_A S_A,
    #     B:  W_B = S_B Z_B L_B^-1/2   = R_B^-1 M_B L_B^-1/2,   L_B = (1/d_out) E[Z_g^T Z_g] + c_B I,  Z_g = S_B^T G_B,
    # G the raw factor gradient whitened by the step's own d-side operators, E an EMA at curvature_beta that
    # includes this step's gradient (as the momentum does). The merged Frobenius rule then sets the magnitude
    # exactly as for msign (it normalizes each factor's direction). The EMA is kept as two interleaved folds
    # (odd / even steps, each at curvature_beta^2, weight-normalized), L = their mean; the ridge c = tau tr(L)/r is
    # chosen on the folds by the two-fold held-out Gaussian score of scripts/diag/rside_msign_vs_gram.ridge_select,
    #     J(tau) = sum_f [log det(L_f + c I) + r log(tr((L_f + c I)^-1 L_f') / r)],
    # over the grid RSW_TAUS, by Cholesky (no eigh), re-selected every RSW_SELECT_EVERY steps (and at the first
    # step with both folds filled). L^-1/2 is gram_ns_inv_sqrt (fp32, higham_iters steps), recomputed every step.
    # State per pair side (pair_state views into per-group stacks, serialized): rsG_<side> (2, r, r) the fold EMAs,
    # rsW_<side> (2,) their weights, rsT_<side> () the selected tau (NaN before the first selection: RSW_TAU0).
    RSW_TAUS = tuple(float(x) for x in torch.logspace(-6, 2, 49, dtype=torch.float64))
    RSW_TAU0 = 0.068      # step 1 only: the median selected tau at the B128 recipe's step 562 (results/rside_msign_vs_gram)
    RSW_SELECT_EVERY = 10

    def _rsw_init(self, cw_rside_whiten):
        if cw_rside_whiten not in {"msign", "expected_gram"}:
            raise ValueError(f"cw_rside_whiten must be 'msign' or 'expected_gram', got {cw_rside_whiten!r}")
        self.cw_rside_whiten = str(cw_rside_whiten)
        self._rsw_on = self.cw_rside_whiten == "expected_gram"
        if self._rsw_on and self.msign_precision != "fp32":
            raise ValueError("cw_rside_whiten='expected_gram' replaces the msign, so msign_precision would do nothing")
        self._rsw_have_tau = None
        if not self._rsw_on:
            return
        if not (self.precond == "one-sided" and self.cw_rside_switch_step is None and not self._rside_decoupled
                and self.cw_merged_fro and not self.cw_merged_keep_split and self.msign == "full"
                and self.head_split_msign == "off" and not self._hb_on and self.lowrank_innovation == "off"
                and not self.flat_outer):
            raise ValueError("cw_rside_whiten='expected_gram' requires precond='one-sided' (no r-side switch or "
                             "decoupling), cw_merged_fro (not keep_split), msign='full', head_split_msign='off', "
                             "head_block_base='off', lowrank_innovation='off'")
        self._rsw_marker = True
        self._rsw_store = {}
        for idxs in self._lr_groups:
            n, r = len(idxs), self.pairs[idxs[0]][0].shape[0]
            dev = self.pairs[idxs[0]][0].device
            st = {}
            for side in ("A", "B"):
                s = {"G": torch.zeros((n, 2, r, r), dtype=torch.float32, device=dev),
                     "W": torch.zeros((n, 2), dtype=torch.float32, device=dev),
                     "T": torch.full((n,), float("nan"), dtype=torch.float32, device=dev)}
                for j, i in enumerate(idxs):
                    for name in ("G", "W", "T"):
                        self.pair_state[i][f"rs{name}_{side}"] = s[name][j]
                st[side] = s
            self._rsw_store[idxs] = st

    def _rsw_after_load(self):
        """rs*_<side> state restored into a cw_rside_whiten='msign' run raises (it would be silently ignored)."""
        self._rsw_have_tau = None
        if self._rsw_on:
            return
        found = sorted({k for st in self.pair_state.values() for k in st if k.startswith("rs") and k[2:3] in "GWT"
                        and k[3:5] in ("_A", "_B")})
        if found:
            raise ValueError(f"checkpoint carries cw_rside_whiten='expected_gram' state ({', '.join(found[:4])}...) "
                             "but this run has cw_rside_whiten='msign'")

    @staticmethod
    def _rsw_fp32():
        prev = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        return prev

    @staticmethod
    def _rsw_restore(prev):
        torch.set_float32_matmul_precision(prev[1])
        torch.backends.cuda.matmul.allow_tf32 = prev[0]

    def _rsw_whiten_grads(self, idxs, gA, gB, Q_isqrt, P_isqrt):
        """Z_g = G_A S_A (n, r, d_in) and S_B^T G_B (n, d_out, r): the step's own d-side whitening of the gradient."""
        XA = gA * Q_isqrt.unsqueeze(1)
        XB = P_isqrt.unsqueeze(-1) * gB
        lr = self._lowrank_group(idxs)
        if lr is not None:
            XA = self._lowrank_isqrt(lr, "A", XA)
            XB = self._lowrank_isqrt(lr, "B", XB)
        return XA, XB

    @torch.no_grad()
    def _rsw_observe(self, idxs, ZA, ZB, fold):
        """Add this step's r x r Grams (1/d_in) Z_A Z_A^T and (1/d_out) Z_B^T Z_B to fold `fold` (EMA at beta^2)."""
        st = self._rsw_store[tuple(idxs)]
        b = self.curvature_beta ** 2
        for side, X in (("A", ZA @ ZA.transpose(-2, -1) / ZA.shape[-1]),
                        ("B", ZB.transpose(-2, -1) @ ZB / ZB.shape[-2])):
            s = st[side]
            s["G"][:, fold].mul_(b).add_(X, alpha=1.0 - b)
            s["W"][:, fold].mul_(b).add_(1.0 - b)

    @staticmethod
    def _rsw_folds(s):
        W = s["W"]
        Lf = s["G"] / W.clamp_min(1e-30).unsqueeze(-1).unsqueeze(-1)              # n x 2 x r x r
        have = (W > 0).to(Lf.dtype)
        L = (Lf * have.unsqueeze(-1).unsqueeze(-1)).sum(1) / have.sum(1).clamp_min(1.0).view(-1, 1, 1)
        return Lf, L

    @torch.no_grad()
    def _rsw_select(self, s):
        """tau on the grid RSW_TAUS minimizing the two-fold held-out score J (class comment); pairs without both
        folds keep their tau. Returns (tau (n,), at-grid-edge (n,) bool)."""
        Lf, _ = self._rsw_folds(s)
        n, r = Lf.shape[0], Lf.shape[-1]
        scale = (Lf[:, 0] + Lf[:, 1]).diagonal(dim1=-2, dim2=-1).sum(-1) / (2 * r)
        eye = torch.eye(r, dtype=Lf.dtype, device=Lf.device)
        Js = []
        for tau in self.RSW_TAUS:
            c = (tau * scale).view(-1, 1, 1)
            j = torch.zeros(n, dtype=Lf.dtype, device=Lf.device)
            bad = torch.zeros(n, dtype=torch.bool, device=Lf.device)
            for fa, fb in ((0, 1), (1, 0)):
                C, info = torch.linalg.cholesky_ex(Lf[:, fa] + c * eye)
                ld = 2.0 * C.diagonal(dim1=-2, dim2=-1).log().sum(-1)
                tr = torch.cholesky_solve(Lf[:, fb], C).diagonal(dim1=-2, dim2=-1).sum(-1)
                j = j + ld + r * torch.log(tr.clamp_min(1e-30) / r)
                bad = bad | (info != 0)
            Js.append(torch.where(bad | ~torch.isfinite(j), torch.full_like(j, float("inf")), j))
        k = torch.stack(Js, -1).argmin(-1)
        taus = torch.tensor(self.RSW_TAUS, dtype=Lf.dtype, device=Lf.device)
        ok = (s["W"] > 0).all(-1) & (scale > 0)
        s["T"].copy_(torch.where(ok, taus[k], s["T"]))
        return s["T"], ok & ((k == 0) | (k == len(self.RSW_TAUS) - 1))

    @torch.no_grad()
    def _rsw_apply(self, idxs, zA, zB):
        """(L_A^-1/2 Z_A, Z_B L_B^-1/2) from the stored folds and tau."""
        out = []
        for side in ("A", "B"):
            s = self._rsw_store[tuple(idxs)][side]
            _, L = self._rsw_folds(s)
            r = L.shape[-1]
            tau = torch.where(torch.isnan(s["T"]), torch.full_like(s["T"], self.RSW_TAU0), s["T"])
            c = (tau * L.diagonal(dim1=-2, dim2=-1).sum(-1) / r).clamp_min(1e-30)
            Ld = L + c.view(-1, 1, 1) * torch.eye(r, dtype=L.dtype, device=L.device)
            out.append(gram_ns_inv_sqrt(Ld, nsteps=self.higham_iters, eps=0.0))
        return out[0] @ zA, zB @ out[1]

    @torch.no_grad()
    def _rsw_core(self, idxs, zA, zB, gA, gB, Q_isqrt, P_isqrt):
        """The step's direction core under cw_rside_whiten='expected_gram' (replaces _polar_pair): observe this
        step's gradient (fold = step parity), re-select tau when due, return (L_A^-1/2 Z_A, Z_B L_B^-1/2)."""
        t = int(self.pair_state[idxs[0]]["step"])
        prev = self._rsw_fp32()
        try:
            ZA, ZB = self._rsw_whiten_grads(idxs, gA.float(), gB.float(), Q_isqrt, P_isqrt)
            self._rsw_observe(idxs, ZA, ZB, t % 2)
            if self._rsw_have_tau is None:       # one host read after construction / load
                self._rsw_have_tau = not any(bool(torch.isnan(s["T"]).any())
                                             for st in self._rsw_store.values() for s in st.values())
            if t >= 2 and (t % self.RSW_SELECT_EVERY == 0 or not self._rsw_have_tau):
                for side in ("A", "B"):
                    s = self._rsw_store[tuple(idxs)][side]
                    tau, edge = self._rsw_select(s)
                    if self._rsw_marker or t % 250 == 0:
                        print(f"[cw_rside_whiten=expected_gram] step={t} group={tuple(zA.shape[1:])} side={side} "
                              f"tau min/med/max={tau.min().item():.2e}/{tau.median().item():.2e}/"
                              f"{tau.max().item():.2e} edge={int(edge.sum().item())}/{tau.numel()}", flush=True)
                if tuple(idxs) == list(self._rsw_store)[-1]:       # the step's last shape group
                    self._rsw_have_tau = True
                    self._rsw_marker = False
            return self._rsw_apply(idxs, zA.float(), zB.float())
        finally:
            self._rsw_restore(prev)

    @torch.no_grad()
    def _warm_linalg(self):
        """Run the Nystrom refresh's kernels once per (device, batch, d, l) store shape, on fixed
        synthetic inputs (an SPD Toeplitz matrix and ones; no RNG, no optimizer state read or
        written), so the first refresh of a process does not also pay one-time kernel/library
        loading (cuSOLVER syevd/potrf, cuBLAS trsm, and the sort/gather/index kernels only the
        refresh uses). The outputs are discarded and later calls are unaffected: the kernels
        are deterministic in their inputs. CPU stores are skipped."""
        done = set()
        for s in self._lr_store.values():
            dev = s["Ny"].device
            n, d, ell = s["Ny"].shape
            k = s["K"].shape[1]
            if dev.type != "cuda" or (dev, n, d, ell) in done:
                continue
            done.add((dev, n, d, ell))
            i = torch.arange(ell, device=dev, dtype=torch.float32)
            M = 0.5 ** (i.view(-1, 1) - i.view(1, -1)).abs() + torch.eye(ell, device=dev)   # SPD Toeplitz
            Mb = M.expand(n, ell, ell).contiguous()
            C, info = torch.linalg.cholesky_ex(0.5 * (Mb + Mb.transpose(-2, -1)))
            bool((info != 0).any())
            L = torch.linalg.cholesky(Mb)
            Y1 = torch.ones((1, d, ell), device=dev)                   # one pair at full d
            Yb = torch.ones((n, min(d, 64), ell), device=dev)          # the batch at small d
            for Ci, Y in ((C[:1], Y1), (C, Yb), (L[:1], Y1), (L, Yb)):
                torch.linalg.solve_triangular(Ci, Y.transpose(-2, -1), upper=False)
                torch.linalg.solve_triangular(Ci.transpose(-2, -1), Y, upper=True, left=False)
            Mb.index_select(0, torch.arange(n, device=dev))
            if self._core_mat:      # lowrank_refresh_core="ns" runs no eigh
                continue
            lam, V = torch.linalg.eigh(Mb)
            lam = lam.clamp_min(1e-8)
            sel = torch.argsort(lam - 1 - lam.log(), dim=-1, descending=True)[:, :k]
            torch.gather(lam, 1, sel)
            torch.gather(V, 2, sel.unsqueeze(1).expand(-1, V.shape[1], -1))
        if done:
            torch.cuda.synchronize()

    # ── head-block base (head_block_base="on") ─────────────────────────────────
    # On the head-structured d sides (q/k/v_proj B: d_out = heads x h; o_proj A: d_in = 32 x h)
    # the diagonal base D of Q̂ = D^1/2 R̂ D^1/2 is replaced by the head-block-diagonal
    #     H̃ = blockdiag_b(H_b / x_max + δ I),   H_b = EMA of the h x h diagonal blocks of the SAME
    # one-sided statistic Zᵀ Z the diagonal Q / P estimates (Z = g_A / √r, g_Bᵀ / √r; diag(H_b) := the
    # diagonal's entries, so diag(H̃) = D), and the rank-k Nyström part lives in H-whitened coordinates:
    #     metric = H̃^1/2 (I + U (K - I) Uᵀ) H̃^1/2,
    #     z = m̂ H̃^-1/2 R̂^-1/2 (A; B mirrored on the left),  W = msign(z) R̂^-1/2 H̃^-1/2,
    # the sketch observes Z Hw^-1/2 (Hw = the raw block base at the last refresh, the block analogue
    # of Dw) and a refresh re-bases by Hn^-1/2 Hw^1/2. H̃^-1/2 is a batched h x h eigh every step
    # (`head_block_damped_isqrt`). Every other side is unchanged. Requires precond="one-sided",
    # lowrank_rank > 0, lowrank_innovation="off", rdinv_variant="A"; eager step only.
    # State per head side (pair_state): hbH_<side> (nh, h, h) the block EMA, hbHw_<side> the raw
    # block base at the last refresh, hb_seeded (0 until seeded from Q/P and Dw at the first step,
    # so a run resumed from a head_block_base="off" checkpoint starts from the diagonal it had).
    def _hb_init(self, model, adapter_name, head_block_base):
        if head_block_base not in {"off", "on"}:
            raise ValueError(f"head_block_base must be 'off' or 'on', got {head_block_base!r}")
        self.head_block_base = str(head_block_base)
        self._hb_on = self.head_block_base == "on"
        self._hb_cur = {}
        self._hb_wcache = {}
        self._hb_marker_pending = self._hb_on
        self._hb_refresh_printed = None
        self._hb_all_seeded = False
        if not self._hb_on:
            return
        if not self.rr_est_identity:
            raise ValueError("head_block_base requires precond='one-sided'.")
        if self.lowrank_rank <= 0 or self.lowrank_innovation != "off":
            raise ValueError("head_block_base requires lowrank_rank > 0 and lowrank_innovation='off'.")
        if self.rdinv_variant != "A":
            raise ValueError("head_block_base supports rdinv_variant='A' only.")
        self._hb_layout = _head_block_layout(model, adapter_name, self.pairs)
        for i, ((A, B), lay) in enumerate(zip(self.pairs, self._hb_layout)):
            if not lay:
                continue
            if A.shape[0] > min(A.shape[1], B.shape[0]):
                raise ValueError("head_block_base: LoRA rank exceeds a head side's width (small-side path).")
            st = self.pair_state[i]
            for side, h in lay.items():
                d = A.shape[1] if side == "A" else B.shape[0]
                st[f"hbH_{side}"] = torch.zeros((d // h, h, h), dtype=torch.float32, device=A.device)
                st[f"hbHw_{side}"] = torch.zeros((d // h, h, h), dtype=torch.float32, device=A.device)
            st["hb_seeded"] = torch.zeros((), dtype=torch.float32, device=A.device)

    def enable_step_compile(self, *a, **kw):
        if self._rsw_on:
            raise ValueError("cw_rside_whiten='expected_gram' is eager-only: the compiled optimizer step is not "
                             "supported (run with STEP_COMPILE_MODE=off / no --step_compile).")
        if self._hb_on:
            raise ValueError("head_block_base is eager-only: the compiled optimizer step is not supported "
                             "(run with STEP_COMPILE_MODE=off / no --step_compile).")
        out = super().enable_step_compile(*a, **kw)
        return out

    def _hb_sel(self, idxs, side):
        return [j for j, i in enumerate(idxs) if self._hb_layout[i].get(side)]

    @staticmethod
    def _hb_right(x, M):
        """x (s, r, d) times blockdiag(M) on the right; M (s, nh, h, h) symmetric."""
        s_, r, d = x.shape
        nh, h = M.shape[1], M.shape[2]
        return torch.einsum("srnh,snhk->srnk", x.reshape(s_, r, nh, h), M).reshape(s_, r, d)

    @staticmethod
    def _hb_left(M, x):
        """blockdiag(M) times x (s, d, r) on the left."""
        s_, d, r = x.shape
        nh, h = M.shape[1], M.shape[2]
        return (M @ x.reshape(s_, nh, h, r)).reshape(s_, d, r)

    @torch.no_grad()
    def _hb_seed(self):
        """Seed unseeded pairs: H := diag(Q or P) blockwise, Hw := diag(Dw) blockwise (the
        diagonal metric and sketch coordinates the pair had), then mark seeded."""
        for idxs, gkey in self._lr_groups.items():
            for side, dkey in (("A", "Q"), ("B", "P")):
                s = self._lr_store[(gkey, side)]
                for j in self._hb_sel(idxs, side):
                    st = self.pair_state[idxs[j]]
                    if float(st["hb_seeded"]) > 0:
                        continue
                    nh, h = st[f"hbH_{side}"].shape[:2]
                    st[f"hbH_{side}"].copy_(torch.diag_embed(st[dkey].float().view(nh, h)))
                    st[f"hbHw_{side}"].copy_(torch.diag_embed(s["Dw"][j].float().view(nh, h)))
        for st in self.pair_state.values():
            if "hb_seeded" in st:
                st["hb_seeded"].fill_(1.0)
        self._hb_all_seeded = True

    def _hb_delta(self):
        return self.delta if self.rdinv_delta is None else self.rdinv_delta

    # H̃'s eigenbasis V (batched h x h eigh) is recomputed at steps t with (t - 1) % HB_EIG_EVERY == 0, on the
    # first step after construction, and whenever the held one is older than HB_EIG_EVERY (a checkpoint load);
    # in between V is held and the eigenvalues are the live Rayleigh quotients diag(Vᵀ H̃ V) (two batched
    # matmuls), so the scale tracks the EMA every step and h = 1 is exactly the diagonal base. Measured on an
    # RTX A6000, Llama-3.2-1B (q / o: 512 blocks each, k / v: 256, 64 x 64): one full eigh pass 0.95 s
    # (cusolver fp32; magma 0.34 s, CPU 0.31 s) against ~12 s per B128 step -- ~8% if every step, ~0.8% at 10.
    HB_EIG_EVERY = 10

    def _hb_prepare(self, idxs, Q, P):
        """H̃^-1/2 for this group's head sides from the (stale-by-one, like Q / P) block EMA."""
        t = int(self.pair_state[idxs[0]]["step"])
        for side, diag in (("A", Q), ("B", P)):
            sel = self._hb_sel(idxs, side)
            if not sel:
                self._hb_cur[(tuple(idxs), side)] = None
                continue
            held = self._hb_cur.get((tuple(idxs), side))
            fresh = (held is None or (t - 1) % self.HB_EIG_EVERY == 0
                     or not 0 <= t - held[3] < self.HB_EIG_EVERY)
            Hraw = torch.stack([self.pair_state[idxs[j]][f"hbH_{side}"] for j in sel])
            isq, lam, V = head_block_damped_isqrt(Hraw, diag[sel], self._hb_delta(),
                                                  V=None if fresh else held[2])
            self._hb_cur[(tuple(idxs), side)] = (sel, isq, V, t if fresh else held[3])
            if self._hb_marker_pending:
                self._hb_marker("step", idxs[sel[0]], side, lam[0], Hraw[0])

    def _hb_marker(self, where, i, side, lam, Hraw):
        """Proof the head-block branch ran: one pair's damped blocks' eigen-range and the
        off-diagonal share of the raw blocks' Frobenius energy (0 = still the diagonal)."""
        self._hb_marker_pending = False
        off = Hraw - torch.diag_embed(Hraw.diagonal(dim1=-2, dim2=-1))
        share = (off.square().sum() / Hraw.square().sum().clamp_min(1e-30)).item()
        print(f"[head_block_base] {where} step={int(self.pair_state[0]['step'])} pair={i} side={side} "
              f"blocks={Hraw.shape[0]} head_dim={Hraw.shape[1]} eig(H~) min={lam.min().item():.3e} "
              f"max={lam.max().item():.3e} block0 cond={(lam[0].max() / lam[0].min()).item():.3e} "
              f"offdiag_energy_share={share:.4f}", flush=True)

    def _hb_apply(self, idxs, side, x, out):
        """`out` (the diagonal path's x * D^-1/2) with the head pairs' entries replaced by
        x H̃^-1/2 (A: x r x d, right) / H̃^-1/2 x (B: x d x r, left)."""
        cur = self._hb_cur.get((tuple(idxs), side))
        if cur is None:
            return out
        sel, isq = cur[0], cur[1]
        out = out.clone()
        out[sel] = (self._hb_right(x[sel], isq) if side == "A" else self._hb_left(isq, x[sel])).to(out.dtype)
        return out

    def _hb_w_isqrt(self, idxs, side, sel):
        """Hw^-1/2 (the sketch's whitening) for the selected pairs, cached until hbHw changes."""
        ts = [self.pair_state[idxs[j]][f"hbHw_{side}"] for j in sel]
        tag = tuple((id(t), t._version) for t in ts)
        key = (tuple(idxs), side)
        held = self._hb_wcache.get(key)
        if held is not None and held[0] == tag:
            return held[1]
        Hw = torch.stack(ts)
        dg = Hw.diagonal(dim1=-2, dim2=-1).flatten(1)
        floor = dg.amax(-1, keepdim=True) * 1e-12 + 1e-30
        out = head_block_raw_pow(Hw, dg, floor, -0.5)
        self._hb_wcache[key] = (tag, out)
        return out

    @torch.no_grad()
    def _hb_observe_side(self, idxs, side, Z, Zw, cb):
        """EMA of the h x h diagonal blocks of ZᵀZ (Z: n x r x d) on the head pairs, and the
        sketch input Zw with those pairs whitened by Hw^-1/2 instead of Dw^-1/2."""
        sel = self._hb_sel(idxs, side)
        if not sel:
            return Zw
        h = self._hb_layout[idxs[sel[0]]][side]
        Zs = Z[sel]
        n_, r, d = Zs.shape
        Zh = Zs.reshape(n_, r, d // h, h)
        blk = torch.einsum("srnh,srnk->snhk", Zh, Zh)
        for t, j in enumerate(sel):
            self.pair_state[idxs[j]][f"hbH_{side}"].mul_(cb).add_(blk[t], alpha=1.0 - cb)
        Zw = Zw.clone()
        Zw[sel] = self._hb_right(Zs, self._hb_w_isqrt(idxs, side, sel))
        return Zw

    @torch.no_grad()
    def realized_dside_metric(self, i, side):
        """Dense d x d metric pair i's next step applies on `side` (fp64, CPU):
        B̃^1/2 (I + U (K - I) Uᵀ) B̃^1/2 with B̃ = H̃ (head-block base) or diag(D). For analysis."""
        S = self.pair_state[i]
        Q, P = S["Q"].float(), S["P"].float()
        x, other = (Q, P) if side == "A" else (P, Q)
        D = self._rdinv(x, partner_trace=other.sum(-1, keepdim=True)).square().reciprocal()
        R = torch.eye(D.shape[0], dtype=torch.float64)
        for idxs, _ in self._lr_groups.items():
            if i in idxs and self._lf_on:     # lowrank_floor_ref="lambda_max": the floored diagonal
                D = self._rdinv_side(list(idxs), side, x.unsqueeze(0),
                                     partner_trace=other.sum(-1, keepdim=True).unsqueeze(0))[0].square().reciprocal()
            if i in idxs:
                g = self._lowrank_group(list(idxs))
                if g is not None:
                    U, km1, _ = g[side]
                    j = list(idxs).index(i)
                    U = U[j].double().cpu()
                    if km1.dim() == 3:      # matrix core (lowrank_refresh_core="ns")
                        R = R + U @ km1[j].double().cpu() @ U.T
                    else:
                        R = R + (U * km1[j].double().cpu()) @ U.T
        self._lr_cache = {}
        if self._hb_on and self._hb_layout[i].get(side):
            hs, _, _ = head_block_damped_isqrt(S[f"hbH_{side}"].unsqueeze(0), x.unsqueeze(0), self._hb_delta(),
                                               power=0.5)
            Hs = torch.block_diag(*hs[0].double().cpu())
            return Hs @ R @ Hs
        sq = D.double().cpu().sqrt()
        return sq.unsqueeze(1) * R * sq.unsqueeze(0)

    @staticmethod
    def _probe_columns(i, side, step, d, p):
        """p unit-norm Gaussian columns, deterministic in (pair, side, refresh step)."""
        g = torch.Generator(device="cpu").manual_seed(1000 * i + (0 if side == "A" else 1) + 7919 * step)
        Gn = torch.randn(d, p, generator=g)
        return Gn / Gn.norm(dim=0, keepdim=True)

    # ── compact state: int8 U, regenerated G ───────────────────────────────────
    _QB = 64          # rows per int8 scale block

    @classmethod
    def _q8(cls, U):
        """U (n, d, k) fp32 -> (int8 (n, nb*64, k) zero-padded, fp32 scales (n, nb, k))."""
        n, d, k = U.shape
        nb = -(-d // cls._QB)
        V = torch.zeros((n, nb * cls._QB, k), dtype=U.dtype, device=U.device)
        V[:, :d] = U
        V = V.view(n, nb, cls._QB, k)
        sc = V.abs().amax(2).clamp_min(1e-30) / 127.0
        q = (V / sc.unsqueeze(2)).round_().clamp_(-127, 127).to(torch.int8)
        return q.view(n, nb * cls._QB, k), sc

    @classmethod
    def _dq8(cls, q, sc, d):
        n, dp, k = q.shape
        V = q.view(n, dp // cls._QB, cls._QB, k).float() * sc.unsqueeze(2)
        return V.view(n, dp, k)[:, :d]

    def _U(self, s):
        """This store's U (n, d, k) in fp32: the tensor itself, or (compact) its per-step
        dequantization, cached until the next write."""
        if not self._compact:
            return s["U"]
        if self._step_compiled is not None and torch.compiler.is_compiling():
            return self._dq8(s["Uq"], s["Us"], s["Ny"].shape[1])    # traced: no id()-keyed cache
        key = ("U", id(s))
        U = self._lr_cache.get(key)
        if U is None:
            U = self._cache_put(key, self._dq8(s["Uq"], s["Us"], s["Ny"].shape[1]))
        return U

    def _cache_put(self, key, val, keep=2):
        """Keep at most `keep` entries per kind (the current shape group's two sides), so
        the fp32 transients never exceed one group's worth -- caching every group's
        dequantized U / regenerated G for the whole step would give back the saving."""
        same = [k for k in self._lr_cache if k[0] == key[0]]
        for k in same[: max(0, len(same) - keep + 1)]:
            del self._lr_cache[k]
        self._lr_cache[key] = val
        return val

    def _set_U(self, s, js, U):
        self._cg_drop()            # a refresh / migration: the probe columns the step reads are rebuilt
        if self._compact:
            q, sc = self._q8(U)
            jt = torch.tensor(js, device=q.device)
            s["Uq"].index_copy_(0, jt, q); s["Us"].index_copy_(0, jt, sc)
            if "Uh" in s:     # cw_step_fuse "u16": the persistent fp16 copy follows the int8 U
                s["Uh"].index_copy_(0, jt, self._u16_of(s, jt))
            self._lr_cache.pop(("U", id(s)), None)
        else:
            for t, j in enumerate(js):
                s["U"][j].copy_(U[t])
            if "Uh" in s:     # cw_step_fuse "u16" with fp32 state: the fp16 copy follows U
                jt = torch.tensor(js, device=s["U"].device)
                s["Uh"].index_copy_(0, jt, self._u16_of(s, jt))
        self._fold_refresh_utu(s)

    def _gen_columns(self, i, side, gstep, d, p, dev):
        # Same seed formula as _probe_columns, kept as a separate method on purpose:
        # scripts/toy/lora_teacher_ce_batched.py and scripts/bench/refresh_split_entry.py patch
        # the two independently (pair re-indexing, timing), so neither may call the other.
        # _probe_draw_p (set only by a resume that shrinks the oversample, `adapt_checkpoint_tensor`): draw the
        # checkpoint's wider block and keep its first p columns, so the regenerated probe is the one the sliced
        # sketch Ny was formed with (columns are normalized one by one, so slicing commutes with the norm).
        pd = max(p, getattr(self, "_probe_draw_p", None) or p)
        g = torch.Generator(device=dev).manual_seed(1000 * i + (0 if side == "A" else 1) + 7919 * gstep)
        Gn = torch.randn(d, pd, generator=g, device=dev)
        if pd != p:
            Gn = Gn[:, :p]
        return Gn / Gn.norm(dim=0, keepdim=True)

    def _G(self, s, idxs, side):
        """Probe columns G (n, d, p): stored, or (compact) regenerated. A G restored from an
        fp32-state checkpoint (a plain lrG_<side> entry) is used until that pair's next refresh."""
        if not self._compact:
            return s["G"]
        if self._step_compiled is not None and torch.compiler.is_compiling():
            return self._G_hold[s["_ckey"]]                          # built eagerly by _compile_prefill
        # Held between steps, as the compiled step's `_G_hold` is (fp32, d x p per pair side):
        # regenerating every step cost one generator + randn + norm per pair (~900 launches)
        # and a host sync on `gstep`. G changes only where `gstep` is written (a refresh, a
        # checkpoint load), which bumps its version counter, or a legacy lrG_ entry appears
        # or is consumed; either changes the tag below and the columns are regenerated.
        hold = self.__dict__.setdefault("_G_eager", {})
        tag = (s["gstep"]._version, tuple(id(self.pair_state[i].get(f"lrG_{side}")) for i in idxs))
        held = hold.get(id(s))
        G = held[1] if held is not None and held[0] == tag else None
        if G is None:
            d, ell = s["Ny"].shape[1], s["Ny"].shape[2]
            p = ell - s["K"].shape[1]
            dev = s["Ny"].device
            steps = s["gstep"].tolist()
            cols = []
            for j, i in enumerate(idxs):
                legacy = self.pair_state[i].get(f"lrG_{side}")
                cols.append(legacy.to(dev) if legacy is not None
                            else self._gen_columns(i, side, steps[j], d, p, dev))
            G = torch.stack(cols)
            hold[id(s)] = (tag, G)
        return G

    def _compile_reset(self):
        self._G_hold = {}
        for (gkey, side), s in self._lr_store.items():
            s["_ckey"] = (gkey, side)        # a traceable store key (the eager caches key on id(s))

    def _compile_prefill(self):
        """Compiled step only: the compact probe columns G come from per-pair
        torch.Generators and a host read of `gstep`, neither of which a trace can
        hold. Build them eagerly here into `_G_hold`, which the traced `_G` reads. They are kept between steps because G
        changes only at a refresh, which drops the held copy (`_refresh_members`)."""
        super()._compile_prefill()
        if self.lowrank_rank == 0 or not self._compact:
            return
        for idxs, gkey in self._lr_groups.items():
            for side in ("A", "B"):
                if (gkey, side) not in self._G_hold:
                    self._G_hold[(gkey, side)] = self._G(self._lr_store[(gkey, side)], list(idxs), side)

    def _migrate_to_compact(self):
        """A checkpoint written with fp32 state restores lrU_<side> as plain entries (there is
        no live view for them in compact mode): quantize them into the store once."""
        if not self._compact:
            return
        for idxs, gkey in self._lr_groups.items():
            for side in ("A", "B"):
                s = self._lr_store[(gkey, side)]
                js = [j for j, i in enumerate(idxs) if f"lrU_{side}" in self.pair_state[i]]
                if js:
                    U = torch.stack([self.pair_state[idxs[j]].pop(f"lrU_{side}").to(s["Ny"].device).float()
                                     for j in js])
                    self._set_U(s, js, U)

    def _store(self, idxs, side):
        key = self._lr_groups.get(tuple(idxs))
        if key is None:
            raise RuntimeError("shape group does not match the one the low-rank state was built for")
        return self._lr_store[(key, side)]

    def _probe(self, st, side, U, G):
        """Om = [U | G], or the probe restored from a checkpoint written before G was
        stored separately (kept until that pair's next refresh)."""
        legacy = st.get(f"lrOm_{side}")
        return legacy if legacy is not None else torch.cat([U, G], -1)

    # ── metric application ─────────────────────────────────────────────────────
    def _lowrank_group(self, idxs):
        if self.lowrank_rank == 0:
            return None
        # The step reads this up to three times per group (Gram, whiten, unwhiten); form it
        # once per step (`_lr_cache` is cleared at both ends of step(), and K changes only in
        # the refresh, which runs after the update).
        traced = self._step_compiled is not None and torch.compiler.is_compiling()
        key = ("grp", tuple(idxs))
        out = None if traced else self._lr_cache.get(key)
        if out is not None:
            return out
        out = {}
        for side in ("A", "B"):
            s = self._store(idxs, side)
            if self._lf_on:     # lowrank_floor_ref="lambda_max": U' = E^1/2 U T, K' (see the class docstring)
                U = (self._lf_esqrt(s["Dw"], self._lf_c(s)).unsqueeze(-1) * self._U(s)) @ s["FT"]
                lam = s["FK"]
            elif self._core_mat:   # lowrank_refresh_core="ns": k x k cores Kc - I, Kh - I
                eye = torch.eye(s["Kc"].shape[-1], dtype=s["Kc"].dtype, device=s["Kc"].device)
                out[side] = (self._U(s), s["Kc"] - eye, s["Kh"] - eye)
                if self._fold_on:     # R̂^-1 core 2C + C UᵀU C, C = Kh - I (symmetric)
                    out[side + "_sq"] = s["Fsq"] if self._fcore_on else self._fold_core(s)
                self._lowp_U(out, side, out[side][0], s)
                continue
            else:
                U, lam = self._U(s), s["K"]
            out[side] = (U, lam - 1.0, self._dside_kpow(lam) - 1.0)
            if self._fold_on:         # R̂^-1 core 2 diag(c) + diag(c) UᵀU diag(c), c = K^-p/2 - 1
                out[side + "_sq"] = s["Fsq"] if self._fcore_on else self._fold_core(s)
            self._lowp_U(out, side, U, s)
        if not traced:      # keep=1: only the current group's (its U is a per-group fp32 transient)
            self._cache_put(key, out, keep=1)
        return out

    def _lowp_U(self, out, side, U, st=None):
        if st is not None and "Uh" in st and not self._lf_on:   # cw_step_fuse "u16": the persistent fp16 U
            out[side + "_h16"] = st["Uh"]
        elif "fold_fp16" in self._lowp_parts:      # fp16 U for the fold (`_lowrank_zy_h`) and sketch_fp16c
            out[side + "_h16"] = U.half()
        if "apply_fp16" in self._lowp_parts:     # low-precision copy of U for `_lowrank_isqrt` / `_lowrank_isq2`
            out[side + "_lp"] = U.to(torch.float16)
        elif "apply" in self._lowp_parts:
            out[side + "_lp"] = U.to(torch.bfloat16)

    # ── net d-side power of the direction (lowrank_dside_power) ─────────────────
    # Today (p = 1), A side in row form: S = D^-1/2 X, X = I + U(K^-1/2 - I)Uᵀ = R̂^-1/2 (Uᵀ U = I),
    #     z = M S,  W = msign(z) Sᵀ,  S Sᵀ = D^-1/2 R̂^-1 D^-1/2 = Q̂^-1,
    # so the step is (M Q̂^-1 Mᵀ)^-1/2 M Q̂^-1: net d-side power 1. With p = 1/2 (DiMuon's split, half the power on each
    # side of msign): S½ = D^-1/4 X½, X½ = I + U(K^-1/4 - I)Uᵀ = R̂^-1/4,
    #     S½ S½ᵀ = D^-1/4 R̂^-1/2 D^-1/4 = N^-1,   N = D^1/4 R̂^1/2 D^1/4,
    # and the step is (M N^-1 Mᵀ)^-1/2 M N^-1. N is the metric Q̂ = D^1/2 R̂ D^1/2 with each factor at power 1/2, in the
    # same factored form: N = Q̂^1/2 exactly when D commutes with UUᵀ (e.g. D constant on span U), det N = det Q̂^1/2
    # always, and in general N ≠ Q̂^1/2. msign(M S½ O)(S½ O)ᵀ = msign(M S½) S½ᵀ (O orthogonal) makes the step a function of N alone. D keeps
    # the deployed floor under the power: D^-1/4 = (q/q_max + δ)^-1/4. B mirrors on the left. The merged magnitude rule
    # is applied to the resulting W_A, W_B unchanged. Nothing else reads the power: the estimator (q̂, p̂, sketch), the
    # r side and the realized metric Q̂ (realized_dside_metric / applied_dside_factors) are power-1 objects.
    def _dside_init(self, lowrank_dside_power):
        p = float(lowrank_dside_power)
        if p not in (1.0, 0.5):
            raise ValueError(f"lowrank_dside_power must be 1 or 0.5, got {lowrank_dside_power!r}")
        self.lowrank_dside_power = p
        if p == 1.0:
            return
        bad = [why for cond, why in (
            (self.lowrank_rank <= 0, "lowrank_rank > 0"),
            (self.lowrank_floor_ref != "diag_max", "lowrank_floor_ref='diag_max'"),
            (self.lowrank_innovation != "off", "lowrank_innovation='off'"),
            (self._hb_on, "head_block_base='off'"),
            (getattr(self, "_rsw_on", False), "cw_rside_whiten='msign'"),
            (self.cw_picard_iters != 1, "cw_picard_iters=1"),
            (self.flat_outer or not self.use_polar, "the full msign direction (use_polar, not flat_outer)"),
        ) if cond]
        if bad:
            raise ValueError("lowrank_dside_power=0.5 requires " + ", ".join(bad))
        self._dside_half = True

    def _dside_diag(self, Q_isqrt, P_isqrt):
        """D^-p/2 on each d side for the direction: D^-1/2 (p = 1, the same tensors) or D^-1/4 (p = 1/2)."""
        if not self._dside_half:
            return Q_isqrt, P_isqrt
        return Q_isqrt.sqrt(), P_isqrt.sqrt()

    def _dside_kpow(self, lam):
        """K^-p/2 for the rank-k factor X = I + U(K^-p/2 - I)Uᵀ that `_lowrank_isqrt` applies (p = lowrank_dside_power)."""
        if not self._dside_half:
            return lam.rsqrt()
        return lam.rsqrt().sqrt()

    @staticmethod
    def _lowrank_gram(lr, side, F, dmp):
        """Rank-k term of the r x r Gram: (F̃ U)(K - I)(F̃ U)ᵀ with F̃ = F D^1/2."""
        U, km1, _ = lr["A" if side == "A" else "B"]
        sq = dmp.sqrt()
        if side == "A":                     # F = A (r x d_in): Ã = A * sqrt(Q_dmp)
            FU = (F * sq.unsqueeze(1)) @ U                                   # n x r x k
            if km1.dim() == 3:                                               # matrix core (refresh_core="ns")
                return (FU @ km1) @ FU.transpose(-2, -1)
            return (FU * km1.unsqueeze(1)) @ FU.transpose(-2, -1)
        FU = U.transpose(-2, -1) @ (sq.unsqueeze(-1) * F)                      # n x k x r   (F = B, d_out x r)
        if km1.dim() == 3:
            return FU.transpose(-2, -1) @ (km1 @ FU)
        return FU.transpose(-2, -1) @ (km1.unsqueeze(-1) * FU)

    @staticmethod
    def _lowrank_isqrt(lr, side, z):
        """Apply R̂^-1/2 = I + U (K^-1/2 - I) Uᵀ: on the right for A (z: r x d),
        on the left for B (z: d x r).

        cw_lowp_gemms="apply" / "apply_fp16" (lr carries "<side>_lp", U in bf16 / fp16): both
        products take low-precision inputs (fp32 accumulation, low-precision output) and the
        correction is added to z in fp32. fp16 (TF32's 10-bit mantissa, 5-bit exponent) first
        scales each pair's z by 1 / max|z| so it cannot overflow; the scale is undone in fp32."""
        U, _, kmh = lr[side]
        if kmh.dim() == 3:                  # matrix core (refresh_core="ns"): I + U (Kh - I) Uᵀ
            if side == "A":
                return z + ((z @ U) @ kmh) @ U.transpose(-2, -1)
            return z + U @ (kmh @ (U.transpose(-2, -1) @ z))
        Ul = lr.get(side + "_lp")
        if Ul is not None:
            lp = Ul.dtype
            sc = (z.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30) if lp == torch.float16 else None)
            zs = z if sc is None else z / sc
            if side == "A":
                c = ((zs.to(lp) @ Ul).float() * kmh.unsqueeze(1)).to(lp)
                corr = (c @ Ul.transpose(-2, -1)).float()
            else:
                c = (kmh.unsqueeze(-1) * (Ul.transpose(-2, -1) @ zs.to(lp)).float()).to(lp)
                corr = (Ul @ c).float()
            return z + (corr if sc is None else corr * sc)
        if side == "A":
            return z + ((z @ U) * kmh.unsqueeze(1)) @ U.transpose(-2, -1)
        return z + U @ (kmh.unsqueeze(-1) * (U.transpose(-2, -1) @ z))

    # ── estimator ──────────────────────────────────────────────────────────────
    @torch.no_grad()
    def _lowrank_observe(self, idxs, gA, PAinv, gB, QBinv, cb, lr=None, want_sq=False):
        """Fold this step's gradients into the Nystrom sketch. want_sq (sketch_fused path only): return
        ((gA * gA).sum(1), (gB * gB).sum(2)) formed by the sketch's projection kernel; None otherwise."""
        if self._stream is not None:
            for j, i in enumerate(idxs):
                if self._stream_pairs is None or i in self._stream_pairs:
                    self._stream[i] = {"gA": gA[j].detach().cpu().clone(), "CBinv": PAinv[j].float().cpu().clone(),
                                       "gB": gB[j].detach().cpu().clone(), "CAinv": QBinv[j].float().cpu().clone()}
        if self.lowrank_rank == 0:
            return
        if not self._sk_on:     # lowrank_sketch_stride: no sketch update this step (the caller forms the Q / P sums)
            return
        if self.lowrank_sketch_stride != 1:
            cb = cb ** self.lowrank_sketch_stride
        r = gA.shape[1]
        if ((getattr(self, "_sk_batched", False) or getattr(self, "_sk_fused", False))
                and not self._hb_on and not self._lf_on and lr is not None):
            Ks = None if self.rr_est_identity else (
                torch.linalg.cholesky(0.5 * (PAinv + PAinv.transpose(-2, -1))),
                torch.linalg.cholesky(0.5 * (QBinv + QBinv.transpose(-2, -1))))
            return self._sketch_stage_group(idxs, gA, gB, Ks, lr, cb, want_sq=want_sq)   # Z is never formed
        if self.rr_est_identity:
            # precond="one-sided": C_B⁻¹ = C_A⁻¹ = I exactly, so Z = g / √r. Skipping the
            # Cholesky and the identity matmul keeps it exact (a TF32 matmul by I would
            # round g).
            Zs = {"A": gA / r ** 0.5, "B": gB.transpose(-2, -1) / r ** 0.5}
        else:
            KA = torch.linalg.cholesky(0.5 * (PAinv + PAinv.transpose(-2, -1)))
            KB = torch.linalg.cholesky(0.5 * (QBinv + QBinv.transpose(-2, -1)))
            Zs = {"A": KA.transpose(-2, -1) @ gA / r ** 0.5,                  # n x r x d_in, ZᵀZ = gAᵀ C_B⁻¹ gA / r
                  "B": KB.transpose(-2, -1) @ gB.transpose(-2, -1) / r ** 0.5} # n x r x d_out
        for side, Z in Zs.items():
            s = self._store(idxs, side)
            Zw = Z * s["Dw"].rsqrt().unsqueeze(1)
            if self._hb_on:     # head-block base: block EMA + Hw^-1/2 sketch whitening on head sides
                Zw = self._hb_observe_side(idxs, side, Z, Zw, cb)
            # U: the group's raw U as `_lowrank_group` already formed it this step (the caller passes it in), so a
            # traced step dequantizes the compact int8 U once, not once per reader. Under lowrank_floor_ref=
            # "lambda_max" the group's U is the refit U' = E^1/2 U T, not the sketch's U: read the store then.
            U = lr[side][0] if (lr is not None and not self._lf_on) else self._U(s)
            G = self._G(s, idxs, side)
            legacy = [j for j, i in enumerate(idxs) if f"lrOm_{side}" in self.pair_state[i]]
            # compact: Ny is stored bf16; each update is formed in fp32 and rounded once
            # (offline, bf16 round-to-nearest matched fp32: scripts/diag/sketch_stride.py)
            Ny = s["Ny"].float() if self._compact else s["Ny"]
            if os.environ.get("LORA_ZW_STATS") == "1" and not torch.compiler.is_compiling():
                # range probe for the fp16 sketch / fp16 Ny design (diagnostic, eager only): one JSON line per side
                _a = Zw.abs(); _ny = Ny.abs()
                _c = self.SKETCH_FP16_PRESCALE
                print(json.dumps({"event": "zw_stats", "step": int(self.pair_state[idxs[0]]["step"]), "side": side,
                                  "d": int(Zw.shape[-1]), "zw_max": _a.max().item(),
                                  "zw_med": _a.flatten()[::97].median().item(),
                                  "zw_sub_frac_after_prescale": ((_a > 0) & (_a * _c < 6.1e-5)).float().mean().item(),
                                  "ny_max": _ny.max().item(), "ny_med": _ny.flatten()[::97].median().item()}),
                      flush=True)
            if legacy:        # checkpoint from before G was stored: the legacy probes, one batched product
                Om = torch.stack([self._probe(self.pair_state[i], side, U[j], G[j]) for j, i in enumerate(idxs)])
                Ny.mul_(cb).add_(Zw.transpose(-2, -1) @ (Zw @ Om), alpha=1.0 - cb)
            elif "sketch_fp16c" in self._lowp_parts:
                # fp16 operands with a per-pair power-of-two scale from LAST step's max|Zw| (`_fold_ascale`, as
                # fold_fp16: no max pass in the traced step, so the cast fuses into the kernel that forms Zw). A
                # constant scale does not work: max|Zw| is ~5e-4..5e-3 over the first 200 B1 steps (median ~1e-6)
                # but ~1-3 at the B128 step-562 checkpoint (LORA_ZW_STATS). Target max|Zw s| <= 2^-2 bounds the
                # bilinear increment Zlᵀ (Zl Ω) well inside fp16; the scale comes back exactly (1 / s²) in fp32.
                sc = self._fold_ascale(idxs, "sk" + side, Zw, self.SKETCH_FP16_TARGET_LOG2)
                Zl = (Zw * sc).half()
                Ul = (lr.get(side + "_h16", lr.get(side + "_lp")) if (lr is not None and not self._lf_on) else None)
                Ul = U.half() if (Ul is None or Ul.dtype != torch.float16) else Ul
                # inc stays fp16 (|inc| <= ~1.4e3 under the 2^-2 target): the GEMM writes half the bytes and the
                # EMA kernel upcasts on read; its rounding is averaged by the EMA (weight 1 - cb per step)
                inc = Zl.transpose(-2, -1) @ torch.cat([Zl @ Ul, Zl @ G.half()], -1)
                Ny.mul_(cb).add_(inc.float() / sc.square(), alpha=1.0 - cb)
            elif "sketch" in self._lowp_parts or "sketch_fp16" in self._lowp_parts:
                # cw_lowp_gemms="sketch" (bf16) / "sketch_fp16" (fp16, Zw scaled per pair by 1 / max|Zw|, so
                # every product is bounded by r sqrt(d) < 65504; the increment is quadratic in Zw, so the scale
                # comes back squared): low-precision inputs, fp32 accumulation, low-precision output.
                lp = torch.float16 if "sketch_fp16" in self._lowp_parts else torch.bfloat16
                sc = Zw.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-30) if lp == torch.float16 else None
                Zl = (Zw if sc is None else Zw / sc).to(lp)
                Ul = lr.get(side + "_lp") if (lr is not None and not self._lf_on) else None
                Ul = U.to(lp) if (Ul is None or Ul.dtype != lp) else Ul
                inc = (Zl.transpose(-2, -1) @ torch.cat([Zl @ Ul, Zl @ G.to(lp)], -1)).float()
                Ny.mul_(cb).add_(inc if sc is None else inc * sc.square(), alpha=1.0 - cb)
            else:             # Ny = R [U | G] = Zwᵀ [Zw U | Zw G]: the probe [U | G] (d x l) is never formed
                Ny.mul_(cb).add_(Zw.transpose(-2, -1) @ torch.cat([Zw @ U, Zw @ G], -1), alpha=1.0 - cb)
            if self._compact:
                s["Ny"].copy_(Ny)
            if self.lowrank_live_spectrum:     # only on pairs whose U has been estimated
                live = (s["nref"] > 0).to(s["K"].dtype).unsqueeze(-1)
                upd = cb * s["K"] + (1.0 - cb) * (Zw @ U).square().sum(1)
                s["K"].copy_(live * upd + (1.0 - live) * s["K"])

    # ── current-sample innovation ──────────────────────────────────────────────
    def _inv_sqrt_one_plus(self, Z, left):
        """Closure applying E^-1/2, E = I + ZᵀZ (Z: n x r x d, rows = sample directions),
        on the right of an r x d operand, or with E = I + Z Zᵀ (Z: n x d x r) on the
        left of a d x r operand, through the r x r Gram M = Z Zᵀ (resp. Zᵀ Z):
            E^-1/2 = I + Zᵀ Φ Z,   Φ = f(M),   f(λ) = ((1+λ)^-1/2 - 1)/λ = -1/(s(1+s)), s = √(1+λ),
        i.e. Φ = -(I + M + (I+M)^1/2)⁻¹. (I+M)^-1/2 is the step's Gram Newton-Schulz with
        its δ-relative damping (eigh was 80% of the step), then one Cholesky inverse."""
        M = Z.transpose(-2, -1) @ Z if left else Z @ Z.transpose(-2, -1)
        eye = torch.eye(M.shape[-1], dtype=M.dtype, device=M.device)
        IM = self._sym(M) + eye
        S = IM @ gram_ns_inv_sqrt(IM, nsteps=self.higham_iters, eps=self.delta, eps_relative=True)
        T = IM + 0.5 * (S + S.transpose(-2, -1))
        Phi = -torch.cholesky_inverse(torch.linalg.cholesky(0.5 * (T + T.transpose(-2, -1))))
        if left:
            return lambda z: z + Z @ (Phi @ (Z.transpose(-2, -1) @ z))
        return lambda z: z + ((z @ Z.transpose(-2, -1)) @ Phi) @ Z

    def _innovation(self, idxs, *, gA, gB, Aw, Bw, PA, QB, PAh, QBh, Q, P, Q_isqrt, P_isqrt, cb):
        if self.lowrank_innovation == "off":
            return None
        from .spectral import lambda_max_power_iter_psd_op_batched as _lmax_op
        r = gA.shape[1]
        # This step's samples, in the history whiteners (the same C_B^-1, C_A^-1 the EMA
        # update of Q, P uses): H_Q = X_Aᵀ X_A, H_P = X_Bᵀ X_B.
        XA = PAh @ gA / r ** 0.5                                        # n x r x d_in
        XB = (gB @ QBh).transpose(-2, -1) / r ** 0.5                    # n x r x d_out
        if self.lowrank_innovation == "previous":
            grp = [self.pair_state[i] for i in idxs]
            prev = [(st.get("innX_A"), st.get("innX_B")) for st in grp]
            for st, xa, xb in zip(grp, XA, XB):
                st["innX_A"] = xa.detach().clone(); st["innX_B"] = xb.detach().clone()
            if any(a is None for a, _ in prev):
                return None                                             # first step: history only
            XA = torch.stack([a for a, _ in prev]); XB = torch.stack([b for _, b in prev])
        lr = self._lowrank_group(idxs)
        out = {}
        for side, X, q, isq, F in (("A", XA, Q, Q_isqrt, Aw), ("B", XB, P, P_isqrt, Bw)):
            # History metric in the step's units: Q̂ = D^1/2 R̂ D^1/2, D = q/q_max + δ (the
            # relative-damped diagonal). The EMA's newest term in those units is γ0 XᵀX,
            # γ0 = (1-β)/(β q_max) (an overall factor β cancels from the direction).
            # PoLoRA normalizes its metric by λ_max and damps relative to it, so do the
            # same for the SUM O = Q̂ + γ0 XᵀX: μ = λ_max(O) >= max D >= 1, and use
            # O/μ + δ(1 - 1/μ) I, i.e. D' = D/μ + δ(1 - 1/μ), γ = γ0/μ (the δ top-up is
            # exact on the diagonal part; the rank-k part keeps R̂). Early in training the
            # history is ~0 (Q starts at 1e-12), γ0 is huge and O is essentially the
            # sample; damping relative to the history's scale then blew up C and E.
            D = isq.square().reciprocal()                              # n x d
            g0 = ((1.0 - cb) / (cb * q.amax(-1).clamp_min(1e-30))).view(-1, 1, 1)
            U = lr[side][0] if lr is not None else None
            km1 = lr[side][1] if lr is not None else None
            sq = D.sqrt().unsqueeze(-1)
            def O(V, X=X, sq=sq, U=U, km1=km1, g0=g0):                  # V: n x d x s
                W = sq * V
                if U is not None:
                    W = W + U @ (km1.unsqueeze(-1) * (U.transpose(-2, -1) @ W))
                return sq * W + g0 * (X.transpose(-2, -1) @ (X @ V))
            dR = 1.0 if U is None else 1.0 + (U.square() * km1.unsqueeze(-2)).sum(-1)
            mu = _lmax_op(O, D * dR + g0.view(-1, 1) * X.square().sum(-2)).clamp_min(1.0)
            Dn = D / mu.unsqueeze(-1) + self.delta * (1.0 - 1.0 / mu.unsqueeze(-1))
            gam = (g0 / mu.view(-1, 1, 1))
            Dm = Dn.rsqrt()
            if side == "A":
                # C_A = A Q̃ Aᵀ; Z = √γ X L0⁻ᵀ, L0 = D'^1/2 R̂^1/2
                XF = X @ F.transpose(-2, -1)                           # n x r x r
                C = (F * Dn.unsqueeze(1)) @ F.transpose(-2, -1) + gam * (XF.transpose(-2, -1) @ XF)
                if lr is not None:
                    C = C + self._lowrank_gram(lr, "A", F, Dn)
                Z = X * Dm.unsqueeze(1)
                if lr is not None:
                    Z = self._lowrank_isqrt(lr, "A", Z)
                E = self._inv_sqrt_one_plus(gam.sqrt() * Z, left=False)
                if lr is not None:
                    out["A_in"] = lambda z, E=E, Dm=Dm: E(self._lowrank_isqrt(lr, "A", z * Dm.unsqueeze(1)))
                    out["A_out"] = lambda z, E=E, Dm=Dm: self._lowrank_isqrt(lr, "A", E(z)) * Dm.unsqueeze(1)
                else:
                    out["A_in"] = lambda z, E=E, Dm=Dm: E(z * Dm.unsqueeze(1))
                    out["A_out"] = lambda z, E=E, Dm=Dm: E(z) * Dm.unsqueeze(1)
                CA = C
            else:
                # C_B = Bᵀ P̃ B; Z = √γ L0⁻¹ Xᵀ (d_out x r), applied on the left
                XF = X @ F                                              # n x r x r
                C = F.transpose(-2, -1) @ (Dn.unsqueeze(-1) * F) + gam * (XF.transpose(-2, -1) @ XF)
                if lr is not None:
                    C = C + self._lowrank_gram(lr, "B", F, Dn)
                Z = Dm.unsqueeze(-1) * X.transpose(-2, -1)
                if lr is not None:
                    Z = self._lowrank_isqrt(lr, "B", Z)
                E = self._inv_sqrt_one_plus(gam.sqrt() * Z, left=True)
                if lr is not None:
                    out["B_in"] = lambda z, E=E, Dm=Dm: E(self._lowrank_isqrt(lr, "B", Dm.unsqueeze(-1) * z))
                    out["B_out"] = lambda z, E=E, Dm=Dm: Dm.unsqueeze(-1) * self._lowrank_isqrt(lr, "B", E(z))
                else:
                    out["B_in"] = lambda z, E=E, Dm=Dm: E(Dm.unsqueeze(-1) * z)
                    out["B_out"] = lambda z, E=E, Dm=Dm: Dm.unsqueeze(-1) * E(z)
                CB = C
        PAh_n = gram_ns_inv_sqrt(self._sym(CB), nsteps=self.higham_iters, eps=self.delta,
                                 eps_relative=True)
        QBh_n = gram_ns_inv_sqrt(self._sym(CA), nsteps=self.higham_iters, eps=self.delta,
                                 eps_relative=True)
        out["whA"] = lambda x: PAh_n @ x
        out["whB"] = lambda x: x @ QBh_n
        return out

    def _due(self, i, step):
        """Whether pair i refreshes after this step (staggered phases)."""
        K, S = self.lowrank_refresh_every, self.lowrank_stagger
        if self.lowrank_refresh_warmup and 1 <= step < K and step & (step - 1) == 0:
            return True
        return (step - (i % S) * (K // S)) % K == 0

    @torch.no_grad()
    def _lowrank_refresh(self, step=None, force=False):
        """Re-estimate U, K on the due pairs, batched per (shape group, side)."""
        if os.environ.get("LORA_REFRESH_NOTF32") == "1":     # debug: the refresh's products in full fp32
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                return self._lowrank_refresh_impl(step, force)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
        return self._lowrank_refresh_impl(step, force)

    def _lowrank_refresh_impl(self, step=None, force=False):
        step = int(self.pair_state[0]["step"]) if step is None else int(step)
        if self.lowrank_rank == 0:
            return
        if getattr(self, "_sk_pending", 0) and (force or any(self._due(i, step) for i in range(len(self.pairs)))):
            self._sketch_flush_pending()        # the refresh reads Ny: fold the staged steps in first
        for idxs, gkey in self._lr_groups.items():
            for side, dkey in (("A", "Q"), ("B", "P")):
                s = self._lr_store[(gkey, side)]
                # A side whose sketch has seen nothing (e.g. B = 0 at a PEFT init, so
                # g_A = 0) keeps its previous U, K: there is nothing to estimate from.
                due = [j for j, i in enumerate(idxs) if force or self._due(i, step)]
                if not due:
                    continue
                # one device check (one host sync) per (group, side) for all due members
                dt = torch.tensor(due, device=s["Ny"].device)
                seen = ((torch.stack([self.pair_state[idxs[j]][dkey] for j in due]).abs().amax(-1) > 0)
                        & (s["Ny"].index_select(0, dt).abs().flatten(1).amax(-1) > 0))
                js = [j for j, ok in zip(due, seen.tolist()) if ok]
                if js:
                    if self._pq_on:     # lowrank_floor_ref="prequential": choose c on the closing window first
                        self._pq_select(s, js, step)
                    self._refresh_members(idxs, js, side, dkey, s, step)

    def _refresh_members(self, idxs, js, side, dkey, s, step):
        self._cg_drop()
        U_all, G_all = self._U(s), self._G(s, idxs, side)
        jt = torch.tensor(js, device=s["Ny"].device)
        d, k = U_all.shape[1], U_all.shape[2]
        ell = s["Ny"].shape[2]
        raw = torch.stack([self.pair_state[idxs[j]][dkey].float() for j in js])       # n x d
        Om = torch.stack([self._probe(self.pair_state[idxs[j]], side, U_all[j], G_all[j]) for j in js])
        Y = s["Ny"].index_select(0, jt).float()
        if self.lowrank_core_only and ell > k:
            Uk = Om[..., :k]
            proj = Uk @ torch.linalg.solve(Uk.transpose(-2, -1) @ Uk, Uk.transpose(-2, -1) @ Y[..., :k])
            est = (s["nref"].index_select(0, jt) > 0).view(-1, 1, 1)
            Y = torch.cat([torch.where(est, proj, Y[..., :k]), Y[..., k:]], -1)
        Dw = s["Dw"].index_select(0, jt)
        eye = torch.eye(ell, device=Y.device)
        # rank-l Nyström of R (coordinates whitened by Dw). Stability shift nu (Tropp et
        # al. 2017); in fp32 a large, ill-conditioned Y can make Omᵀ(Y + nu Om) indefinite
        # at the default shift (seen at lr 1e-1): raise nu tenfold for the failing batch
        # elements, a few times, before giving up.
        nu = 1e-6 * Y.flatten(1).norm(dim=1).view(-1, 1, 1)
        for _ in range(6):
            Yn = Y + nu * Om
            Bm = Om.transpose(-2, -1) @ Yn
            C, info = torch.linalg.cholesky_ex(0.5 * (Bm + Bm.transpose(-2, -1)))
            bad = info != 0
            if not bool(bad.any()):
                break
            nu = torch.where(bad.view(-1, 1, 1), nu * 10.0, nu)
        else:
            raise torch.linalg.LinAlgError("Nyström core not positive definite after shift retries")
        F = torch.linalg.solve_triangular(C, Yn.transpose(-2, -1), upper=False).transpose(-2, -1)
        # Nyström R_low = F Fᵀ - nu P_F (P_F = projector onto range F; Tropp et al.: eigenvalues
        # of FFᵀ minus the shift, clamped at 0), needed below only as an orthonormal basis Uf of
        # range(F) and the l x l matrix Mf = Ufᵀ R_low Uf: everything downstream (core, Kfull, its
        # eigenpairs, U, K) is invariant to the choice of basis of range(F).
        # Cholesky-QR (default): FᵀF = L Lᵀ, Uf = F L⁻ᵀ, Mf = Lᵀ L - nu I, no eigendecomposition.
        # In exact arithmetic every eigenvalue of FᵀF is >= nu (Nyström of R + nu I), so the
        # clamps of the eigh form bind only at rounding level. A batch whose FᵀF Cholesky fails
        # in fp32 falls back to the eigh form (thin SVD through the Gram: FᵀF = V S² Vᵀ, U = F V/S).
        FtF = F.transpose(-2, -1) @ F
        FtF = 0.5 * (FtF + FtF.transpose(-2, -1))
        Lf, finfo = (torch.linalg.cholesky_ex(FtF) if self.lowrank_refresh_basis == "cholqr"
                     else (None, None))
        if Lf is not None and not bool((finfo != 0).any()):
            Uf = torch.linalg.solve_triangular(Lf, F.transpose(-2, -1), upper=False).transpose(-2, -1)
            Mf, lamf = Lf.transpose(-2, -1) @ Lf - nu * eye, None
        elif self._core_mat:
            # lowrank_refresh_core="ns": no eigh on this fallback either. Shifted Cholesky-QR twice (the shift only
            # conditions the first pass; the second makes Uf orthonormal), then Mf = Ufᵀ F Fᵀ Uf - nu I directly.
            s0 = 1e-6 * FtF.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-30).view(-1, 1, 1)
            L1, _ = torch.linalg.cholesky_ex(FtF + s0 * eye)
            U1 = torch.linalg.solve_triangular(L1, F.transpose(-2, -1), upper=False).transpose(-2, -1)
            G2 = U1.transpose(-2, -1) @ U1
            L2, _ = torch.linalg.cholesky_ex(0.5 * (G2 + G2.transpose(-2, -1)))
            Uf = torch.linalg.solve_triangular(L2, U1.transpose(-2, -1), upper=False).transpose(-2, -1)
            T = Uf.transpose(-2, -1) @ F
            Mf, lamf = T @ T.transpose(-2, -1) - nu * eye, None
        else:
            ev, Vf = torch.linalg.eigh(FtF)
            Sf = ev.clamp_min(0).sqrt()
            Uf = (F @ Vf) / Sf.clamp_min(Sf.amax(-1, keepdim=True) * 1e-6 + 1e-30).unsqueeze(1)
            Mf, lamf = None, (ev - nu.view(-1, 1)).clamp_min(0)
        # re-base to the current raw diagonal: R in the new coordinates
        floor = raw.amax(-1, keepdim=True) * 1e-12 + 1e-30
        sc = (Dw / raw.clamp_min(floor)).sqrt()
        G = sc.unsqueeze(-1) * Uf
        hb_t = ([t for t, j in enumerate(js) if self._hb_layout[idxs[j]].get(side)] if self._hb_on else [])
        if hb_t:
            # head-block base: R in the new coordinates is Hn^-1/2 Hw^1/2 R_old Hw^1/2 Hn^-1/2
            # (Hn = the block EMA with its diagonal set to raw, the block analogue of re-basing
            # Dw -> raw), so the basis maps by Hn^-1/2 Hw^1/2; Hn becomes the new Hw.
            sts = [self.pair_state[idxs[js[t]]] for t in hb_t]
            Hw = torch.stack([st[f"hbHw_{side}"] for st in sts])
            Hn = torch.stack([st[f"hbH_{side}"] for st in sts]).clone()
            Hn.diagonal(dim1=-2, dim2=-1).copy_(raw[hb_t].view(Hn.shape[0], Hn.shape[1], -1))
            dgw = Hw.diagonal(dim1=-2, dim2=-1).flatten(1)
            Hw_h = head_block_raw_pow(Hw, dgw, dgw.amax(-1, keepdim=True) * 1e-12 + 1e-30, 0.5)
            Hn_ih = head_block_raw_pow(Hn, raw[hb_t], floor[hb_t], -0.5)
            Ufh = Uf[hb_t]
            G = G.clone()
            G[hb_t] = self._hb_left(Hn_ih, self._hb_left(Hw_h, Ufh))
            for t, st in zip(hb_t, sts):
                st[f"hbHw_{side}"].copy_(Hn[hb_t.index(t)])
            if self._hb_refresh_printed != step:      # one line per refresh step
                self._hb_refresh_printed = step
                _, lam, _ = head_block_damped_isqrt(Hn[:1], raw[hb_t[:1]], self._hb_delta())
                self._hb_marker(f"refresh@{step}", idxs[js[hb_t[0]]], side, lam[0], Hn[0])
        Gg = G.transpose(-2, -1) @ G
        Gg = 0.5 * (Gg + Gg.transpose(-2, -1)) + 1e-7 * Gg.diagonal(dim1=-2, dim2=-1).mean(-1).view(-1, 1, 1) * eye
        Rg = torch.linalg.cholesky(Gg).transpose(-2, -1)                           # G = Qg Rg
        Qg = torch.linalg.solve_triangular(Rg, G, upper=True, left=False)
        core = ((Rg @ Mf) if lamf is None else (Rg * lamf.unsqueeze(1))) @ Rg.transpose(-2, -1)  # R_low = Qg core Qgᵀ
        res = (1.0 - ((Qg @ core) * Qg).sum(-1)).clamp_min(0)                      # diag(R) = 1 now
        Kfull = core + Qg.transpose(-2, -1) @ (res.unsqueeze(-1) * Qg)
        if self._core_mat:     # lowrank_refresh_core="ns": no eigendecomposition
            # warm start: the previous U in the re-based coordinates (the map G = sc Uf applies to Uf)
            Uw = sc.unsqueeze(-1) * U_all.index_select(0, jt).float()
            U, Kc, Kh = self._ns_core(Qg, Kfull, Uw)
            dump_all = os.environ.get("LORA_NS_DUMP_ALL")       # debug: a directory; every refresh batch's inputs
            if dump_all or (os.environ.get("LORA_NS_DUMP")
                            and not bool(torch.isfinite(Kh).all() & torch.isfinite(U).all())):
                path = (os.path.join(dump_all, f"ns_{step}_{side}_{idxs[js[0]]}.pt") if dump_all
                        else os.environ["LORA_NS_DUMP"])     # debug: inputs of a non-finite "ns" core
                big = ({} if dump_all and os.environ.get("LORA_NS_DUMP_BIG") != "1"
                   else {"Qg": Qg.cpu(), "Uw": Uw.cpu(), "Y": Y.cpu(), "Om": Om.cpu(), "F": F.cpu()})
                torch.save({**big, "Kfull": Kfull.cpu(), "QtUw": (Qg.transpose(-2, -1) @ Uw).cpu(), "nu": nu.cpu(),
                            "Qg_Uw_finite": bool(torch.isfinite(Qg).all() & torch.isfinite(Uw).all()),
                            "idxs": [idxs[j] for j in js], "side": side, "step": step,
                            "finite": bool(torch.isfinite(Kh).all() & torch.isfinite(U).all())}, path)
            self._refresh_write_ns(idxs, js, jt, side, s, step, U, Kc, Kh, raw.clamp_min(floor), d, k, ell)
            return
        lam, V = torch.linalg.eigh(0.5 * (Kfull + Kfull.transpose(-2, -1)))
        lam = lam.clamp_min(1e-8)
        sel = torch.argsort(lam - 1 - lam.log(), dim=-1, descending=True)[:, :k]
        lam_k = torch.gather(lam, 1, sel)
        U = Qg @ torch.gather(V, 2, sel.unsqueeze(1).expand(-1, V.shape[1], -1))
        Dw_new = raw.clamp_min(floor)
        self._set_U(s, js, U)
        if self._compact:          # the probe must be built from the U the step will read
            # (the eager G hold `_G_eager` is invalidated by the gstep write below)
            if self._step_compiled is not None:
                self._G_hold.pop(s["_ckey"], None)
            U = self._U(s).index_select(0, jt)
        for t, j in enumerate(js):
            i = idxs[j]
            st = self.pair_state[i]
            st.pop(f"lrOm_{side}", None)          # a restored legacy probe is used up
            s["K"][j].copy_(lam_k[t])
            s["Dw"][j].copy_(Dw_new[t])
            s["nref"][j] += 1
            # re-seed: U plus fresh unit-norm Gaussian columns (Nyström needs only a
            # full-rank probe; its result depends on range(Om), not on its basis)
            if self._compact:
                st.pop(f"lrG_{side}", None)       # a restored fp32-state probe is used up
                s["gstep"][j] = step
                Gj = self._gen_columns(i, side, step, d, ell - k, U.device)
            else:
                s["G"][j].copy_(self._gen_columns(i, side, step, d, ell - k, U.device))   # on device: CPU randn
                #                                                     + copy cost ~260 ms per refresh
                Gj = s["G"][j]
            On = torch.cat([U[t], Gj], 1)
            s["Ny"][j].copy_(On + U[t] @ ((lam_k[t] - 1.0).unsqueeze(1) * (U[t].T @ On)))   # R̂ Om
        if self._lf_on:
            self._lf_refit(s, js)

    # lowrank_refresh_core="ns" (see _ns_core): inverse subspace iterations for the dropped (l - k)-subspace, the
    # shift c of H + cI, and the relative damping of the Gram-NS inverse square roots (the eigh core clamps at 1e-8).
    NS_SUBSPACE_ITERS = 24
    NS_SHIFT = 0.05
    NS_ISQRT_EPS = 1e-8

    @torch.no_grad()
    def _ns_core(self, Qg, Kfull, Uw):
        """Eigendecomposition-free rank-k core from the refresh's Rayleigh-Ritz matrix.

        Qg (n, d, l) orthonormal, Kfull (n, l, l) SPD: the refreshed metric on span(Qg) is
        R_l = I + Qg (Kfull - I) Qgᵀ. The "eigh" core keeps the k eigenpairs of Kfull with the largest KL mass
        f(λ) = λ - 1 - log λ. Here h(λ) = (λ^1/2 - λ^-1/2)^2 = λ - 2 + 1/λ orders the eigenvalues as f does on each
        side of λ = 1 (both are 0 at 1 and increase with |log λ|), and
            H = Kfull + Kfull^-1 - 2I = (Kfull^1/2 - Kfull^-1/2)^2,      Kfull^-1 = (Kfull^-1/2)^2  (Gram NS),
        the DROPPED (l - k)-subspace (smallest h) is found by inverse subspace iteration with a Cholesky factor of
        H + cI (c = NS_SHIFT; the iterated map (H + cI)^-1 is bounded by 1/c, so its Cholesky-QR stays conditioned):
            Z_w = orth(Qgᵀ Uw)  (Uw: the previous U re-based to the new coordinates -- the warm top-k guess),
            W_0 = orth((I - Z_w Z_wᵀ) G0),   W_{t+1} = orth((H + cI)^-1 W_t),   t < NS_SUBSPACE_ITERS,
            ((H + cI)^-1 = Lh^-ᵀ Lh^-1 from its Cholesky factor, formed once),
            Z = orth((I - W Wᵀ) Z_w)   (the kept k-subspace, orthonormal in l coordinates),
            U = Qg Z (d x k, Uᵀ U = I),   Kc = Zᵀ Kfull Z,   Kh = Kc^-1/2  (Gram NS),
        and the step applies R̂ = I + U (Kc - I) Uᵀ and R̂^-1/2 = I + U (Kh - I) Uᵀ (exact for Uᵀ U = I): the
        compression of R_l onto span(U). When span(Z) is the top-k invariant subspace of H this is the eigh core's
        operator exactly (Kc = Vᵀ diag(λ) V for an orthonormal basis V of that subspace); otherwise it differs by the
        directions near the selection boundary. G0 (l x (l - k)) is a fixed Gaussian. orth = Cholesky-QR.
        Returns U (n, d, k), Kc, Kh (n, k, k), fp32; TF32 off for these l x l, l x k products.

        Cost per (group, side): two Gram-NS inverse square roots (l x l, k x k), one l x l Cholesky and
        NS_SUBSPACE_ITERS (l x l) @ (l x (l - k)) products with a (l - k) Cholesky-QR each; host syncs: one per
        Cholesky PD check (see `pd`)."""
        tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.get_float32_matmul_precision())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        try:
            Kfull = self._sym(Kfull.float())
            n, ell = Kfull.shape[0], Kfull.shape[-1]
            k = Uw.shape[-1]
            dev, dt = Kfull.device, Kfull.dtype

            def orth(X):     # Cholesky-QR with a relative jitter
                G = X.transpose(-2, -1) @ X
                G = self._sym(G) + 1e-7 * G.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-30).view(-1, 1, 1) \
                    * torch.eye(G.shape[-1], dtype=dt, device=dev)
                L, _ = torch.linalg.cholesky_ex(G)
                return torch.linalg.solve_triangular(L, X.transpose(-2, -1), upper=False).transpose(-2, -1)
            def pd(M):       # (M + sI, chol): s = 0 unless M is not numerically PD (s raised x10 per failing member)
                eye_m = torch.eye(M.shape[-1], dtype=dt, device=dev)
                s0 = 1e-7 * M.diagonal(dim1=-2, dim2=-1).abs().mean(-1).clamp_min(1e-30).view(-1, 1, 1)
                sh = torch.zeros_like(s0)
                for _ in range(10):
                    L, info = torch.linalg.cholesky_ex(M + sh * eye_m)
                    bad = (info != 0).view(-1, 1, 1)
                    if not bool(bad.any()):           # one host sync per call; retries only on a failing batch
                        return M + sh * eye_m, L
                    sh = torch.where(bad, torch.maximum(sh * 10.0, s0), sh)
                raise torch.linalg.LinAlgError("lowrank_refresh_core='ns': matrix not PD after shift retries")
            # Kfull is PSD in exact arithmetic; in fp32 the Nystrom shift subtraction can leave it slightly
            # indefinite (the eigh core clamps those eigenvalues at 1e-8): shift the failing members just enough
            # for a Cholesky factor to exist.
            Kfull, _ = pd(Kfull)
            Zw = orth(Qg.transpose(-2, -1) @ Uw)
            p = ell - k
            if p > 0:
                Kih = gram_ns_inv_sqrt(Kfull, nsteps=self.higham_iters, eps=self.NS_ISQRT_EPS, eps_relative=True)
                H = self._sym(Kfull + Kih @ Kih)
                H.diagonal(dim1=-2, dim2=-1).add_(self.NS_SHIFT - 2.0)                         # H + cI
                _, Lh = pd(H)
                # (H + cI)^-1 = Lh^-ᵀ Lh^-1 formed once (eigenvalues in [1/(h_max + c), 1/c]; the wanted top end is
                # the accurate one), so each iteration is one l x l x (l - k) matmul and a Cholesky-QR, no solver call
                Li = torch.linalg.solve_triangular(Lh, torch.eye(ell, dtype=dt, device=dev).expand(n, ell, ell),
                                                   upper=False)
                Minv = self._sym(Li.transpose(-2, -1) @ Li)
                gen = torch.Generator(device="cpu").manual_seed(7919)
                G0 = torch.randn(ell, p, generator=gen).to(device=dev, dtype=dt).expand(n, ell, p)
                W = orth(G0 - Zw @ (Zw.transpose(-2, -1) @ G0))
                for _ in range(self.NS_SUBSPACE_ITERS):
                    W = orth(Minv @ W)
                Z = Zw - W @ (W.transpose(-2, -1) @ Zw)
                Z = orth(orth(Z))                                                               # CholQR2
            else:
                Z = Zw
            Kc = self._sym(Z.transpose(-2, -1) @ Kfull @ Z)
            Kh = self._sym(gram_ns_inv_sqrt(Kc, nsteps=self.higham_iters, eps=self.NS_ISQRT_EPS, eps_relative=True))
            U = Qg @ Z
        finally:
            torch.set_float32_matmul_precision(tf32[1])
            torch.backends.cuda.matmul.allow_tf32 = tf32[0]
        return U, Kc, Kh

    def _refresh_write_ns(self, idxs, js, jt, side, s, step, U, Kc, Kh, Dw_new, d, k, ell):
        """Write a "ns" refresh of members js: U, the cores, K = diag(Kc) (a record only; the step reads Kc, Kh),
        Dw, nref, and the re-seeded probe sketch Ny = R̂ [U | G] -- batched over the members (G per pair from its
        seed, as the "eigh" path)."""
        if not bool(torch.isfinite(Kh).all() & torch.isfinite(U).all()):    # one host sync per (group, side)
            raise torch.linalg.LinAlgError("lowrank_refresh_core='ns': non-finite core")
        self._set_U(s, js, U)
        if self._compact:          # the probe must be built from the U the step will read
            if self._step_compiled is not None:
                self._G_hold.pop(s["_ckey"], None)
            U = self._U(s).index_select(0, jt)
        s["Kc"].index_copy_(0, jt, Kc)
        s["Kh"].index_copy_(0, jt, Kh)
        s["K"].index_copy_(0, jt, Kc.diagonal(dim1=-2, dim2=-1).contiguous())
        s["Dw"].index_copy_(0, jt, Dw_new)
        s["nref"].index_add_(0, jt, torch.ones_like(jt, dtype=s["nref"].dtype))
        cols = []
        for t, j in enumerate(js):
            i = idxs[j]
            st = self.pair_state[i]
            st.pop(f"lrOm_{side}", None)
            if self._compact:
                st.pop(f"lrG_{side}", None)
                cols.append(self._gen_columns(i, side, step, d, ell - k, U.device))
            else:
                cols.append(self._gen_columns(i, side, step, d, ell - k, U.device))   # on device (not CPU randn)
        Gn = torch.stack(cols)
        if self._compact:
            s["gstep"].index_fill_(0, jt, step)
        else:
            s["G"].index_copy_(0, jt, Gn)
        On = torch.cat([U, Gn], -1)
        eye = torch.eye(k, dtype=Kc.dtype, device=Kc.device)
        Ny = On + U @ ((Kc - eye) @ (U.transpose(-2, -1) @ On))                                  # R̂ Om
        s["Ny"].index_copy_(0, jt, Ny.to(s["Ny"].dtype))

    def step(self, closure=None):
        self._lr_cache = {}
        self._migrate_to_compact()
        self._fcore_sync()      # cw_step_fuse "fcore": C2 after a refresh / migration / load (no-op otherwise)
        self._pq_fill()
        self._lf_sync()
        if self._hb_on and not self._hb_all_seeded:
            self._hb_seed()
        self._stream = {} if self.dump_stream_dir else None
        # lowrank_floor_ref="prequential": this step's sample into the window, read before the step body zeroes the
        # gradients; the window's metric state (U, K, Dw, U', K', c) is not touched by the body (no-op otherwise)
        self._pq_observe()
        s_ = self.lowrank_sketch_stride
        self._sk_on = s_ == 1 or (int(self.pair_state[0]["step"]) + 1) % s_ == 0    # the counter this step bumps to
        if getattr(self, "_sk_batched", False):
            self._sk_slot = self._sk_pending
        # LORA_SKETCH_GATE_LOG=1 (smoke diagnostic; syncs): one line per step with the gate and whether Ny moved
        gate_log = os.environ.get("LORA_SKETCH_GATE_LOG") == "1" and self.lowrank_rank > 0
        if gate_log:
            ny0 = [s["Ny"].float().clone() for s in self._lr_store.values()]
        loss = super().step(closure)
        if getattr(self, "_sk_batched", False) and self._sk_on:
            self._sk_pending += 1
            if self._sk_pending == self.SKETCH_BATCH_M:
                self._sketch_flush_pending()
        if gate_log:
            self._sketch_flush_pending()
            moved = any(not torch.equal(a, s["Ny"].float()) for a, s in zip(ny0, self._lr_store.values()))
            print(json.dumps({"event": "sketch_gate", "step": int(self.pair_state[0]["step"]),
                              "stride": self.lowrank_sketch_stride, "sk_on": bool(self._sk_on),
                              "ny_moved": bool(moved)}), flush=True)
        self._pq_select_cv()    # first-window sides: c for the NEXT step from the CV on the data so far
        if self._stream is not None:
            step = int(self.pair_state[0]["step"])
            os.makedirs(self.dump_stream_dir, exist_ok=True)
            torch.save({"step": step, "curvature_beta": self.curvature_beta, "delta": self.delta,
                        "pairs": self._stream}, os.path.join(self.dump_stream_dir, f"step_{step:06d}.pt"))
            self._stream = None
        self._lowrank_refresh()
        self._lr_cache = {}
        return loss


class AdamLinCoreLoRA(Optimizer):
    """Cross-check on core-space momentum.

    Same Sylvester-based solver as AdamLinLoRA, but EMA-Adam lives in the
    core/Sylvester-quotient space (the r×r rotation matrix K) instead of on
    the factor preconditioned gradients. Tests the hypothesis that core-space
    momentum is generally broken (independent of our coupled-polar solver),
    by comparing apples-to-apples against AdamLinLoRA which has the same
    base solver but factor-space Adam.

    Per step:
      1. Compute core covector M = -gA · A^T (r×r), the Sylvester RHS.
         By gradient compatibility this equals B^T · gB up to sign/scale.
      2. EMA-Adam on M: m_M, v_M (r×r).
      3. Solve Sylvester with M_hat (the EMA-Adam'd core covector) as RHS,
         giving K_hat.
      4. Lift to (dA, dB) using K_hat and raw factor gradients (the
         outside-rotation terms still use gA, gB).

    Eval below adam-lin-lora at matched lr → core-space momentum is degraded
    in this solver too → general failure mode (confirms variant 2 diagnosis).
    Eval at-or-above adam-lin-lora → core-space momentum is fine here, our
    coupled-polar solver has a specific issue.

    EMPIRICAL FINDING (do not ship): a 5-step smoke at OLMo-2-1B r=4 lr=1e-3
    diverges — eval jumps 2.58 → 12.67 at step 2, Cholesky fails at step 3.
    The /sqrt(v_M) normalization on a small r×r matrix degenerates to
    ≈ 3·sign(M) (homogeneous coordinate scales mean Adam's per-coord
    rescaling doesn't help, just inflates magnitude). This independently
    confirms variant 2's align_mom diagnosis: core-space Adam-style momentum
    is structurally broken because the core object lacks the heterogeneous
    coordinate scales Adam exists to normalize. Kept as documented evidence
    against core-space momentum; do not include in production sweeps.
    """

    def __init__(self, model, lr=2e-4, betas=(0.9, 0.999), delta=1e-6, eps=1e-8,
                 adapter_name=None, scaled_metric=False, lora_plus_multiplier=1.0,
                 bias_correction=False,
                 log_basic_diagnostics=False, log_heavy_diagnostics=False, diagnostics_every=20, precond_refresh_every=1):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.eps = eps
        self.beta1, self.beta2 = betas
        self.scaled_metric = scaled_metric
        self.bias_correction = bias_correction
        self.lora_plus_multiplier = lora_plus_multiplier
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every
        self.precond_refresh_every = precond_refresh_every

        self.pair_state = {}
        self.gammas = []
        for i, (A, B) in enumerate(pairs):
            r = A.shape[0]
            self.pair_state[i] = {
                "m_M": torch.zeros((r, r), dtype=torch.float32, device=A.device),
                "v_M": torch.zeros((r, r), dtype=torch.float32, device=A.device),
                "step": 0,
            }
            r, d_in = A.shape
            if scaled_metric:
                self.gammas.append((d_in / r) ** 0.5)
            else:
                self.gammas.append(1.0)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        diag_records = [] if self.log_basic_diagnostics else None

        for i, ((A, B), gamma) in enumerate(zip(self.pairs, self.gammas)):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for AdamLinCoreLoRA update.")
            state = self.pair_state[i]
            state["step"] += 1

            gA = A.grad
            gB = B.grad

            need_refresh = (state["step"] - 1) % self.precond_refresh_every == 0
            if need_refresh:
                SB = spdify(B.T @ B, self.delta)
                SA = spdify(A @ A.T, self.delta)
                state["evalA"], state["QA"] = torch.linalg.eigh(SA)
                state["evalB"], state["QB"] = torch.linalg.eigh(SB)
                state["LA"] = torch.linalg.cholesky(SA)
                state["LB"] = torch.linalg.cholesky(SB)
            evalA, QA = state["evalA"], state["QA"]
            evalB, QB = state["evalB"], state["QB"]
            LA, LB = state["LA"], state["LB"]

            # Core covector M = -γ (gA · A^T) (r×r). This is the Sylvester
            # RHS — the projected dense gradient onto the active rank-r
            # tangent expressed in the (B, A) basis. By compatibility,
            # gA · A^T = B^T · gB, so M is the unique core-space cost gradient.
            M = -gamma * (gA @ A.T).float()

            # EMA-Adam on M (core space).
            state["m_M"].mul_(self.beta1).add_(M, alpha=1 - self.beta1)
            state["v_M"].mul_(self.beta2).addcmul_(M, M, value=1 - self.beta2)
            if self.bias_correction:
                bc1 = 1 - self.beta1 ** state["step"]
                bc2 = 1 - self.beta2 ** state["step"]
                m_hat = state["m_M"] / bc1
                v_hat = state["v_M"] / bc2
            else:
                m_hat = state["m_M"]
                v_hat = state["v_M"]
            M_hat = m_hat / (v_hat.sqrt() + self.eps)

            # Solve Sylvester with EMA-Adam'd core covector as RHS.
            T_syl = QB.T @ M_hat @ QA
            denom = evalB[:, None] + (gamma ** 2) * evalA[None, :]
            K_hat = QB @ (T_syl / denom) @ QA.T

            # Lift to (dA, dB) using K_hat (core-Adam'd) in place of raw K.
            # Raw factor gradients still appear (the "outside the rotation" terms);
            # only the K-rotation gets EMA-Adam.
            termB = (gB + (1. / gamma) * B @ K_hat.to(dtype=B.dtype)).float()
            precond_B = torch.cholesky_solve(termB.T, LA).T
            termA = (gA + gamma * K_hat.to(dtype=A.dtype) @ A).float()
            precond_A = torch.cholesky_solve(termA, LB)

            dA = -lr * precond_A
            dB = -self.lora_plus_multiplier * lr * precond_B

            if self.log_basic_diagnostics:
                diag_records.append({
                    "norm_M": float(M.norm()),
                    "norm_M_hat": float(M_hat.norm()),
                    "cos_M_Mhat": _frob_cos(M, M_hat),
                    "norm_K_hat": float(K_hat.norm()),
                    "norm_dA": float(dA.norm()),
                    "norm_dB": float(dB.norm()),
                    "norm_gA": float(gA.detach().to(torch.float32).norm()),
                    "norm_gB": float(gB.detach().to(torch.float32).norm()),
                    "norm_A": float(A.detach().to(torch.float32).norm()),
                    "norm_B": float(B.detach().to(torch.float32).norm()),
                })

            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()

        if self.log_basic_diagnostics and diag_records:
            step_count = self.pair_state[0]["step"]
            if step_count % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count, diag_records)


class AdamScaledLoRA(Optimizer):
    """
    AdamScaledLoRA: Adam-preconditioned version of ScaledLoRA.

    Applies Adam optimization to the preconditioned gradients computed by ScaledLoRA.
    For each LoRA pair (A, B), computes:
        v_A = S_B^{-1} ∇_A,  v_B = ∇_B S_A^{-1}
    where S_A = A A^T + δ I and S_B = B^T B + δ I. Then applies Adam
    updates using exponential moving averages (m, v) of v_A and v_B:
        m_t = β₁ m_{t-1} + (1-β₁) v_t
        v_t = β₂ v_{t-1} + (1-β₂) v_t²
        Δθ = -lr * m_t / (√v_t + ε)
    """
    def __init__(self, model, lr=2e-4, betas=(0.9, 0.999), delta=1e-6, eps=1e-8, adapter_name=None, log_basic_diagnostics=False, log_heavy_diagnostics=False, diagnostics_every=20, precond_refresh_every=1):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.eps = eps
        self.beta1, self.beta2 = betas
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every
        self.precond_refresh_every = precond_refresh_every

        # Initialize state: first and second moments for each (A, B) pair
        # Use pair_state instead of state to avoid conflicts with PyTorch's Optimizer.state
        self.pair_state = {}
        for i, (A, B) in enumerate(pairs):
            entry = {
                'm_A': torch.zeros_like(A, dtype=torch.float32),
                'v_A': torch.zeros_like(A, dtype=torch.float32),
                'm_B': torch.zeros_like(B, dtype=torch.float32),
                'v_B': torch.zeros_like(B, dtype=torch.float32),
                'step': 0,
            }
            if log_basic_diagnostics:
                entry['m_A_raw'] = torch.zeros_like(A, dtype=torch.float32)
                entry['v_A_raw'] = torch.zeros_like(A, dtype=torch.float32)
                entry['m_B_raw'] = torch.zeros_like(B, dtype=torch.float32)
                entry['v_B_raw'] = torch.zeros_like(B, dtype=torch.float32)
            self.pair_state[i] = entry

    @torch.no_grad()
    def step(self, closure=None):
        """
        AdamScaledLoRA update step.

        For each pair (A, B):
            1. Compute preconditioned gradients: v_A = S_B^{-1} ∇_A, v_B = ∇_B S_A^{-1}
            2. Update first moments: m_A ← β₁ m_A + (1-β₁) v_A
            3. Update second moments: v_A ← β₂ v_A + (1-β₂) v_A²
            4. Bias-correct and apply: Δθ = -lr * m̂ / (√v̂ + ε)
        """
        if closure is not None:
            with torch.enable_grad():
                closure()

        lr = self.param_groups[0]["lr"]
        diag_records = [] if self.log_basic_diagnostics else None

        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for AdamScaledLoRA update.")

            state = self.pair_state[i]
            state['step'] += 1
            
            gA = A.grad          # ∇_A ∈ ℝ^{r×d_in}
            gB = B.grad          # ∇_B ∈ ℝ^{d_out×r}

            # Preconditioning matrices: S_A = A A^T + δ I, S_B = B^T B + δ I.
            # Cached as Cholesky factors and refreshed every K steps; cholesky_solve
            # against the cached factor between refreshes. K=1 ⇒ refresh every step
            # (original behavior). For diagnostics we still need SA/SB on refresh
            # steps; on stale steps we skip the materialization.
            need_refresh = (state['step'] - 1) % self.precond_refresh_every == 0
            if need_refresh:
                SB = spdify(B.T @ B, self.delta)       # S_B ∈ ℝ^{r×r}
                SA = spdify(A @ A.T, self.delta)       # S_A ∈ ℝ^{r×r}
                state['LA'] = torch.linalg.cholesky(SA)
                state['LB'] = torch.linalg.cholesky(SB)
                if self.log_basic_diagnostics:
                    state['SA_for_diag'] = SA
                    state['SB_for_diag'] = SB
            LA = state['LA']
            LB = state['LB']

            # Compute preconditioned gradients (not scaled by lr yet). Match
            # solve_spd's dtype handling — gA/gB may be bf16; cholesky_solve
            # requires matching dtype with the cached float32 L, so cast here.
            precond_B = torch.cholesky_solve(gB.T.to(LA.dtype), LA).T   # ∇_B S_A^{-1} ∈ ℝ^{d_out×r}
            precond_A = torch.cholesky_solve(gA.to(LB.dtype), LB)       # S_B^{-1} ∇_A ∈ ℝ^{r×d_in}

            # Update first moment: m_t = β₁ m_{t-1} + (1-β₁) v_t
            state['m_A'].mul_(self.beta1).add_(precond_A, alpha=1 - self.beta1)
            state['m_B'].mul_(self.beta1).add_(precond_B, alpha=1 - self.beta1)

            # Update second moment: v_t = β₂ v_{t-1} + (1-β₂) v_t²
            state['v_A'].mul_(self.beta2).addcmul_(precond_A, precond_A, value=1 - self.beta2)
            state['v_B'].mul_(self.beta2).addcmul_(precond_B, precond_B, value=1 - self.beta2)

            # Bias correction
            bias_correction1 = 1 - self.beta1 ** state['step']
            bias_correction2 = 1 - self.beta2 ** state['step']
            
            m_hat_A = state['m_A'] / bias_correction1
            m_hat_B = state['m_B'] / bias_correction1
            v_hat_A = state['v_A'] / bias_correction2
            v_hat_B = state['v_B'] / bias_correction2

            # Adam update: Δθ = -lr * m̂ / (√v̂ + ε)
            dA = -lr * m_hat_A / (v_hat_A.sqrt() + self.eps)
            dB = -lr * m_hat_B / (v_hat_B.sqrt() + self.eps)

            if self.log_basic_diagnostics:
                dA_raw = _adamw_side_step(
                    gA, state['m_A_raw'], state['v_A_raw'],
                    self.beta1, self.beta2, self.eps, state['step'], lr,
                )
                dB_raw = _adamw_side_step(
                    gB, state['m_B_raw'], state['v_B_raw'],
                    self.beta1, self.beta2, self.eps, state['step'], lr,
                )
                # SA/SB only re-materialize on refresh; otherwise read from cache.
                SA_diag = state['SA_for_diag'] if not need_refresh else SA
                SB_diag = state['SB_for_diag'] if not need_refresh else SB
                sa_min, sa_max = _spd_eig_extremes(SA_diag)
                sb_min, sb_max = _spd_eig_extremes(SB_diag)
                # cos_pre_*: cos(geometric direction, raw gradient) — measures
                # how much the geometric solve rotates the gradient BEFORE
                # Adam touches it. Distinguishes "weak geometry" (cos_pre ≈ 1
                # → S^{-1} near-identity on this gradient) from "geometry
                # erased by Adam's √v̂" (cos_pre < 1, cos_post ≈ 1).
                diag_records.append({
                    "cos_A": _frob_cos(dA, dA_raw),
                    "cos_B": _frob_cos(dB, dB_raw),
                    "cos_pre_A": _frob_cos(precond_A, gA),
                    "cos_pre_B": _frob_cos(precond_B, gB),
                    "norm_dA_lin": float(dA.detach().to(torch.float32).norm()),
                    "norm_dA_raw": float(dA_raw.detach().norm()),
                    "norm_dB_lin": float(dB.detach().to(torch.float32).norm()),
                    "norm_dB_raw": float(dB_raw.detach().norm()),
                    "norm_gA": float(gA.detach().to(torch.float32).norm()),
                    "norm_gB": float(gB.detach().to(torch.float32).norm()),
                    "norm_precond_A": float(precond_A.detach().to(torch.float32).norm()),
                    "norm_precond_B": float(precond_B.detach().to(torch.float32).norm()),
                    "norm_A": float(A.detach().to(torch.float32).norm()),
                    "norm_B": float(B.detach().to(torch.float32).norm()),
                    "SA_min": sa_min, "SA_max": sa_max,
                    "SB_min": sb_min, "SB_max": sb_max,
                })

            # Apply the update, cast back to parameter dtype/device
            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()

        if self.log_basic_diagnostics and diag_records:
            step_count = self.pair_state[0]['step']
            if step_count % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count, diag_records)


class AdamScaledLoRAPost(Optimizer):
    """AdamScaledLoRA with composition order swapped (H4).

    The original AdamScaledLoRA applies Adam (m,v) to the *geometrically
    preconditioned* gradient v = S⁻¹∇. Adam's per-coord √v̂ then re-normalizes
    away the cross-coordinate scale structure that the Gram solve installed.

    This variant maintains Adam state on the *raw* gradient (∇A, ∇B), produces
    the unitless Adam direction u = m̂/(√v̂+ε), then applies the Gram solve
    *after*: ΔA = −lr · S_B⁻¹ u_A, ΔB = −lr · u_B S_A⁻¹.

    v̂ adapts to the natural gradient distribution (its strength); the geometry
    installs the (A,B) coupling on the Adam *step*, not the gradient.
    """

    def __init__(self, model, lr=2e-4, betas=(0.9, 0.999), delta=1e-6,
                 eps=1e-8, adapter_name=None, log_basic_diagnostics=False, log_heavy_diagnostics=False, diagnostics_every=20):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.eps = eps
        self.beta1, self.beta2 = betas
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every

        self.pair_state = {}
        for i, (A, B) in enumerate(pairs):
            self.pair_state[i] = {
                'm_A': torch.zeros_like(A, dtype=torch.float32),
                'v_A': torch.zeros_like(A, dtype=torch.float32),
                'm_B': torch.zeros_like(B, dtype=torch.float32),
                'v_B': torch.zeros_like(B, dtype=torch.float32),
                'step': 0,
            }

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()

        lr = self.param_groups[0]["lr"]
        diag_records = [] if self.log_basic_diagnostics else None

        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for AdamScaledLoRAPost update.")

            state = self.pair_state[i]
            state['step'] += 1

            gA = A.grad.float()    # raw ∇_A
            gB = B.grad.float()    # raw ∇_B

            # Adam state on the RAW gradient (the key reordering vs AdamScaledLoRA).
            state['m_A'].mul_(self.beta1).add_(gA, alpha=1.0 - self.beta1)
            state['m_B'].mul_(self.beta1).add_(gB, alpha=1.0 - self.beta1)
            state['v_A'].mul_(self.beta2).addcmul_(gA, gA, value=1.0 - self.beta2)
            state['v_B'].mul_(self.beta2).addcmul_(gB, gB, value=1.0 - self.beta2)

            bc1 = 1.0 - self.beta1 ** state['step']
            bc2 = 1.0 - self.beta2 ** state['step']
            u_A = (state['m_A'] / bc1) / ((state['v_A'] / bc2).sqrt() + self.eps)
            u_B = (state['m_B'] / bc1) / ((state['v_B'] / bc2).sqrt() + self.eps)

            # Gram solve applied to the Adam direction, NOT the raw gradient.
            SB = spdify(B.T @ B, self.delta)
            SA = spdify(A @ A.T, self.delta)
            geo_A = solve_spd(SB, u_A)
            geo_B = solve_spd(SA, u_B.T).T

            # RMS-align: rescale geometric step so its Frobenius norm matches
            # the bare Adam step's. Without this, ‖S^{-1} u‖_F varies as
            # 1/σ_min(S) which moves by ~100× over training (σ_min ~0.01 → 1
            # as ‖B‖ grows). Effective lr drifts; learning rate sweeps
            # become uninterpretable. Cribbed from AdaMuon (arxiv 2507.11005)
            # γ_t = ‖target‖_F / ‖raw‖_F rescaling.
            uA_norm = u_A.float().norm()
            uB_norm = u_B.float().norm()
            gA_norm = geo_A.float().norm() + 1e-30
            gB_norm = geo_B.float().norm() + 1e-30
            dA = -lr * (uA_norm / gA_norm) * geo_A
            dB = -lr * (uB_norm / gB_norm) * geo_B

            if self.log_basic_diagnostics:
                # cos(applied_step, plain-AdamW-direction). Plain AdamW would
                # apply -lr·u_A; we compute cos(dA, -u_A) so the sign is
                # consistent across Pre and Post variants regardless of
                # whether the negative is baked into geo_X or the lr factor.
                sa_min, sa_max = _spd_eig_extremes(SA)
                sb_min, sb_max = _spd_eig_extremes(SB)
                diag_records.append({
                    "cos_A": _frob_cos(dA, -u_A),
                    "cos_B": _frob_cos(dB, -u_B),
                    "norm_dA_post": float(dA.detach().to(torch.float32).norm()),
                    "norm_dA_adamw_eq": float(lr * uA_norm),
                    "norm_dB_post": float(dB.detach().to(torch.float32).norm()),
                    "norm_dB_adamw_eq": float(lr * uB_norm),
                    "norm_A": float(A.detach().to(torch.float32).norm()),
                    "norm_B": float(B.detach().to(torch.float32).norm()),
                    "SA_min": sa_min, "SA_max": sa_max,
                    "SB_min": sb_min, "SB_max": sb_max,
                    "rms_scale_A": float(uA_norm / gA_norm),
                    "rms_scale_B": float(uB_norm / gB_norm),
                })

            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()

        if self.log_basic_diagnostics and diag_records:
            step_count = self.pair_state[0]['step']
            if step_count % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count, diag_records)


class AdamLinLoRAPost(Optimizer):
    """AdamLinLoRA with composition order swapped (H4).

    Adam state runs on raw (∇A, ∇B). The unitless Adam direction
    u_A = m̂_A/(√v̂_A+ε), u_B analogous, is then fed through the LinLoRA
    Sylvester step *as if it were the gradient*: solve

        S_B K + γ² K S_A = -γ · lr · (u_A A^T)

    and apply

        ΔA = -S_B⁻¹ (lr · u_A + γ K A)
        ΔB = -(lr · u_B + (1/γ) B K) S_A⁻¹.

    Sylvester coupling is preserved on the Adam step rather than the gradient.

    NOTE — implementation realizes its intent incoherently. The Sylvester RHS
    `-γ·lr·(u_A A^T)` is one of two algebraically-equal forms under gradient
    compatibility: ∇_A A^T = B^T ∇_B for raw gradients, so either RHS gives
    the same K. Once Adam runs independently on each factor, u_A A^T ≠ B^T u_B
    in general, and the Sylvester silently picks one side of an inconsistent
    pair of normal equations. The principled "Adam version" maintains the core
    covector Ĥ in tangent space, EMAs Ĥ across steps with basis transport, and
    solves the Sylvester on the EMA — see variant 2 (Frobenius restriction) in
    docs/notes/polar_product/theory.md §6. This implementation is kept as
    an empirical baseline; results should be read as "factor-Adam-then-
    Sylvester-on-one-side" rather than "Adam-preconditioned LinLoRA".
    """

    def __init__(self, model, lr=2e-4, betas=(0.9, 0.999), delta=1e-6,
                 eps=1e-8, adapter_name=None, scaled_metric=False,
                 lora_plus_multiplier=1.0, log_basic_diagnostics=False, log_heavy_diagnostics=False, diagnostics_every=20):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.eps = eps
        self.beta1, self.beta2 = betas
        self.scaled_metric = scaled_metric
        self.lora_plus_multiplier = lora_plus_multiplier
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every

        self.pair_state = {}
        self.gammas = []
        for i, (A, B) in enumerate(pairs):
            self.pair_state[i] = {
                'm_A': torch.zeros_like(A, dtype=torch.float32),
                'v_A': torch.zeros_like(A, dtype=torch.float32),
                'm_B': torch.zeros_like(B, dtype=torch.float32),
                'v_B': torch.zeros_like(B, dtype=torch.float32),
                'step': 0,
            }
            r, d_in = A.shape
            self.gammas.append((d_in / r) ** 0.5 if scaled_metric else 1.0)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()

        lr = self.param_groups[0]["lr"]
        diag_records = [] if self.log_basic_diagnostics else None

        for i, ((A, B), gamma) in enumerate(zip(self.pairs, self.gammas)):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for AdamLinLoRAPost update.")

            state = self.pair_state[i]
            state['step'] += 1

            gA = A.grad.float()
            gB = B.grad.float()

            state['m_A'].mul_(self.beta1).add_(gA, alpha=1.0 - self.beta1)
            state['m_B'].mul_(self.beta1).add_(gB, alpha=1.0 - self.beta1)
            state['v_A'].mul_(self.beta2).addcmul_(gA, gA, value=1.0 - self.beta2)
            state['v_B'].mul_(self.beta2).addcmul_(gB, gB, value=1.0 - self.beta2)

            bc1 = 1.0 - self.beta1 ** state['step']
            bc2 = 1.0 - self.beta2 ** state['step']
            u_A = (state['m_A'] / bc1) / ((state['v_A'] / bc2).sqrt() + self.eps)
            u_B = (state['m_B'] / bc1) / ((state['v_B'] / bc2).sqrt() + self.eps)

            # Substitute u_A, u_B for ∇_A, ∇_B in the LinLoRA derivation.
            # Factor lr out of the linear system so we can RMS-align the
            # resulting direction afterwards (the original formulation bakes
            # lr into K and termA, making ‖ΔA‖_F vary as lr/σ_min(S_B), which
            # in our setup drifts by ~100× over training as ‖B‖ grows).
            SB = spdify(B.T @ B, self.delta)
            SA = spdify(A @ A.T, self.delta)
            RHS = -gamma * (u_A @ A.T.float())
            K = solve_sylvester(SB, (gamma ** 2) * SA, RHS)

            termA = (u_A + gamma * K.to(u_A.dtype) @ A.float())
            geo_A = -solve_spd(SB, termA)               # lr-free direction
            termB = (u_B + (1.0 / gamma) * B.float() @ K.to(u_B.dtype))
            geo_B = -solve_spd(SA, termB.T).T

            # RMS-align (cribbed from AdaMuon, arxiv 2507.11005): rescale so
            # ‖ΔA‖_F = lr·‖u_A‖_F, decoupling step magnitude from S_B
            # conditioning. lr now controls magnitude only; geometry controls
            # direction.
            uA_norm = u_A.float().norm()
            uB_norm = u_B.float().norm()
            gA_norm = geo_A.float().norm() + 1e-30
            gB_norm = geo_B.float().norm() + 1e-30
            dA = lr * (uA_norm / gA_norm) * geo_A
            dB = lr * (uB_norm / gB_norm) * geo_B

            # lora+ multiplier scales the B-side step (matching AdamLinLoRA semantics).
            if self.lora_plus_multiplier != 1.0:
                dB = self.lora_plus_multiplier * dB

            if self.log_basic_diagnostics:
                # cos(applied_step, plain-AdamW-direction). See AdamScaledLoRAPost
                # for sign-convention rationale.
                sa_min, sa_max = _spd_eig_extremes(SA)
                sb_min, sb_max = _spd_eig_extremes(SB)
                diag_records.append({
                    "cos_A": _frob_cos(dA, -u_A),
                    "cos_B": _frob_cos(dB, -u_B),
                    "norm_dA_post": float(dA.detach().to(torch.float32).norm()),
                    "norm_dA_adamw_eq": float(lr * uA_norm),
                    "norm_dB_post": float(dB.detach().to(torch.float32).norm()),
                    "norm_dB_adamw_eq": float(lr * uB_norm),
                    "norm_A": float(A.detach().to(torch.float32).norm()),
                    "norm_B": float(B.detach().to(torch.float32).norm()),
                    "SA_min": sa_min, "SA_max": sa_max,
                    "SB_min": sb_min, "SB_max": sb_max,
                    "rms_scale_A": float(uA_norm / gA_norm),
                    "rms_scale_B": float(uB_norm / gB_norm),
                })

            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()

        if self.log_basic_diagnostics and diag_records:
            step_count = self.pair_state[0]['step']
            if step_count % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count, diag_records)


class AdamScaledLoRAMatrix(Optimizer):
    """AdamScaledLoRA with a per-pair *scalar* second moment (H5).

    Original AdamScaledLoRA uses per-coordinate v̂ on the preconditioned
    gradient v = S⁻¹∇. The √v̂ rescaling acts coordinate-by-coordinate,
    re-shredding the cross-coordinate scale structure that the Gram solve
    just installed. This variant keeps per-element first-moment m, but
    replaces v̂ with a single scalar EMA per (A,B) pair tracking the
    mean-square ‖precond‖² / N_total over the joint pair. The pair gets an
    adaptive learning rate (Adam's stability) without per-coord directional
    shredding.

    NOTE on normalization: v_pair is the *mean* of squared elements across
    the pair, not the sum. With sum-of-squares, √v̂ ≈ √N · RMS(g) and the
    effective per-coord lr is lr/√N — for typical LoRA shapes that scales
    the η range by ~1/700 and the optimizer fails to learn at the η values
    that work for AdamLinLoRA / AdamScaledLoRA. With mean-of-squares, √v̂
    has units of |g| (same as per-coord Adam), so the same η transfers.
    """

    def __init__(self, model, lr=2e-4, betas=(0.9, 0.999), delta=1e-6,
                 eps=1e-8, adapter_name=None):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.eps = eps
        self.beta1, self.beta2 = betas

        self.pair_state = {}
        for i, (A, B) in enumerate(pairs):
            self.pair_state[i] = {
                'm_A': torch.zeros_like(A, dtype=torch.float32),
                'm_B': torch.zeros_like(B, dtype=torch.float32),
                'v_pair': 0.0,
                'n_total': float(A.numel() + B.numel()),
                'step': 0,
            }

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for AdamScaledLoRAMatrix update.")
            state = self.pair_state[i]
            state['step'] += 1
            gA = A.grad
            gB = B.grad
            SB = spdify(B.T @ B, self.delta)
            SA = spdify(A @ A.T, self.delta)
            precond_A = solve_spd(SB, gA)
            precond_B = solve_spd(SA, gB.T).T

            state['m_A'].mul_(self.beta1).add_(precond_A, alpha=1.0 - self.beta1)
            state['m_B'].mul_(self.beta1).add_(precond_B, alpha=1.0 - self.beta1)
            # Mean-square (not sum-of-squares) so √v̂ has units of |g|.
            sqmean = float((precond_A.float() ** 2).sum() + (precond_B.float() ** 2).sum()) / state['n_total']
            state['v_pair'] = self.beta2 * state['v_pair'] + (1.0 - self.beta2) * sqmean

            bc1 = 1.0 - self.beta1 ** state['step']
            bc2 = 1.0 - self.beta2 ** state['step']
            denom = (state['v_pair'] / bc2) ** 0.5 + self.eps
            scale = -lr / denom

            dA = scale * (state['m_A'] / bc1)
            dB = scale * (state['m_B'] / bc1)
            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()


class AdamLinLoRAMatrix(Optimizer):
    """AdamLinLoRA with per-pair scalar second moment (H5).

    Same as AdamLinLoRA but Adam's per-coordinate v̂ is replaced by a scalar
    EMA per (A,B) pair tracking the *mean square* ‖precond‖² / N_total over
    the joint pair (where precond is the Sylvester-corrected step). Direction
    comes from m̂ per-element; only magnitude is adaptively rescaled per pair.

    See AdamScaledLoRAMatrix docstring for the mean-vs-sum normalization
    rationale — without it the optimizer fails to learn at the standard η.
    """

    def __init__(self, model, lr=2e-4, betas=(0.9, 0.999), delta=1e-6,
                 eps=1e-8, adapter_name=None, scaled_metric=False,
                 lora_plus_multiplier=1.0):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.eps = eps
        self.beta1, self.beta2 = betas
        self.scaled_metric = scaled_metric
        self.lora_plus_multiplier = lora_plus_multiplier

        self.pair_state = {}
        self.gammas = []
        for i, (A, B) in enumerate(pairs):
            self.pair_state[i] = {
                'm_A': torch.zeros_like(A, dtype=torch.float32),
                'm_B': torch.zeros_like(B, dtype=torch.float32),
                'v_pair': 0.0,
                'n_total': float(A.numel() + B.numel()),
                'step': 0,
            }
            r, d_in = A.shape
            self.gammas.append((d_in / r) ** 0.5 if scaled_metric else 1.0)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        for i, ((A, B), gamma) in enumerate(zip(self.pairs, self.gammas)):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for AdamLinLoRAMatrix update.")
            state = self.pair_state[i]
            state['step'] += 1
            gA = A.grad
            gB = B.grad
            SB = spdify(B.T @ B, self.delta)
            SA = spdify(A @ A.T, self.delta)
            RHS = -gamma * (gA @ A.T).float()
            K = solve_sylvester(SB, (gamma ** 2) * SA, RHS)
            termB = (gB + (1.0 / gamma) * B @ K.to(dtype=B.dtype)).float()
            precond_B = solve_spd(SA, termB.T).T
            termA = (gA + gamma * K.to(dtype=A.dtype) @ A).float()
            precond_A = solve_spd(SB, termA)

            state['m_A'].mul_(self.beta1).add_(precond_A, alpha=1.0 - self.beta1)
            state['m_B'].mul_(self.beta1).add_(precond_B, alpha=1.0 - self.beta1)
            # Mean-square (not sum-of-squares) so √v̂ has units of |g|.
            sqmean = float((precond_A.float() ** 2).sum() + (precond_B.float() ** 2).sum()) / state['n_total']
            state['v_pair'] = self.beta2 * state['v_pair'] + (1.0 - self.beta2) * sqmean

            bc1 = 1.0 - self.beta1 ** state['step']
            bc2 = 1.0 - self.beta2 ** state['step']
            denom = (state['v_pair'] / bc2) ** 0.5 + self.eps
            scale = -lr / denom

            dA = scale * (state['m_A'] / bc1)
            dB = self.lora_plus_multiplier * scale * (state['m_B'] / bc1)
            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()


class LoRAPlusAdamW(AdamW):
    """
    LoRA+ AdamW: AdamW with different learning rates for lora_A and lora_B.
    
    Applies lora_plus_multiplier to lora_B learning rate. Reduces to standard AdamW when multiplier=1.0.
    """
    def __init__(self, model, lr=2e-4, lora_plus_multiplier=1.0, betas=(0.9, 0.999),
                 eps=1e-8, weight_decay=0.0, adapter_name=None):
        self.lora_plus_multiplier = lora_plus_multiplier
        lora_A_params = []
        lora_B_params = []
        other_params = []
        
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "lora_A" in name:
                lora_A_params.append(param)
            elif "lora_B" in name:
                lora_B_params.append(param)
            else:
                other_params.append(param)
        
        param_groups = []
        if lora_A_params:
            param_groups.append({"params": lora_A_params, "lr": lr})
        if lora_B_params:
            param_groups.append({"params": lora_B_params, "lr": lr * lora_plus_multiplier})
        if other_params:
            param_groups.append({"params": other_params, "lr": lr})
        
        super().__init__(param_groups, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)


def _build_lora_adafactor(model, lr, lora_plus_multiplier, weight_decay):
    """HuggingFace transformers.optimization.Adafactor restricted to LoRA
    params (mirrors LoRAPlusAdamW layout). Pure baseline — no polar pipeline.
    Compares head-to-head with AdamW on plain LoRA.

    HuggingFace's Adafactor is the de-facto reference impl (T5 default). We
    configure it to consume an explicit ``lr`` (``relative_step=False,
    scale_parameter=False, warmup_init=False``) so the sweep grid mirrors
    Adam's — otherwise Adafactor would compute its own intrinsic step size
    and ignore ``lr``. ``beta1=0.9`` enables Adam-style momentum (HF
    supports it as an optional knob); set to None for the canonical
    no-momentum Adafactor.
    """
    from transformers.optimization import Adafactor as HFAdafactor

    lora_A_params, lora_B_params, other_params = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_A" in name:
            lora_A_params.append(param)
        elif "lora_B" in name:
            lora_B_params.append(param)
        else:
            other_params.append(param)
    param_groups = []
    if lora_A_params:
        param_groups.append({"params": lora_A_params, "lr": lr})
    if lora_B_params:
        param_groups.append({"params": lora_B_params, "lr": lr * lora_plus_multiplier})
    if other_params:
        param_groups.append({"params": other_params, "lr": lr})
    return HFAdafactor(
        param_groups,
        lr=lr,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        beta1=0.9,                  # Adam-style momentum on top of rank-1 v
        weight_decay=weight_decay,
        eps=(1e-30, 1e-3),          # paper defaults (eps1, eps2)
        clip_threshold=1.0,         # paper default ``d``
        decay_rate=-0.8,            # paper β₂ schedule exponent
    )


class SVDStepAdamW(AdamW):
    """
    AdamW in dense target-weight space with rank-r projection of each step.

    The dense AdamW proposal defines Delta W_t = W_tilde - W_t, then the applied
    update is Pi_r(Delta W_t). The cumulative displacement from initialization
    is not constrained to rank r.
    """
    def __init__(self, targets, rank, lr=2e-4, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, svd_niter=4):
        if not targets:
            raise ValueError("SVDStepAdamW requires at least one dense target weight.")
        if weight_decay != 0.0:
            raise ValueError("SVDStepAdamW currently requires weight_decay=0.0.")
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}.")
        self.targets = list(targets)
        self.rank = rank
        self.svd_niter = svd_niter
        super().__init__(
            [target.weight for target in self.targets],
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )

    @torch.no_grad()
    def step(self, closure=None):
        before = {
            target.name: target.weight.detach().float().clone()
            for target in self.targets
        }
        loss = super().step(closure)
        for target in self.targets:
            raw_delta = target.weight.detach().float() - before[target.name]
            step_delta = truncated_svd(raw_delta, self.rank, niter=self.svd_niter)
            target.weight.copy_(
                (before[target.name] + step_delta).to(
                    dtype=target.weight.dtype,
                    device=target.weight.device,
                )
            )
        return loss


class SVDCumulativeAdamW(AdamW):
    """
    AdamW in dense target-weight space with rank-r cumulative displacement.

    The dense AdamW proposal defines Delta W_t = W_tilde - W_t. These proposals
    are accumulated in full-rank float32 buffers C_t, but the live model weight
    is W0 + Pi_r(C_t), so each target displacement from W0 remains rank r.
    """
    def __init__(self, targets, rank, lr=2e-4, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, svd_niter=4):
        if not targets:
            raise ValueError("SVDCumulativeAdamW requires at least one dense target weight.")
        if weight_decay != 0.0:
            raise ValueError("SVDCumulativeAdamW currently requires weight_decay=0.0.")
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}.")
        self.targets = list(targets)
        self.rank = rank
        self.svd_niter = svd_niter
        self.accumulators = {
            target.name: torch.zeros_like(target.base_weight, dtype=torch.float32)
            for target in self.targets
        }
        super().__init__(
            [target.weight for target in self.targets],
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )

    @torch.no_grad()
    def step(self, closure=None):
        before = {
            target.name: target.weight.detach().float().clone()
            for target in self.targets
        }
        loss = super().step(closure)
        for target in self.targets:
            raw_delta = target.weight.detach().float() - before[target.name]
            self.accumulators[target.name].add_(raw_delta)
            projected = truncated_svd(self.accumulators[target.name], self.rank,
                                      niter=self.svd_niter)
            target.weight.copy_(
                (target.base_weight + projected).to(
                    dtype=target.weight.dtype,
                    device=target.weight.device,
                )
            )
        return loss


def _newton_schulz(X, nsteps=5, eps=1e-7, pre_norm="frob"):
    """
    Newton-Schulz orthogonalization of X (float32). Canonical Muon: returns a
    matrix with approximately orthonormal rows (or cols, for tall X), Frobenius
    norm ≈ √min(r, d), INDEPENDENT of the input magnitude. This is the whole
    point of Muon — the optimizer's step size is set by lr alone, not by the
    (highly variable, especially early-training) gradient magnitude.

    `pre_norm` controls the basin-bringing divisor applied to X before iteration:
      - "frob" (default): X ← X / ‖X‖_F. Scale-invariant, ~free (one reduction).
        Caveat: leaves σ_max(X) ≈ σ_max_orig / ‖X‖_F = 1/√(stable_rank), so
        for a wide spectrum the Schulz iteration starts FAR from σ=1 and 5
        iters do not fully converge (output spectrum is graded, not flat).
      - "spec":  X ← X / σ_max(X). Forces σ_max=1 exactly; iteration starts
        at the σ=1 fixed point for the top mode. Costs one power-iter.
      - "none":  no divide. Trust the caller (e.g. when upstream applied a
        spec-norm or §2.5-style pre-rescale).
    """
    X = X.float()
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    # X is now (r, d) with r ≤ d
    if pre_norm == "frob":
        norm = X.norm() + eps
        X = X / norm
    elif pre_norm == "spec":
        # σ_max via the library power-iter util (matvec-based, no SVD); the
        # full-SVD `matrix_norm(ord=2)` here was ~80% of the curvature-whiten-
        # polar step at r256 (224 SVDs/step). NS only needs σ < √3 and the
        # caller renormalizes the update magnitude downstream, so a power-iter
        # estimate is safe. Uses the house n_iters=8 (≈5% p95 cold rel-error).
        smax, _ = _sigma_max_power_iter(X, n_iters=8)
        X = X / (smax + eps)
    elif pre_norm != "none":
        raise ValueError(f"pre_norm must be one of {{'frob','spec','none'}}, got {pre_norm!r}")
    for _ in range(nsteps):
        X = 1.5 * X - 0.5 * X @ X.T @ X
    return X.T if tall else X


def _newton_schulz_batched(X, nsteps=5, eps=1e-7, dtype=None, pre_norm="frob"):
    """Batched Newton-Schulz over leading dims. X: (..., m, n) -> (..., m, n).

    Mirrors `_newton_schulz` (Muon orthogonalization, per-matrix Frobenius
    pre-normalization, no post-multiply) but vectorizes across the batch.
    Used by the batched polar-pipeline path for shape-grouped pairs.

    `dtype` controls the iteration dtype:
    - None / torch.float32: fp32 throughout (default). Matches per-matrix
      `_newton_schulz` to fp32 noise.
    - torch.bfloat16: pre-norm in fp32 (small numbers), iterate in bf16.
      Tensor cores accumulate to fp32 internally on Ampere+; output is bf16
      cast back to fp32 by caller. Same pattern as modded-nanogpt's polar
      express (`train_gpt.py:187` — `X = g.bfloat16()` then iterate). 2×
      throughput on Ampere bf16 tensor cores vs fp32; orthogonality residual
      bottoms at ~bf16 precision (~1e-3) which is well within Algorithm 1's
      tolerance for the polar map.

    Equivalence at fp32: max-abs-err < 1e-7 vs per-matrix `_newton_schulz`
    on real LoRA shapes (`scripts/bench/bench_ns_batched.py`).
    """
    X = X.float()
    tall = X.shape[-2] > X.shape[-1]
    if tall:
        X = X.transpose(-2, -1)
    if pre_norm == "frob":
        norm = X.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1) + eps
        X = X / norm
    elif pre_norm == "spec":
        smax = torch.linalg.matrix_norm(X, ord=2).unsqueeze(-1).unsqueeze(-1) + eps
        X = X / smax
    elif pre_norm != "none":
        raise ValueError(f"pre_norm must be one of {{'frob','spec','none'}}, got {pre_norm!r}")
    if dtype is not None and dtype != X.dtype:
        X = X.to(dtype)
    for _ in range(nsteps):
        XXT = X @ X.transpose(-2, -1)
        X = 1.5 * X - 0.5 * XXT @ X
    return X.transpose(-2, -1) if tall else X


def _newton_schulz_gram_batched(
    X,
    nsteps=5,
    eps=1e-7,
    dtype=torch.float16,
    restart_at=2,
    safety_factor=1.05,
    pre_norm="frob",
):
    """Gram-form Newton-Schulz (Dao 2026, Algorithm 3 — Stabilized Gram NS).

    Mathematically equivalent to `_newton_schulz_batched` (cubic Muon polynomial
    1.5 X - 0.5 X X^T X), but iterates on the smaller-side r×r Gram matrix
    R = X X^T instead of on rectangular X. Only the initial R_0 = X X^T and
    the final X_final = Q_T X_0 require rectangular matmuls; everything in
    between is (r, r) x (r, r). For r ≪ d this is ~7× fewer FLOPs at K=5.

    Production path (dtype=torch.float16, restart_at=2): runs the iteration
    in fp16 on tensor cores, with one restart at iter τ=2 to reset the
    spurious-negative-eigenvalue compounding that breaks naive Gram NS
    in half precision (Dao §"Instability of Naive Gram NS"). The restart
    re-forms R from the current X iterate, capping the exponential blowup
    of any negative R eigenvalues at half-precision noise floor magnitude
    1e-6 over the remaining T-τ iters.

    Safety path (dtype=torch.float32, restart_at=None): inner loop wrapped
    with `allow_tf32 = False`. Noise floor drops to ~1e-7 so the blowup
    factor (15/8)^(2T) from any spurious negative never reaches the basin
    edge — no restart needed. Slower (no tensor cores) but bulletproof.
    Used by tests as the fp32 reference and as a fallback if fp16+restart
    is ever observed to blow up on real data.

    Future opt: at cubic Muon coefficients the per-iter blowup factor is
    only 2.25 (vs Polar Express 3.5), and Tier 1 evidence shows fp16
    WITHOUT restart tracks fp32 fine on real chord-tight r=64 X_eff up to
    cond(G) ≈ 1e4. Once that holds across more (r, optimizer) configs we
    could drop restart for a ~80% headroom gain. Defer until evidence is
    broader; one blown-up cell mid-sweep costs more than the headroom.

    The reconstruction matmul X_final = Q · X_0 does not compound and runs
    in the iteration dtype (bf16 internal accumulate on tensor cores).
    """
    if X.shape[-2] == 0 or X.shape[-1] == 0:
        return X
    X = X.float()
    # Tall-transpose so the second-to-last dim is the smaller (r ≤ d).
    # The Gram form assumes r ≤ d; flipping breaks the FLOP win and would
    # instantiate a (d, d) Q matrix. Always force this orientation.
    tall = X.shape[-2] > X.shape[-1]
    if tall:
        X = X.transpose(-2, -1)
    # Flatten leading dims to exactly one batch dim so torch.baddbmm (used to
    # fuse the inner-iter `b·(R@Q) + a·Q` and `b²·R²·R + 2ab·R²` updates) is
    # well-defined (it requires 3-D inputs). Restore the original shape at
    # the end.
    orig_leading = X.shape[:-2]
    X = X.reshape(-1, X.shape[-2], X.shape[-1])
    # X is now (batch, r, d) with r ≤ d.
    r = X.shape[-2]

    # Pre-norm (per-matrix, fp32) with Dao's safety factor so the post-norm
    # σ_max ≤ 1/safety_factor < 1 — gives margin for half-precision roundoff
    # that can otherwise push singular values just above the NS basin.
    # pre_norm controls which divisor brings σ_max into the basin:
    #   "frob": divide by ‖X‖_F (scale-invariant). Caveat: σ_max post-divide
    #           = 1/√(stable_rank), so iteration starts far from σ=1 for wide
    #           spectra (incomplete after 5 iters).
    #   "spec": divide by σ_max(X) directly. Forces σ_max(X_normed) = 1; iteration
    #           starts at the σ=1 fixed point for the top mode. One extra
    #           power-iter cost; tightest output.
    #   "none": no divide beyond safety_factor. Use when caller already
    #           spec-normed (e.g. chord-tight-clean §2.5 pre-rescale).
    if pre_norm == "frob":
        norm = X.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1) + eps
        X_normed = X / (norm * safety_factor)
    elif pre_norm == "spec":
        smax = torch.linalg.matrix_norm(X, ord=2).unsqueeze(-1).unsqueeze(-1) + eps
        X_normed = X / (smax * safety_factor)
    elif pre_norm == "none":
        X_normed = X / safety_factor
    else:
        raise ValueError(f"pre_norm must be one of {{'frob','spec','none'}}, got {pre_norm!r}")

    # State dtype for the iteration; reconstruction also runs in this dtype.
    iter_dtype = dtype
    X0_iter = X_normed.to(iter_dtype)

    # Cubic Muon polynomial X ← 1.5 X - 0.5 X X^T X, which in Gram form is
    # Z_t = a I + b R, M_t = Z_t (symmetric). a = 1.5, b = -0.5.
    a = 1.5
    b = -0.5

    # If running in fp32 (safety mode), force TF32 off to mirror spd_power_batched.
    use_tf32_guard = (iter_dtype == torch.float32) and X.is_cuda
    prev_tf32_matmul = None
    if use_tf32_guard:
        prev_tf32_matmul = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False

    try:
        eye = torch.eye(r, dtype=iter_dtype, device=X0_iter.device)
        eye_b = eye.expand(*X0_iter.shape[:-2], r, r)

        R = X0_iter @ X0_iter.transpose(-2, -1)  # (..., r, r), should be PSD
        Q = eye_b.clone()
        # First Z is M_1 = a I + b R; mathematically Q_1 = M_1, R_1 = M_1 R M_1.
        # We fold the first iter into the loop below; init Q = I.

        for t in range(1, nsteps + 1):
            # Restart at iter τ (Dao Algorithm 3 step 8): update X_0 ← Q_τ X_0,
            # reform R from the updated X, reset Q to I. This zeroes the
            # cumulative drift in Q and resets the negative-eigenvalue
            # magnitudes to the noise floor of the current X iterate. The
            # final Y = Q · X0_iter at function exit then applies only the
            # POST-restart Q to the post-restart X, matching Dao's algorithm.
            if restart_at is not None and t == restart_at + 1:
                X0_iter = Q @ X0_iter                     # (..., r, d)
                R = X0_iter @ X0_iter.transpose(-2, -1)   # (..., r, r)
                Q = eye_b.clone()

            # Matrix-quadratic ordering per Dao §"Computing Matrix Quadratics":
            # keep a·I out of the fused-add downcast by handling a·Q / a·R
            # separately. For cubic NS (c = 0), M = a·I + b·R, so
            #   Q ← b·R·Q  + a·Q     (one fused baddbmm)
            #   R ← M·R·M = a²·R + 2ab·R² + b²·R³
            new_Q = torch.baddbmm(Q, R, Q, beta=a, alpha=b)

            R2 = R @ R
            # new_R = a²·R + R²·(2ab·I + b²·R) — fuse second matmul with its add.
            #   torch.baddbmm(C=R2, A=R2, B=R, beta=2ab, alpha=b²)
            #     = 2ab·R² + b²·R²·R = 2ab·R² + b²·R³.
            # Then add a²·R as a separate elementwise (one launch).
            mid = torch.baddbmm(R2, R2, R, beta=(2.0 * a * b), alpha=(b * b))
            new_R = (a * a) * R + mid
            # No explicit symmetrize: in exact arithmetic M and R are symmetric
            # and M·R·M is symmetric (M = aI+bR commutes with R, so MR=RM).
            # In fp16 asymmetry compounds at ~1e-4/iter — well below NS=5
            # polar tolerance. Tested in tests/test_ns_gram.py.

            Q = new_Q
            R = new_R
    finally:
        if use_tf32_guard:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul

    # Final reconstruction: one rectangular matmul, no compounding downstream.
    # NS contract (matching _newton_schulz_batched): output is approximately
    # orthonormal (σ_out → 1 for surviving directions), Frobenius-norm
    # INDEPENDENT of input magnitude. Do not multiply by safety_factor or
    # norm at the end — the basin scaling is absorbed by the NS map.
    out_iter = Q @ X0_iter                                # (batch, r, d)
    out = out_iter.float()
    # Restore the original leading dimensions.
    out = out.reshape(*orig_leading, *out.shape[-2:])

    return out.transpose(-2, -1) if tall else out


# Opt-in: compile the leaf-numeric helpers with torch.compile when
# LORA_COMPILE_KERNELS=1. These functions have fixed-shape inner loops
# and no Python control flow inside the loop body (the restart_at branch
# is at a fixed iteration, predictable), so they compile cleanly into
# fused kernels. Trade-off: ~30s one-time compile cost per shape group.
# Worth it for sweeps; off by default to keep unit tests / smokes fast.
if os.environ.get("LORA_COMPILE_KERNELS", "0") == "1":
    _newton_schulz_gram_batched = torch.compile(
        _newton_schulz_gram_batched, dynamic=False, fullgraph=False,
    )


def _ssc_svd(M, c, eps=1e-30):
    """SPECTRA (arXiv:2603.14315) Soft Spectral Clipping via SVD — ground truth.

    H_c(X) = U · diag(σ / sqrt(1 + (σ/c)²)) · V^T,  where X = U diag(σ) V^T.

    Equivalent (operator form): H_c(X) = (I + X X^T / c²)^{-1/2} X. The MISR
    routine `_ssc_misr_batched` computes this without SVD via Newton-Schulz
    on the inverse-square-root of (I + X X^T / c²); use this function as
    the reference for validating MISR convergence on real snapshots.

    Operates on the last two dims; leading dims are broadcast through
    `torch.linalg.svd`. Returns same shape and dtype as input.
    """
    in_dtype = M.dtype
    Mf = M.float()
    U, S, Vh = torch.linalg.svd(Mf, full_matrices=False)
    # h_c(σ) = σ / sqrt(1 + (σ/c)²); denom ≥ 1 so eps clamp is only for safety.
    denom = torch.sqrt(1.0 + (S / c).pow(2)).clamp_min(eps)
    S_clip = S / denom
    out = (U * S_clip.unsqueeze(-2)) @ Vh
    return out.to(in_dtype)


def _ssc_misr_batched(X, c, nsteps=10, eps=1e-12):
    """SPECTRA (arXiv:2603.14315) Soft Spectral Clipping via Newton-Schulz MISR.

    Computes H_c(X) = (I + X X^T / c²)^{-1/2} · X without SVD, via the
    matrix-inverse-square-root Schulz iteration on the gram-side matrix
    G = I + X X^T / c²  (size r×r when X is (..., r, d) with r ≤ d).

    Iteration (Algorithm 2 of SPECTRA):
        α ≥ σ_max(G);  Y_0 = G / α;  Z_0 = I.
        for k = 0..K-1:
            T_k = (3 I − Z_k Y_k) / 2
            Y_{k+1} = Y_k T_k
            Z_{k+1} = T_k Z_k
        return (Z_K / sqrt(α)) · X.

    Z_K / sqrt(α) approximates G^{-1/2}; left-multiplying X recovers H_c.

    Assumes X has been pre-rescaled so σ_max(X) ≲ 1 (which holds inside
    `_chord_tight_clean_polar_pipeline` after §2.5 normalization). The
    Schulz iteration is contractive when σ(G/α) ∈ (0, 3], guaranteed by
    α = trace(G) + ε ≥ σ_max(G). Cubic convergence near σ=1; for c ≪ 1
    the gram has larger condition number and more iters (≥10) are needed.

    Always returns float32 (consistent with `_newton_schulz_gram_batched`
    output convention for downstream chord-tight-clean pipeline).
    """
    if X.shape[-2] == 0 or X.shape[-1] == 0:
        return X.float()
    # Tall-transpose so the second-to-last dim is the smaller side; the
    # gram (I + X X^T / c²) is then (r, r) with r ≤ d, matching the FLOP
    # win of `_newton_schulz_gram_batched`. SSC is left-multiplicative on
    # the smaller-side basis, so the transpose is undone at the end.
    Xf = X.float()
    tall = Xf.shape[-2] > Xf.shape[-1]
    if tall:
        Xf = Xf.transpose(-2, -1)
    orig_leading = Xf.shape[:-2]
    Xf = Xf.reshape(-1, Xf.shape[-2], Xf.shape[-1])
    batch, r, d = Xf.shape
    device, dtype = Xf.device, Xf.dtype
    # `c` may be a scalar (fixed-c SSC) or a (batch,) tensor (κ-adaptive SSC,
    # one solved c per pair). Broadcast either to (batch, 1, 1) so the gram
    # G = I + X X^T / c² is correct per-batch.
    if torch.is_tensor(c):
        inv_c2 = (1.0 / c.to(device=device, dtype=dtype).pow(2)).view(-1, 1, 1)
        # baddbmm requires alpha to be a Python scalar — promote via expand
        # on the gram path below instead. Compute scaled outer product manually.
        I_r = torch.eye(r, device=device, dtype=dtype).expand(batch, r, r)
        G = I_r + inv_c2 * torch.bmm(Xf, Xf.transpose(-2, -1))
    else:
        inv_c2 = 1.0 / (float(c) ** 2)
        I_r = torch.eye(r, device=device, dtype=dtype).expand(batch, r, r)
        # G = I + X X^T / c² is symmetric PSD with eigenvalues ≥ 1.
        G = torch.baddbmm(I_r, Xf, Xf.transpose(-2, -1), alpha=inv_c2, beta=1.0)
    # α ≥ σ_max(G): use trace as a cheap upper bound (sum of eigvals ≥ max eigval).
    alpha = G.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps)  # (batch,)
    alpha_b11 = alpha.view(-1, 1, 1)
    Y = G / alpha_b11
    Z = I_r.clone()
    half = 0.5
    three_I = 3.0 * I_r
    for _ in range(nsteps):
        T = half * (three_I - torch.bmm(Z, Y))
        Y = torch.bmm(Y, T)
        Z = torch.bmm(T, Z)
    # Z ≈ G^{-1/2} · sqrt(α);  so G^{-1/2} ≈ Z / sqrt(α).
    G_inv_half = Z / alpha_b11.sqrt()
    out = torch.bmm(G_inv_half, Xf)  # (batch, r, d)
    out = out.reshape(*orig_leading, *out.shape[-2:])
    return out.transpose(-2, -1) if tall else out


def _solve_c_from_kappa_batched(s_sq, kappa, c_lo=1e-3, c_hi=1e3, iters=40):
    """Solve per-batch for the SSC threshold c that realizes a target
    rank-normalized energy κ.

    Defining h_c(s) = s / sqrt(1 + (s/c)²), the rank-normalized energy is
        κ(c) := (1/r) Σ_i (h_c(s_i) / h_c(1))²
              = (1+1/c²)/r · Σ_i  s_i² / (1 + s_i²/c²).
    κ is monotone DECREASING in c on (0, ∞) for any spectrum with s_i ∈ [0, 1],
    s_max = 1: small c flattens every direction toward the same magnitude (κ →
    rank/r, near 1), large c approaches identity (κ → ‖s‖² / r, can be small
    when the input spectrum is concentrated). Bisection in log-c is well-posed.

    Inputs
    ------
    s_sq : (N, r) tensor — squared singular values normalized so each row's
        max is 1 (the §2.5-rescaled input spectrum, in squared form so we
        avoid an extra sqrt — eigvalsh gives σ² directly).
    kappa : float — target κ. Should lie in (mean(s_sq)/r, 1].

    Returns
    -------
    c : (N,) tensor — solved c per pair.
    """
    device, dtype = s_sq.device, s_sq.dtype
    N, r = s_sq.shape
    lo = torch.full((N,), float(c_lo), device=device, dtype=dtype)
    hi = torch.full((N,), float(c_hi), device=device, dtype=dtype)
    log_lo, log_hi = lo.log(), hi.log()
    target = torch.full((N,), float(kappa), device=device, dtype=dtype)
    for _ in range(iters):
        log_mid = 0.5 * (log_lo + log_hi)
        c = log_mid.exp()
        inv_c2 = (1.0 / c.pow(2)).unsqueeze(-1)            # (N, 1)
        # κ(c) = (1/r) Σ s² (1 + 1/c²) / (1 + s²/c²)
        num = s_sq * (1.0 + inv_c2)
        den = 1.0 + s_sq * inv_c2
        kappa_at_c = (num / den).mean(dim=-1)              # (N,)
        # κ is monotone DECREASING in c → if κ(c) < target, lower c (raise κ).
        too_low = kappa_at_c < target
        log_hi = torch.where(too_low, log_mid, log_hi)
        log_lo = torch.where(too_low, log_lo, log_mid)
    return (0.5 * (log_lo + log_hi)).exp()


def _ssc_c_out_of_solver_domain(c, *, device, dtype, c_lo=1e-3, c_hi=1e3):
    c = c.to(device=device, dtype=dtype).reshape(-1)
    return (
        ~torch.isfinite(c)
        | (c < float(c_lo))
        | (c > float(c_hi))
    )


def _sanitize_ssc_c_init(c_init, *, device, dtype, c_lo=1e-3, c_hi=1e3):
    c = c_init.to(device=device, dtype=dtype).reshape(-1)
    c = torch.nan_to_num(
        c,
        nan=1.0,
        posinf=float(c_hi),
        neginf=float(c_lo),
    )
    return c.clamp(min=float(c_lo), max=float(c_hi))


def _ssc_misr_bisect_batched(X, kappa, K=3, nsteps=10, eps=1e-12,
                              c_init=None, log_window=0.5,
                              c_lo=1e-3, c_hi=1e3):
    """Solve c via warm-started bisection in log-c using MISR forward as the
    κ evaluator. K MISR runs total; final run is the apply.

    For each candidate c, κ(c) = ‖H_c(X)‖²_F / (r · σ_max(H_c(X))²) =
    stable_rank(H_c(X)) / r. Bisection on this against the target κ.

    Warm-start: if `c_init` (N,) provided, initial bracket is [c_init/e^window,
    c_init · e^window] so K=3 gives a factor e^(window/4) ≈ 1.13× accuracy at
    window=0.5. Without c_init, full range [1e-3, 1e3] (K=3 too coarse — fall
    back to eigvalsh first step).

    Returns (out, c_solved).
    """
    if X.shape[-2] == 0 or X.shape[-1] == 0:
        return X.float(), torch.zeros(X.shape[:-2], device=X.device)
    Xf = X.float()
    tall = Xf.shape[-2] > Xf.shape[-1]
    if tall:
        Xf = Xf.transpose(-2, -1)
    orig_leading = Xf.shape[:-2]
    Xf_flat = Xf.reshape(-1, Xf.shape[-2], Xf.shape[-1])
    N, r, _ = Xf_flat.shape
    device, dtype = Xf_flat.device, Xf_flat.dtype

    # Warm-started log-c bracket. Without init, fall through full range; the
    # first-step caller is expected to use eigvalsh (or warmup) to seed c_init.
    log_floor = torch.tensor(float(c_lo), device=device, dtype=dtype).log()
    log_ceil = torch.tensor(float(c_hi), device=device, dtype=dtype).log()
    if c_init is not None:
        c_init = _sanitize_ssc_c_init(
            c_init, device=device, dtype=dtype, c_lo=c_lo, c_hi=c_hi,
        )
        log_c_mid = c_init.log()
        log_lo = (log_c_mid - log_window).clamp(min=log_floor, max=log_ceil)
        log_hi = (log_c_mid + log_window).clamp(min=log_floor, max=log_ceil)
    else:
        log_lo = log_floor.expand(N).clone()
        log_hi = log_ceil.expand(N).clone()
    target = torch.full((N,), float(kappa), device=device, dtype=dtype)

    last_out = None
    last_c = None
    for k in range(K):
        log_mid = 0.5 * (log_lo + log_hi)
        c = log_mid.exp()                                            # (N,)
        H = _ssc_misr_batched(Xf_flat, c=c, nsteps=nsteps)           # (N, r, d)
        # κ(H) = ‖H‖²_F / (r · σ_max(H)²).
        # Closed form for σ_max(H_c(X)) when X is pre-rescaled (σ_max(X)=1):
        #     σ_max(H_c(X)) = h_c(1) = c / √(c²+1).
        # This assumes MISR has converged; the production sequential path is
        # kept for parity, while the parallel path can use a larger eval pass.
        F2 = (H ** 2).sum(dim=(-2, -1)).clamp_min(eps)               # (N,)
        sigma_max_H_sq = c.pow(2) / (c.pow(2) + 1.0)                 # (N,)
        kappa_current = F2 / (r * sigma_max_H_sq.clamp_min(eps))     # (N,)
        # κ is monotone DECREASING in c (small c flattens spectrum → high κ).
        too_high = kappa_current > target
        log_lo = torch.where(too_high, log_mid, log_lo)
        log_hi = torch.where(too_high, log_hi, log_mid)
        last_out = H
        last_c = c

    # last_out is from the Kth bisection step; that's our apply.
    out = last_out.reshape(*orig_leading, *last_out.shape[-2:])
    c_solved = last_c.reshape(*orig_leading) if orig_leading else last_c
    return (out.transpose(-2, -1) if tall else out), c_solved


def _ssc_misr_bisect_batched_kpar(X, kappa, K=3, nsteps=10, eps=1e-12,
                                   c_init=None, log_window=0.5,
                                   nsteps_eval=None, c_lo=1e-3,
                                   c_hi=1e3, return_info=False):
    """K-way batched parallel-grid variant of `_ssc_misr_bisect_batched`.

    Instead of K sequential bisection steps (each launching one MISR call on
    N pairs), place K candidate c values uniformly in log-c on the bracket
    [log(c_init) - log_window, log(c_init) + log_window] per pair, run ONE
    MISR call on a (K*N, r, d) batched input with c of shape (K*N,), and
    post-select the candidate whose κ_current is closest to the target.

    Tradeoff vs. sequential bisection
    ---------------------------------
    Sequential bisect halves the bracket each step → K=3 narrows to
    log_window/2^3 = log_window/8 (≈ ±0.0625 in log-c for window=0.5).
    Parallel-grid is a one-shot evaluation; K=3 candidates over a full
    ±log_window bracket land on a residual grid of log_window/(K-1) ≈
    log_window/2 (≈ ±0.25 in log-c for K=3, window=0.5). To match K=3
    sequential we need K=9 parallel (or shrink log_window 4×). The win is
    a single batched matmul launch instead of K — at small r, MISR is
    launch-bound and the parallel cost is roughly that of one sequential
    iteration, so for launch-bound regimes (e.g. r=256, small N) it pays
    even at K=5–9.

    Returns (out, c_solved). If return_info=True, returns
    (out, c_solved, info), where info includes whether the warm start had to
    be clamped to the solver domain and whether the selected candidate was on
    the parallel-grid edge. Same shapes/semantics as the sequential path.
    `c_init` is REQUIRED here (parallel grid only makes sense with a warm
    start — full-range parallel-3 would be ~10× coarser than parallel-3
    on a warm bracket).
    """
    if X.shape[-2] == 0 or X.shape[-1] == 0:
        return X.float(), torch.zeros(X.shape[:-2], device=X.device)
    if c_init is None:
        raise ValueError(
            "_ssc_misr_bisect_batched_kpar requires c_init (warm start); "
            "full-range parallel-grid is too coarse to be useful."
        )
    if K < 1:
        raise ValueError(f"K must be ≥ 1, got {K}")
    # The κ scorer uses the closed-form σmax of the converged SSC map. At
    # production apply nsteps=10 the small-c candidates at r=256 can be
    # under-converged, so use a more-converged eval pass for winner selection
    # while keeping the winner apply at `nsteps`.
    if nsteps_eval is None:
        nsteps_eval = 2 * nsteps

    Xf = X.float()
    tall = Xf.shape[-2] > Xf.shape[-1]
    if tall:
        Xf = Xf.transpose(-2, -1)
    orig_leading = Xf.shape[:-2]
    Xf_flat = Xf.reshape(-1, Xf.shape[-2], Xf.shape[-1])
    N, r, d = Xf_flat.shape
    device, dtype = Xf_flat.device, Xf_flat.dtype

    c_init_raw = c_init.to(device=device, dtype=dtype).reshape(-1)
    c_init_clamped = _ssc_c_out_of_solver_domain(
        c_init_raw, device=device, dtype=dtype, c_lo=c_lo, c_hi=c_hi,
    )
    c_init = _sanitize_ssc_c_init(
        c_init_raw, device=device, dtype=dtype, c_lo=c_lo, c_hi=c_hi,
    )
    log_c_mid = c_init.log().reshape(-1)  # (N,)
    log_floor = torch.tensor(float(c_lo), device=device, dtype=dtype).log()
    log_ceil = torch.tensor(float(c_hi), device=device, dtype=dtype).log()
    if K == 1:
        offsets = torch.zeros(1, device=device, dtype=dtype)
    else:
        offsets = torch.linspace(-log_window, log_window, K,
                                  device=device, dtype=dtype)             # (K,)
    # (K, N) grid of log-c candidates.
    log_c_grid = log_c_mid.unsqueeze(0) + offsets.unsqueeze(1)            # (K, N)
    log_c_grid = log_c_grid.clamp(min=log_floor, max=log_ceil)
    c_grid = log_c_grid.exp()                                              # (K, N)

    # Stack X along leading dim K. We broadcast the SAME X across the K
    # candidates (X doesn't depend on c). Total batched MISR input is
    # (K*N, r, d) with c of shape (K*N,).
    X_rep = Xf_flat.unsqueeze(0).expand(K, N, r, d).reshape(K * N, r, d)
    c_flat = c_grid.reshape(K * N)
    # Eval pass: run MISR at nsteps_eval (usually 2× apply nsteps) so the
    # closed-form σmax used by the κ scorer is accurate enough at small c.
    H_eval = _ssc_misr_batched(X_rep, c=c_flat, nsteps=nsteps_eval, eps=eps)
    H_eval = H_eval.reshape(K, N, r, d)

    F2 = (H_eval ** 2).sum(dim=(-2, -1)).clamp_min(eps)                   # (K, N)
    sigma_max_H_sq = c_grid.pow(2) / (c_grid.pow(2) + 1.0)                # (K, N)
    kappa_grid = F2 / (r * sigma_max_H_sq.clamp_min(eps))                 # (K, N)

    target = torch.full((N,), float(kappa), device=device, dtype=dtype)
    # Pick the candidate index (per pair) minimizing |κ(c_k) - target|.
    diffs = (kappa_grid - target.unsqueeze(0)).abs()                       # (K, N)
    diffs = torch.where(torch.isfinite(diffs), diffs, torch.full_like(diffs, float("inf")))
    winner = diffs.argmin(dim=0)                                           # (N,)
    pair_idx = torch.arange(N, device=device)
    c_solved = c_grid[winner, pair_idx]                                    # (N,)
    if nsteps_eval == nsteps:
        out_flat = H_eval[winner, pair_idx]                                # (N, r, d)
    else:
        out_flat = _ssc_misr_batched(Xf_flat, c=c_solved, nsteps=nsteps, eps=eps)

    out = out_flat.reshape(*orig_leading, *out_flat.shape[-2:])
    c_out = c_solved.reshape(*orig_leading) if orig_leading else c_solved
    out = out.transpose(-2, -1) if tall else out
    if return_info:
        if K == 1:
            edge_hit = torch.zeros_like(winner, dtype=torch.bool)
        else:
            edge_hit = (winner == 0) | (winner == K - 1)

        def _info_shape(v):
            return v.reshape(*orig_leading) if orig_leading else v

        info = {
            "c_init_clamped": _info_shape(c_init_clamped),
            "edge_hit": _info_shape(edge_hit),
            "winner": _info_shape(winner),
        }
        return out, c_out, info
    return out, c_out


def _ssc_adaptive_kappa_batched(X, kappa, nsteps=10, eps=1e-12,
                                c_lo=1e-3, c_hi=1e3, bisect_iters=40):
    """SPECTRA Soft Spectral Clipping with the threshold c solved per-pair
    per-step from a target rank-normalized energy κ.

    Pipeline:
      1. G_X = X X^T (r×r per pair — one bmm).
      2. λ_i = eigvalsh(G_X) (eigenvalues only, no eigenvectors).
      3. s_sq = λ / λ.max — pre-rescaled squared spectrum, max = 1.
      4. c = _solve_c_from_kappa_batched(s_sq, κ) — log-bisection in c.
      5. Apply existing MISR kernel with that per-pair c.

    Returns (H_c(X), c) where c is (N,) for diagnostic logging. No SVD;
    eigvalsh is launch-bound on small r×r at production scale, so this is
    intended as the upper-bound-on-quality probe before designing a refresh-
    schedule amortization. See `algorithm_tight_chord.md` §C.5 for the
    state-dependent interpretation of c.
    """
    if X.shape[-2] == 0 or X.shape[-1] == 0:
        return X.float(), torch.zeros(X.shape[:-2], device=X.device)
    Xf = X.float()
    tall = Xf.shape[-2] > Xf.shape[-1]
    if tall:
        Xf = Xf.transpose(-2, -1)
    orig_leading = Xf.shape[:-2]
    Xf_flat = Xf.reshape(-1, Xf.shape[-2], Xf.shape[-1])
    batch, r, d = Xf_flat.shape
    # Use the smaller-side gram (r×r) so eigvalsh stays on small matrices.
    G_X = torch.bmm(Xf_flat, Xf_flat.transpose(-2, -1))
    # PSD ⇒ eigvalsh returns ascending real eigenvalues. Add a tiny floor for
    # rank-deficient inputs (the post-§2.5-rescale path generally has a clean
    # top eigenvalue but the tail can be ≈ 0 in finite precision).
    lam = torch.linalg.eigvalsh(G_X).clamp_min(0.0)          # (batch, r)
    lam_max = lam.max(dim=-1, keepdim=True).values.clamp_min(eps)
    s_sq = lam / lam_max                                     # max-normalized to 1
    c = _solve_c_from_kappa_batched(s_sq, kappa,
                                    c_lo=c_lo, c_hi=c_hi, iters=bisect_iters)
    # Apply MISR with per-pair c. Untranspose was undone by reshape above;
    # _ssc_misr_batched handles its own tall-transpose, so pass Xf_flat as-is
    # (after our outer transpose).
    out_flat = _ssc_misr_batched(Xf_flat, c=c, nsteps=nsteps, eps=eps)
    out = out_flat.reshape(*orig_leading, *out_flat.shape[-2:])
    c_out = c.reshape(*orig_leading)
    return (out.transpose(-2, -1) if tall else out), c_out


def _stable_rank_c_from_kappa_batched(X, kappa, eps=1e-6,
                                      c_lo=1e-3, c_hi=1e3):
    """Cheap one-spike-plus-flat-tail SSC c estimate from stable rank.

    Assumes X is already in the chord-tight §2.5 convention with
    σ_max(X) ~= 1. The estimate replaces the full normalized spectrum by
    one spike at 1 plus a flat tail whose mean squared singular value is

        m = (r * μ - 1) / (r - 1),   μ = ||X||_F^2 / r.

    Solving the flat-tail κ equation gives

        c^2 = m * (1 - κ_tail) / (κ_tail - m),
        κ_tail = (r * κ - 1) / (r - 1).

    This is stateless and uses only a Frobenius-norm reduction. It deliberately
    does not warm-start or cache c, avoiding the kpar edge-ratchet failure mode.
    """
    if X.shape[-2] == 0 or X.shape[-1] == 0:
        return torch.zeros(X.shape[:-2], device=X.device)
    Xf = X.float()
    tall = Xf.shape[-2] > Xf.shape[-1]
    if tall:
        Xf = Xf.transpose(-2, -1)
    orig_leading = Xf.shape[:-2]
    Xf_flat = Xf.reshape(-1, Xf.shape[-2], Xf.shape[-1])
    N, r, _ = Xf_flat.shape
    device, dtype = Xf_flat.device, Xf_flat.dtype

    if r <= 1:
        return torch.full((*orig_leading,), float(c_hi),
                          device=device, dtype=dtype)

    mu = Xf_flat.square().sum(dim=(-2, -1)) / float(r)
    m_tail = ((float(r) * mu - 1.0) / float(r - 1)).clamp(
        float(eps), 1.0 - float(eps),
    )
    k_tail_value = (float(r) * float(kappa) - 1.0) / float(r - 1)
    k_tail = torch.full_like(m_tail, k_tail_value).clamp(
        float(eps), 1.0 - float(eps),
    )

    denom = (k_tail - m_tail).clamp_min(float(eps))
    c2 = m_tail * (1.0 - k_tail) / denom
    c = c2.sqrt().clamp(float(c_lo), float(c_hi))
    c = torch.where(k_tail <= m_tail + float(eps),
                    torch.full_like(c, float(c_hi)), c)
    c = torch.where(k_tail >= 1.0 - float(eps),
                    torch.full_like(c, float(c_lo)), c)
    c = torch.nan_to_num(
        c, nan=float(c_hi), posinf=float(c_hi), neginf=float(c_lo),
    ).clamp(float(c_lo), float(c_hi))
    return c.reshape(*orig_leading)


def _ssc_adaptive_stable_rank_batched(X, kappa, nsteps=10, eps=1e-12,
                                      c_lo=1e-3, c_hi=1e3):
    """SSC with c chosen by `_stable_rank_c_from_kappa_batched`."""
    c = _stable_rank_c_from_kappa_batched(
        X, kappa=kappa, c_lo=c_lo, c_hi=c_hi,
    )
    out = _ssc_misr_batched(X, c=c, nsteps=nsteps, eps=eps)
    return out, c


def _polar_retract(X, nsteps=5, eps=1e-7):
    """Polar retraction for near-orthonormal X (singular values already ≈ 1).

    Unlike `_newton_schulz`, does NOT pre-normalize by ‖X‖_F. The Frobenius
    normalization there divides σ by √min(d, r), which for tall (d≫r) inputs
    pushes σ far below NS's basin of attraction near 1 — five iterations only
    recover σ ≈ 0.97, leaving 3% orthogonality error.

    For Stiefel retraction U ← polar(U + dU) where dU is a small Stiefel-tangent
    perturbation, σ(U + dU) ≈ √(1 + ε) with ε ≈ ‖dU‖_F² / r ≪ 1 — already in
    NS's basin. Five quintic iterations drive the error to fp32 precision.

    Caller must guarantee σ(X) is in (0, √3]. For arbitrary X (Adam direction,
    raw gradient), use `_newton_schulz` instead.
    """
    X = X.float()
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    for _ in range(nsteps):
        X = 1.5 * X - 0.5 * X @ X.T @ X
    return X.T if tall else X


def _newton_schulz_hybrid_deepseek(X, total_steps=10, eps=1e-7):
    """
    DeepSeek-V4 hybrid Newton-Schulz (DeepSeek-V4 §2.4 Algorithm 1).

    Two-stage degree-5 polynomial iteration. First 8 of 10 steps use the
    aggressive Bernstein-style coefficients (3.4445, -4.7750, 2.0315) to
    drive σ rapidly toward 1 even from wide spread. Last 2 steps switch to
    conservative (2, -1.5, 0.5) which "stabilize singular values precisely
    at 1" once already close.

    For total_steps != 10, the split is 80%/20%.
    """
    X = X.float()
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    norm = X.norm() + eps
    X = X / norm
    n_aggressive = max(1, int(round(0.8 * total_steps)))
    n_refine = max(1, total_steps - n_aggressive)
    for coeffs in [(3.4445, -4.7750, 2.0315)] * n_aggressive + [(2.0, -1.5, 0.5)] * n_refine:
        a, b, c = coeffs
        # X_{k+1} = a·X + b·(X X^T) X + c·(X X^T)² X
        XX = X @ X.T
        X = a * X + (b * XX + c * XX @ XX) @ X
    return X.T if tall else X


def _polar_express_quintic_remez(l, u, max_iter=64, tol=1e-15):
    """Optimal odd-quintic minimax approximation to the constant function
    x → 1 over [l, u]. Returns (a, b, c) for p(x) = a·x + b·x³ + c·x⁵.
    Ported from Amsel et al. PolarExpress (arXiv:2505.16932) repo
    polar_express.py:optimal_quintic.
    """
    import numpy as np
    assert 0 <= l <= u
    if 1 - 5e-6 <= l / u:
        return (15 / 8) / u, (-10 / 8) / (u ** 3), (3 / 8) / (u ** 5)
    q = (3 * l + u) / 4
    r = (l + 3 * u) / 4
    E, old_E = float('inf'), None
    for _ in range(max_iter):
        old_E = E
        LHS = np.array([
            [l, l ** 3, l ** 5, 1],
            [q, q ** 3, q ** 5, -1],
            [r, r ** 3, r ** 5, 1],
            [u, u ** 3, u ** 5, -1],
        ])
        a, b, c, E = np.linalg.solve(LHS, np.ones(4))
        disc = 9 * b * b - 20 * a * c
        if disc < 0:
            break
        roots = (-3 * b + np.array([-1, 1]) * disc ** 0.5) / (10 * c)
        if np.any(roots < 0):
            break
        q, r = np.sqrt(roots)
        if old_E is not None and abs(old_E - E) < tol:
            break
    return float(a), float(b), float(c)


def _polar_express_compose_coeffs(l_init=1e-3, num_iters=10, safety_factor_eps=1e-2, cushion=0.02):
    """Generate per-iteration optimal coefficients for PolarExpress
    (arXiv:2505.16932). Coefficients map [l_init, 1] toward [1, 1] across
    num_iters degree-5 NS iterations. Computed once at module load."""
    u = 1.0
    l = float(l_init)
    safety_factor = 1 + safety_factor_eps
    coeffs = []
    for it in range(num_iters):
        a, b, c = _polar_express_quintic_remez(max(l, cushion * u), u)
        if cushion * u > l:
            pl = a * l + b * l ** 3 + c * l ** 5
            pu = a * u + b * u ** 3 + c * u ** 5
            rescaler = 2 / (pl + pu)
            a *= rescaler; b *= rescaler; c *= rescaler
        if it < num_iters - 1:
            a /= safety_factor; b /= safety_factor ** 3; c /= safety_factor ** 5
        coeffs.append((float(a), float(b), float(c)))
        l = a * l + b * l ** 3 + c * l ** 5
        u = 2 - l
    return coeffs


# Raw (pre-safety) PolarExpress fits from the reference optimal_composition
# (worst-case σ_min/σ_max ratio 1e-3, cushion 0.02). The horizon-aware helper
# below applies the 1.01 safety margin to every iteration except the last,
# reproducing the reference generator at num_iters=nsteps bit-for-bit.
_POLAR_EXPRESS_RAW = (
    (8.31968561540051, -23.85945031896673, 17.53144504181025),
    (4.123266419055485, -2.980709974760902, 0.5520797360741728),
    (3.9656114721772022, -2.941248486368672, 0.5589295013119786),
    (3.3312009004415994, -2.4980080275937966, 0.5111272954169234),
    (2.320007312889811, -1.6862169729967622, 0.42068027340235137),
    (1.8951443404954809, -1.2722050191923813, 0.377227344813122),
    (1.875006772051659, -1.250007524486259, 0.37500075245392533),
    (1.8750008025096776, -1.2500016050034328, 0.375000802493755),
    (1.8749954784656357, -1.249990956953079, 0.374995478487443),
    (1.8749954775662068, -1.2499909551542292, 0.3749954775880226),
)
_POLAR_EXPRESS_SAFETY = 1.01


def _polar_express_horizon_coeffs(nsteps):
    """First `nsteps` of the composed schedule with the safety margin applied
    to every iteration except the last (matches the reference generator run at
    num_iters=nsteps); iterations beyond the table pad with the asymptotic
    quintic."""
    take = list(_POLAR_EXPRESS_RAW[:nsteps])
    if len(take) < nsteps:
        take += [_POLAR_EXPRESS_RAW[-1]] * (nsteps - len(take))
    s = _POLAR_EXPRESS_SAFETY
    s3, s5 = s ** 3, s ** 5
    return [(a, b, c) if i == nsteps - 1 else (a / s, b / s3, c / s5)
            for i, (a, b, c) in enumerate(take)]


def _polar_express(X, nsteps=5, eps=1e-7):
    """PolarExpress orthogonalization (Amsel et al., arXiv:2505.16932) —
    REFERENCE rectangular implementation. Kept as the numeric baseline for
    `_polar_express_gram` unit tests; production callers should use the
    Gram form, which is mathematically equivalent and ~Nsteps× cheaper at
    rank r ≪ d.
    """
    X = X.float()
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    norm = X.norm() * 1.01 + eps
    X = X / norm
    coeffs = _polar_express_horizon_coeffs(nsteps)
    for a, b, c in coeffs:
        XX = X @ X.T
        X = a * X + (b * XX + c * XX @ XX) @ X
    return X.T if tall else X


def _polar_express_gram_batched(
    X,
    nsteps=5,
    eps=1e-7,
    dtype=torch.float32,
    safety_factor=1.05,
    restart_at=2,
    pre_norm="frob",
):
    """Batched Stabilized Gram-form PolarExpress (Dao 2026, Algorithm 3, with
    Amsel quintic Remez coefficients arXiv:2505.16932 in place of cubic Muon).
    Mirrors `_newton_schulz_gram_batched` but uses the degree-5 polynomial
    M_t = a_t I + b_t R + c_t R² with per-iter (a, b, c) from
    `_polar_express_horizon_coeffs`.

    Per Dao 2026 §"When to Restart: Polar Express Coefficients for Muon":
    Polar Express coefficients have larger per-iter growth (≈3.5) than
    cubic Muon (2.25), so the negative-eigenvalue blowup is faster. The
    paper recommends restart_at=2 and safety_factor=1.02–1.05 (more
    conservative end). We default to safety_factor=1.05 and restart_at=2,
    matching the paper's stability recommendation. At nsteps=5 the restart
    sits at iter 2; at nsteps=10 it still fires once at iter 2 then runs
    the remaining 8 iters from the restart point.

    Per-iter (in Gram space):
        R2 = R @ R                          (r,r matmul)
        M  = a I + b R + c R2               (elementwise)
        Q  ← M Q                            (r,r matmul)
        R  ← M R M                          (two r,r matmuls)
    Restart at iter τ: X_iter ← Q_τ · X_normed; reform R; reset Q ← I.
    Final: X_out = Q · X (last applied X iterate). One initial r²d matmul
    (X X^T) and at most two r²d matmuls for X-reconstruction (one per
    restart + final). fp32 throughout: Polar Express is sensitive enough
    that fp16 Gram NS needs MORE restarts; defer fp16 path until tested.

    Input X is (..., r, d) (or (..., d, r) — auto-transposed). Returns
    Q · X_normed in the original orientation. Pre-normalizes by Frobenius
    norm × safety_factor.
    """
    if X.shape[-2] == 0 or X.shape[-1] == 0:
        return X
    X = X.float()
    tall = X.shape[-2] > X.shape[-1]
    if tall:
        X = X.transpose(-2, -1)
    orig_leading = X.shape[:-2]
    X = X.reshape(-1, X.shape[-2], X.shape[-1])
    r = X.shape[-2]
    if pre_norm == "frob":
        norm = X.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1) + eps
        X_normed = X / (norm * safety_factor)
    elif pre_norm == "spec":
        smax = torch.linalg.matrix_norm(X, ord=2).unsqueeze(-1).unsqueeze(-1) + eps
        X_normed = X / (smax * safety_factor)
    elif pre_norm == "none":
        X_normed = X / safety_factor
    else:
        raise ValueError(f"pre_norm must be one of {{'frob','spec','none'}}, got {pre_norm!r}")

    iter_dtype = dtype
    X0_iter = X_normed.to(iter_dtype)
    coeffs = _polar_express_horizon_coeffs(nsteps)

    use_tf32_guard = (iter_dtype == torch.float32) and X.is_cuda
    prev_tf32_matmul = None
    if use_tf32_guard:
        prev_tf32_matmul = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False

    try:
        eye = torch.eye(r, dtype=iter_dtype, device=X0_iter.device)
        eye_b = eye.expand(*X0_iter.shape[:-2], r, r)
        R = X0_iter @ X0_iter.transpose(-2, -1)            # (..., r, r) PSD
        Q = eye_b.clone()
        for t, (a, b, c) in enumerate(coeffs, start=1):
            # Restart at iter τ (Dao Algorithm 3 step 8): re-form R from
            # the current X iterate, reset Q. Caps the exponential blowup
            # of any spurious negative eigenvalues of R at fp16/fp32 noise
            # floor. For polar_express the paper recommends τ=2.
            if restart_at is not None and t == restart_at + 1:
                X0_iter = Q @ X0_iter                      # (..., r, d)
                R = X0_iter @ X0_iter.transpose(-2, -1)    # (..., r, r)
                Q = eye_b.clone()
            R2 = R @ R                                     # (..., r, r)
            # M = a I + b R + c R2  (symmetric, commutes with R)
            M = (b * R) + (c * R2)
            M.diagonal(dim1=-2, dim2=-1).add_(a)
            new_Q = M @ Q                                  # (..., r, r)
            MR = M @ R                                     # (..., r, r)
            new_R = MR @ M                                 # (..., r, r) PSD
            Q = new_Q
            R = new_R
    finally:
        if use_tf32_guard:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul

    out_iter = Q @ X0_iter                                 # (..., r, d)
    out = out_iter.float()
    out = out.reshape(*orig_leading, *out.shape[-2:])
    return out.transpose(-2, -1) if tall else out


MSIGN_PRECISIONS = ("fp32", "fp16", "bf16", "fp16k")


def _polar_express_gram_multi(Xs, nsteps=5, dtype=torch.float32, safety_factor=1.05, restart_at=2,
                              precision="fp32", Ys=None, gram_norm_eps=None, gram_corr=None, gram_kernel=False,
                              restart_mode="d", grams_in=None, return_q=False):
    """`_polar_express_gram_batched(X, nsteps, pre_norm="none")` for every X in `Xs`
    (each (n_i, p_i, q_i), already normalized), with the r x r Gram-space iterations of
    all of them run as ONE batch: every X must share its small side r = min(p_i, q_i).
    Per matrix the arithmetic is the batched function's (Gram R = X Xᵀ, the same
    coefficients, the restart re-forms R from Q X, out = Q X); only the batch axis of the
    r x r products is longer. Returns the list of polar factors in the inputs' orientations.

    precision="fp32" (default): every product in `dtype` (fp32 with TF32 off). "fp16" / "bf16":
    `_polar_express_gram_multi_half` (half-precision GEMM operands, fp32 accumulation).

    Ys (optional, each shaped and scaled like its X): return Q_total Y instead of Q_total X0, i.e. msign(X) T for
    Y = X T (cw_fold_apply folds the unwhiten T into the output). The iteration, its restart and Q_total are
    those of the plain call; Q_total = Q_last Q_restart is formed in r x r space.

    gram_norm_eps (fp32 path only): the Xs (and Ys) are NOT normalized; each is taken as X / (‖X‖_F + eps), with
    ‖X‖_F² = tr(X Xᵀ) read off the first Gram, and the per-matrix scale c = 1 / ((‖X‖_F + eps) safety) applied to
    r x r quantities only (R = c² X Xᵀ, then c Q in every d-sized product) — no d-sized scaled copy of X or Y.

    gram_corr (needs Ys and gram_norm_eps; cw_lowp_gemms fold_zfree): one (V, W) per X, each (n_i, r, k) in the small-
    side orientation with V Wᵀ symmetric; the iterated matrix is then the Z with Z Zᵀ = X Xᵀ + V Wᵀ, never formed:
    the Gram is X Xᵀ + V Wᵀ and the restart's (Q X)(Q X)ᵀ + (Q V)(Q W)ᵀ. gram_kernel: form those Grams and the
    restart's Q X, Q V, Q W with the tf32x3 Triton kernels (lora_playground.kernels.gram) instead of torch products.

    restart_mode (with gram_corr): "d" (default) re-forms the restart Gram from the d-sized operands as above; "r" in
    r x r space, c² Q G Qᵀ from the first (unscaled) Gram G (tf32x3 kernel / torch), symmetrized; "none": no restart
    (the r x r recursion R <- M R M carries on from the first Gram).

    grams_in, return_q (cw_lowp_gemms fold_2pass; need gram_norm_eps and restart_mode 'r' / 'none'): grams_in is
    one precomputed first Gram per X (n_i, r, r) (the z-free fold's a aᵀ + P C2 Pᵀ, formed by
    `kernels.fold_2pass.pass1`), used instead of forming it from the Xs, which are then read only for their shapes
    and orientations; return_q returns, per X, Q_total with the 1 / ((‖X‖_F + eps) safety) scale folded in
    (n_i, r, r), instead of the output product, which the caller forms (`kernels.fold_2pass.pass2`)."""
    if grams_in is not None or return_q:
        if grams_in is None or not return_q or gram_norm_eps is None or restart_mode not in ("r", "none") \
                or precision != "fp32" or Ys is not None or gram_corr is not None:
            raise ValueError("grams_in / return_q go together, with gram_norm_eps, restart_mode 'r' / 'none', "
                             "fp32, and no Ys / gram_corr")
        if restart_mode == "none":
            restart_at = None
    if restart_mode not in ("d", "r", "none"):
        raise ValueError(f"restart_mode must be d, r or none, got {restart_mode!r}")
    if restart_mode != "d" and grams_in is None:
        if gram_corr is None:
            raise ValueError("restart_mode 'r' / 'none' is the gram_corr path's option")
        if restart_mode == "none":
            restart_at = None
    if gram_norm_eps is not None and precision != "fp32":
        raise ValueError("gram_norm_eps is the fp32 path's option")
    if gram_corr is not None and (Ys is None or gram_norm_eps is None):
        raise ValueError("gram_corr needs Ys and gram_norm_eps")
    if precision != "fp32":
        return _polar_express_gram_multi_half(Xs, nsteps=nsteps, safety_factor=safety_factor,
                                              restart_at=restart_at, precision=precision, Ys=Ys)
    X0s, talls = [], []
    sf = None if gram_norm_eps is not None else safety_factor   # gram_norm_eps: safety goes into the r x r scale
    for X in Xs:
        X = X.float()
        tall = X.shape[-2] > X.shape[-1]
        Xo = X.transpose(-2, -1) if tall else X
        X0s.append(Xo / sf if sf is not None else Xo)
        talls.append(tall)
    X0s = [x.to(dtype) for x in X0s]
    Y0s = (None if Ys is None else
           [((Y.float().transpose(-2, -1) if tall else Y.float()) / (sf if sf is not None else 1.0)).to(dtype)
            for Y, tall in zip(Ys, talls)])
    Qacc = None
    r = X0s[0].shape[-2]
    if any(x.shape[-2] != r for x in X0s):
        raise ValueError("_polar_express_gram_multi needs a common small side")
    sizes = [x.shape[0] for x in X0s]
    coeffs = _polar_express_horizon_coeffs(nsteps)
    VW = None if gram_corr is None else [(v.to(dtype), w.to(dtype)) for v, w in gram_corr]
    _k_bmm = _k_gram = None     # bound before the closures below: dynamo cannot trace a read of an unset cell
    if gram_kernel:
        from lora_playground.kernels.gram import bmm as _k_bmm, gram_corr as _k_gram

    def grams(xs):
        if grams_in is not None:
            return torch.cat([g.to(dtype) for g in grams_in])
        if VW is None:
            return torch.cat([x @ x.transpose(-2, -1) for x in xs])
        if gram_kernel:
            return torch.cat([_k_gram(x, v, w) for x, (v, w) in zip(xs, VW)])
        return torch.cat([x @ x.transpose(-2, -1) + v @ w.transpose(-2, -1) for x, (v, w) in zip(xs, VW)])

    # LORA_MSIGN_TF32=1 (diagnostic): skip the TF32-off guard. torch 2.7's compiled step ignores it at replay (its
    # msign runs TF32 in production); torch >= 2.9 honours it, so the same code runs IEEE fp32 msign there.
    use_tf32_guard = (dtype == torch.float32) and X0s[0].is_cuda and os.environ.get("LORA_MSIGN_TF32") != "1"
    prev_tf32_matmul = None
    if use_tf32_guard:
        prev_tf32_matmul = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        eye_b = torch.eye(r, dtype=dtype, device=X0s[0].device).expand(sum(sizes), r, r)
        R = grams(X0s)
        G0 = R
        cx = cy = None              # gram_norm_eps: per-matrix scale of X0s (until the restart) and of Y0s
        if gram_norm_eps is not None:
            tr = R.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(0)
            cx = cy = (1.0 / ((tr.sqrt() + gram_norm_eps) * safety_factor)).view(-1, 1, 1)
            R = R * cx.square()
        _probe = (_RESTART_PROBE is not None and gram_corr is not None and grams_in is None
                  and not torch.compiler.is_compiling())
        if _probe:
            _restart_probe(X0s, VW, G0, cx, coeffs, restart_at if restart_at is not None else 2, gram_kernel)
        Q = eye_b.clone()
        for t, (a, b, c) in enumerate(coeffs, start=1):
            if restart_at is not None and t == restart_at + 1 and restart_mode == "r":
                Qs = Q * cx
                if gram_kernel:
                    R = _k_bmm(_k_bmm(Qs, G0), Qs.transpose(-2, -1))
                else:
                    R = (Qs @ G0) @ Qs.transpose(-2, -1)
                R = 0.5 * (R + R.transpose(-2, -1))
                cx = None
                Qacc = Q if Qacc is None else Q @ Qacc
                Q = eye_b.clone()
            elif restart_at is not None and t == restart_at + 1:
                Qs = Q if cx is None else Q * cx
                if gram_kernel:
                    X0s = [_k_bmm(q, x) for q, x in zip(Qs.split(sizes), X0s)]
                else:
                    X0s = [q @ x for q, x in zip(Qs.split(sizes), X0s)]
                if VW is not None:
                    VW = [((_k_bmm(q, v), _k_bmm(q, w)) if gram_kernel else (q @ v, q @ w))
                          for q, (v, w) in zip(Qs.split(sizes), VW)]
                cx = None                                   # the restart's X0 carries the scale
                R = grams(X0s)
                if Y0s is not None:
                    Qacc = Q if Qacc is None else Q @ Qacc
                Q = eye_b.clone()
            R2 = R @ R
            M = (b * R) + (c * R2)
            M.diagonal(dim1=-2, dim2=-1).add_(a)
            new_Q = M @ Q
            MR = M @ R
            R = MR @ M
            Q = new_Q
        if (Y0s is not None or return_q) and Qacc is not None:
            Q = Q @ Qacc
        if (Y0s is not None or return_q) and cy is not None:
            Q = Q * cy
        elif Y0s is None and cx is not None:            # no restart ran: X0s still unscaled
            Q = Q * cx
    finally:
        if use_tf32_guard:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul
    if return_q:
        return list(Q.split(sizes))
    outs = []
    for q, x, tall in zip(Q.split(sizes), X0s if Y0s is None else Y0s, talls):
        o = (q @ x).float()
        outs.append(o.transpose(-2, -1) if tall else o)
    return outs


_RESTART_PROBE = os.environ.get("LORA_RESTART_PROBE")     # diagnostic: JSON-lines path (eager steps only)


def _restart_probe(X0s, VW, G0, cx, coeffs, restart_at, gram_kernel):
    """LORA_RESTART_PROBE (diagnostic, eager): per matrix of a gram_corr msign call, the restart Gram c² Q G Qᵀ as the
    three restart modes form it, against fp64 with the SAME Q (Q from the fp32 iteration at the current TF32 setting):
    d-space (Q X)(Q X)ᵀ + (Q V)(Q W)ᵀ, r-space Q G Qᵀ (kernel/torch), and no restart (the fp32 R <- M R M recursion
    after restart_at steps). Also the reference's smallest eigenvalue over its largest and each arm's."""
    import json
    sizes = [x.shape[0] for x in X0s]
    G64 = torch.cat([x.double() @ x.double().transpose(-2, -1) + v.double() @ w.double().transpose(-2, -1)
                     for x, (v, w) in zip(X0s, VW)])
    r = G0.shape[-1]
    eye = torch.eye(r, dtype=G0.dtype, device=G0.device).expand_as(G0)
    R = G0 * cx.square()
    Q = eye.clone()
    for a, b, c in coeffs[:restart_at]:
        M = b * R + c * (R @ R)
        M.diagonal(dim1=-2, dim2=-1).add_(a)
        Q = M @ Q
        R = (M @ R) @ M
    Qs = Q * cx
    ref = Qs.double() @ G64 @ Qs.double().transpose(-2, -1)
    arms = {"none_fp32": R}
    if gram_kernel:
        from lora_playground.kernels.gram import bmm, gram_corr
        xs = [bmm(q, x) for q, x in zip(Qs.split(sizes), X0s)]
        arms["d_space"] = torch.cat([gram_corr(x, bmm(q, v), bmm(q, w))
                                     for x, q, (v, w) in zip(xs, Qs.split(sizes), VW)])
        Rr = bmm(bmm(Qs, G0), Qs.transpose(-2, -1))
        arms["r_space_tf32x3"] = 0.5 * (Rr + Rr.transpose(-2, -1))
    prev = torch.backends.cuda.matmul.allow_tf32
    for tf in (False, True):
        torch.backends.cuda.matmul.allow_tf32 = tf
        Rr = (Qs @ G0) @ Qs.transpose(-2, -1)
        arms["r_space_" + ("tf32" if tf else "ieee")] = 0.5 * (Rr + Rr.transpose(-2, -1))
    torch.backends.cuda.matmul.allow_tf32 = prev
    ev_ref = torch.linalg.eigvalsh(ref)
    rec = {"n": int(G0.shape[0]), "r": r, "tf32_now": bool(prev),
           "ref_min_eig_rel_min": (ev_ref[:, 0] / ev_ref[:, -1]).min().item()}
    nrm = ref.flatten(1).norm(dim=1)
    for k, v in arms.items():
        e = ((v.double() - ref).flatten(1).norm(dim=1) / nrm)
        ev = torch.linalg.eigvalsh(0.5 * (v.double() + v.double().transpose(-2, -1)))
        rec[k] = {"relerr_max": e.max().item(), "relerr_med": e.median().item(),
                  "min_eig_rel_min": (ev[:, 0] / ev[:, -1]).min().item(), "n_indefinite": int((ev[:, 0] <= 0).sum())}
    with open(_RESTART_PROBE, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _polar_express_gram_multi_half(Xs, nsteps=5, safety_factor=1.05, restart_at=2, precision="fp16", Ys=None):
    """`_polar_express_gram_multi` with every matrix product's OPERANDS in half precision
    (fp16 or bf16) and its accumulation in fp32 (cuBLAS half GEMMs accumulate in fp32; the
    product is rounded to half once, then upcast). The elementwise polynomial
    M = a I + b R + c R², the symmetrization of R and the output are fp32. Same coefficients,
    restart and orientation handling as the fp32 path (Gram NS, Dao 2026, Algorithm 3):

        X0 = h(X / safety),  R = f(X0 X0ᵀ),  Q = I
        t = 1..nsteps:  [t = restart_at + 1: X0 = h(Q X0), R = f(X0 X0ᵀ), Q = I]
                        M = a I + b R + c f(R R),  Q = f(M Q),  R = sym(f(f(M R) M))
        out = f(Q X0)

    h = round to half, f(.) = half-operand product upcast to fp32, sym(R) = (R + Rᵀ)/2.
    The restart is load-bearing: a half-rounded Gram carries spurious eigenvalues that the
    R <- M R M recursion amplifies, and re-forming R from the current iterate resets them.
    Measured on the Llama-3.2-1B r256 step-562 momenta (scripts/bench/msign_shared_routine.py):
    at fp16 the output agrees with the fp32 path at the same nsteps to cos >= 0.99996 per
    factor; without the restart the worst factor falls to cos 0.96; bf16 (7-bit mantissa vs
    fp16's 10) is ~8x further from fp32 (worst cos 0.9977). Inputs are Frobenius-normalized
    by the caller (entries <= 1), so fp16's range is not binding."""
    if precision not in ("fp16", "bf16"):
        raise ValueError(f"precision must be one of {MSIGN_PRECISIONS}, got {precision!r}")
    h = torch.float16 if precision == "fp16" else torch.bfloat16

    def f(a, b):
        return (a.to(h) @ b.to(h)).float()

    X0s, talls = [], []
    for X in Xs:
        X = X.float()
        tall = X.shape[-2] > X.shape[-1]
        X0s.append(((X.transpose(-2, -1) if tall else X) / safety_factor).to(h))
        talls.append(tall)
    r = X0s[0].shape[-2]
    if any(x.shape[-2] != r for x in X0s):
        raise ValueError("_polar_express_gram_multi needs a common small side")
    sizes = [x.shape[0] for x in X0s]
    coeffs = _polar_express_horizon_coeffs(nsteps)
    Y0s = (None if Ys is None else
           [((Y.float().transpose(-2, -1) if tall else Y.float()) / safety_factor) for Y, tall in zip(Ys, talls)])
    Qacc = None

    def gram(xs):
        R = torch.cat([(x @ x.transpose(-2, -1)).float() for x in xs])
        return 0.5 * (R + R.transpose(-2, -1))

    eye_b = torch.eye(r, dtype=torch.float32, device=X0s[0].device).expand(sum(sizes), r, r)
    R = gram(X0s)
    Q = eye_b.clone()
    for t, (a, b, c) in enumerate(coeffs, start=1):
        if restart_at is not None and t == restart_at + 1:
            X0s = [(q.to(h) @ x) for q, x in zip(Q.split(sizes), X0s)]
            R = gram(X0s)
            if Y0s is not None:
                Qacc = Q if Qacc is None else f(Q, Qacc)
            Q = eye_b.clone()
        M = (b * R) + (c * f(R, R))
        M.diagonal(dim1=-2, dim2=-1).add_(a)
        Q = f(M, Q)
        R = f(f(M, R), M)
        R = 0.5 * (R + R.transpose(-2, -1))
    outs = []
    if Y0s is not None:     # Q_total Y: Y is not normalized to entries <= 1, so this product stays fp32
        Q = Q if Qacc is None else f(Q, Qacc)
        for q, y, tall in zip(Q.split(sizes), Y0s, talls):
            o = q @ y
            outs.append(o.transpose(-2, -1) if tall else o)
        return outs
    for q, x, tall in zip(Q.split(sizes), X0s, talls):
        o = (q.to(h) @ x).float()
        outs.append(o.transpose(-2, -1) if tall else o)
    return outs


def msign_gram_shared(Zs, nsteps, precision="fp32", eps=1e-8, Ys=None, kernel=None, gram_corr=None,
                      gram_kernel=False, restart_mode="d", grams_in=None, return_q=False, restart_h2=False):
    """The shared msign of the Nystrom recipe (`CurvatureWhitenLoRA._polar_pair`) and of DiMuon under
    `dimuon_msign="gram"`: each Z in `Zs` ((n_i, p_i, q_i), common small side) Frobenius-normalized per matrix,
    Z / (‖Z‖_F + eps), then one `_polar_express_gram_multi` call (module global, so the
    `enable_kernel_compile` rebinding applies). Returns fp32 polar factors in the inputs' orientations.
    Ys (optional, one per Z, same shape): return msign(Z) T for Y = Z T (scaled by the same 1 / (‖Z‖_F + eps)).
    The recipe's cw_fold_apply calls this with Y = a R̂^-1 for Z = a R̂^-1/2; DiMuon under dimuon_msign="gram"
    calls it without Ys: one routine, one iteration, for both.
    precision="fp16k": the same iteration with fp16 storage between products and fused Triton kernels
    (`kernels.gram_polar.polar_express_gram_fp16k`); `kernel` is the tl.dot capability decided outside traced code
    (None: decided here, for eager callers).
    gram_corr, gram_kernel (fp32 only): see `_polar_express_gram_multi` (cw_lowp_gemms fold_zfree passes Zs = a).
    grams_in, return_q (fp32 and fp16k): see `_polar_express_gram_multi` (cw_lowp_gemms fold_2pass); fp16k:
    `kernels.gram_polar.polar_express_gram_fp16k` (restart_mode 'r' only); restart_h2 (fp16k only): its
    r-space restart products as fp16 head/tail products (`kernels.gram.bmm_h2`)."""
    if restart_h2 and precision != "fp16k":
        raise ValueError("restart_h2 is the fp16k path's option")
    if precision == "fp16k":
        if gram_corr is not None:
            raise ValueError("gram_corr is the fp32 path's option")
        from lora_playground.kernels.gram_polar import polar_express_gram_fp16k
        if grams_in is not None and restart_mode != "r":
            raise ValueError("fp16k with grams_in restarts in r x r space (restart_mode 'r')")
        return polar_express_gram_fp16k(list(Zs), _polar_express_horizon_coeffs(nsteps), restart_at=2, eps=eps,
                                        safety_factor=1.05, Ys=None if Ys is None else list(Ys), kernel=kernel,
                                        grams_in=None if grams_in is None else list(grams_in), return_q=return_q,
                                        restart_h2=restart_h2)
    if precision == "fp32":     # the norm from the first Gram's trace, the scale on r x r factors (no d-sized copy)
        return _polar_express_gram_multi(list(Zs), nsteps=nsteps, dtype=torch.float32, precision=precision,
                                         Ys=None if Ys is None else list(Ys), gram_norm_eps=eps,
                                         gram_corr=gram_corr, gram_kernel=gram_kernel, restart_mode=restart_mode,
                                         grams_in=grams_in, return_q=return_q)
    if gram_corr is not None or grams_in is not None:
        raise ValueError("gram_corr is the fp32 path's option")
    nrm = [Z.flatten(1).norm(dim=1).view(-1, 1, 1) + eps for Z in Zs]
    Xs = [Z / n for Z, n in zip(Zs, nrm)]
    Y = None if Ys is None else [Yi / n for Yi, n in zip(Ys, nrm)]
    return _polar_express_gram_multi(Xs, nsteps=nsteps, dtype=torch.float32, precision=precision, Ys=Y)


def _polar_express_gram(X, nsteps=5, eps=1e-7):
    """Non-batched alias for `_polar_express_gram_batched` — handles 2D
    input by adding/removing a singleton batch dim. Kept for parity with
    the rectangular `_polar_express` signature."""
    if X.dim() == 2:
        return _polar_express_gram_batched(X.unsqueeze(0), nsteps=nsteps, eps=eps).squeeze(0)
    return _polar_express_gram_batched(X, nsteps=nsteps, eps=eps)


def gram_ns_inv_sqrt(S, nsteps=8, eps=1e-4, eps_relative=False, restart_at=2,
                     safety_factor=1.05):
    """Batched (S + δ_eff·I)^{-1/2} for SPD S: (..., r, r) via Gram Newton–Schulz
    with the polar map's OWN Polar-Express schedule (`_polar_express_horizon_coeffs`).

    Gram NS (Zhang/Amsel/Chen/Dao 2026, Alg 2): with R_0 = S_normed, Q_0 = I, and the
    degree-5 polynomial M_t = a_t I + b_t R + c_t R²,  Q <- M_t Q,  R <- M_t R M_t,
    drives R -> I and Q -> S_normed^{-1/2}. One coefficient family for the polar map
    AND the inverse-sqrt — no second hyperparameter surface.

    The small-side Shampoo inverse-sqrt option for `CurvatureWhitenLoRA`
    (`precond_method="gram_ns"`). Benchmarked in
    `lora_playground/bench/inverse_sqrt_candidates.py` + `docs/notes/inverse_sqrt_variant_plan.md`:
    matches eigh accuracy (rel_p99 ~1e-4) and converges in 8 iters vs the coupled-
    Iannazzo `spd_inv_sqrt_higham_batched`'s 16 (degree-5 Remez). The isolated-call
    cost is far below a cold batched eigh, but the `eigh` path (the FORMER production
    default; production is now `gram_ns`) AMORTIZES a warm QR eigenbasis refresh
    1-in-`precond_refresh_every` — the only path on which that knob does anything,
    since `gram_ns` refreshes every step — so the honest end-to-end
    `optimizer.step()` comparison is ~wall-PARITY at the production cadence (gram_ns
    slightly faster at r256, slightly slower at r64; both <1% of the full step at
    production batch — docs/notes/inverse_sqrt_variant_plan.md). The real value is
    exact `S^{-1/2}` every step (no 10-step-stale eigenbasis), eigh-free (no cuSOLVER),
    and dropping the refresh-cadence knob — at wall-parity, not a speedup. MUST run in
    fp32: bf16 blows up at the δ-floor (cond≈1/δ) via the Dao spurious-negative-
    eigenvalue failure — the r×r matrices are tiny, so fp32 is cheap and correct.

    Normalization is load-bearing: divide the (damped) Gram by tr(S)·safety² (==
    `_polar_express_gram_batched` pre_norm="frob": Frobenius-of-factor² = trace-of-Gram),
    NOT by tight λ_max. λ_max-norm pins the top eigenvalue at 1 with no headroom, the
    aggressive first Remez coeff overshoots, and R<-MRM squares it into a blowup.

    eps_relative: damp by δ·λ_max(S) (caps effective cond at ~1/δ) instead of absolute δ.
    restart_at: re-anchor R <- Q R0 Qᵀ after iter τ to cap spurious-eigenvalue growth.
    """
    from .spectral import lambda_max_power_iter_psd_batched
    S = 0.5 * (S + S.transpose(-2, -1))
    n = S.shape[-1]
    dev, dt = S.device, S.dtype
    eye = torch.eye(n, dtype=dt, device=dev).expand_as(S)

    lam_max, _ = lambda_max_power_iter_psd_batched(S, n_iters=8)
    lam = lam_max.reshape(*lam_max.shape[: S.dim() - 2], 1, 1)
    eps_eff = (eps * lam).clamp_min(1e-12) if eps_relative else torch.as_tensor(
        float(eps), device=dev, dtype=dt)
    S_d = S + eps_eff * eye
    tr = S_d.diagonal(dim1=-2, dim2=-1).sum(-1).reshape(*lam.shape).clamp_min(1e-30)
    scale = tr * (safety_factor ** 2)          # S_d = scale·R0  =>  S_d^{-1/2} = Q/√scale
    R0 = S_d / scale                           # λ_max(R0) ≤ 1/safety² (headroom)

    coeffs = _polar_express_horizon_coeffs(nsteps)

    R = R0.clone()
    Q = eye.clone()
    use_tf32_guard = (dt == torch.float32) and S.is_cuda
    prev_tf32 = None
    if use_tf32_guard:
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for t, (a, b, c) in enumerate(coeffs, start=1):
            if restart_at is not None and t == restart_at + 1:
                R = Q @ R0 @ Q.transpose(-2, -1)
                R = 0.5 * (R + R.transpose(-2, -1))
            R2 = R @ R
            M = (b * R) + (c * R2)
            M.diagonal(dim1=-2, dim2=-1).add_(a)
            Q = M @ Q
            R = M @ R @ M
            R = 0.5 * (R + R.transpose(-2, -1))
    finally:
        if use_tf32_guard:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return Q / scale.sqrt()


def enable_kernel_compile():
    """torch.compile the protagonist's compute-bound spectral leaves (PolarExpress
    polar + gram-NS inverse-sqrt) with dynamic shapes, so the LoRA shape groups
    share one compile. Call once before training — wired to train.py ``--compile``.
    ~14% off the optimizer step at r=256, no accuracy change, no env vars. The
    bandwidth-bound power-iters are intentionally left uncompiled."""
    global _polar_express_gram_batched, _polar_express_gram_multi, gram_ns_inv_sqrt
    _polar_express_gram_batched = torch.compile(
        _polar_express_gram_batched, dynamic=True, fullgraph=False)
    _polar_express_gram_multi = torch.compile(
        _polar_express_gram_multi, dynamic=True, fullgraph=False)
    gram_ns_inv_sqrt = torch.compile(
        gram_ns_inv_sqrt, dynamic=True, fullgraph=False)


class MuonLoRA(Optimizer):
    """
    MuonLoRA: momentum + Newton-Schulz orthogonalization for LoRA factors.

    Update rule per LoRA pair A ∈ ℝ^{r×d_in}, B ∈ ℝ^{d_out×r}:
        m_A ← β m_A + (1−β) G_A
        m_B ← β m_B + (1−β) G_B
        A   ← A − lr · D(m_A)
        B   ← B − m·lr · D(m_B)
    where D = NS when ns_steps > 0 (orthogonalizing direction; canonical Muon),
    and D = identity when ns_steps == 0 (raw momentum SGD; Tier-2 sanity check
    isolating the contribution of the orthogonalization itself).

    The lr_b_multiplier (m above) plays the LoRA+ role for Muon: PEFT inits
    B=0, so B's update needs to grow faster than A's to make the linearized
    weight update ΔW ≈ (α/r)(B·δA + δB·A) effective early in training. m=1
    recovers vanilla Muon.
    """
    def __init__(self, model, lr=3e-4, beta=0.95, ns_steps=5, adapter_name=None,
                 lr_b_multiplier=1.0, polar_method="ns"):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        if polar_method not in ("ns", "polar_express"):
            raise ValueError(f"MuonLoRA polar_method must be 'ns' or 'polar_express', got {polar_method!r}")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.beta = beta
        self.ns_steps = ns_steps
        self.lr_b_multiplier = lr_b_multiplier
        self.polar_method = polar_method
        self.pair_state = {
            i: {
                "m_A": torch.zeros_like(A, dtype=torch.float32),
                "m_B": torch.zeros_like(B, dtype=torch.float32),
            }
            for i, (A, B) in enumerate(pairs)
        }

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("MuonLoRA requires gradients on both A and B.")
            state = self.pair_state[i]
            gA = A.grad.float()
            gB = B.grad.float()
            state["m_A"].mul_(self.beta).add_(gA, alpha=1 - self.beta)
            state["m_B"].mul_(self.beta).add_(gB, alpha=1 - self.beta)
            if self.ns_steps > 0:
                ortho = _polar_express if self.polar_method == "polar_express" else _newton_schulz
                dA = ortho(state["m_A"], self.ns_steps)
                dB = ortho(state["m_B"], self.ns_steps)
            else:
                dA = state["m_A"]
                dB = state["m_B"]
            A.add_((-lr * dA).to(dtype=A.dtype, device=A.device))
            B.add_((-self.lr_b_multiplier * lr * dB).to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()


class ProductMuonLoRA(Optimizer):
    """
    ProductMuonLoRA: Muon on the merged-weight gradient projected onto the LoRA
    subspace, then Sylvester-recovered into factor updates.

    Mathematically (theory doc lemma at line 622, identity at line 660):
        ΔW = polar(Ĝ) · V_A V_A^T
    where Ĝ ∈ ℝ^{d_out × d_in} is the merged-weight gradient and V_A V_A^T is
    the orthogonal projector onto the row-space of A. Equivalent rank-r
    representation in terms of available factor gradients:
        Ĝ V_A V_A^T = (r/α) · ∇_B · (A A^T + δI)^{-1} · A
    (gauge-invariant under A → R A, B → B R^{-1} for any invertible R, since
    A A^T transforms as R A A^T R^T and the R cancels).

    Per pair, per step:
      1. EMA-momentum the *merged-direction* proxy
             D_t = (1/scale) · m_B · (A A^T + δI)^{-1} · A      (rank ≤ r, gauge-invariant)
      2. Apply NS to D_t in factored form (the rank-r thin SVD: QR(m_B) and
         QR((solve_spd(SA, A))^T), then NS the small r × r core).
      3. Sylvester-recover (δA, δB) such that B δA + δB A = -lr · NS(D_t).
         Reuses the exact path from AdamLinLoRA.

    The ∇_A-channel is *not* used to construct D — it would re-introduce
    gauge-dependence (B^T G doesn't have a clean gauge transform when
    composed with B m_A). At B=0 init, ∇_A is also zero on the relevant
    component, so dropping it costs nothing early; later, ∇_B carries the
    full merged-gradient signal.

    The lr_b_multiplier provides LoRA+ asymmetry — orthogonal to the
    geometric correctness above, addresses the H1 (B=0 init) hypothesis.
    """
    def __init__(self, model, lr=3e-4, beta=0.95, ns_steps=5, alpha=16, rank=16,
                 delta=1e-6, adapter_name=None, lr_b_multiplier=1.0):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.beta = beta
        self.ns_steps = ns_steps
        self.alpha = alpha
        self.rank = rank
        self.scale = alpha / rank
        self.delta = delta
        self.lr_b_multiplier = lr_b_multiplier
        self.pair_state = {
            i: {
                # Momentum tracks the gauge-invariant merged-direction proxy D
                # rather than raw factor gradients — this keeps the EMA itself
                # gauge-invariant under A → R A.
                "m_D": None,  # lazy-init at first step (need d_out, d_in)
            }
            for i, _ in enumerate(pairs)
        }

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("ProductMuonLoRA requires gradients on both A and B.")
            state = self.pair_state[i]
            gB = B.grad.float()                                # (d_out, r)
            A_f = A.detach().float()                           # (r, d_in)
            B_f = B.detach().float()                           # (d_out, r)

            # Build the gauge-invariant rank-r merged direction in factored form:
            #     D = m_B_left · Z   where Z = (A A^T + δI)^{-1} A ∈ (r, d_in).
            # Stash m_B_left = gB; momentum is on (m_B_left, Z) jointly via
            # tracking the rank-r D itself in factored form. For simplicity and
            # correctness, we EMA-update the d_out × r left factor (gB) while
            # recomputing Z each step (it depends on current A, which moves).
            SA = spdify(A_f @ A_f.T, self.delta)               # (r, r)
            Z = solve_spd(SA, A_f)                             # (r, d_in)

            # Track the merged-direction proxy D = (1/scale) gB Z. Momentum on
            # gB (a gauge-invariant quantity in the column-space-of-B sense).
            # NB: at B=0 init, gB is the only signal — exactly right.
            inv_scale = 1.0 / self.scale
            m_left = state.get("m_left")
            if m_left is None:
                m_left = torch.zeros_like(gB, dtype=torch.float32)
                state["m_left"] = m_left
            m_left.mul_(self.beta).add_(gB, alpha=1 - self.beta)
            left = inv_scale * m_left                          # (d_out, r)
            right = Z                                          # (r, d_in)

            # NS on the rank-r product `left @ right` via thin QR + small NS.
            Q_L, R_L = torch.linalg.qr(left, mode="reduced")          # (d_out, r), (r, r)
            Q_R, R_R = torch.linalg.qr(right.T, mode="reduced")       # (d_in, r),  (r, r)
            C = R_L @ R_R.T                                            # (r, r)
            if self.ns_steps > 0:
                C_ns = _newton_schulz(C, self.ns_steps)
            else:
                C_ns = C
            # Target merged direction U = Q_L · C_ns · Q_R^T (rank ≤ r).

            # Recover (δA, δB) by AdamLinLoRA's Sylvester least-squares:
            #   want B δA + δB A = -lr · U  (linearized merged-weight prox).
            # Compute grad-equivalents without forming U as a (d_out × d_in) matrix:
            BtQ_L = B_f.T @ Q_L                                # (r, r)
            QR_tAt = Q_R.T @ A_f.T                             # (r, r)
            grad_A_eq = (BtQ_L @ C_ns) @ Q_R.T                 # (r, d_in)
            grad_B_eq = Q_L @ (C_ns @ QR_tAt)                  # (d_out, r)

            SB = spdify(B_f.T @ B_f, self.delta)               # (r, r)
            RHS = -(grad_A_eq @ A_f.T)                         # (r, r)
            K = solve_sylvester(SB, SA, RHS)                   # (r, r)
            termB = grad_B_eq + B_f @ K                        # (d_out, r)
            precond_B = solve_spd(SA, termB.T).T               # (d_out, r)
            termA = grad_A_eq + K @ A_f                        # (r, d_in)
            precond_A = solve_spd(SB, termA)                   # (r, d_in)

            A.add_((-lr * precond_A).to(dtype=A.dtype, device=A.device))
            B.add_((-self.lr_b_multiplier * lr * precond_B).to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()


class AdamMuonLoRA(Optimizer):
    """
    AdamMuonLoRA (Tier 4): Newton-Schulz applied to Adam's preconditioned
    direction m̂/(√v̂+ε) instead of raw momentum. Decouples diagonal
    preconditioning (Adam) from spectral capping (Muon). Per LoRA factor
    independently — this is the cheap analog of AdamLinLoRA in Muon space.
    """
    def __init__(self, model, lr=3e-4, betas=(0.9, 0.999), eps=1e-8, ns_steps=5,
                 adapter_name=None, lr_b_multiplier=1.0):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.ns_steps = ns_steps
        self.lr_b_multiplier = lr_b_multiplier
        self.pair_state = {
            i: {
                "m_A": torch.zeros_like(A, dtype=torch.float32),
                "v_A": torch.zeros_like(A, dtype=torch.float32),
                "m_B": torch.zeros_like(B, dtype=torch.float32),
                "v_B": torch.zeros_like(B, dtype=torch.float32),
                "step": 0,
            }
            for i, (A, B) in enumerate(pairs)
        }

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("AdamMuonLoRA requires gradients on both A and B.")
            state = self.pair_state[i]
            state["step"] += 1
            t = state["step"]
            gA = A.grad.float()
            gB = B.grad.float()
            state["m_A"].mul_(self.beta1).add_(gA, alpha=1 - self.beta1)
            state["m_B"].mul_(self.beta1).add_(gB, alpha=1 - self.beta1)
            state["v_A"].mul_(self.beta2).addcmul_(gA, gA, value=1 - self.beta2)
            state["v_B"].mul_(self.beta2).addcmul_(gB, gB, value=1 - self.beta2)
            bc1 = 1 - self.beta1 ** t
            bc2 = 1 - self.beta2 ** t
            adam_A = (state["m_A"] / bc1) / ((state["v_A"] / bc2).sqrt() + self.eps)
            adam_B = (state["m_B"] / bc1) / ((state["v_B"] / bc2).sqrt() + self.eps)
            if self.ns_steps > 0:
                dA = _newton_schulz(adam_A, self.ns_steps)
                dB = _newton_schulz(adam_B, self.ns_steps)
            else:
                dA = adam_A
                dB = adam_B
            A.add_((-lr * dA).to(dtype=A.dtype, device=A.device))
            B.add_((-self.lr_b_multiplier * lr * dB).to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()


class AdamOrthogonalCoreLoRA(Optimizer):
    """
    Orthogonal-core LoRA optimizer (UCV^T).

    Spec: docs/notes/polar_product/orthogonal_core_lora_2026_05_03.md.

    Per training step on triples (U, C, V):
      1. Project subspace gradients to the Stiefel tangent at U, V:
             gU ← (I - U U^T) gU,   gV ← (I - V V^T) gV.
      2. Adam EMA on (m_U, v_U), (m_C, v_C), (m_V, v_V) with bias correction;
         get u_U, u_C, u_V.
      3. Polar (Newton-Schulz) on u_U, u_V; RMS-match scaling
             dU = -lr * (||u_U||_F / (||P_U||_F + eps)) * P_U.
         Plain Adam step on the core: dC = -lr * u_C.
      4. Retract via NS polar: U ← polar(U + dU), V ← polar(V + dV);
         additive on core: C ← C + dC.

    No Picard loop, no k hyperparameter, no core remix coefficient.

    Weight decay (decoupled, AdamW-style) applied to C only — U, V live on
    the Stiefel manifold and shouldn't be shrunk.
    """

    def __init__(self, model, lr=3e-4, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.0, ns_steps=5):
        triples = collect_ucv_triples(model)
        if not triples:
            raise ValueError(
                "No UCV (U, C, V) triples found on model. Did you call "
                "inject_ucv_adapters() before building the optimizer?"
            )
        params = [p for U, C, V in triples for p in (U, C, V)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.triples = triples
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.ns_steps = ns_steps
        self.weight_decay = weight_decay
        self.pair_state = {
            i: {
                "m_U": torch.zeros_like(U, dtype=torch.float32),
                "v_U": torch.zeros_like(U, dtype=torch.float32),
                "m_C": torch.zeros_like(C, dtype=torch.float32),
                "v_C": torch.zeros_like(C, dtype=torch.float32),
                "m_V": torch.zeros_like(V, dtype=torch.float32),
                "v_V": torch.zeros_like(V, dtype=torch.float32),
                "step": 0,
            }
            for i, (U, C, V) in enumerate(triples)
        }

    @staticmethod
    def _adam_dir(grad, m, v, beta1, beta2, t, eps):
        m.mul_(beta1).add_(grad, alpha=1 - beta1)
        v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        bc1 = 1 - beta1 ** t
        bc2 = 1 - beta2 ** t
        return (m / bc1) / ((v / bc2).sqrt() + eps)

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        for i, (U, C, V) in enumerate(self.triples):
            if U.grad is None or C.grad is None or V.grad is None:
                raise ValueError(
                    "AdamOrthogonalCoreLoRA requires gradients on U, C, and V."
                )
            state = self.pair_state[i]
            state["step"] += 1
            t = state["step"]

            U32 = U.float()
            V32 = V.float()
            gU = U.grad.float()
            gC = C.grad.float()
            gV = V.grad.float()

            # 1. Stiefel-tangent projection on U, V grads.
            gU = gU - U32 @ (U32.T @ gU)
            gV = gV - V32 @ (V32.T @ gV)

            # 2. Adam directions for all three.
            uU = self._adam_dir(gU, state["m_U"], state["v_U"], self.beta1, self.beta2, t, self.eps)
            uC = self._adam_dir(gC, state["m_C"], state["v_C"], self.beta1, self.beta2, t, self.eps)
            uV = self._adam_dir(gV, state["m_V"], state["v_V"], self.beta1, self.beta2, t, self.eps)

            # 3. Polar / RMS-match on U, V; plain Adam on C.
            if self.ns_steps > 0:
                P_U = _newton_schulz(uU, self.ns_steps)
                P_V = _newton_schulz(uV, self.ns_steps)
            else:
                P_U, P_V = uU, uV
            scale_U = uU.norm() / (P_U.norm() + self.eps)
            scale_V = uV.norm() / (P_V.norm() + self.eps)
            dU = -lr * scale_U * P_U
            dV = -lr * scale_V * P_V
            dC = -lr * uC

            # Decoupled weight decay on C only.
            if self.weight_decay != 0.0:
                dC = dC - lr * self.weight_decay * C.float()

            # 4. Retract subspaces; additive on core.
            # Use _polar_retract (not _newton_schulz) for the retraction step.
            # _newton_schulz pre-normalizes by ‖X‖_F, which divides σ by √r for
            # tall X — five iterations only reach σ ≈ 0.97 (3% error). For
            # near-orthonormal U+dU, _polar_retract skips the normalization and
            # quintic-converges to fp32 precision in 5 iters.
            U_new = _polar_retract(U32 + dU, self.ns_steps) if self.ns_steps > 0 else (U32 + dU)
            V_new = _polar_retract(V32 + dV, self.ns_steps) if self.ns_steps > 0 else (V32 + dV)
            U.copy_(U_new.to(dtype=U.dtype, device=U.device))
            V.copy_(V_new.to(dtype=V.dtype, device=V.device))
            C.add_(dC.to(dtype=C.dtype, device=C.device))

            U.grad.zero_()
            C.grad.zero_()
            V.grad.zero_()


class AdamProductMuonLoRA(Optimizer):
    """
    H2 ⊗ H4 hybrid: ProductMuonLoRA's gauge-invariant geometry + Adam EMA on
    the recovered factor updates.

    Pipeline per pair, per step:
      1. Z = (A Aᵀ + δI)⁻¹ A                       (rank-r right factor, gauge-inv)
      2. left = (1/scale) · gB                     (no momentum yet — Adam acts later)
      3. Build rank-r merged-direction proxy D = left @ Z, NS via factored form
         (QR on left and Z.T, NS the small r×r core).
      4. Sylvester-recover (precond_A, precond_B) such that B precond_A + precond_B A
         ≈ NS-direction. Mirrors AdamLinLoRA.
      5. Adam on (precond_A, precond_B): EMA m, v with bias correction; final
         update is -lr · m̂/(√v̂ + ε).

    Combines H2 (correct geometry) with H4 (Adam preconditioning, AFTER the
    geometric solve a la AdamLinLoRA — not before).

    Note: at B=0 init, Sylvester min-Frobenius sets precond_A = 0, so A doesn't
    update until B grows. The lr_b_multiplier knob handles this.
    """
    def __init__(self, model, lr=3e-4, betas=(0.9, 0.999), eps=1e-8, ns_steps=5,
                 alpha=16, rank=16, delta=1e-6, adapter_name=None, lr_b_multiplier=1.0):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.ns_steps = ns_steps
        self.alpha = alpha
        self.rank = rank
        self.scale = alpha / rank
        self.delta = delta
        self.lr_b_multiplier = lr_b_multiplier
        self.pair_state = {
            i: {
                "m_A": torch.zeros_like(A, dtype=torch.float32),
                "v_A": torch.zeros_like(A, dtype=torch.float32),
                "m_B": torch.zeros_like(B, dtype=torch.float32),
                "v_B": torch.zeros_like(B, dtype=torch.float32),
                "step": 0,
            }
            for i, (A, B) in enumerate(pairs)
        }

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("AdamProductMuonLoRA requires gradients on both A and B.")
            state = self.pair_state[i]
            state["step"] += 1
            t = state["step"]

            gB = B.grad.float()
            A_f = A.detach().float()
            B_f = B.detach().float()
            inv_scale = 1.0 / self.scale

            SA = spdify(A_f @ A_f.T, self.delta)
            Z = solve_spd(SA, A_f)
            left = inv_scale * gB
            right = Z

            Q_L, R_L = torch.linalg.qr(left, mode="reduced")
            Q_R, R_R = torch.linalg.qr(right.T, mode="reduced")
            C = R_L @ R_R.T
            if self.ns_steps > 0:
                C_ns = _newton_schulz(C, self.ns_steps)
            else:
                C_ns = C

            BtQ_L = B_f.T @ Q_L
            QR_tAt = Q_R.T @ A_f.T
            grad_A_eq = (BtQ_L @ C_ns) @ Q_R.T
            grad_B_eq = Q_L @ (C_ns @ QR_tAt)

            SB = spdify(B_f.T @ B_f, self.delta)
            RHS = -(grad_A_eq @ A_f.T)
            K = solve_sylvester(SB, SA, RHS)
            termB = grad_B_eq + B_f @ K
            precond_B = solve_spd(SA, termB.T).T
            termA = grad_A_eq + K @ A_f
            precond_A = solve_spd(SB, termA)

            state["m_A"].mul_(self.beta1).add_(precond_A, alpha=1 - self.beta1)
            state["m_B"].mul_(self.beta1).add_(precond_B, alpha=1 - self.beta1)
            state["v_A"].mul_(self.beta2).addcmul_(precond_A, precond_A, value=1 - self.beta2)
            state["v_B"].mul_(self.beta2).addcmul_(precond_B, precond_B, value=1 - self.beta2)
            bc1 = 1 - self.beta1 ** t
            bc2 = 1 - self.beta2 ** t
            m_hat_A = state["m_A"] / bc1
            m_hat_B = state["m_B"] / bc1
            v_hat_A = state["v_A"] / bc2
            v_hat_B = state["v_B"] / bc2
            dA = -lr * m_hat_A / (v_hat_A.sqrt() + self.eps)
            dB = -self.lr_b_multiplier * lr * m_hat_B / (v_hat_B.sqrt() + self.eps)
            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()


class PolarProductLoRA(Optimizer):
    """Closed-form polar update under spectral-product norm (theory line 622-660).

    Solves   min_{ΔA, ΔB}  ⟨∇_A F, ΔA⟩ + ⟨∇_B F, ΔB⟩ + (1/2λ)·(‖ΔB·A‖²₂ + ‖B·ΔA‖²₂)

    Closed-form per the theory's lemma:
        ΔB = -lr · polar(∇B · S_A⁻¹ᐟ²) · S_A⁻¹ᐟ²        where S_A = AAᵀ + δI
        ΔA = -lr · S_B⁻¹ᐟ² · polar(S_B⁻¹ᐟ² · ∇A)        where S_B = BᵀB + δI

    "polar" here is approximated by Newton-Schulz orthogonalization (canonical
    Muon, Frobenius-norm-preserving variant). This sandwiches the spectral cap
    between two factors of a *spectral square root* preconditioner — gentler
    than the full S⁻¹ used in scaled-lora (which is what blew up in the
    unfixed *-Post variants). The composition uses BOTH the LoRA product
    structure (∇A's update depends on B; ∇B's update depends on A) AND a
    spectral correction (polar). Plain SGD-style (no Adam).

    Cost per pair per step: 2× r×r eigendecomposition (for S^{-1/2}, cheap at
    r=16/64), 2× Newton-Schulz polar on (m×r) and (d_out×r) matrices.
    """

    def __init__(self, model, lr=2e-4, delta=1e-6, ns_steps=5, adapter_name=None):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.ns_steps = ns_steps

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]

        for A, B in self.pairs:
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for PolarProductLoRA update.")
            gA = A.grad.float()
            gB = B.grad.float()

            # r × r SPD square-root inverses
            SA_half_inv = spd_frac_power_inv(A.float() @ A.float().T, gamma=0.5, eps=self.delta)
            SB_half_inv = spd_frac_power_inv(B.float().T @ B.float(), gamma=0.5, eps=self.delta)

            # ΔB = -lr · polar(∇B · S_A^{-1/2}) · S_A^{-1/2}
            X_B = gB @ SA_half_inv                        # (d_out, r)
            P_B = _newton_schulz(X_B, nsteps=self.ns_steps)
            dB = -lr * (P_B @ SA_half_inv)                # (d_out, r)

            # ΔA = -lr · S_B^{-1/2} · polar(S_B^{-1/2} · ∇A)
            X_A = SB_half_inv @ gA                        # (r, d_in)
            P_A = _newton_schulz(X_A, nsteps=self.ns_steps)
            dA = -lr * (SB_half_inv @ P_A)                # (r, d_in)

            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()


class AdamPolarProductLoRA(Optimizer):
    """Polar-product update applied to Adam's denoised direction.

    Composition: Adam runs on raw (∇A, ∇B); the resulting Adam direction
    u_A = m̂_A/(√v̂_A+ε), u_B analogous, is then fed through the same
    polar-product update as PolarProductLoRA (substituting u for ∇).

    By H1 measurements, plain pre-Adam preconditioning is erased by Adam's
    per-coord √v̂ on a sign-like input. Here the geometric correction is
    polar (matrix-structural — invariant to per-coord rescaling), so it
    survives Adam by construction. RMS-aligned step magnitude (cribbed from
    AdaMuon arxiv 2507.11005 and our H4 fix) prevents the σ_min(S)-driven
    magnitude drift that plagued unfixed *-Post variants.

    NOTE — at picard_iters=1 (the uncoupled default) the polar-product
    correction is per-factor and intent matches implementation. At
    picard_iters≥2 (the `-coupled` and `-coupled-endrms` build_optimizer
    entries) the cross-coupling step uses one of two compatibility-equivalent
    expressions — (1/η)·B^T·dB_prev·A and (1/η)·B·dA_prev·A^T — that diverge
    once Adam has run independently on each factor. The Picard fixed point is
    therefore the KKT point of an incoherent objective, not a principled
    approximation to the joint tangent operator-norm problem. The principled
    "Adam-preconditioned hybrid Picard replacement" is core-momentum on the
    forbidden-corner core Ĥ followed by projected quotient polar — variant 2
    in docs/notes/polar_product/theory.md §6, with the variational
    backdrop in docs/notes/polar_product/theory.md. Existing leaderboard
    standing of -coupled / -coupled-endrms reflects which incoherent fixed
    point lands well empirically, not which preconditioner is principled.
    """

    def __init__(self, model, lr=2e-4, betas=(0.9, 0.999), delta=1e-6,
                 eps=1e-8, ns_steps=5, adapter_name=None,
                 lora_plus_multiplier=1.0,
                 log_basic_diagnostics=False, log_heavy_diagnostics=False, diagnostics_every=20,
                 precond_refresh_every=1,
                 precond_method="higham", higham_iters=10,
                 picard_iters=1, end_rms_align=False, picard_alpha=1.0,
                 htmuon_p=None,
                 operator_type="polar",
                 polar_norm_dir="frob",
                 polar_sigma_power=None,
                 polar_method="ns",
                 ssc_c=None, ssc_nsteps=10, ssc_kappa=None,
                 ssc_kappa_refresh_every=1, ssc_kappa_warmup_steps=5,
                 ssc_kappa_solver="eigvalsh", ssc_kappa_bisect_iters=3,
                 ssc_kappa_bisect_mode="sequential",
                 ssc_kappa_bisect_nsteps_eval=None,
                 ssc_kappa_cache_share_picard=False,
                 ssc_kappa_cache_ema_beta=None,
                 ssc_kappa_cross_group_eigvalsh=True,
                 ssc_kappa_diagnose_eigvalsh=False,
                 ssc_kappa_diagnose_start_step=1,
                 ssc_kappa_diag_ema_beta=None,
                 anderson_m=0, anderson_reg=1e-10,
                 core_remix_alpha=0.0,
                 exact_chord=False,
                 magnitude_rule="adam_frobenius",
                 disable_whitening=False,
                 precond_delta_relative=False,
                 log_non_finite=False,
                 log_non_finite_start_step=1,
                 debug_optimizer_state=False,
                 debug_optimizer_state_every=1,
                 debug_optimizer_state_start_step=1,
                 debug_snapshot_dir=None,
                 debug_snapshot_limit=8,
                 debug_abort_on_non_finite=False,
                 ns_form="gram",
                 higham_compute_dtype="fp32",
                 fw_linearization="anchored",
                 curvature_whitening=False, curvature_beta=0.99):
        named = collect_lora_pairs_named(model, adapter_name)
        if not named:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        pairs = [(A, B) for A, B, _ in named]
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.pair_names = [n for _, _, n in named]
        self.delta = delta
        self.precond_delta_relative = bool(precond_delta_relative)
        # Curvature whitening (experimental): replace the geometric factor Grams
        # (S_B=BᵀB whitens A-update, S_A=AAᵀ whitens B-update) with EMAs of the
        # factor-gradient outer products (S_curv_A=EMA(g_A g_Aᵀ)=BᵀHB whitens the
        # A-update; S_curv_B=EMA(g_Bᵀ g_B) whitens the B-update). Everything else
        # (polar, κ/SSC, ρ, Picard) is unchanged — isolates metric vs geometry.
        self.curvature_whitening = bool(curvature_whitening)
        # β_c = 0.99 matches SOAP's tuned preconditioner (Kronecker-factor) EMA
        # β_shampoo (Vyas et al. 2024; their L←β₂L+(1-β₂)GGᵀ is our S_curv).
        # Distinct from this optimizer's Adam β2 (=0.999, elementwise v_A).
        self.curvature_beta = float(curvature_beta)
        # `log_non_finite`: when True, run the top-of-step per-pair
        # (A, B, grad_A, grad_B) isfinite check AND the end-of-step
        # chain-of-intermediates check. Both add measurable overhead at
        # high rank (~10% total wall at r=256, ~448 + ~20*N isfinite
        # kernel launches per step). Default OFF; turn on for
        # NaN-debugging runs.
        self.log_non_finite = bool(log_non_finite)
        self.log_non_finite_start_step = max(1, int(log_non_finite_start_step))
        self.debug_optimizer_state = bool(debug_optimizer_state)
        self.debug_optimizer_state_every = max(1, int(debug_optimizer_state_every))
        self.debug_optimizer_state_start_step = max(
            1, int(debug_optimizer_state_start_step)
        )
        self.debug_snapshot_dir = debug_snapshot_dir
        self.debug_snapshot_limit = int(debug_snapshot_limit)
        self.debug_abort_on_non_finite = bool(debug_abort_on_non_finite)
        self._debug_snapshots_written = 0
        # ns_form: "gram" (default, _newton_schulz_gram_batched — Dao 2026
        # Algorithm 3, fp16+restart, our reimplementation; production path),
        # "rect" (_newton_schulz_batched on rectangular (r,d) — legacy, kept
        # for trajectory comparisons against pre-gram sweeps), or
        # "gram-norestart" (same as gram, but restart_at=None — drops the
        # stability hedge for the FLOP headroom; validated to track rect-fp32
        # on Tier 1 corpus + tight-damping rebuild at cubic-Muon NS=5, see
        # tests/test_ns_gram.py).
        # Only consulted by `_chord_tight_clean_polar_pipeline`; other
        # magnitude_rules ignore it.
        if ns_form not in ("rect", "gram", "gram-norestart"):
            raise ValueError(
                f"ns_form must be 'rect', 'gram', or 'gram-norestart', got {ns_form!r}"
            )
        self.ns_form = ns_form
        if fw_linearization not in ("anchored", "full"):
            raise ValueError(
                f"fw_linearization must be 'anchored' or 'full', got {fw_linearization!r}"
            )
        self.fw_linearization = fw_linearization
        # Inner-iteration dtype for `spd_inv_sqrt_higham_batched`.
        # "fp32" (default) preserves the validated fp32-no-TF32 path;
        # "fp16" opts into the variant-B mixed-precision body (fp16
        # inner + 1 fp32 polish iter). See
        # `docs/notes/polar_product/algorithm_clean_implementation.md`
        # §7 and `scripts/bench/bench_higham_variants.py` for the
        # rationale and per-rank wins.
        if higham_compute_dtype not in ("fp32", "fp16"):
            raise ValueError(
                f"higham_compute_dtype must be 'fp32' or 'fp16', "
                f"got {higham_compute_dtype!r}"
            )
        self._higham_compute_dtype = (
            torch.float16 if higham_compute_dtype == "fp16" else None
        )
        # Per-step diagnostic stash flag. When True for a single step, the
        # batched path writes the §9 inputs into pair_state under keys
        # "A" / "B" (the factors fed INTO the step, before the in-place
        # update) and "u_A" / "u_B" (the Adam-RMS direction, before σ_max
        # re-normalization). Consumed by --snapshot_steps in train.py;
        # train.py clears the stash after save_checkpoint and resets the
        # flag to False.
        self.snapshot_pair_tensors = False
        self.eps = eps
        self.beta1, self.beta2 = betas
        self.ns_steps = ns_steps
        self.lora_plus_multiplier = lora_plus_multiplier
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every
        self.precond_refresh_every = precond_refresh_every
        self.precond_method = precond_method
        self.higham_iters = higham_iters
        self.picard_iters = picard_iters
        # Damping factor on the iter-2+ cross-coupling term. α=1 reproduces
        # standard Picard; α=0 zeros the cross-term (equivalent to picard_iters=1
        # except in passing through the diagnostic instrumentation). Continuous
        # probe of cross-term magnitude.
        self.picard_alpha = picard_alpha
        # HTMuon σ → σ^p sub-mode of spectral_chord_tight_clean. None = use
        # NS5 polar output unchanged. When set ∈ (0, 1], the polar output P
        # is left-multiplied by (X X^T)^(p/2) (right-multiplied by (X^T X)^(p/2)
        # on the B-side) so the effective singular-value transfer becomes
        # σ → σ^p instead of σ → 1. p must be a power-of-two reciprocal
        # (0.5, 0.25, 0.125, 0.0625, ...) for the iterated-sqrt primitive
        # to land on it exactly. See docs/papers/htmuon_2603.10067.pdf and
        # scripts/bench/bench_htmuon_op.py for accuracy/timing.
        self.htmuon_p = htmuon_p
        # Experimental core-coordinate remix coefficient. alpha in [0, 1].
        # 0 = no remix (baseline). Nonzero values modify the components of
        # (u_A, u_B) visible through the r x r products u_A A^T and B^T u_B.
        # This is a hypothesis-probe knob, not a validated policy. Applied
        # before the Picard loop / polar pipeline:
        #   tilde_H_A = (1-alpha) H_A - alpha H_B,   H_A = u_A A^T  (r x r)
        # then the projections of (u_A, u_B) onto row(A) / col(B) are
        # replaced by the projections of the remixed core signals.
        if not (0.0 <= core_remix_alpha <= 1.0):
            raise ValueError(f"core_remix_alpha must be in [0, 1], got {core_remix_alpha!r}")
        self.core_remix_alpha = core_remix_alpha
        # Muon+ (arXiv:2602.21545) — replace Frobenius RMS-align with per-row
        # or per-column ℓ₂ normalization of the orthogonalized output, then
        # rescale to the original ‖u‖_F. "frob" = current behavior. "row" /
        # "col" / "row_col" / "col_row" = Muon+ Norm_(d) directions applied
        # to geo_A and geo_B. The rescale-to-‖u‖_F preserves overall step
        # magnitude regardless of direction; the only effect is per-row /
        # per-column homogenization of update sizes.
        if polar_norm_dir not in {"frob", "row", "col", "row_col", "col_row"}:
            raise ValueError(f"polar_norm_dir must be one of frob/row/col/row_col/col_row, got {polar_norm_dir!r}")
        self.polar_norm_dir = polar_norm_dir
        # HTMuon (arXiv:2603.10067) — replace NS polar (σ → 1) with SVD-based
        # σ → σ^p generalization. None = use NS (default Muon-polar). 0 =
        # exact polar via SVD (σ → 1, equivalent to NS at high iter count).
        # p ∈ (0, 1) = HT-SR-motivated heavier-tailed update. 1 = no
        # orthogonalization (σ → σ, identity-on-input). The HTMuon paper
        # default is p=0.125. Trade-off: σ^p with p>0 preserves more of the
        # gradient's natural heavy-tailedness, at the cost of NS's
        # implicit dead-zone suppression of noise directions.
        if polar_sigma_power is not None and not (0.0 <= polar_sigma_power <= 1.0):
            raise ValueError(f"polar_sigma_power must be in [0,1] or None, got {polar_sigma_power!r}")
        self.polar_sigma_power = polar_sigma_power
        # polar_method selects the polynomial polar approximation: "ns" =
        # standard degree-3 (1.5x − 0.5x³, current Muon default); "ns_hybrid"
        # = DeepSeek-V4 §2.4 two-stage degree-5 (8 aggressive + 2 refine);
        # "polar_express" = Amsel et al. 2505.16932 per-iteration optimal
        # degree-5 minimax. Higher-quality methods better orthogonalize wide
        # σ-range inputs (where standard NS-5 leaves residual variation).
        if polar_method not in {"ns", "ns_hybrid", "polar_express", "ssc"}:
            raise ValueError(f"polar_method must be one of ns/ns_hybrid/polar_express/ssc, got {polar_method!r}")
        self.polar_method = polar_method
        # SSC (SPECTRA arXiv:2603.14315): soft spectral clipping h_c(σ) = σ/√(1+(σ/c)²)
        # via Newton-Schulz MISR. c is in units of the §2.5-rescaled polar input
        # where σ_max(X)=1; active clipping range is c ∈ (0, 1]. c → large ≈ identity.
        # SSC has two interpretations of the shape parameter (Appendix C.5 of
        # algorithm_tight_chord.md): fixed ssc_c (η-independent knee location)
        # or state-dependent via ssc_kappa (target rank-normalized energy,
        # solved per-pair per-step for c). Exactly one must be set.
        if polar_method == "ssc":
            n_set = (ssc_c is not None) + (ssc_kappa is not None)
            if n_set != 1:
                raise ValueError(
                    "polar_method='ssc' requires exactly one of {ssc_c, ssc_kappa}; "
                    f"got ssc_c={ssc_c!r}, ssc_kappa={ssc_kappa!r}"
                )
        self.ssc_c = ssc_c
        self.ssc_kappa = ssc_kappa
        self.ssc_nsteps = ssc_nsteps
        # Amortize κ-adaptive eigvalsh+bisection: refresh per-pair cached c
        # every N steps; in between, apply _ssc_misr_batched directly with the
        # cached c. N=1 reproduces per-step solving (current default behavior).
        # Cache lives on the group state per (side, Picard-iter-index) so n=0
        # and n=1 calls have independent caches. Only consulted when
        # polar_method='ssc' and ssc_kappa is not None.
        if ssc_kappa_refresh_every < 1:
            raise ValueError(
                f"ssc_kappa_refresh_every must be ≥ 1, got {ssc_kappa_refresh_every!r}"
            )
        if ssc_kappa_refresh_every != 1 and ssc_kappa is None:
            raise ValueError(
                "ssc_kappa_refresh_every>1 requires --ssc_kappa (κ-adaptive SSC)"
            )
        self.ssc_kappa_refresh_every = int(ssc_kappa_refresh_every)
        # Warmup: refresh-every-step for the first M steps before honoring the
        # refresh-every-N cadence. Motivation: at LoRA init B=0 ⇒ the polar
        # input's spectrum is extremely concentrated; κ-target=0.6 is
        # unreachable and bisection saturates at c_lo, producing a degenerate
        # near-polar c. Holding that saturated c for N>1 steps applies a
        # qualitatively wrong operator. Refresh-every-step lets the spectrum
        # spread out before caching kicks in. M=0 = no warmup.
        if ssc_kappa_warmup_steps < 0:
            raise ValueError(
                f"ssc_kappa_warmup_steps must be ≥ 0, got {ssc_kappa_warmup_steps!r}"
            )
        self.ssc_kappa_warmup_steps = int(ssc_kappa_warmup_steps)
        # κ-solver dispatch: "eigvalsh" = exact bisection on full r×r spectrum
        # (production default); "misr_bisect" = warm-started K-candidate
        # bisection on MISR F-norm, no eigvalsh after warmup; "stable_rank" =
        # stateless one-spike-plus-flat-tail c from ||X||_F²/r.
        if ssc_kappa_solver not in ("eigvalsh", "misr_bisect", "stable_rank"):
            raise ValueError(
                "ssc_kappa_solver must be 'eigvalsh', 'misr_bisect', or "
                f"'stable_rank', got {ssc_kappa_solver!r}"
            )
        if ssc_kappa_solver == "stable_rank" and ssc_kappa_refresh_every != 1:
            raise ValueError(
                "ssc_kappa_solver='stable_rank' is stateless and requires "
                "ssc_kappa_refresh_every=1"
            )
        if ssc_kappa_solver == "stable_rank" and ssc_kappa_cache_share_picard:
            raise ValueError(
                "ssc_kappa_solver='stable_rank' does not use Picard cache sharing"
            )
        if ssc_kappa_solver == "stable_rank" and ssc_kappa_cache_ema_beta is not None:
            raise ValueError(
                "ssc_kappa_solver='stable_rank' does not use cache EMA"
            )
        self.ssc_kappa_solver = ssc_kappa_solver
        self.ssc_kappa_bisect_iters = int(ssc_kappa_bisect_iters)
        # Optimization B: amortize κ-adaptive eigvalsh across shape groups.
        # When True (default — pure speedup at uniform r across groups), a
        # pre-pass in `_step_batched` computes c per (side, Picard iter) by
        # stacking all groups' (Ng, r, r) grams into one (N_total, r, r)
        # eigvalsh + bisection call, then scatters c into each group's
        # `gs['_xgroup_c_pre']` so the per-group polar pipeline skips its
        # own eigvalsh and runs only the MISR apply. 12 launches at 3
        # groups × 2 sides × 2 Picard iters collapse to 4.
        # Requires polar_method='ssc' + ssc_kappa set + solver='eigvalsh' +
        # uniform r across groups; silently disables otherwise.
        self.ssc_kappa_cross_group_eigvalsh = bool(ssc_kappa_cross_group_eigvalsh)
        self.ssc_kappa_diagnose_eigvalsh = bool(ssc_kappa_diagnose_eigvalsh)
        self.ssc_kappa_diagnose_start_step = max(
            1, int(ssc_kappa_diagnose_start_step)
        )
        if ssc_kappa_diag_ema_beta is not None:
            if not (0.0 <= float(ssc_kappa_diag_ema_beta) < 1.0):
                raise ValueError(
                    "ssc_kappa_diag_ema_beta must be in [0, 1) or None, "
                    f"got {ssc_kappa_diag_ema_beta!r}"
                )
            if not self.ssc_kappa_diagnose_eigvalsh:
                raise ValueError(
                    "ssc_kappa_diag_ema_beta requires "
                    "--ssc_kappa_diagnose_eigvalsh"
                )
            self.ssc_kappa_diag_ema_beta = float(ssc_kappa_diag_ema_beta)
        else:
            self.ssc_kappa_diag_ema_beta = None
        # Optimization A: share the κ-adaptive cached c across Picard inner
        # iterations. At picard=2, the cross-coupling correction at n=1 nudges
        # the polar input X_*_eff slightly from the n=0 X_* — snapshot drift
        # analysis (docs/notes/polar_product/walltime_profile.md §Snapshot-
        # derived c-drift) shows |Δc|/c is p50<1.1%, p99<3.3% at production η.
        # Sharing the n=0 c for n=1 halves the eigvalsh / MISR-bisect calls per
        # step, but the production reference used independent per-(side, n)
        # cache slots. Default False preserves that behavior. Only consulted
        # when polar_method='ssc' and ssc_kappa is not None.
        self.ssc_kappa_cache_share_picard = bool(ssc_kappa_cache_share_picard)
        if ssc_kappa_cache_ema_beta is not None:
            if not (0.0 <= float(ssc_kappa_cache_ema_beta) < 1.0):
                raise ValueError(
                    "ssc_kappa_cache_ema_beta must be in [0, 1) or None, "
                    f"got {ssc_kappa_cache_ema_beta!r}"
                )
            if ssc_kappa is None:
                raise ValueError(
                    "ssc_kappa_cache_ema_beta requires --ssc_kappa "
                    "(κ-adaptive SSC)"
                )
            self.ssc_kappa_cache_ema_beta = float(ssc_kappa_cache_ema_beta)
        else:
            self.ssc_kappa_cache_ema_beta = None
        # 'sequential' = K MISR launches, classical bisection (default, backward
        # compat). 'parallel' = K log-spaced candidates evaluated in one
        # batched MISR launch of (K*N, r, d) input; argmin |κ-target| picks
        # the winner. Coarser per K (residual ~log_window/(K-1) vs.
        # log_window/2^K) but only one launch — wins when launch-bound at
        # small r. See `_ssc_misr_bisect_batched_kpar`.
        if ssc_kappa_bisect_mode not in ("sequential", "parallel"):
            raise ValueError(
                f"ssc_kappa_bisect_mode must be 'sequential' or 'parallel', "
                f"got {ssc_kappa_bisect_mode!r}"
            )
        self.ssc_kappa_bisect_mode = ssc_kappa_bisect_mode
        self.ssc_kappa_bisect_nsteps_eval = (
            None if ssc_kappa_bisect_nsteps_eval is None
            else int(ssc_kappa_bisect_nsteps_eval)
        )
        # When True, override the polar pipeline's per-iterate RMS-align so
        # the step magnitude is rescaled to the ORIGINAL ‖u_A‖, ‖u_B‖
        # (Adam direction norms before any cross-term correction). The
        # default (False) reproduces the original behavior where the
        # pipeline rescales to ‖u_A_eff‖ — which inflates the step when
        # the cross-term is large. No-op at picard_iters=1 (cross-term=0).
        self.end_rms_align = end_rms_align
        if picard_iters < 1:
            raise ValueError("picard_iters must be >= 1")
        if operator_type not in {"polar", "clip"}:
            raise ValueError(f"operator_type must be 'polar' or 'clip', got {operator_type!r}")
        self.operator_type = operator_type
        # Anderson(m) acceleration of the picard fixed-point iteration on (dA, dB).
        # m=0 disables; m>=1 keeps the last m (input, output) pairs and mixes
        # the next iterate as G(x_k) - ΔG · γ where γ = argmin ‖r_k - ΔR γ‖².
        # Damped-oscillation regime (osc_cos ≈ -0.85 at r=16) is Anderson's
        # sweet spot; per closeout doc, expect 3-5 effective iters to converge
        # vs 16 for plain Picard. anderson_reg adds Tikhonov to the LSQ solve
        # for numerical stability.
        if anderson_m < 0:
            raise ValueError("anderson_m must be >= 0")
        self.anderson_m = int(anderson_m)
        self.anderson_reg = float(anderson_reg)
        # Exact-chord variant: replace the linearization J = B·ΔA + ΔB·A with
        # the actual ΔW = (B+ΔB)·ΔA + ΔB·A = B·ΔA + ΔB·(A+ΔA), which keeps the
        # second-order ΔB·ΔA term. The block-coordinate decomposition still
        # holds: A-subproblem uses B_eff = B + dB_prev (so the A-side
        # preconditioner becomes S_{B+dB_prev}), B-subproblem uses A_eff =
        # A + dA_prev. Cross-coupling corrections: ũ_A = u_A + (1/η)·(B+dB)^T·dB·A,
        # ũ_B = u_B + (1/η)·B·dA·(A+dA)^T. Spectral preconditioners must be
        # recomputed each Picard iterate (k≥1) since A_eff, B_eff change.
        # See docs/notes/polar_product/algorithm.md §2 remark.
        self.exact_chord = bool(exact_chord)
        # Whitening ablation. When True, replace S_A^{-1/2}, S_B^{-1/2} with
        # the identity at every precond_refresh. The polar pipeline then
        # reduces to per-factor polar on the raw Adam direction
        # (≈ algorithm_tight_chord.md §2 program (W) — per-factor Muon-style
        # update). Tests the importance of whitening for chord-tight's
        # variational interpretation.
        self.disable_whitening = bool(disable_whitening)
        # Magnitude rule for the per-block update — Substitution 1 vs 1' in
        # docs/notes/polar_product/algorithm.md §6/§6.1.
        #   "adam_frobenius" (default): rescale per-block direction to
        #     ‖dA‖_F = lr·‖u_A‖_F (current Theorem 1, no variational source).
        #   "spectral_chord":  rescale per-block direction to ‖dA‖_op = ρ where
        #     ρ = lr/(σ_max(A) + σ_max(B) + 1) (Spectron-style chord trust
        #     region, ‖ΔW‖_op ≤ lr by submultiplicativity). Self-dampens at
        #     σ-drift failure mode; lr typically needs to be retuned (~10-30×
        #     larger than the Frobenius rule's lr).
        #   "spectral_chord_tight": same trust region but with the EXACT
        #     quadratic root ρ = (-s + √(s²+4lr))/2 where s = σ_A + σ_B.
        #     Solves ρ²+sρ-lr=0 (chord bound with no slack). Spectron's "+1"
        #     bakes in conservative slack (substitutes ρ²≤ρ); the tight rule
        #     gives ρ ≈ √lr at s→0 (early training, B≈0) and ρ ≈ lr/s at
        #     s→∞. Larger ρ at small s where Spectron under-steps.
        #   "spectral_chord_direction": variant 1 of algorithm_tight_chord.md.
        #     Replace the worst-case scalar s with the direction-aware
        #     a = ‖B·P‖_2 + ‖Q·A‖_2 and the cross-term 1 with b = ‖Q·P‖_2,
        #     where P = geo_A / ‖geo_A‖_2 and Q = geo_B / ‖geo_B‖_2 are the
        #     unit-norm polar directions. λ = (-a + √(a²+4·b·lr))/(2b) (or
        #     lr/a if b=0) is the largest λ such that the direction-aware
        #     bound ‖ΔW‖_2 ≤ a·λ + b·λ² ≤ lr holds — strictly tighter than
        #     spectral_chord_tight's worst-case ρ when P,Q misaligned with B,A
        #     top singular directions. Stage-0 diagnostics
        #     (docs/notes/polar_product/tight_chord_diagnostics_stage0.md)
        #     measured λ_dir_gain ≈ 1.3-1.4 at r=64, growing with training.
        if magnitude_rule not in {"adam_frobenius", "spectral_chord",
                                  "spectral_chord_tight",
                                  "spectral_chord_tight_clean",
                                  "spectral_chord_tight_no_rho",
                                  "spectral_chord_direction"}:
            raise ValueError(
                f"magnitude_rule must be one of {{adam_frobenius, spectral_chord, "
                f"spectral_chord_tight, spectral_chord_tight_clean, "
                f"spectral_chord_tight_no_rho, spectral_chord_direction}}, got "
                f"{magnitude_rule!r}")
        self.magnitude_rule = magnitude_rule

        # spectral_chord_tight_no_rho is the §8 ablation: drop the ρ-routed
        # rescale entirely, apply dA = -lr·D_A directly. The §8 derivation
        # doesn't pin a cross-coupling coefficient for k≥2, so disallow.
        if magnitude_rule == "spectral_chord_tight_no_rho" and picard_iters > 1:
            raise ValueError(
                f"spectral_chord_tight_no_rho requires picard_iters=1 "
                f"(§8 doesn't derive a cross-coupling coefficient without ρ); "
                f"got picard_iters={picard_iters}")

        # Refuse at construction if magnitude_rule is one that only the
        # batched path implements AND the config disqualifies from the
        # batched path. Without this guard, the optimizer silently falls
        # back to `_step_per_pair`, which runs the adam_frobenius rescale
        # for these rules (the post-`_polar_pipeline` chord-rescale at
        # line ~6225 doesn't cover them) — produces wrong-magnitude updates
        # and divergence. Better to fail loudly at construction than at
        # step 10 of training.
        if magnitude_rule in ("spectral_chord_tight_clean",
                              "spectral_chord_tight_no_rho"):
            disqualifiers = []
            if self.operator_type != "polar":
                disqualifiers.append(f"operator_type={self.operator_type!r}")
            if self.polar_method not in ("ns", "ssc", "polar_express"):
                disqualifiers.append(f"polar_method={self.polar_method!r}")
            if self.polar_norm_dir != "frob":
                disqualifiers.append(f"polar_norm_dir={self.polar_norm_dir!r}")
            if self.polar_sigma_power is not None:
                disqualifiers.append(
                    f"polar_sigma_power={self.polar_sigma_power!r}")
            if picard_iters > 1 and self.anderson_m > 0:
                disqualifiers.append(
                    f"anderson_m={self.anderson_m} with picard_iters>1")
            if picard_iters > 1 and self.end_rms_align:
                disqualifiers.append("end_rms_align=True with picard_iters>1")
            if disqualifiers:
                raise ValueError(
                    f"magnitude_rule={magnitude_rule!r} is only implemented "
                    f"in the batched optimizer path, but the following "
                    f"config disqualifies it from batched eligibility: "
                    f"{disqualifiers}. The per-pair fallback silently "
                    f"miscomputes the magnitude for these rules; refuse "
                    f"at construction instead of training a broken model."
                )

        # Shape-group bookkeeping for the batched hot path. Pairs with the
        # same (A.shape, B.shape) get stacked into 3-D buffers; per-pair Adam
        # state is a view into the buffer, so both per-pair and batched paths
        # see the same memory through views — behavioral equivalence preserved
        # by construction. The diagnostic path (`_step_per_pair`) and the
        # batched path (`_step_batched`) work on identical state.
        shape_to_pairs: dict[tuple, list[int]] = {}
        for i, (A, B) in enumerate(pairs):
            key = (tuple(A.shape), tuple(B.shape))
            shape_to_pairs.setdefault(key, []).append(i)

        self.group_state: list[dict] = []
        self.pair_state: dict[int, dict] = {}
        for gid, (key, indices) in enumerate(shape_to_pairs.items()):
            A_shape, B_shape = key
            r = A_shape[0]
            d_in = A_shape[1]
            d_out = B_shape[0]
            N = len(indices)
            anchor_A, _ = pairs[indices[0]]
            device = anchor_A.device
            # Group buffers (fp32). Adam moments live here; per-pair state is
            # a view slice. SA_half_inv / SB_half_inv populated by step().
            m_A_buf = torch.zeros(N, *A_shape, dtype=torch.float32, device=device)
            v_A_buf = torch.zeros(N, *A_shape, dtype=torch.float32, device=device)
            m_B_buf = torch.zeros(N, *B_shape, dtype=torch.float32, device=device)
            v_B_buf = torch.zeros(N, *B_shape, dtype=torch.float32, device=device)
            SA_half_buf = torch.zeros(N, r, r, dtype=torch.float32, device=device)
            SB_half_buf = torch.zeros(N, r, r, dtype=torch.float32, device=device)
            # Reusable scratch for stacked A/B/grad copies; refreshed each step.
            A_stack = torch.zeros(N, *A_shape, dtype=torch.float32, device=device)
            B_stack = torch.zeros(N, *B_shape, dtype=torch.float32, device=device)
            gA_stack = torch.zeros(N, *A_shape, dtype=torch.float32, device=device)
            gB_stack = torch.zeros(N, *B_shape, dtype=torch.float32, device=device)
            self.group_state.append({
                'gid': gid,
                'indices': indices,
                'A_shape': A_shape,
                'B_shape': B_shape,
                'r': r,
                'd_in': d_in,
                'd_out': d_out,
                'N': N,
                'm_A': m_A_buf,
                'v_A': v_A_buf,
                'm_B': m_B_buf,
                'v_B': v_B_buf,
                'SA_half_inv': SA_half_buf,
                'SB_half_inv': SB_half_buf,
                'A_stack': A_stack,
                'B_stack': B_stack,
                'gA_stack': gA_stack,
                'gB_stack': gB_stack,
            })
            # Per-pair state holds VIEWS into the group buffers, so legacy
            # accesses (`pair_state[i]['m_A'].mul_(...)`) write through to
            # the buffer that the batched path reads.
            for k, gi in enumerate(indices):
                self.pair_state[gi] = {
                    'm_A': m_A_buf[k],
                    'v_A': v_A_buf[k],
                    'm_B': m_B_buf[k],
                    'v_B': v_B_buf[k],
                    '_group': gid,
                    '_local_idx': k,
                    'step': 0,
                }
        self._n_groups = len(self.group_state)

    @staticmethod
    def _sigma_power_polar(M, p, eps=1e-30):
        """HTMuon (arXiv:2603.10067) generalized polar: SVD-based σ → σ^p.

        p=0 ⇒ exact polar (UV^T, all σ collapsed to 1). p=1 ⇒ identity on M
        (σ unchanged). p ∈ (0, 1) ⇒ heavier-tailed than polar but still
        compresses range. SVD cost is O(min(m,n)² · max(m,n)) which is
        manageable when one side is r (~16-64).
        """
        # SVD on float32 for stability; cast back to input dtype.
        in_dtype = M.dtype
        Mf = M.float()
        U, S, Vh = torch.linalg.svd(Mf, full_matrices=False)
        S_pow = S.clamp_min(eps).pow(p)
        out = (U * S_pow.unsqueeze(0)) @ Vh
        return out.to(in_dtype)

    @staticmethod
    def _muon_plus_norm(M, direction, eps=1e-30):
        """Muon+ Norm_(d) operator (arXiv:2602.21545 §3, Eq. 3-8). Divides
        each row/col by its ℓ₂ norm (or both, composed). For direction='frob'
        returns the input unchanged. Caller is expected to rescale to a
        target Frobenius norm afterwards."""
        if direction == "frob":
            return M
        if direction == "row":
            denom = M.pow(2).sum(dim=-1, keepdim=True).sqrt().clamp_min(eps)
            return M / denom
        if direction == "col":
            denom = M.pow(2).sum(dim=-2, keepdim=True).sqrt().clamp_min(eps)
            return M / denom
        if direction == "row_col":
            return AdamPolarProductLoRA._muon_plus_norm(
                AdamPolarProductLoRA._muon_plus_norm(M, "row", eps), "col", eps)
        if direction == "col_row":
            return AdamPolarProductLoRA._muon_plus_norm(
                AdamPolarProductLoRA._muon_plus_norm(M, "col", eps), "row", eps)
        raise ValueError(direction)

    def effective_config(self) -> dict:
        """Resolved behavioral fields for the cfg event `optimizer_effective`
        block. Calls the shared `resolve_effective_inner_polar` so the loader
        and the runtime cannot drift. Inherited by subclasses; override only
        if a subclass changes the precedence (none currently do).
        """
        out: dict = {"effective_picard_iters": int(self.picard_iters)}
        eff = resolve_effective_inner_polar(
            getattr(self, "polar_sigma_power", None),
            getattr(self, "polar_method", "ns"),
            optimizer_class_name=type(self).__name__,
        )
        if eff is not None:
            out["effective_inner_polar"] = eff["label"]
        # Polar pre-norm regime that the NS/polar-express primitive actually
        # received. For chord-tight-clean (magnitude_rule="spectral_chord_tight_clean")
        # we now pass pre_norm="none" because §2.5 has already spec-normed
        # the polar input — passing "frob" would re-shrink σ_max by
        # 1/√(stable_rank) and leave the 5-iter Schulz incomplete. For the
        # plain chord-tight path (no §2.5), the default pre_norm="frob"
        # is correct. SSC's MISR path has no Frob pre-norm to disable;
        # tag it "ssc" so the loader can distinguish (vs None = not a
        # polar-product optimizer at all).
        polar_method = getattr(self, "polar_method", None)
        magnitude_rule = getattr(self, "magnitude_rule", None)
        if polar_method == "ssc":
            out["effective_polar_pre_norm"] = "ssc"
        elif polar_method in ("ns", "ns_hybrid", "polar_express"):
            if magnitude_rule == "spectral_chord_tight_clean":
                out["effective_polar_pre_norm"] = "none"
            else:
                out["effective_polar_pre_norm"] = "frob"
        return out

    def _polar_pipeline(self, u_A, u_B, SA_half_inv, SB_half_inv, lr):
        """One pass of the polar-product update + RMS-align.

        Returns (dA, dB, geo_A, geo_B, uA_norm, uB_norm, gA_norm, gB_norm,
        P_A, P_B). P_A, P_B are the polar (Newton-Schulz) outputs used
        for the H3 polar-sensitivity diagnostic.

        operator_type='polar' (default): Newton-Schulz polar, saturates all
        singular values to 1. Direction-only.
        operator_type='clip': singular-value clip with R-equal τ rule
        (τ = ‖X‖_F/√r). Preserves sub-bulk spectrum, caps top modes.
        Variationally exact prox of per-block constrained Frobenius
        program; tested as the missing fourth quadrant (clip without
        gauge) — the gauge would absorb cross-coupling, which we don't
        want here.
        """
        op = getattr(self, "operator_type", "polar")
        psp = getattr(self, "polar_sigma_power", None)
        pm = getattr(self, "polar_method", "ns")
        timer = getattr(self, "_step_timer", None)
        eff = resolve_effective_inner_polar(
            psp, pm, optimizer_class_name=type(self).__name__,
        )
        eff_method = eff["method"] if eff is not None else "ns"

        def _polar_op(X):
            if op == "clip":
                return _clip_R_equal(X)
            if eff_method == "svd_exact":
                return self._sigma_power_polar(X, 0.0)
            if eff_method == "sigma_power":
                return self._sigma_power_polar(X, eff["sigma_power"])
            if eff_method == "ns_hybrid":
                return _newton_schulz_hybrid_deepseek(X, total_steps=max(self.ns_steps, 10))
            if eff_method == "polar_express":
                return _polar_express(X, nsteps=self.ns_steps)
            return _newton_schulz(X, nsteps=self.ns_steps)

        with maybe_time(timer, "polar_whiten"):
            X_B = u_B @ SA_half_inv
            X_A = SB_half_inv @ u_A
        with maybe_time(timer, "polar_NS_B"):
            P_B = _polar_op(X_B)
        with maybe_time(timer, "polar_NS_A"):
            P_A = _polar_op(X_A)
        with maybe_time(timer, "polar_unwhiten_rescale"):
            geo_B = P_B @ SA_half_inv
            geo_A = SB_half_inv @ P_A

            uA_norm = u_A.norm()
            uB_norm = u_B.norm()
            # Muon+ row/col normalization on the orthogonalized geo_{A,B} BEFORE
            # the Frobenius rescale. polar_norm_dir='frob' = original behavior
            # (no row/col reshaping); other values normalize rows/cols of geo to
            # unit ℓ₂ then rescale to ‖u‖_F so the total step magnitude is the
            # same. The only effect is per-row/per-col homogenization.
            geo_A_n = self._muon_plus_norm(geo_A, self.polar_norm_dir)
            geo_B_n = self._muon_plus_norm(geo_B, self.polar_norm_dir)
            gA_norm = geo_A_n.norm() + 1e-30
            gB_norm = geo_B_n.norm() + 1e-30
            dA = -lr * (uA_norm / gA_norm) * geo_A_n
            dB = -self.lora_plus_multiplier * lr * (uB_norm / gB_norm) * geo_B_n
        return dA, dB, geo_A, geo_B, uA_norm, uB_norm, gA_norm, gB_norm, P_A, P_B

    def _adam_direction(self, state, gA, gB):
        """Per-coord Adam on raw (gA, gB) → (u_A, u_B) for the polar pipeline.

        Hook point: subclasses may override to run Adam in a different basis
        (e.g. SOAP rotates by data-derived eigenbases of gA gA^T and gB^T gB
        before applying per-coord Adam, then rotates back). State for momentum
        and variance lives in self.pair_state[i] under keys the override
        controls; the parent contract is just that this returns Adam-style
        denoised directions of the same shape as gA, gB.
        """
        state['m_A'].mul_(self.beta1).add_(gA, alpha=1.0 - self.beta1)
        state['m_B'].mul_(self.beta1).add_(gB, alpha=1.0 - self.beta1)
        state['v_A'].mul_(self.beta2).addcmul_(gA, gA, value=1.0 - self.beta2)
        state['v_B'].mul_(self.beta2).addcmul_(gB, gB, value=1.0 - self.beta2)
        bc1 = 1.0 - self.beta1 ** state['step']
        bc2 = 1.0 - self.beta2 ** state['step']
        u_A = (state['m_A'] / bc1) / ((state['v_A'] / bc2).sqrt() + self.eps)
        u_B = (state['m_B'] / bc1) / ((state['v_B'] / bc2).sqrt() + self.eps)
        return u_A, u_B

    # Class-level switch: subclasses that override `_adam_direction` (SOAP,
    # AdaFactor, etc.) should set this to False so they retain the per-pair
    # path. The batched path inlines the standard per-coord Adam moment update
    # on stacked buffers and would silently bypass the override.
    _BATCHED_PATH_SUPPORTED = True

    def _batched_path_eligible(self, is_probe_step: bool = False):
        """Production hot path. False whenever a feature flag would change
        per-pair behavior in a way the batched path doesn't reproduce.

        ``is_probe_step`` is accepted for back-compat with monkey-patch test
        helpers but is no longer consulted: as of Phase D, basic-diag
        records on probe steps are emitted by the batched path itself
        (see _step_batched), so probe steps stay on the batched path.
        The per-pair path is reached only when one of the ablation flags
        below is set — kept for reproducibility of past sweeps in params/."""
        if type(self) is not AdamPolarProductLoRA:
            if not getattr(self, "_BATCHED_PATH_SUPPORTED", False):
                return False
        if self.core_remix_alpha > 0.0:
            return False
        if self.polar_norm_dir != "frob":
            return False
        if self.polar_sigma_power is not None:
            return False
        if self.operator_type != "polar":
            return False
        if self.polar_method not in ("ns", "ssc", "polar_express"):
            return False
        # adam_frobenius, spectral_chord, spectral_chord_tight, and
        # spectral_chord_direction (variant 1) all implemented in batched
        # path. Future magnitude rules need an explicit branch.
        if getattr(self, "magnitude_rule", "adam_frobenius") not in (
                "adam_frobenius", "spectral_chord", "spectral_chord_tight",
                "spectral_chord_tight_clean", "spectral_chord_tight_no_rho",
                "spectral_chord_direction"):
            return False
        # anderson_m, end_rms_align only modify the cross-term path
        # (k_iter > 0). At picard_iters=1 each is mathematically a no-op,
        # so the batched path produces the same answer. At picard_iters > 1
        # they take effect and the per-pair path implements them.
        # exact_chord IS implemented in batched (refreshes precond per
        # Picard iter against effective factors via batched higham/eigh).
        if self.picard_iters > 1:
            if self.anderson_m > 0:
                return False
            if self.end_rms_align:
                return False
        return True

    def _save_debug_snapshot(self, *, reason, step_count, group_state,
                             local_idx, global_idx, tensors, scalars=None,
                             where=None):
        if not self.debug_snapshot_dir:
            return None
        if self._debug_snapshots_written >= self.debug_snapshot_limit:
            return None
        if not _is_main_process():
            return None

        os.makedirs(self.debug_snapshot_dir, exist_ok=True)
        pair_name = self.pair_names[global_idx] if global_idx < len(self.pair_names) else f"pair_{global_idx}"
        safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in pair_name)[-160:]
        path = os.path.join(
            self.debug_snapshot_dir,
            f"step{int(step_count):06d}_pair{int(global_idx):03d}_{reason}_{safe_name}.pt",
        )

        def _slice_value(v):
            if v is None:
                return None
            if isinstance(v, torch.Tensor):
                td = v.detach()
                if td.dim() > 0 and td.shape[0] == group_state['N']:
                    td = td[local_idx]
                return td.to("cpu")
            if isinstance(v, (float, int, bool, str)):
                return v
            return str(v)

        A_f = group_state.get('A_stack')
        B_f = group_state.get('B_stack')
        payload_tensors = {}
        for name, value in tensors.items():
            sliced = _slice_value(value)
            if sliced is not None:
                payload_tensors[name] = sliced
        if A_f is not None:
            A_local = A_f[local_idx].detach()
            payload_tensors["SA_gram_recomputed"] = (A_local @ A_local.T).to("cpu")
        if B_f is not None:
            B_local = B_f[local_idx].detach()
            payload_tensors["SB_gram_recomputed"] = (B_local.T @ B_local).to("cpu")

        payload_scalars = {}
        for name, value in (scalars or {}).items():
            sliced = _slice_value(value)
            if isinstance(sliced, torch.Tensor):
                if sliced.numel() == 1:
                    payload_scalars[name] = float(sliced)
                else:
                    payload_tensors[f"scalar_tensor_{name}"] = sliced
            elif sliced is not None:
                payload_scalars[name] = sliced

        torch.save({
            "reason": reason,
            "step": int(step_count),
            "pair_index": int(global_idx),
            "local_index": int(local_idx),
            "group_id": int(group_state['gid']),
            "pair_name": pair_name,
            "where": where,
            "optimizer_hparams": {
                "lr": self.param_groups[0]["lr"],
                "delta": self.delta,
                "precond_delta_relative": self.precond_delta_relative,
                "precond_method": self.precond_method,
                "higham_iters": self.higham_iters,
                "picard_iters": self.picard_iters,
                "magnitude_rule": self.magnitude_rule,
                "beta1": self.beta1,
                "beta2": self.beta2,
                "eps": self.eps,
            },
            "scalars": payload_scalars,
            "tensors": payload_tensors,
        }, path)
        self._debug_snapshots_written += 1
        print(json.dumps({
            "event": "optimizer_debug_snapshot",
            "step": int(step_count),
            "pair_index": int(global_idx),
            "pair_name": pair_name,
            "reason": reason,
            "path": path,
        }, sort_keys=True), flush=True)
        return path

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        # When basic diagnostics are enabled, take per-pair on probe steps
        # (so the diag block has the per-pair intermediates it consumes)
        # and batched everywhere else. The optimizer step count is tracked
        # per LoRA pair; any pair's count works since all advance in lockstep.
        is_probe_step = False
        next_step = (
            next(iter(self.pair_state.values())).get('step', 0) + 1
            if self.pair_state else 0
        )
        if self.log_basic_diagnostics and self.pair_state:
            is_probe_step = (next_step % self.diagnostics_every == 0)
        if self.precond_method == "higham":
            try:
                from .utils import HIGHAM_DEBUG
                if HIGHAM_DEBUG["enabled"]:
                    HIGHAM_DEBUG["step"] = int(next_step)
                    HIGHAM_DEBUG["call"] = 0
            except Exception:
                pass
        eligible = self._batched_path_eligible(is_probe_step=is_probe_step)
        # Per-step timing probe (env-gated; off in production by default).
        # Emits one JSON event per step with path taken and wall time.
        if os.environ.get("LORA_TIME_STEP", "0") == "1":
            import time as _t
            import json as _j
            import sys as _s
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = _t.perf_counter()
            if eligible:
                self._step_batched()
            else:
                self._step_per_pair()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = _t.perf_counter() - t0
            step_n = (next(iter(self.pair_state.values())).get('step', -1)
                      if self.pair_state else -1)
            _s.stdout.write(_j.dumps({
                "event": "optim_path_timing",
                "step": int(step_n),
                "path": "batched" if eligible else "per_pair",
                "is_probe_step": bool(is_probe_step),
                "log_basic_diagnostics": bool(self.log_basic_diagnostics),
                "elapsed_sec": float(elapsed),
            }) + "\n")
            _s.stdout.flush()
            return None
        # Per-section CudaTimer profiling (env-gated). Attaches `_step_timer`
        # so all `maybe_time(timer, name)` scopes in _step_batched and
        # _chord_tight_clean_polar_pipeline accumulate timings. After the step,
        # dump per-section ms summary as JSONL and reset for the next step.
        if os.environ.get("LORA_PROFILE_OPTIM", "0") == "1":
            from ._step_timer import CudaTimer
            device = next(iter(self.pairs))[0].device if self.pairs else torch.device("cuda")
            if not hasattr(self, "_step_timer") or self._step_timer is None:
                self._step_timer = CudaTimer(device)
            self._step_timer.reset()
            if eligible:
                self._step_batched()
            else:
                self._step_per_pair()
            summary = self._step_timer.summary()
            step_n = (next(iter(self.pair_state.values())).get('step', -1)
                      if self.pair_state else -1)
            payload = {
                "event": "optim_step_timing",
                "step": int(step_n),
                "path": "batched" if eligible else "per_pair",
                "sections": {
                    name: {"ms": stats["total_ms"], "n": int(stats["n"]),
                           "mean_ms": stats["mean_ms"]}
                    for name, stats in summary.items()
                },
                "total_section_ms": float(sum(s["total_ms"] for s in summary.values())),
            }
            print(json.dumps(payload, sort_keys=True), flush=True)
            return None
        if eligible:
            return self._step_batched()
        return self._step_per_pair()

    def _xgroup_section_a_dryrun(self, gs, lr):
        """Non-mutating prediction of the per-group prep stage (Adam,
        sigma_AB-hoist, precond refresh) used to feed the cross-group
        eigvalsh pre-flight. Bit-identical to what the main loop in
        `_step_batched` will compute moments later, because we use the
        same fp32 ops in the same order; just on temporary copies so the
        actual state buffers are left for the main loop to mutate.

        Assumes `gs['A_stack']`, `gs['B_stack']`, `gs['gA_stack']`,
        `gs['gB_stack']` are already populated (the main loop stages
        these unconditionally at the top of its iteration; we hoist that
        out to a separate top-level pass when xgroup_active).
        """
        indices = gs['indices']
        step_count = self.pair_state[indices[0]]['step']  # incremented upstream

        # Adam (non-mutating). out_of_place ops only.
        m_A = self.beta1 * gs['m_A'] + (1.0 - self.beta1) * gs['gA_stack']
        m_B = self.beta1 * gs['m_B'] + (1.0 - self.beta1) * gs['gB_stack']
        v_A = self.beta2 * gs['v_A'] + (1.0 - self.beta2) * gs['gA_stack'].pow(2)
        v_B = self.beta2 * gs['v_B'] + (1.0 - self.beta2) * gs['gB_stack'].pow(2)
        bc1 = 1.0 - self.beta1 ** step_count
        bc2 = 1.0 - self.beta2 ** step_count
        u_A = (m_A / bc1) / ((v_A / bc2).sqrt() + self.eps)
        u_B = (m_B / bc1) / ((v_B / bc2).sqrt() + self.eps)

        # sigma_AB hoist (read-only on A_stack/B_stack; v_init read-only).
        sigma_A_hoist, _ = _sigma_max_power_iter_batched(
            gs['A_stack'], v_init=gs.get('v_sigma_A'), n_iters=8)
        sigma_B_hoist, _ = _sigma_max_power_iter_batched(
            gs['B_stack'], v_init=gs.get('v_sigma_B'), n_iters=8)

        # Precond refresh prediction. Mirrors the main loop's gating.
        if (step_count - 1) % self.precond_refresh_every == 0:
            if self.disable_whitening:
                SA_half_inv = torch.eye(
                    gs['SA_half_inv'].shape[-1],
                    dtype=gs['SA_half_inv'].dtype,
                    device=gs['SA_half_inv'].device,
                ).expand_as(gs['SA_half_inv']).contiguous()
                SB_half_inv = torch.eye(
                    gs['SB_half_inv'].shape[-1],
                    dtype=gs['SB_half_inv'].dtype,
                    device=gs['SB_half_inv'].device,
                ).expand_as(gs['SB_half_inv']).contiguous()
            else:
                if self.curvature_whitening and gs.get('Scurv_A') is not None:
                    SA_grams = gs['Scurv_B']
                    SB_grams = gs['Scurv_A']
                    _lamA = _sigma_max_power_iter_batched(SA_grams, n_iters=8)[0]
                    _lamB = _sigma_max_power_iter_batched(SB_grams, n_iters=8)[0]
                else:
                    SA_grams = gs['A_stack'] @ gs['A_stack'].transpose(-2, -1)
                    SB_grams = gs['B_stack'].transpose(-2, -1) @ gs['B_stack']
                    _lamA = sigma_A_hoist.pow(2)
                    _lamB = sigma_B_hoist.pow(2)
                if self.precond_method == "higham":
                    from .utils import spd_inv_sqrt_higham_batched
                    SA_half_inv = spd_inv_sqrt_higham_batched(
                        SA_grams, n_iters=self.higham_iters, eps=self.delta,
                        eps_relative=self.precond_delta_relative,
                        lam_max=_lamA,
                        compute_dtype=self._higham_compute_dtype,
                    )
                    SB_half_inv = spd_inv_sqrt_higham_batched(
                        SB_grams, n_iters=self.higham_iters, eps=self.delta,
                        eps_relative=self.precond_delta_relative,
                        lam_max=_lamB,
                        compute_dtype=self._higham_compute_dtype,
                    )
                else:
                    # Per-pair eigh fallback rarely paired with the cross-group
                    # optimization at production scale; fall through to disable.
                    return None
        else:
            SA_half_inv = gs['SA_half_inv']
            SB_half_inv = gs['SB_half_inv']

        return {
            'u_A': u_A, 'u_B': u_B,
            'SA_half_inv': SA_half_inv, 'SB_half_inv': SB_half_inv,
            'sigma_A': sigma_A_hoist, 'sigma_B': sigma_B_hoist,
            'A_f': gs['A_stack'], 'B_f': gs['B_stack'],
        }

    def _xgroup_ssc_kappa_preflight(self, per_group_args, lr):
        """Optimization B: cross-shape-group eigvalsh batching for κ-adaptive SSC.

        Mirrors the picard math from `_chord_tight_clean_polar_pipeline` but
        stacks (X X^T) Grams across all shape groups into one eigvalsh +
        bisection call per (side, picard_iter). Each group has a different
        d_in / d_out but the SAME r (LoRA rank), so the Grams are uniformly
        (Ng, r, r) and stackable along the leading axis.

        Populates `gs['_xgroup_c_pre'][(side, n)] = c_per_pair` for each
        group; the subsequent per-group pipeline call sees this cache and
        skips its own eigvalsh.

        Cost: replaces 2 * picard_iters * G eigvalsh launches with
        2 * picard_iters launches. The duplicate MISR/matmul work in the
        pre-pass is small relative to eigvalsh launch overhead at r=256.

        Args
        ----
        per_group_args : list of dict, one per shape group, with keys:
            gs, A_f, B_f, u_A, u_B, SA_half_inv, SB_half_inv, sigma_A, sigma_B
        lr : float — learning rate (shared across groups).

        No return value — mutates each gs['_xgroup_c_pre'].
        """
        G = len(per_group_args)
        if G == 0:
            return
        # Uniform-r invariant. LoRA rank is the same across shape groups in
        # all currently-supported base models (OLMo-2-1B groups qkvo / gate-up
        # / down all share r=lora_r). Cross-group stacking relies on this:
        # grams are (Ng, r, r) and only stackable along the batch axis when r
        # matches. If a future base model violates this, the gating logic in
        # `_step_batched` must split the preflight per-r-bucket before
        # invocation rather than silently degrading.
        r_first = per_group_args[0]['A_f'].shape[-2]
        for entry in per_group_args[1:]:
            r_other = entry['A_f'].shape[-2]
            if r_other != r_first:
                raise RuntimeError(
                    f"_xgroup_ssc_kappa_preflight: heterogeneous LoRA rank "
                    f"across shape groups (r={r_first} vs r={r_other}); "
                    "cross-group eigvalsh batching requires uniform r. "
                    "Either set --ssc_kappa_cross_group_eigvalsh false to "
                    "fall back to per-group eigvalsh, or split per-r-bucket "
                    "in the caller."
                )
        r = r_first

        # Set up per-group state mirroring the pipeline §2.2–§2.5.
        states = []
        for entry in per_group_args:
            gs = entry['gs']
            A_f = entry['A_f']
            B_f = entry['B_f']
            u_A = entry['u_A']
            u_B = entry['u_B']
            SA_half_inv = entry['SA_half_inv']
            SB_half_inv = entry['SB_half_inv']
            sigma_A = entry['sigma_A']
            sigma_B = entry['sigma_B']
            N = A_f.shape[0]
            device, dtype = A_f.device, A_f.dtype
            # §2.2 σ_max already hoisted upstream (sigma_A, sigma_B).
            s_AB = sigma_A + sigma_B
            rho = lr / (s_AB + 1e-30)
            # §2.4 whitened Adam direction.
            X_A = SB_half_inv @ u_A
            X_B = u_B @ SA_half_inv
            # §2.5 pre-rescale via power-iter σ_max. Use cached warm-start
            # vectors from the gs (separate keys from the pipeline's, since
            # the pipeline will recompute its own σ_max(X_*) on the same X).
            # Sharing the warm-start vector across pre-pass and pipeline is
            # safe and slightly accelerates convergence.
            sigma_XA, v_sigma_XA = _sigma_max_power_iter_batched(
                X_A, v_init=gs.get('v_sigma_XA'), n_iters=8)
            sigma_XB, v_sigma_XB = _sigma_max_power_iter_batched(
                X_B, v_init=gs.get('v_sigma_XB'), n_iters=8)
            # NOTE: do NOT write these back to gs here — the pipeline below
            # will run the same power-iter starting from the same v_init and
            # write its own (identical) results back. Avoids ordering hazard.
            inv_XA = (1.0 / (sigma_XA + 1e-30)).unsqueeze(-1).unsqueeze(-1)
            inv_XB = (1.0 / (sigma_XB + 1e-30)).unsqueeze(-1).unsqueeze(-1)
            X_A = X_A * inv_XA
            X_B = X_B * inv_XB
            u_A_local = u_A * inv_XA
            u_B_local = u_B * inv_XB
            # Reset / install the cross-group c cache.
            gs['_xgroup_c_pre'] = {}
            states.append({
                'gs': gs, 'A_f': A_f, 'B_f': B_f,
                'u_A': u_A_local, 'u_B': u_B_local,
                'X_A': X_A, 'X_B': X_B,
                'SA_half_inv': SA_half_inv, 'SB_half_inv': SB_half_inv,
                'sigma_A': sigma_A, 'sigma_B': sigma_B,
                'rho': rho, 'N': N, 'device': device, 'dtype': dtype,
                'dA': torch.zeros_like(u_A_local),
                'dB': torch.zeros_like(u_B_local),
            })

        # Respect Optimization A (`ssc_kappa_cache_share_picard`): when
        # the per-group pipeline reuses n=0's solved c for n=1, the
        # pre-flight should only solve at n=0 and replicate c into the
        # (side, 1) cache slot. Otherwise the pipeline would see fresh
        # n=1 c from pre-flight while the share_picard semantics say
        # "reuse n=0 c" — a silent divergence vs the legacy path.
        share_picard = bool(self.ssc_kappa_cache_share_picard)
        # Picard outer loop: at each n, build X_A_eff/X_B_eff per group,
        # cross-group eigvalsh+bisect → scatter c → MISR per group →
        # update dA/dB per group for next iter.
        n_iters_to_solve = 1 if share_picard else self.picard_iters
        for n in range(n_iters_to_solve):
            # ---- A side ----
            X_A_eff_list = []
            for st in states:
                if n == 0:
                    X_A_eff_list.append(st['X_A'])
                else:
                    A_f, B_f = st['A_f'], st['B_f']
                    BT_dB_A = B_f.transpose(-2, -1) @ st['dB'] @ A_f
                    u_A_eff = st['u_A'] + (1.0 / lr) * BT_dB_A
                    if self.fw_linearization == "full":
                        # Full-FW self-terms (S_B_full @ dA). Skip here since
                        # cross-group with full-FW is not the production path;
                        # if both flags are set, disable the optimization.
                        return
                    X_A_eff_list.append(st['SB_half_inv'] @ u_A_eff)
            # d_in differs per group (e.g., OLMo qkvo d=2048 vs gate-up d=8192),
            # so we cannot cat X tensors along the batch axis. Compute grams
            # per group (each (Ng, r, r) — uniform shape) and cat those.
            G_X_list = [X @ X.transpose(-2, -1) for X in X_A_eff_list]
            G_X_stack = torch.cat(G_X_list, dim=0)  # (sum Ng, r, r)
            lam = torch.linalg.eigvalsh(G_X_stack).clamp_min(0.0)
            lam_max = lam.max(dim=-1, keepdim=True).values.clamp_min(1e-12)
            s_sq = lam / lam_max
            c_all = _solve_c_from_kappa_batched(
                s_sq, self.ssc_kappa, c_lo=1e-3, c_hi=1e3, iters=40,
            )
            # Scatter c back per group; run MISR per group to get P_A for dA.
            offset = 0
            for st, X_eff in zip(states, X_A_eff_list):
                Ng = X_eff.shape[0]
                c_g = c_all[offset:offset + Ng]
                offset += Ng
                st['gs']['_xgroup_c_pre'][('A', n)] = c_g.detach()
                P_A = _ssc_misr_batched(X_eff, c=c_g, nsteps=self.ssc_nsteps).float()
                st['P_A'] = P_A
                st['X_A_eff'] = X_eff

            # ---- B side ----
            X_B_eff_list = []
            for st in states:
                if n == 0:
                    X_B_eff_list.append(st['X_B'])
                else:
                    A_f, B_f = st['A_f'], st['B_f']
                    B_dA_AT = B_f @ st['dA'] @ A_f.transpose(-2, -1)
                    u_B_eff = st['u_B'] + (1.0 / lr) * B_dA_AT
                    X_B_eff_list.append(u_B_eff @ st['SA_half_inv'])
            # Grams are X^T X for B (X_B is (Ng, d_out, r)).
            G_X_list = [X.transpose(-2, -1) @ X for X in X_B_eff_list]
            G_X_stack = torch.cat(G_X_list, dim=0)  # (sum Ng, r, r)
            lam = torch.linalg.eigvalsh(G_X_stack).clamp_min(0.0)
            lam_max = lam.max(dim=-1, keepdim=True).values.clamp_min(1e-12)
            s_sq = lam / lam_max
            c_all = _solve_c_from_kappa_batched(
                s_sq, self.ssc_kappa, c_lo=1e-3, c_hi=1e3, iters=40,
            )
            offset = 0
            for st, X_eff in zip(states, X_B_eff_list):
                Ng = X_eff.shape[0]
                c_g = c_all[offset:offset + Ng]
                offset += Ng
                st['gs']['_xgroup_c_pre'][('B', n)] = c_g.detach()
                P_B = _ssc_misr_batched(X_eff, c=c_g, nsteps=self.ssc_nsteps).float()
                st['P_B'] = P_B
                st['X_B_eff'] = X_eff

            # ---- Compute dA, dB for n+1 (skip if last iter) ----
            if n + 1 < n_iters_to_solve:
                for st in states:
                    geo_A = st['SB_half_inv'] @ st['P_A']
                    geo_B = st['P_B'] @ st['SA_half_inv']
                    op_geoA_b, _ = _sigma_max_power_iter_batched(
                        geo_A, v_init=None, n_iters=8)
                    op_geoB_b, _ = _sigma_max_power_iter_batched(
                        geo_B, v_init=None, n_iters=8)
                    rho_unsq = st['rho'].unsqueeze(-1).unsqueeze(-1)
                    op_geoA = (op_geoA_b + 1e-30).unsqueeze(-1).unsqueeze(-1)
                    op_geoB = (op_geoB_b + 1e-30).unsqueeze(-1).unsqueeze(-1)
                    st['dA'] = -(rho_unsq / op_geoA) * geo_A
                    st['dB'] = -(self.lora_plus_multiplier * rho_unsq / op_geoB) * geo_B

        # When share_picard, replicate the n=0 c into the remaining
        # picard slots so the per-group `_polar` fast-path picks it up
        # for n>=1 and produces the same MISR output as the share_picard
        # cache would have.
        if share_picard:
            for st in states:
                c_pre = st['gs']['_xgroup_c_pre']
                c_A0 = c_pre.get(('A', 0))
                c_B0 = c_pre.get(('B', 0))
                for n_extra in range(1, self.picard_iters):
                    if c_A0 is not None:
                        c_pre[('A', n_extra)] = c_A0
                    if c_B0 is not None:
                        c_pre[('B', n_extra)] = c_B0
                # Also populate the share_picard cache key the per-group
                # pipeline will look up at refresh-due boundaries on the
                # next step. Mirrors what the per-group eigvalsh path
                # would have written via `gs[cache_key] = c_solved.detach()`.
                if c_A0 is not None:
                    st['gs']['ssc_c_cached_A'] = c_A0
                if c_B0 is not None:
                    st['gs']['ssc_c_cached_B'] = c_B0

    def _chord_tight_clean_polar_pipeline(
        self, gs, A_f, B_f, u_A, u_B, SA_half_inv, SB_half_inv, lr, timer,
        sigma_A=None, sigma_B=None, step_count=None,
    ):
        """Algorithm 2′ — chord-tight-clean polar pipeline. Walkthrough +
        FLOP budget: `docs/notes/polar_product/algorithm_clean_implementation.md`.
        Stage labels below (§2.2–§2.7) cross-reference that doc.

        Inputs `u_A`, `u_B` are the post-Adam-direction update (doc §2.1 done
        upstream); `SA_half_inv`, `SB_half_inv` are the refreshed Higham
        whiteners (doc §2.3 done upstream); `sigma_A`, `sigma_B` are the
        optional caller-hoisted σ_max values (per doc §7 "Done").

        Behavior knobs:
          - `self.ns_form ∈ {"gram", "gram-norestart", "rect"}`. Canonical = "gram"
            (Dao 2026 Alg 3, fp16+restart at τ=2 — doc §5).
          - `self.htmuon_p` (default None): when set, applies an extra
            σ→σ^p polishing P ← (X Xᵀ)^(p/2) · polar(X). None ⇒ bit-identical
            to clean NS, not described in the algorithm-clean doc.

        Returns a dict whose keys match the locals the caller's downstream
        diagnostic-emission block consumes.
        """
        N = A_f.shape[0]
        device, dtype = A_f.device, A_f.dtype

        def _b11(t):
            return t.unsqueeze(-1).unsqueeze(-1)

        def _polar(X, side=None, n=None):
            if self.polar_method == "ssc":
                # SPECTRA soft spectral clipping in place of NS polar map.
                # Input is post-§2.5-rescale so σ_max(X) ≈ 1; ssc_c is in
                # those units (c ≲ 1 produces meaningful clipping).
                if self.ssc_kappa is not None:
                    # Optimization B fast path: cross-group eigvalsh has
                    # already computed c for this (side, n) in a pre-pass
                    # in `_step_batched`. Skip eigvalsh + bisect; just MISR.
                    xg_pre = gs.get('_xgroup_c_pre')
                    if xg_pre is not None and (side, n) in xg_pre:
                        c_pre = xg_pre[(side, n)]
                        out = _ssc_misr_batched(X, c=c_pre, nsteps=self.ssc_nsteps)
                        if side is not None:
                            gs[f'ssc_c_last_{side}'] = c_pre.detach()
                        return out.float()
                    # κ-adaptive: solve c per-pair per-step from target κ
                    # (Appendix C.5 state-dependent interpretation).
                    # Refresh schedule: when ssc_kappa_refresh_every>1, solve
                    # c every N steps and reuse cached c between refreshes
                    # via the cheap _ssc_misr_batched (no eigvalsh+bisect).
                    # Cache key is per-(side, Picard iter n) so n=0/n=1 don't
                    # collide. Refresh boundary uses step_count (1-indexed
                    # matching precond_refresh_every).
                    N = self.ssc_kappa_refresh_every
                    M = self.ssc_kappa_warmup_steps
                    # Optimization A: when share_picard=True, use one
                    # cache slot per side, shared across Picard inner iters
                    # (n=0 solves; n=1 reuses). When False, fall back to per-n
                    # caches (pre-flag behavior). See __init__ for the drift
                    # justification.
                    share_picard = self.ssc_kappa_cache_share_picard
                    if share_picard:
                        cache_key = f'ssc_c_cached_{side}'
                        stamp_key = f'ssc_c_cached_{side}_step'
                    else:
                        cache_key = f'ssc_c_cached_{side}_n{n}'
                        stamp_key = None
                    # Picard-share short-circuit: at n>0, if n=0 already solved
                    # (and stamped) this step, reuse without re-solving — this
                    # is the optimization, independent of the cross-step
                    # refresh schedule (N).
                    picard_reuse = (
                        share_picard
                        and n is not None and n > 0
                        and cache_key in gs
                        and stamp_key is not None
                        and gs.get(stamp_key) == step_count
                    )
                    refresh_due = (not picard_reuse) and (
                        N == 1
                        or step_count is None
                        or step_count <= M
                        or (step_count - 1) % N == 0
                        or cache_key not in gs
                    )
                    in_warmup = (step_count is not None and step_count <= M)
                    if refresh_due:
                        if self.ssc_kappa_solver == "stable_rank":
                            out, c_solved = _ssc_adaptive_stable_rank_batched(
                                X, kappa=self.ssc_kappa, nsteps=self.ssc_nsteps,
                            )
                        elif self.ssc_kappa_solver == "misr_bisect":
                            # Warm-start from prior c if cached; else fall back
                            # to eigvalsh once to seed (K=3 with full-range
                            # bracket is too coarse for a fresh start).
                            # ALSO: during warmup (step_count <= M_warmup), the
                            # polar input X spectrum changes rapidly (B starts
                            # at zero with lora_init_b=zero; SB^{-1/2} is
                            # damping-only at step 1, then drastically different
                            # at step 2). Cached c from step 1 is meaningless
                            # for step 2's spectrum → kpar bracket misses
                            # true c → 100x errors observed in DIAG. Force
                            # eigvalsh during warmup to bypass.
                            c_init = gs.get(cache_key)
                            if c_init is None or in_warmup:
                                out, c_solved = _ssc_adaptive_kappa_batched(
                                    X, kappa=self.ssc_kappa, nsteps=self.ssc_nsteps,
                                )
                            else:
                                if self.ssc_kappa_bisect_mode == "parallel":
                                    out, c_solved = _ssc_misr_bisect_batched_kpar(
                                        X, kappa=self.ssc_kappa,
                                        K=self.ssc_kappa_bisect_iters,
                                        nsteps=self.ssc_nsteps, c_init=c_init,
                                        nsteps_eval=self.ssc_kappa_bisect_nsteps_eval,
                                    )
                                else:
                                    out, c_solved = _ssc_misr_bisect_batched(
                                        X, kappa=self.ssc_kappa,
                                        K=self.ssc_kappa_bisect_iters,
                                        nsteps=self.ssc_nsteps, c_init=c_init,
                                    )
                        else:
                            out, c_solved = _ssc_adaptive_kappa_batched(
                                X, kappa=self.ssc_kappa, nsteps=self.ssc_nsteps,
                            )
                        if N > 1 or share_picard:
                            # Stash for the next N-1 steps. Detach to break
                            # any spurious autograd ties (we run under
                            # @torch.no_grad anyway). When share_picard=True,
                            # also stash at N=1 so the n=1 Picard inner iter
                            # can reuse the c solved at n=0; stamp the step so
                            # the n>0 short-circuit only triggers within the
                            # same step.
                            c_cache = c_solved.detach()
                            beta = self.ssc_kappa_cache_ema_beta
                            if (
                                beta is not None
                                and cache_key in gs
                                and not in_warmup
                            ):
                                prev = gs[cache_key].to(
                                    device=c_cache.device, dtype=c_cache.dtype
                                )
                                # c is positive and diagnostics are log-error
                                # based, so smooth in log-c units.
                                c_cache = (
                                    beta * prev.clamp_min(1e-30).log()
                                    + (1.0 - beta)
                                    * c_cache.clamp_min(1e-30).log()
                                ).exp()
                            gs[cache_key] = c_cache
                            if share_picard and stamp_key is not None:
                                gs[stamp_key] = step_count
                    else:
                        cached_c = gs[cache_key]
                        out = _ssc_misr_batched(
                            X, c=cached_c, nsteps=self.ssc_nsteps,
                        )
                        c_solved = cached_c
                    if side is not None:
                        # Stash the realized per-pair c for diagnostic logging.
                        # Last polar call wins (n=k-1 of Picard); fine since
                        # the cross-coupling-corrected iterate is what gets
                        # applied to the weights.
                        gs[f'ssc_c_last_{side}'] = c_solved.detach()
                    # Diagnostic: compare the actually-used c against eigvalsh
                    # ground truth on the SAME X. Catches kpar-grid-misses or
                    # stale-cache drift. Doubles eigvalsh work — flag-gated.
                    if (
                        self.ssc_kappa_diagnose_eigvalsh
                        and side is not None
                        and step_count is not None
                        and step_count >= self.ssc_kappa_diagnose_start_step
                    ):
                        with torch.no_grad():
                            _, c_eigvalsh = _ssc_adaptive_kappa_batched(
                                X, kappa=self.ssc_kappa, nsteps=self.ssc_nsteps,
                            )
                            log_err = (c_solved.log() - c_eigvalsh.log()).abs()
                            abs_err = (c_solved - c_eigvalsh).abs()
                            rel_err = abs_err / c_eigvalsh.abs().clamp_min(1e-30)
                            c_ema_ref = None
                            ema_beta = self.ssc_kappa_diag_ema_beta
                            if ema_beta is not None:
                                ema_key = f'{cache_key}_diag_true_ema'
                                c_true_detached = c_eigvalsh.detach()
                                if ema_key in gs and not in_warmup:
                                    prev = gs[ema_key].to(
                                        device=c_true_detached.device,
                                        dtype=c_true_detached.dtype,
                                    )
                                    c_ema_ref = (
                                        ema_beta
                                        * prev.clamp_min(1e-30).log()
                                        + (1.0 - ema_beta)
                                        * c_true_detached.clamp_min(1e-30).log()
                                    ).exp()
                                else:
                                    c_ema_ref = c_true_detached
                                gs[ema_key] = c_ema_ref.detach()
                            # Boundary detector: when refresh_due via kpar, the
                            # winner is on the grid edge if |log(c_used/c_init)|
                            # is within eps of log_window. picard_reuse / non-
                            # kpar refresh paths have no bracket, so n_boundary=0.
                            n_boundary = 0
                            if (refresh_due and not picard_reuse
                                    and self.ssc_kappa_solver == "misr_bisect"
                                    and self.ssc_kappa_bisect_mode == "parallel"
                                    and 'c_init' in dir()):
                                pass  # c_init is in the enclosing scope
                            def _put_stats(payload, prefix, values):
                                payload[f"{prefix}_p50"] = float(values.median().item())
                                payload[f"{prefix}_p99"] = float(
                                    values.quantile(0.99).item()
                                    if values.numel() > 1
                                    else values.max().item()
                                )
                                payload[f"{prefix}_max"] = float(values.max().item())

                            payload = {
                                "event": "ssc_c_diag",
                                "step": int(step_count),
                                "side": str(side),
                                "n": int(n) if n is not None else -1,
                                "refresh_due": bool(refresh_due),
                                "picard_reuse": bool(picard_reuse),
                                "n_pairs": int(log_err.numel()),
                                "log_err_p50": float(log_err.median().item()),
                                "log_err_p99": float(
                                    log_err.quantile(0.99).item()
                                    if log_err.numel() > 1
                                    else log_err.max().item()
                                ),
                                "log_err_max": float(log_err.max().item()),
                                "abs_err_p50": float(abs_err.median().item()),
                                "abs_err_p99": float(
                                    abs_err.quantile(0.99).item()
                                    if abs_err.numel() > 1
                                    else abs_err.max().item()
                                ),
                                "abs_err_max": float(abs_err.max().item()),
                                "rel_err_p50": float(rel_err.median().item()),
                                "rel_err_p99": float(
                                    rel_err.quantile(0.99).item()
                                    if rel_err.numel() > 1
                                    else rel_err.max().item()
                                ),
                                "rel_err_max": float(rel_err.max().item()),
                                "c_used_p50": float(c_solved.median().item()),
                                "c_used_p99": float(
                                    c_solved.quantile(0.99).item()
                                    if c_solved.numel() > 1
                                    else c_solved.max().item()
                                ),
                                "c_used_max": float(c_solved.max().item()),
                                "c_true_p50": float(c_eigvalsh.median().item()),
                                "c_true_p99": float(
                                    c_eigvalsh.quantile(0.99).item()
                                    if c_eigvalsh.numel() > 1
                                    else c_eigvalsh.max().item()
                                ),
                                "c_true_max": float(c_eigvalsh.max().item()),
                                "kpar_log_window": float(0.5),
                                "kpar_K": int(self.ssc_kappa_bisect_iters)
                                          if self.ssc_kappa_solver == "misr_bisect" else -1,
                            }
                            if c_ema_ref is not None:
                                ema_log_err = (
                                    c_solved.log() - c_ema_ref.log()
                                ).abs()
                                ema_abs_err = (c_solved - c_ema_ref).abs()
                                ema_rel_err = (
                                    ema_abs_err
                                    / c_ema_ref.abs().clamp_min(1e-30)
                                )
                                true_ema_log_err = (
                                    c_eigvalsh.log() - c_ema_ref.log()
                                ).abs()
                                true_ema_abs_err = (c_eigvalsh - c_ema_ref).abs()
                                true_ema_rel_err = (
                                    true_ema_abs_err
                                    / c_ema_ref.abs().clamp_min(1e-30)
                                )
                                payload["diag_ema_beta"] = float(ema_beta)
                                _put_stats(payload, "ema_ref_log_err", ema_log_err)
                                _put_stats(payload, "ema_ref_abs_err", ema_abs_err)
                                _put_stats(payload, "ema_ref_rel_err", ema_rel_err)
                                _put_stats(payload, "true_ema_log_err", true_ema_log_err)
                                _put_stats(payload, "true_ema_abs_err", true_ema_abs_err)
                                _put_stats(payload, "true_ema_rel_err", true_ema_rel_err)
                                _put_stats(payload, "c_ema", c_ema_ref)
                            print(json.dumps(payload, sort_keys=True), flush=True)
                            if (
                                self.debug_optimizer_state
                                and step_count % self.debug_optimizer_state_every == 0
                                and step_count >= self.debug_optimizer_state_start_step
                            ):
                                pair_indices = list(gs.get('indices', []))
                                pair_names = [
                                    self.pair_names[gi]
                                    if gi < len(self.pair_names) else f"pair_{gi}"
                                    for gi in pair_indices
                                ]
                                pair_payload = {
                                    "event": "ssc_c_pair_diag",
                                    "step": int(step_count),
                                    "side": str(side),
                                    "n": int(n) if n is not None else -1,
                                    "refresh_due": bool(refresh_due),
                                    "picard_reuse": bool(picard_reuse),
                                    "pair_indices": [int(i) for i in pair_indices],
                                    "pair_names": pair_names,
                                    "c_used": _json_list_from_tensor(c_solved),
                                    "c_true": _json_list_from_tensor(c_eigvalsh),
                                    "log_err": _json_list_from_tensor(log_err),
                                    "abs_err": _json_list_from_tensor(abs_err),
                                    "rel_err": _json_list_from_tensor(rel_err),
                                }
                                if c_ema_ref is not None:
                                    pair_payload.update({
                                        "diag_ema_beta": float(ema_beta),
                                        "c_ema": _json_list_from_tensor(c_ema_ref),
                                        "ema_ref_log_err": _json_list_from_tensor(
                                            ema_log_err
                                        ),
                                        "ema_ref_abs_err": _json_list_from_tensor(
                                            ema_abs_err
                                        ),
                                        "ema_ref_rel_err": _json_list_from_tensor(
                                            ema_rel_err
                                        ),
                                        "true_ema_log_err": _json_list_from_tensor(
                                            true_ema_log_err
                                        ),
                                        "true_ema_abs_err": _json_list_from_tensor(
                                            true_ema_abs_err
                                        ),
                                        "true_ema_rel_err": _json_list_from_tensor(
                                            true_ema_rel_err
                                        ),
                                    })
                                print(json.dumps(pair_payload, sort_keys=True), flush=True)
                    return out.float()
                return _ssc_misr_batched(X, c=self.ssc_c, nsteps=self.ssc_nsteps).float()
            # §2.5 has already spec-normed X so σ_max(X) = 1. Pass
            # pre_norm='none' so the NS/polar-express functions don't
            # re-shrink the input via their default Frobenius pre-norm.
            # A redundant Frob pre-norm here would divide σ_max further
            # by ‖X‖_F = √(stable_rank), pushing the iterate far from
            # the σ=1 fixed point and leaving 5-iter Schulz incomplete
            # (whitening_fraction ≈ 0.72 instead of ≈ 1.0). The legacy
            # behavior is recoverable by setting pre_norm='frob' below.
            ctc_pre_norm = "none"
            if self.polar_method == "polar_express":
                # Amsel et al. 2505.16932 quintic-Remez polar in batched Gram
                # form. Mirrors the ns_form=gram path but with Polar Express
                # coefficients in place of cubic Muon.
                return _polar_express_gram_batched(
                    X, nsteps=self.ns_steps, pre_norm=ctc_pre_norm,
                ).float()
            if self.ns_form == "gram":
                return _newton_schulz_gram_batched(
                    X, nsteps=self.ns_steps, pre_norm=ctc_pre_norm,
                ).float()
            if self.ns_form == "gram-norestart":
                return _newton_schulz_gram_batched(
                    X, nsteps=self.ns_steps, restart_at=None,
                    pre_norm=ctc_pre_norm,
                ).float()
            return _newton_schulz_batched(
                X, nsteps=self.ns_steps, dtype=torch.bfloat16,
                pre_norm=ctc_pre_norm,
            ).float()

        # §2.2 σ_max(A), σ_max(B) → ρ = η/s. Warm-started power iter on raw
        #      factors. When caller passes sigma_A/sigma_B (λ_max hoist:
        #      `_step_batched` shares these with Higham's damping), reuse.
        with maybe_time(timer, "chord_tight_clean_sigma_AB"):
            if sigma_A is None or sigma_B is None:
                sigma_A, v_sigma_A = _sigma_max_power_iter_batched(
                    A_f, v_init=gs.get('v_sigma_A'), n_iters=8)
                sigma_B, v_sigma_B = _sigma_max_power_iter_batched(
                    B_f, v_init=gs.get('v_sigma_B'), n_iters=8)
                gs['v_sigma_A'] = v_sigma_A
                gs['v_sigma_B'] = v_sigma_B
            s_AB = sigma_A + sigma_B                           # doc-name: s
            rho = lr / (s_AB + 1e-30)                          # (N,)

        # §2.4 Whitened Adam direction. Computed once; reused for pre-rescale
        #      and for the n≥1 polar input.
        with maybe_time(timer, "chord_tight_clean_whiten_input"):
            X_A = SB_half_inv @ u_A                            # (N, r, d_in)
            X_B = u_B @ SA_half_inv                            # (N, d_out, r)

        # §2.5 Pre-rescale: divide X_A, X_B by σ_max(X_A), σ_max(X_B).
        #      After this, σ_max(X_A) = σ_max(X_B) = 1 by construction.
        #      The SAME divisors are applied to u_A, u_B so that the n≥1
        #      cross-coupling (which mixes u with dA, dB derived from the
        #      rescaled X) stays consistent — this is load-bearing.
        with maybe_time(timer, "chord_tight_clean_pre_rescale"):
            sigma_XA, v_sigma_XA = _sigma_max_power_iter_batched(
                X_A, v_init=gs.get('v_sigma_XA'), n_iters=8)
            sigma_XB, v_sigma_XB = _sigma_max_power_iter_batched(
                X_B, v_init=gs.get('v_sigma_XB'), n_iters=8)
            gs['v_sigma_XA'] = v_sigma_XA
            gs['v_sigma_XB'] = v_sigma_XB
            inv_XA = _b11(1.0 / (sigma_XA + 1e-30))
            inv_XB = _b11(1.0 / (sigma_XB + 1e-30))
            X_A = X_A * inv_XA
            X_B = X_B * inv_XB
            u_A = u_A * inv_XA
            u_B = u_B * inv_XB

        # §2.6 Picard outer loop. dA, dB initialized to zero so the n=0 iter
        #      sees no cross-coupling; the pre-loop sentinels for P_A, P_B,
        #      geo_A, geo_B, op_geoA_b, op_geoB_b guard the return dict in
        #      the degenerate picard_iters=0 config.
        dA = torch.zeros_like(u_A)
        dB = torch.zeros_like(u_B)
        # Picard coupling coefficient (1/η, Lemma 1). Stored as (N, 1, 1)
        # so downstream chain-tensors emission sees the expected shape.
        picard_coeff_s = torch.full((N, 1, 1), 1.0 / lr, device=device, dtype=dtype)

        u_A_eff, u_B_eff = u_A, u_B
        P_A = P_B = geo_A = geo_B = None
        op_geoA_b = op_geoB_b = None
        op_geoA = op_geoB = None
        BT_dB_A = B_dA_AT = None
        dA_prev_picard = dB_prev_picard = None
        X_A_eff = X_B_eff = None
        picard_trace = {}

        slots_A = gs.setdefault('v_op_geoA_slots', [None] * self.picard_iters)
        slots_B = gs.setdefault('v_op_geoB_slots', [None] * self.picard_iters)
        track_sigma_guard = (
            bool(self.log_non_finite)
            and step_count is not None
            and _is_main_process()
        )
        if track_sigma_guard:
            group_global_indices = list(gs.get('indices', range(N)))
            pair_names_in_group = [
                self.pair_names[gi] if gi < len(self.pair_names) else f"pair_{gi}"
                for gi in group_global_indices
            ]
        else:
            group_global_indices = None
            pair_names_in_group = None

        def _trace_picard(n, **items):
            if not track_sigma_guard:
                return
            for name, value in items.items():
                if value is not None:
                    picard_trace[f"{name}_n{n}"] = value

        # Full-FW self-term grams (algorithm_tight_chord.md §6). Materialized
        # once outside the Picard loop; both r×r and constant across iters.
        # Effective δ matches the Higham/eigh damping (relative ⇒ δ·σ_max²,
        # absolute ⇒ δ). σ_A, σ_B already in scope from §2.2.
        if self.fw_linearization == "full":
            r = A_f.shape[-2]
            eye_r = torch.eye(r, device=device, dtype=dtype).expand(N, r, r)
            if self.precond_delta_relative:
                delta_eff_A = self.delta * (sigma_A ** 2)        # (N,)
                delta_eff_B = self.delta * (sigma_B ** 2)        # (N,)
                S_A_full = (A_f @ A_f.transpose(-2, -1)
                            + delta_eff_A.view(N, 1, 1) * eye_r)
                S_B_full = (B_f.transpose(-2, -1) @ B_f
                            + delta_eff_B.view(N, 1, 1) * eye_r)
            else:
                S_A_full = A_f @ A_f.transpose(-2, -1) + self.delta * eye_r
                S_B_full = B_f.transpose(-2, -1) @ B_f + self.delta * eye_r
        else:
            S_A_full = S_B_full = None

        for n in range(self.picard_iters):
            with maybe_time(timer, "chord_tight_clean_picard"):
                if n == 0:
                    u_A_eff, u_B_eff = u_A, u_B
                    X_A_eff, X_B_eff = X_A, X_B
                else:
                    # 1/η cross-coupling on the whitened polar input:
                    # X_A^eff = S_B^{-1/2} (u_A + (1/η) Bᵀ dB A).
                    dA_prev_picard = dA
                    dB_prev_picard = dB
                    # Associate to keep the intermediate at (N, r, r), never the
                    # (N, d_out, d_in) outer-product shape. Matmul is associative
                    # so this is bit-for-bit the same map up to fp rounding, but
                    # avoids a ~d_out·d_in materialization that OOMs at 8B/r256.
                    BT_dB_A = (B_f.transpose(-2, -1) @ dB) @ A_f     # (N, r, d_in) via (N, r, r)
                    B_dA_AT = B_f @ (dA @ A_f.transpose(-2, -1))     # (N, d_out, r) via (N, r, r)
                    u_A_eff = u_A + (1.0 / lr) * BT_dB_A
                    u_B_eff = u_B + (1.0 / lr) * B_dA_AT
                    # Full-FW (§6) self-terms: keep block's own previous
                    # contribution in the polar input. Anchored path skips.
                    if self.fw_linearization == "full":
                        u_A_eff = u_A_eff + (1.0 / lr) * (S_B_full @ dA)
                        u_B_eff = u_B_eff + (1.0 / lr) * (dB @ S_A_full)
                    X_A_eff = SB_half_inv @ u_A_eff
                    X_B_eff = u_B_eff @ SA_half_inv

                # Polar map via Newton-Schulz (canonical: gram, fp16+restart).
                P_A = _polar(X_A_eff, side='A', n=n)
                P_B = _polar(X_B_eff, side='B', n=n)

                # HTMuon σ→σ^p sub-mode (silent when htmuon_p is None).
                # Applies U Σ^p V^T = (X Xᵀ)^(p/2) · polar(X).
                if self.htmuon_p is not None:
                    from .utils import spd_power_batched
                    G_A = X_A_eff @ X_A_eff.transpose(-2, -1)               # (N, r, r)
                    G_B = X_B_eff.transpose(-2, -1) @ X_B_eff               # (N, r, r)
                    G_A_phalf = spd_power_batched(G_A, self.htmuon_p / 2.0)
                    G_B_phalf = spd_power_batched(G_B, self.htmuon_p / 2.0)
                    P_A = G_A_phalf @ P_A
                    P_B = P_B @ G_B_phalf

                # Unwhiten back to factor space.
                geo_A = SB_half_inv @ P_A                              # (N, r, d_in)
                geo_B = P_B @ SA_half_inv                              # (N, d_out, r)

                # Site-C σ_max(geo). Warm-start keyed by Picard iter n via
                # pre-allocated slot lists (dynamic-string dict keys would
                # graph-break under torch.compile).
                if track_sigma_guard:
                    op_geoA_b, v_op_geoA, guard_A = _sigma_max_power_iter_batched(
                        geo_A, v_init=slots_A[n], n_iters=8, return_info=True)
                    op_geoB_b, v_op_geoB, guard_B = _sigma_max_power_iter_batched(
                        geo_B, v_init=slots_B[n], n_iters=8, return_info=True)
                    _emit_sigma_guard_event(
                        step_count, site="site_c_geo", side="A", n=n,
                        guard_info=guard_A,
                        pair_names_in_group=pair_names_in_group,
                        group_global_indices=group_global_indices,
                    )
                    _emit_sigma_guard_event(
                        step_count, site="site_c_geo", side="B", n=n,
                        guard_info=guard_B,
                        pair_names_in_group=pair_names_in_group,
                        group_global_indices=group_global_indices,
                    )
                else:
                    op_geoA_b, v_op_geoA = _sigma_max_power_iter_batched(
                        geo_A, v_init=slots_A[n], n_iters=8)
                    op_geoB_b, v_op_geoB = _sigma_max_power_iter_batched(
                        geo_B, v_init=slots_B[n], n_iters=8)
                slots_A[n] = v_op_geoA
                slots_B[n] = v_op_geoB

                rho_unsq = _b11(rho)
                op_geoA = _b11(op_geoA_b + 1e-30)
                op_geoB = _b11(op_geoB_b + 1e-30)
                # §2.7 Updates (caller applies A += dA, B += dB).
                dA = -(rho_unsq / op_geoA) * geo_A
                dB = -(self.lora_plus_multiplier * rho_unsq / op_geoB) * geo_B
                trace_items = {
                    "u_A_eff": u_A_eff,
                    "u_B_eff": u_B_eff,
                    "X_A_eff": X_A_eff,
                    "X_B_eff": X_B_eff,
                    "P_A": P_A,
                    "P_B": P_B,
                    "geo_A": geo_A,
                    "geo_B": geo_B,
                    "op_geoA_b": op_geoA_b,
                    "op_geoB_b": op_geoB_b,
                    "dA": dA,
                    "dB": dB,
                }
                if n > 0:
                    trace_items.update({
                        "BT_dB_A": BT_dB_A,
                        "B_dA_AT": B_dA_AT,
                    })
                if self.polar_method == "ssc" and self.ssc_kappa is not None:
                    trace_items.update({
                        "ssc_c_A": gs.get("ssc_c_last_A"),
                        "ssc_c_B": gs.get("ssc_c_last_B"),
                    })
                _trace_picard(n, **trace_items)

        return {
            "u_A": u_A, "u_B": u_B,
            "SA_half_inv_k": SA_half_inv, "SB_half_inv_k": SB_half_inv,
            "sigma_A": sigma_A, "sigma_B": sigma_B,
            "rho": rho, "picard_coeff_s": picard_coeff_s,
            "u_A_eff": u_A_eff, "u_B_eff": u_B_eff,
            "X_A": X_A, "X_B": X_B,
            "P_A": P_A, "P_B": P_B,
            "geo_A": geo_A, "geo_B": geo_B,
            "op_geoA_b": op_geoA_b, "op_geoB_b": op_geoB_b,
            "op_geoA": op_geoA, "op_geoB": op_geoB,
            "dA": dA, "dB": dB,
            "dA_prev_picard": dA_prev_picard,
            "dB_prev_picard": dB_prev_picard,
            "BT_dB_A": BT_dB_A,
            "B_dA_AT": B_dA_AT,
            "X_A_eff": X_A_eff,
            "X_B_eff": X_B_eff,
            "s_AB": s_AB,
            "picard_trace": picard_trace,
        }

    @torch.no_grad()
    def _step_batched(self):
        """Production hot path: shape-grouped 3D buffers + batched primitives.

        Behaviorally equivalent to `_step_per_pair` (verified by
        `tests/test_polar_product_batched_equivalence.py`) under the eligibility
        conditions in `_batched_path_eligible`. Keeps the same per-pair
        precond_refresh (eigh / higham per pair) since precond batching has its
        own algorithmic risk story; just removes the launch storm from Adam,
        polar NS, polar unwhiten/rescale, and apply.
        """
        lr = self.param_groups[0]["lr"]
        timer = getattr(self, "_step_timer", None)

        # NaN-trigger detector: scan every pair's (A, B, grad_A, grad_B) for
        # non-finite entries BEFORE consuming gradients. Identifies which
        # pair / which tensor went bad at the moment of failure, and dumps
        # the prior step's per-pair stats so the precursor state is
        # captured. Gated on `log_non_finite` because the kernel-launch
        # cost (~448 isfinite reductions at r=256, plus the end-of-step
        # chain check below) compounds to ~10% wall overhead. Default OFF;
        # turn on with --log_non_finite for NaN-debugging runs.
        step_now = (next(iter(self.pair_state.values())).get('step', 0) + 1
                    if self.pair_state else 1)
        log_non_finite_now = (
            self.log_non_finite
            and step_now >= self.log_non_finite_start_step
        )
        if log_non_finite_now:
            for i, (A, B) in enumerate(self.pairs):
                gA, gB = A.grad, B.grad
                checks = {
                    "A": bool(~torch.isfinite(A).all()) if A.numel() else False,
                    "B": bool(~torch.isfinite(B).all()) if B.numel() else False,
                    "grad_A": bool(~torch.isfinite(gA).all()) if gA is not None else False,
                    "grad_B": bool(~torch.isfinite(gB).all()) if gB is not None else False,
                }
                if any(checks.values()):
                    name = self.pair_names[i] if i < len(self.pair_names) else f"pair_{i}"
                    last_diag = self.pair_state.get(i, {}).get('last_diag')
                    _emit_non_finite_event(step_now, i, name, checks, last_diag)

        # Optimization B (cross-group eigvalsh batching for κ-adaptive SSC):
        # When active, run Adam + precond + sigma_AB-hoist for every shape
        # group up-front, then call `_xgroup_ssc_kappa_preflight` once to
        # compute c per (side, picard iter) via a single stacked eigvalsh.
        # The main per-group loop below skips its own eigvalsh calls
        # (intercepted in `_chord_tight_clean_polar_pipeline._polar`).
        xgroup_active = (
            self.ssc_kappa_cross_group_eigvalsh
            and self.magnitude_rule == "spectral_chord_tight_clean"
            and self.polar_method == "ssc"
            and self.ssc_kappa is not None
            and self.ssc_kappa_solver == "eigvalsh"
            and self.fw_linearization != "full"
            and len(self.group_state) > 1
        )
        # Skip preflight when no group needs a c-refresh this step. Without this
        # gate the preflight runs unconditionally, paying full eigvalsh + MISR +
        # power-iter cost every step and silently bypassing the refresh schedule
        # that the per-group fast path would otherwise honor.
        if xgroup_active:
            N_refresh = self.ssc_kappa_refresh_every
            M_warmup = self.ssc_kappa_warmup_steps
            share_picard = self.ssc_kappa_cache_share_picard
            any_refresh_needed = False
            for gs in self.group_state:
                indices = gs['indices']
                if not indices:
                    continue
                s_post = self.pair_state[indices[0]]['step'] + 1
                if share_picard:
                    cache_missing = (
                        'ssc_c_cached_A' not in gs
                        or 'ssc_c_cached_B' not in gs
                    )
                else:
                    cache_missing = any(
                        f'ssc_c_cached_{side}_n{n}' not in gs
                        for side in ('A', 'B')
                        for n in range(self.picard_iters)
                    )
                if (cache_missing or N_refresh == 1
                        or s_post <= M_warmup
                        or (s_post - 1) % N_refresh == 0):
                    any_refresh_needed = True
                    break
            if not any_refresh_needed:
                xgroup_active = False

        diag_records = []

        # Cross-group eigvalsh pre-flight (Optimization B). Runs ONCE
        # before the per-group main loop, stages each group's stacked
        # tensors and increments pair_state['step'], runs a non-mutating
        # dry-run of Adam+precond+sigma_hoist, then invokes the cross-
        # group eigvalsh that populates gs['_xgroup_c_pre']. The main
        # loop below detects '_xgroup_prestaged' and skips redundant
        # stacking/increment. Adam/precond/sigma_hoist re-run for real
        # (with mutations) — bit-identical to dry-run since we mirror
        # the exact op sequence in fp32.
        for gs in self.group_state:
            gs.pop('_xgroup_c_pre', None)
            gs.pop('_xgroup_prestaged', None)
        if xgroup_active:
            per_group_args = []
            for gs in self.group_state:
                indices = gs['indices']
                A_list = [self.pairs[gi][0] for gi in indices]
                B_list = [self.pairs[gi][1] for gi in indices]
                for j, gi in enumerate(indices):
                    if A_list[j].grad is None or B_list[j].grad is None:
                        raise ValueError(
                            "Gradients are required for AdamPolarProductLoRA update.")
                    self.pair_state[gi]['step'] += 1
                gs['A_stack'] = torch.stack(A_list).float()
                gs['B_stack'] = torch.stack(B_list).float()
                gs['gA_stack'] = torch.stack([A.grad for A in A_list]).float()
                gs['gB_stack'] = torch.stack([B.grad for B in B_list]).float()
                gs['_xgroup_prestaged'] = True
                prep = self._xgroup_section_a_dryrun(gs, lr)
                if prep is None:
                    # Dry-run unsupported (e.g., per-pair eigh) — disable
                    # the optimization for this step, fall back to the
                    # legacy per-group path.
                    for gs2 in self.group_state:
                        gs2.pop('_xgroup_prestaged', None)
                    xgroup_active = False
                    break
                per_group_args.append({'gs': gs, **prep})
            if xgroup_active:
                self._xgroup_ssc_kappa_preflight(per_group_args, lr)

        for gs in self.group_state:
            N = gs['N']
            indices = gs['indices']

            if gs.pop('_xgroup_prestaged', False):
                # Stacks + step increment already done in the pre-flight
                # phase above. Recover A_list/B_list for the apply step
                # at the end of this iteration.
                A_list = [self.pairs[gi][0] for gi in indices]
                B_list = [self.pairs[gi][1] for gi in indices]
            else:
                # Stack params + grads. `torch.stack` is one launch per buffer
                # (vs N copy_ launches for the per-pair pattern); for OLMo r=64
                # with N=64 in the largest group, that's ~3 ms saved per step.
                A_list = [self.pairs[gi][0] for gi in indices]
                B_list = [self.pairs[gi][1] for gi in indices]
                for j, gi in enumerate(indices):
                    if A_list[j].grad is None or B_list[j].grad is None:
                        raise ValueError("Gradients are required for AdamPolarProductLoRA update.")
                    self.pair_state[gi]['step'] += 1
                gs['A_stack'] = torch.stack(A_list).float()
                gs['B_stack'] = torch.stack(B_list).float()
                gs['gA_stack'] = torch.stack([A.grad for A in A_list]).float()
                gs['gB_stack'] = torch.stack([B.grad for B in B_list]).float()

            # Diagnostic snapshot stash (gated). A/B here are the values the
            # §9 step is about to consume — they're the algorithm inputs at
            # this step. Clone the per-pair float32 slices into pair_state
            # for save_checkpoint to pick up.
            if self.snapshot_pair_tensors:
                for j, gi in enumerate(indices):
                    self.pair_state[gi]['A'] = gs['A_stack'][j].detach().clone()
                    self.pair_state[gi]['B'] = gs['B_stack'][j].detach().clone()

            step_count = self.pair_state[indices[0]]['step']

            # Batched Adam: in-place on group buffers (one launch per op vs N).
            with maybe_time(timer, "adam_direction"):
                gs['m_A'].mul_(self.beta1).add_(gs['gA_stack'], alpha=1.0 - self.beta1)
                gs['m_B'].mul_(self.beta1).add_(gs['gB_stack'], alpha=1.0 - self.beta1)
                gs['v_A'].mul_(self.beta2).addcmul_(gs['gA_stack'], gs['gA_stack'], value=1.0 - self.beta2)
                gs['v_B'].mul_(self.beta2).addcmul_(gs['gB_stack'], gs['gB_stack'], value=1.0 - self.beta2)
                # Curvature-whitening EMA: matrix second moments of the factor
                # gradients (r×r). Updated every step; the whitener reads these
                # at its refresh cadence. S_curv_A whitens the A-update, S_curv_B
                # the B-update (see __init__ note).
                if self.curvature_whitening:
                    _ScA = gs['gA_stack'] @ gs['gA_stack'].transpose(-2, -1)
                    _ScB = gs['gB_stack'].transpose(-2, -1) @ gs['gB_stack']
                    if gs.get('Scurv_A') is None:
                        gs['Scurv_A'] = _ScA.clone()
                        gs['Scurv_B'] = _ScB.clone()
                    else:
                        _cb = self.curvature_beta
                        gs['Scurv_A'].mul_(_cb).add_(_ScA, alpha=1.0 - _cb)
                        gs['Scurv_B'].mul_(_cb).add_(_ScB, alpha=1.0 - _cb)
                bc1 = 1.0 - self.beta1 ** step_count
                bc2 = 1.0 - self.beta2 ** step_count
                u_A = (gs['m_A'] / bc1) / ((gs['v_A'] / bc2).sqrt() + self.eps)
                u_B = (gs['m_B'] / bc1) / ((gs['v_B'] / bc2).sqrt() + self.eps)

            # Diagnostic snapshot stash (gated): the Adam-RMS direction here
            # is the muon-squared-relevant object, before the σ_max normalization
            # at lines further down rescales u_A, u_B in place.
            if self.snapshot_pair_tensors:
                for j, gi in enumerate(indices):
                    self.pair_state[gi]['u_A'] = u_A[j].detach().clone()
                    self.pair_state[gi]['u_B'] = u_B[j].detach().clone()

            # λ_max hoist for the clean rule: σ_max(A), σ_max(B) are needed
            # downstream by `_chord_tight_clean_polar_pipeline` for ρ = η/s,
            # AND λ_max(S_A) = σ_max(A)² feeds Higham's damping (closed-form
            # `eps_relative` path). Compute them once here so a single
            # canonical σ_max(A) per step is used by both consumers; pass
            # `lam_max=σ_max.pow(2)` into Higham and `sigma_A` / `sigma_B`
            # into the pipeline. Non-clean rules are untouched (the variable
            # stays None and Higham falls back to its internal power iter).
            sigma_A_hoist = None
            sigma_B_hoist = None
            if self.magnitude_rule == "spectral_chord_tight_clean":
                with maybe_time(timer, "chord_tight_clean_sigma_AB"):
                    sigma_A_hoist, v_sigma_A = _sigma_max_power_iter_batched(
                        gs['A_stack'], v_init=gs.get('v_sigma_A'), n_iters=8)
                    sigma_B_hoist, v_sigma_B = _sigma_max_power_iter_batched(
                        gs['B_stack'], v_init=gs.get('v_sigma_B'), n_iters=8)
                    gs['v_sigma_A'] = v_sigma_A
                    gs['v_sigma_B'] = v_sigma_B

            # Precond refresh. precond_method='higham' uses batched
            # `spd_inv_sqrt_higham_batched` (one bmm sequence over all pairs in
            # the group, ~100× faster than per-pair eigh at r=256). 'eigh' stays
            # per-pair: batched_eigh only saves ~1.06× at r=256 (per-batch eigh
            # has real work; launch overhead dominates only at r=16 where eigh
            # is already trivial). Per-pair eigh is the algorithmic baseline.
            #
            # Validated by the r=256 K=1 integration test
            # (`logs/integration_higham_test/`, 2026-05-04): det-init higham
            # ran 1000 steps clean, 0 non_finite_Z events out of 224k probe
            # emits, trajectory within 0.6σ_AdamW peak / 0.07σ final vs the
            # eigh reference.
            if (step_count - 1) % self.precond_refresh_every == 0:
                with maybe_time(timer, "precond_refresh"):
                    if self.disable_whitening:
                        # Identity whitening: SA = SB = I broadcast across pairs.
                        I_A = torch.eye(gs['SA_half_inv'].shape[-1],
                                        dtype=gs['SA_half_inv'].dtype,
                                        device=gs['SA_half_inv'].device)
                        I_B = torch.eye(gs['SB_half_inv'].shape[-1],
                                        dtype=gs['SB_half_inv'].dtype,
                                        device=gs['SB_half_inv'].device)
                        gs['SA_half_inv'].copy_(I_A.expand_as(gs['SA_half_inv']))
                        gs['SB_half_inv'].copy_(I_B.expand_as(gs['SB_half_inv']))
                    else:
                        if self.curvature_whitening and gs.get('Scurv_A') is not None:
                            SA_grams = gs['Scurv_B']   # EMA(g_Bᵀg_B) whitens B-update
                            SB_grams = gs['Scurv_A']   # EMA(g_A g_Aᵀ) whitens A-update
                        else:
                            SA_grams = gs['A_stack'] @ gs['A_stack'].transpose(-2, -1)
                            SB_grams = gs['B_stack'].transpose(-2, -1) @ gs['B_stack']
                        if self.precond_method == "higham":
                            from .utils import spd_inv_sqrt_higham_batched
                            if self.curvature_whitening and gs.get('Scurv_A') is not None:
                                # PSD curvature grams: λ_max = σ_max(S_curv) directly.
                                _lam_A = _sigma_max_power_iter_batched(SA_grams, n_iters=8)[0]
                                _lam_B = _sigma_max_power_iter_batched(SB_grams, n_iters=8)[0]
                            else:
                                _lam_A = (sigma_A_hoist.pow(2)
                                          if sigma_A_hoist is not None else None)
                                _lam_B = (sigma_B_hoist.pow(2)
                                          if sigma_B_hoist is not None else None)
                            gs['SA_half_inv'].copy_(spd_inv_sqrt_higham_batched(
                                SA_grams, n_iters=self.higham_iters, eps=self.delta,
                                eps_relative=self.precond_delta_relative,
                                lam_max=_lam_A,
                                compute_dtype=self._higham_compute_dtype,
                            ))
                            gs['SB_half_inv'].copy_(spd_inv_sqrt_higham_batched(
                                SB_grams, n_iters=self.higham_iters, eps=self.delta,
                                eps_relative=self.precond_delta_relative,
                                lam_max=_lam_B,
                                compute_dtype=self._higham_compute_dtype,
                            ))
                        else:
                            for k in range(N):
                                gs['SA_half_inv'][k] = _spd_inv_half(
                                    SA_grams[k], eps=self.delta,
                                    method=self.precond_method,
                                    higham_iters=self.higham_iters,
                                    eps_relative=self.precond_delta_relative,
                                )
                                gs['SB_half_inv'][k] = _spd_inv_half(
                                    SB_grams[k], eps=self.delta,
                                    method=self.precond_method,
                                    higham_iters=self.higham_iters,
                                    eps_relative=self.precond_delta_relative,
                                )
            SA_half_inv = gs['SA_half_inv']
            SB_half_inv = gs['SB_half_inv']

            # §10-clean Algorithm 2′: focused dispatch. The helper at
            # `_chord_tight_clean_polar_pipeline` implements the doc-faithful
            # pipeline (single S_B^{-1/2} u_A matmul, 1/η cross-coupling,
            # linear ρ = η/s, Picard-iter-keyed warm-start at site C). The
            # legacy gated branches in the else-block below stay untouched
            # for non-clean rules. See docs/notes/polar_product/algorithm_clean_implementation.md.
            picard_trace = {}
            if self.magnitude_rule == "spectral_chord_tight_clean":
                A_f = gs['A_stack']
                B_f = gs['B_stack']
                _clean_result = self._chord_tight_clean_polar_pipeline(
                    gs, A_f, B_f, u_A, u_B, SA_half_inv, SB_half_inv, lr, timer,
                    sigma_A=sigma_A_hoist, sigma_B=sigma_B_hoist,
                    step_count=step_count,
                )
                u_A = _clean_result['u_A']
                u_B = _clean_result['u_B']
                SA_half_inv_k = _clean_result['SA_half_inv_k']
                SB_half_inv_k = _clean_result['SB_half_inv_k']
                sigma_A = _clean_result['sigma_A']
                sigma_B = _clean_result['sigma_B']
                rho = _clean_result['rho']
                picard_coeff_s = _clean_result['picard_coeff_s']
                u_A_eff = _clean_result['u_A_eff']
                u_B_eff = _clean_result['u_B_eff']
                X_A = _clean_result['X_A']
                X_B = _clean_result['X_B']
                P_A = _clean_result['P_A']
                P_B = _clean_result['P_B']
                geo_A = _clean_result['geo_A']
                geo_B = _clean_result['geo_B']
                op_geoA_b = _clean_result['op_geoA_b']
                op_geoB_b = _clean_result['op_geoB_b']
                op_geoA = _clean_result['op_geoA']
                op_geoB = _clean_result['op_geoB']
                s_AB = _clean_result['s_AB']
                dA = _clean_result['dA']
                dB = _clean_result['dB']
                dA_prev_picard = _clean_result['dA_prev_picard']
                dB_prev_picard = _clean_result['dB_prev_picard']
                BT_dB_A = _clean_result['BT_dB_A']
                B_dA_AT = _clean_result['B_dA_AT']
                X_A_eff = _clean_result['X_A_eff']
                X_B_eff = _clean_result['X_B_eff']
                picard_trace = _clean_result.get('picard_trace') or {}
            else:
                # Unit-polar normalization of u_A, u_B for chord-tight family.
                # The Picard coefficient 2/(ρ·s) was derived assuming the base
                # covector is unit-magnitude in the polar-input space (where the
                # polar map actually operates). Without this normalization, the
                # correction's effective scale is set by Adam's absolute u-magnitude
                # and not by the geometric formula — empirically rendering Picard
                # inert (γ ≈ 0.003 at lr=1e-2; see K vs L diagnostics 2026-05-12).
                #
                # Polar(c·X) = Polar(X) for c > 0, so this is a strict no-op at
                # picard_iters=1 (trajectory bit-identical). Affects only k ≥ 2.
                if self.magnitude_rule in ("spectral_chord_tight",
                                           "spectral_chord_direction"):
                    with maybe_time(timer, "picard_unit_polar_norm"):
                        X_A_pre = SB_half_inv @ u_A             # (N, r, d_in)
                        X_B_pre = u_B @ SA_half_inv             # (N, d_out, r)
                        # σ_max via batched power-iter (8 iters cold-start) —
                        # avoids the cuSOLVER batched-eigvalsh latency hit at
                        # r=256 (~15 ms per (256,256) matrix × 112 pairs = 1-2 s
                        # per call; 4-6 such calls per step at r=256 was the
                        # bottleneck behind chord-whiten's 12 s/step). Power-iter
                        # at n_iters=8 is the original implementation
                        # (replaced by eigvalsh in 57a932b for accuracy; the
                        # actual issue was cold-start 3 iters being too few).
                        # Warm-start from prior step's top singular vector;
                        # 4 iters suffice once warm (vs 8 cold). v_init=None
                        # on first call → helper uses deterministic M @ ones.
                        sigma_XA_b, v_XA = _sigma_max_power_iter_batched(
                            X_A_pre, v_init=gs.get('v_sigma_XA'), n_iters=8)
                        sigma_XB_b, v_XB = _sigma_max_power_iter_batched(
                            X_B_pre, v_init=gs.get('v_sigma_XB'), n_iters=8)
                        gs['v_sigma_XA'] = v_XA
                        gs['v_sigma_XB'] = v_XB
                        sigma_XA = sigma_XA_b + 1e-30
                        sigma_XB = sigma_XB_b + 1e-30
                        u_A = u_A / sigma_XA.unsqueeze(-1).unsqueeze(-1)
                        u_B = u_B / sigma_XB.unsqueeze(-1).unsqueeze(-1)

                # Picard outer loop (batched bmm chains).
                u_A_eff = u_A
                u_B_eff = u_B
                dA_prev = torch.zeros_like(u_A)
                dB_prev = torch.zeros_like(u_B)
                A_f = gs['A_stack']
                B_f = gs['B_stack']
                # In exact_chord mode the per-Picard-iter precond_refresh uses the
                # CURRENT iter's preconditioner. Initial values are the same SA/SB
                # we just computed; recomputed below at k_iter > 0.
                SA_half_inv_k = SA_half_inv
                SB_half_inv_k = SB_half_inv

                # spectral_chord: σ_max(A), σ_max(B) via batched power-iter (8
                # iters cold-start). Originally used 3-iter cold-start power-iter,
                # which under-estimated σ_max → switched to eigvalsh in 57a932b
                # for accuracy, but cuSOLVER batched syevd on (n_pairs, r, r) at
                # r=256 falls back to per-matrix calls with ~15 ms overhead each
                # → 1-2 s per call × 4 such calls per step was the dominant cost
                # in chord-whiten production. 8-iter power-iter is the original
                # method with sufficient iters for accuracy at any r.
                if self.magnitude_rule in ("spectral_chord",
                                           "spectral_chord_tight",
                                           "spectral_chord_direction"):
                    sigma_A, v_A = _sigma_max_power_iter_batched(
                        A_f, v_init=gs.get('v_sigma_A'), n_iters=8)
                    sigma_B, v_B = _sigma_max_power_iter_batched(
                        B_f, v_init=gs.get('v_sigma_B'), n_iters=8)
                    gs['v_sigma_A'] = v_A
                    gs['v_sigma_B'] = v_B
                    if self.magnitude_rule == "spectral_chord":
                        rho = lr / (sigma_A + sigma_B + 1.0)  # (N,)
                    elif self.magnitude_rule == "spectral_chord_tight":
                        s_AB = sigma_A + sigma_B
                        rho = (-s_AB + torch.sqrt(s_AB * s_AB + 4.0 * lr)) / 2.0
                    else:  # spectral_chord_direction: dA/dB use λ_dir, but
                           # rho computed for diagnostic comparison consistency
                        s_AB = sigma_A + sigma_B
                        rho = (-s_AB + torch.sqrt(s_AB * s_AB + 4.0 * lr)) / 2.0
                    # Cache batched Grams for direction-aware σ_max in the loop.
                    GBB_s = B_f.transpose(-1, -2) @ B_f                    # (N, r, r)
                    GAA_s = A_f @ A_f.transpose(-1, -2)                    # (N, r, r)
                    # Picard cross-coupling coefficient: `2/(ρ·s)`, derived from
                    # the normalized whitened objective (see user-proposed math
                    # +`docs/notes/polar_product/handoff_2026_05_11.md` §Picard).
                    # Shape (N,) — unsqueeze to (N, 1, 1) for broadcast against
                    # cross-coupling matrices (N, r, r). Replaces the legacy
                    # `picard_alpha/lr` scaling, which never matched the chord-tight
                    # bound's variational structure and produced ~null effect from
                    # Picard k≥2 under chord-tight.
                    if self.magnitude_rule in ("spectral_chord_tight",
                                               "spectral_chord_direction"):
                        s_AB = sigma_A + sigma_B
                        picard_coeff_s = (2.0 / (rho * s_AB + 1e-30)).unsqueeze(-1).unsqueeze(-1)
                    else:
                        picard_coeff_s = None
                else:
                    rho = None
                    GBB_s = None
                    GAA_s = None
                    picard_coeff_s = None
                for k_iter in range(self.picard_iters):
                    with maybe_time(timer, "picard_cross_coupling"):
                        if k_iter > 0:
                            if self.exact_chord:
                                # Exact-chord (algorithm.md §2 remark): use
                                # A_eff = A + dA_prev, B_eff = B + dB_prev for
                                # both cross-coupling and the spectral
                                # preconditioner. Refresh SA/SB against the
                                # effective factors via batched higham at every
                                # Picard iter (~1 ms/group at r=64; would be
                                # ~80 ms/group with eigh per-pair).
                                A_eff = A_f + dA_prev
                                B_eff = B_f + dB_prev
                                BT_dB_A = B_eff.transpose(-2, -1) @ dB_prev @ A_f
                                B_dA_AT = B_f @ dA_prev @ A_eff.transpose(-2, -1)
                                if picard_coeff_s is not None:
                                    u_A_eff = u_A + picard_coeff_s * BT_dB_A
                                    u_B_eff = u_B + picard_coeff_s * B_dA_AT
                                else:
                                    u_A_eff = u_A + (self.picard_alpha / lr) * BT_dB_A
                                    u_B_eff = u_B + (self.picard_alpha / lr) * B_dA_AT
                                SA_grams_k = A_eff @ A_eff.transpose(-2, -1)
                                SB_grams_k = B_eff.transpose(-2, -1) @ B_eff
                                if self.precond_method == "higham":
                                    from .utils import spd_inv_sqrt_higham_batched
                                    SA_half_inv_k = spd_inv_sqrt_higham_batched(
                                        SA_grams_k, n_iters=self.higham_iters,
                                        eps=self.delta,
                                        eps_relative=self.precond_delta_relative,
                                    )
                                    SB_half_inv_k = spd_inv_sqrt_higham_batched(
                                        SB_grams_k, n_iters=self.higham_iters,
                                        eps=self.delta,
                                        eps_relative=self.precond_delta_relative,
                                    )
                                else:
                                    SA_half_inv_k = torch.stack([
                                        _spd_inv_half(
                                            SA_grams_k[k_pair], eps=self.delta,
                                            method=self.precond_method,
                                            higham_iters=self.higham_iters,
                                            eps_relative=self.precond_delta_relative)
                                        for k_pair in range(N)])
                                    SB_half_inv_k = torch.stack([
                                        _spd_inv_half(
                                            SB_grams_k[k_pair], eps=self.delta,
                                            method=self.precond_method,
                                            higham_iters=self.higham_iters,
                                            eps_relative=self.precond_delta_relative)
                                        for k_pair in range(N)])
                            else:
                                # Compute-bound chain matmul; bmm vs per-pair was
                                # 0.97× in microbench (neutral). Prefer batched
                                # form for code uniformity.
                                BT_dB_A = B_f.transpose(-2, -1) @ dB_prev @ A_f
                                B_dA_AT = B_f @ dA_prev @ A_f.transpose(-2, -1)
                                if picard_coeff_s is not None:
                                    u_A_eff = u_A + picard_coeff_s * BT_dB_A
                                    u_B_eff = u_B + picard_coeff_s * B_dA_AT
                                else:
                                    u_A_eff = u_A + (self.picard_alpha / lr) * BT_dB_A
                                    u_B_eff = u_B + (self.picard_alpha / lr) * B_dA_AT
                    with maybe_time(timer, "picard_polar_pipeline"):
                        with maybe_time(timer, "polar_whiten"):
                            X_A = SB_half_inv_k @ u_A_eff
                            X_B = u_B_eff @ SA_half_inv_k
                        # Iterate NS in bf16 for ~3.6× throughput on Ampere
                        # tensor cores (microbench: scripts/bench/bench_ns_bf16.py).
                        # Pre-norm + Frobenius rescale stay fp32 (small-number
                        # robustness); only the matmul-heavy iterations run bf16.
                        # Output cast back to fp32 for downstream unwhiten/rescale
                        # which still operates in fp32. Pattern mirrors
                        # modded-nanogpt train_gpt.py:187.
                        with maybe_time(timer, "polar_NS_A"):
                            if self.polar_method == "polar_express":
                                P_A = _polar_express_gram_batched(
                                    X_A, nsteps=self.ns_steps,
                                ).float()
                            else:
                                P_A = _newton_schulz_batched(
                                    X_A, nsteps=self.ns_steps, dtype=torch.bfloat16
                                ).float()
                        with maybe_time(timer, "polar_NS_B"):
                            if self.polar_method == "polar_express":
                                P_B = _polar_express_gram_batched(
                                    X_B, nsteps=self.ns_steps,
                                ).float()
                            else:
                                P_B = _newton_schulz_batched(
                                    X_B, nsteps=self.ns_steps, dtype=torch.bfloat16
                                ).float()
                        with maybe_time(timer, "polar_unwhiten_rescale"):
                            if self.magnitude_rule == "spectral_chord_tight_no_rho":
                                # §8 no-ρ: dA = -lr · S_B^{-1/2} polar(S_B^{-1/2} u_A)
                                # No σ_max(geo) computation, no rescale by ρ/op-norm.
                                geo_A = SB_half_inv_k @ P_A
                                geo_B = P_B @ SA_half_inv_k
                                dA = -lr * geo_A
                                dB = -(self.lora_plus_multiplier * lr) * geo_B
                            elif self.magnitude_rule in ("spectral_chord",
                                                         "spectral_chord_tight",
                                                         "spectral_chord_direction"):
                                geo_A = SB_half_inv_k @ P_A
                                geo_B = P_B @ SA_half_inv_k
                                geoA_f = geo_A.float()
                                geoB_f = geo_B.float()
                                # σ_max via 8-iter batched power-iter; replaces
                                # eigvalsh on (n_pairs, r, r) Gram which has
                                # ~1.5 s/call cuSOLVER overhead at r=256.
                                op_geoA_b, v_geoA = _sigma_max_power_iter_batched(
                                    geoA_f, v_init=gs.get('v_op_geoA'), n_iters=8)
                                op_geoB_b, v_geoB = _sigma_max_power_iter_batched(
                                    geoB_f, v_init=gs.get('v_op_geoB'), n_iters=8)
                                gs['v_op_geoA'] = v_geoA
                                gs['v_op_geoB'] = v_geoB
                                op_geoA = (op_geoA_b + 1e-30).unsqueeze(-1).unsqueeze(-1)
                                op_geoB = (op_geoB_b + 1e-30).unsqueeze(-1).unsqueeze(-1)
                                if self.magnitude_rule == "spectral_chord_direction":
                                    # Variant 1 batched: λ_dir from
                                    # a·λ + b·λ² = lr per pair.
                                    P_dir = geoA_f / op_geoA              # (N, r, n)
                                    Q_dir = geoB_f / op_geoB              # (N, m, r)
                                    PPt_b = P_dir @ P_dir.transpose(-1, -2)
                                    QtQ_b = Q_dir.transpose(-1, -2) @ Q_dir
                                    # Use power-iter on N = G_outer·G_inner (r×r non-symmetric,
                                    # real-positive spectrum). Same per-iter cost as Krylov-chol
                                    # but no Cholesky → no chol-fails-when-rank-deficient bug
                                    # that crashed chord-direction on h100. See
                                    # `docs/notes/sigma_max_estimation.md` and bench data:
                                    # accuracy matches krylov-chol within 1e-3, timing
                                    # within ~5% on RTX A6000 across all regimes including
                                    # rank-deficient (where krylov-chol crashes outright).
                                    sigma_BP_b, _ = _sigma_max_power_iter_nonsym(GBB_s, PPt_b)
                                    sigma_QA_b, _ = _sigma_max_power_iter_nonsym(GAA_s, QtQ_b)
                                    sigma_QP_b, _ = _sigma_max_power_iter_nonsym(PPt_b, QtQ_b)
                                    a_b = (sigma_BP_b + sigma_QA_b).clamp_min(1e-30)
                                    b_b = sigma_QP_b
                                    # Per-pair quadratic: pick lr/a where b≈0,
                                    # else closed-form root. b_b is (N,) so just
                                    # use the closed form everywhere with safe
                                    # denominator clamping.
                                    disc = a_b * a_b + 4.0 * b_b * lr
                                    lam_quad = (-a_b + torch.sqrt(disc)) / (2.0 * b_b.clamp_min(1e-30))
                                    lam_lin = lr / a_b
                                    lam = torch.where(b_b > 1e-30, lam_quad, lam_lin)
                                    lam_unsq = lam.unsqueeze(-1).unsqueeze(-1)
                                    dA = -lam_unsq * P_dir
                                    dB = -(self.lora_plus_multiplier *
                                           lam_unsq) * Q_dir
                                else:
                                    rho_unsq = rho.unsqueeze(-1).unsqueeze(-1)
                                    dA = -(rho_unsq / op_geoA) * geo_A
                                    dB = -(self.lora_plus_multiplier *
                                           rho_unsq / op_geoB) * geo_B
                            else:
                                from ._batched_polar import unwhiten_rescale_frob_batched
                                dA, dB = unwhiten_rescale_frob_batched(
                                    P_A, P_B, SA_half_inv_k, SB_half_inv_k,
                                    u_A_eff, u_B_eff, lr,
                                    lora_plus_multiplier=self.lora_plus_multiplier,
                                )
                    dA_prev = dA
                    dB_prev = dB

            chain_tensors = {
                "u_A": u_A, "u_B": u_B,
                "SA_half_inv": SA_half_inv_k, "SB_half_inv": SB_half_inv_k,
                "sigma_A": locals().get('sigma_A'),
                "sigma_B": locals().get('sigma_B'),
                "rho": locals().get('rho'),
                "picard_coeff_s": locals().get('picard_coeff_s'),
                "u_A_eff": u_A_eff, "u_B_eff": u_B_eff,
                "X_A": locals().get('X_A'), "X_B": locals().get('X_B'),
                "X_A_eff": locals().get('X_A_eff'),
                "X_B_eff": locals().get('X_B_eff'),
                "BT_dB_A": locals().get('BT_dB_A'),
                "B_dA_AT": locals().get('B_dA_AT'),
                "dA_prev_picard": locals().get('dA_prev_picard'),
                "dB_prev_picard": locals().get('dB_prev_picard'),
                "P_A": locals().get('P_A'), "P_B": locals().get('P_B'),
                "geo_A": locals().get('geo_A'), "geo_B": locals().get('geo_B'),
                "op_geoA_b": locals().get('op_geoA_b'),
                "op_geoB_b": locals().get('op_geoB_b'),
                "dA": dA, "dB": dB,
            }
            if picard_trace:
                chain_tensors.update(picard_trace)

            stats = None
            if (
                self.debug_optimizer_state
                and step_count % self.debug_optimizer_state_every == 0
                and step_count >= self.debug_optimizer_state_start_step
            ):
                stats = {
                    "A_norm": _tensor_norm_by_pair(A_f),
                    "B_norm": _tensor_norm_by_pair(B_f),
                    "gA_absmax": _tensor_absmax_by_pair(gs['gA_stack']),
                    "gB_absmax": _tensor_absmax_by_pair(gs['gB_stack']),
                    "mA_absmax": _tensor_absmax_by_pair(gs['m_A']),
                    "mB_absmax": _tensor_absmax_by_pair(gs['m_B']),
                    "vA_absmax": _tensor_absmax_by_pair(gs['v_A']),
                    "vB_absmax": _tensor_absmax_by_pair(gs['v_B']),
                    "uA_absmax": _tensor_absmax_by_pair(u_A),
                    "uB_absmax": _tensor_absmax_by_pair(u_B),
                    "uA_eff_absmax": _tensor_absmax_by_pair(u_A_eff),
                    "uB_eff_absmax": _tensor_absmax_by_pair(u_B_eff),
                    "SA_half_inv_absmax": _tensor_absmax_by_pair(SA_half_inv_k),
                    "SB_half_inv_absmax": _tensor_absmax_by_pair(SB_half_inv_k),
                    "SA_half_inv_finite": _tensor_finite_by_pair(SA_half_inv_k),
                    "SB_half_inv_finite": _tensor_finite_by_pair(SB_half_inv_k),
                    "dA_absmax": _tensor_absmax_by_pair(dA),
                    "dB_absmax": _tensor_absmax_by_pair(dB),
                    "dA_norm": _tensor_norm_by_pair(dA),
                    "dB_norm": _tensor_norm_by_pair(dB),
                    "sigma_A": locals().get('sigma_A'),
                    "sigma_B": locals().get('sigma_B'),
                    "rho": locals().get('rho'),
                    "picard_coeff": (
                        picard_coeff_s.squeeze(-1).squeeze(-1)
                        if picard_coeff_s is not None else None
                    ),
                    "op_geoA": locals().get('op_geoA_b'),
                    "op_geoB": locals().get('op_geoB_b'),
                    "SA_lammax_from_sigma": (
                        sigma_A * sigma_A if locals().get('sigma_A') is not None else None
                    ),
                    "SB_lammax_from_sigma": (
                        sigma_B * sigma_B if locals().get('sigma_B') is not None else None
                    ),
                    "SA_diag_max": A_f.pow(2).sum(dim=-1).amax(dim=-1),
                    "SB_diag_max": B_f.pow(2).sum(dim=-2).amax(dim=-1),
                    "SA_trace": A_f.pow(2).sum(dim=(-1, -2)),
                    "SB_trace": B_f.pow(2).sum(dim=(-1, -2)),
                    "ssc_c_A": gs.get('ssc_c_last_A'),
                    "ssc_c_B": gs.get('ssc_c_last_B'),
                }
                _emit_optimizer_pair_stats(
                    step_count,
                    group_id=gs['gid'],
                    group_global_indices=list(indices),
                    pair_names_in_group=[self.pair_names[gi] for gi in indices],
                    stats=stats,
                )

            # Chain-of-intermediates non-finite check. Emits a single
            # `non_finite_intermediate` event if any intermediate at this
            # group went non-finite. ~20 isfinite reductions over batched
            # tensors. Catches the failure at the link where it was born,
            # not after it propagates to A/B at the start of the next step.
            # Gated on log_non_finite — adds ~5-10% wall on top of the
            # top-of-step check.
            bad_where = None
            if log_non_finite_now:
                bad_where = _emit_non_finite_chain(
                    step_count,
                    chain_tensors,
                    pair_names_in_group=[self.pair_names[gi] for gi in indices],
                    group_global_indices=list(indices),
                )
            if bad_where:
                bad_locals = set()
                for entries in bad_where.values():
                    if isinstance(entries, list):
                        bad_locals.update(int(e["local"]) for e in entries)
                for local_bad in sorted(bad_locals):
                    self._save_debug_snapshot(
                        reason="non_finite_intermediate",
                        step_count=step_count,
                        group_state=gs,
                        local_idx=local_bad,
                        global_idx=indices[local_bad],
                        tensors={
                            **chain_tensors,
                            "A": A_f,
                            "B": B_f,
                            "gA": gs['gA_stack'],
                            "gB": gs['gB_stack'],
                            "m_A": gs['m_A'],
                            "m_B": gs['m_B'],
                            "v_A": gs['v_A'],
                            "v_B": gs['v_B'],
                        },
                        scalars=stats or {},
                        where=bad_where,
                    )
                if self.debug_abort_on_non_finite:
                    raise RuntimeError(
                        f"Non-finite optimizer intermediate at step {step_count}; "
                        f"snapshot_dir={self.debug_snapshot_dir!r}"
                    )

            # Basic-tier diagnostics on probe steps: slice per-pair from the
            # batched 3D buffers and call the shared _emit_basic_diagnostics
            # helper. Lets the batched path stay on probe steps without
            # falling back to per-pair (case-(a) of _batched_path_eligible).
            is_probe_step = (
                self.log_basic_diagnostics
                and step_count % self.diagnostics_every == 0
            )
            if is_probe_step:
                # Recover per-pair geo_*, uA_norm, uB_norm, gA_norm, gB_norm
                # for the frob branch (not exposed by unwhiten_rescale_frob_batched).
                if self.magnitude_rule not in ("spectral_chord",
                                               "spectral_chord_tight",
                                               "spectral_chord_tight_clean",
                                               "spectral_chord_tight_no_rho",
                                               "spectral_chord_direction"):
                    geo_A_diag = SB_half_inv_k @ P_A
                    geo_B_diag = P_B @ SA_half_inv_k
                    uA_norm_b = u_A_eff.flatten(-2).norm(dim=-1)        # (N,)
                    uB_norm_b = u_B_eff.flatten(-2).norm(dim=-1)        # (N,)
                    gA_norm_b = geo_A_diag.flatten(-2).norm(dim=-1) + 1e-30
                    gB_norm_b = geo_B_diag.flatten(-2).norm(dim=-1) + 1e-30
                    op_geoA_b_diag = None
                    op_geoB_b_diag = None
                    sigma_A_b_diag = None
                    sigma_B_b_diag = None
                else:
                    geo_A_diag = geo_A
                    geo_B_diag = geo_B
                    # uA_norm/uB_norm follow per-pair convention: rho (or lam)
                    # for chord variants where the unit-polar-norm has
                    # absorbed the original Adam magnitude into the rescale.
                    # spectral_chord_tight_no_rho has neither rho nor lam —
                    # use raw Adam magnitude (Frobenius) as the fallback.
                    if self.magnitude_rule == "spectral_chord_direction":
                        uA_norm_b = lam.detach()
                        uB_norm_b = lam.detach()
                    elif self.magnitude_rule == "spectral_chord_tight_no_rho":
                        uA_norm_b = u_A_eff.flatten(-2).norm(dim=-1)        # (N,)
                        uB_norm_b = u_B_eff.flatten(-2).norm(dim=-1)        # (N,)
                    else:
                        uA_norm_b = rho.detach()
                        uB_norm_b = rho.detach()
                    # op_geoA/op_geoB are (N, 1, 1) for chord variants that
                    # rescale by σ_max(geo). no_rho skips the rescale entirely
                    # so it never computes them — use Frobenius of geo as the
                    # fallback gA_norm/gB_norm and pass None for the op-norm
                    # diagnostic (consumed downstream as `if not None`).
                    if self.magnitude_rule == "spectral_chord_tight_no_rho":
                        op_geoA_b_diag = None
                        op_geoB_b_diag = None
                        gA_norm_b = geo_A.flatten(-2).norm(dim=-1) + 1e-30
                        gB_norm_b = geo_B.flatten(-2).norm(dim=-1) + 1e-30
                        sigma_A_b_diag = None
                        sigma_B_b_diag = None
                    else:
                        op_geoA_b_diag = op_geoA.squeeze(-1).squeeze(-1)
                        op_geoB_b_diag = op_geoB.squeeze(-1).squeeze(-1)
                        gA_norm_b = op_geoA_b_diag
                        gB_norm_b = op_geoB_b_diag
                        sigma_A_b_diag = sigma_A
                        sigma_B_b_diag = sigma_B

                picard_coeff_b = (picard_coeff_s.squeeze(-1).squeeze(-1)
                                  if picard_coeff_s is not None else None)
                s_AB_b = s_AB if self.magnitude_rule in (
                    "spectral_chord_tight", "spectral_chord_tight_clean",
                    "spectral_chord_direction"
                ) else None
                # κ-adaptive SSC stashes the per-pair solved c into gs;
                # surface it for the per-pair diagnostic emitter.
                ssc_c_A_b = gs.get('ssc_c_last_A')
                ssc_c_B_b = gs.get('ssc_c_last_B')

                for k_pair in range(N):
                    gi = indices[k_pair]
                    state_k = self.pair_state[gi]
                    rec = self._emit_basic_diagnostics(
                        state=state_k,
                        A=A_list[k_pair], B=B_list[k_pair],
                        A_f=A_f[k_pair], B_f=B_f[k_pair],
                        u_A=u_A[k_pair], u_B=u_B[k_pair],
                        dA=dA[k_pair], dB=dB[k_pair],
                        gA=gs['gA_stack'][k_pair], gB=gs['gB_stack'][k_pair],
                        SA_half_inv=SA_half_inv_k[k_pair],
                        SB_half_inv=SB_half_inv_k[k_pair],
                        geo_A=geo_A_diag[k_pair], geo_B=geo_B_diag[k_pair],
                        sigma_A_t=(sigma_A_b_diag[k_pair]
                                   if sigma_A_b_diag is not None else None),
                        sigma_B_t=(sigma_B_b_diag[k_pair]
                                   if sigma_B_b_diag is not None else None),
                        op_geoA=(op_geoA_b_diag[k_pair]
                                 if op_geoA_b_diag is not None else None),
                        op_geoB=(op_geoB_b_diag[k_pair]
                                 if op_geoB_b_diag is not None else None),
                        uA_norm=uA_norm_b[k_pair],
                        uB_norm=uB_norm_b[k_pair],
                        gA_norm=gA_norm_b[k_pair],
                        gB_norm=gB_norm_b[k_pair],
                        picard_coeff_t=(picard_coeff_b[k_pair]
                                        if picard_coeff_b is not None else None),
                        rho=(rho[k_pair] if rho is not None else None),
                        s_AB=(s_AB_b[k_pair] if s_AB_b is not None else None),
                        lr=lr,
                        ssc_c_A=(ssc_c_A_b[k_pair] if ssc_c_A_b is not None else None),
                        ssc_c_B=(ssc_c_B_b[k_pair] if ssc_c_B_b is not None else None),
                    )
                    diag_records.append(rec)
                    # Cache so the next step's NaN-trigger event can
                    # reference the immediately-prior per-pair state.
                    self.pair_state[gi]['last_diag'] = rec

            # Apply via `torch._foreach_*`: one multi-tensor kernel each for
            # add and zero, instead of 4N per-pair launches. ~4 ms saved
            # per step at OLMo r=64.
            with maybe_time(timer, "apply"):
                # Cast the entire (N, ...) dA/dB stack to native dtype in one op.
                target_dtype = A_list[0].dtype
                dA_native = dA.to(target_dtype)
                dB_native = dB.to(target_dtype)
                torch._foreach_add_(A_list, list(dA_native.unbind(0)))
                torch._foreach_add_(B_list, list(dB_native.unbind(0)))
                torch._foreach_zero_([A.grad for A in A_list])
                torch._foreach_zero_([B.grad for B in B_list])
            if log_non_finite_now:
                bad_after = {}
                for local_idx, A_param in enumerate(A_list):
                    if bool(~torch.isfinite(A_param).all()):
                        bad_after.setdefault("A_after", []).append(local_idx)
                for local_idx, B_param in enumerate(B_list):
                    if bool(~torch.isfinite(B_param).all()):
                        bad_after.setdefault("B_after", []).append(local_idx)
                if bad_after and _is_main_process():
                    where = {
                        name: [
                            {
                                "local": int(li),
                                "global": int(indices[li]),
                                "pair_name": (
                                    self.pair_names[indices[li]]
                                    if indices[li] < len(self.pair_names)
                                    else f"pair_{indices[li]}"
                                ),
                            }
                            for li in local_idxs
                        ]
                        for name, local_idxs in bad_after.items()
                    }
                    print(json.dumps({
                        "event": "non_finite_after_apply",
                        "step": int(step_count),
                        "where": where,
                    }, sort_keys=True), flush=True)
                    bad_locals = sorted({
                        int(li)
                        for local_idxs in bad_after.values()
                        for li in local_idxs
                    })
                    A_after = torch.stack([p.detach().float() for p in A_list])
                    B_after = torch.stack([p.detach().float() for p in B_list])
                    for local_bad in bad_locals:
                        self._save_debug_snapshot(
                            reason="non_finite_after_apply",
                            step_count=step_count,
                            group_state=gs,
                            local_idx=local_bad,
                            global_idx=indices[local_bad],
                            tensors={
                                **chain_tensors,
                                "A_before": A_f,
                                "B_before": B_f,
                                "A_after": A_after,
                                "B_after": B_after,
                                "dA_native": dA_native,
                                "dB_native": dB_native,
                                "gA": gs['gA_stack'],
                                "gB": gs['gB_stack'],
                                "m_A": gs['m_A'],
                                "m_B": gs['m_B'],
                                "v_A": gs['v_A'],
                                "v_B": gs['v_B'],
                            },
                            scalars=stats or {},
                            where=where,
                        )
                    if self.debug_abort_on_non_finite:
                        raise RuntimeError(
                            f"Non-finite optimizer parameter after apply at "
                            f"step {step_count}; "
                            f"snapshot_dir={self.debug_snapshot_dir!r}"
                        )

        if self.log_basic_diagnostics and diag_records:
            step_count_any = self.pair_state[0]['step']
            if step_count_any % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count_any, diag_records)

    # magnitude_rules that the batched path implements but `_step_per_pair`
    # does NOT. Routing these through per-pair silently runs the
    # adam_frobenius rescale instead of the intended chord/spectral rule
    # — produces wrong-magnitude updates and divergence. Refuse loudly.
    _MAGNITUDE_RULES_BATCHED_ONLY = frozenset({
        "spectral_chord_tight_clean",
        "spectral_chord_tight_no_rho",
    })

    @torch.no_grad()
    def _step_per_pair(self, closure=None):
        if self.magnitude_rule in self._MAGNITUDE_RULES_BATCHED_ONLY:
            raise NotImplementedError(
                f"_step_per_pair does not implement magnitude_rule="
                f"{self.magnitude_rule!r} (the post-_polar_pipeline "
                f"chord-rescale at line ~6225 only covers the legacy chord "
                f"family). Use a config that satisfies "
                f"_batched_path_eligible() — see that method for the "
                f"requirements (polar_method ∈ {{ns, ssc, polar_express}}, "
                f"compatible picard_iters / anderson / end_rms_align flags)."
            )
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        diag_records = [] if self.log_basic_diagnostics else None
        timer = getattr(self, "_step_timer", None)

        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for AdamPolarProductLoRA update.")
            state = self.pair_state[i]
            state['step'] += 1
            # Diagnostics-only sentinels; chord variants assign these but the
            # frob / default branch doesn't. _emit_basic_diagnostics takes
            # them as kwargs unconditionally.
            s_AB = None
            sigma_A_t = None
            sigma_B_t = None
            op_geoA = None
            op_geoB = None
            rho = None
            picard_coeff_t = None

            gA = A.grad.float()
            gB = B.grad.float()

            # Adam direction in the polar pipeline's input frame. The default
            # implementation runs per-coord Adam on raw (gA, gB); subclasses
            # (e.g. AdamSOAPPolarProductLoRA) may override this hook to run
            # Adam in a data-derived eigenbasis.
            with maybe_time(timer, "adam_direction"):
                u_A, u_B = self._adam_direction(state, gA, gB)

            # Spectral square-root preconditioners. Refresh every K steps; reuse
            # cached value otherwise. K=1 ⇒ refresh every step (original behavior).
            # precond_method='higham' uses Newton-Schulz iteration instead of eigh
            # — ~10× faster at r=256 by avoiding the eigh kernel-launch storm.
            if (state['step'] - 1) % self.precond_refresh_every == 0:
                with maybe_time(timer, "precond_refresh"):
                    if self.disable_whitening:
                        r_A = A.shape[0]
                        r_B = B.shape[1]
                        state['SA_half_inv'] = torch.eye(
                            r_A, dtype=A.dtype, device=A.device).float()
                        state['SB_half_inv'] = torch.eye(
                            r_B, dtype=A.dtype, device=A.device).float()
                    else:
                        state['SA_half_inv'] = _spd_inv_half(
                            A.float() @ A.float().T, eps=self.delta,
                            method=self.precond_method, higham_iters=self.higham_iters,
                            eps_relative=self.precond_delta_relative,
                        )
                        state['SB_half_inv'] = _spd_inv_half(
                            B.float().T @ B.float(), eps=self.delta,
                            method=self.precond_method, higham_iters=self.higham_iters,
                            eps_relative=self.precond_delta_relative,
                        )
            SA_half_inv = state['SA_half_inv']
            SB_half_inv = state['SB_half_inv']

            # Experimental core-coordinate remix: replace the projections of
            # (u_A, u_B) onto row(A) / col(B) with remixed versions. The
            # exclusive (orthogonal) parts of (u_A, u_B) are unchanged.
            # alpha=0: no-op (baseline). Nonzero alpha is an ablation knob.
            if self.core_remix_alpha > 0:
                A_f_remix = A.float()
                B_f_remix = B.float()
                alpha = self.core_remix_alpha
                H_A = u_A @ A_f_remix.T            # (r, r)
                H_B = B_f_remix.T @ u_B            # (r, r)
                tilde_H_A = (1.0 - alpha) * H_A - alpha * H_B
                tilde_H_B = (1.0 - alpha) * H_B - alpha * H_A
                GA_inv = SA_half_inv @ SA_half_inv  # (r, r) ≈ (A A^T + δI)^{-1}
                GB_inv = SB_half_inv @ SB_half_inv  # (r, r) ≈ (B^T B + δI)^{-1}
                u_A_core_old = (H_A @ GA_inv) @ A_f_remix
                u_B_core_old = B_f_remix @ (GB_inv @ H_B)
                u_A_core_new = (tilde_H_A @ GA_inv) @ A_f_remix
                u_B_core_new = B_f_remix @ (GB_inv @ tilde_H_B)
                u_A = u_A - u_A_core_old + u_A_core_new
                u_B = u_B - u_B_core_old + u_B_core_new

            # Picard fixed-point iteration on the joint natural-gradient
            # equations. picard_iters=1 ⇒ block-diagonal (Adam direction fed
            # in as-is); picard_iters≥2 ⇒ feed cross-coupling correction
            # (1/η)·Bᵀ·dB_prev·A and (1/η)·B·dA_prev·Aᵀ into the polar pipeline.
            # Joint normal eqs (under spectral-product metric):
            #   S_B·ΔA + Bᵀ·ΔB·A = -η·u_A
            #   ΔB·S_A + B·ΔA·Aᵀ = -η·u_B
            # Block-diagonal drops the cross-terms; Picard restores them.
            A_f = A.float()
            B_f = B.float()
            dA_prev = torch.zeros_like(A_f)
            dB_prev = torch.zeros_like(B_f)
            # Saved BEFORE the loop — these are the AdaMuon RMS-align targets
            # in end_rms_align mode (vs ‖u_A_eff‖ in the original mode).
            uA_norm_orig = u_A.norm()
            uB_norm_orig = u_B.norm()
            # Default picard cross-coupling coefficient — overridden below for
            # the chord-tight family. Initialized here so the diagnostic block
            # can read it for any magnitude_rule.
            picard_coeff_t = None
            # σ_max(A), σ_max(B) for the spectral_chord magnitude rules.
            # Computed via exact eigh on the r×r Gram (smaller side). For
            # spectral_chord_direction the values are still useful as a
            # sanity reference (dir_a_over_s diagnostic) but ρ uses the
            # direction-aware a, b instead. See diagnostics doc for the
            # power-iter-under-estimate story that motivated eigh here.
            if self.magnitude_rule in ("spectral_chord",
                                       "spectral_chord_tight",
                                       "spectral_chord_direction"):
                # σ_max via 8-iter power-iter (matches batched-path
                # implementation since `eigvalsh → power-iter` switch for
                # r=256 latency).
                sigma_A_t, _ = _sigma_max_power_iter(A_f, n_iters=8)
                sigma_B_t, _ = _sigma_max_power_iter(B_f, n_iters=8)
                if self.magnitude_rule == "spectral_chord":
                    rho = lr / (sigma_A_t + sigma_B_t + 1.0)
                elif self.magnitude_rule == "spectral_chord_tight":
                    s_AB = sigma_A_t + sigma_B_t
                    rho = (-s_AB + torch.sqrt(s_AB * s_AB + 4.0 * lr)) / 2.0
                else:
                    # spectral_chord_direction: dA/dB use the per-Picard-iter
                    # λ_dir (direction-aware) rather than this scalar ρ. The
                    # tight-chord ρ value is computed anyway so the diagnostic
                    # probe block can report lambda_dir_gain = λ_dir / ρ_tight
                    # as a meaningful comparison.
                    s_AB = sigma_A_t + sigma_B_t
                    rho = (-s_AB + torch.sqrt(s_AB * s_AB + 4.0 * lr)) / 2.0
                # Cache GBB, GAA for the direction-aware σ_max(BP), σ_max(QA)
                # computations inside the Picard loop (variant 1).
                GBB_t = B_f.transpose(-1, -2) @ B_f                   # (r, r)
                GAA_t = A_f @ A_f.transpose(-1, -2)                   # (r, r)
                # Picard cross-coupling coefficient `2/(ρ·s)` for chord-tight
                # family. See batched-path comment above for derivation.
                if self.magnitude_rule in ("spectral_chord_tight",
                                           "spectral_chord_direction"):
                    picard_coeff_t = 2.0 / (rho * (sigma_A_t + sigma_B_t) + 1e-30)
                    # Unit-polar normalization (per-pair mirror of batched path).
                    # σ_max via 8-iter power-iter (matches batched-path).
                    XA_pre_t = SB_half_inv @ u_A
                    XB_pre_t = u_B @ SA_half_inv
                    sA_pre, _ = _sigma_max_power_iter(XA_pre_t.float(), n_iters=8)
                    sB_pre, _ = _sigma_max_power_iter(XB_pre_t.float(), n_iters=8)
                    sA_pre = sA_pre.clamp_min(1e-30)
                    sB_pre = sB_pre.clamp_min(1e-30)
                    u_A = u_A / sA_pre
                    u_B = u_B / sB_pre
                else:
                    picard_coeff_t = None
            # Anderson history: list of (x_flat, g_flat) where x is the input
            # to G and g = G(x) is the output. Only used when anderson_m > 0.
            and_xs = [] if self.anderson_m > 0 else None
            and_gs = [] if self.anderson_m > 0 else None
            shapeA = A_f.shape
            shapeB = B_f.shape
            nA_el = A_f.numel()
            for k in range(self.picard_iters):
                with maybe_time(timer, "picard_cross_coupling"):
                    if k == 0:
                        u_A_eff = u_A
                        u_B_eff = u_B
                        SA_half_inv_k = SA_half_inv
                        SB_half_inv_k = SB_half_inv
                    else:
                        if self.exact_chord:
                            # Exact-chord cross-coupling: keep ΔB·ΔA term (§2 remark).
                            A_eff = A_f + dA_prev
                            B_eff = B_f + dB_prev
                            if picard_coeff_t is not None:
                                u_A_eff = u_A + picard_coeff_t * (B_eff.T @ dB_prev @ A_f)
                                u_B_eff = u_B + picard_coeff_t * (B_f @ dA_prev @ A_eff.T)
                            else:
                                u_A_eff = u_A + self.picard_alpha * (B_eff.T @ dB_prev @ A_f) / lr
                                u_B_eff = u_B + self.picard_alpha * (B_f @ dA_prev @ A_eff.T) / lr
                            # Recompute spectral preconditioners against the effective
                            # factors. Required because S_{B+dB} ≠ S_B in general.
                            SA_half_inv_k = _spd_inv_half(
                                A_eff @ A_eff.T, eps=self.delta,
                                method=self.precond_method, higham_iters=self.higham_iters,
                                eps_relative=self.precond_delta_relative,
                            )
                            SB_half_inv_k = _spd_inv_half(
                                B_eff.T @ B_eff, eps=self.delta,
                                method=self.precond_method, higham_iters=self.higham_iters,
                                eps_relative=self.precond_delta_relative,
                            )
                        else:
                            if picard_coeff_t is not None:
                                u_A_eff = u_A + picard_coeff_t * (B_f.T @ dB_prev @ A_f)
                                u_B_eff = u_B + picard_coeff_t * (B_f @ dA_prev @ A_f.T)
                            else:
                                u_A_eff = u_A + self.picard_alpha * (B_f.T @ dB_prev @ A_f) / lr
                                u_B_eff = u_B + self.picard_alpha * (B_f @ dA_prev @ A_f.T) / lr
                            SA_half_inv_k = SA_half_inv
                            SB_half_inv_k = SB_half_inv
                with maybe_time(timer, "picard_polar_pipeline"):
                    dA, dB, geo_A, geo_B, uA_norm, uB_norm, gA_norm, gB_norm, _, _ = \
                        self._polar_pipeline(u_A_eff, u_B_eff, SA_half_inv_k, SB_half_inv_k, lr)
                use_chord_rescale = self.magnitude_rule in (
                    "spectral_chord", "spectral_chord_tight",
                    "spectral_chord_direction",
                )
                if use_chord_rescale:
                    # σ_max(geo_A), σ_max(geo_B) via exact eigh on the r×r
                    # Gram (geo · geoᵀ on the smaller side). Required for
                    # both the chord-rescale normalization (dA = -·geo_A/op_geoA)
                    # and the direction-aware-bound coefficients.
                    geoA_f = geo_A.float()
                    geoB_f = geo_B.float()
                    # σ_max via 8-iter power-iter (matches batched-path).
                    op_geoA, _ = _sigma_max_power_iter(geoA_f, n_iters=8)
                    op_geoB, _ = _sigma_max_power_iter(geoB_f, n_iters=8)
                    op_geoA = op_geoA + 1e-30
                    op_geoB = op_geoB + 1e-30
                    if self.magnitude_rule == "spectral_chord_direction":
                        # Variant 1: solve a·λ + b·λ² = lr with the
                        # direction-aware coefficients
                        #   a = ‖B·P‖_2 + ‖Q·A‖_2,  b = ‖Q·P‖_2,
                        # P = geo_A / σ_max(geo_A), Q = geo_B / σ_max(geo_B).
                        # σ_max(B·P), σ_max(Q·A), σ_max(Q·P) via Cholesky+
                        # eigvalsh symmetric reduction on r×r — exact, ~one
                        # eigvalsh launch per quantity per pair per Picard
                        # iter. See algorithm_tight_chord.md variant 1 and
                        # tight_chord_diagnostics_stage0.md F3 finding.
                        P_dir = (geoA_f / op_geoA).detach()           # (r, n), op-norm 1
                        Q_dir = (geoB_f / op_geoB).detach()           # (m, r), op-norm 1
                        PPt = P_dir @ P_dir.transpose(-1, -2)         # (r, r) sym PSD
                        QtQ = Q_dir.transpose(-1, -2) @ Q_dir         # (r, r) sym PSD
                        # Per-pair chord-direction σ_max via power-iter on
                        # N = G_outer · G_inner. No Cholesky; see _step_batched
                        # callsite above and `docs/notes/sigma_max_estimation.md`.
                        # Inputs are 2-D (r, r) here; add leading batch dim of 1.
                        _g_outer_BP = GBB_t.unsqueeze(0) if GBB_t.dim() == 2 else GBB_t
                        _g_inner_PP = PPt.unsqueeze(0) if PPt.dim() == 2 else PPt
                        _g_outer_QA = GAA_t.unsqueeze(0) if GAA_t.dim() == 2 else GAA_t
                        _g_inner_QQ = QtQ.unsqueeze(0) if QtQ.dim() == 2 else QtQ
                        sigma_BP, _ = _sigma_max_power_iter_nonsym(_g_outer_BP, _g_inner_PP)
                        sigma_QA, _ = _sigma_max_power_iter_nonsym(_g_outer_QA, _g_inner_QQ)
                        sigma_QP, _ = _sigma_max_power_iter_nonsym(_g_inner_PP, _g_inner_QQ)
                        sigma_BP = sigma_BP.squeeze(0) if sigma_BP.dim() else sigma_BP
                        sigma_QA = sigma_QA.squeeze(0) if sigma_QA.dim() else sigma_QA
                        sigma_QP = sigma_QP.squeeze(0) if sigma_QP.dim() else sigma_QP
                        a_dir = sigma_BP + sigma_QA
                        b_dir = sigma_QP
                        if float(b_dir) > 1e-30:
                            lam = (-a_dir + torch.sqrt(
                                a_dir * a_dir + 4.0 * b_dir * lr)) / (2.0 * b_dir)
                        else:
                            lam = lr / a_dir.clamp_min(1e-30)
                        dA = -lam * P_dir
                        dB = -self.lora_plus_multiplier * lam * Q_dir
                        gA_norm = op_geoA
                        gB_norm = op_geoB
                        uA_norm = lam.detach() if lam.dim() > 0 else lam
                        uB_norm = lam.detach() if lam.dim() > 0 else lam
                    else:
                        # spectral_chord / spectral_chord_tight: dA = -ρ · P
                        dA = -rho * geo_A / op_geoA
                        dB = -self.lora_plus_multiplier * rho * geo_B / op_geoB
                        gA_norm = op_geoA
                        gB_norm = op_geoB
                        uA_norm = rho.detach() if rho.dim() > 0 else rho
                        uB_norm = rho.detach() if rho.dim() > 0 else rho
                if self.end_rms_align and self.magnitude_rule == "adam_frobenius":
                    # Override the pipeline's RMS-align: rescale to the
                    # ORIGINAL Adam-direction norm rather than ‖u_A_eff‖.
                    # Re-expose uA_norm / gA_norm / rms_scale_A consistently
                    # so the diagnostics block below still reflects what
                    # was actually applied.
                    # GATED on adam_frobenius: under chord-magnitude rules
                    # (spectral_chord / spectral_chord_tight / chord_direction)
                    # the dA/dB above already carry the chord rescale; running
                    # end_rms_align would silently OVERWRITE that with a
                    # frob-magnitude step. The batched path is structurally
                    # not eligible for the (k>1, end_rms_align=True) combo,
                    # so this guard only affects the per-pair path.
                    gA_norm = geo_A.norm() + 1e-30
                    gB_norm = geo_B.norm() + 1e-30
                    uA_norm = uA_norm_orig
                    uB_norm = uB_norm_orig
                    dA = -lr * (uA_norm / gA_norm) * geo_A
                    dB = -self.lora_plus_multiplier * lr * (uB_norm / gB_norm) * geo_B
                if self.anderson_m > 0:
                    # Type-II Anderson on the (dA, dB) joint iterate.
                    # x_curr is the input to G this iter; g_curr is G(x_curr).
                    x_curr = torch.cat([dA_prev.reshape(-1), dB_prev.reshape(-1)])
                    g_curr = torch.cat([dA.reshape(-1), dB.reshape(-1)])
                    r_curr = g_curr - x_curr
                    m_use = min(self.anderson_m, len(and_xs))
                    if m_use >= 1:
                        # ΔR[:, j] = r_curr - r_{k-1-j}; ΔG[:, j] = g_curr - g_{k-1-j}
                        DR_cols = []
                        DG_cols = []
                        for j in range(m_use):
                            x_old = and_xs[-1 - j]
                            g_old = and_gs[-1 - j]
                            r_old = g_old - x_old
                            DR_cols.append(r_curr - r_old)
                            DG_cols.append(g_curr - g_old)
                        DR = torch.stack(DR_cols, dim=1)
                        DG = torch.stack(DG_cols, dim=1)
                        gram = DR.T @ DR
                        rhs = DR.T @ r_curr
                        reg = self.anderson_reg * gram.diagonal().mean().clamp_min(1e-30)
                        gram_reg = gram + reg * torch.eye(
                            m_use, dtype=gram.dtype, device=gram.device)
                        try:
                            gamma = torch.linalg.solve(gram_reg, rhs)
                            g_mixed = g_curr - DG @ gamma
                            dA = g_mixed[:nA_el].reshape(shapeA)
                            dB = g_mixed[nA_el:].reshape(shapeB)
                        except torch._C._LinAlgError:
                            pass  # fall through to plain Picard iterate
                    and_xs.append(x_curr)
                    and_gs.append(g_curr)
                    if len(and_xs) > self.anderson_m + 1:
                        and_xs.pop(0)
                        and_gs.pop(0)
                dA_prev = dA
                dB_prev = dB

            if self.log_basic_diagnostics:
                rec = self._emit_basic_diagnostics(
                    state=state, A=A, B=B, A_f=A_f, B_f=B_f,
                    u_A=u_A, u_B=u_B, dA=dA, dB=dB, gA=gA, gB=gB,
                    SA_half_inv=SA_half_inv, SB_half_inv=SB_half_inv,
                    geo_A=geo_A, geo_B=geo_B,
                    sigma_A_t=sigma_A_t, sigma_B_t=sigma_B_t,
                    op_geoA=op_geoA, op_geoB=op_geoB,
                    uA_norm=uA_norm, uB_norm=uB_norm,
                    gA_norm=gA_norm, gB_norm=gB_norm,
                    picard_coeff_t=picard_coeff_t,
                    rho=rho, s_AB=s_AB, lr=lr,
                )
                diag_records.append(rec)

            with maybe_time(timer, "apply"):
                A.add_(dA.to(dtype=A.dtype, device=A.device))
                B.add_(dB.to(dtype=B.dtype, device=B.device))
                A.grad.zero_()
                B.grad.zero_()

        if self.log_basic_diagnostics and diag_records:
            step_count = self.pair_state[0]['step']
            if step_count % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count, diag_records)

    @torch.no_grad()
    @torch.no_grad()
    def _emit_basic_diagnostics(
        self, *, state, A, B, A_f, B_f, u_A, u_B, dA, dB, gA, gB,
        SA_half_inv, SB_half_inv, geo_A, geo_B,
        sigma_A_t, sigma_B_t, op_geoA, op_geoB,
        uA_norm, uB_norm, gA_norm, gB_norm, picard_coeff_t,
        rho, s_AB, lr,
        ssc_c_A=None, ssc_c_B=None,
    ):
        """Basic-tier diagnostics (default ON, ~2% wall). Returns the
        per-pair ``rec`` dict the caller appends to ``diag_records``.

        Pure function over the supplied per-pair tensors (mutates only the
        local ``rec`` it constructs and returns) so both the per-pair and
        batched step paths can call it on the same inputs to produce
        bit-identical diagnostic records. Calls into the heavy-tier
        helpers (``_emit_heavy_factor_accuracy_diag``,
        ``_emit_heavy_chord_slack_diag``, ``_emit_heavy_picard_diagnostics``)
        when their gates fire.
        """
        step_count_local = state['step']
        is_probe_step = (step_count_local % self.diagnostics_every == 0)
        # cos(applied_step, plain-AdamW-direction). See AdamScaledLoRAPost
        # for sign-convention rationale.
        sa_min, sa_max = _gram_eig_extremes_from_factor(A)
        sb_min, sb_max = _gram_eig_extremes_from_factor(B)
        rec = {
            "cos_A": _frob_cos(dA, -u_A),
            "cos_B": _frob_cos(dB, -u_B),
            **({"ssc_c_A": float(ssc_c_A)} if ssc_c_A is not None else {}),
            **({"ssc_c_B": float(ssc_c_B)} if ssc_c_B is not None else {}),
            "norm_dA": float(dA.detach().norm()),
            "norm_dA_adamw_eq": float(lr * uA_norm),
            "norm_dB": float(dB.detach().norm()),
            "norm_dB_adamw_eq": float(lr * uB_norm),
            "norm_A": float(A.detach().to(torch.float32).norm()),
            "norm_B": float(B.detach().to(torch.float32).norm()),
            "SA_min": sa_min, "SA_max": sa_max,
            "SB_min": sb_min, "SB_max": sb_max,
            "rms_scale_A": float(uA_norm / gA_norm),
            "rms_scale_B": float(uB_norm / gB_norm),
        }
        # σ_max optimizer-vs-exact probe. ``sigma_{A,B}_t`` is the optimizer's
        # internal warm-start power-iter estimate that feeds the chord-tight ρ
        # (s_AB = σ_A_opt + σ_B_opt). Compare against the exact value via the
        # already-computed Gram eigenvalue. A persistent ~0 in `_optim` while
        # `_exact` is nonzero is the sticky-zero warm-start failure that froze
        # A in chord-tight whiten + Init[A] runs prior to the
        # `_sigma_max_power_iter_batched` v_init degeneracy guard.
        if sigma_A_t is not None and sa_max == sa_max:
            import math as _m
            sigma_A_exact = float(_m.sqrt(max(sa_max, 0.0)))
            sigma_A_opt = float(sigma_A_t)
            rec["sigma_A_opt"] = sigma_A_opt
            rec["sigma_A_exact"] = sigma_A_exact
            rec["sigma_A_relerr"] = (
                abs(sigma_A_opt - sigma_A_exact) / max(sigma_A_exact, 1e-30)
            )
        if sigma_B_t is not None and sb_max == sb_max:
            import math as _m
            sigma_B_exact = float(_m.sqrt(max(sb_max, 0.0)))
            sigma_B_opt = float(sigma_B_t)
            rec["sigma_B_opt"] = sigma_B_opt
            rec["sigma_B_exact"] = sigma_B_exact
            rec["sigma_B_relerr"] = (
                abs(sigma_B_opt - sigma_B_exact) / max(sigma_B_exact, 1e-30)
            )

        # Wasted-update probe: fraction of dA / dB that flows through to the
        # LoRA forward product dW = B·A. ‖B·dA‖_F / ‖dA‖_F low ⇒ A's update
        # is concentrated in directions of low σ(B) where it doesn't move the
        # loss (B's near-null modes absorb the update). Mirror probe for dB.
        # Specifically diagnostic for chord-tight whiten at high r with
        # rank-deficient B — measures the SB^{-1/2}-induced bias toward
        # B's small-σ directions which carries little loss gradient.
        with torch.no_grad():
            dA_f = dA.detach().to(torch.float32)
            dB_f = dB.detach().to(torch.float32)
            B_f_d = B.detach().to(torch.float32)
            A_f_d = A.detach().to(torch.float32)
            B_dA = B_f_d @ dA_f                      # (d_out, d_in)
            dB_A = dB_f @ A_f_d                      # (d_out, d_in)
            dA_norm = dA_f.norm() + 1e-30
            dB_norm = dB_f.norm() + 1e-30
            rec["frac_dA_through_B"] = float(B_dA.norm() / dA_norm)
            rec["frac_dB_through_A"] = float(dB_A.norm() / dB_norm)

        # Muon+ premise probe (arXiv:2602.21545 §2): after orthogonal-
        # ization, per-row/per-col ℓ₂ norms of geo_{A,B} have high
        # variance even though the matrix is well-conditioned σ-wise.
        # Logged from the PRE-normalization geo_A so the std reflects
        # what the Muon+ normalization step is actually correcting.
        # std/mean ratio ≫ 0 ⇒ Muon+ has something to fix; ≈ 0 ⇒ rows
        # are already balanced and Muon+ is a no-op.
        with torch.no_grad():
            geo_A_f = geo_A.float()
            geo_B_f = geo_B.float()
            rows_A = geo_A_f.pow(2).sum(dim=-1).sqrt()
            cols_A = geo_A_f.pow(2).sum(dim=-2).sqrt()
            rows_B = geo_B_f.pow(2).sum(dim=-1).sqrt()
            cols_B = geo_B_f.pow(2).sum(dim=-2).sqrt()
            rec["geoA_row_norm_cv"] = float(
                rows_A.std() / rows_A.mean().clamp_min(1e-30))
            rec["geoA_col_norm_cv"] = float(
                cols_A.std() / cols_A.mean().clamp_min(1e-30))
            rec["geoB_row_norm_cv"] = float(
                rows_B.std() / rows_B.mean().clamp_min(1e-30))
            rec["geoB_col_norm_cv"] = float(
                cols_B.std() / cols_B.mean().clamp_min(1e-30))

        # H1 — cross-term ratios γ_A, γ_B. Always cheap; uses the
        # APPLIED step (dA, dB) as the dB_prev/dA_prev surrogate for
        # the would-be iter-2 correction. Defined as the relative
        # magnitude of the perturbation that iter-2 would inject,
        # using the COEFFICIENT THAT IS ACTUALLY APPLIED IN THE
        # PICARD LOOP and the post-unit-polar-normalization u_A so
        # the ratio reflects what the polar map sees:
        #     γ_A = ‖picard_coeff · Bᵀ dB A‖_F / ‖ū_A‖_F
        #     γ_B = ‖picard_coeff · B  dA Aᵀ‖_F / ‖ū_B‖_F
        # For chord-tight family, picard_coeff = 2/(ρ·s) (computed
        # above as picard_coeff_t). For other variants, picard_coeff
        # = picard_alpha/lr (the legacy scaling). Note u_A here has
        # already been replaced by ū_A = u_A / σ_XA above when
        # unit-polar normalization is active, so the denominator
        # correctly reflects polar-input magnitude.
        coeff_t = (picard_coeff_t
                   if picard_coeff_t is not None
                   else (self.picard_alpha / lr))
        cross_A = coeff_t * (B_f.T @ dB.float() @ A_f)
        cross_B = coeff_t * (B_f @ dA.float() @ A_f.T)
        rec["gamma_A"] = float(cross_A.norm() / (u_A.norm() + 1e-30))
        rec["gamma_B"] = float(cross_B.norm() / (u_B.norm() + 1e-30))

        # Factor diagnostics (balance / stable-rank / nrank / σ_max) — shared
        # across all LoRA optimizers; pure function of (A, B). See
        # lora_playground.optim_diagnostics.factor_diagnostics.
        rec.update(factor_diagnostics(A_f, B_f))

        try:
            # X_unc spectrum probe (Step 3 prep — clip τ-rule
            # design). The spectrum of the whitened Adam direction
            # X_unc = S_B^{-1/2} u_A is the input to the per-block
            # operator (polar in this baseline; clip in the
            # candidate). Its singular values determine whether
            # clip would do real work. SVD is r×n / m×r with r
            # small — cheap.
            Xunc_A = SB_half_inv @ u_A           # (r, n)
            Xunc_B = u_B @ SA_half_inv           # (m, r)
            sv_A = torch.linalg.svdvals(Xunc_A.float())
            sv_B = torch.linalg.svdvals(Xunc_B.float())
            sv_A_sorted, _ = torch.sort(sv_A, descending=True)
            sv_B_sorted, _ = torch.sort(sv_B, descending=True)
            sv_A_max = float(sv_A_sorted[0])
            sv_B_max = float(sv_B_sorted[0])
            sv_A_min = float(sv_A_sorted[-1])
            sv_B_min = float(sv_B_sorted[-1])
            sv_A_med = float(sv_A_sorted[len(sv_A_sorted) // 2])
            sv_B_med = float(sv_B_sorted[len(sv_B_sorted) // 2])
            # p90 (= clip-threshold candidate)
            p90_idx_A = max(0, int(0.1 * len(sv_A_sorted)) - 1)
            p90_idx_B = max(0, int(0.1 * len(sv_B_sorted)) - 1)
            sv_A_p90 = float(sv_A_sorted[p90_idx_A])
            sv_B_p90 = float(sv_B_sorted[p90_idx_B])
            rec["xunc_A_smax"] = sv_A_max
            rec["xunc_A_smin"] = sv_A_min
            rec["xunc_A_smedian"] = sv_A_med
            rec["xunc_A_sp90"] = sv_A_p90
            rec["xunc_A_frob"] = float(sv_A.pow(2).sum().sqrt())
            rec["xunc_A_stable_rank"] = float(
                sv_A.pow(2).sum() / (sv_A_max ** 2 + 1e-30))
            rec["xunc_A_participation"] = float(
                sv_A.sum().pow(2) / (sv_A.pow(2).sum() + 1e-30))
            rec["xunc_B_smax"] = sv_B_max
            rec["xunc_B_smin"] = sv_B_min
            rec["xunc_B_smedian"] = sv_B_med
            rec["xunc_B_sp90"] = sv_B_p90
            rec["xunc_B_frob"] = float(sv_B.pow(2).sum().sqrt())
            rec["xunc_B_stable_rank"] = float(
                sv_B.pow(2).sum() / (sv_B_max ** 2 + 1e-30))
            rec["xunc_B_participation"] = float(
                sv_B.sum().pow(2) / (sv_B.pow(2).sum() + 1e-30))
            # Reference magnitude: would-be clip-τ from R-equal rule.
            # τ_R-equal = ‖X_unc‖_F / √r so ratio (smax / τ_R-equal)
            # = smax · √r / ‖X_unc‖_F tells us how peaky vs flat
            # the spectrum is in the units that matter for clip.
            r = u_A.shape[0]
            rec["xunc_A_smax_over_tau_equal"] = sv_A_max * (r ** 0.5) / (rec["xunc_A_frob"] + 1e-30)

            # cos(polar, clip) diagnostic — measures how much the
            # operator choice affects step direction. Both operators
            # preserve U, V; only the singular values differ. Compute
            # cos analytically without re-doing SVDs.
            # polar: σ → 1; clip: σ → min(σ, τ_R-equal).
            # cos(polar, clip) = Σ min(σ, τ) / (√r · √Σ min(σ, τ)²)
            tau_A = float(rec["xunc_A_frob"]) / max(1.0, r ** 0.5)
            tau_B = float(rec["xunc_B_frob"]) / max(1.0, r ** 0.5)
            sv_A_clipped = sv_A.clamp_max(tau_A)
            sv_B_clipped = sv_B.clamp_max(tau_B)
            sumA = float(sv_A_clipped.sum())
            fnA = float(sv_A_clipped.pow(2).sum().sqrt() + 1e-30)
            sumB = float(sv_B_clipped.sum())
            fnB = float(sv_B_clipped.pow(2).sum().sqrt() + 1e-30)
            sqrt_r = max(1.0, r ** 0.5)
            rec["cos_polar_clip_A"] = sumA / (sqrt_r * fnA)
            rec["cos_polar_clip_B"] = sumB / (sqrt_r * fnB)
            rec["xunc_B_smax_over_tau_equal"] = sv_B_max * (r ** 0.5) / (rec["xunc_B_frob"] + 1e-30)
        except torch._C._LinAlgError:
            for k in ("nrank_A_1e3", "nrank_A_1e2", "nrank_B_1e3",
                      "nrank_B_1e2", "stable_rank_A", "stable_rank_B"):
                rec[k] = float("nan")
            rec.setdefault("balance_resid", float("nan"))

        # AWC — Adam-direction compatibility diagnostic. Raw LoRA gradients
        # from one dense gradient G obey (g_A A^T) = (B^T g_B). The matrices
        # below apply the same core-coordinate check to Adam directions:
        # S_A_aw = SB^{-1/2} (u_A A^T) SA^{-1/2},
        # S_B_aw = SB^{-1/2} (B^T u_B) SA^{-1/2}. Their mismatch says the
        # independently Adam-preconditioned A/B directions are incompatible
        # with any single dense-gradient core. It does NOT by itself prove
        # noise, usefulness, or which polar/SSC spectrum should be preferred;
        # treat these fields as exploratory diagnostics only.
        # Cost: 2 r×r matmuls + norms per pair per step.
        H_A = u_A @ A_f.T                                   # (r, r)
        H_B = B_f.T @ u_B                                   # (r, r)
        S_A_aw = SB_half_inv @ H_A @ SA_half_inv            # (r, r)
        S_B_aw = SB_half_inv @ H_B @ SA_half_inv            # (r, r)
        fA = float(S_A_aw.norm())
        fB = float(S_B_aw.norm())
        fdiff = float((S_A_aw - S_B_aw).norm())
        fsum = float((S_A_aw + S_B_aw).norm())
        fdot = float((S_A_aw * S_B_aw).sum())
        rec["awc_SA_frob"] = fA
        rec["awc_SB_frob"] = fB
        rec["awc_diff_frob"] = fdiff
        rec["awc_sum_frob"] = fsum
        rec["awc_cos_AB"] = fdot / (fA * fB + 1e-30)
        # q_agree = E+/(E++E-) with E+ = ||S+||²/4, E- = ||S-||²/4.
        e_plus = (fsum ** 2) / 4.0
        e_minus = (fdiff ** 2) / 4.0
        rec["awc_q_agree"] = e_plus / (e_plus + e_minus + 1e-30)
        # Exploratory normalized disagreement scalar:
        #   λ_core = ||S_A - S_B||² / (2 (||S_A||² + ||S_B||²) + ε)
        # In [0, 1]: 0 when S_A ≡ S_B; 1 when S_A ≡ -S_B. This is a
        # compatibility residual, not a validated coupling policy.
        rec["awc_lambda_core"] = (fdiff ** 2) / (2.0 * (fA ** 2 + fB ** 2) + 1e-30)

        # Higham accuracy + S conditioning probe. Tracks the
        # iterative S^{-1/2} solver's quality vs an eigh reference.
        # higham_iters=10 (default) is safe for well-to-moderate-
        # conditioned S but degrades sharply on ill-conditioned S
        # (synthetic bench at σ_min/σ_max ≈ 0.01 gave 52% rel error
        # at iters=10 — needs iters=20 for ~1e-5 error). This probe
        # tells us whether REAL A·A^T spectra during training ever
        # enter the "ill" regime, vs only synthetic stress tests.
        # ~6 r×r ops per pair per probe step (cheap).
        # cond(S_A), cond(S_B) — CHEAP (r×r eigvalsh): kept in basic tier.
        try:
            SA_eigs = torch.linalg.eigvalsh(A_f @ A_f.T).clamp_min(0.0)
            SB_eigs = torch.linalg.eigvalsh(B_f.T @ B_f).clamp_min(0.0)
            SA_max = float(SA_eigs.max()); SA_min = float(SA_eigs.min())
            SB_max = float(SB_eigs.max()); SB_min = float(SB_eigs.min())
            rec["cond_SA"] = SA_max / max(SA_min, 1e-30)
            rec["cond_SB"] = SB_max / max(SB_min, 1e-30)
        except Exception:
            for k in ("cond_SA", "cond_SB"):
                rec[k] = float("nan")
        # Heavy factor-accuracy diagnostics (higham + power-iter probes).
        if self.log_heavy_diagnostics:
            self._emit_heavy_factor_accuracy_diag(
                rec, A_f=A_f, B_f=B_f, geo_A=geo_A, geo_B=geo_B,
                sigma_A_t=sigma_A_t, sigma_B_t=sigma_B_t,
                op_geoA=op_geoA, op_geoB=op_geoB,
            )

        # Stage-0 chord-tight diagnostics (plan
        # there-are-a-few-indexed-hickey).
        #
        # Probe D — Adam-preconditioning gauge residual.
        # E := u_A A^T − B^T u_B (r × r). For raw factor gradients
        # g_A = B^T G, g_B = G A^T (G = ∂L/∂W), so g_A A^T = B^T G A^T
        # = B^T g_B identically — E_raw ≡ 0. Adam preconditioning
        # breaks the identity; ‖E‖_F measures the geometric distortion
        # induced by the per-coordinate v_t scaling. Generic
        # diagnostic, useful across the broader optimizer family.
        E_gauge = H_A - H_B                                  # reuse awc H_*
        fE_gauge = float(E_gauge.norm())
        rec["adam_gauge_residual_frob"] = fE_gauge
        rec["adam_gauge_residual_rel"] = fE_gauge / max(fA, fB, 1e-30)

        # Probes A, B, C-tight only meaningful under spectral_chord_tight
        # (rho is the tight-chord scalar; op_geoA/op_geoB are the
        # operator norms ‖D_A‖_2, ‖D_B‖_2 of the polar directions).
        if self.magnitude_rule in ("spectral_chord_tight",
                                   "spectral_chord_direction"):
            lr_f = float(lr)
            rho_f = float(rho.detach()) if torch.is_tensor(rho) else float(rho)

            # Probe A — chord_slack = ‖ΔW‖₂ / lr. Compute it with plain
            # power iteration on the low-rank chord factors, not by forming
            # the dense d_out × d_in matrix.
            try:
                sigma_chord = _chord_update_opnorm_power_iter(
                    A_f, B_f, dA, dB, n_iters=8,
                )
                rec["chord_slack"] = float(sigma_chord / max(lr_f, 1e-30))
            except Exception:
                rec["chord_slack"] = float("nan")

            # Optional direct-SVD cross-check. This is intentionally kept in
            # the heavy tier and logged under a separate key so the cheap
            # power-iteration diagnostic is always the canonical field.
            if self.log_heavy_diagnostics:
                self._emit_heavy_chord_slack_diag(
                    rec, A_f=A_f, B_f=B_f, dA=dA, dB=dB, lr_f=lr_f,
                )

            # Probe B — direction-aware radius gain.
            # P = D_A / ‖D_A‖_2, Q = D_B / ‖D_B‖_2 are unit-norm
            # factor directions. With dA = -λ P, dB = -λ Q the safe
            # direction-aware bound is
            #   ‖ΔW‖_2 ≤ λ (‖B P‖_2 + ‖Q A‖_2) + λ² ‖Q P‖_2 = a λ + b λ².
            # Setting that to lr and solving for λ gives the tighter
            # (still safe) radius λ_dir vs the worst-case rho.
            try:
                op_A_safe = op_geoA + 1e-30
                op_B_safe = op_geoB + 1e-30
                P_dir = (geo_A.float() / op_A_safe).detach()         # (r, n)
                Q_dir = (geo_B.float() / op_B_safe).detach()         # (m, r)
                GBB = B_f.T @ B_f                                    # (r, r) sym PSD
                GAA = A_f @ A_f.T                                    # (r, r) sym PSD
                PPt = P_dir @ P_dir.T                                # (r, r) sym PSD
                QtQ = Q_dir.T @ Q_dir                                # (r, r) sym PSD
                # σ²_max(BP) = λ_max(L_PPt^T · GBB · L_PPt), L_PPt =
                # chol(PPt). Eigvalsh on the SYMMETRIC reduced form
                # (formerly used `eigvals` on the non-symmetric
                # PPt @ GBB which over-estimated; same issue as the
                # chord-slack probe).
                def _sigma_max_via_chol_eigh(G_outer, G_inner):
                    diag_load = 1e-12 * G_inner.diagonal().abs().mean().clamp_min(1e-30)
                    damped = G_inner + diag_load * torch.eye(
                        G_inner.shape[-1], dtype=G_inner.dtype,
                        device=G_inner.device)
                    Lc = torch.linalg.cholesky(damped)
                    M = Lc.T @ G_outer @ Lc
                    return float(torch.linalg.eigvalsh(M).clamp_min(0.0).max().sqrt())
                sigma_BP = _sigma_max_via_chol_eigh(GBB, PPt)
                sigma_QA = _sigma_max_via_chol_eigh(GAA, QtQ)
                sigma_QP = _sigma_max_via_chol_eigh(PPt, QtQ)
            except torch._C._LinAlgError:
                sigma_BP = sigma_QA = sigma_QP = float("nan")
            a_dir = sigma_BP + sigma_QA
            b_dir = sigma_QP
            if a_dir != a_dir:  # NaN propagation
                lambda_dir = float("nan")
            elif b_dir <= 1e-30:
                lambda_dir = lr_f / max(a_dir, 1e-30)
            else:
                lambda_dir = (-a_dir + (a_dir * a_dir + 4.0 * b_dir * lr_f) ** 0.5) / (2.0 * b_dir)
            s_AB_f = float(s_AB) if torch.is_tensor(s_AB) else float(s_AB)
            rec["lambda_dir"] = lambda_dir
            rec["lambda_dir_gain"] = lambda_dir / max(rho_f, 1e-30)
            rec["dir_a"] = a_dir
            rec["dir_b"] = b_dir
            rec["dir_a_over_s"] = a_dir / max(s_AB_f, 1e-30)

            # Probe C-tight — saturation fraction and polar-vs-clip
            # cosine in WHITENED singular-value space at the
            # tight-chord threshold τ_A = rho / ‖D_A‖_2, the §8
            # saturating-regime threshold from
            # algorithm_tight_chord.md. Distinct from the existing
            # cos_polar_clip_A which uses the R-equal threshold
            # τ_R = ‖X_unc‖_F / √r. Polar maps every nonzero σ → τ,
            # clip maps σ → min(η σ, τ); they share singular vectors
            # so the cosine is a singular-value-only comparison.
            try:
                c_A_mat = (SB_half_inv @ u_A).float()
                c_B_mat = (u_B @ SA_half_inv).float()
                sv_cA_tight = torch.linalg.svdvals(c_A_mat)
                sv_cB_tight = torch.linalg.svdvals(c_B_mat)
                tau_A_tight = rho_f / max(float(op_geoA), 1e-30)
                tau_B_tight = rho_f / max(float(op_geoB), 1e-30)
                eta_sA = lr_f * sv_cA_tight
                eta_sB = lr_f * sv_cB_tight
                clip_A_sv = torch.clamp(eta_sA, max=tau_A_tight)
                clip_B_sv = torch.clamp(eta_sB, max=tau_B_tight)
                # Polar vector (in σ-space): all entries τ, length √r·τ.
                n_cA = clip_A_sv.numel()
                n_cB = clip_B_sv.numel()
                polar_norm_A = (n_cA ** 0.5) * tau_A_tight
                polar_norm_B = (n_cB ** 0.5) * tau_B_tight
                clip_norm_A = float(clip_A_sv.norm()) + 1e-30
                clip_norm_B = float(clip_B_sv.norm()) + 1e-30
                rec["cos_polar_clip_tight_A"] = (
                    tau_A_tight * float(clip_A_sv.sum())
                    / (max(polar_norm_A, 1e-30) * clip_norm_A)
                )
                rec["cos_polar_clip_tight_B"] = (
                    tau_B_tight * float(clip_B_sv.sum())
                    / (max(polar_norm_B, 1e-30) * clip_norm_B)
                )
                rec["sat_frac_tight_A"] = float((eta_sA >= tau_A_tight).float().mean())
                rec["sat_frac_tight_B"] = float((eta_sB >= tau_B_tight).float().mean())
                rec["tau_tight_A"] = tau_A_tight
                rec["tau_tight_B"] = tau_B_tight
            except torch._C._LinAlgError:
                for _k in ("cos_polar_clip_tight_A", "cos_polar_clip_tight_B",
                           "sat_frac_tight_A", "sat_frac_tight_B",
                           "tau_tight_A", "tau_tight_B"):
                    rec[_k] = float("nan")

        # H2/H3 — Picard contraction + polar sensitivity probes (heavy).
        if is_probe_step and self.log_heavy_diagnostics:
            self._emit_heavy_picard_diagnostics(
                rec, u_A=u_A, u_B=u_B,
                SA_half_inv=SA_half_inv, SB_half_inv=SB_half_inv, lr=lr,
                A_f=A_f, B_f=B_f, dA=dA, dB=dB, gA=gA, gB=gB,
            )
        return rec

    def _emit_heavy_picard_diagnostics(
        self, rec, *, u_A, u_B, SA_half_inv, SB_half_inv, lr,
        A_f, B_f, dA, dB, gA, gB,
    ):
        """H2/H3 — Picard contraction + polar sensitivity probes.

        ~3 extra _polar_pipeline calls per pair per probe step → ~30 s/probe
        at r=64. Always runs 3 iters from zero so uncoupled/coupled compare
        symmetrically; independent of self.picard_iters. Mutates ``rec``.
        """
        dA1, dB1, _, _, _, _, _, _, P_A1, P_B1 = self._polar_pipeline(
            u_A, u_B, SA_half_inv, SB_half_inv, lr)
        u_A_2 = u_A + (B_f.T @ dB1 @ A_f) / lr
        u_B_2 = u_B + (B_f @ dA1 @ A_f.T) / lr
        dA2, dB2, _, _, _, _, _, _, P_A2, P_B2 = self._polar_pipeline(
            u_A_2, u_B_2, SA_half_inv, SB_half_inv, lr)
        u_A_3 = u_A + (B_f.T @ dB2 @ A_f) / lr
        u_B_3 = u_B + (B_f @ dA2 @ A_f.T) / lr
        dA3, dB3, _, _, _, _, _, _, _, _ = self._polar_pipeline(
            u_A_3, u_B_3, SA_half_inv, SB_half_inv, lr)
        nA1 = float(dA1.norm()) + 1e-30
        nA2 = float(dA2.norm()) + 1e-30
        nB1 = float(dB1.norm()) + 1e-30
        nB2 = float(dB2.norm()) + 1e-30
        rec["picard_contract_A_12"] = float((dA2 - dA1).norm()) / nA1
        rec["picard_contract_A_23"] = float((dA3 - dA2).norm()) / nA2
        rec["picard_contract_B_12"] = float((dB2 - dB1).norm()) / nB1
        rec["picard_contract_B_23"] = float((dB3 - dB2).norm()) / nB2
        rec["polar_cos_A_12"] = _frob_cos(P_A1, P_A2)
        rec["polar_cos_B_12"] = _frob_cos(P_B1, P_B2)
        # Oscillation detector — cos between successive Picard
        # iterate displacements δ_0 = dA2 - dA1 and δ_1 = dA3 - dA2.
        # Positive ⇒ monotone contraction toward fixed point.
        # Negative ⇒ iterates oscillating across the fixed point;
        # signature of negative-eigenvalue Picard Jacobian.
        # Per-pair scalar; aggregated to {min, median, max} via
        # _emit_optim_diagnostics.
        delta_A_0 = dA2 - dA1
        delta_A_1 = dA3 - dA2
        delta_B_0 = dB2 - dB1
        delta_B_1 = dB3 - dB2
        rec["picard_osc_cos_A"] = _frob_cos(delta_A_1, delta_A_0)
        rec["picard_osc_cos_B"] = _frob_cos(delta_B_1, delta_B_0)
        rec.update(_finite_step_product_diagnostics(A_f, B_f, dA, dB))
        # Cross-term direction probe — does the iter-1→iter-2
        # displacement (the part the cross-term injects) point
        # along the gradient direction (-u_A)? Positive ⇒ cross-
        # term is descent-aligned refinement. Negative or near-
        # zero ⇒ cross-term is rotation orthogonal to gradient
        # (the noise hypothesis at small r).
        rec["cross_cos_A"] = _frob_cos(delta_A_0, -u_A)
        rec["cross_cos_B"] = _frob_cos(delta_B_0, -u_B)
        rec["cross_norm_A_rel"] = float(delta_A_0.norm() / nA1)
        rec["cross_norm_B_rel"] = float(delta_B_0.norm() / nB1)

        # Cautious-mask diagnostic — per-coordinate sign agreement of
        # the iter-2 correction (δ = dA2−dA1) with the descent
        # direction (−grad_A). Two reductions:
        #   *_count_frac: fraction of coordinates where signs agree
        #     (= what fraction of the correction the cautious mask
        #     would preserve if applied uniformly).
        #   *_norm_frac: fraction of ‖δ‖² coming from agreeing
        #     coordinates (= what fraction of the correction's
        #     energy survives the cautious mask). More directly
        #     predicts how cautious-coupled would behave.
        # gA, gB are the raw gradients on A, B (computed earlier
        # in this step from A.grad / B.grad).
        neg_gA = -gA
        neg_gB = -gB
        mask_A = (torch.sign(delta_A_0) == torch.sign(neg_gA))
        mask_B = (torch.sign(delta_B_0) == torch.sign(neg_gB))
        rec["cautious_mask_A_count_frac"] = float(mask_A.float().mean())
        rec["cautious_mask_B_count_frac"] = float(mask_B.float().mean())
        delta_A_sq = delta_A_0 * delta_A_0
        delta_B_sq = delta_B_0 * delta_B_0
        den_A = float(delta_A_sq.sum()) + 1e-30
        den_B = float(delta_B_sq.sum()) + 1e-30
        rec["cautious_mask_A_norm_frac"] = float(
            (delta_A_sq * mask_A.float()).sum() / den_A)
        rec["cautious_mask_B_norm_frac"] = float(
            (delta_B_sq * mask_B.float()).sum() / den_B)
        # Baseline: agreement of iter-1 step itself with −grad.
        # If iter-1 already disagrees on many coordinates, the
        # mask isn't isolating "iter-2 is bad" from "every step
        # has noise vs raw grad."
        iter1_mask_A = (torch.sign(dA1) == torch.sign(neg_gA))
        iter1_mask_B = (torch.sign(dB1) == torch.sign(neg_gB))
        rec["cautious_iter1_A_count_frac"] = float(iter1_mask_A.float().mean())
        rec["cautious_iter1_B_count_frac"] = float(iter1_mask_B.float().mean())

        # Descent alignment + tangent magnitude per iter (mechanism
        # diagnostic — k=2's r=64 benefit comes from JOINT NE
        # convergence, not col(B) refinement).
        # descent_iter = ⟨G_A, dA⟩ + ⟨G_B, dB⟩ (negative ⇒
        # descent direction). If iter 2 < iter 1, k=2 buys
        # more linear descent per step.
        # frob_J_iter = ‖B dA + dB A‖_F (joint tangent norm).
        for tag, dA_var, dB_var in [
            ("iter1", dA1, dB1),
            ("iter2", dA2, dB2),
        ]:
            dA32 = dA_var.float(); dB32 = dB_var.float()
            rec[f"descent_{tag}"] = float(
                (gA * dA32).sum() + (gB * dB32).sum()
            )
            Jt = B_f @ dA32 + dB32 @ A_f
            rec[f"frob_J_{tag}"] = float(Jt.norm())

        # col(B) decomposition of dB at iter 1 vs iter 2
        # (mechanism diagnostic for r=64 cross-coupling).
        # Hypothesis: at r=64 with k=2, baseline polar's win
        # comes from iter 2 GROWING the col(B) component of
        # dB (refining the existing preconditioner). Gauge
        # k=2 should NOT show this growth (extension-forced).
        # P_col(B) = Q_B Q_B^T (projector onto col(B)).
        # Decompose: dB_iter = P_col(B) · dB_iter + (I − P_col(B)) · dB_iter.
        Q_B_proj, _ = torch.linalg.qr(B_f, mode='reduced')  # (m, r)
        for tag, dB_var in [("iter1", dB1), ("iter2", dB2)]:
            dB32 = dB_var.float()
            proj = Q_B_proj @ (Q_B_proj.T @ dB32)
            perp = dB32 - proj
            rec[f"colB_frac_{tag}"] = float(
                (proj.norm() / (dB32.norm() + 1e-30)).pow(2)
            )
            rec[f"colB_norm_{tag}"] = float(proj.norm())
            rec[f"perp_norm_{tag}"] = float(perp.norm())

        # Local-model variational score for k=1 and k=2 candidates
        # (see plan i-read-all-three-quizzical-plum, Step 1).
        # score(ΔA, ΔB) = ⟨u_A, ΔA⟩ + ⟨u_B, ΔB⟩
        #                 + (1/(2·lr))·‖B·ΔA + ΔB·A‖_F²
        # Negative (k2 − k1) ⇒ the per-step variational program
        # prefers k=2 over k=1 on this pair. If the sign of
        # (k2 − k1) consistently matches the empirical winner per
        # rank, a deterministic local-model selector is a no-HP
        # rule that picks k from local geometry.
        def _local_score(dA_, dB_):
            dA32 = dA_.float()
            dB32 = dB_.float()
            lin = float((u_A * dA32).sum() + (u_B * dB32).sum())
            J = B_f @ dA32 + dB32 @ A_f
            coupling = 0.5 * float((J * J).sum()) / lr
            return lin + coupling
        rec["local_score_k1"] = _local_score(dA1, dB1)
        rec["local_score_k2"] = _local_score(dA2, dB2)
        rec["local_score_k3"] = _local_score(dA3, dB3)
        rec["local_score_k2_minus_k1"] = (
            rec["local_score_k2"] - rec["local_score_k1"]
        )
        rec["local_score_k3_minus_k1"] = (
            rec["local_score_k3"] - rec["local_score_k1"]
        )

        # Compatibility diagnostic over Picard iterates. Decompose each
        # iterate's (dA, dB) into the r x r components visible through A and B:
        #   C_A^(k) = dA^(k) A^T G_A^{-1}     (r × r)
        #   C_B^(k) = G_B^{-1} B^T dB^(k)     (r × r)
        # Then sum/diff modes:
        #   X_C^(k) = C_A + C_B
        #   X_D^(k) = C_A - C_B
        # These fields track magnitude evolution and direction preservation
        # across k = 1, 2, 3. They do not by themselves prove de-duplication,
        # signal quality, or a preferred NS/SSC spectrum.
        GA_inv = SA_half_inv @ SA_half_inv     # (r, r)
        GB_inv = SB_half_inv @ SB_half_inv     # (r, r)
        def _core_drives(dA_var, dB_var):
            dA32 = dA_var.float(); dB32 = dB_var.float()
            C_A = (dA32 @ A_f.T) @ GA_inv      # (r, r)
            C_B = GB_inv @ (B_f.T @ dB32)      # (r, r)
            return C_A + C_B, C_A - C_B
        XC1, XD1 = _core_drives(dA1, dB1)
        XC2, XD2 = _core_drives(dA2, dB2)
        XC3, XD3 = _core_drives(dA3, dB3)
        # Joint tangent norm at iter 3 (extends existing iter1/iter2)
        J3_full = B_f @ dA3.float() + dB3.float() @ A_f
        rec["frob_J_iter3"] = float(J3_full.norm())
        # Magnitudes
        nC1 = float(XC1.norm()) + 1e-30
        nC2 = float(XC2.norm()) + 1e-30
        nC3 = float(XC3.norm()) + 1e-30
        nD1 = float(XD1.norm()) + 1e-30
        nD2 = float(XD2.norm()) + 1e-30
        nD3 = float(XD3.norm()) + 1e-30
        rec["XC_iter1_frob"] = nC1
        rec["XC_iter2_frob"] = nC2
        rec["XC_iter3_frob"] = nC3
        rec["XD_iter1_frob"] = nD1
        rec["XD_iter2_frob"] = nD2
        rec["XD_iter3_frob"] = nD3
        # Shrink ratios (1 - ratio): positive ⇒ Picard shrunk it
        rec["XC_shrink_2v1"] = 1.0 - nC2 / nC1
        rec["XC_shrink_3v1"] = 1.0 - nC3 / nC1
        rec["XD_shrink_2v1"] = 1.0 - nD2 / nD1
        rec["XD_shrink_3v1"] = 1.0 - nD3 / nD1
        # Direction preservation
        rec["XC_cos_2v1"] = float((XC2 * XC1).sum()) / (nC1 * nC2)
        rec["XC_cos_3v1"] = float((XC3 * XC1).sum()) / (nC1 * nC3)
        rec["XD_cos_2v1"] = float((XD2 * XD1).sum()) / (nD1 * nD2)
        rec["XD_cos_3v1"] = float((XD3 * XD1).sum()) / (nD1 * nD3)
        # Energy split: what fraction of the total core energy is
        # in the agreed (C) vs ownership (D) mode at each iterate?
        rec["XC_frac_iter1"] = (nC1 ** 2) / (nC1 ** 2 + nD1 ** 2)
        rec["XC_frac_iter2"] = (nC2 ** 2) / (nC2 ** 2 + nD2 ** 2)
        rec["XC_frac_iter3"] = (nC3 ** 2) / (nC3 ** 2 + nD3 ** 2)

        # k=1→k=3 dense update difference: what fraction lives in
        # the rank-r shared-core subspace (i.e. is attributable to
        # ΔX_C = X_C^(3) - X_C^(1))?
        # ΔJ_total = B (dA3 - dA1) + (dB3 - dB1) A    (dense)
        # ΔJ_core  = B ΔX_C A                          (rank ≤ r)
        # Use trace identity ||B X A||² = tr(G_B X G_A X^T) for the
        # core norm; compute ΔJ_total dense (cheap matmul).
        GA_full = A_f @ A_f.T               # (r, r)
        GB_full = B_f.T @ B_f               # (r, r)
        dXC = XC3 - XC1                     # (r, r)
        sq_core_dJ = float(((GB_full @ dXC @ GA_full) * dXC).sum())
        dJ_full = B_f @ (dA3.float() - dA1.float()) + (dB3.float() - dB1.float()) @ A_f
        sq_dJ = float(dJ_full.pow(2).sum())
        rec["dJ_3v1_total_frob"] = sq_dJ ** 0.5
        rec["dJ_3v1_core_frob"] = max(sq_core_dJ, 0.0) ** 0.5
        rec["dJ_3v1_core_frac"] = max(sq_core_dJ, 0.0) / (sq_dJ + 1e-30)

        # Base-rate diagnostic: what fraction of J^(k) itself
        # (not just the k-difference) lives in the rank-r shared-
        # core subspace P_U J P_V where P_U = projector onto
        # col(B), P_V = projector onto row(A)? Compares against
        # dJ_3v1_core_frac to determine whether Picard's action is
        # specifically targeting the core (R_I = dJ_core_frac /
        # J_core_frac >> 1) or just inheriting the base rate
        # (R_I ≈ 1 means everything is in the core anyway).
        # Trace identity: ||P_U J P_V||² ≈ tr(M G_A^{-1} M^T G_B^{-1})
        # where M = B^T J A^T = G_B dA A^T + B^T dB G_A (r×r).
        def _core_frac(dA_var, dB_var):
            dA32 = dA_var.float(); dB32 = dB_var.float()
            M = GB_full @ (dA32 @ A_f.T) + (B_f.T @ dB32) @ GA_full
            sq_core = float(((M @ GA_inv) * (GB_inv @ M)).sum())
            Jt = B_f @ dA32 + dB32 @ A_f
            sq_full = float(Jt.pow(2).sum())
            return max(sq_core, 0.0) / (sq_full + 1e-30)
        rec["J_core_frac_iter1"] = _core_frac(dA1, dB1)
        rec["J_core_frac_iter2"] = _core_frac(dA2, dB2)
        rec["J_core_frac_iter3"] = _core_frac(dA3, dB3)

        # Scalar gain fit. Tests whether Picard's effect on X_C
        # and X_D is literally a scalar attenuation / amplification:
        #   X_C^(3) ≈ a_C · X_C^(1),   X_D^(3) ≈ a_D · X_D^(1).
        # Residuals r_C, r_D measure how well the scalar fit holds.
        aC_3v1 = float((XC3 * XC1).sum()) / (nC1 ** 2)
        aD_3v1 = float((XD3 * XD1).sum()) / (nD1 ** 2)
        rec["aC_3v1"] = aC_3v1
        rec["aD_3v1"] = aD_3v1
        rec["rC_3v1"] = float((XC3 - aC_3v1 * XC1).norm()) / nC3
        rec["rD_3v1"] = float((XD3 - aD_3v1 * XD1).norm()) / nD3

        # Hidden-motion ratio: how much core energy lives in the
        # first-order-invisible ownership mode X_D vs the
        # identifiable mode X_C, at each iterate.
        rec["h_iter1"] = (nD1 ** 2) / (nC1 ** 2)
        rec["h_iter2"] = (nD2 ** 2) / (nC2 ** 2)
        rec["h_iter3"] = (nD3 ** 2) / (nC3 ** 2)

        # Second-order pollution: finite-update second-order term
        # ΔB · ΔA (which is invisible to first-order J but real in
        # the actual factor update) relative to J magnitude.
        # Predicts: q grows more under Picard at low rank if X_D
        # amplification feeds a larger second-order interaction.
        def _q(dA_var, dB_var, J_norm):
            so = dB_var.float() @ dA_var.float()
            return float(so.norm()) / (J_norm + 1e-30)
        rec["q_iter1"] = _q(dA1, dB1, rec["frob_J_iter1"])
        rec["q_iter2"] = _q(dA2, dB2, rec["frob_J_iter2"])
        rec["q_iter3"] = _q(dA3, dB3, rec["frob_J_iter3"])

        # Gram drift: relative change in (A+ΔA)(A+ΔA)^T vs AA^T,
        # per iterate. Tests whether X_D growth at low rank feeds
        # downstream preconditioner instability.
        nGA = float(GA_full.norm()) + 1e-30
        nGB = float(GB_full.norm()) + 1e-30
        def _gram_drift(dA_var, dB_var):
            dA32 = dA_var.float(); dB32 = dB_var.float()
            A_new = A_f + dA32
            B_new = B_f + dB32
            gA = float((A_new @ A_new.T - GA_full).norm()) / nGA
            gB = float((B_new.T @ B_new - GB_full).norm()) / nGB
            return gA, gB
        gA1, gB1 = _gram_drift(dA1, dB1)
        gA2, gB2 = _gram_drift(dA2, dB2)
        gA3, gB3 = _gram_drift(dA3, dB3)
        rec["gA_iter1"] = gA1
        rec["gA_iter2"] = gA2
        rec["gA_iter3"] = gA3
        rec["gB_iter1"] = gB1
        rec["gB_iter2"] = gB2
        rec["gB_iter3"] = gB3


    @torch.no_grad()
    def _emit_heavy_factor_accuracy_diag(
        self, rec, *, A_f, B_f, geo_A, geo_B,
        sigma_A_t, sigma_B_t, op_geoA, op_geoB,
    ):
        """Heavy probe-step diagnostics: higham SPD-inverse accuracy vs eigh,
        and cold-start power-iter σ_max accuracy vs eigh reference. Mutates
        ``rec``. Each block has its own ``if self.log_heavy_diagnostics``
        gate (the powiter block additionally checks ``self.magnitude_rule``).
        """
        # higham accuracy — HEAVY (double SPD inversion via eigh + matmuls):
        # gated on log_heavy_diagnostics. ~5-30s per probe step at r=64
        # (one eigh inversion per LoRA pair × hundreds of pairs).
        if self.log_heavy_diagnostics:
          try:
            SA_grm = A_f @ A_f.T
            SB_grm = B_f.T @ B_f
            eyeA = torch.eye(SA_grm.shape[0], dtype=SA_grm.dtype, device=SA_grm.device)
            eyeB = torch.eye(SB_grm.shape[0], dtype=SB_grm.dtype, device=SB_grm.device)
            SA_inv_eigh = _spd_inv_half(SA_grm, eps=self.delta, method="eigh")
            SB_inv_eigh = _spd_inv_half(SB_grm, eps=self.delta, method="eigh")
            SA_inv_h = _spd_inv_half(
                SA_grm, eps=self.delta, method="higham",
                higham_iters=self.higham_iters)
            SB_inv_h = _spd_inv_half(
                SB_grm, eps=self.delta, method="higham",
                higham_iters=self.higham_iters)
            rec["higham_SA_rel_err_F"] = float(
                (SA_inv_h - SA_inv_eigh).norm() / (SA_inv_eigh.norm() + 1e-30))
            rec["higham_SB_rel_err_F"] = float(
                (SB_inv_h - SB_inv_eigh).norm() / (SB_inv_eigh.norm() + 1e-30))
            SA_resid = SA_inv_h @ (SA_grm + self.delta * eyeA) @ SA_inv_h - eyeA
            SB_resid = SB_inv_h @ (SB_grm + self.delta * eyeB) @ SB_inv_h - eyeB
            rec["higham_SA_residual_F"] = float(SA_resid.norm())
            rec["higham_SB_residual_F"] = float(SB_resid.norm())
          except Exception:
            for k in ("higham_SA_rel_err_F", "higham_SB_rel_err_F",
                      "higham_SA_residual_F", "higham_SB_residual_F"):
                rec[k] = float("nan")

        # Power-iter accuracy probe — methodology lesson from
        # 2026-05-11 (~/.claude/CLAUDE.md "Suspect the probe before
        # the theorem"): any iterative-numerical-method default in
        # an optimizer hot path should ship with a direct-accuracy
        # probe option that compares against an exact reference.
        # Logs cold-start power-iter σ_max estimates at n_iters ∈
        # {3, 8} for (A, B, geo_A, geo_B) as ratios to the exact
        # eigh σ_max already computed by the chord-tight rule.
        # ratio < 1 ⇒ power-iter under-estimates (the failure mode
        # we cared about); fires every probe step. Cost: 8 small
        # _sigma_max_power_iter calls per pair per probe step.
        # HEAVY — gated on log_heavy_diagnostics. 8 power-iter calls
        # per LoRA pair per probe step → ~20s/probe step at r=64.
        if self.log_heavy_diagnostics and self.magnitude_rule in (
                "spectral_chord", "spectral_chord_tight",
                "spectral_chord_direction"):
            try:
                for name, mat, sigma_eigh in [
                    ("A", A_f, sigma_A_t),
                    ("B", B_f, sigma_B_t),
                    ("geoA", geo_A.float(), op_geoA - 1e-30),
                    ("geoB", geo_B.float(), op_geoB - 1e-30),
                ]:
                    ref = float(sigma_eigh) + 1e-30
                    sig3, _ = _sigma_max_power_iter(mat, n_iters=3)
                    sig8, _ = _sigma_max_power_iter(mat, n_iters=8)
                    rec[f"powiter_ratio_{name}_n3"] = float(sig3) / ref
                    rec[f"powiter_ratio_{name}_n8"] = float(sig8) / ref
            except Exception:
                for name in ("A", "B", "geoA", "geoB"):
                    rec[f"powiter_ratio_{name}_n3"] = float("nan")
                    rec[f"powiter_ratio_{name}_n8"] = float("nan")


    @torch.no_grad()
    def _emit_heavy_chord_slack_diag(self, rec, *, A_f, B_f, dA, dB, lr_f):
        """Direct-SVD cross-check for chord_slack.

        Gated on log_heavy_diagnostics. Only meaningful under
        spectral_chord_tight / spectral_chord_direction (caller enforces).
        Mutates ``rec`` by adding ``chord_slack_svd_direct`` and, when the
        cheap power-iteration estimate is present, ``chord_slack_svd_relerr``.
        """
        # Probe A — chord slack u_chord = ‖B dA + dB A + dB dA‖_2 / lr.
        # ΔW = (B+dB)(A+dA) − BA. Direct SVD on the materialized
        # chord matrix (m × n). For non-lm_head pairs m,n ≤ 4096 so
        # this is ~10ms.
        #
        # Earlier attempts at a 2r×2r shortcut were both wrong:
        # (1) `eigvals` on the non-symmetric (R R^T)(L^T L) leaked
        #     complex parts into the real-eigenvalue max.
        # (2) chol(L^T L) + eigvalsh(L_chol^T · R R^T · L_chol) is
        #     mathematically equivalent in exact arithmetic, but
        #     L = [B+dB, B] makes L^T L rank-deficient by
        #     construction (overlapping column spans as dB → 0); the
        #     damping that keeps Cholesky safe also drifts the
        #     eigenvalues upward as ‖B‖_F grows, systematically
        #     over-estimating σ_max. Confirmed against direct SVD
        #     at steps 20-100 of `v1_debug_r64_400_v3` (commit
        #     ec95622): chol+eigvalsh crossed 1 by step 80 while
        #     direct-SVD stayed at 0.94. See docs/notes/polar_product
        #     /chord_slack_probe_resolution_2026_05_11.md.
        #
        # lm_head pairs (B.shape[0] ~100k) skip the probe — chord
        # matrix materialization is too expensive there.
        # HEAVY — gated on log_heavy_diagnostics. SVD on m×n
        # materialized chord matrix per LoRA pair → ~60s/probe step.
        if self.log_heavy_diagnostics:
            try:
                dA_f = dA.float()
                dB_f = dB.float()
                if B_f.shape[0] <= 4096:
                    with torch.no_grad():
                        chord_direct = (B_f + dB_f) @ (A_f + dA_f) - B_f @ A_f
                        sigma_chord = float(
                            torch.linalg.svdvals(chord_direct).max())
                else:
                    sigma_chord = float("nan")
            except Exception:
                sigma_chord = float("nan")
            slack_direct = sigma_chord / max(lr_f, 1e-30)
            rec["chord_slack_svd_direct"] = slack_direct
            slack_power = rec.get("chord_slack")
            if slack_power is not None and slack_power == slack_power:
                rec["chord_slack_svd_relerr"] = (
                    abs(slack_direct - slack_power) / max(abs(slack_direct), 1e-30)
                )


class AdamSOAPPolarProductLoRA(AdamPolarProductLoRA):
    # Override `_adam_direction`; the batched path inlines per-coord Adam
    # and would silently bypass SOAP's eigenbasis rotation. Force per-pair.
    _BATCHED_PATH_SUPPORTED = False

    """SOAP-style preconditioning of (u_A, u_B) before the polar pipeline.

    Motivated by docs/notes/polar_product/closeout_2026_05_02.md §3 candidate 1:
    at r=16, full per-coord Adam on raw G beats no-Adam by +0.04 and matrix-Adam
    sits at +0.02, so well-conditioned polar inputs are doing real work. SOAP
    runs Adam in a data-derived eigenbasis (rather than the coordinate basis),
    which captures correlated-direction structure per-coord Adam misses.

    For LoRA factor gradients gA: (r, d_in), gB: (d_out, r) only the r-side is
    small enough to admit a cheap r×r preconditioner — so we maintain
        L_A: (r,r) ≈ EMA[gA gA^T]   (left covariance of A-grad)
        R_B: (r,r) ≈ EMA[gB^T gB]   (right covariance of B-grad)
    and refresh eigenbases Q_A, Q_B every soap_refresh_every steps. Per step:
        gA_rot = Q_A^T @ gA;     gB_rot = gB @ Q_B
        run per-coord Adam on (gA_rot, gB_rot)  → (û_A_rot, û_B_rot)
        u_A = Q_A @ û_A_rot;     u_B = û_B_rot @ Q_B^T
    The downstream polar pipeline (Newton-Schulz with S^{-1/2} preconditioners
    on the Gram side, RMS-align, Picard if enabled, diagnostics) is unchanged.

    Until the first refresh, Q_A = Q_B = I and this reduces exactly to
    AdamPolarProductLoRA. The L_A/R_B EMAs use no bias correction (Muon-canonical
    convention; SOAP paper consistent). Adam on the rotated grads keeps standard
    bias correction on m, v.

    Implementation notes (v2, faithful to Vyas et al. arXiv:2409.11321 Alg 3):
      * Momentum M is stored in the COORDINATE basis (line 3 of Alg 3) and
        rotated into the current eigenbasis EACH STEP for the Adam computation
        (line 4). The variance V is stored in the rotated basis (line 7); its
        bounded staleness across refreshes is the standard SOAP tradeoff.
      * Eigenvectors are refreshed via one step of power iteration + QR seeded
        with the previous Q (Algorithm 4: ``Q_new = qr(L @ Q_old).Q``). This
        is cheaper than full eigh and, more importantly, makes Q evolve
        smoothly across refreshes — full eigh has arbitrary sign/permutation
        per eigenvector and would discontinuously flip Q between adjacent
        refreshes (especially harmful at soap_refresh_every=1).
    """

    def __init__(self, model, *, soap_beta=0.95, soap_refresh_every=1, **kwargs):
        super().__init__(model, **kwargs)
        if soap_refresh_every < 1:
            raise ValueError("soap_refresh_every must be >= 1")
        if not (0.0 <= soap_beta < 1.0):
            raise ValueError("soap_beta must be in [0, 1)")
        self.soap_beta = float(soap_beta)
        self.soap_refresh_every = int(soap_refresh_every)
        for i, (A, B) in enumerate(self.pairs):
            r = A.shape[0]
            assert B.shape[1] == r, "LoRA factor convention: A is (r, d_in), B is (d_out, r)"
            dev = A.device
            eye = torch.eye(r, dtype=torch.float32, device=dev)
            st = self.pair_state[i]
            st['L_A'] = torch.zeros((r, r), dtype=torch.float32, device=dev)
            st['R_B'] = torch.zeros((r, r), dtype=torch.float32, device=dev)
            # Q_A, Q_B initialize to identity so the first soap_refresh_every-1
            # steps are exactly equivalent to AdamPolarProductLoRA.
            st['Q_A'] = eye.clone()
            st['Q_B'] = eye.clone()

    def _adam_direction(self, state, gA, gB):
        # Use the PRIOR eigenbasis to project this step's gradient (paper Alg 3
        # line 2: G_t' = Q_L^T G_t Q_R, where Q is the basis from step t-1).
        Q_A = state['Q_A']
        Q_B = state['Q_B']

        # Momentum in COORD basis (paper Alg 3 line 3); rotated into the prior
        # eigenbasis EACH STEP for the Adam computation (line 4). Keeping M in
        # coord basis is what makes a basis change cheap — only V picks up the
        # bounded staleness, not M.
        state['m_A'].mul_(self.beta1).add_(gA, alpha=1.0 - self.beta1)
        state['m_B'].mul_(self.beta1).add_(gB, alpha=1.0 - self.beta1)
        m_A_rot = Q_A.T @ state['m_A']
        m_B_rot = state['m_B'] @ Q_B

        # Variance in ROTATED basis (paper Alg 3 line 7).
        gA_rot = Q_A.T @ gA
        gB_rot = gB @ Q_B
        state['v_A'].mul_(self.beta2).addcmul_(gA_rot, gA_rot, value=1.0 - self.beta2)
        state['v_B'].mul_(self.beta2).addcmul_(gB_rot, gB_rot, value=1.0 - self.beta2)

        bc1 = 1.0 - self.beta1 ** state['step']
        bc2 = 1.0 - self.beta2 ** state['step']
        uA_rot = (m_A_rot / bc1) / ((state['v_A'] / bc2).sqrt() + self.eps)
        uB_rot = (m_B_rot / bc1) / ((state['v_B'] / bc2).sqrt() + self.eps)

        # Rotate back into the coordinate frame the polar pipeline expects.
        u_A = Q_A @ uA_rot
        u_B = uB_rot @ Q_B.T

        # AFTER computing the update, advance the preconditioner state for
        # step t+1 (paper Alg 3 lines 13-17).
        beta_p = self.soap_beta
        state['L_A'].mul_(beta_p).add_(gA @ gA.T, alpha=1.0 - beta_p)
        state['R_B'].mul_(beta_p).add_(gB.T @ gB, alpha=1.0 - beta_p)

        # Refresh eigenbasis via Algorithm 4 (power iteration + QR seeded with
        # prior Q). Before the QR step, sort prior Q's columns by descending
        # estimated eigenvalue and permute V's rotated axis accordingly so V's
        # per-slot index continues to track Q's column index across refreshes.
        # Matches official SOAP (https://github.com/nikhilvyas/SOAP) function
        # ``get_orthogonal_matrix_QR``: QR seeding alone makes Q evolve smoothly
        # but eigenvalue rank can swap between refreshes, and without this
        # permutation V's slots silently de-align from Q's columns.
        if state['step'] % self.soap_refresh_every == 0:
            try:
                est_eig_A = torch.diag(state['Q_A'].T @ state['L_A'] @ state['Q_A'])
                sort_A = torch.argsort(est_eig_A, descending=True)
                state['Q_A'] = state['Q_A'][:, sort_A].contiguous()
                state['v_A'] = state['v_A'].index_select(0, sort_A).contiguous()
                Q_A_new, _ = torch.linalg.qr(state['L_A'] @ state['Q_A'])
                state['Q_A'] = Q_A_new

                est_eig_B = torch.diag(state['Q_B'].T @ state['R_B'] @ state['Q_B'])
                sort_B = torch.argsort(est_eig_B, descending=True)
                state['Q_B'] = state['Q_B'][:, sort_B].contiguous()
                state['v_B'] = state['v_B'].index_select(1, sort_B).contiguous()
                Q_B_new, _ = torch.linalg.qr(state['R_B'] @ state['Q_B'])
                state['Q_B'] = Q_B_new
            except torch._C._LinAlgError:
                # Degenerate covariance (zero grad streak) — keep prior basis.
                pass

        # Per-pair SOAP spectrum probe — answers "is L_A actually isotropic?"
        # Computed at the diagnostics cadence (cheap: r×r eigh, r=16).
        if self.log_basic_diagnostics and state['step'] % self.diagnostics_every == 0:
            with torch.no_grad():
                try:
                    eA = torch.linalg.eigvalsh(state['L_A']).clamp_min(0.0)
                    eB = torch.linalg.eigvalsh(state['R_B']).clamp_min(0.0)
                    state['_soap_spectrum'] = {
                        'L_A_cond': float(eA[-1] / (eA[0] + 1e-30)),
                        'L_A_top_frac': float(eA[-1] / (eA.sum() + 1e-30)),
                        'L_A_pr': float(eA.sum().pow(2) / (eA.pow(2).sum() + 1e-30)),
                        'R_B_cond': float(eB[-1] / (eB[0] + 1e-30)),
                        'R_B_top_frac': float(eB[-1] / (eB.sum() + 1e-30)),
                        'R_B_pr': float(eB.sum().pow(2) / (eB.pow(2).sum() + 1e-30)),
                    }
                except Exception:
                    state['_soap_spectrum'] = None
        return u_A, u_B

    @torch.no_grad()
    def step(self, closure=None):
        out = super().step(closure)
        if self.log_basic_diagnostics:
            step_count = self.pair_state[0]['step']
            if step_count % self.diagnostics_every == 0:
                recs = [
                    s['_soap_spectrum'] for s in self.pair_state.values()
                    if s.get('_soap_spectrum')
                ]
                if recs:
                    payload = {
                        'event': 'optim_soap_step',
                        'step': int(step_count),
                        'n_pairs': len(recs),
                    }
                    for k in recs[0].keys():
                        vals = [r[k] for r in recs if r[k] == r[k]]
                        if vals:
                            payload[k + '_median'] = statistics.median(vals)
                            payload[k + '_min'] = min(vals)
                            payload[k + '_max'] = max(vals)
                    if _is_main_process():
                        print(json.dumps(payload, sort_keys=True), flush=True)
        return out


class AdaFactorPolarProductLoRA(AdamPolarProductLoRA):
    # Override `_adam_direction` (rank-1 Adafactor v); batched path inlines
    # standard Adam and would silently bypass it. Force per-pair.
    _BATCHED_PATH_SUPPORTED = False

    """Adafactor-style rank-1 v factorization fed into the polar pipeline.

    Designed as a probe for "how much preconditioning precision the polar
    pipeline actually needs." Identical to AdamPolarProductLoRA except the
    second-moment EMA v ∈ ℝ^{m×n} is replaced by its rank-1 outer-product
    approximation: row sums R ∈ ℝ^m and column sums C ∈ ℝ^n, with
    ``v_approx[i, j] = R[i] · C[j] / sum(R)`` (Shazeer & Stern 2018,
    arXiv:1804.04235 Algorithm 2). Momentum, bias correction, eps, and the
    full polar pipeline are unchanged. This isolates the diagonal-precision
    axis from every other design choice — SOAP, basis rotation, RMS-align,
    polar — so the comparison vs AdamPolarProductLoRA cleanly answers
    whether full per-coord ``v`` is load-bearing for our setup.

    Three-way reading with SOAP:
      * Adafactor ≈ Adam: per-coord ``v`` is overkill; preconditioning is
        saturated by even rank-1 estimates. SOAP/low-rank d-side dead.
      * Adafactor < Adam by ~SOAP gap: full v is real but rotation isn't.
        SOAP ≈ Adam means rotation specifically adds nothing.
      * Adafactor << Adam: per-coord v is load-bearing, SOAP fails for
        another reason (polar saturation specific to rotation, etc.).
    """

    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        # Replace v_A, v_B (full element-wise) with row/col sums.
        for i, (A, B) in enumerate(self.pairs):
            r, d_in = A.shape
            d_out, _ = B.shape
            dev = A.device
            st = self.pair_state[i]
            # v_A: (r, d_in) → R_A: (r,), C_A: (d_in,)
            st['R_A'] = torch.zeros(r, dtype=torch.float32, device=dev)
            st['C_A'] = torch.zeros(d_in, dtype=torch.float32, device=dev)
            # v_B: (d_out, r) → R_B_af: (d_out,), C_B_af: (r,)
            st['R_B_af'] = torch.zeros(d_out, dtype=torch.float32, device=dev)
            st['C_B_af'] = torch.zeros(r, dtype=torch.float32, device=dev)
            # The parent's v_A, v_B slots are unused in this variant; we leave
            # them allocated to keep state shape compatible with diagnostics.

    def _adam_direction(self, state, gA, gB):
        # Adam-style momentum (unchanged from parent).
        state['m_A'].mul_(self.beta1).add_(gA, alpha=1.0 - self.beta1)
        state['m_B'].mul_(self.beta1).add_(gB, alpha=1.0 - self.beta1)

        # Rank-1 second-moment factorization.
        gA_sq = gA * gA
        gB_sq = gB * gB
        state['R_A'].mul_(self.beta2).add_(gA_sq.sum(dim=1), alpha=1.0 - self.beta2)
        state['C_A'].mul_(self.beta2).add_(gA_sq.sum(dim=0), alpha=1.0 - self.beta2)
        state['R_B_af'].mul_(self.beta2).add_(gB_sq.sum(dim=1), alpha=1.0 - self.beta2)
        state['C_B_af'].mul_(self.beta2).add_(gB_sq.sum(dim=0), alpha=1.0 - self.beta2)

        bc1 = 1.0 - self.beta1 ** state['step']
        bc2 = 1.0 - self.beta2 ** state['step']

        # Adafactor reconstruction: v_approx[i, j] = R[i] · C[j] / sum(R).
        # Note sum(R) == sum(C) in expectation (both sum the same gradient²).
        sumR_A = state['R_A'].sum().clamp_min(1e-30)
        v_A_approx = state['R_A'].unsqueeze(1) * state['C_A'].unsqueeze(0) / sumR_A
        sumR_B = state['R_B_af'].sum().clamp_min(1e-30)
        v_B_approx = state['R_B_af'].unsqueeze(1) * state['C_B_af'].unsqueeze(0) / sumR_B

        u_A = (state['m_A'] / bc1) / ((v_A_approx / bc2).sqrt() + self.eps)
        u_B = (state['m_B'] / bc1) / ((v_B_approx / bc2).sqrt() + self.eps)

        # Stable-rank-of-g² probe: predicts whether the rank-1 approximation
        # is exact (stable_rank=1 ⇔ g² is rank-1 ⇔ Adafactor = Adam) or lossy
        # (stable_rank ≫ 1 ⇔ rank-1 throws away real info). Cheap: 2 power-
        # iter steps for top singular value, no full SVD.
        if self.log_basic_diagnostics and state['step'] % self.diagnostics_every == 0:
            with torch.no_grad():
                def _stable_rank(M_sq):
                    fro_sq = (M_sq * M_sq).sum()
                    m, n = M_sq.shape
                    v = torch.randn(n, device=M_sq.device, dtype=M_sq.dtype)
                    for _ in range(2):
                        v = M_sq.T @ (M_sq @ v)
                        v = v / v.norm().clamp_min(1e-30)
                    top_sq = (M_sq @ v).pow(2).sum()
                    return float(fro_sq / top_sq.clamp_min(1e-30))
                try:
                    state['_adafactor_diag'] = {
                        'stable_rank_gA_sq': _stable_rank(gA_sq),
                        'stable_rank_gB_sq': _stable_rank(gB_sq),
                        'gA_sq_min_fullrank': float(min(gA_sq.shape)),
                        'gB_sq_min_fullrank': float(min(gB_sq.shape)),
                    }
                except Exception:
                    state['_adafactor_diag'] = None
        return u_A, u_B

    @torch.no_grad()
    def step(self, closure=None):
        out = AdamPolarProductLoRA.step(self, closure)
        if self.log_basic_diagnostics:
            step_count = self.pair_state[0]['step']
            if step_count % self.diagnostics_every == 0:
                recs = [
                    s['_adafactor_diag'] for s in self.pair_state.values()
                    if s.get('_adafactor_diag')
                ]
                if recs:
                    payload = {
                        'event': 'optim_adafactor_step',
                        'step': int(step_count),
                        'n_pairs': len(recs),
                    }
                    for k in recs[0].keys():
                        vals = [r[k] for r in recs if r[k] == r[k]]
                        if vals:
                            payload[k + '_median'] = statistics.median(vals)
                            payload[k + '_min'] = min(vals)
                            payload[k + '_max'] = max(vals)
                    if _is_main_process():
                        print(json.dumps(payload, sort_keys=True), flush=True)
        return out


class SignMomentumPolarProductLoRA(AdamPolarProductLoRA):
    """sign(m) fed into polar pipeline. No v tracking at all.

    Cleanest test of "do we need v?" without the m/|g| magnitude instability
    that breaks naive instant-Adam (β₂=0). sign(m) has unit-magnitude entries
    by construction, so the polar pipeline's RMS-align downstream sees a
    well-behaved input regardless of gradient magnitudes.

    Connection to effective-rank lifting: sign(m) is FULL RANK generically
    (every entry is ±1), while Adam's m/√v has effective rank ≈ 1/(1−β₁) ≈
    10 due to LoRA's per-example rank-1 gradient structure. So sign(m)
    feeds polar a higher-rank input. Polar then orthogonalizes more
    directions — IF those directions carry signal, this helps; if they're
    noise, it hurts.

    Inspired by LION (Chen et al. 2023, arXiv:2302.06675), which uses
    sign(m) for the parameter update directly.
    """

    def _adam_direction(self, state, gA, gB):
        # Momentum EMA (β₁) — same as parent.
        state['m_A'].mul_(self.beta1).add_(gA, alpha=1.0 - self.beta1)
        state['m_B'].mul_(self.beta1).add_(gB, alpha=1.0 - self.beta1)
        # No v EMA, no bias correction (sign is invariant to positive scaling).
        # state['v_A'], state['v_B'] are allocated by the parent constructor
        # but unused here — kept for state-shape compatibility with the
        # parent's diagnostic block that reads v.
        u_A = state['m_A'].sign()
        u_B = state['m_B'].sign()
        return u_A, u_B


# Opt-in: compile the chord-tight-clean polar pipeline as a single graph
# when LORA_COMPILE_KERNELS=1. The method is mostly numeric (whiten →
# pre-rescale → Picard loop → polar → unwhiten → σ_max → scale) and
# compiles fullgraph-clean (verified by
# `tests/test_chord_tight_clean.py::test_no_graph_breaks_under_compile`).
# fullgraph=False is kept here as a safety net for future edits that
# might introduce a Python-only construct; the test will fail-fast if
# that happens so the comment isn't load-bearing.
#
# LORA_COMPILE_KERNELS=2 selects `mode='reduce-overhead'` which captures
# the compiled function as a CUDA graph (1 launch per call vs N).
# Requires fullgraph=True; the body satisfies that, but external state
# mutations (warm-start dict writes, `gs[...]` updates) may force
# extra recompiles. Bench script: `scripts/bench/bench_compile_modes.sh`.
_compile_setting = os.environ.get("LORA_COMPILE_KERNELS", "0")
if _compile_setting == "1":
    AdamPolarProductLoRA._chord_tight_clean_polar_pipeline = torch.compile(
        AdamPolarProductLoRA._chord_tight_clean_polar_pipeline,
        dynamic=False, fullgraph=False,
    )
elif _compile_setting == "2":
    AdamPolarProductLoRA._chord_tight_clean_polar_pipeline = torch.compile(
        AdamPolarProductLoRA._chord_tight_clean_polar_pipeline,
        dynamic=False, fullgraph=True, mode="reduce-overhead",
    )


class AdamPolarProductLoRAGauge(Optimizer):
    """Per-block polar + Sylvester min-Frob gauge lift, no postscale.

    The ``adam-polar-product-lora`` baseline produces an update pair that does
    not satisfy the min-Frobenius gauge ``B^T ΔB = ΔA A^T`` because each factor
    is independently RMS-aligned to its own Adam-direction Frobenius norm. The
    proposal in ``docs/notes/polar_product/proposal.md`` adds a Sylvester lift
    to project onto the gauge surface, then applies separate per-factor RMS
    scalars — which destroys the gauge it just enforced.

    This optimizer takes the clean stance (option 1 in the plan): enforce the
    gauge via the lift, apply NO postscale. Magnitude is whatever the lift
    produces times ``lr``. Tests whether the gauge alone — with no magnitude
    band-aid — does useful work under the polar operator, before any
    consideration of the variationally-correct clip operator (which is gated
    on the unresolved ``τ``-rule blocker, Q2 of the proposal).

    Per pair (A ∈ R^{r×n}, B ∈ R^{m×r}) per step:
      1. Adam EMA on raw factor gradients → (u_A, u_B).
      2. Thin QR: B = Q_B R_B, A^T = Q_A R_AT (so A = R_AT^T Q_A^T;
         define R_A := R_AT^T so A = R_A Q_A^T per proposal §0.3).
      3. Whitening: ũ_A = R_B^{-T} u_A, ũ_B = u_B R_AT^{-1} = u_B R_A^{-T}.
      4. Per-block polar via Newton–Schulz: P_A = polar(ũ_A) ∈ R^{r×n},
         P_B = polar(ũ_B) ∈ R^{m×r}.
      5. Joint tangent target J_target = -lr · (Q_B P_A + P_B Q_A^T).
         This sits in col(B) + row(A) by construction.
      6. Min-Frob lift via Sylvester (theory.md §"Sylvester gauge lift"):
            S_B K + K S_A = B^T J_target A^T,    K ∈ R^{r×r}
            ΔA = S_B^{-1} (B^T J_target − K A)
            ΔB = (J_target A^T − B K) S_A^{-1}
         With S_A = A A^T + δ I, S_B = B^T B + δ I.
         The lift solves min ‖ΔA‖_F² + ‖ΔB‖_F² s.t. B ΔA + ΔB A = J_target,
         which automatically gives B^T ΔB = ΔA A^T = K (KKT condition).
      7. Apply ΔA, ΔB. No RMS-align; no separate per-factor scalar.

    PEFT init B=0 fallback. At step 1, B is exactly zero and the QR + lift
    is ill-conditioned (Q_B undefined; ΔA = 0 forced by the gauge since J
    can only depend on B-induced contributions). Match the existing
    AdamPolarProductLoRA fallback: at step 1 (or whenever ‖B‖_F is below a
    tiny threshold), do a per-block whitened polar without the lift, with
    SB_half_inv = δ^{-1/2} I — equivalent to a plain Adam-direction Muon
    step on each factor independently. From step 2 onward the full lift
    runs unchanged.
    """

    def __init__(self, model, lr=2e-4, betas=(0.9, 0.999), delta=1e-6,
                 eps=1e-8, ns_steps=5, adapter_name=None,
                 lora_plus_multiplier=1.0,
                 picard_iters=1,
                 precond_method="higham", higham_iters=10,  # polar-product family default (was eigh; train.py forced higham — now explicit)
                 precond_delta_relative=False,
                 log_basic_diagnostics=False, log_heavy_diagnostics=False, diagnostics_every=20):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.eps = eps
        self.beta1, self.beta2 = betas
        self.ns_steps = ns_steps
        self.lora_plus_multiplier = lora_plus_multiplier
        self.picard_iters = int(picard_iters)
        if self.picard_iters < 1:
            raise ValueError("picard_iters must be >= 1")
        self.precond_method = precond_method
        self.higham_iters = int(higham_iters)
        self.precond_delta_relative = bool(precond_delta_relative)
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every

        self.pair_state = {}
        for i, (A, B) in enumerate(pairs):
            self.pair_state[i] = {
                'm_A': torch.zeros_like(A, dtype=torch.float32),
                'v_A': torch.zeros_like(A, dtype=torch.float32),
                'm_B': torch.zeros_like(B, dtype=torch.float32),
                'v_B': torch.zeros_like(B, dtype=torch.float32),
                'step': 0,
            }

    def effective_config(self) -> dict:
        """Gauge variant uses Newton-Schulz unconditionally — no polar_method
        or polar_sigma_power knobs to short-circuit."""
        return {
            "effective_picard_iters": int(self.picard_iters),
            "effective_inner_polar": "ns",
        }

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        diag_records = [] if self.log_basic_diagnostics else None

        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for AdamPolarProductLoRAGauge update.")
            state = self.pair_state[i]
            state['step'] += 1

            gA = A.grad.float()
            gB = B.grad.float()

            state['m_A'].mul_(self.beta1).add_(gA, alpha=1.0 - self.beta1)
            state['m_B'].mul_(self.beta1).add_(gB, alpha=1.0 - self.beta1)
            state['v_A'].mul_(self.beta2).addcmul_(gA, gA, value=1.0 - self.beta2)
            state['v_B'].mul_(self.beta2).addcmul_(gB, gB, value=1.0 - self.beta2)

            bc1 = 1.0 - self.beta1 ** state['step']
            bc2 = 1.0 - self.beta2 ** state['step']
            u_A = (state['m_A'] / bc1) / ((state['v_A'] / bc2).sqrt() + self.eps)
            u_B = (state['m_B'] / bc1) / ((state['v_B'] / bc2).sqrt() + self.eps)

            A_f = A.float()
            B_f = B.float()
            r = A_f.shape[0]

            b_norm = float(B_f.norm())
            use_fallback = b_norm < 1e-8

            if use_fallback:
                # Per-block whitened polar without lift (matches the
                # adam-polar-product-lora step-1 path; at B=0 only ΔB carries
                # signal, but we update both for symmetry — A's update is
                # tiny and goes through the well-conditioned S_A^{-1/2}).
                S_A = spdify(A_f @ A_f.T, self.delta)
                SA_half_inv = _spd_inv_half(S_A, eps=self.delta,
                                            method=self.precond_method,
                                            higham_iters=self.higham_iters,
                                            eps_relative=self.precond_delta_relative)
                if b_norm < 1e-8:
                    SB_half_inv = (self.delta ** -0.5) * torch.eye(
                        r, dtype=torch.float32, device=A_f.device,
                    )
                else:
                    S_B = spdify(B_f.T @ B_f, self.delta)
                    SB_half_inv = _spd_inv_half(S_B, eps=self.delta,
                                                method=self.precond_method,
                                                higham_iters=self.higham_iters,
                                                eps_relative=self.precond_delta_relative)
                X_B = u_B @ SA_half_inv
                P_B = _newton_schulz(X_B, nsteps=self.ns_steps)
                geo_B = P_B @ SA_half_inv
                X_A = SB_half_inv @ u_A
                P_A = _newton_schulz(X_A, nsteps=self.ns_steps)
                geo_A = SB_half_inv @ P_A
                dA = -lr * geo_A
                dB = -self.lora_plus_multiplier * lr * geo_B
            else:
                # Thin QR. torch.linalg.qr(M, mode='reduced') returns Q (cols
                # orthonormal) and R upper-triangular with M = QR.
                Q_B, R_B = torch.linalg.qr(B_f, mode='reduced')   # (m,r), (r,r)
                Q_A, R_AT = torch.linalg.qr(A_f.T, mode='reduced')  # (n,r), (r,r)
                # A^T = Q_A R_AT, so A = R_AT^T Q_A^T = R_A Q_A^T with R_A = R_AT^T.

                S_B = spdify(B_f.T @ B_f, self.delta)              # (r,r)
                S_A = spdify(A_f @ A_f.T, self.delta)              # (r,r)

                # Picard inner iteration. At iter 0 use raw u; at iter k≥1
                # add cross-coupling correction to u via the standard
                # AdamPolarProductLoRA-coupled pattern:
                #   u_A_eff = u_A + (B^T · ΔB_prev · A) / lr
                #   u_B_eff = u_B + (B  · ΔA_prev · A^T) / lr
                # This is algebraically equivalent to the proposal §0.3
                # T_A formulation (X_unc = T_A − lr·R_B^{-T}·u_A) but
                # leaves polar's "wipe magnitude, restore via -lr factor"
                # convention intact at each iter.
                dA = torch.zeros_like(A_f)
                dB = torch.zeros_like(B_f)
                for k in range(self.picard_iters):
                    if k == 0:
                        u_A_eff = u_A
                        u_B_eff = u_B
                    else:
                        u_A_eff = u_A + (B_f.T @ dB @ A_f) / lr
                        u_B_eff = u_B + (B_f @ dA @ A_f.T) / lr

                    # Whitening via triangular solves.
                    u_A_white = torch.linalg.solve_triangular(R_B.T, u_A_eff, upper=False)
                    u_B_white = torch.linalg.solve_triangular(R_AT.T, u_B_eff.T, upper=False).T

                    # Per-block polar (NS); unit singular values; sign comes
                    # from the -lr factor in J_target below.
                    P_A = _newton_schulz(u_A_white, nsteps=self.ns_steps)  # (r,n)
                    P_B = _newton_schulz(u_B_white, nsteps=self.ns_steps)  # (m,r)

                    # Min-Frob lift on J_target = -lr (Q_B P_A + P_B Q_A^T).
                    core_11 = P_A @ Q_A + Q_B.T @ P_B                # (r,r)
                    RHS_K = -lr * (R_B.T @ core_11 @ R_AT)           # (r,r)
                    K = solve_sylvester(S_B, S_A, RHS_K)             # (r,r)

                    BTJ = -lr * (R_B.T @ (P_A + Q_B.T @ P_B @ Q_A.T))  # (r,n)
                    rhs_dA = BTJ - K @ A_f                              # (r,n)
                    dA = solve_spd(S_B, rhs_dA)                         # (r,n)

                    JAT = -lr * (Q_B @ P_A @ Q_A @ R_AT + P_B @ R_AT)  # (m,r)
                    rhs_dB = JAT - B_f @ K                              # (m,r)
                    dB = solve_spd(S_A, rhs_dB.T).T                     # (m,r)

                # LoRA+ multiplier on ΔB only (post-picard).
                dB = self.lora_plus_multiplier * dB

            if self.log_basic_diagnostics:
                step_count_local = state['step']
                if step_count_local % self.diagnostics_every == 0:
                    rec = {
                        "norm_dA": float(dA.detach().norm()),
                        "norm_dB": float(dB.detach().norm()),
                        "norm_A": float(A_f.norm()),
                        "norm_B": float(B_f.norm()),
                        "fallback": int(use_fallback),
                    }
                    # Gauge-deviation invariant: should be ≈ 0 in the lift path,
                    # nonzero in the fallback path.
                    BTdB = B_f.T @ dB.float()
                    dAAT = dA.float() @ A_f.T
                    gauge_resid = float((BTdB - dAAT).norm())
                    gauge_denom = float(dAAT.norm()) + 1e-30
                    rec["gauge_residual_abs"] = gauge_resid
                    rec["gauge_residual_rel"] = gauge_resid / gauge_denom

                    # B-spectrum trajectory diagnostic (stable rank, condition).
                    # Mirrors the diag in baseline AdamPolarProductLoRA so we
                    # can compare longitudinal B-evolution across variants.
                    try:
                        eigB = torch.linalg.eigvalsh(B_f.T @ B_f).clamp_min(0.0)
                        smax_B = float(eigB.max())
                        rec["stable_rank_B"] = float(eigB.sum() / (smax_B + 1e-30))
                        rec["nrank_B_1e2"] = int((eigB > 1e-2 * smax_B).sum())
                        # Frob norm of K (the gauge variable from the lift).
                        # Under min-Frob KKT: K = B^T dB = dA A^T. Predicted
                        # to be small when the gauge constraint absorbs the
                        # cross-coupling input.
                        rec["K_frob"] = float(BTdB.norm())
                    except torch._C._LinAlgError:
                        rec["stable_rank_B"] = float("nan")
                        rec["nrank_B_1e2"] = -1
                        rec["K_frob"] = float("nan")

                    diag_records.append(rec)

            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()

        if self.log_basic_diagnostics and diag_records:
            step_count = self.pair_state[0]['step']
            if step_count % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count, diag_records)


def _clip_R_equal(X):
    """Clip the singular values of X at τ = ‖X‖_F / √r_act.

    R-equal τ rule (LEGACY — failed at startup; see _clip_adamw_capped).
    Inherits ‖X‖_F as the magnitude, which is unbounded at startup when
    R_B^{-T} blows up (B small). Kept for diagnostic comparison only.
    """
    Xf = X.float()
    U, S, Vh = torch.linalg.svd(Xf, full_matrices=False)
    r_act = S.numel()
    tau = float(S.pow(2).sum().sqrt()) / max(1.0, r_act ** 0.5)
    S_clipped = S.clamp_max(tau)
    return (U * S_clipped.unsqueeze(0)) @ Vh


def _clip_adamw_capped(X, M_cap):
    """Clip X's singular values so ‖clip(X)‖_F ≤ M_cap (R-AdamW-cap rule).

    If ‖X‖_F ≤ M_cap, return X unchanged (natural prox already under
    the AdamW magnitude budget). Otherwise water-fill τ so that
        Σ min(σ_i, τ)² = M_cap².
    M_cap = lr · ‖u_A‖_F (or ‖u_B‖_F) supplies the validated AdamW
    magnitude convention as a CAP; clip's role is spectrum reshape
    within that budget, not magnitude-from-spectrum-shape.

    Algorithm: for each k = 1 .. r, hypothesize that the top k singular
    values are clipped to a common τ_k = √((M² − Σ_{i>k} σ_i²) / k).
    The valid k is the smallest one for which τ_k ≤ σ_k (= the k-th
    largest singular value), at which point the result is consistent.
    """
    Xf = X.float()
    U, S, Vh = torch.linalg.svd(Xf, full_matrices=False)
    norm_sq = float(S.pow(2).sum().item())
    M2 = float(M_cap) ** 2
    if norm_sq <= M2 or M2 <= 0.0:
        return Xf
    S_sorted, _ = torch.sort(S, descending=True)
    n = S_sorted.numel()
    # cum_sq_below[k] = sum of σ_i² for i > k (1-indexed).
    cum_sq_top = torch.cumsum(S_sorted.pow(2), 0)
    total_sq = float(cum_sq_top[-1].item())
    tau = None
    for k in range(1, n + 1):
        sum_below = total_sq - float(cum_sq_top[k - 1].item())
        target_sq = (M2 - sum_below) / k
        if target_sq < 0.0:
            continue
        tau_k = target_sq ** 0.5
        sigma_k = float(S_sorted[k - 1].item())
        # τ_k must lie in (σ_{k+1}, σ_k] for the "exactly top k modes
        # clipped" decomposition to be self-consistent. Without the lower
        # bound check, S.clamp_max(τ_k) clips MORE modes than k accounts
        # for and the resulting Frob norm is below M_cap (over-clip bug).
        sigma_k_plus_1 = float(S_sorted[k].item()) if k < n else 0.0
        if sigma_k_plus_1 <= tau_k <= sigma_k:
            tau = tau_k
            break
    if tau is None:
        return Xf  # degenerate; should not happen if norm_sq > M²
    S_clipped = S.clamp_max(tau)
    return (U * S_clipped.unsqueeze(0)) @ Vh


class AdamPolarProductLoRAClipGauge(Optimizer):
    """Per-block singular-value CLIP + Sylvester min-Frob gauge lift.

    Variationally clean implementation of theory.md's adjacent formulation:
        min ⟨u_A,ΔA⟩ + ⟨u_B,ΔB⟩ + (1/(2η))‖J‖_F²
        s.t.  ‖B ΔA‖_op ≤ τ_A,  ‖ΔB A‖_op ≤ τ_B
    Clip is the EXACT proximal map of each per-block subproblem (Frobenius
    projection onto the spectral-norm ball), unlike polar (which is the
    op-norm-only direction maximizer with magnitude wiped). The gauge
    lift recovers (ΔA, ΔB) from per-block (X^star, Y^star) on the
    min-Frob surface B^T ΔB = ΔA A^T.

    τ rule: R-equal — τ_A = ‖X_unc,A‖_F / √r per pair per step (no swept
    hyperparameter, no external reference). Spectrum probe at r=16/r=64
    shows σ_max / τ_R-equal ≈ 1.8–3.7 across pairs (peaky enough that
    clip does real work, with r=64 noticeably peakier).

    Skeleton (per pair, per step):
      1. Adam EMA on raw factor gradients → (u_A, u_B).
      2. Thin QR: B = Q_B R_B, A^T = Q_A R_AT.
      3. Whitening: ũ_A = R_B^{-T} u_A, ũ_B = u_B R_AT^{-1}.
      4. Per-block clip with R-equal τ:
            P_A = clip(ũ_A; τ_A), τ_A = ‖ũ_A‖_F / √r
            P_B = clip(ũ_B; τ_B), τ_B = ‖ũ_B‖_F / √r
      5. J_target = -lr · (Q_B P_A + P_B Q_A^T)
      6. Min-Frob lift via solve_sylvester (same as gauge variant):
            S_B K + K S_A = B^T J_target A^T
            ΔA = S_B^{-1} (B^T J_target − K A)
            ΔB = (J_target A^T − B K) S_A^{-1}
      7. Apply ΔA, ΔB. NO RMS-align — clip's τ supplies magnitude
         internally through ‖X_unc‖_F.

    PEFT init B=0 fallback. Same as AdamPolarProductLoRAGauge: at step 1
    or B near zero, do per-block independent whitened polar (with
    SB_half_inv = δ^{-1/2} I), no lift. From step 2 onward, full clip+lift.
    """

    def __init__(self, model, lr=2e-4, betas=(0.9, 0.999), delta=1e-6,
                 eps=1e-8, ns_steps=5, adapter_name=None,
                 lora_plus_multiplier=1.0,
                 picard_iters=1,
                 precond_method="higham", higham_iters=10,  # polar-product family default (was eigh; train.py forced higham — now explicit)
                 precond_delta_relative=False,
                 log_basic_diagnostics=False, log_heavy_diagnostics=False, diagnostics_every=20):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.eps = eps
        self.beta1, self.beta2 = betas
        self.ns_steps = ns_steps  # only used in the B≈0 fallback
        self.lora_plus_multiplier = lora_plus_multiplier
        self.picard_iters = int(picard_iters)
        if self.picard_iters < 1:
            raise ValueError("picard_iters must be >= 1")
        self.precond_method = precond_method
        self.higham_iters = int(higham_iters)
        self.precond_delta_relative = bool(precond_delta_relative)
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every

        self.pair_state = {}
        for i, (A, B) in enumerate(pairs):
            self.pair_state[i] = {
                'm_A': torch.zeros_like(A, dtype=torch.float32),
                'v_A': torch.zeros_like(A, dtype=torch.float32),
                'm_B': torch.zeros_like(B, dtype=torch.float32),
                'v_B': torch.zeros_like(B, dtype=torch.float32),
                'step': 0,
            }

    def effective_config(self) -> dict:
        """ClipGauge variant uses Newton-Schulz polar unconditionally (the
        clip path is operator-level, not polar-method-level)."""
        return {
            "effective_picard_iters": int(self.picard_iters),
            "effective_inner_polar": "ns",
        }

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        diag_records = [] if self.log_basic_diagnostics else None

        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for AdamPolarProductLoRAClipGauge.")
            state = self.pair_state[i]
            state['step'] += 1

            gA = A.grad.float()
            gB = B.grad.float()

            state['m_A'].mul_(self.beta1).add_(gA, alpha=1.0 - self.beta1)
            state['m_B'].mul_(self.beta1).add_(gB, alpha=1.0 - self.beta1)
            state['v_A'].mul_(self.beta2).addcmul_(gA, gA, value=1.0 - self.beta2)
            state['v_B'].mul_(self.beta2).addcmul_(gB, gB, value=1.0 - self.beta2)

            bc1 = 1.0 - self.beta1 ** state['step']
            bc2 = 1.0 - self.beta2 ** state['step']
            u_A = (state['m_A'] / bc1) / ((state['v_A'] / bc2).sqrt() + self.eps)
            u_B = (state['m_B'] / bc1) / ((state['v_B'] / bc2).sqrt() + self.eps)

            A_f = A.float()
            B_f = B.float()
            r = A_f.shape[0]

            b_norm = float(B_f.norm())
            use_fallback = b_norm < 1e-8

            if use_fallback:
                # Per-block independent whitened polar — same as the
                # AdamPolarProductLoRAGauge fallback. Picard iteration
                # is skipped at fallback (cross-coupling target undefined
                # when B≈0).
                S_A = spdify(A_f @ A_f.T, self.delta)
                SA_half_inv = _spd_inv_half(S_A, eps=self.delta,
                                            method=self.precond_method,
                                            higham_iters=self.higham_iters,
                                            eps_relative=self.precond_delta_relative)
                if b_norm < 1e-8:
                    SB_half_inv = (self.delta ** -0.5) * torch.eye(
                        r, dtype=torch.float32, device=A_f.device,
                    )
                else:
                    S_B = spdify(B_f.T @ B_f, self.delta)
                    SB_half_inv = _spd_inv_half(S_B, eps=self.delta,
                                                method=self.precond_method,
                                                higham_iters=self.higham_iters,
                                                eps_relative=self.precond_delta_relative)
                X_B = u_B @ SA_half_inv
                P_B = _newton_schulz(X_B, nsteps=self.ns_steps)
                geo_B = P_B @ SA_half_inv
                X_A = SB_half_inv @ u_A
                P_A = _newton_schulz(X_A, nsteps=self.ns_steps)
                geo_A = SB_half_inv @ P_A
                dA = -lr * geo_A
                dB = -lr * geo_B
                tau_A_log = float("nan")
                tau_B_log = float("nan")
            else:
                Q_B, R_B = torch.linalg.qr(B_f, mode='reduced')   # (m,r), (r,r)
                Q_A, R_AT = torch.linalg.qr(A_f.T, mode='reduced')  # (n,r), (r,r)

                # Whitened linear cost (constant across picard iters).
                # ũ_A = R_B^{-T} u_A; ũ_B = u_B R_AT^{-1} = u_B R_A^{-T}.
                L0_A = torch.linalg.solve_triangular(R_B.T, u_A, upper=False)         # (r, n)
                L0_B = torch.linalg.solve_triangular(R_AT.T, u_B.T, upper=False).T    # (m, r)

                S_B = spdify(B_f.T @ B_f, self.delta)
                S_A = spdify(A_f @ A_f.T, self.delta)

                # Picard inner iteration on the per-block prox + lift.
                # iter 0: T_A = T_B = 0 (no cross-coupling target).
                # iter k ≥ 1: T_A = -Q_B^T · ΔB_prev · A; T_B = -B · ΔA_prev · Q_A.
                # X_unc has sign and magnitude (lr factor) baked in via -lr·L0.
                # clip is sign-equivariant (clip(-X) = -clip(X)), so X^star
                # also carries sign and magnitude — the lift's J_target uses
                # X^star directly with NO additional -lr factor (contrast with
                # the polar variant where polar wipes magnitude).
                dA = torch.zeros_like(A_f)
                dB = torch.zeros_like(B_f)
                for k in range(self.picard_iters):
                    if k == 0:
                        T_A = torch.zeros_like(L0_A)
                        T_B = torch.zeros_like(L0_B)
                    else:
                        T_A = -Q_B.T @ dB @ A_f          # (r, n)
                        T_B = -B_f @ dA @ Q_A             # (m, r)

                    X_unc = T_A - lr * L0_A               # (r, n) — sign + mag inside
                    Y_unc = T_B - lr * L0_B               # (m, r)

                    # R-polar-equivalent cap: M = lr · √r (matches polar's
                    # natural step magnitude in the QR-whitened basis).
                    # The earlier R-AdamW-cap (M = lr·‖u_A‖_F) was ~√d_in
                    # times bigger than polar's effective magnitude,
                    # producing apparently "blowing up" steps at high lr.
                    # With M = lr·√r, clip's magnitude matches polar's and
                    # the only difference is spectrum shape (clip preserves
                    # sub-bulk modes; polar flattens to 1).
                    sqrt_r = float(r) ** 0.5
                    M_A = lr * sqrt_r
                    M_B = lr * sqrt_r
                    P_A = _clip_adamw_capped(X_unc, M_A)  # (r, n)
                    P_B = _clip_adamw_capped(Y_unc, M_B)  # (m, r)

                    # Lift: J_target = Q_B P_A + P_B Q_A^T (no -lr; sign in P).
                    # core_11 = (1,1) block of J_target in (Q_B, Q_A) basis
                    #         = P_A Q_A + Q_B^T P_B
                    core_11 = P_A @ Q_A + Q_B.T @ P_B    # (r, r)
                    RHS_K = R_B.T @ core_11 @ R_AT        # (r, r)
                    K = solve_sylvester(S_B, S_A, RHS_K)  # (r, r)

                    # ΔA = S_B^{-1} (B^T J_target − K A);
                    # B^T J_target = R_B^T (P_A + Q_B^T P_B Q_A^T)
                    BTJ = R_B.T @ (P_A + Q_B.T @ P_B @ Q_A.T)  # (r, n)
                    rhs_dA = BTJ - K @ A_f                      # (r, n)
                    dA = solve_spd(S_B, rhs_dA)                 # (r, n)

                    # ΔB = (J_target A^T − B K) S_A^{-1};
                    # J_target A^T = Q_B P_A Q_A R_AT + P_B R_AT
                    JAT = Q_B @ P_A @ Q_A @ R_AT + P_B @ R_AT  # (m, r)
                    rhs_dB = JAT - B_f @ K                      # (m, r)
                    dB = solve_spd(S_A, rhs_dB.T).T             # (m, r)

                # LoRA+ multiplier on ΔB only (post-picard).
                dB = self.lora_plus_multiplier * dB

                # Log τ_A, τ_B from the LAST picard iter for diagnostics.
                with torch.no_grad():
                    sv_A = torch.linalg.svdvals(X_unc.float())
                    sv_B = torch.linalg.svdvals(Y_unc.float())
                    tau_A_log = float(sv_A.pow(2).sum().sqrt() / max(1.0, sv_A.numel() ** 0.5))
                    tau_B_log = float(sv_B.pow(2).sum().sqrt() / max(1.0, sv_B.numel() ** 0.5))

            if self.log_basic_diagnostics:
                if state['step'] % self.diagnostics_every == 0:
                    rec = {
                        "norm_dA": float(dA.detach().norm()),
                        "norm_dB": float(dB.detach().norm()),
                        "norm_A": float(A_f.norm()),
                        "norm_B": float(B_f.norm()),
                        "fallback": int(use_fallback),
                        "tau_A": tau_A_log,
                        "tau_B": tau_B_log,
                    }
                    BTdB = B_f.T @ dB.float()
                    dAAT = dA.float() @ A_f.T
                    gauge_resid = float((BTdB - dAAT).norm())
                    gauge_denom = float(dAAT.norm()) + 1e-30
                    rec["gauge_residual_abs"] = gauge_resid
                    rec["gauge_residual_rel"] = gauge_resid / gauge_denom

                    # B-spectrum trajectory diagnostic (stable rank, condition).
                    # Mirrors the diag in baseline AdamPolarProductLoRA so we
                    # can compare longitudinal B-evolution across variants.
                    try:
                        eigB = torch.linalg.eigvalsh(B_f.T @ B_f).clamp_min(0.0)
                        smax_B = float(eigB.max())
                        rec["stable_rank_B"] = float(eigB.sum() / (smax_B + 1e-30))
                        rec["nrank_B_1e2"] = int((eigB > 1e-2 * smax_B).sum())
                        # Frob norm of K (the gauge variable from the lift).
                        # Under min-Frob KKT: K = B^T dB = dA A^T. Predicted
                        # to be small when the gauge constraint absorbs the
                        # cross-coupling input.
                        rec["K_frob"] = float(BTdB.norm())
                    except torch._C._LinAlgError:
                        rec["stable_rank_B"] = float("nan")
                        rec["nrank_B_1e2"] = -1
                        rec["K_frob"] = float("nan")

                    diag_records.append(rec)

            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()

        if self.log_basic_diagnostics and diag_records:
            step_count = self.pair_state[0]['step']
            if step_count % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count, diag_records)


class AdamuonPolarProductLoRA(Optimizer):
    """AdaMuon-style polar-first composition of the spectral-product update.

    Contrast with AdamPolarProductLoRA (which does Adam → polar):
      • Adam(m̂, v̂) on raw (∇A, ∇B), then polar-product geometry on the
        Adam direction. v̂ is built from raw-gradient statistics.
    This optimizer does polar → variance-on-polar-output:
      • Plain momentum M on raw grads, optional sign-stabilization
        (AdaMuon Thm 1), polar-product geometry on M, then accumulate V
        elementwise on the polar output, normalize, RMS-align.

    Per pair (A, B):
        Mₐ ← β₁·Mₐ + ∇A,                M_B ← β₁·M_B + ∇B
        Sₐ = AAᵀ + δI,                   S_B = BᵀB + δI            (cached as fractional powers)
        signed Mₐ ← sign(Mₐ) if sign_stabilize else Mₐ              (analog for B)
        P_B = polar(signed M_B · S_A⁻¹ᐟ²),  D_B = P_B · S_A⁻¹ᐟ²
        P_A = polar(S_B⁻¹ᐟ² · signed Mₐ),   D_A = S_B⁻¹ᐟ² · P_A
        Vₐ ← β₂·Vₐ + (1−β₂)·Dₐ⊙Dₐ        (V_B analog)
        D̃ₐ = Dₐ / (√Vₐ + ε),             D̃_B analog
        γₐ = 0.2·√(rₐ·dₐ) / ‖D̃ₐ‖_F        (RMS-align to AdamW magnitude)
        ΔA = −lr·γₐ·D̃ₐ,                  ΔB = −m·lr·γ_B·D̃_B

    AdaMuon (arxiv 2507.11005) §3.1 argues variance estimation belongs on
    the polar output Oₜ rather than on raw G or momentum M, because the
    raw gradient carries ill-conditioned scaling that polar is designed
    to eliminate, making it unsuitable for stable variance tracking. This
    class tests whether that argument transfers to LoRA fine-tune scale
    when the polar operator is the spectral-product (S_A, S_B) form
    rather than vanilla NS.
    """

    def __init__(self, model, lr=2e-4, betas=(0.9, 0.999), delta=1e-6,
                 eps=1e-8, ns_steps=5, sign_stabilize=True,
                 adapter_name=None, lora_plus_multiplier=1.0,
                 log_basic_diagnostics=False, log_heavy_diagnostics=False, diagnostics_every=20,
                 precond_refresh_every=1,
                 precond_method="higham", higham_iters=10,  # polar-product family default (was eigh; train.py forced higham — now explicit)
                 precond_delta_relative=False):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.eps = eps
        self.beta1, self.beta2 = betas
        self.ns_steps = ns_steps
        self.sign_stabilize = sign_stabilize
        self.lora_plus_multiplier = lora_plus_multiplier
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every
        self.precond_refresh_every = precond_refresh_every
        self.precond_method = precond_method
        self.higham_iters = higham_iters
        self.precond_delta_relative = bool(precond_delta_relative)

        self.pair_state = {}
        for i, (A, B) in enumerate(pairs):
            self.pair_state[i] = {
                'm_A': torch.zeros_like(A, dtype=torch.float32),
                'm_B': torch.zeros_like(B, dtype=torch.float32),
                'v_A': torch.zeros_like(A, dtype=torch.float32),
                'v_B': torch.zeros_like(B, dtype=torch.float32),
                'step': 0,
            }

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        diag_records = [] if self.log_basic_diagnostics else None

        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for AdamuonPolarProductLoRA update.")
            state = self.pair_state[i]
            state['step'] += 1

            gA = A.grad.float()
            gB = B.grad.float()

            # Plain momentum on raw grads (no second moment yet).
            state['m_A'].mul_(self.beta1).add_(gA, alpha=1.0 - self.beta1)
            state['m_B'].mul_(self.beta1).add_(gB, alpha=1.0 - self.beta1)
            mA = state['m_A']
            mB = state['m_B']

            # AdaMuon Thm 1: sign(·) is the unique admissible elementwise transform
            # before the polar operator.
            sA = mA.sign() if self.sign_stabilize else mA
            sB = mB.sign() if self.sign_stabilize else mB

            # Spectral preconditioners (same as AdamPolarProductLoRA). Cached
            # and refreshed every K steps; K=1 reproduces the original per-step
            # behavior. precond_method='higham' swaps eigh for NS iteration.
            if (state['step'] - 1) % self.precond_refresh_every == 0:
                state['SA_half_inv'] = _spd_inv_half(
                    A.float() @ A.float().T, eps=self.delta,
                    method=self.precond_method, higham_iters=self.higham_iters,
                    eps_relative=self.precond_delta_relative,
                )
                state['SB_half_inv'] = _spd_inv_half(
                    B.float().T @ B.float(), eps=self.delta,
                    method=self.precond_method, higham_iters=self.higham_iters,
                    eps_relative=self.precond_delta_relative,
                )
            SA_half_inv = state['SA_half_inv']
            SB_half_inv = state['SB_half_inv']

            # Polar-product on (signed) momentum, NOT on Adam direction.
            X_B = sB @ SA_half_inv
            P_B = _newton_schulz(X_B, nsteps=self.ns_steps)
            D_B = P_B @ SA_half_inv

            X_A = SB_half_inv @ sA
            P_A = _newton_schulz(X_A, nsteps=self.ns_steps)
            D_A = SB_half_inv @ P_A

            # Variance accumulated on the polar output (AdaMuon §3.1).
            state['v_A'].mul_(self.beta2).addcmul_(D_A, D_A, value=1.0 - self.beta2)
            state['v_B'].mul_(self.beta2).addcmul_(D_B, D_B, value=1.0 - self.beta2)
            bc2 = 1.0 - self.beta2 ** state['step']
            tildaA = D_A / ((state['v_A'] / bc2).sqrt() + self.eps)
            tildaB = D_B / ((state['v_B'] / bc2).sqrt() + self.eps)

            # RMS-align: target ‖step‖_F = lr · 0.2·√(rows·cols) (AdaMuon paper §3.3
            # constant, matched to Adam's empirical RMS ≈ 0.2). Decouples step
            # magnitude from V's scale.
            rA, dA_in = A.shape
            dB_out, rB = B.shape
            target_A = 0.2 * (rA * dA_in) ** 0.5
            target_B = 0.2 * (dB_out * rB) ** 0.5
            tA_norm = tildaA.norm() + 1e-30
            tB_norm = tildaB.norm() + 1e-30
            gammaA = target_A / tA_norm
            gammaB = target_B / tB_norm
            dA = -lr * gammaA * tildaA
            dB = -self.lora_plus_multiplier * lr * gammaB * tildaB

            if self.log_basic_diagnostics:
                # Reference plain-AdamW step direction for cos comparisons.
                # Cheap side-channel: m̂/(√v̂+ε) on raw grads, no extra state.
                # We don't maintain Adam first/second moments here, so use the
                # current-step gradient as a proxy reference (signed). This is
                # consistent across diagnostic-emitting optimizers as a
                # "would plain Adam go this way" signal.
                ref_A = -gA.sign()
                ref_B = -gB.sign()
                sa_min, sa_max = _gram_eig_extremes_from_factor(A)
                sb_min, sb_max = _gram_eig_extremes_from_factor(B)
                diag_records.append({
                    "cos_A": _frob_cos(dA, ref_A),
                    "cos_B": _frob_cos(dB, ref_B),
                    "norm_dA": float(dA.detach().norm()),
                    "norm_dA_target": float(lr * target_A),
                    "norm_dB": float(dB.detach().norm()),
                    "norm_dB_target": float(self.lora_plus_multiplier * lr * target_B),
                    "norm_A": float(A.detach().to(torch.float32).norm()),
                    "norm_B": float(B.detach().to(torch.float32).norm()),
                    "SA_min": sa_min, "SA_max": sa_max,
                    "SB_min": sb_min, "SB_max": sb_max,
                    "gammaA": float(gammaA),
                    "gammaB": float(gammaB),
                })

            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()

        if self.log_basic_diagnostics and diag_records:
            step_count = self.pair_state[0]['step']
            if step_count % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count, diag_records)


class AdaMuonLoRA(Optimizer):
    """Faithful port of AdaMuon (arxiv 2507.11005, Algorithm 1) for LoRA factors.

    Per LoRA factor independently:
        Mₜ ← β·Mₜ₋₁ + Gₜ                            (plain SGD momentum on raw grad)
        Oₜ = NewtonSchulz(sign(Mₜ), T)              (sign-stabilized polar)
        Vₜ ← β·Vₜ₋₁ + (1−β)·Oₜ⊙Oₜ                   (variance on the polar output)
        Õₜ = Oₜ ⊘ (√Vₜ + ε)                         (elementwise normalize)
        γₜ = 0.2·√(rows·cols) / ‖Õₜ‖_F              (RMS-align to Adam magnitude)
        ΔW = −lr·γₜ·Õₜ

    Diff vs the older `MuonAdamLoRA` (which the project earlier called "naive
    NS→Adam" and reported as ~0.78 at 2k):
      1. **sign(Mₜ) before NS.** Old impl fed NS the raw gradient, producing
         step-to-step uncorrelated NS outputs. AdaMuon stabilizes by tracking
         momentum first and applying sign() before NS so NS sees a stationary
         input distribution (paper Theorem 1: sign is the unique admissible
         elementwise transform).
      2. **Only Vₜ on the polar output, no Mₜ on it.** Old impl ran full
         Adam(m, v) on the NS output — double smoothing.
      3. **RMS-align step magnitude.** Old impl applied lr directly to m̂/√v̂,
         leaving step magnitude unbounded.

    Vanilla-NS counterpart of `AdamuonPolarProductLoRA`. Comparing the two
    isolates "spectral-product geometry helps" from "AdaMuon stabilizers
    help" when both are layered on a polar-first composition.

    LoRA+ via `lr_b_multiplier` on B's lr.
    """
    def __init__(self, model, lr=3e-4, beta=0.95, eps=1e-8, ns_steps=5,
                 adapter_name=None, lr_b_multiplier=1.0,
                 log_basic_diagnostics=False, log_heavy_diagnostics=False, diagnostics_every=20):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.beta = beta
        self.eps = eps
        self.ns_steps = ns_steps
        self.lr_b_multiplier = lr_b_multiplier
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every
        self.pair_state = {
            i: {
                "M_A": torch.zeros_like(A, dtype=torch.float32),
                "V_A": torch.zeros_like(A, dtype=torch.float32),
                "M_B": torch.zeros_like(B, dtype=torch.float32),
                "V_B": torch.zeros_like(B, dtype=torch.float32),
                "step": 0,
            }
            for i, (A, B) in enumerate(pairs)
        }

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        diag_records = [] if self.log_basic_diagnostics else None

        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("AdaMuonLoRA requires gradients on both A and B.")
            state = self.pair_state[i]
            state["step"] += 1
            gA = A.grad.float()
            gB = B.grad.float()

            # (1) Plain momentum on raw gradient. Per AdaMuon paper Eq. (1)
            # the recursion is M ← β·M + G (no (1−β) factor on G).
            state["M_A"].mul_(self.beta).add_(gA)
            state["M_B"].mul_(self.beta).add_(gB)

            # (2) sign-stabilize, then NS. Per paper Eq. (7) and Theorem 1.
            sA = state["M_A"].sign()
            sB = state["M_B"].sign()
            O_A = _newton_schulz(sA, nsteps=self.ns_steps) if self.ns_steps > 0 else sA
            O_B = _newton_schulz(sB, nsteps=self.ns_steps) if self.ns_steps > 0 else sB

            # (3) Variance on the polar output. Per paper Eq. (5).
            state["V_A"].mul_(self.beta).addcmul_(O_A, O_A, value=1.0 - self.beta)
            state["V_B"].mul_(self.beta).addcmul_(O_B, O_B, value=1.0 - self.beta)

            # (4) Elementwise normalize. Per paper Eq. (6). No bias correction
            # — paper Appendix B explicitly omits it.
            tildaA = O_A / (state["V_A"].sqrt() + self.eps)
            tildaB = O_B / (state["V_B"].sqrt() + self.eps)

            # (5) RMS-align. Per paper Eq. (8): γ = 0.2·√(mn) / ‖Õ‖_F.
            rA, dA_in = A.shape
            dB_out, rB = B.shape
            target_A = 0.2 * (rA * dA_in) ** 0.5
            target_B = 0.2 * (dB_out * rB) ** 0.5
            tA_norm = tildaA.norm() + 1e-30
            tB_norm = tildaB.norm() + 1e-30
            gammaA = target_A / tA_norm
            gammaB = target_B / tB_norm
            dA = -lr * gammaA * tildaA
            dB = -self.lr_b_multiplier * lr * gammaB * tildaB

            if self.log_basic_diagnostics:
                ref_A = -gA.sign()
                ref_B = -gB.sign()
                diag_records.append({
                    "cos_A": _frob_cos(dA, ref_A),
                    "cos_B": _frob_cos(dB, ref_B),
                    "norm_dA": float(dA.detach().norm()),
                    "norm_dA_target": float(lr * target_A),
                    "norm_dB": float(dB.detach().norm()),
                    "norm_dB_target": float(self.lr_b_multiplier * lr * target_B),
                    "norm_A": float(A.detach().to(torch.float32).norm()),
                    "norm_B": float(B.detach().to(torch.float32).norm()),
                    "gammaA": float(gammaA),
                    "gammaB": float(gammaB),
                })

            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()

        if self.log_basic_diagnostics and diag_records:
            step_count = self.pair_state[0]["step"]
            if step_count % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count, diag_records)


class MuonAdamLoRA(Optimizer):
    """
    Reverse of AdamMuonLoRA: NS first, then Adam (instead of Adam then NS).

    Per LoRA factor independently:
      ns_g = NS(g_raw)                       # orthogonalized gradient direction
      m  ← β₁ m  + (1−β₁) ns_g                # EMA on the NS direction
      v  ← β₂ v  + (1−β₂) ns_g²               # second-moment of NS direction
      Δθ = -lr · m̂/(√v̂ + ε)                  # Adam step on top of NS

    Mechanism contrast with AdamMuonLoRA:
      • AdamMuonLoRA: Adam tames raw-gradient magnitude variation, NS then
        spectrally caps the result. NS sees a per-element-normalized direction.
      • MuonAdamLoRA: NS first orthogonalizes the raw gradient (so all rows
        have unit-spec-norm magnitude), then Adam EMAs and per-element
        rescales that normalized direction over time. Adam's v on NS output
        is informative because NS rows have non-uniform per-element entries
        even though spectral norm = 1.

    LoRA+ via lr_b_multiplier (m on B's lr) preserved.
    """
    def __init__(self, model, lr=3e-4, betas=(0.9, 0.999), eps=1e-8, ns_steps=5,
                 adapter_name=None, lr_b_multiplier=1.0):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.ns_steps = ns_steps
        self.lr_b_multiplier = lr_b_multiplier
        self.pair_state = {
            i: {
                "m_A": torch.zeros_like(A, dtype=torch.float32),
                "v_A": torch.zeros_like(A, dtype=torch.float32),
                "m_B": torch.zeros_like(B, dtype=torch.float32),
                "v_B": torch.zeros_like(B, dtype=torch.float32),
                "step": 0,
            }
            for i, (A, B) in enumerate(pairs)
        }

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("MuonAdamLoRA requires gradients on both A and B.")
            state = self.pair_state[i]
            state["step"] += 1
            t = state["step"]
            gA = A.grad.float()
            gB = B.grad.float()
            if self.ns_steps > 0:
                ns_A = _newton_schulz(gA, self.ns_steps)
                ns_B = _newton_schulz(gB, self.ns_steps)
            else:
                ns_A = gA
                ns_B = gB
            state["m_A"].mul_(self.beta1).add_(ns_A, alpha=1 - self.beta1)
            state["m_B"].mul_(self.beta1).add_(ns_B, alpha=1 - self.beta1)
            state["v_A"].mul_(self.beta2).addcmul_(ns_A, ns_A, value=1 - self.beta2)
            state["v_B"].mul_(self.beta2).addcmul_(ns_B, ns_B, value=1 - self.beta2)
            bc1 = 1 - self.beta1 ** t
            bc2 = 1 - self.beta2 ** t
            m_hat_A = state["m_A"] / bc1
            m_hat_B = state["m_B"] / bc1
            v_hat_A = state["v_A"] / bc2
            v_hat_B = state["v_B"] / bc2
            dA = -lr * m_hat_A / (v_hat_A.sqrt() + self.eps)
            dB = -self.lr_b_multiplier * lr * m_hat_B / (v_hat_B.sqrt() + self.eps)
            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()


class _HookLoRAOptimizer(Optimizer):
    """
    Base class for DiagScaledLoRA and KronGradLoRA.

    Registers forward and full-backward hooks on each LoRA module to capture:
      - cached_X[i]: layer inputs  → used to maintain D_V ∈ ℝ^{d_in} (EMA of diag(XᵀX/n))
      - cached_S[i]: output grads  → used to maintain D_U ∈ ℝ^{d_out} (EMA of diag(SᵀS/n))

    Paper convention (PSI-LoRA 2602.16456):
      D_V ← β₂ D_V + (1−β₂)(1/B) diag(XᵀX)   [Algorithm 3, line 4]
      D_U ← β₂ D_U + (1−β₂)(1/B) diag(SᵀS)   [Algorithm 3, line 5]

    Codebase PEFT convention: A ∈ ℝ^{r×d_in} (= paper Vᵀ), B ∈ ℝ^{d_out×r} (= paper U).
    """
    def __init__(self, model, params, param_groups, pairs, lora_modules,
                 ema_beta, delta, gamma, adapter_name):
        super().__init__(param_groups, {})
        self.pairs = pairs
        self.ema_beta = ema_beta
        self.delta = delta
        self.gamma = gamma
        self.cached_X = {}
        self.cached_S = {}
        self._hook_handles = []

        for i, (mod, (A, B)) in enumerate(zip(lora_modules, pairs)):
            d_in = A.shape[1]
            d_out = B.shape[0]

            def make_fwd(idx):
                def fwd_hook(module, inp, out):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                    self.cached_X[idx] = x
                return fwd_hook

            def make_bwd(idx):
                def bwd_hook(module, grad_in, grad_out):
                    if grad_out[0] is not None:
                        s = grad_out[0].detach().reshape(-1, grad_out[0].shape[-1])
                        self.cached_S[idx] = s
                return bwd_hook

            self._hook_handles.append(mod.register_forward_hook(make_fwd(i)))
            self._hook_handles.append(mod.register_full_backward_hook(make_bwd(i)))

    def remove_hooks(self):
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def _update_diag_stats(self, state, i):
        if i in self.cached_X:
            x = self.cached_X[i].float()
            state["D_V"].mul_(self.ema_beta).add_(x.pow(2).mean(0), alpha=1 - self.ema_beta)
        if i in self.cached_S:
            s = self.cached_S[i].float()
            state["D_U"].mul_(self.ema_beta).add_(s.pow(2).mean(0), alpha=1 - self.ema_beta)


def _collect_lora_modules(model, adapter_name=None):
    """Return (module, A_param, B_param) triples matching collect_lora_pairs order."""
    result = []
    for _, mod in model.named_modules():
        if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
            try:
                keys = [adapter_name] if adapter_name else list(mod.lora_A.keys())
                for k in keys:
                    if k in mod.lora_A and k in mod.lora_B:
                        A = mod.lora_A[k].weight
                        B = mod.lora_B[k].weight
                        result.append((mod, A, B))
                continue
            except Exception:
                if hasattr(mod.lora_A, "weight") and hasattr(mod.lora_B, "weight"):
                    result.append((mod, mod.lora_A.weight, mod.lora_B.weight))
    return result


class DiagScaledLoRA(_HookLoRAOptimizer):
    """
    DiagScaledLoRA: diagonal K-FAC scaling on independent (A, B) gradients.

    NOT the PSI-LoRA paper. The paper's Algorithm 3 has F-LoRSUM proximal subspace
    iteration, full-weight low-rank momentum, and U/V coupling — none of which are
    present here. This is a deliberate ablation isolating the effect of the
    layer-level D_V/D_U diagonal statistics alone.

    Update per pair (A ∈ ℝ^{r×d_in}, B ∈ ℝ^{d_out×r}):
        D_V ← ema_beta · D_V + (1−ema_beta) · diag(XᵀX/n)    [d_in]
        D_U ← ema_beta · D_U + (1−ema_beta) · diag(SᵀS/n)    [d_out]
        ΔA  = G_A · (D_V + δ)^{−γ}
        ΔB  = (D_U + δ)^{−γ} · G_B
        A ← A − lr · ΔA,  B ← B − lr · ΔB
    """
    def __init__(self, model, lr=3e-4, gamma=0.5, ema_beta=0.99,
                 delta=1e-5, adapter_name=None):
        triples = _collect_lora_modules(model, adapter_name)
        if not triples:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        lora_modules = [m for m, _, _ in triples]
        pairs = [(A, B) for _, A, B in triples]
        params = [p for A, B in pairs for p in (A, B)]
        self.pair_state = {
            i: {
                "D_V": torch.ones(A.shape[1], dtype=torch.float32, device=A.device),
                "D_U": torch.ones(B.shape[0], dtype=torch.float32, device=B.device),
            }
            for i, (A, B) in enumerate(pairs)
        }
        super().__init__(
            model=model,
            params=params,
            param_groups=[{"params": params, "lr": lr}],
            pairs=pairs,
            lora_modules=lora_modules,
            ema_beta=ema_beta,
            delta=delta,
            gamma=gamma,
            adapter_name=adapter_name,
        )

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("DiagScaledLoRA requires gradients on both A and B.")
            state = self.pair_state[i]
            self._update_diag_stats(state, i)
            gA = A.grad.float()
            gB = B.grad.float()
            sv = (state["D_V"] + self.delta).pow(-self.gamma)  # (d_in,)
            su = (state["D_U"] + self.delta).pow(-self.gamma)  # (d_out,)
            dA = gA * sv                        # (r, d_in) * (d_in,)
            dB = su.unsqueeze(1) * gB           # (d_out, 1) * (d_out, r)
            A.add_((-lr * dA).to(dtype=A.dtype, device=A.device))
            B.add_((-lr * dB).to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()


class KronGradLoRA(_HookLoRAOptimizer):
    """
    KronGradLoRA: DiagScaledLoRA + r×r Kronecker factors from gradient outer products.

    Custom variant — NOT from any paper. Extends DiagScaledLoRA with H_A ∈ ℝ^{r×r} and
    H_B ∈ ℝ^{r×r} from gradient outer products, capturing within-LoRA-subspace curvature.

    Update per pair:
        H_A ← ema_beta · H_A + (1−ema_beta) · G_A G_Aᵀ    [r×r]
        H_B ← ema_beta · H_B + (1−ema_beta) · G_Bᵀ G_B    [r×r]
        ΔA  = (H_A + δI)^{−γ} · G_A · (D_V + δ)^{−γ}
        ΔB  = (D_U + δ)^{−γ} · G_B · (H_B + δI)^{−γ}
    """
    def __init__(self, model, lr=3e-4, gamma=0.5, ema_beta=0.99,
                 delta=1e-5, adapter_name=None):
        triples = _collect_lora_modules(model, adapter_name)
        if not triples:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        lora_modules = [m for m, _, _ in triples]
        pairs = [(A, B) for _, A, B in triples]
        params = [p for A, B in pairs for p in (A, B)]
        self.pair_state = {
            i: {
                "D_V": torch.ones(A.shape[1], dtype=torch.float32, device=A.device),
                "D_U": torch.ones(B.shape[0], dtype=torch.float32, device=B.device),
                "H_A": torch.zeros(A.shape[0], A.shape[0], dtype=torch.float32, device=A.device),
                "H_B": torch.zeros(B.shape[1], B.shape[1], dtype=torch.float32, device=B.device),
            }
            for i, (A, B) in enumerate(pairs)
        }
        super().__init__(
            model=model,
            params=params,
            param_groups=[{"params": params, "lr": lr}],
            pairs=pairs,
            lora_modules=lora_modules,
            ema_beta=ema_beta,
            delta=delta,
            gamma=gamma,
            adapter_name=adapter_name,
        )

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("KronGradLoRA requires gradients on both A and B.")
            state = self.pair_state[i]
            self._update_diag_stats(state, i)
            gA = A.grad.float()
            gB = B.grad.float()
            # Update r×r Kronecker factors from gradient outer products
            state["H_A"].mul_(self.ema_beta).add_(gA @ gA.T, alpha=1 - self.ema_beta)
            state["H_B"].mul_(self.ema_beta).add_(gB.T @ gB, alpha=1 - self.ema_beta)
            # Diagonal K-FAC scaling
            sv = (state["D_V"] + self.delta).pow(-self.gamma)   # (d_in,)
            su = (state["D_U"] + self.delta).pow(-self.gamma)   # (d_out,)
            # r×r inverse fractional powers
            HA_inv = spd_frac_power_inv(state["H_A"], self.gamma, self.delta)  # (r, r)
            HB_inv = spd_frac_power_inv(state["H_B"], self.gamma, self.delta)  # (r, r)
            dA = HA_inv @ gA * sv                           # (r,r)@(r,d_in) * (d_in,)
            dB = su.unsqueeze(1) * gB @ HB_inv              # (d_out,1)*(d_out,r)@(r,r)
            A.add_((-lr * dA).to(dtype=A.dtype, device=A.device))
            B.add_((-lr * dB).to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()


class PSILoRA(_HookLoRAOptimizer):
    """
    PSI-LoRA: Proximal Subspace Iteration LoRA, ported from Algorithm 3 of
    Almansoori et al. 2026 (arXiv 2602.16456). Reference impl:
    ~/PSI-LoRA/src/oplora/{utils.py:scaled_low_rank_sum, optimizer.py:OPLoraOptimizer}.

    Per LoRA pair (A ∈ ℝ^{r×d_in}, B ∈ ℝ^{d_out×r}; paper's V = Aᵀ, U = B):

      1. Hook captures X ∈ ℝ^{B×d_in} (forward input) and S ∈ ℝ^{B×d_out} (output grad).
      2. Update diagonal K-FAC stats (β₂=ema_beta):
         D_V ← β₂ D_V + (1−β₂)·(1/B)·diag(XᵀX)         shape (d_in,)
         D_U ← β₂ D_U + (1−β₂)·(1/B)·diag(SᵀS)         shape (d_out,)
      3. Compose dense step proposal as a SUM OF LOW-RANK FACTORS (no dense expansion):
         Ŵ = B@A − η·SᵀX − η·α₁·(M_B @ M_A)
         (Aᵀ = paper V, M_A and M_B are paper's r×n / m×r momentum factors.)
      4. F-LoRSUM (eq. 14): K alternating ALS iterations of the proximal projection
         under K-FAC metrics M_U = (D_U+δ)^γ, M_V = (D_V+δ)^γ to obtain (A_new, B_new).
      5. LoRSUM the momentum buffer in full weight space:
         (M_A, M_B) ← LoRSUM([(M_A, M_B), (X, Sᵀ)], (α₁, 1−α₁), K, ρ)
      6. Copy A_new, B_new back into the LoRA params.

    Hyperparameters:
      gamma=0.5, ema_beta=0.99, delta=1e-5  — diagonal K-FAC metric controls
      momentum=0.9                          — α₁ in paper Algorithm 3
      inner_iters=1                         — K, paper recommends K=1
      proximal_rho=0.01                     — ρ in eq. 9 / 14
    """
    def __init__(self, model, lr=3e-4, gamma=0.5, ema_beta=0.99, delta=1e-5,
                 momentum=0.9, inner_iters=1, proximal_rho=0.01,
                 momentum_rank=None, adapter_name=None):
        triples = _collect_lora_modules(model, adapter_name)
        if not triples:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        lora_modules = [m for m, _, _ in triples]
        pairs = [(A, B) for _, A, B in triples]
        params = [p for A, B in pairs for p in (A, B)]

        self.momentum = momentum
        self.inner_iters = inner_iters
        self.proximal_rho = proximal_rho
        self.momentum_rank = momentum_rank

        self.pair_state = {}
        for i, (A, B) in enumerate(pairs):
            r = A.shape[0]
            r_m = momentum_rank if momentum_rank is not None else r
            self.pair_state[i] = {
                "D_V": torch.ones(A.shape[1], dtype=torch.float32, device=A.device),
                "D_U": torch.ones(B.shape[0], dtype=torch.float32, device=B.device),
                # Low-rank momentum factors: M_B @ M_A ≈ EMA of full grad.
                # M_A: (r_m, d_in), M_B: (d_out, r_m). Init to small noise on M_A, zero on M_B
                # (so their product is zero; matches paper's "M_t initialized to zero"
                # while keeping M_A non-degenerate so the LoRSUM ALS doesn't collapse).
                "M_A": torch.randn(r_m, A.shape[1], dtype=torch.float32, device=A.device),
                "M_B": torch.zeros(B.shape[0], r_m, dtype=torch.float32, device=B.device),
            }
        super().__init__(
            model=model,
            params=params,
            param_groups=[{"params": params, "lr": lr}],
            pairs=pairs,
            lora_modules=lora_modules,
            ema_beta=ema_beta,
            delta=delta,
            gamma=gamma,
            adapter_name=adapter_name,
        )

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        # CRITICAL: the proximal regularizer must be lr-scaled to match the
        # reference (~/PSI-LoRA/src/oplora/optimizer.py LR_LMBD=True at line 27;
        # every call to low_rank_sum/scaled_low_rank_sum passes
        # `lr * self.defaults["lmbd"]`). Without this, at small lr the prox term
        # dominates the gradient term and updates collapse — produces the
        # lr-insensitive pathology where all small η give identical loss.
        # Also clamp from below at 1e-5 (ref line 973: `lmbd = max(lmbd, 1e-5)`).
        rho = max(lr * self.proximal_rho, 1e-5)
        K = self.inner_iters
        alpha1 = self.momentum

        for i, (A, B) in enumerate(self.pairs):
            state = self.pair_state[i]
            self._update_diag_stats(state, i)

            X = self.cached_X.get(i)
            S = self.cached_S.get(i)
            if X is None or S is None:
                # Hook didn't fire (e.g. eval-mode); skip without erroring.
                continue
            X = X.float()                           # (B, d_in)
            S = S.float()                           # (B, d_out)

            A_curr = A.float()                      # (r, d_in)
            B_curr = B.float()                      # (d_out, r)
            M_A = state["M_A"]                      # (r_m, d_in)
            M_B = state["M_B"]                      # (d_out, r_m)

            # F-LoRSUM eq. 14 over factors:
            #   factors[0] = (A, B) prox center, coeff = 1
            #   factors[1] = (X, Sᵀ), coeff = -η
            #   factors[2] = (M_A, M_B), coeff = -η · α₁
            # Note: factor_in shape (k, d_in), factor_out shape (d_out, k).
            #   For (X, Sᵀ): X is (B_size, d_in)=factor_in shape (k=B_size, d_in) ✓;
            #                Sᵀ is (d_out, B_size)=factor_out shape (d_out, k=B_size) ✓.
            factors = [
                (A_curr, B_curr),
                (X, S.T),
                (M_A, M_B),
            ]
            # Convex combination form (matches reference, NOT paper Algorithm 3):
            # The reference uses [1.0, -lr·(1-α₁), -lr·α₁] for [weight, gradient,
            # momentum]. Paper Algorithm 3 box says [1.0, -lr, -lr·α₁] (sum form),
            # but the reference's ScaledOPLoraOptimizer.step() at
            # ~/PSI-LoRA/src/oplora/optimizer.py:1053 uses convex combination —
            # this is what produces the published numbers. With α₁=0 both forms
            # collapse to [1.0, -lr, 0] and agree.
            coeffs = [1.0, -lr * (1.0 - alpha1), -lr * alpha1]

            A_new, B_new = f_lorsum(
                factors=factors,
                coefficients=coeffs,
                D_U=state["D_U"], D_V=state["D_V"],
                num_iters=K, lmbd=rho,
                gamma=self.gamma, delta=self.delta,
            )

            # Update low-rank momentum only when α₁ > 0 (matches reference
            # ~/PSI-LoRA/src/oplora/optimizer.py:1069 guard "if beta1 > 0.0"):
            # M ← LoRSUM([(M, M), (X, Sᵀ)], (α₁, 1-α₁); K, ρ).
            if alpha1 > 0.0:
                M_A_new, M_B_new = lorsum(
                    factors=[(M_A, M_B), (X, S.T)],
                    coefficients=[alpha1, 1.0 - alpha1],
                    num_iters=K, lmbd=rho,
                )
                state["M_A"].copy_(M_A_new)
                state["M_B"].copy_(M_B_new)

            # Write new factors back to the LoRA params.
            A.copy_(A_new.to(dtype=A.dtype, device=A.device))
            B.copy_(B_new.to(dtype=B.dtype, device=B.device))
            if A.grad is not None:
                A.grad.zero_()
            if B.grad is not None:
                B.grad.zero_()


class GaLoreAdamW(Optimizer):
    """
    GaLore: Gradient Low-Rank Projection AdamW for dense target weights.
    Faithful port of the official implementation
    (https://github.com/jiaweizzhao/GaLore, galore_torch/{adamw,galore_projector}.py).

    For each weight W ∈ ℝ^{d_out×d_in} with gradient G, proj_type="std":
      - If d_out ≥ d_in (tall):  pick top-r right singular vectors V_r ∈ ℝ^{r×d_in}
            R = G @ V_rᵀ ∈ ℝ^{d_out×r}     (project on input side)
            Adam state shape: (d_out, r)
            ΔW = scale · R_hat @ V_r ∈ ℝ^{d_out×d_in}
      - If d_out < d_in (wide):   pick top-r left singular vectors U_r ∈ ℝ^{d_out×r}
            R = U_rᵀ @ G ∈ ℝ^{r×d_in}      (project on output side)
            Adam state shape: (r, d_in)
            ΔW = scale · U_r @ R_hat ∈ ℝ^{d_out×d_in}

    Important fidelity points (vs prior buggy version):
      • Adam moments PERSIST across projection updates. Official does NOT reset
        them when V_r/U_r refresh. Our prior version reset every 200 steps,
        destroying β₂=0.999 statistics that need ~1k steps to converge.
      • Projection axis chosen by shape (proj_type="std"), not always left.
      • Exact torch.linalg.svd for the projection, not randomized.

    Ref: GaLore (Zhao et al., 2024), arXiv 2403.03507.
    """
    def __init__(self, targets, rank, lr=3e-4, betas=(0.9, 0.999), eps=1e-6,
                 weight_decay=0.0, update_proj_gap=200, scale=1.0, proj_type="std"):
        if not targets:
            raise ValueError("GaLoreAdamW requires at least one dense target weight.")
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}.")
        if proj_type != "std":
            raise NotImplementedError(f"Only proj_type='std' is implemented (got '{proj_type}').")
        self.targets = list(targets)
        self.rank = rank
        self.update_proj_gap = update_proj_gap
        self.scale = scale
        self.proj_type = proj_type
        super().__init__(
            [{"params": [t.weight for t in self.targets], "lr": lr,
              "betas": betas, "eps": eps, "weight_decay": weight_decay}],
            {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay},
        )
        # Per-weight GaLore state (separate from Adam state in self.state).
        # ortho_matrix is V_r (tall: r×d_in) or U_r (wide: d_out×r).
        # side ∈ {"right","left"} indicates how we project.
        # m, v are persistent and never reset — match official.
        self.galore_state = {
            t.name: {"ortho": None, "side": None, "m": None, "v": None, "step": 0}
            for t in self.targets
        }

    def _update_projection(self, G_f, r):
        """Compute fresh ortho matrix; returns (ortho_matrix, side)."""
        U, _, Vh = torch.linalg.svd(G_f, full_matrices=False)
        d_out, d_in = G_f.shape
        if d_out >= d_in:
            return Vh[:r, :], "right"  # (r, d_in)
        else:
            return U[:, :r], "left"    # (d_out, r)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = group["lr"]
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        weight_decay = group["weight_decay"]

        for target in self.targets:
            W = target.weight
            G = W.grad
            if G is None:
                continue

            gs = self.galore_state[target.name]
            # Match official: project BEFORE incrementing step, so the iter
            # passed to projection is 0,1,2,... and refresh fires at iter
            # ∈ {0, gap, 2·gap, ...}. Bias correction below uses the
            # post-increment step ∈ {1, 2, ...}.
            iter_idx = gs["step"]

            G_f = G.float()
            d_out, d_in = G_f.shape
            r = min(self.rank, d_out, d_in)

            if gs["ortho"] is None or (iter_idx % self.update_proj_gap == 0):
                gs["ortho"], gs["side"] = self._update_projection(G_f, r)
                # NOTE: do NOT reset m/v here (matches official GaLore).

            gs["step"] += 1
            t = gs["step"]

            ortho = gs["ortho"]
            if gs["side"] == "right":
                # ortho: (r, d_in); R = G @ orthoᵀ ∈ (d_out, r)
                R = G_f @ ortho.T
            else:
                # ortho: (d_out, r); R = orthoᵀ @ G ∈ (r, d_in)
                R = ortho.T @ G_f

            # Lazy moment init now that we know R's shape.
            if gs["m"] is None:
                gs["m"] = torch.zeros_like(R)
                gs["v"] = torch.zeros_like(R)

            # Adam in projected space; moments persist across projection updates.
            gs["m"].mul_(beta1).add_(R, alpha=1 - beta1)
            gs["v"].mul_(beta2).addcmul_(R, R, value=1 - beta2)
            denom = gs["v"].sqrt().add_(eps)
            bc1 = 1 - beta1 ** t
            bc2 = 1 - beta2 ** t
            step_size = lr * (bc2 ** 0.5) / bc1
            R_hat = gs["m"] / denom  # element-wise; matches official norm_grad

            # Project back and apply with GaLore scale.
            if gs["side"] == "right":
                norm_grad = R_hat @ ortho                # (d_out, d_in)
            else:
                norm_grad = ortho @ R_hat                # (d_out, d_in)
            norm_grad = norm_grad * self.scale

            W.add_((-step_size * norm_grad).to(dtype=W.dtype, device=W.device))
            if weight_decay > 0.0:
                W.add_(W, alpha=-lr * weight_decay)
            W.grad = None

        return loss


# ---------------------------------------------------------------------------
# Projected-quotient-polar core solver for joint operator-norm LoRA updates.
# Implements docs/notes/polar_product/theory.md (variants 1 + 2 of the
# Section 6 ladder). Variant 1 = pure projected polar on raw factor gradients;
# variant 2 = adds transported core-space momentum (Muon-style LoRA tangent
# optimizer). Factor-Adam is intentionally omitted — it breaks gradient
# compatibility (Section 6 of that doc).
# ---------------------------------------------------------------------------


def _build_active_core(A, B, G_A, G_B, delta=1e-6, sv_tol=1e-5):
    """Steps 1-5 of Section 7 of the core-solver doc.

    Builds the active tangent-gradient core Ĥ = [[C, E], [F, 0]] of size
    (r+t) × (r+s), together with the orthonormal bases (Q_L, U) and (Q_R, V)
    needed to lift core updates back to (ΔA, ΔB).

    Returns dict with Q_L, R_L, Q_R, R_R, U, V, C, E, F, H_hat, compat, s, t.
    """
    r = A.shape[0]
    n = A.shape[1]
    m = B.shape[0]

    # Step 1: thin QRs.
    Q_L, R_L = torch.linalg.qr(B, mode="reduced")          # (m, r), (r, r)
    Q_R, R_R_T = torch.linalg.qr(A.T, mode="reduced")       # (n, r), (r, r)
    R_R = R_R_T.T                                           # (r, r) lower triangular

    # Step 2: triangular solves for the accessible gradient core.
    L0 = torch.linalg.solve_triangular(R_L.T, G_A, upper=False)  # (r, n)
    R0 = torch.linalg.solve_triangular(R_R, G_B.T, upper=False).T  # (m, r)

    # Step 3: shared core block, averaged.
    C_L = L0 @ Q_R       # (r, r)
    C_R = Q_L.T @ R0     # (r, r)
    C = 0.5 * (C_L + C_R)
    compat_num = (C_L - C_R).norm().item()
    compat_den = C_L.norm().item() + C_R.norm().item() + 1e-30
    compat = compat_num / compat_den

    # Step 4: residuals.  Math-equivalent under grad-compat:
    #   L_perp = L0 - C Q_R^T = L0 (I - Q_R Q_R^T)
    #   R_perp = R0 - Q_L C   = (I - Q_L Q_L^T) R0
    # The right-hand forms don't depend on the (averaged) C, so they're
    # numerically robust to float32 noise in C — avoiding spurious tiny
    # singular components that would otherwise leak into the active rank.
    L_perp = L0 - (L0 @ Q_R) @ Q_R.T   # (r, n), rows in Q_R^⊥ to roundoff
    R_perp = R0 - Q_L @ (Q_L.T @ R0)   # (m, r), cols in Q_L^⊥ to roundoff

    # Step 5: thin SVDs. Structural rank is bounded: L_perp has rows in Q_R^⊥
    # (dim n - r) so rank(L_perp) ≤ min(r, n - r); similarly rank(R_perp) ≤
    # min(r, m - r). SVDs of rank-deficient matrices return arbitrary
    # singular vectors at noise-level singular values; those vectors are
    # not constrained to lie in the orthogonal complement, which breaks
    # the V^T Q_R = 0 / U^T Q_L = 0 identity that the lift-back gauge
    # depends on. Cap the active rank at the structural maximum.
    s_max = max(0, min(r, n - r))
    t_max = max(0, min(r, m - r))
    Ul, Sl, Vhl = torch.linalg.svd(L_perp, full_matrices=False)
    sv_max_l = float(Sl.max().item()) if Sl.numel() > 0 else 0.0
    s_raw = int((Sl > max(sv_tol * sv_max_l, sv_tol)).sum().item())
    s = min(s_raw, s_max)
    if s > 0:
        E = Ul[:, :s] * Sl[:s].unsqueeze(0)   # (r, s)
        V = Vhl[:s, :].T                       # (n, s)
    else:
        E = L_perp.new_zeros(r, 0)
        V = L_perp.new_zeros(n, 0)

    Ur, Sr, Vhr = torch.linalg.svd(R_perp, full_matrices=False)
    sv_max_r = float(Sr.max().item()) if Sr.numel() > 0 else 0.0
    t_raw = int((Sr > max(sv_tol * sv_max_r, sv_tol)).sum().item())
    t = min(t_raw, t_max)
    if t > 0:
        U = Ur[:, :t]                          # (m, t)
        F = Sr[:t].unsqueeze(1) * Vhr[:t, :]   # (t, r)
    else:
        U = R_perp.new_zeros(m, 0)
        F = R_perp.new_zeros(0, r)

    # Assemble Ĥ.
    if s > 0:
        top = torch.cat([C, E], dim=1)
    else:
        top = C
    if t > 0:
        if s > 0:
            bot = torch.cat([F, F.new_zeros(t, s)], dim=1)
        else:
            bot = F
        H_hat = torch.cat([top, bot], dim=0)
    else:
        H_hat = top

    return {
        "Q_L": Q_L, "R_L": R_L, "Q_R": Q_R, "R_R": R_R,
        "U": U, "V": V, "C": C, "E": E, "F": F,
        "H_hat": H_hat, "compat": compat, "s": s, "t": t,
    }


def _polar_via_svd(M, eps=1e-12, sv_tol=1e-5):
    """Compact polar factor of M via SVD.

    Returns (P, sv) where P = U_k @ Vh_k truncated at numerical rank
    (singular values above max(sv_tol·σ_max, 1e-12)). The full-matrix
    polar U @ Vh is arbitrary in the null-direction completions, which
    leaks into the projected polar's (22) block when M is rank-deficient
    (e.g. one-factor case where C=E=0). The compact polar avoids this
    leakage and matches the doc's "if Ĥ = 0, return zero" robustness.
    """
    if M.numel() == 0 or M.norm().item() < eps:
        return M.new_zeros(M.shape), M.new_zeros(0)
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    sv_max = float(S.max().item())
    keep = S > max(sv_tol * sv_max, 1e-12)
    k = int(keep.sum().item())
    if k == 0:
        return M.new_zeros(M.shape), S
    return U[:, :k] @ Vh[:k, :], S


def _project_zero_22(M, r):
    """Π: zero the (rows ≥ r, cols ≥ r) block on a clone."""
    R = M.clone()
    if R.shape[0] > r and R.shape[1] > r:
        R[r:, r:] = 0.0
    return R


def _imbalance_gauge_shift(dA_0, dB_0, A, B, *, mode, rho=None, delta=1e-6):
    """Compute kernel-direction shift S that adjusts (ΔA_0, ΔB_0) toward an
    iLoRA-style imbalance target. See docs/notes/polar_product/theory.md
    "Recommended gauge: imbalance-preserving (iLoRA-style)".

    The kernel of J_t is {(SA, -BS) : S ∈ R^(r×r)}, so the lifts
        ΔA(S) = ΔA_0 + S A
        ΔB(S) = ΔB_0 - B S
    all give the same tangent J_t[ΔA, ΔB]. Use this freedom to control the
    imbalance functional I(A, B) = AA^T - ρ B^T B (ρ = r / d_out, after
    iLoRA Corollary 1: forward-variance preservation gives μ_1 = O(r/m)).

    Linearization in the lifted update:
        I(A + ΔA, B + ΔB) ≈ I_t + δI_0 + L(S)
    with
        δI_0 = ΔA_0 A^T + A ΔA_0^T - ρ(ΔB_0^T B + B^T ΔB_0)
        L(S) = S S_R + S_R S^T + ρ(S^T S_L + S_L S),  S_R = AA^T, S_L = B^T B.

    Restricting to symmetric S (the antisymmetric part is range-redundant
    when T = S_R + ρ S_L is positive definite), L(S) reduces to the
    symmetric Sylvester operator
        L_sym(S_s) = S_s T + T S_s,  T = S_R + ρ S_L.

    Modes:
      - "preserve": solve L_sym(S) = -δI_0 ⇒ post-step ΔI ≈ 0 (preserve I_t).
        Conservative; safe at PEFT init since δI_0 ≈ 0 there.
      - "restore":  solve L_sym(S) = -(I_t + δI_0) ⇒ post-step I ≈ 0.
        Aggressive; can blow up A at PEFT init (I_t = AA^T large) — boundary
        case must be handled separately by the caller (e.g., Case-2 fallback).

    Returns (dA_new, dB_new, S, gauge_diag_dict).
    """
    r = A.shape[0]
    m = B.shape[0]
    if rho is None:
        rho = r / max(m, 1)
    AAT = A @ A.T
    BTB = B.T @ B
    I_t = AAT - rho * BTB
    # δI_0 from the base lift (symmetric).
    dA0_AT = dA_0 @ A.T
    dB0T_B = dB_0.T @ B
    delta_I_0 = (dA0_AT + dA0_AT.T) - rho * (dB0T_B + dB0T_B.T)
    # T = AA^T + ρ B^T B is the operator whose Sylvester L_sym(S) = ST + TS
    # acts on symmetric S. Used by both the scalar and full-S branches and
    # by the linearized-residual diagnostic below.
    T = spdify(AAT + rho * BTB, eps=delta)
    if mode == "preserve-scalar":
        # Restrict S = s · I (single scalar). Closed form, no Sylvester solve.
        # δI(s) = δI_0 + 2 s M where M = AA^T + ρ B^T B.
        # Minimizing ‖δI(s)‖_F² gives s = -⟨δI_0, M⟩ / (2 ‖M‖_F²).
        # This is the smallest-complexity gauge fix per the doc's
        # "Recommended gauge: imbalance-preserving" guidance — fixes only
        # the scalar rescaling gauge, no hyperparameters.
        M = AAT + rho * BTB
        denom = 2.0 * float((M * M).sum().item()) + 1e-30
        s_scalar = -float((delta_I_0 * M).sum().item()) / denom
        S = s_scalar * torch.eye(r, device=A.device, dtype=A.dtype)
        dA_new = dA_0 + s_scalar * A
        dB_new = dB_0 - s_scalar * B
    elif mode == "balanced-scalar":
        # S = s · I targeting ‖dA(s)‖_F = ‖dB(s)‖_F (matches AdamW / hybrid
        # Picard empirical ratio of ~1, NOT iLoRA's √(m/r) — Picard wins at
        # ratio 1, so balanced-Frobenius is the empirically-validated target).
        # Solve f(s) = ‖dA_0 + sA‖² − ‖dB_0 − sB‖² = 0 for s. Quadratic:
        # f(s) = (‖A‖² − ‖B‖²) s² + 2(⟨dA_0,A⟩ + ⟨dB_0,B⟩) s + (‖dA_0‖² − ‖dB_0‖²).
        # Two roots; pick min |s| (smallest kernel motion).
        nA2 = float((A * A).sum().item())
        nB2 = float((B * B).sum().item())
        ndA02 = float((dA_0 * dA_0).sum().item())
        ndB02 = float((dB_0 * dB_0).sum().item())
        cross = float((dA_0 * A).sum().item()) + float((dB_0 * B).sum().item())
        a = nA2 - nB2
        b = 2.0 * cross
        c = ndA02 - ndB02
        if abs(a) < 1e-30:
            s_scalar = -c / (b + 1e-30) if abs(b) > 1e-30 else 0.0
        else:
            disc = b * b - 4.0 * a * c
            if disc < 0:
                # No real solution; fall back to s minimizing |f(s)| via vertex.
                s_scalar = -b / (2.0 * a)
            else:
                sd = disc ** 0.5
                s1 = (-b + sd) / (2.0 * a)
                s2 = (-b - sd) / (2.0 * a)
                s_scalar = s1 if abs(s1) < abs(s2) else s2
        S = s_scalar * torch.eye(r, device=A.device, dtype=A.dtype)
        dA_new = dA_0 + s_scalar * A
        dB_new = dB_0 - s_scalar * B
    else:
        if mode == "preserve":
            target = -delta_I_0
        elif mode == "restore":
            target = -(I_t + delta_I_0)
        else:
            raise ValueError(f"Unknown imbalance gauge mode '{mode}'.")
        # Symmetric Sylvester: S T + T S = target.
        S = solve_sylvester(T, T, target)
        # Symmetrize numerically (the analytic solution is symmetric).
        S = 0.5 * (S + S.T)
        dA_new = dA_0 + S @ A
        dB_new = dB_0 - B @ S
    # Diagnostics: imbalance residual before/after gauge shift (linearized).
    nan = float("nan")
    den_pre = float(I_t.norm().item()) + 1e-30
    pre = float(I_t.norm().item()) / (float(AAT.norm().item()) + rho * float(BTB.norm().item()) + 1e-30)
    # Linearized post-step imbalance (we don't apply the step here; just for telemetry).
    L_S = S @ T + T @ S
    post_lin_residual = (I_t + delta_I_0 + L_S).norm().item()
    base_lift_residual = (I_t + delta_I_0).norm().item()
    gauge_diag = {
        "gauge_S_norm": float(S.norm().item()),
        "gauge_dA_shift_norm": float((S @ A).norm().item()),
        "gauge_dB_shift_norm": float((B @ S).norm().item()),
        "imbalance_residual_lin_pre": float(base_lift_residual),
        "imbalance_residual_lin_post": float(post_lin_residual),
    }
    return dA_new, dB_new, S, gauge_diag


def _polar_coupled_core_lift(
    core_obj, bases, lr, r, *,
    core_scale="squared_penalty",
    core_norm="operator",
    delta=1e-6,
    H_hat_for_align=None,
    gauge="min-frobenius",
    A_for_gauge=None,
    B_for_gauge=None,
    rho=None,
    pre_polar_normalize=None,
):
    """Sections 2 + 4: polar of `core_obj` (Ĥ for variant 1, M_hat for variant
    2), project (22), renormalize, scale, lift back via Sylvester gauge.
    Returns (dA, dB, certs).
    """
    Q_L, R_L = bases["Q_L"], bases["R_L"]
    Q_R, R_R = bases["Q_R"], bases["R_R"]
    U, V = bases["U"], bases["V"]
    s, t = bases["s"], bases["t"]
    n = Q_R.shape[0]
    m = Q_L.shape[0]

    nan = float("nan")
    if core_obj.numel() == 0 or core_obj.norm().item() < 1e-20:
        dA = R_L.new_zeros(r, n)
        dB = R_L.new_zeros(m, r)
        return dA, dB, {"gamma": nan, "nuc": 0.0, "LB": 0.0, "UB": 0.0,
                        "relgap": nan, "align_inst": 0.0,
                        "s_active": s, "t_active": t}

    # Optional pre-polar elementwise normalization (rung 5-lite, no EMA).
    # `pre_polar_normalize="sign"` divides core elementwise by |.|+ε before
    # polar — gives Adam-like per-coord adaptivity in core space without
    # the basis-rotation EMA-transport issue. See plan Phase 2 (B).
    if pre_polar_normalize == "sign":
        eps_norm = 1e-6 * float(core_obj.abs().max().clamp_min(1e-30).item())
        core_obj = core_obj / (core_obj.abs() + eps_norm)
    elif pre_polar_normalize is not None and pre_polar_normalize != "none":
        raise ValueError(f"Unknown pre_polar_normalize '{pre_polar_normalize}'.")

    if core_norm == "operator":
        P, sv = _polar_via_svd(core_obj)
        nuc = float(sv.sum().item())
        R = _project_zero_22(P, r)
        gamma_t = torch.linalg.svdvals(R)
        gamma = float(gamma_t[0].item()) if gamma_t.numel() > 0 else 0.0
        if gamma < 1e-12:
            dA = R_L.new_zeros(r, n)
            dB = R_L.new_zeros(m, r)
            return dA, dB, {"gamma": nan, "nuc": nuc, "LB": 0.0, "UB": nuc,
                            "relgap": nan, "align_inst": 0.0,
                            "s_active": s, "t_active": t}
        Z_plus = R / gamma
        if core_scale == "squared_penalty":
            tau_hat = nuc / gamma
            Z_upd = (-lr * tau_hat) * Z_plus
        elif core_scale == "constrained":
            Z_upd = (-lr) * Z_plus
        else:
            raise ValueError(f"Unknown core_scale '{core_scale}'.")
        LB = nuc / gamma
        UB = nuc
        relgap = 1.0 - 1.0 / gamma
        if H_hat_for_align is not None:
            align_inst = float((H_hat_for_align * Z_plus).sum().item())
        else:
            align_inst = nan
    elif core_norm == "frobenius":
        Z_upd = (-lr) * core_obj
        gamma = nan
        nuc = float(torch.linalg.svdvals(core_obj).sum().item())
        LB = nan
        UB = nuc
        relgap = nan
        align_inst = nan
    else:
        raise ValueError(f"Unknown core_norm '{core_norm}'.")

    # Steps 9-10: lift back.
    X = Z_upd[:r, :r]
    Y = Z_upd[:r, r:] if s > 0 else Z_upd.new_zeros(r, 0)
    W = Z_upd[r:, :r] if t > 0 else Z_upd.new_zeros(0, r)

    S_L = spdify(R_L.T @ R_L, delta)
    S_R = spdify(R_R @ R_R.T, delta)

    RHS_K = R_L.T @ X @ R_R.T
    K = solve_sylvester(S_L, S_R, RHS_K)

    RHS_A = (R_L.T @ X - K @ R_R) @ Q_R.T
    if s > 0:
        RHS_A = RHS_A + (R_L.T @ Y) @ V.T
    dA = solve_spd(S_L, RHS_A)

    RHS_B = Q_L @ (X @ R_R.T - R_L @ K)
    if t > 0:
        RHS_B = RHS_B + (U @ W) @ R_R.T
    dB = solve_spd(S_R, RHS_B.T).T

    # Gauge shift (Section "Open sub-problem" of polar_product/theory.md).
    # min-frobenius is the base lift above; imbalance modes shift through the
    # kernel of J_t to control the iLoRA imbalance functional.
    gauge_diag = {}
    if gauge in ("imbalance-preserve", "imbalance-restore",
                 "imbalance-preserve-scalar", "balanced-scalar"):
        if A_for_gauge is None or B_for_gauge is None:
            raise ValueError(f"gauge '{gauge}' requires A_for_gauge and B_for_gauge.")
        mode = {
            "imbalance-preserve": "preserve",
            "imbalance-restore": "restore",
            "imbalance-preserve-scalar": "preserve-scalar",
            "balanced-scalar": "balanced-scalar",
        }[gauge]
        dA, dB, _S, gauge_diag = _imbalance_gauge_shift(
            dA, dB, A_for_gauge, B_for_gauge, mode=mode, rho=rho, delta=delta,
        )
    elif gauge != "min-frobenius":
        raise ValueError(f"Unknown gauge '{gauge}'.")

    certs = {
        "gamma": float(gamma) if gamma == gamma else nan,
        "nuc": nuc,
        "LB": LB if LB == LB else nan,
        "UB": UB,
        "relgap": relgap if relgap == relgap else nan,
        "align_inst": align_inst,
        "s_active": s,
        "t_active": t,
        "gauge": gauge,
    }
    certs.update(gauge_diag)
    return dA, dB, certs


def _rebalance_state(A, B, rho=None, eps=1e-6):
    """Post-step state-gauge reparameterization: choose R such that after
        A ← R^{-1} A,   B ← B R
    we have A A^T ≈ ρ B^T B (the iLoRA-stable invariant; ρ = r / d_out).

    Crucially: B A is invariant under this transformation:
        (B R)(R^{-1} A) = B A
    so the model's adapter contribution is unchanged. Only the *coordinates*
    of the factor representation change. This avoids inflating the dropped
    second-order term Δ B Δ A (which an update-gauge kernel motion would).

    Math: with S_A = A A^T, S_B = B^T B, want
        R^{-1} S_A R^{-T} = ρ R^T S_B R.
    Let P = R R^T (symmetric PSD). Then S_A = ρ P S_B P, with SPD solution
        P = ρ^{-1/2} S_B^{-1/2} (S_B^{1/2} S_A S_B^{1/2})^{1/2} S_B^{-1/2}
    and R = P^{1/2} (or any factor with R R^T = P).

    Boundary case: if S_B is essentially singular (B ≈ 0), rebalancing is
    not well-defined — the caller should ensure B has positive rank before
    invoking. Returns (A_new, B_new) without mutating inputs.
    """
    r = A.shape[0]
    m = B.shape[0]
    if rho is None:
        rho = r / max(m, 1)
    A_f = A.float()
    B_f = B.float()
    # Skip if B is too small for rebalancing to be well-defined.
    if _factor_essentially_zero(B_f):
        return A, B  # unchanged
    S_A = A_f @ A_f.T
    S_B = B_f.T @ B_f
    # Damp Grams for numerical safety. Scale ε to S_B's magnitude — for tiny
    # B the absolute eps would dominate; scale-relative keeps the conditioning
    # under control without becoming a tunable hyperparameter at the
    # algorithm level (it's just float32 numerical safety).
    sB_scale = float(S_B.diag().mean().clamp_min(1e-30).item())
    eps_B = max(eps * sB_scale, 1e-12)
    S_A_d = spdify(S_A, eps * float(S_A.diag().mean().clamp_min(1e-30).item()))
    S_B_d = spdify(S_B, eps_B)
    # S_B^{1/2} and S_B^{-1/2} via eigh.
    evals_B, Q_B = torch.linalg.eigh(S_B_d)
    evals_B = evals_B.clamp_min(eps_B)
    SB_half = Q_B @ torch.diag(evals_B.sqrt()) @ Q_B.T
    SB_neg_half = Q_B @ torch.diag(evals_B.rsqrt()) @ Q_B.T
    # Inner: SB^{1/2} S_A SB^{1/2}, then square root.
    inner = SB_half @ S_A_d @ SB_half
    inner = 0.5 * (inner + inner.T)
    evals_in, Q_in = torch.linalg.eigh(inner)
    evals_in = evals_in.clamp_min(0.0)
    inner_half = Q_in @ torch.diag(evals_in.sqrt()) @ Q_in.T
    # P = ρ^{-1/2} · SB^{-1/2} · inner_half · SB^{-1/2}.
    P = (rho ** -0.5) * (SB_neg_half @ inner_half @ SB_neg_half)
    P = 0.5 * (P + P.T)  # symmetrize
    # R = Cholesky factor of P (R R^T = P).
    P_reg = P + (eps * float(P.diag().mean().clamp_min(1e-30).item())) * torch.eye(r, device=P.device, dtype=P.dtype)
    try:
        R = torch.linalg.cholesky(P_reg)
    except torch._C._LinAlgError:
        # Fallback: matrix square root via eigh.
        evals_P, Q_P = torch.linalg.eigh(P_reg)
        evals_P = evals_P.clamp_min(eps_B)
        R = Q_P @ torch.diag(evals_P.sqrt()) @ Q_P.T
    # Apply: B' = B R,  A' = R^{-1} A.
    B_new = B_f @ R
    A_new = torch.linalg.solve_triangular(R, A_f, upper=False) if R.is_contiguous() else torch.linalg.solve(R, A_f)
    # Cast back to original dtypes / devices.
    return A_new.to(dtype=A.dtype, device=A.device), B_new.to(dtype=B.dtype, device=B.device)


def _factor_essentially_zero(X, eps=1e-12):
    """Detect the *initialization-zero* boundary case (PEFT default zeros B).

    NOT a general "poorly-conditioned" check — that is what the small δI
    regularization in `spdify` already handles inside the joint solver. We
    only branch out of the joint solver at the genuine boundary: a factor
    that is literally zero (or near machine epsilon thereof). Mid-training
    spectral collapse, where a real singular value drifts toward zero, is
    NOT this case — the ½-approximation guarantee for the joint Case 3
    problem still holds for those steps; only the QR for B = 0 is undefined.
    """
    if X.numel() == 0:
        return True
    return float(X.norm().item()) < eps * (X.numel() ** 0.5)


def _zero_B_fallback(A, B, G_A, G_B, lr, *, delta=1e-6, core_scale="squared_penalty"):
    """Bootstrap fallback when B is (near-)zero / rank-deficient (PEFT's
    default LoRA init), violating the Section 1 standing assumption.

    At B = 0: the tangent constraint ‖B ΔA + ΔB A‖_2 ≤ λ collapses to
    ‖ΔB A‖_2 ≤ λ, and the linear cost reduces to ⟨G_B, ΔB⟩ (since
    G_A = B^T (·) = 0). This is exactly Case 2 (one-factor restriction)
    of polar_product/theory.md, with closed-form
        ΔB = -λ · polar(G_B U_R Σ_R^{-1}) · Σ_R^{-1} U_R^T,
    where A = U_R Σ_R V_R^T (compact SVD). Plain Muon polar(G_B) misses
    the A-spectrum preconditioner; this form preserves it.

    Symmetric case (A near-zero, B full-rank) is unusual under standard
    PEFT init but handled by the (A ↔ B^T) transpose symmetry of the
    construction — we apply Case 2 on B if A is degenerate, else
    Case 2 on A.
    """
    A_f = A.float()
    B_f = B.float()
    GA_f = G_A.float()
    GB_f = G_B.float()
    nan = float("nan")
    # Pick which side is the boundary case.
    A_def = _factor_essentially_zero(A_f)
    B_def = _factor_essentially_zero(B_f)

    if B_def and not A_def:
        # B = 0, A full-rank: Case 2 on B.  A = U_R Σ_R V_R^T (compact SVD).
        U_R, S_R, _ = torch.linalg.svd(A_f, full_matrices=False)
        S_clamp = S_R.clamp_min(delta)
        X = (GB_f @ U_R) / S_clamp.unsqueeze(0)        # G_B U_R Σ_R^{-1}, (m, r)
        Up, _, Vhp = torch.linalg.svd(X, full_matrices=False)
        P = Up @ Vhp                                    # polar(G_B U_R Σ_R^{-1})
        # ΔB = -lr · P · Σ_R^{-1} · U_R^T
        scale = (-lr) if core_scale == "constrained" else (-lr * float(X.norm().item() + 1e-30))
        # squared_penalty form: scale by ‖X‖_*. Approximate via Frobenius
        # is not exact; use nuclear via svdvals.
        if core_scale == "squared_penalty":
            scale = -lr * float(torch.linalg.svdvals(X).sum().item())
        dB = scale * (P / S_clamp.unsqueeze(0)) @ U_R.T
        dA = A_f.new_zeros(A_f.shape)
    elif A_def and not B_def:
        # A = 0, B full-rank: Case 2 on A by symmetry. B = U_L Σ_L V_L^T.
        U_L, S_L, Vh_L = torch.linalg.svd(B_f, full_matrices=False)
        S_clamp = S_L.clamp_min(delta)
        # ΔA = -lr · Σ_L^{-1} V_L^T · polar(V_L Σ_L^{-1} V_L^T G_A)
        # Equivalently use (B^T B)^{-1/2} preconditioner symmetric to Case 2.
        # Y = V_L Σ_L^{-1} V_L^T G_A, (r, n).
        VL = Vh_L.T
        Y = VL @ ((VL.T @ GA_f) / S_clamp.unsqueeze(1))
        Up, _, Vhp = torch.linalg.svd(Y, full_matrices=False)
        P = Up @ Vhp
        if core_scale == "squared_penalty":
            scale = -lr * float(torch.linalg.svdvals(Y).sum().item())
        else:
            scale = -lr
        dA = scale * VL @ ((VL.T @ P) / S_clamp.unsqueeze(1))
        dB = B_f.new_zeros(B_f.shape)
    else:
        # Both degenerate (A=0 AND B=0) or other pathological case.
        # No useful gradient signal — leave both unchanged this step.
        dA = A_f.new_zeros(A_f.shape)
        dB = B_f.new_zeros(B_f.shape)

    certs = {"gamma": nan, "nuc": float(GB_f.norm().item()),
             "LB": nan, "UB": nan, "relgap": nan,
             "align_inst": nan, "s_active": 0, "t_active": 0,
             "compat": nan, "fallback": 1.0}
    # Attach factor diagnostics in fallback path too — the gauge-imbalance
    # story starts at step 0, and tracking ‖B‖_F's bootstrap from zero is
    # important for the open gauge sub-problem.
    _attach_factor_diagnostics(certs, A_f, B_f, None, dA, dB)
    return dA, dB, certs, None


def _polar_coupled_core_step(
    A, B, G_A, G_B, lr, *,
    delta=1e-6,
    core_scale="squared_penalty",
    core_norm="operator",
    sv_tol=1e-5,
    gauge="min-frobenius",
    rho=None,
    pre_polar_normalize=None,
):
    """Variant 1 entry point: build active core, polar+lift on Ĥ.
    Returns (dA, dB, certs, bases) — bases enables variant-2 reuse.
    """
    A_f = A.float()
    B_f = B.float()
    GA_f = G_A.float()
    GB_f = G_B.float()
    if _factor_essentially_zero(B_f) or _factor_essentially_zero(A_f):
        return _zero_B_fallback(A, B, G_A, G_B, lr, delta=delta, core_scale=core_scale)
    bases = _build_active_core(A_f, B_f, GA_f, GB_f, delta=delta, sv_tol=sv_tol)
    H_hat = bases["H_hat"]
    r = A_f.shape[0]
    dA, dB, certs = _polar_coupled_core_lift(
        H_hat, bases, lr, r,
        core_scale=core_scale, core_norm=core_norm, delta=delta,
        H_hat_for_align=H_hat,
        gauge=gauge, A_for_gauge=A_f, B_for_gauge=B_f, rho=rho,
        pre_polar_normalize=pre_polar_normalize,
    )
    certs["compat"] = bases["compat"]
    _attach_factor_diagnostics(certs, A_f, B_f, bases, dA, dB)
    return dA, dB, certs, bases


def _attach_factor_diagnostics(certs, A_f, B_f, bases, dA, dB):
    """Add factor-shape diagnostics to certs dict for gauge-imbalance analysis.

    See docs/notes/polar_product/theory.md "Open sub-problem: gauge choice
    under asymmetric LoRA initialization" — the empirical anchors for any
    gauge candidate are:
      - imbalance residual ‖AA^T − ρ B^T B‖_F / (‖AA^T‖_F + ρ‖B^T B‖_F + ε)
        with ρ = r/m (iLoRA's invariant; primary metric)
      - ratio_dA_dB = ‖dA‖_F / ‖dB‖_F (secondary; min-Frobenius gives 50-100)
      - σ_min(A), σ_min(B), ‖A‖_F, ‖B‖_F trajectories (B-growth check)
    """
    try:
        sv_A = torch.linalg.svdvals(A_f)
        sv_B = torch.linalg.svdvals(B_f)
        nA = float(A_f.norm().item())
        nB = float(B_f.norm().item())
        sigmin_A = float(sv_A.min().item()) if sv_A.numel() > 0 else float('nan')
        sigmin_B = float(sv_B.min().item()) if sv_B.numel() > 0 else float('nan')
        sigmax_A = float(sv_A.max().item()) if sv_A.numel() > 0 else float('nan')
        sigmax_B = float(sv_B.max().item()) if sv_B.numel() > 0 else float('nan')
        certs["norm_A"] = nA
        certs["norm_B"] = nB
        certs["sigmin_A"] = sigmin_A
        certs["sigmin_B"] = sigmin_B
        certs["sigmin_BA_ratio"] = (sigmin_B / sigmin_A) if sigmin_A > 1e-30 else float('nan')
        certs["sigmax_BA_ratio"] = (sigmax_B / sigmax_A) if sigmax_A > 1e-30 else float('nan')
        certs["cond_A"] = (sigmax_A / sigmin_A) if sigmin_A > 1e-30 else float('nan')
        certs["cond_B"] = (sigmax_B / sigmin_B) if sigmin_B > 1e-30 else float('nan')
        nda = float(dA.norm().item())
        ndb = float(dB.norm().item())
        certs["ratio_dA_dB"] = (nda / ndb) if ndb > 1e-30 else float('nan')
        # iLoRA imbalance residual (primary diagnostic; Gu et al. NeurIPS 2024,
        # Corollary 1: μ_1 = O(r/m) where m = d_out).
        # I = AA^T - ρ B^T B, ρ = r/m.
        r, n = A_f.shape
        m = B_f.shape[0]
        rho = r / m if m > 0 else 1.0
        AAT = A_f @ A_f.T          # (r, r)
        BTB = B_f.T @ B_f          # (r, r)
        I = AAT - rho * BTB
        num = float(I.norm().item())
        den = float(AAT.norm().item()) + rho * float(BTB.norm().item()) + 1e-30
        certs["imbalance_residual"] = num / den
        certs["rho_target"] = rho
    except (torch._C._LinAlgError, RuntimeError):
        for k in ("norm_A", "norm_B", "sigmin_A", "sigmin_B",
                  "sigmin_BA_ratio", "sigmax_BA_ratio", "cond_A", "cond_B",
                  "ratio_dA_dB", "imbalance_residual", "rho_target"):
            certs[k] = float('nan')


class PolarCoupledCoreLoRA(Optimizer):
    """Variant 1 of docs/notes/polar_product/theory.md Section 6 ladder.

    Pure projected-quotient-polar update on raw factor gradients. No Adam,
    no momentum: this is the clean variational baseline for the joint
    operator-norm LoRA problem (Case 3 of polar_product/theory.md).

    Certificates logged: γ ∈ [1, 2], ‖Ĥ‖_*, LB = ‖Ĥ‖_*/γ, UB = ‖Ĥ‖_*,
    relgap = 1 − 1/γ ∈ [0, 0.5], compat (gradient-compatibility violation;
    near machine epsilon for raw factor gradients).
    """

    def __init__(self, model, lr=2e-4, delta=1e-6, adapter_name=None,
                 core_scale="squared_penalty",
                 gauge="min-frobenius", rho=None,
                 state_rebalance=False, rebalance_every=1,
                 pre_polar_normalize=None,
                 log_basic_diagnostics=False, log_heavy_diagnostics=False, diagnostics_every=20):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.core_scale = core_scale
        self.gauge = gauge
        self.rho = rho
        self.state_rebalance = state_rebalance
        self.rebalance_every = rebalance_every
        self.pre_polar_normalize = pre_polar_normalize
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every
        self.pair_state = {i: {"step": 0} for i in range(len(pairs))}

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        diag_records = [] if self.log_basic_diagnostics else None

        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for PolarCoupledCoreLoRA update.")
            state = self.pair_state[i]
            state["step"] += 1

            dA, dB, certs, _ = _polar_coupled_core_step(
                A, B, A.grad, B.grad, lr,
                delta=self.delta,
                core_scale=self.core_scale,
                core_norm="operator",
                gauge=self.gauge,
                rho=self.rho,
                pre_polar_normalize=self.pre_polar_normalize,
            )
            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()

            # Post-step state-gauge rebalance: (A, B) ← (R^{-1} A, B R) such
            # that A A^T ≈ ρ B^T B. Preserves B A exactly. See
            # docs/notes/polar_product/theory.md "Open sub-problem" section.
            if (self.state_rebalance
                    and state["step"] % self.rebalance_every == 0
                    and not _factor_essentially_zero(B.detach().float())):
                A_new, B_new = _rebalance_state(A.detach(), B.detach(),
                                                 rho=self.rho, eps=self.delta)
                A.data.copy_(A_new)
                B.data.copy_(B_new)

            if self.log_basic_diagnostics:
                rec = {k: float(v) for k, v in certs.items() if isinstance(v, (int, float))}
                rec["norm_dA"] = float(dA.norm().item())
                rec["norm_dB"] = float(dB.norm().item())
                diag_records.append(rec)

        if self.log_basic_diagnostics and diag_records:
            step_count = self.pair_state[0]["step"]
            if step_count % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count, diag_records)


class PolarCoupledCoreFactorAdamLoRA(Optimizer):
    """Rung-6 ablation: factor-space Adam preconditioning + projected-quotient-polar core solver.

    Picard's adam-polar-product-lora-coupled runs Adam-EMA on factor gradients
    G_A, G_B before its spectral-product step. This class does the SAME factor-Adam
    preconditioning but feeds u_A, u_B into our exact-KKT projected-quotient-polar
    core solver instead of Picard iteration.

    Tests whether (a) factor-space adaptivity is the ingredient Picard wins on,
    and (b) given factor-Adam, our solver outperforms Picard's iteration.

    Compatibility note: factor-Adam breaks the gradient-compatibility identity
    B^T G_B = G_A A^T (u_A and u_B are normalized in different feature frames).
    The core construction's (C_L + C_R)/2 averaging projects back to the
    compatible subspace; cost shows up as compat > 0 in diagnostics. Per
    docs/notes/polar_product/theory.md Section 6 this is "ablation only";
    we run the ablation because Picard's empirical win contradicts the doc's
    a priori reasoning.
    """

    def __init__(self, model, lr=2e-4, delta=1e-6, adapter_name=None,
                 betas=(0.9, 0.999), eps=1e-8,
                 core_scale="squared_penalty",
                 gauge="min-frobenius", rho=None,
                 state_rebalance=False, rebalance_every=1,
                 log_basic_diagnostics=False, log_heavy_diagnostics=False, diagnostics_every=20):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.core_scale = core_scale
        self.gauge = gauge
        self.rho = rho
        self.state_rebalance = state_rebalance
        self.rebalance_every = rebalance_every
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every
        self.pair_state = {}
        for i, (A, B) in enumerate(pairs):
            self.pair_state[i] = {
                "step": 0,
                "m_A": torch.zeros_like(A, dtype=torch.float32),
                "v_A": torch.zeros_like(A, dtype=torch.float32),
                "m_B": torch.zeros_like(B, dtype=torch.float32),
                "v_B": torch.zeros_like(B, dtype=torch.float32),
            }

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        diag_records = [] if self.log_basic_diagnostics else None

        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for PolarCoupledCoreFactorAdamLoRA update.")
            state = self.pair_state[i]
            state["step"] += 1
            t = state["step"]

            gA = A.grad.float()
            gB = B.grad.float()
            state["m_A"].mul_(self.beta1).add_(gA, alpha=1 - self.beta1)
            state["v_A"].mul_(self.beta2).addcmul_(gA, gA, value=1 - self.beta2)
            state["m_B"].mul_(self.beta1).add_(gB, alpha=1 - self.beta1)
            state["v_B"].mul_(self.beta2).addcmul_(gB, gB, value=1 - self.beta2)

            bc1 = 1 - self.beta1 ** t
            bc2 = 1 - self.beta2 ** t
            m_hat_A = state["m_A"] / bc1
            v_hat_A = state["v_A"] / bc2
            m_hat_B = state["m_B"] / bc1
            v_hat_B = state["v_B"] / bc2
            u_A = m_hat_A / (v_hat_A.sqrt() + self.eps)
            u_B = m_hat_B / (v_hat_B.sqrt() + self.eps)

            dA, dB, certs, _ = _polar_coupled_core_step(
                A, B, u_A, u_B, lr,
                delta=self.delta,
                core_scale=self.core_scale,
                core_norm="operator",
                gauge=self.gauge,
                rho=self.rho,
                pre_polar_normalize=None,
            )
            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()

            if (self.state_rebalance
                    and t % self.rebalance_every == 0
                    and not _factor_essentially_zero(B.detach().float())):
                A_new, B_new = _rebalance_state(A.detach(), B.detach(),
                                                 rho=self.rho, eps=self.delta)
                A.data.copy_(A_new)
                B.data.copy_(B_new)

            if self.log_basic_diagnostics:
                rec = {k: float(v) for k, v in certs.items() if isinstance(v, (int, float))}
                rec["norm_dA"] = float(dA.norm().item())
                rec["norm_dB"] = float(dB.norm().item())
                rec["norm_gA"] = float(gA.norm().item())
                rec["norm_gB"] = float(gB.norm().item())
                rec["norm_uA"] = float(u_A.norm().item())
                rec["norm_uB"] = float(u_B.norm().item())
                diag_records.append(rec)

        if self.log_basic_diagnostics and diag_records:
            step_count = self.pair_state[0]["step"]
            if step_count % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count, diag_records)


class MuonCoupledCoreLoRA(Optimizer):
    """Variant 2 of the Section 6 ladder: variant 1 + transported core
    momentum, mirroring canonical Muon (~/modded-nanogpt/train_gpt.py:170+).

    Each step:
      1. Build the active core Ĥ_t and bases (Q_L, U), (Q_R, V).
      2. Transport the previous EMA M_{t-1} onto current bases:
             M_transported = T_L · M_{t-1} · T_R^T
         where T_L = U_cur^T U_prev, T_R = V_cur^T V_prev.
      3. EMA update (no bias correction — matches canonical Muon):
             M_t = β · Π(M_transported) + (1 − β) · Ĥ_t
      4. Nesterov lookahead in core space:
             M_step = (1 − β) · Ĥ_t + β · M_t
      5. Run projected quotient polar on M_step, lift back via Sylvester.
      6. Save M_t (EMA, NOT M_step) for next-step transport.

    The non-bias-corrected EMA gives a small step-1 magnitude
    (~(1−β)·grad with the lookahead, ~0.10·grad at β=0.95), which is the
    Muon-typical "build up momentum gradually" behavior. Adam-style bc
    would inflate step 1 by 1/(1−β)=20×, which causes divergence at
    moderate lr — empirically observed and removed here.
    """

    def __init__(self, model, lr=2e-4, delta=1e-6, adapter_name=None,
                 beta1=0.95,
                 core_scale="squared_penalty",
                 gauge="min-frobenius", rho=None,
                 state_rebalance=False, rebalance_every=1,
                 pre_polar_normalize=None,
                 log_basic_diagnostics=False, log_heavy_diagnostics=False, diagnostics_every=20):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.beta1 = beta1
        self.core_scale = core_scale
        self.gauge = gauge
        self.rho = rho
        self.state_rebalance = state_rebalance
        self.rebalance_every = rebalance_every
        self.pre_polar_normalize = pre_polar_normalize
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every
        self.pair_state = {i: {"step": 0,
                               "M_prev": None,
                               "U_prev": None,
                               "V_prev": None}
                           for i in range(len(pairs))}

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        diag_records = [] if self.log_basic_diagnostics else None

        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for MuonCoupledCoreLoRA update.")
            state = self.pair_state[i]
            state["step"] += 1
            t_step = state["step"]

            A_f = A.float()
            B_f = B.float()
            GA_f = A.grad.float()
            GB_f = B.grad.float()
            # Initialization-zero boundary case (Section 1 standing
            # assumption); see _polar_coupled_core_step for context.
            if _factor_essentially_zero(B_f) or _factor_essentially_zero(A_f):
                dA_fb, dB_fb, certs_fb, _ = _zero_B_fallback(
                    A, B, A.grad, B.grad, lr, delta=self.delta,
                    core_scale=self.core_scale,
                )
                A.add_(dA_fb.to(dtype=A.dtype, device=A.device))
                B.add_(dB_fb.to(dtype=B.dtype, device=B.device))
                A.grad.zero_()
                B.grad.zero_()
                if self.log_basic_diagnostics:
                    rec = {k: float(v) for k, v in certs_fb.items() if isinstance(v, (int, float))}
                    rec["norm_dA"] = float(dA_fb.norm().item())
                    rec["norm_dB"] = float(dB_fb.norm().item())
                    rec["transport_residual"] = float("nan")
                    rec["align_mom"] = float("nan")
                    diag_records.append(rec)
                continue
            bases = _build_active_core(A_f, B_f, GA_f, GB_f, delta=self.delta)
            H_hat = bases["H_hat"]
            r = A_f.shape[0]
            tt = bases["t"]
            ss = bases["s"]
            U_cur = torch.cat([bases["Q_L"], bases["U"]], dim=1) if tt > 0 else bases["Q_L"]
            V_cur = torch.cat([bases["Q_R"], bases["V"]], dim=1) if ss > 0 else bases["Q_R"]

            # EMA in core space, mirroring canonical Muon (no bias correction).
            transport_residual = float("nan")
            if state["M_prev"] is None or t_step == 1:
                # First-ever non-fallback step: M_prev = 0 ⇒ M_t = (1-β)·H_hat.
                M_t = (1.0 - self.beta1) * H_hat
            else:
                T_L = U_cur.T @ state["U_prev"]
                T_R = V_cur.T @ state["V_prev"]
                M_transported = T_L @ state["M_prev"] @ T_R.T
                M_transported = _project_zero_22(M_transported, r)
                M_t = self.beta1 * M_transported + (1.0 - self.beta1) * H_hat
                den = M_transported.norm().item() + 1e-30
                transport_residual = float((M_t - M_transported).norm().item() / den)

            # Nesterov lookahead in core space (canonical Muon: g = (1-β)·grad + β·mb).
            M_step = (1.0 - self.beta1) * H_hat + self.beta1 * M_t

            dA, dB, certs = _polar_coupled_core_lift(
                M_step, bases, lr, r,
                core_scale=self.core_scale, core_norm="operator",
                delta=self.delta, H_hat_for_align=H_hat,
                gauge=self.gauge, A_for_gauge=A_f, B_for_gauge=B_f, rho=self.rho,
                pre_polar_normalize=self.pre_polar_normalize,
            )
            certs["compat"] = bases["compat"]
            _attach_factor_diagnostics(certs, A_f, B_f, bases, dA, dB)
            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()

            # Save core EMA state for next-step transport. May be invalidated
            # by post-step rebalance below.
            state["M_prev"] = M_t
            state["U_prev"] = U_cur
            state["V_prev"] = V_cur

            # Post-step state-gauge rebalance (variant 2: bases change
            # discontinuously, so reset transported core EMA after rebalance).
            if (self.state_rebalance
                    and state["step"] % self.rebalance_every == 0
                    and not _factor_essentially_zero(B.detach().float())):
                A_new, B_new = _rebalance_state(A.detach(), B.detach(),
                                                 rho=self.rho, eps=self.delta)
                A.data.copy_(A_new)
                B.data.copy_(B_new)
                state["M_prev"] = None
                state["U_prev"] = None
                state["V_prev"] = None

            if self.log_basic_diagnostics:
                rec = {k: float(v) for k, v in certs.items() if isinstance(v, (int, float))}
                rec["norm_dA"] = float(dA.norm().item())
                rec["norm_dB"] = float(dB.norm().item())
                rec["transport_residual"] = transport_residual
                rec["align_mom"] = certs["LB"]
                diag_records.append(rec)

        if self.log_basic_diagnostics and diag_records:
            step_count = self.pair_state[0]["step"]
            if step_count % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count, diag_records)


class MuonRMSCoupledCoreLoRA(Optimizer):
    """Variant 3 of the Section 6 ladder: variant 2 + scalar RMS magnitude
    normalization. Adam-style "step magnitude ≈ lr regardless of grad state"
    behavior, without the per-coordinate diagonal that breaks gradient
    compatibility.

    Per-pair scalar second moment of τ̂ (= ‖core_obj‖_*/γ — the achieved
    primal value, equivalent to ‖Ĥ_t‖_F² up to a constant per the doc):
        s_t = β₂ · s_{t-1} + (1 − β₂) · τ̂_t²
        s_hat = s_t / (1 − β₂^t)               (Adam-style bias correction)
        Z_upd = −(lr / (√s_hat + ε)) · τ̂_t · Z_+
    At equilibrium with `s_hat ≈ τ̂_t²`, the spectral norm of Z_upd is ≈ lr,
    matching AdamW's per-coordinate-magnitude invariance to grad scale.

    This addresses the magnitude collapse observed in variant 2: when
    momentum averages out the core covector, ‖M_step‖_* shrinks but s_t
    tracks it, so the outer scale grows to compensate.

    Built on top of variant 2's transported core EMA + Nesterov lookahead
    (canonical Muon, no bc on the EMA itself — bias correction is only on
    the scalar RMS, mirroring Adam's β₂ branch).
    """

    def __init__(self, model, lr=2e-4, delta=1e-6, adapter_name=None,
                 beta1=0.95, beta2=0.999, eps=1e-8,
                 log_basic_diagnostics=False, log_heavy_diagnostics=False, diagnostics_every=20):
        pairs = collect_lora_pairs(model, adapter_name)
        if not pairs:
            raise ValueError("No LoRA (A,B) tensors found on model.")
        params = [p for A, B in pairs for p in (A, B)]
        super().__init__([{"params": params, "lr": lr}], {})
        self.pairs = pairs
        self.delta = delta
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.log_basic_diagnostics = bool(log_basic_diagnostics)
        self.log_heavy_diagnostics = bool(log_heavy_diagnostics)
        self.diagnostics_every = diagnostics_every
        self.pair_state = {i: {"step": 0,
                               "M_prev": None,
                               "U_prev": None,
                               "V_prev": None,
                               "s": 0.0}
                           for i in range(len(pairs))}

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            with torch.enable_grad():
                closure()
        lr = self.param_groups[0]["lr"]
        diag_records = [] if self.log_basic_diagnostics else None

        for i, (A, B) in enumerate(self.pairs):
            if A.grad is None or B.grad is None:
                raise ValueError("Gradients are required for MuonRMSCoupledCoreLoRA update.")
            state = self.pair_state[i]
            state["step"] += 1
            t_step = state["step"]

            A_f = A.float()
            B_f = B.float()
            GA_f = A.grad.float()
            GB_f = B.grad.float()
            # Initialization-zero boundary case (Section 1 standing assumption).
            if _factor_essentially_zero(B_f) or _factor_essentially_zero(A_f):
                dA_fb, dB_fb, certs_fb, _ = _zero_B_fallback(
                    A, B, A.grad, B.grad, lr, delta=self.delta,
                    core_scale="constrained",  # boundary case has no τ̂ history yet
                )
                A.add_(dA_fb.to(dtype=A.dtype, device=A.device))
                B.add_(dB_fb.to(dtype=B.dtype, device=B.device))
                A.grad.zero_()
                B.grad.zero_()
                if self.log_basic_diagnostics:
                    rec = {k: float(v) for k, v in certs_fb.items() if isinstance(v, (int, float))}
                    rec["norm_dA"] = float(dA_fb.norm().item())
                    rec["norm_dB"] = float(dB_fb.norm().item())
                    rec["s_rms"] = float(state["s"])
                    rec["lr_eff"] = lr
                    diag_records.append(rec)
                continue

            bases = _build_active_core(A_f, B_f, GA_f, GB_f, delta=self.delta)
            H_hat = bases["H_hat"]
            r = A_f.shape[0]
            tt, ss = bases["t"], bases["s"]
            U_cur = torch.cat([bases["Q_L"], bases["U"]], dim=1) if tt > 0 else bases["Q_L"]
            V_cur = torch.cat([bases["Q_R"], bases["V"]], dim=1) if ss > 0 else bases["Q_R"]

            # Variant 2's EMA + Nesterov (canonical Muon, no bc on the EMA).
            transport_residual = float("nan")
            if state["M_prev"] is None or t_step == 1:
                M_t = (1.0 - self.beta1) * H_hat
            else:
                T_L = U_cur.T @ state["U_prev"]
                T_R = V_cur.T @ state["V_prev"]
                M_transported = T_L @ state["M_prev"] @ T_R.T
                M_transported = _project_zero_22(M_transported, r)
                M_t = self.beta1 * M_transported + (1.0 - self.beta1) * H_hat
                den = M_transported.norm().item() + 1e-30
                transport_residual = float((M_t - M_transported).norm().item() / den)
            M_step = (1.0 - self.beta1) * H_hat + self.beta1 * M_t

            # Compute τ̂ for THIS step's M_step (used both as the polar magnitude
            # and as the s_t accumulator input).
            P, sv = _polar_via_svd(M_step)
            nuc = float(sv.sum().item())
            R_proj = _project_zero_22(P, r)
            gamma_sv = torch.linalg.svdvals(R_proj)
            gamma = float(gamma_sv[0].item()) if gamma_sv.numel() > 0 else 0.0
            tau_hat = (nuc / gamma) if gamma > 1e-12 else 0.0

            # Scalar RMS update (Adam-style bias correction on β₂).
            state["s"] = self.beta2 * state["s"] + (1.0 - self.beta2) * (tau_hat * tau_hat)
            bc2 = 1.0 - self.beta2 ** t_step
            s_hat = state["s"] / bc2
            lr_eff = lr / (s_hat ** 0.5 + self.eps)

            # Apply step. Use the lift via _polar_coupled_core_lift with
            # the effective lr; squared-penalty form gives Z_upd = -lr_eff·τ̂·Z_+
            # whose spectral norm at equilibrium is ≈ lr (since lr_eff·τ̂ → lr).
            dA, dB, certs = _polar_coupled_core_lift(
                M_step, bases, lr_eff, r,
                core_scale="squared_penalty", core_norm="operator",
                delta=self.delta, H_hat_for_align=H_hat,
            )
            certs["compat"] = bases["compat"]
            _attach_factor_diagnostics(certs, A_f, B_f, bases, dA, dB)
            A.add_(dA.to(dtype=A.dtype, device=A.device))
            B.add_(dB.to(dtype=B.dtype, device=B.device))
            A.grad.zero_()
            B.grad.zero_()

            state["M_prev"] = M_t
            state["U_prev"] = U_cur
            state["V_prev"] = V_cur

            if self.log_basic_diagnostics:
                rec = {k: float(v) for k, v in certs.items() if isinstance(v, (int, float))}
                rec["compat"] = bases["compat"]
                rec["norm_dA"] = float(dA.norm().item())
                rec["norm_dB"] = float(dB.norm().item())
                rec["transport_residual"] = transport_residual
                rec["align_mom"] = certs["LB"]
                rec["s_rms"] = float(state["s"])
                rec["lr_eff"] = lr_eff
                rec["tau_step"] = tau_hat
                diag_records.append(rec)

        if self.log_basic_diagnostics and diag_records:
            step_count = self.pair_state[0]["step"]
            if step_count % self.diagnostics_every == 0:
                _emit_optim_diagnostics(step_count, diag_records)


def build_optimizer(
    model,
    optimizer_type: str,
    lr: float,
    weight_decay: float = 0.0,
    scaled_metric: bool = False,
    lora_plus_multiplier: float = 1.0,
    targets=None,
    svd_rank: int | None = None,
    svd_niter: int = 4,
    precond_gamma: float = 0.5,
    precond_ema_beta: float = 0.99,
    precond_delta: float = 1e-6,
    curvature_whitening: bool = False,
    curvature_beta: float = 0.99,
    log_non_finite: bool = False,
    log_non_finite_start_step: int = 1,
    debug_optimizer_state: bool = False,
    debug_optimizer_state_every: int = 1,
    debug_optimizer_state_start_step: int = 1,
    debug_snapshot_dir: str | None = None,
    debug_snapshot_limit: int = 8,
    debug_abort_on_non_finite: bool = False,
    psi_inner_iters: int = 1,
    psi_momentum: float = 0.9,
    psi_rho: float = 0.01,
    psi_momentum_rank: int | None = None,
    galore_update_proj_gap: int = 200,
    galore_scale: float = 0.25,
    muon_ns_steps: int = 5,
    muon_alpha: int = 16,
    muon_rank: int = 16,
    log_basic_diagnostics: bool = False,
    log_heavy_diagnostics: bool = False,
    optim_diagnostics_every: int = 20,
    precond_refresh_every: int = 1,
    basis_refresh_every: int = 50,
    basis_max_dim=None,
    basis_min_dim=None,
    basis_freeze_spectrum: bool = False,
    basis_split_k: int = 0,
    basis_share=None,
    basis_sketch_rows: int = 0,
    basis_nystrom_cols: int = 0,
    basis_nystrom_whiten: bool = False,
    lowrank_rank: int | None = None,
    lowrank_oversample: int = 64,
    lowrank_refresh_every: int = 200,
    lowrank_live_spectrum: bool = False,
    lowrank_stagger: int = 1,
    lowrank_refresh_warmup: bool = False,
    lowrank_innovation: str = "off",
    lowrank_state: str = "compact",
    basis_rank_k: int = 0,
    dump_query_every: int = 0,
    dump_query_dir=None,
    dump_query_pairs=None,
    dump_stream_dir=None,
    # None = "use the optimizer class's family default" (curvature-whiten → eigh,
    # polar-product → higham). Spec forwarding omits precond_method when None, so a
    # caller that doesn't set it gets each family's correct default; an EXPLICIT
    # value (e.g. "gram_ns") now reaches the cw protagonist instead of being
    # silently dropped by the spec skip. See optim_specs.build_from_spec.
    precond_method: str | None = None,
    higham_iters: int = 10,
    picard_alpha: float = 1.0,
    htmuon_p: float | None = None,
    picard_iters_override: int | None = None,
    cw_picard_iters: int = 1,
    cw_nesterov: bool = False,
    cw_no_radius: bool = False,
    cw_no_diag_curv: bool = False,
    # What fills (C_B, C_A); None = inherit the optimizer spec's diag_metric. See
    # PRECOND_CHOICES and CurvatureWhitenLoRA.__init__.
    precond: str | None = None,
    freeze_factorwise_slots: bool = False,
    # How accurately the matrix sign is applied. Orthogonal to `precond`.
    msign: str = "full",
    cw_unpinned: bool = False,
    cw_solved_rho: bool = False,
    cw_fro_magnitude: bool = False,
    cw_merged_fro: bool = False,
    cw_merged_lora_scale: float = 1.0,
    cw_merged_keep_split: bool = False,
    head_split_msign: str = "off",
    head_block_base: str = "off",
    lowrank_floor_ref: str = "diag_max",
    lowrank_floor_pq_every: int = 1,
    cw_rside_whiten: str = "msign",
    lowrank_dside_power: float = 1.0,
    lowrank_refresh_core: str = "eigh",
    lowrank_sketch_stride: int = 1,
    lowrank_core_only: bool = False,
    msign_precision: str = "fp32",
    dimuon_msign: str = "vendored",
    cw_lowp_gemms: str = "",
    cw_fold_apply: bool = False,
    cw_mfro_gram_resync: int = 0,
    cw_mfro_s_every: int = 1,
    cw_stacked_state: bool = False,
    cw_momentum_dtype: str = "fp32",
    cw_step_fuse: str = "",
    cw_rebalance_every: int = 0,
    cw_rside_switch_step: int | None = None,
    cw_rside_estimator: str | None = None,
    cw_rside_direction: str | None = None,
    cw_rside_switch_kind: str = "both",
    cw_rside_ramp_steps: int = 0,
    cw_step_schedule: str | None = None,
    cw_factor_a: float = 0.0,
    cw_factor_b: float = 0.0,
    dms_split: str = "per_factor",
    dms_w: float = 0.5,
    dms_balance_gain: float = 1.0,
    rdinv_variant: str = "A",
    rdinv_delta: float | None = None,
    cw_metric_init: str = "1e-12",
    cw_center_stats: bool = False,
    dump_pre_polar_dir: str | None = None,
    dump_pre_polar_every: int = 0,
    dump_pre_polar_pairs: str | None = None,
    dump_pre_polar_max_pairs: int = 6,
    anderson_m: int = 0,
    anderson_reg: float = 1e-10,
    soap_beta: float = 0.95,
    soap_refresh_every: int = 1,
    polar_norm_dir: str = "frob",
    polar_sigma_power: float | None = None,
    polar_method: str = "ns",
    polar_core_remix_alpha: float = 0.0,
    ssc_c: float | None = None,
    ssc_nsteps: int = 10,
    ssc_kappa: float | None = None,
    ssc_kappa_refresh_every: int = 1,
    ssc_kappa_warmup_steps: int = 5,
    ssc_kappa_solver: str = "eigvalsh",
    ssc_kappa_bisect_iters: int = 3,
    ssc_kappa_cache_share_picard: bool = False,
    ssc_kappa_cache_ema_beta: float | None = None,
    ssc_kappa_bisect_mode: str = "sequential",
    ssc_kappa_bisect_nsteps_eval: int | None = None,
    ssc_kappa_cross_group_eigvalsh: bool = True,
    ssc_kappa_diagnose_eigvalsh: bool = False,
    ssc_kappa_diagnose_start_step: int = 1,
    ssc_kappa_diag_ema_beta: float | None = None,
    beta1: float = 0.9,
    beta2: float = 0.999,
    precond_delta_relative: bool = False,
    ns_form: str = "gram",
    higham_compute_dtype: str = "fp32",
):
    if optimizer_type not in OPTIMIZER_CHOICES:
        raise ValueError(
            f"Unsupported optimizer_type '{optimizer_type}'. "
            f"Expected one of: {', '.join(sorted(OPTIMIZER_CHOICES))}."
        )

    # Delegate to the single declarative builder (lora_playground/optim_specs).
    # build_optimizer's kwargs mirror OptimizerConfig 1:1, so the config IS the
    # forwarding surface: a dropped flag now requires a visible `fixed=` in the
    # optimizer's spec, not a hand-edited branch. The legacy ~1150-line if/elif
    # was retired after the 77/77 attr+step equivalence proof
    # (tests/test_optim_factory_equivalence.py).
    from .optim_config import OptimizerConfig, CONFIG_FIELDS
    from . import optim_specs
    _loc = locals()
    config = OptimizerConfig(**{k: _loc[k] for k in CONFIG_FIELDS if k in _loc})
    spec = optim_specs.REGISTRY[optimizer_type]
    target = targets if spec.takes_targets else model
    optimizer = optim_specs.build_from_spec(target, optimizer_type, config)
    if freeze_factorwise_slots and not (
            getattr(optimizer, "precond", None) == "factorwise"
            and getattr(optimizer, "freeze_factorwise_slots", False)):
        raise ValueError(
            "freeze_factorwise_slots requires a factorwise CurvatureWhitenLoRA optimizer.")
    return optimizer

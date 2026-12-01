"""Preconditioned sharpness and critical sharpness of polar-type LoRA optimizer steps.

Read `~/.claude/skills/optimizer-facts/eos_seos.md` first: both measures here see the DETERMINISTIC edge of
stability only (a single frozen linear map, or a single step on one fixed loss); neither detects the stochastic edge.

Frozen linear model (Dang, Wen, Malladi 2610.08975, App. G, eq. 52). Every supported optimizer applies, per LoRA factor
X (A: r x d_in, B: d_out x r),

    Delta_X = -s_X Psi_X(q_X),      Psi_X(q) = K_X^T msign(K_X q),

with q the momentum input to the map, K_X a linear map built from optimizer state frozen at the step, and s_X a
per-factor scalar (DiMuon's Frobenius normalisation lr*sqrt(r)*(r/32)^0.175/||d||_F; PoLoRA's
c*rho/sigma_max(W) with rho = lr/(c_A sigma_max(B) + c_B sigma_max(A))). Psi_X is the gradient of the convex
function ||K_X q||_* , so its Jacobian P_X = K_X^T P0(K_X q) K_X is symmetric PSD (P0 = D msign, nlalib.polar).

  DiMuon (third_party/dimuon.py):   K q = l * q * r^T  (diagonal momentum-energy conditioners of the PREVIOUS momentum,
                                     (energy/peak + damping)^-1/4), q = beta1 m_old + (1-beta1) g  (mu = beta1, omega = 1).
  PoLoRA / Nystrom (CurvatureWhitenLoRA product branch, LowRankCurvatureWhitenLoRA):
        A side: K q = C_B^-1/2 q D_Q^-1/2 R_A^-1/2,   B side: K q = R_B^-1/2 D_P^-1/2 q C_A^-1/2,
        R^-1/2 = I + U (K^-1/2 - I) U^T the rank-k Nystrom part (identity for kl-diag-polar-lora),
        q = b1 m_new + (1-b1) g with cw_nesterov (mu = omega = b1), else m_new / (1 - b1^t) (omega = 1).
  One-sided (precond="one-sided", C_B = C_A = I_r; e.g. kl-lowrank-polar-lora with lowrank_track="oi"):
        A side: K q = q D_A^-1/2 X_A,   B side: K q = X_B D_P^-1/2 q,   X = I + U (lam^-1/2 - 1) U^T,
        with (U, lam) exactly as `_lowrank_group` deploys them (oi tracker: lam = K / l, or K at level one under
        lowrank_track_level_one) and D^-1/2 = the step's `_rdinv_side` (the tracker's own oiD under a diag rule),
        both captured before the step.

FROZEN SCALARS (a choice): s_X is held at its value at the step and fitted from the applied update,
s_X = -<Delta_X, W_X>/||W_X||^2 with W_X = Psi_X(q_X). Freezing drops the derivative of the normalisation (a radial
projection), which would make P non-symmetric. The fit residual ||Delta + s W||/||Delta|| is reported: it validates the
reconstruction of Psi against the optimizer's own step.
Merged Frobenius rule (cw_merged_fro): the step is Delta_A = -s W_A/||W_A||_F, Delta_B = -s W_B/||W_B||_F with ONE
per-pair s = lr/||B dA + dB A||_F that depends on both factors' directions. Fitting one frozen scalar per factor
reproduces the step exactly (fit residual ~0) but drops the A-B coupling through s (and the derivative of each
1/||W_X||_F): the frozen map treats the factors as independently normalised. A per-pair scalar adds nothing at
first order: with s frozen, s_A = s/||W_A|| and s_B = s/||W_B|| are the fitted values, so it would change only the
bookkeeping, not P.

Stability. With eta P -> s P_X, the scalar mode of eigenvalue a of H~ = P^1/2 G P^1/2 (same nonzero spectrum as
P0^1/2 K G K^T P0^1/2, which is what is computed) is stable iff a < momentum_threshold(mu, omega). G is the
Gauss-Newton matrix of the token-mean cross entropy on fixed held-out contexts (nlalib.curvature.NetworkGN).

Critical sharpness (Kalra et al. 2601.16979, Def. 2.1), in units of the APPLIED step: c_crit = the smallest
multiplier c with L(theta0 + c Delta) > L(theta0) on the held-out contexts (exponential then binary search). The
step is at the deterministic edge along its own direction when c_crit ~ 1 (Kalra's eta lambda_c = 2/c_crit ~ 2).
The quadratic-model value is c_dir = 2 (-Delta.g) / (Delta^T G Delta).

Note: msign is 0-homogeneous, so P_X q_X = 0 and the applied step is NOT P q; there is no inequality between c_crit /
c_dir and lambda_1(H~) for these optimizers. The internal consistency checks are instead: (1) adjointness of K, K^T;
(2) the Rayleigh quotient of H~ at P0^1/2 K g_ho computed by two independent paths (full P with a JVP-only GN quad
form vs the P^1/2 sandwich with GN products); (3) lambda_1 >= that Rayleigh quotient; (4) closed-form P0 vs forward-mode
AD through the optimizer's implemented Polar Express.

Caveats. (a) P0 has eigenvalue 1/sigma_j on the complement of a non-square K q and 2/(sigma_i+sigma_j) on pairs, so
lambda_1(H~) is dominated by the smallest singular values of K q and is set by `damping` there; the linearization is
only valid for perturbations small against sigma_min(K q). A sign/polar step has bounded norm and cannot diverge, so
edge_ratio > 1 means linear instability of the frozen map (oscillation), not blow-up. (b) DiMuon's implemented 5-step
Polar Express is not msign (polar_out_relerr ~0.1, jvp_relerr ~0.4-0.6 on the smoke): its Jacobian has a radial part
that P0 sets to 0, so H~ describes the ideal-msign DiMuon. PoLoRA's 8-step Gram Polar Express matches P0 (jvp_relerr ~0).
"""
from __future__ import annotations

# SPLIT: select=GN contexts [0, n_gn); evaluate=noise contexts [n_gn, N)

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch


# ---------------------------------------------------------------------------------------------------------------
# Stability threshold of the frozen momentum recursion
# ---------------------------------------------------------------------------------------------------------------

def momentum_threshold(mu: float, omega: float) -> float:
    """Largest a (eigenvalue of the step-scaled preconditioned curvature) for which the scalar frozen recursion of
    Dang eq. (52),  n' = mu n + (1-mu) theta,  theta' = theta - a [omega n' + (1-omega) theta]  (n = m / lambda),
    is stable. Companion M(a) = [[1 - a(1 - omega mu), -a omega mu], [1 - mu, mu]]: trace T = 1 + mu - a(1 - omega mu),
    det D = mu (1 - a (1 - omega)). Jury: 1 - T + D = a (1 - mu) > 0; 1 + T + D > 0 <=> a < 2(1+mu)/(1+mu-2 omega mu);
    |D| < 1 <=> a < (1+mu)/(mu (1-omega)) when omega < 1. omega = 1 gives 2(1+mu)/(1-mu); mu = 0 gives 2."""
    if not (0.0 <= mu < 1.0 and 0.0 <= omega <= 1.0):
        raise ValueError("need 0 <= mu < 1 and 0 <= omega <= 1")
    a = 2.0 * (1.0 + mu) / (1.0 + mu - 2.0 * omega * mu)
    if omega < 1.0 and mu > 0.0:
        a = min(a, (1.0 + mu) / (mu * (1.0 - omega)))
    return a


def companion_radius(a: float, mu: float, omega: float) -> float:
    """Spectral radius of M(a) (for tests / brute-force checks)."""
    M = np.array([[1.0 - a * (1.0 - omega * mu), -a * omega * mu], [1.0 - mu, mu]])
    return float(np.abs(np.linalg.eigvals(M)).max())


# ---------------------------------------------------------------------------------------------------------------
# Generic line search (Kalra et al. critical learning rate, in multiples of a given step)
# ---------------------------------------------------------------------------------------------------------------

def critical_multiplier(loss_at, c0: float = 1.0, binary_steps: int = 4, max_doublings: int = 20):
    """Smallest c > 0 with loss_at(c) > loss_at(0) (exponential search from c0, then `binary_steps` bisections).
    Returns (c_crit, n_evals, loss0). c_crit = inf if no increase within c0 * 2^max_doublings."""
    L0 = loss_at(0.0)
    n = 1
    c = c0
    up = loss_at(c) > L0
    n += 1
    if up:
        hi = c
        lo = c / 2
        while loss_at(lo) > L0:
            n += 1
            hi, lo = lo, lo / 2
            if lo < c0 * 2.0 ** -max_doublings:
                return 0.0, n, L0
        n += 1
    else:
        lo = c
        hi = 2 * c
        k = 0
        while not (loss_at(hi) > L0):
            n += 1
            lo, hi = hi, 2 * hi
            k += 1
            if k >= max_doublings:
                return math.inf, n, L0
        n += 1
    for _ in range(binary_steps):
        mid = 0.5 * (lo + hi)
        n += 1
        if loss_at(mid) > L0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi), n, L0


# ---------------------------------------------------------------------------------------------------------------
# Frozen maps (capture at the step, before optimizer.step(); build after)
# ---------------------------------------------------------------------------------------------------------------

@dataclass
class FrozenMap:
    """Per-factor frozen map. Factor order: [A_0, B_0, A_1, B_1, ...] (the optimizer's pair order)."""
    kind: str
    params: list                      # live factor tensors
    theta0: list                      # fp32 clones at the step
    q: list                           # momentum input to the map, fp32
    k_in: list                        # per factor: E -> K E
    k_out: list                       # per factor: Z -> K^T Z
    polar: list                       # per factor: Z -> implemented msign(Z) (differentiable, fp32)
    mu: float
    omega: float
    scales: list = field(default_factory=list)    # fitted s_X
    fit_resid: list = field(default_factory=list)

    def direction(self, i, q=None):
        q = self.q[i] if q is None else q
        return self.k_out[i](self.polar[i](self.k_in[i](q)))


def _dimuon_types():
    from .third_party.dimuon import Dimuon
    return (Dimuon,)


def _polora_types():
    from .optim import CurvatureWhitenLoRA, LowRankCurvatureWhitenLoRA
    return (CurvatureWhitenLoRA, LowRankCurvatureWhitenLoRA)


def optimizer_kind(opt) -> str:
    if isinstance(opt, _dimuon_types()):
        return "dimuon"
    if type(opt) in _polora_types():
        return "polora"
    raise ValueError(f"precond_sharpness supports DiMuon and (Nystrom) PoLoRA only, got {type(opt).__name__}")


def _one_sided(opt) -> bool:
    """precond="one-sided" with the static r side (no switch / decoupled r side): C_B = C_A = I_r every step."""
    return opt.precond == "one-sided"


def _check_polora(opt):
    bad = []
    if opt.soap_v: bad.append("soap_v")
    if not opt.use_polar or opt.msign != "full": bad.append("use_polar/msign")
    if not opt.diag_metric or opt.precond not in ("product", "one-sided"):
        bad.append("precond not in (product, one-sided) with diag_metric")
    if getattr(opt, "cw_rside_switch_step", None) is not None or getattr(opt, "_rside_decoupled", False):
        bad.append("cw_rside_switch_step / decoupled r side")
    if _one_sided(opt):
        # the one-sided map reproduces the plain whiten -> msign -> unwhiten path (`_cw_apply_grouped`, non-fold)
        if getattr(opt, "_fold_on", False): bad.append("cw_fold_apply")
        if getattr(opt, "_hb_on", False): bad.append("head_block_base")
        if getattr(opt, "_rsw_on", False): bad.append("cw_rside_whiten != msign")
        if getattr(opt, "_lowp_parts", ()) or getattr(opt, "_fuse_parts", ()): bad.append("cw_lowp_gemms / cw_step_fuse")
        if any(getattr(opt, "_head_split_dim", ())): bad.append("head_split_msign")
        if getattr(opt, "msign_precision", "fp32") != "fp32": bad.append("msign_precision != fp32")
        if getattr(opt, "cw_merged_keep_split", False): bad.append("cw_merged_keep_split")
    # precond_method picks the r x r inverse-root algorithm; the one-sided branch forms no r x r whitener
    if not _one_sided(opt) and opt.precond_method != "gram_ns": bad.append("precond_method != gram_ns")
    if opt.cw_picard_iters != 1: bad.append("cw_picard_iters != 1")
    if opt.flat_outer: bad.append("flat_outer")
    if opt.polar_method != "polar_express": bad.append("polar_method != polar_express")
    if getattr(opt, "lowrank_innovation", "off") != "off": bad.append("lowrank_innovation")
    if getattr(opt, "cw_rebalance_every", 0): bad.append("cw_rebalance_every")
    if bad:
        raise ValueError("precond_sharpness: unsupported CurvatureWhitenLoRA branch: " + ", ".join(bad))


def _groups(pairs):
    from collections import defaultdict
    g = defaultdict(list)
    for i, (A, B) in enumerate(pairs):
        g[(A.shape[1], B.shape[0])].append(i)
    return list(g.values())


@torch.no_grad()
def capture(opt) -> dict:
    """Clone everything the step will read. Call after gradient clipping, before optimizer.step() (train.py's
    pre_step_callback). Reads only; mutates nothing the training trajectory depends on."""
    kind = optimizer_kind(opt)
    if kind == "dimuon":
        if len(opt.param_groups) != 1:
            raise ValueError("DiMuon capture expects one param group")
        ps = list(opt.param_groups[0]["params"])
        sd = opt.state_dtype
        return {
            "kind": kind, "params": ps,
            "theta0": [p.detach().float().clone() for p in ps],
            "grads": [p.grad.detach().to(sd).clone() for p in ps],
            "m_old": [opt.state[p]["momentum"].to(sd).clone() if "momentum" in opt.state[p]
                      else torch.zeros_like(p, dtype=sd) for p in ps],
            "beta1": float(opt.param_groups[0]["beta1"]), "damping": float(opt.damping),
            "precision": opt.precision,
        }
    _check_polora(opt)
    pairs = opt.pairs
    S = opt.pair_state
    ps = [x for pr in pairs for x in pr]
    cap = {
        "kind": kind, "params": ps,
        "theta0": [p.detach().float().clone() for p in ps],
        "grads": [p.grad.detach().float().clone() for p in ps],
        "state": [{k: S[i][k].detach().float().clone() for k in ("m_A", "m_B", "Q", "P")} | {"step": int(S[i]["step"])}
                  for i in range(len(pairs))],
        "lowrank": {},
    }
    if hasattr(opt, "lowrank_rank"):
        if not hasattr(opt, "_lr_cache"):
            opt._lr_cache = {}
        for idxs in _groups(pairs):
            lr = opt._lowrank_group(idxs)
            if lr is not None:
                cap["lowrank"][tuple(idxs)] = {s: tuple(t.detach().float().clone() for t in v) for s, v in lr.items()}
    if _one_sided(opt):
        # The d-side diagonals the one-sided step applies (`_cw_apply_grouped`: `_rdinv_side` then `_dside_diag`).
        # They read live state (the oi tracker's own oiD under lowrank_track_diag), so they are formed here, before
        # the step moves it; Q / P are the pre-step (stale-by-one) EMAs the step reads.
        cap["dside"] = {}
        for idxs in _groups(pairs):
            Q = torch.stack([S[i]["Q"] for i in idxs]).float()
            P = torch.stack([S[i]["P"] for i in idxs]).float()
            Qi = opt._rdinv_side(idxs, "A", Q, partner_trace=P.sum(dim=-1, keepdim=True))
            Pi = opt._rdinv_side(idxs, "B", P, partner_trace=Q.sum(dim=-1, keepdim=True))
            Qw, Pw = opt._dside_diag(Qi, Pi)
            cap["dside"][tuple(idxs)] = (Qw.detach().float().clone(), Pw.detach().float().clone())
    return cap


def _build_dimuon(cap) -> FrozenMap:
    from .third_party.dimuon import _conditioner, _polar_express
    b1, damp = cap["beta1"], cap["damping"]
    q, k_in, k_out, polar = [], [], [], []
    for m_old, g in zip(cap["m_old"], cap["grads"]):
        left = _conditioner(m_old.unsqueeze(0), -1, damp)[0]
        right = _conditioner(m_old.unsqueeze(0), -2, damp)[0]
        q.append(b1 * m_old + (1.0 - b1) * g)

        def kin(E, l=left, r=right):
            return l[:, None] * E * r[None, :]
        k_in.append(kin)
        k_out.append(kin)                                   # diagonal: self-adjoint
        polar.append(lambda Z: _polar_express(Z.unsqueeze(0).float(), "fp32")[0])
    return FrozenMap("dimuon", cap["params"], cap["theta0"], q, k_in, k_out, polar, mu=b1, omega=1.0)


def _build_polora(opt, cap) -> FrozenMap:
    from .optim import gram_ns_inv_sqrt, _polar_express_gram_batched
    pairs = opt.pairs
    n = len(pairs)
    b1 = float(opt.beta1)
    q = [None] * (2 * n)
    k_in = [None] * (2 * n)
    k_out = [None] * (2 * n)
    polar = [None] * (2 * n)
    eps = float(opt.eps)
    nsteps = int(opt.ns_steps)

    def pe(Z):
        X = Z.float()
        return _polar_express_gram_batched((X / (X.norm() + eps)).unsqueeze(0), nsteps=nsteps,
                                           dtype=torch.float32, pre_norm="none")[0]
    def momentum_input(i):
        s = cap["state"][i]
        gA, gB = cap["grads"][2 * i], cap["grads"][2 * i + 1]
        mA = b1 * s["m_A"] + (1.0 - b1) * gA
        mB = b1 * s["m_B"] + (1.0 - b1) * gB
        if opt.cw_nesterov:
            return b1 * mA + (1.0 - b1) * gA, b1 * mB + (1.0 - b1) * gB
        bc1 = 1.0 - b1 ** (s["step"] + 1)
        return mA / bc1, mB / bc1

    one_sided = _one_sided(opt)
    for idxs in _groups(pairs):
        th = cap["theta0"]
        Aw = torch.stack([th[2 * i] for i in idxs])
        Bw = torch.stack([th[2 * i + 1] for i in idxs])
        ss_A, ss_B = opt._small_side_sides(idxs, Aw.shape[-2], Aw.shape[-1], Bw.shape[-2])
        if ss_A or ss_B:
            raise ValueError("precond_sharpness: small-side whitening (r > width) not supported")
        lr = cap["lowrank"].get(tuple(idxs))
        if one_sided:
            # C_B = C_A = I_r: A side  K E = (E D_A^-1/2) X_A,  K^T Z = (Z X_A) D_A^-1/2;
            #                  B side  K E = X_B (D_P^-1/2 E),  K^T Z = D_P^-1/2 (X_B Z),
            # X = I + U (lam^-1/2 - 1) U^T exactly as `_lowrank_group` deploys it (lam = K / l, or K under
            # lowrank_track_level_one), D^-1/2 = `_rdinv_side` (the tracker's own oiD under a diag rule).
            Qw, Pw = cap["dside"][tuple(idxs)]
            for j, i in enumerate(idxs):
                q[2 * i], q[2 * i + 1] = momentum_input(i)
                lrj = None if lr is None else {sd: tuple(x[j:j + 1] for x in v) for sd, v in lr.items()}

                def lr_isqrt(side, z, _l=lrj):
                    return z if _l is None else opt._lowrank_isqrt(_l, side, z.unsqueeze(0))[0]
                qw, pw = Qw[j], Pw[j]
                k_in[2 * i] = lambda E, qw=qw, f=lr_isqrt: f("A", E * qw[None, :])
                k_out[2 * i] = lambda Z, qw=qw, f=lr_isqrt: f("A", Z) * qw[None, :]
                k_in[2 * i + 1] = lambda E, pw=pw, f=lr_isqrt: f("B", E * pw[:, None])
                k_out[2 * i + 1] = lambda Z, pw=pw, f=lr_isqrt: f("B", Z) * pw[:, None]
                polar[2 * i] = pe
                polar[2 * i + 1] = pe
            continue
        st = [cap["state"][i] for i in idxs]
        Q = torch.stack([s["Q"] for s in st])
        P = torch.stack([s["P"] for s in st])
        if opt.cw_no_diag_curv:
            Q_isqrt = torch.ones_like(Q); P_isqrt = torch.ones_like(P)
        else:
            Q_isqrt = opt._rdinv(Q, partner_trace=P.sum(dim=-1, keepdim=True))
            P_isqrt = opt._rdinv(P, partner_trace=Q.sum(dim=-1, keepdim=True))
        Q_dmp = Q_isqrt.square().reciprocal()
        P_dmp = P_isqrt.square().reciprocal()
        PA = Bw.transpose(-2, -1) @ (P_dmp.unsqueeze(-1) * Bw)
        QB = (Aw * Q_dmp.unsqueeze(1)) @ Aw.transpose(-2, -1)
        if lr is not None:
            PA = PA + opt._lowrank_gram(lr, "B", Bw, P_dmp)
            QB = QB + opt._lowrank_gram(lr, "A", Aw, Q_dmp)
        wh_rel = not opt.cw_unpinned
        PAh = gram_ns_inv_sqrt(opt._sym(PA), nsteps=opt.higham_iters, eps=opt.delta, eps_relative=wh_rel)
        QBh = gram_ns_inv_sqrt(opt._sym(QB), nsteps=opt.higham_iters, eps=opt.delta, eps_relative=wh_rel)
        for j, i in enumerate(idxs):
            q[2 * i], q[2 * i + 1] = momentum_input(i)
            lrj = None if lr is None else {sd: tuple(x[j:j + 1] for x in v) for sd, v in lr.items()}

            def lr_isqrt(side, z, _l=lrj):
                return z if _l is None else opt._lowrank_isqrt(_l, side, z.unsqueeze(0))[0]
            pah, qi = PAh[j], Q_isqrt[j]
            qbh, pi = QBh[j], P_isqrt[j]
            k_in[2 * i] = lambda E, pah=pah, qi=qi, f=lr_isqrt: f("A", (pah @ E) * qi[None, :])
            k_out[2 * i] = lambda Z, pah=pah, qi=qi, f=lr_isqrt: f("A", pah @ Z) * qi[None, :]
            k_in[2 * i + 1] = lambda E, qbh=qbh, pi=pi, f=lr_isqrt: f("B", (E @ qbh) * pi[:, None])
            k_out[2 * i + 1] = lambda Z, qbh=qbh, pi=pi, f=lr_isqrt: f("B", Z @ qbh) * pi[:, None]
            polar[2 * i] = pe
            polar[2 * i + 1] = pe
    omega = b1 if opt.cw_nesterov else 1.0
    return FrozenMap("polora", cap["params"], cap["theta0"], q, k_in, k_out, polar, mu=b1, omega=omega)


def build(opt, cap) -> FrozenMap:
    return _build_dimuon(cap) if cap["kind"] == "dimuon" else _build_polora(opt, cap)


@torch.no_grad()
def fit_scales(fm: FrozenMap, deltas: list):
    """s_X = -<Delta, W>/||W||^2 and the residual ||Delta + s W|| / ||Delta|| per factor."""
    fm.scales, fm.fit_resid = [], []
    for i, D in enumerate(deltas):
        W = fm.direction(i).float()
        ww = float((W * W).sum())
        s = -float((D * W).sum()) / max(ww, 1e-300)
        fm.scales.append(s)
        dn = float(D.norm())
        fm.fit_resid.append(float((D + s * W).norm()) / dn if dn > 0 else 0.0)


# ---------------------------------------------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------------------------------------------

@torch.no_grad()
def adjoint_error(fm: FrozenMap, gen: torch.Generator) -> float:
    """max over factors of |<K x, y> - <x, K^T y>| / (||K x|| ||y||)."""
    worst = 0.0
    for i, q in enumerate(fm.q):
        x = torch.randn(q.shape, generator=gen, dtype=torch.float32).to(q.device)
        Kx = fm.k_in[i](x)
        y = torch.randn(Kx.shape, generator=gen, dtype=torch.float32).to(q.device)
        a = float((Kx * y).sum()); b = float((x * fm.k_out[i](y)).sum())
        worst = max(worst, abs(a - b) / max(float(Kx.norm() * y.norm()), 1e-300))
    return worst


def jvp_vs_closed(fm: FrozenMap, gen: torch.Generator, factors=None, damping: float = 0.0) -> list:
    """Relative error ||P_impl v - P_closed v|| / ||P_closed v|| per checked factor, unscaled: P_impl v from forward-mode
    AD through the implemented direction map, P_closed v = K^T P0(K q)[K v] from nlalib.polar (damping relative)."""
    from nlalib.polar import PolarJacobian
    out = []
    idx = range(len(fm.q)) if factors is None else factors
    for i in idx:
        q = fm.q[i].float()
        v = torch.randn(q.shape, generator=gen, dtype=torch.float32).to(q.device)
        with torch.no_grad():
            _, t_impl = torch.func.jvp(lambda x: fm.direction(i, x), (q,), (v,))
            Z = fm.k_in[i](q).double()
            pj = PolarJacobian(Z, damping=damping, relative=True)
            t_cl = fm.k_out[i](pj.apply(fm.k_in[i](v).double(), 1.0).float())
        out.append(float((t_impl - t_cl).norm() / t_cl.norm().clamp_min(1e-300)))
    return out


@torch.no_grad()
def polar_output_error(fm: FrozenMap, factors) -> float:
    """max ||polar_impl(K q) - msign(K q)|| / ||msign(K q)|| over the checked factors. A large value (DiMuon's 5-step
    fp16 Polar Express leaves singular values at ~0.88-1.12) means the implemented map is not msign, and its Jacobian
    has a radial part p'(sigma) that the closed-form P0 (which is 0 there) does not carry: jvp_relerr is then large
    and lambda(H~) describes the ideal-msign optimizer, not the implemented one."""
    worst = 0.0
    for i in factors:
        Z = fm.k_in[i](fm.q[i]).double()
        U, _, Vh = torch.linalg.svd(Z, full_matrices=False)
        ms = U @ Vh
        worst = max(worst, float((fm.polar[i](Z.float()).double() - ms).norm() / ms.norm()))
    return worst


# ---------------------------------------------------------------------------------------------------------------
# Held-out curvature and line search on a model
# ---------------------------------------------------------------------------------------------------------------

def _hf_forward(call, xb):
    kw = {k: v for k, v in xb[0].items() if k != "labels"}
    return call(**kw).logits[:, :-1]


def split_contexts(batches, n_ctx, device):
    """Single-sequence contexts (dicts with a leading batch dim of 1) and their next-token masks (T-1,)."""
    ctx, masks = [], []
    for b in batches:
        nb = b["input_ids"].shape[0]
        for j in range(nb):
            c = {k: v[j:j + 1].to(device) for k, v in b.items()}
            m = (c["labels"][0, 1:] != -100).float()
            if m.sum() == 0:
                continue
            ctx.append(c); masks.append(m)
            if len(ctx) == n_ctx:
                return ctx, masks
    return ctx, masks


class HeldoutProbe:
    """Loss / gradient / GN products of the token-mean CE on fixed held-out contexts, as functions of the LoRA factors
    (functional_call: the model's parameters are never written). `model` must be the uncompiled module."""

    def __init__(self, model, factors, ctx, masks):
        from nlalib.curvature import curvature_operator
        name_of = {id(p): n for n, p in model.named_parameters()}
        self.model = model
        self.names = [name_of[id(p)] for p in factors]
        self.factors = factors
        self.ctx, self.masks = ctx, masks
        self.ntok = float(sum(m.sum() for m in masks))
        self._rg = {n: p.requires_grad for n, p in model.named_parameters()}
        self._was_training = model.training
        self.gn = curvature_operator("gn", model, ctx, None, chunk=1, params=set(self.names), forward=_hf_forward,
                                     mask=masks)
        pos = {n: k for k, n in enumerate(self.gn.names)}
        self.order = [pos[n] for n in self.names]                       # factor i -> GN parameter index
        self.offsets = self.gn.offsets
        self.numel = self.gn.numel

    def restore(self):
        for n, p in self.model.named_parameters():
            p.requires_grad_(self._rg[n])
        for p in self.gn.plist:
            p.grad = None
        self.model.train(self._was_training)

    def to_flat(self, xs):
        v = torch.zeros(self.gn.d, dtype=self.gn.dtype, device=self.gn.device)
        for i, x in enumerate(xs):
            k = self.order[i]
            v[self.offsets[k]:self.offsets[k] + self.numel[k]] = x.reshape(-1).to(v.dtype)
        return v

    def from_flat(self, v):
        out = []
        for i, p in enumerate(self.factors):
            k = self.order[i]
            out.append(v[self.offsets[k]:self.offsets[k] + self.numel[k]].reshape(p.shape).float())
        return out

    def gn_apply(self, xs):
        return self.from_flat(self.gn.gn_into_grad(self.to_flat(xs)).clone())

    def gn_quad(self, xs) -> float:
        """x^T G x (JVP-only path)."""
        return 2.0 * float(self.gn.quad_forms([self.to_flat(xs)])[0])

    def _ctx_loss(self, pdict, c, m):
        """One context's masked CE sum / total supervised tokens (so the context terms sum to the token mean)."""
        from nlalib.curvature import math_sdpa
        with math_sdpa():
            kw = {k: v for k, v in c.items() if k != "labels"}
            lg = torch.func.functional_call(self.model, pdict, (), kw).logits[0, :-1].float()
            y = c["labels"][0, 1:].clamp_min(0)
            ce = torch.nn.functional.cross_entropy(lg, y, reduction="none")
            return (ce * m).sum() / self.ntok

    def loss(self, xs) -> float:
        pd = dict(zip(self.names, [x.to(p.dtype) for x, p in zip(xs, self.factors)]))
        with torch.no_grad():
            return float(sum(float(self._ctx_loss(pd, c, m)) for c, m in zip(self.ctx, self.masks)))

    def grad(self, xs):
        """Loss and gradient, one context's graph at a time (a joint graph over contexts does not fit at r=256)."""
        ps = [x.detach().to(p.dtype).requires_grad_(True) for x, p in zip(xs, self.factors)]
        pd = dict(zip(self.names, ps))
        L, gs = 0.0, [torch.zeros_like(x, dtype=torch.float32) for x in xs]
        with torch.enable_grad():
            for c, m in zip(self.ctx, self.masks):
                Lc = self._ctx_loss(pd, c, m)
                for g, gc in zip(gs, torch.autograd.grad(Lc, ps)):
                    g += gc.float()
                L += float(Lc)
                del Lc
        return L, gs


# ---------------------------------------------------------------------------------------------------------------
# The measurement
# ---------------------------------------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------------------------------------
# Noise-averaged (mean-dynamics) map: deterministic equivalent of E[D msign] (docs/notes/msign_det_equiv.md)
# ---------------------------------------------------------------------------------------------------------------
#
# The realized frozen map linearizes msign at ONE momentum sample X = K q; its Jacobian carries 1/sigma gains on that
# sample's small singular values and is redrawn every step. The map that governs the MEAN dynamics is the noise
# average E[F(M + N)] at first order in the signal M (Corollary 5 of the note): with N = C^1/2 Z T^1/2 (Kronecker
# Gaussian noise of the whitened momentum input, rows r, columns d; B side transposed to r x d),
#     E[F]' = W o M'  in the eigenbases of C (rows) and T (columns),
#     W_ij = (2/pi) int_0^inf s^2 ds / ((s^2 + a(s) c_i)(s^2 + b(s) t_j)),
#     a = sum_j s^2 t_j/(s^2 + b t_j),  b = sum_i s^2 c_i/(s^2 + a c_i)          (eq. 4, 6; mirrors results/msign_de/de.py)
# so the mean step is -s K^T Wop(K q) and P_eff = s K^T Wop K, symmetric PSD, with Wop^1/2 = entrywise sqrt(W). No
# damping enters. C, T are estimated at the frozen state from per-sequence held-out gradients g_c (token mean of one
# sequence), whitened by the frozen K: S_r = Cov_c(Z_c) rows (r x r), S_d = Cov_c(Z_c) columns (d x d), C = S_r/tr S_r,
# T_seq = S_d; the momentum input's noise is nu * Cov(step gradient) = (nu / B_seq) * T_seq with B_seq sequences per
# optimizer step and nu = sum_k a_k^2 of the input filter (Nesterov: (1-b)^2[(1+b)^2 + b^4/(1-b^2)] = 0.0706 at b=0.9).
# Caveats: (D1) Kronecker Gaussian noise, (D4) first order in the signal, and the sample spectra of S_r, S_d spread
# with n sequences (Marchenko-Pastur), so lambda is reported at two sample sizes.

def momentum_noise_factor(beta: float, nesterov: bool) -> float:
    """nu = sum_k a_k^2 for the input q = sum_k a_k g_{t-k} (white gradient noise -> Cov(q) = nu Cov(g))."""
    b = float(beta)
    if nesterov:            # a_0 = (1-b)(1+b), a_k = (1-b) b^(k+1), k >= 1
        return (1 - b) ** 2 * ((1 + b) ** 2 + b ** 4 / (1 - b * b))
    return (1 - b) ** 2 / (1 - b * b)         # plain EMA m_t (bias correction ignored)


def _s_nodes(scale, n):
    x, w = np.polynomial.legendre.leggauss(n)
    th = (x + 1) * np.pi / 4
    s = scale * np.tan(th)
    return s, w * np.pi / 4 * scale / np.cos(th) ** 2


def _solve_ab(s, c, t):
    from scipy.optimize import brentq
    s2 = s * s

    def b_of(a):
        return s2 * np.sum(c / (s2 + a * c))

    def h(a):
        return s2 * np.sum(t / (s2 + b_of(a) * t)) - a
    hi = float(t.sum())
    if h(hi) >= 0:
        a = hi
    else:
        a = brentq(h, 1e-300, hi, xtol=1e-14 * hi, rtol=1e-13, maxiter=500)
    return a, b_of(a)


def de_gains(c, t, n_nodes: int = 128, device=None, dtype=torch.float32):
    """W (r x d) of eq. (6) for row-noise eigenvalues c (r,) and column-noise eigenvalues t (d,), numpy float64 in;
    torch out. Same quadrature as results/msign_de/de.py (s = sqrt(tr T mean c) tan(theta), Gauss-Legendre)."""
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, None)
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, None)
    s, w = _s_nodes(np.sqrt(t.sum() * c.mean()), n_nodes)
    ab = np.array([_solve_ab(sk, c, t) for sk in s])            # (n, 2)
    S2 = torch.as_tensor(s * s, dtype=torch.float64, device=device)
    A = torch.as_tensor(ab[:, 0], dtype=torch.float64, device=device)
    B = torch.as_tensor(ab[:, 1], dtype=torch.float64, device=device)
    Wk = torch.as_tensor(w, dtype=torch.float64, device=device)
    ct = torch.as_tensor(c, dtype=torch.float64, device=device)
    tt = torch.as_tensor(t, dtype=torch.float64, device=device)
    rows = 1.0 / (S2[:, None] + A[:, None] * ct[None, :])                    # (n, r)
    cols = 1.0 / (S2[:, None] + B[:, None] * tt[None, :])                    # (n, d)
    W = torch.einsum("k,kr,kd->rd", Wk * S2, rows, cols) * (2.0 / np.pi)
    return W.to(dtype)


def _rows(z, transpose):
    return z.transpose(-2, -1) if transpose else z


class NoiseStats:
    """Running per-factor moments of the whitened per-sequence gradients Z_c = K g_c (rows r, columns d)."""

    def __init__(self, fm: FrozenMap):
        self.fm = fm
        self.tr = [fm.q[i].shape[0] > fm.q[i].shape[1] for i in range(len(fm.q))]     # B side: d_out x r
        self.n = 0
        self.sz = [None] * len(fm.q)
        self.srr = [None] * len(fm.q)
        self.sdd = [None] * len(fm.q)

    @torch.no_grad()
    def add(self, grads):
        for i, g in enumerate(grads):
            Z = _rows(self.fm.k_in[i](g.float()), self.tr[i]).float()
            if self.sz[i] is None:
                self.sz[i] = torch.zeros_like(Z)
                self.srr[i] = torch.zeros(Z.shape[0], Z.shape[0], dtype=torch.float32, device=Z.device)
                self.sdd[i] = torch.zeros(Z.shape[1], Z.shape[1], dtype=torch.float32, device=Z.device)
            self.sz[i] += Z
            self.srr[i].addmm_(Z, Z.T)
            self.sdd[i].addmm_(Z.T, Z)
        self.n += 1

    @torch.no_grad()
    def mean_map(self, scales, b_seq: float, nu: float, n_nodes: int = 128, inplace: bool = False):
        """Per factor (Vc, Vt, sqrt(s W), transpose) of P_eff^1/2 = sqrt(s) K^T Wop^1/2 (on the Z side)."""
        n = self.n
        if n < 3:
            raise ValueError("NoiseStats: need >= 3 sequences")
        out, info = [], {"t_top_over_mean": [], "c_top_over_mean": [], "d_eff_over_r": []}
        for i in range(len(self.sz)):
            zb = self.sz[i] / n
            Sr = (self.srr[i] - n * zb @ zb.T) / (n - 1)
            Sd = self.sdd[i] if inplace else self.sdd[i].clone()
            Sd.addmm_(zb.T, zb, alpha=-float(n)).div_(n - 1)
            c, Vc = torch.linalg.eigh(0.5 * (Sr + Sr.T))
            Sd.add_(Sd.T.clone()).mul_(0.5)
            t, Vt = torch.linalg.eigh(Sd)
            del Sd
            trc = float(c.clamp_min(0).sum())
            cn = (c.clamp_min(0) / trc).double().cpu().numpy()
            tn = (t.clamp_min(0) * (nu / b_seq)).double().cpu().numpy()
            W = de_gains(cn, tn, n_nodes, device=Vc.device)
            out.append((Vc, Vt, (abs(scales[i]) * W).sqrt(), self.tr[i]))
            # tr(P_eff Cov_step) under the Kronecker model, Cov_step = C (x) T_seq / b_seq in the K-image
            cs = torch.as_tensor(cn, dtype=torch.float64, device=W.device)
            ts = torch.as_tensor(tn * (b_seq / nu), dtype=torch.float64, device=W.device)
            info.setdefault("trPCov", 0.0)
            info["trPCov"] += abs(scales[i]) * float((W.double() * cs[:, None] * ts[None, :]).sum()) / b_seq
            info["t_top_over_mean"].append(float(tn.max() / tn.mean()))
            info["c_top_over_mean"].append(float(cn.max() / cn.mean()))
            info["d_eff_over_r"].append(float(tn.sum() ** 2 / (tn ** 2).sum()) / len(cn))
        return out, info


def mean_half(parts, zs):
    """[sqrt(s) Wop^1/2 z] per factor, z in the K-image (factor's Z shape)."""
    res = []
    for (Vc, Vt, sW, tr), z in zip(parts, zs):
        x = _rows(z.float(), tr)
        y = Vc @ (sW * (Vc.T @ x @ Vt)) @ Vt.T
        res.append(_rows(y, tr))
    return res


def noise_probe(probe: HeldoutProbe, gprobe: HeldoutProbe, allow_overlap: bool = False) -> HeldoutProbe:
    """Shallow view of `probe` restricted to the contexts NOT in the GN probe `gprobe` (ctx, masks, ntok sliced;
    model, factors and the GN operator shared). The noise spectra must come from contexts disjoint from the ones whose
    GN defines the Ritz modes: noise along the top Ritz modes measured on the SAME contexts was inflated 500-47,000x
    (results/repair_noise/insample_check.log; out-of-set ratio ~1.3). Raises if no disjoint context remains unless
    allow_overlap (env LORA_SHARP_NOISE_OVERLAP=1), which returns `probe` unchanged."""
    import copy
    gids = {id(c) for c in gprobe.ctx}
    keep = [k for k, c in enumerate(probe.ctx) if id(c) not in gids]
    if not keep:
        if allow_overlap:
            return probe
        raise ValueError(f"noise_probe: all {len(probe.ctx)} held-out contexts are in the GN probe; set "
                         "LORA_SHARP_GN_CTX < the number of contexts, or LORA_SHARP_NOISE_OVERLAP=1 to accept the "
                         "in-sample (inflated) noise")
    view = copy.copy(probe)
    view.ctx = [probe.ctx[k] for k in keep]
    view.masks = [probe.masks[k] for k in keep]
    view.ntok = float(sum(m.sum() for m in view.masks))
    assert not ({id(c) for c in view.ctx} & gids), "noise_probe: noise contexts overlap the GN contexts"
    return view


def per_sequence_grads(probe: HeldoutProbe, xs, idx):
    """Token-mean gradient of each context in idx (one graph per context), as fp32 factor tensors."""
    ps = [x.detach().to(p.dtype).requires_grad_(True) for x, p in zip(xs, probe.factors)]
    pd = dict(zip(probe.names, ps))
    for k in idx:
        c, m = probe.ctx[k], probe.masks[k]
        with torch.enable_grad():
            Lc = probe._ctx_loss(pd, c, m) * (probe.ntok / float(m.sum()))
            gs = torch.autograd.grad(Lc, ps)
        yield [g.float() for g in gs]


def _bseq_from_env() -> float:
    """Held-out noise units (documents) per optimizer step; no default, since the slot count is wrong by the
    documents-per-slot factor (see `measure`)."""
    import os
    v = os.environ.get("LORA_SHARP_BSEQ")
    if not v:
        raise ValueError("LORA_SHARP_MEAN=1 needs LORA_SHARP_BSEQ = documents per optimizer step "
                         "(batch x accum x docs per packed slot), not the packed-slot count")
    b = float(v)
    if not b > 0:
        raise ValueError(f"LORA_SHARP_BSEQ must be positive, got {v!r}")
    return b


def measure(opt, cap, deltas, probe: HeldoutProbe, *, damping: float = 1e-3, lanczos_iters: int = 20,
            topk: int = 4, jvp_factors: int = 8, seed: int = 0, line_search: bool = True,
            basis_budget: float = 2e9) -> dict:
    """`_measure_realized` (the per-sample frozen map, checks, line search) and, with LORA_SHARP_MEAN=1, the
    noise-averaged map (`_measure_mean`). Environment (train.py's call is unchanged):
      LORA_SHARP_MEAN=1        add the mean-dynamics edge (lambda_top_mean_n<N>, edge_ratio_mean_n<N>)
      LORA_SHARP_GN_CTX=n      curvature, Lanczos and line search on the first n held-out contexts only; the noise
                               spectra use the remaining contexts [n, N) (`noise_probe`, train.py --sharpness_ctx).
                               With LORA_SHARP_MEAN=1 and n unset (or n >= N) there is no disjoint context: raises
      LORA_SHARP_NOISE_OVERLAP=1  allow noise on contexts shared with the GN (in-sample; inflated along top modes)
      LORA_SHARP_NOISE_N=a,b   sample sizes (sequences) at which the noise spectra and the mean edge are reported
      LORA_SHARP_BSEQ=d        REQUIRED with LORA_SHARP_MEAN=1: held-out noise units per optimizer step. Each held-out
                               context is one document (PadToMaxCollator), so d = documents per step =
                               batch_size x grad_accum_steps x documents per packed slot, not the slot count (16
                               slots x 3.85 docs = 61.6 on opc/openmath B16, results/trace_reconcile/). The DE gain is
                               homogeneous of degree -1/2 in the noise, so a slot count reads P_eff low by sqrt(d/16).
      LORA_SHARP_REALIZED=0    skip the per-sample Lanczos (keeps the checks and the line search)
      LORA_SHARP_MEAN_ITERS=m  Lanczos iterations of the mean map (default lanczos_iters); LORA_SHARP_MEAN_TOPK=k
                               eigenvalues reported; all Ritz values and their start-vector weights are logged
      LORA_SHARP_MEAN_HOST_BASIS=1  mean-map Lanczos with full reorthogonalisation, fp32 basis on the host
      LORA_SHARP_MEAN_HUTCH=k  (default 4) Rademacher Hutchinson probes of tr(G P_eff) at the largest noise size, and
                               c = tr(P_eff Cov_step) / tr(G P_eff) with Cov_step from the Kronecker noise model
      LORA_SHARP_MEAN_SLQ=v    v Rademacher-start Lanczos runs at the largest noise size (spectral density, SLQ)"""
    import os
    n_gn = int(os.environ.get("LORA_SHARP_GN_CTX", "0") or 0)
    gprobe = probe
    if 0 < n_gn < len(probe.ctx):
        gprobe = HeldoutProbe(probe.model, probe.factors, probe.ctx[:n_gn], probe.masks[:n_gn])
    try:
        out = _measure_realized(opt, cap, deltas, gprobe, damping=damping, lanczos_iters=lanczos_iters, topk=topk,
                                jvp_factors=jvp_factors, seed=seed, line_search=line_search, basis_budget=basis_budget,
                                lanczos=os.environ.get("LORA_SHARP_REALIZED", "1") != "0")
        out["n_ctx_curvature"] = len(gprobe.ctx)
        if os.environ.get("LORA_SHARP_MEAN", "0") == "1":
            nprobe = noise_probe(probe, gprobe, allow_overlap=os.environ.get("LORA_SHARP_NOISE_OVERLAP", "0") == "1")
            ns = [int(x) for x in os.environ.get("LORA_SHARP_NOISE_N", str(len(nprobe.ctx))).split(",")]
            out.update(_measure_mean(opt, cap, deltas, nprobe, gprobe, ns=ns, lanczos_iters=lanczos_iters, topk=topk,
                                     b_seq=_bseq_from_env(), seed=seed,
                                     basis_budget=basis_budget))
            out["n_ctx_noise"] = len(nprobe.ctx)
    finally:
        if gprobe is not probe:
            gprobe.restore()
    return out


def _lanczos_top(sand, v0, iters, basis_budget, topk, host_basis=False):
    """host_basis: full reorthogonalisation with an fp32 basis on the host (4 rows on the device), so Ritz values
    beyond the top few carry no ghost copies at any size (host memory iters x dim x 4 bytes)."""
    from nlalib.lanczos import lanczos_full, lanczos_lowmem
    n = v0.numel()
    if host_basis:
        res, kind = lanczos_full(sand, v0, iters, dot_dtype=torch.float32, gpu_rows=4, pin_host=False), "full_host"
    elif n * iters * 8 <= basis_budget:
        res, kind = lanczos_full(sand, v0, iters), "full"
    else:
        res, kind = lanczos_lowmem(sand, v0, iters, vec_dtype=torch.float32), "lowmem"
    a, b = res["alpha"], res["beta"]
    m = len(a)
    T = np.diag(a) + np.diag(b[:m - 1], 1) + np.diag(b[:m - 1], -1)
    th, ev = np.linalg.eigh(T)
    order = np.argsort(th)[::-1]
    th, w = th[order], ev[0, order] ** 2         # Ritz values, Gauss-quadrature weights of the start vector
    return [float(x) for x in th[:topk]], float(a[0]), kind, [float(x) for x in th], [float(x) for x in w]


def _measure_mean(opt, cap, deltas, probe, gprobe, *, ns, lanczos_iters, topk, b_seq, seed, basis_budget) -> dict:
    """Mean-dynamics edge: lambda_max of P_eff^1/2 G P_eff^1/2 (P_eff = s K^T Wop K, the noise-averaged linearized
    step; see the block above `momentum_noise_factor`) at each noise sample size in ns, vs the momentum threshold."""
    from nlalib.polar import Sandwich
    t0 = time.time()
    fm = build(opt, cap)
    fit_scales(fm, deltas)
    thr = momentum_threshold(fm.mu, fm.omega)
    nu = momentum_noise_factor(fm.mu, fm.omega == fm.mu and fm.omega < 1.0)
    nf = len(fm.q)
    ns = sorted(set(min(n, len(probe.ctx)) for n in ns))
    import os
    m_iters = int(os.environ.get("LORA_SHARP_MEAN_ITERS", str(lanczos_iters)))
    m_topk = int(os.environ.get("LORA_SHARP_MEAN_TOPK", str(topk)))
    n_slq = int(os.environ.get("LORA_SHARP_MEAN_SLQ", "0"))
    m_host = os.environ.get("LORA_SHARP_MEAN_HOST_BASIS", "0") == "1"
    n_hutch = int(os.environ.get("LORA_SHARP_MEAN_HUTCH", "4"))
    out = {"mean_nu": nu, "mean_b_seq": b_seq, "mean_noise_n": ns, "mean_lanczos_iters": m_iters}
    shapes = [fm.q[i].shape for i in range(nf)]
    sizes = [int(np.prod(s)) for s in shapes]

    def split(x):
        o, res = 0, []
        for s, k in zip(shapes, sizes):
            res.append(x[o:o + k].reshape(s)); o += k
        return res

    def cat(xs):
        return torch.cat([x.reshape(-1).double() for x in xs])

    def apply_A(x):
        zs = split(x)
        gs = gprobe.gn_apply([fm.k_out[i](zs[i].float()) for i in range(nf)])
        return cat([fm.k_in[i](gs[i]) for i in range(nf)])
    _, g_ho = gprobe.grad(fm.theta0)
    kg = [fm.k_in[i](g_ho[i]) for i in range(nf)]
    stats = NoiseStats(fm)
    it = per_sequence_grads(probe, fm.theta0, range(len(probe.ctx)))
    for n in ns:
        t1 = time.time()
        while stats.n < n:
            stats.add(next(it))
        parts, info = stats.mean_map(fm.scales, b_seq, nu, inplace=(n == ns[-1]))
        t2 = time.time()

        def half(x, parts=parts):
            return cat(mean_half(parts, [z.double() for z in split(x)]))
        sand = Sandwich(half, apply_A)
        v0 = half(cat(kg))
        if float(v0.norm()) == 0.0:
            v0 = torch.randn(v0.numel(), generator=torch.Generator().manual_seed(seed), dtype=torch.float64).to(v0.device)
        lam, ray, kind, ritz, rw = _lanczos_top(sand, v0, m_iters, basis_budget, max(topk, m_topk), host_basis=m_host)
        out[f"mean_lanczos_kind_n{n}"] = kind
        out[f"lambda_top_mean_n{n}"] = lam
        out[f"ritz_mean_n{n}"] = ritz                 # all Ritz values (top ones converged first)
        out[f"ritz_w_mean_n{n}"] = rw
        if n == ns[-1] and n_slq > 0:                 # stochastic Lanczos quadrature of the spectral density
            gq = torch.Generator().manual_seed(seed + 7)
            slq = []
            for _ in range(n_slq):
                v = (torch.randint(0, 2, (v0.numel(),), generator=gq, dtype=torch.float64) * 2 - 1).to(v0.device)
                _, _, _, rz, wz = _lanczos_top(sand, v, m_iters, basis_budget, 1, host_basis=m_host)
                slq.append({"nodes": rz, "weights": wz})
            out[f"slq_mean_n{n}"] = slq               # density ~ (dim/n_slq) sum_v sum_k w_k delta(x - node_k)
            out["slq_dim"] = int(v0.numel())
        out[f"edge_ratio_mean_n{n}"] = lam[0] / thr
        out[f"rayleigh_mean_n{n}"] = ray
        out[f"mean_t_top_over_mean_med_n{n}"] = float(np.median(info["t_top_over_mean"]))
        out[f"mean_c_top_over_mean_med_n{n}"] = float(np.median(info["c_top_over_mean"]))
        out[f"mean_deff_over_r_med_n{n}"] = float(np.median(info["d_eff_over_r"]))
        out[f"mean_sec_spectra_n{n}"] = t2 - t1
        out[f"trPCov_mean_n{n}"] = info["trPCov"]
        if n == ns[-1] and n_hutch > 0:               # Hutchinson tr(P_eff^1/2 G P_eff^1/2) = tr(G P_eff)
            gh = torch.Generator().manual_seed(seed + 11)
            qs = []
            for _ in range(n_hutch):
                v = (torch.randint(0, 2, (v0.numel(),), generator=gh, dtype=torch.float64) * 2 - 1).to(v0.device)
                qs.append(float((v * sand(0, v)).sum()))
            tr_ = float(np.mean(qs))
            out[f"trHP_mean_n{n}"] = tr_
            out[f"trHP_mean_se_n{n}"] = float(np.std(qs, ddof=1) / np.sqrt(len(qs))) if len(qs) > 1 else float("nan")
            out[f"c_mean_n{n}"] = info["trPCov"] / tr_ if tr_ > 0 else float("nan")   # Cov_step ~ c G, P-weighted
        out[f"mean_sec_lanczos_n{n}"] = time.time() - t2
        del parts, sand
    out["mean_seconds"] = time.time() - t0
    return out


def _measure_realized(opt, cap, deltas, probe: HeldoutProbe, *, damping: float = 1e-3, lanczos_iters: int = 20,
                      topk: int = 4, jvp_factors: int = 8, seed: int = 0, line_search: bool = True,
                      basis_budget: float = 2e9, lanczos: bool = True) -> dict:
    """Both measures and the consistency checks for one captured step. `deltas`: the applied per-factor updates
    (theta1 - theta0, fp32, factor order)."""
    from nlalib.lanczos import lanczos_full, lanczos_lowmem
    from nlalib.polar import BlockPolarJacobian, Sandwich
    t0 = time.time()
    gen = torch.Generator().manual_seed(seed)
    fm = build(opt, cap)
    fit_scales(fm, deltas)
    out = {"optimizer_kind": fm.kind, "mu": fm.mu, "omega": fm.omega, "a_max": momentum_threshold(fm.mu, fm.omega),
           "damping_rel": damping, "fit_resid_median": float(np.median(fm.fit_resid)),
           "fit_resid_max": float(np.max(fm.fit_resid)), "scale_median": float(np.median(fm.scales))}
    out["adjoint_err_max"] = adjoint_error(fm, gen)
    nf = len(fm.q)
    chk = list(range(nf)) if jvp_factors <= 0 or jvp_factors >= nf else \
        sorted(set(int(x) for x in np.linspace(0, nf - 1, jvp_factors)))
    je = jvp_vs_closed(fm, gen, chk, damping=0.0)
    out["jvp_relerr_median"] = float(np.median(je)); out["jvp_relerr_max"] = float(np.max(je))
    out["polar_out_relerr_max"] = polar_output_error(fm, chk)

    # Preconditioned curvature H~ = P0^1/2 (K G K^T) P0^1/2 (P0 carries the fitted step scales).
    dev = fm.q[0].device
    Zs = [fm.k_in[i](fm.q[i]).double() for i in range(nf)]
    scales = [abs(s) for s in fm.scales]
    bpj = BlockPolarJacobian(Zs, damping=damping, relative=True, scales=scales)
    shapes = [z.shape for z in Zs]
    sizes = [int(np.prod(s)) for s in shapes]

    def split(x):
        o, res = 0, []
        for s, k in zip(shapes, sizes):
            res.append(x[o:o + k].reshape(s)); o += k
        return res

    def cat(xs):
        return torch.cat([x.reshape(-1).double() for x in xs])

    def apply_A(x):                       # K G K^T on the Z space
        zs = split(x)
        ps = [fm.k_out[i](zs[i].float()) for i in range(nf)]
        gs = probe.gn_apply(ps)
        return cat([fm.k_in[i](gs[i]) for i in range(nf)])

    def half(x):
        return bpj.apply(x, 0.5)
    sand = Sandwich(half, apply_A)

    L0, g_ho = probe.grad(fm.theta0)
    out["heldout_loss0"] = L0
    v0 = half(cat([fm.k_in[i](g_ho[i]) for i in range(nf)]))
    if float(v0.norm()) == 0.0:
        v0 = torch.randn(bpj.n, generator=gen, dtype=torch.float64).to(dev)
    # Independent path for the Rayleigh quotient at v0: (P g)^T G (P g) / (g^T P g), full P, JVP-only GN.
    Pg_z = bpj.apply(cat([fm.k_in[i](g_ho[i]) for i in range(nf)]), 1.0)
    Pg = [fm.k_out[i](z.float()) for i, z in enumerate(split(Pg_z))]
    gPg = float(sum((g_ho[i].double() * Pg[i].double()).sum() for i in range(nf)))
    R_jvp = probe.gn_quad(Pg) / max(gPg, 1e-300)
    t1 = time.time()
    # Stored-basis Lanczos needs lanczos_iters x d fp64 (~29 GB at Llama-3.2-1B r=256): above basis_budget bytes use the
    # three-term recurrence (fp32 vectors, fp64 reductions; no reorthogonalisation, so later Ritz values may carry
    # ghost copies, but the top ones converge first).
    if lanczos:
        if bpj.n * lanczos_iters * 8 <= basis_budget:
            res = lanczos_full(sand, v0.to(dev), lanczos_iters)
            out["lanczos_kind"] = "full"
        else:
            res = lanczos_lowmem(sand, v0.to(dev), lanczos_iters, vec_dtype=torch.float32)
            out["lanczos_kind"] = "lowmem"
        a, b = res["alpha"], res["beta"]
        m = len(a)
        T = np.diag(a) + np.diag(b[:m - 1], 1) + np.diag(b[:m - 1], -1)
        th = np.sort(np.linalg.eigvalsh(T))[::-1]
        out["lambda_top"] = [float(x) for x in th[:topk]]
        out["lanczos_iters"] = int(m)
        out["lanczos_sec"] = time.time() - t1
        out["edge_ratio"] = float(th[0]) / out["a_max"]
        out["rayleigh_sandwich"] = float(a[0])
        out["rayleigh_path_relerr"] = abs(float(a[0]) - R_jvp) / max(abs(R_jvp), 1e-300)
        out["rayleigh_over_lambda1"] = R_jvp / max(float(th[0]), 1e-300)
    out["rayleigh_jvp"] = R_jvp

    # Critical sharpness along the applied step (Kalra), and the quadratic-model value.
    dG = probe.gn_quad(deltas)
    dg = float(sum((deltas[i].double() * g_ho[i].double()).sum() for i in range(nf)))
    out["step_dir_deriv"] = dg                      # Delta . g_ho (negative for a descent step)
    out["step_gn_quad"] = dG                        # Delta^T G Delta
    out["c_dir"] = 2.0 * (-dg) / dG if dG > 0 else math.inf
    if line_search:
        def loss_at(c):
            return probe.loss([fm.theta0[i] + c * deltas[i] for i in range(nf)])
        c_crit, nev, _ = critical_multiplier(loss_at)
        out["c_crit"] = c_crit
        out["line_search_evals"] = nev
    out["seconds"] = time.time() - t0
    return out

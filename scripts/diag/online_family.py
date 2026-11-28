"""Online stochastic minimization of the unbiased (different-updates) least-squares objective over the diagonal +
rank-k d-side family, every block (directions U, weights κ = K^-1, level w, log-diagonal) by ONE rule, replayed on
captured rows and scored on untouched streams (conventions of dmm_dirs.py: sketch and fits on streams 0-2, J× on
streams 4, 5, target T / τ + 1e-8 I, D0 = pooled raw diagonal / τ + 1e-8).

Member, in the coordinates D = D0(t) m (m the rule's multiplier; D0(t) follows the running raw diagonal):
    Y = w I + U diag(κ - w) Uᵀ,   L(Y) = d - 2 tr(Y C) + tr(Y C Y C),   J = 1 - tr(Y C) / sqrt(d tr(Y C Y C)).
Stochastic objective of one update t against a partner set S of EARLIER updates (weights ω_s, Σ ω = 1; A_s = Z_sᵀ Z_s,
Z_s the whitened r x d row block, M_s = Z_s Y Z_tᵀ, V = Z U, G_s = Z_s Z_tᵀ - V_s V_tᵀ, W = κ - w):
    L^ = d - 2 [(1 - λ) Σ ω_s tr(Y A_s) + λ tr(Y A_t)] + Σ ω_s tr(Y A_s Y A_t)
    ∂L^/∂w   = -2 a + 2 Σ ω <G_s, M_s>             a = (lin) ‖Z‖² - ‖V‖²
    ∂L^/∂κ_i = -2 s_i + 2 Σ ω (V_sᵀ M_s V_t)_ii     s_i = (lin) ‖V e_i‖²
    ∂L^/∂U   = -4 [(C U)^ - (C Y C U)^] W           (C U)^ = (lin) Zᵀ V,  (C Y C U)^ = ½ Σ ω [Z_sᵀ M_s V_t + Z_tᵀ M_sᵀ V_s]
    ∂L^/∂Δ_j = 2 (a_j - b_j)   (D -> D e^Δ)         a_j = (lin) (A Y)_jj,  b_j = ½ [(F ∘ Y Z_tᵀ) 1 + (Y F ∘ Z_tᵀ) 1]_j,
                                                    F = Σ ω Z_sᵀ M_s
"lag1": S = the previous fit update, λ = ½ (one consecutive pair; stored: one r x d block).
"buf":  S = all earlier fit updates within the buffer, ω_s ∝ β^(t - s), λ = γ_t (all lags; stored: the buffer).
Under independent updates with common second moment C, every term is unbiased for the gradient of L at a Y that does
not depend on the updates used (selftest: exact identity against autograd, and the mean over all ordered pairs).
Under drift "lag1" estimates Σ_s β(M_s, M_s+1) (≈ the mean of the per-step quadratic forms, above the form of the
mean), "buf" estimates β(M̄_past, M_t) (the form of the running mean without own-step products).

ONE step rule for every block (constant-free): θ <- θ - γ_t g^_θ / h_θ, γ_t = 1 - β^(steps since the previous fit
update) the averaging weight of the running average itself, h_θ the closed-form curvature of L in θ:
    w:   h = 2 b,  b = tr((P C P)²) by the running mean of Σ ω ‖G_s‖²           -> w += γ (a - <G, M>) / b̄
    κ_i: h = 2 λ_i², λ_i = (Uᵀ C U)_ii by the running mean s̄_i                    -> κ_i += γ (s_i - (Vᵀ M V)_ii) / s̄_i²
    U:   h_i = 4 c² W_i² λ_i ρ (Gauss-Newton, P C P replaced by a scalar ρ: "mean" ρ = b̄ / ā, its self-weighted mean
         eigenvalue, = 1 / w at the level condition; "max" ρ = min_i s̄_i, a bound on its top eigenvalue)
                                                                                 -> δu_i = γ E_i / (c W_i s̄_i ρ),
         E = (C U)^ - c (C Y C U)^, c = N̄ / Q̄ (the scale L picks; 1 at stationarity); Stiefel tangent projection, QR
    Δ_j: fixed-point form of 2 (a_j - c b_j) with curvature 2 a_j                -> Δ_j += γ clip((c b_j - a_j) / ā_j)
so each iterate is a running average (same memory as the running average of the second moment) of per-update
Newton targets. Guards (reported, not tuned): κ_i >= 1e-4 w and w > 0 (indefinite Y is clamped to the cone's
boundary), |W_i| >= 0.05 w in the U denominator, the Δ ratio clipped at ±5.

Replay: variants (VARIANTS) start from polon's sketch state or from the algorithm's member (D = D0 exp(θ p1) with θ of
results/dmm_dirs d1_nm, U = exact top-k of the pooled sample average there) and update at every fit-stream update.
At the score steps: J× with the rule's own scalars and with the scalars re-solved on the dense fit streams (the same
rule for every basis, so that column isolates the directions), overlap of U with the exact top-k of the dense sample
average at the same D and with F0's subspace (family_floor's saved parameters).
After the replay, at the member of step --ref (independent of every later update):
  snr     the directions gradient (out-of-span part, raw and Newton-scaled) from all pairs within disjoint subsets of
          the later updates (halves, quarters) and from disjoint consecutive pairs: signal ‖g‖² by inner products of
          independent estimates, variance of each, and the held-out streams' dense gradient
  lag     the cross statistics tr(Y A_s Y A_s+l) and b at lag l (dependence across updates)
  erm     the in-memory limit: from the exact top-k of the sample average at the last step, 30 line-searched sweeps on
          the all-pairs objective of the last 50 fit updates (in-sample fit, as F0's), J× along the sweeps
  batch   the batch limit: Gauss-Newton sweeps with the all-pairs gradient of half the later updates, accepted by the
          forward estimate on the other half only if the drop exceeds its standard error

    python scripts/diag/online_family.py --selftest
    python scripts/diag/online_family.py --side 3.q_proj.B --out results/online_family/3.q_proj.B.json
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers

BUF = 96
FLOOR_W = 0.05
CLIP_D = 5.0
SAVE = "/mnt/ceph/users/nghosh/dside_kl_fit/family_floor"

GAINS = (64.0, 16.0, 4.0, 1.0, 1 / 4, 1 / 16)
VARIANTS = {
    # name: (start, init, blocks, partner, U curvature, gain multiplier of the U step, mode)
    #   U curvature "L": one bound for the block, max_i h_i (a gradient step of length 1 / L);
    #                "newton": per column h_i (large, noise-dominated steps on columns with small W_i² λ_i)
    #   the multiplier ladder is a diagnostic of the U step only; every other block keeps the gain γ_t
    "scal_buf": (128, "alg", "kw", "buf", "L", 1.0, "fixed"),
    "kw_buf_64": (64, "polon", "kw", "buf", "L", 1.0, "fixed"),
    "noU_buf_64": (64, "polon", "kwD", "buf", "L", 1.0, "fixed"),
    "all_buf_64": (64, "polon", "UkwD", "buf", "L", 1.0, "fixed"),
    "all_lag1_64": (64, "polon", "UkwD", "lag1", "L", 1.0, "fixed"),
    "all_buf_128": (128, "polon", "UkwD", "buf", "L", 1.0, "fixed"),
    "algD_all_buf": (128, "alg", "UkwD", "buf", "L", 1.0, "fixed"),
    "dirs_buf_newton_g1": (128, "alg", "Ukw", "buf", "newton", 1.0, "fixed"),
    "dirs_buf_newton_g0.0039": (128, "alg", "Ukw", "buf", "newton", 1 / 256, "fixed"),
    "dirs_lag1_newton_g1": (128, "alg", "Ukw", "lag1", "newton", 1.0, "fixed"),
}
# the criterion LINEAR in the second moment, K(Y) = tr(Y C) - log det Y + Σ log D (one row block per update, no pairs)
VARIANTS.update({
    "kl_all_64": (64, "polon", "UkwD", "one", "L", 1.0, "kl"),
    "kl_all_128": (128, "polon", "UkwD", "one", "L", 1.0, "kl"),
    "kl_noU_64": (64, "polon", "kwD", "one", "L", 1.0, "kl"),
    "kl_Ukw_64": (64, "polon", "Ukw", "one", "L", 1.0, "kl"),
    "kl_algD_Ukw": (128, "alg", "Ukw", "one", "L", 1.0, "kl"),
})
for _g in (64.0, 16.0, 4.0, 1.0, 1 / 4):
    VARIANTS[f"kl_Uonly_g{_g:g}"] = (128, "alg", "U", "one", "L", _g, "kl")
for _p in ("buf", "lag1"):
    for _g in (16.0, 1.0, 1 / 16):
        VARIANTS[f"dirs_{_p}_g{_g:g}"] = (128, "alg", "Ukw", _p, "L", _g, "fixed")
    for _g in (1.0, 1 / 4, 1 / 16, 1 / 64, 1 / 256, 1 / 1024):
        VARIANTS[f"dirsS_{_p}_g{_g:.2g}"] = (128, "alg", "Ukw", _p, "scaled", _g, "fixed")
        VARIANTS[f"UonlyS_{_p}_g{_g:.2g}"] = (128, "alg", "U", _p, "scaled", _g, "fixed")
VARIANTS["allS_buf_64_g0.016"] = (64, "polon", "UkwD", "buf", "scaled", 1 / 64, "fixed")


def pair_stats(Zt, Zb, om, lam, U, w, kap, diag=True):
    """Statistics of update t (Zt r x d) against partners Zb (n x r x d, weights om summing to 1)."""
    W = kap - w
    o = om.view(-1, 1, 1)
    Vt, Vb = Zt @ U, Zb @ U
    G = Zb @ Zt.T - Vb @ Vt.T
    M = w * G + (Vb * kap) @ Vt.T
    Zbo = Zb * o
    t1 = (1 - lam) * (Zbo * Zb).sum() + lam * Zt.square().sum()
    s = (1 - lam) * (o * Vb.square()).sum((0, 1)) + lam * Vt.square().sum(0)
    CU = (1 - lam) * torch.einsum("nrd,nrk->dk", Zbo, Vb) + lam * (Zt.T @ Vt)
    F = torch.einsum("nrd,nrq->dq", Zbo, M)
    Hh = torch.einsum("nrq,nrk->qk", M * o, Vb)
    out = dict(a=t1 - s.sum(), t1=t1, s=s, CU=CU, CYCU=0.5 * (F @ Vt + Zt.T @ Hh), Q=(o * M.square()).sum(),
               b=(o * G.square()).sum(), gm=(o * G * M).sum(), vmv=(o * Vb * (M @ Vt)).sum((0, 1)),
               N=w * t1 + (W * s).sum())
    if diag:
        YZt = w * Zt.T + U @ (W.unsqueeze(1) * Vt.T)
        a_t = (Zt.T * YZt).sum(1)
        n, r, d = Zb.shape
        a_b = w * (Zbo * Zb).sum((0, 1)) + (Zbo.reshape(n * r, d) * ((Vb.reshape(n * r, -1) * W) @ U.T)).sum(0)
        YF = w * F + U @ (W.unsqueeze(1) * (U.T @ F))
        out.update(aj=(1 - lam) * a_b + lam * a_t, bj=0.5 * ((F * YZt).sum(1) + (YF * Zt.T).sum(1)))
    return out


class Mean:
    """Running mean with the update's own averaging weight, debiased."""

    def __init__(self):
        self.v, self.wt = None, 0.0

    def add(self, x, g):
        self.v = x.clone() * g if self.v is None else self.v * (1 - g) + x * g
        self.wt = self.wt * (1 - g) + g
        return self.get()

    def get(self):
        return self.v / self.wt


def tangent(U, dU):
    S = U.T @ dU
    return dU - U @ (0.5 * (S + S.T))


def retract(X):
    Q, R = torch.linalg.qr(X)
    return Q * torch.sign(R.diagonal()).unsqueeze(0)


def gain(st, name, x, g, dims, mode, fixed):
    """Step gain of a block unit. "fixed": the given gain. "v": η = signal / second moment of the unit's Newton
    displacement x, signal = (‖running mean‖² - ε second moment) / (1 - ε), ε = Σ (normalized averaging weights)² the
    share of one update's noise left in the running mean; the gain that minimizes the expected quadratic model after
    the step (0 when the running mean is indistinguishable from averaged noise, at most 1)."""
    if mode != "v":
        return fixed
    v = st["v"].setdefault(name, dict(m1=None, m2=None, wt=0.0, ss=0.0, eta=[]))
    sq = x.square().sum(dims, keepdim=True) if dims is not None else x.square()
    v["m1"] = x * g if v["m1"] is None else v["m1"] * (1 - g) + x * g
    v["m2"] = sq * g if v["m2"] is None else v["m2"] * (1 - g) + sq * g
    v["ss"] = v["ss"] * (1 - g) ** 2 + g * g
    v["wt"] = v["wt"] * (1 - g) + g
    eps = v["ss"] / v["wt"] ** 2
    if eps > 0.5:
        v["eta"].append(0.0)
        return 0.0
    m1 = v["m1"] / v["wt"]
    m2 = (v["m2"] / v["wt"]).clamp_min(1e-30)
    n1 = m1.square().sum(dims, keepdim=True) if dims is not None else m1.square()
    eta = ((n1 - eps * m2) / ((1 - eps) * m2)).clamp(0.0, 1.0)
    v["eta"].append(eta.mean().item())
    return eta


def online_step(st, Zt, Zb, om, lam, g, blocks, rho_mode, gm=1.0, mode="fixed", burn=False):
    U, w, kap = st["U"], st["w"], st["kap"]
    ps = pair_stats(Zt, Zb, om, lam, U, w, kap, diag="D" in blocks)
    e = st["ema"]
    sbar = e["s"].add(ps["s"], g)
    bbar = e["b"].add(ps["b"], g)
    abar = e["a"].add(ps["a"], g)
    c = (e["N"].add(ps["N"], g) / e["Q"].add(ps["Q"], g)).clamp(0.1, 10.0)
    if "D" in blocks:
        ajbar = e["aj"].add(ps["aj"], g)
    st["n_upd"] += 1
    if burn:
        return
    W = kap - w
    if "U" in blocks:
        rho = bbar / abar
        E = ps["CU"] - c * ps["CYCU"]
        if rho_mode == "newton":
            Wd = torch.where(W.abs() < FLOOR_W * w, -FLOOR_W * w * torch.ones_like(W), W)
            st["n_floor"] += int((W.abs() < FLOOR_W * w).sum())
            nU = tangent(U, E / (c * Wd * sbar.clamp_min(1e-30) * rho))
        elif rho_mode == "scaled":      # out-of-span residual, per column sign(W_i) / λ_i (curvature W_i² λ_i / w, |W_i| ≈ w)
            nU = (E - U @ (U.T @ E)) * (torch.sign(W) / sbar.clamp_min(1e-30))
        else:
            nU = tangent(U, E * W / (c * (W.square() * sbar).max() * rho))
        st["newton_sq"].append((nU.square().sum() / U.shape[1]).item())
        dU = gain(st, "U", nU, g, 0, mode, min(1.0, g * gm)) * nU
        st["step_norm"].append((dU.square().sum() / U.shape[1]).item())
        st["U"] = retract(U + dU)
    if "w" in blocks:
        nw = (ps["a"] - ps["gm"]) / bbar
        w_new = w + gain(st, "w", nw, g, None, mode, g) * nw
        if not bool(w_new > 1e-3 * w):
            st["n_wclamp"] += 1
            w_new = 1e-3 * w
        st["w"] = w_new
    if "k" in blocks:
        nk = (ps["s"] - ps["vmv"]) / sbar.square().clamp_min(1e-30)
        kn = kap + gain(st, "k", nk, g, None, mode, g) * nk
        lo = 1e-4 * st["w"]
        st["n_kclamp"] += int((kn < lo).sum())
        st["kap"] = kn.clamp_min(lo)
    if "D" in blocks:
        ratio = (c * ps["bj"] - ps["aj"]) / ajbar.clamp_min(1e-6 * ajbar.abs().mean())
        st["n_dclip"] += int((ratio.abs() > CLIP_D).sum())
        nD = ratio.clamp(-CLIP_D, CLIP_D)
        dl = gain(st, "D", nD, g, None, mode, g) * nD
        st["m"] = st["m"] * (dl - dl.mean()).exp()


def kl_step(st, Zt, g, blocks, gm=1.0):
    """One update of the linear criterion K^ = tr(Y Z_tᵀ Z_t) - (d - k) log w - Σ log κ_i + Σ log D_j from ONE block:
        ∂K^/∂w = a - (d - k) / w,  ∂K^/∂κ_i = s_i - 1 / κ_i,  ∂K^/∂U = 2 Z_tᵀ V W,  ∂K^/∂Δ_j = 1 - a_j
    (a = ‖Z‖² - ‖V‖², s_i = ‖V e_i‖², a_j = (Z_tᵀ Z_t Y)_jj), with the same rule: gain γ_t times the Newton displacement
    (w, κ, Δ: curvatures (d - k) / w², 1 / κ_i², ≈ 1) and a 1 / L gradient step for U (L = 2 max_i |W_i| λ_i)."""
    U, w, kap = st["U"], st["w"], st["kap"]
    d, k = U.shape
    W = kap - w
    V = Zt @ U
    s = V.square().sum(0)
    a = Zt.square().sum() - s.sum()
    sbar = st["ema"]["s"].add(s, g)
    st["n_upd"] += 1
    if "U" in blocks:
        nU = tangent(U, -(Zt.T @ V) * W / (W.abs() * sbar).max())
        st["newton_sq"].append((nU.square().sum() / k).item())
        dU = min(1.0, g * gm) * nU
        st["step_norm"].append((dU.square().sum() / k).item())
        st["U"] = retract(U + dU)
    if "D" in blocks:
        aj = (Zt.T * (w * Zt.T + U @ (W.unsqueeze(1) * V.T))).sum(1)
        st["n_dclip"] += int(((aj - 1.0).abs() > CLIP_D).sum())
        dl = g * (aj - 1.0).clamp(-CLIP_D, CLIP_D)
        st["m"] = st["m"] * (dl - dl.mean()).exp()
    if "w" in blocks:
        w_new = w + g * w * (1.0 - a * w / (d - k))
        if not bool(w_new > 1e-3 * w):
            st["n_wclamp"] += 1
            w_new = 1e-3 * w
        st["w"] = w_new
    if "k" in blocks:
        kn = kap + g * kap * (1.0 - s * kap)
        lo = 1e-4 * st["w"]
        st["n_kclamp"] += int((kn < lo).sum())
        st["kap"] = kn.clamp_min(lo)


class Subset:
    """All-pairs (different updates) statistics of a set of whitened row blocks, uniform weights."""

    def __init__(self, Zs):
        self.n, self.r = len(Zs), Zs[0].shape[0]
        self.Zf = torch.cat(Zs, 0)
        self.K0 = self.Zf @ self.Zf.T
        blk = torch.arange(self.n * self.r, device=self.Zf.device) // self.r
        self.off = blk.unsqueeze(1) != blk.unsqueeze(0)
        self.np = self.n * (self.n - 1)
        self.t1 = self.Zf.double().square().sum() / self.n
        self.t2 = (self.K0.double().square() * self.off).sum() / self.np
        self.d = self.Zf.shape[1]

    def ev(self, U, w, kap, grad=True, frame=False):
        V = self.Zf @ U
        W = kap - w
        Moff = (w * self.K0 + (V * W) @ V.T) * self.off
        s = V.double().square().sum(0) / self.n
        N = w * self.t1 + (W.double() * s).sum()
        Q = Moff.double().square().sum() / self.np
        out = dict(N=N, Q=Q, J=(1.0 - N / (self.d * Q).sqrt()).item(), c=(N / Q).item(), s=s)
        if grad:
            out["CU"] = self.Zf.T @ V / self.n
            out["CYCU"] = self.Zf.T @ (Moff @ V) / self.np
        if frame:
            zeta = (V * ((self.K0 * self.off) @ V)).double().sum(0) / self.np
            Sb = torch.einsum("nrk,nrl->nkl", V.view(self.n, self.r, -1), V.view(self.n, self.r, -1)).double()
            Ss = Sb.sum(0)
            H = (Ss * Ss - (Sb * Sb).sum(0)) / self.np
            out["frame"] = dict(d=self.d, t1=self.t1, t2=self.t2, s=s, zeta=zeta, H=0.5 * (H + H.T))
        return out


def solve_pos(fr, w_old, kap_old):
    """Level + per-direction weights by the normal equations; indefinite solutions are clamped to κ_i >= 1e-4 w, and
    a non-positive level keeps the old scalars. Returns (w, κ, clamped count)."""
    from lora_playground import metric_conditions as mc
    w0, wv = mc.solve_weights(fr)
    if not bool(w0 > 0):
        return w_old, kap_old, -1
    kap = (w0 + wv)
    bad = int((kap < 1e-4 * w0).sum())
    return float(w0), kap.clamp_min(1e-4 * w0).float(), bad


def newton_dir(U, w, kap, ev, rho=None):
    """Out-of-span residual P E and the Gauss-Newton step of the rule at gain 1."""
    W = kap - w
    c = ev["c"]
    E = ev["CU"] - c * ev["CYCU"]
    step = tangent(U, E * W / (c * (W.square() * ev["s"].float()).max() * rho))
    return E - U @ (U.T @ E), step


def selftest():
    torch.manual_seed(0)
    dt = torch.float64
    d, k, r, n = 40, 6, 5, 7
    col = torch.linspace(0.3, 2.0, d, dtype=dt)
    Z = torch.randn(n, r, d, dtype=dt) * col
    U0 = torch.linalg.qr(torch.randn(d, k, dtype=dt)).Q
    w0, kap0 = 0.7, 0.7 - 0.5 * torch.rand(k, dtype=dt)
    om = torch.rand(n - 1, dtype=dt)
    om = om / om.sum()
    lam = 0.3

    def member(U, w, kap):
        return w * torch.eye(d, dtype=dt) + (U * (kap - w)) @ U.T

    # (1) the buffered stochastic objective against autograd, all four blocks
    U = U0.clone().requires_grad_(True)
    w = torch.tensor(w0, dtype=dt, requires_grad=True)
    kap = kap0.clone().requires_grad_(True)
    dl = torch.zeros(d, dtype=dt, requires_grad=True)
    Zs = Z * (-0.5 * dl).exp()
    A = [Zs[i].T @ Zs[i] for i in range(n)]
    Y = member(U, w, kap)
    lin = (1 - lam) * sum(om[i] * (Y * A[i]).sum() for i in range(n - 1)) + lam * (Y * A[n - 1]).sum()
    Lh = d - 2 * lin + sum(om[i] * (Y @ A[i] @ Y @ A[n - 1]).diagonal().sum() for i in range(n - 1))
    gU, gw, gk, gd = torch.autograd.grad(Lh, [U, w, kap, dl])
    ps = pair_stats(Z[n - 1], Z[:n - 1], om, lam, U0, w0, kap0)
    rel = lambda x, y: ((x - y).norm() / y.norm()).item()
    errs = dict(U=rel(-4 * (ps["CU"] - ps["CYCU"]) * (kap0 - w0), gU), w=rel(-2 * ps["a"] + 2 * ps["gm"], gw),
                kappa=rel(-2 * ps["s"] + 2 * ps["vmv"], gk), logD=rel(2 * (ps["aj"] - ps["bj"]), gd))
    # (2) expectation: updates drawn independently from the empirical law of n blocks -> the mean of the one-pair
    #     gradient (λ = ½) over all n² ordered pairs is the exact gradient of L at C = mean A
    C = sum(Z[i].T @ Z[i] for i in range(n)) / n
    U = U0.clone().requires_grad_(True)
    w = torch.tensor(w0, dtype=dt, requires_grad=True)
    kap = kap0.clone().requires_grad_(True)
    dl = torch.zeros(d, dtype=dt, requires_grad=True)
    sc = (-0.5 * dl).exp()
    Cs = C * sc.unsqueeze(1) * sc.unsqueeze(0)
    Y = member(U, w, kap)
    L = d - 2 * (Y * Cs).sum() + (Y @ Cs @ Y @ Cs).diagonal().sum()
    eU, ew, ek, ed = torch.autograd.grad(L, [U, w, kap, dl])
    acc = None
    one = torch.ones(1, dtype=dt)
    for i in range(n):
        for j in range(n):
            ps = pair_stats(Z[j], Z[i:i + 1], one, 0.5, U0, w0, kap0)
            g = [-4 * (ps["CU"] - ps["CYCU"]) * (kap0 - w0), -2 * ps["a"] + 2 * ps["gm"], -2 * ps["s"] + 2 * ps["vmv"],
                 2 * (ps["aj"] - ps["bj"])]
            acc = g if acc is None else [x + y for x, y in zip(acc, g)]
    acc = [x / (n * n) for x in acc]
    errs.update(E_U=rel(acc[0], eU), E_w=rel(acc[1], ew), E_kappa=rel(acc[2], ek), E_logD=rel(acc[3], ed))
    # (3) Monte-Carlo: Gaussian rows with covariance Σ / r, fresh pairs; the mean gradient against the exact one at Σ
    Sg = torch.diag(col.square()) + 0.5 * torch.outer(col, col)
    Lc = torch.linalg.cholesky(Sg)
    U = U0.clone().requires_grad_(True)
    Y = member(U, torch.tensor(w0, dtype=dt), kap0)
    L = d - 2 * (Y * Sg).sum() + (Y @ Sg @ Y @ Sg).diagonal().sum()
    eU, = torch.autograd.grad(L, [U])
    npair, acc, sq = 20000, torch.zeros(d, k, dtype=dt), 0.0
    for _ in range(npair):
        Zp = (torch.randn(2, r, d, dtype=dt) @ Lc.T) / math.sqrt(r)
        ps = pair_stats(Zp[1], Zp[:1], one, 0.5, U0, w0, kap0, diag=False)
        g = -4 * (ps["CU"] - ps["CYCU"]) * (kap0 - w0)
        acc += g
        sq += g.square().sum().item()
    mean = acc / npair
    mc_se = math.sqrt(max(sq / npair - mean.square().sum().item(), 0.0) / npair)
    errs["MC_U_abs"] = (mean - eU).norm().item()
    print(f"selftest relative errors: { {k_: f'{v:.1e}' for k_, v in errs.items()} }")
    print(f"Monte-Carlo ({npair} fresh pairs): ‖mean g^ - g‖ {errs['MC_U_abs']:.3f} vs its standard error {mc_se:.3f}, ‖g‖ {eU.norm().item():.3f}")
    # (4) Subset all-pairs = the mean of pair_stats over ordered pairs s != t
    S = Subset([Z[i] for i in range(n)])
    ev = S.ev(U0, w0, kap0)
    acc = torch.zeros(d, k, dtype=dt)
    for i in range(n):
        for j in range(n):
            if i != j:
                acc += pair_stats(Z[j], Z[i:i + 1], one, 0.5, U0, w0, kap0, diag=False)["CYCU"]
    errs["subset_CYCU"] = rel(ev["CYCU"], acc / (n * (n - 1)))
    errs["subset_CU"] = rel(ev["CU"], C @ U0)
    exact = {k_: v for k_, v in errs.items() if k_ != "MC_U_abs"}
    assert max(exact.values()) < 1e-9, errs
    assert errs["MC_U_abs"] < 4 * mc_se, (errs["MC_U_abs"], mc_se)
    print("ONLINE_FAMILY_SELFTEST_OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side")
    ap.add_argument("--rows", default=None)
    ap.add_argument("--steps", default="128,200,250,300")
    ap.add_argument("--ref", type=int, default=128)
    ap.add_argument("--variants", default="all")
    ap.add_argument("--dirs_dir", default="results/dmm_dirs")
    ap.add_argument("--save_dir", default=SAVE)
    ap.add_argument("--delta", type=float, default=1e-8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--erm_n", default="50,25,100", help="fit updates in the erm diagnostic (50 ≈ one memory of the running average)")
    ap.add_argument("--kl", action="store_true", help="also run the linear-criterion variants (kl_*; a minimal hook, not analysed here)")
    ap.add_argument("--no_diag", action="store_true", help="skip the snr / lag / batch diagnostics")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    from consistent_alt import Dense
    from dmm_derived import NS, ROWS, Sketch
    from dmm_heldout import whiten
    from dmm_replay import due
    from dmm_residual import leftover_h
    from family_cross_optimum import jx64
    from joint_family_ceiling import eig_desc
    from lora_playground import metric_conditions as mc
    from lora_playground.warm_sketch import probe_columns

    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows or ROWS, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    names = [x for x in VARIANTS if a.kl or VARIANTS[x][6] != "kl"] if a.variants == "all" else [x for x in a.variants.split(",") if x]
    edt = torch.float64 if d <= 2048 else torch.float32
    dj = {x["step"]: x for x in json.load(open(os.path.join(a.dirs_dir, f"{a.side}_s0.json")))["rows"]}
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sk = Sketch(d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 2), dev, U0, G0, "top")
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    one = torch.ones(d, device=dev)
    fit_t, fit_Z = [], []
    states, ref_state, p1 = {}, None, None
    out = dict(side=a.side, d=d, k=k, r=r, steps=steps, variants={nm: list(VARIANTS[nm]) for nm in names}, rows=[], timing={})

    def coords():
        Tb = sum(T[:3]) / 3
        tau = Tb.diagonal().amax()
        return Tb, tau, Tb.diagonal() / tau + a.delta

    def target(Tm, tau, Dp):
        M = mc.sym(Tm / tau)
        M.diagonal().add_(a.delta)
        return whiten(M, Dp)

    def wsolve(U, m, tau, Dp):
        """Scalars of a FIXED basis from the dense fit streams (cross products of two different streams)."""
        Cs = [target(T[i], tau, Dp * m) for i in range(3)]
        fr = None
        for i, j in ((0, 1), (0, 2), (1, 2)):
            fi = Dense(Cs[i], Cs[j]).frame(U)
            fr = fi if fr is None else {key: (fr[key] + fi[key] if key != "d" else d) for key in fi}
        fr = {key: (v / 3 if key != "d" else d) for key, v in fr.items()}
        w0, wv = mc.solve_weights(fr)
        w0 = float(w0)
        if not w0 > 0:
            return None
        return w0, (w0 + wv.float()).clamp_min(1e-4 * w0)

    def topk(m, Tb, tau, Dp):
        lam, V = eig_desc(target(Tb, tau, Dp * m), edt)
        return V[:, :k].float().contiguous(), lam[:k].float()

    def new_state(init, Tb, tau, Dp):
        if init == "polon":
            st = dict(U=sk.U.clone(), w=torch.ones((), device=dev), kap=1.0 / sk.K, m=one.clone())
        else:
            st = dict(U=ref_state["U"].clone(), w=ref_state["w"].clone(), kap=ref_state["kap"].clone(), m=ref_state["m"].clone())
        st.update(ema={key: Mean() for key in ("s", "b", "a", "N", "Q", "aj")}, n_upd=0, n_floor=0, n_wclamp=0, n_kclamp=0,
                  n_dclip=0, step_norm=[], newton_sq=[], v={}, U_start=st["U"].clone())
        return st

    def whitened(idx, q):
        return torch.stack([fit_Z[i] for i in idx]) * q.rsqrt()

    for t in range(1, steps[-1] + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s < 3:
            sk.observe(Z, t, cb)
        if due(t, every, warm) and sk.seen:
            sk.refresh(raws[t - 1], t)
        Tb, tau, Dp = coords()
        if s < 3:
            # ---- one online update per variant: the current fit update against earlier ones
            for nm, st in states.items():
                start, init, blocks, partner, rho, gm, mode = VARIANTS[nm]
                if not fit_t:
                    continue
                tu = time.time()
                q = tau * Dp * st["m"] / (1.0 - cb ** t)     # the running average is not debiased: E T(t) = (1 - β^t) E A
                idx = [len(fit_t) - 1] if partner == "lag1" else list(range(max(0, len(fit_t) - BUF), len(fit_t)))
                om = torch.tensor([cb ** (t - fit_t[i]) for i in idx], device=dev)
                g = 1.0 - cb ** (t - fit_t[-1])
                if mode == "kl":
                    kl_step(st, Z * q.rsqrt(), g, blocks, gm)
                    out["timing"].setdefault(nm, []).append(time.time() - tu)
                    continue
                online_step(st, Z * q.rsqrt(), whitened(idx, q), om / om.sum(), 0.5 if partner == "lag1" else g, g, blocks, rho, gm, mode,
                            burn=(partner == "lag1" and st["n_upd"] < 6))
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                out["timing"].setdefault(nm, []).append(time.time() - tu)
            fit_t.append(t)
            fit_Z.append(Z)
        if t == a.ref:
            # the algorithm's member at the reference step: D0 exp(θ p1), exact top-k of the pooled sample average, dense scalars
            R0 = target(Tb, tau, Dp)
            h = leftover_h(R0, sk.U)
            p1 = h.log() - h.log().mean()
            theta = float(dj[t]["theta"]["d1_nm"][0]) if t in dj else 0.0
            m_alg = (theta * p1).exp()
            Ua, _ = topk(m_alg, Tb, tau, Dp)
            ws = wsolve(Ua, m_alg, tau, Dp)
            ref_state = dict(U=Ua, w=torch.tensor(ws[0], device=dev), kap=ws[1], m=m_alg, theta=theta, tau=tau.clone(), Dp=Dp.clone(),
                             n_fit=len(fit_t))
            out["theta_ref"] = theta
            del R0
        for nm in names:
            if VARIANTS[nm][0] == t and nm not in states:
                states[nm] = new_state(VARIANTS[nm][1], Tb, tau, Dp)
        if t not in steps:
            continue
        ts = time.time()
        C4, C5 = target(T[4], tau, Dp).double(), target(T[5], tau, Dp).double()
        S = lambda m, w, U, kap: jx64(C4, C5, (-m.log(), float(w), U, torch.diag(kap - float(w))))
        Cbar = 0.5 * (C4 + C5)

        def KL(m, w, U, kap):
            """Held-out K at the member's best scale, per coordinate: log(tr(Y C̄) / d) + 1 - log det(Y) / d + mean log m."""
            se = m.rsqrt().double()
            Ch = Cbar * se.unsqueeze(1) * se.unsqueeze(0)
            Ud, Wk = U.double(), (kap - float(w)).double()
            N = float(w) * Ch.diagonal().sum() + (Wk * ((Ch @ Ud) * Ud).sum(0)).sum()
            ld = (d - k) * math.log(float(w)) + kap.double().log().sum()
            return (torch.log(N / d) + 1.0 - ld / d + m.double().log().mean()).item()

        row = dict(step=t, J={}, K={}, ov={}, info={})
        row["J"]["polon"] = S(one, 1.0, sk.U, 1.0 / sk.K)
        row["K"]["polon"] = KL(one, 1.0, sk.U, 1.0 / sk.K)
        row["ref_json"] = dict(polon=dj.get(t, {}).get("J", {}).get("polon"), d1_nm=dj.get(t, {}).get("J", {}).get("d1_nm"),
                               fam_fwd=dj.get(t, {}).get("J", {}).get("fam_fwd"))
        f0 = None
        pth = os.path.join(a.save_dir, f"{a.side}_step{t}.pt")
        if os.path.exists(pth):
            sv = torch.load(pth, map_location=dev, weights_only=False)
            f0 = torch.linalg.qr((sv["D0"].sqrt() * (-0.5 * sv["F0"]["a"]).exp()).unsqueeze(1) * sv["F0"]["G"]).Q
            row["ref_pt"] = dict(F0=sv["F0"]["score"], F1=sv["F1"]["score"])
            del sv
        ovl = lambda A, B: ((A.T @ B).square().sum() / k).item()
        raw_q = lambda U, m: torch.linalg.qr((Dp * m).sqrt().unsqueeze(1) * U).Q
        tops = {}

        def top_at(m, key):
            if key not in tops:
                tops[key] = topk(m, Tb, tau, Dp)[0]
            return tops[key]

        if ref_state is not None:
            m_alg = ref_state["m"]
            Ut = top_at(m_alg, "alg")
            ws = wsolve(Ut, m_alg, tau, Dp)
            row["J"]["top_algD"] = S(m_alg, ws[0], Ut, ws[1]) if ws else None
            row["K"]["top_algD"] = KL(m_alg, ws[0], Ut, ws[1]) if ws else None
            if f0 is not None:
                row["ov"]["top_algD|F0"] = ovl(raw_q(Ut, m_alg), f0)
                row["ov"]["polon|F0"] = ovl(raw_q(sk.U, one), f0)
            row["ov"]["polon|top_D0"] = ovl(sk.U, top_at(one, "D0"))
        for nm, st in states.items():
            m, U, w, kap = st["m"], st["U"], st["w"], st["kap"]
            if not all(bool(torch.isfinite(x).all()) for x in (m, U, kap, torch.as_tensor(w))) or float(m.max() / m.min()) > 1e12:
                row["J"][nm] = None
                row["info"][nm] = dict(diverged=True, n_upd=st["n_upd"])
                continue
            row["J"][nm] = S(m, w, U, kap)
            ws = wsolve(U, m, tau, Dp)
            row["J"][nm + "|solved"] = S(m, ws[0], U, ws[1]) if ws else None
            row["K"][nm] = KL(m, w, U, kap)
            key = "alg" if VARIANTS[nm][1] == "alg" and "D" not in VARIANTS[nm][2] else ("D0" if float((m - 1).abs().max()) == 0 else nm)
            Ut = top_at(m, key)
            row["ov"][nm + "|top"] = ovl(U, Ut)
            row["ov"][nm + "|start"] = ovl(U, st["U_start"])
            if key == nm:
                wt = wsolve(Ut, m, tau, Dp)
                row["J"][nm + "|top_ownD"] = S(m, wt[0], Ut, wt[1]) if wt else None
            if f0 is not None:
                row["ov"][nm + "|F0"] = ovl(raw_q(U, m), f0)
            sn = st["step_norm"]
            row["info"][nm] = dict(n_upd=st["n_upd"], w=float(st["w"]), c=float(st["ema"]["N"].get() / st["ema"]["Q"].get()) if st["ema"]["N"].v is not None else None,
                                   kap_over_w=[float(x) for x in (kap / w).quantile(torch.tensor([0.0, 0.5, 1.0], device=dev))],
                                   m_logstd=m.log().std().item(), n_floor=st["n_floor"], n_wclamp=st["n_wclamp"], n_kclamp=st["n_kclamp"],
                                   n_dclip=st["n_dclip"], step_norm_mean=sum(sn) / max(len(sn), 1),
                                   newton_sq_mean=sum(st["newton_sq"]) / max(len(st["newton_sq"]), 1),
                                   eta={key: sum(v["eta"][-20:]) / max(len(v["eta"][-20:]), 1) for key, v in st["v"].items()})
        row["s"] = time.time() - ts
        out["rows"].append(row)
        Fm = lambda v: "  -  " if v is None else f"{v:.4f}"
        print(f"## {a.side} step {t}: polon {Fm(row['J']['polon'])} (json {Fm(row['ref_json']['polon'])}) alg d1_nm {Fm(row['ref_json']['d1_nm'])} "
              f"top@algD {Fm(row['J'].get('top_algD'))} | F1 {Fm(row.get('ref_pt', {}).get('F1'))} F0 {Fm(row.get('ref_pt', {}).get('F0'))} [{row['s']:.0f}s, total {time.time() - t0:.0f}s]", flush=True)
        for nm in states:
            inf = row["info"][nm]
            if inf.get("diverged"):
                print(f"   {nm:18s} DIVERGED (non-finite or degenerate state) after {inf['n_upd']} updates", flush=True)
                continue
            print(f"   {nm:24s} K {row['K'][nm]:+.4f} J× {Fm(row['J'][nm])} solved {Fm(row['J'][nm + '|solved'])} top@ownD {Fm(row['J'].get(nm + '|top_ownD'))} | overlap top {row['ov'][nm + '|top']:.3f} "
                  f"start {row['ov'][nm + '|start']:.3f} F0 {Fm(row['ov'].get(nm + '|F0'))} | n {inf['n_upd']} w {inf['w']:.3g} c {Fm(inf['c'])} m-logstd {inf['m_logstd']:.3f} "
                  f"clamps κ {inf['n_kclamp']} w {inf['n_wclamp']} D {inf['n_dclip']} floor {inf['n_floor']} | ‖step‖²/col {inf['step_norm_mean']:.2e} ‖Newton‖²/col {inf['newton_sq_mean']:.2e} "
                  f"η { {k_: f'{v:.1e}' for k_, v in inf['eta'].items()} }", flush=True)
        del C4, C5, Cbar, tops, f0
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump({**out, "timing": {nm: sum(tl) / max(len(tl), 1) for nm, tl in out["timing"].items()}}, open(a.out, "w"), indent=1)

    out["timing"] = {nm: sum(tl) / max(len(tl), 1) for nm, tl in out["timing"].items()}
    if not a.no_diag and ref_state is not None:
        rs = ref_state
        q = rs["tau"] * rs["Dp"] * rs["m"] / (1.0 - cb ** a.ref)
        U, w, kap = rs["U"], float(rs["w"]), rs["kap"]
        post = list(range(rs["n_fit"], len(fit_t)))
        Zw = lambda idx: [fit_Z[i] * q.rsqrt() for i in idx]
        Tb, tau, Dp = coords()
        # ---- held-out dense gradient at the reference member (streams 4, 5 at the last step), in the reference coordinates
        Dn = Dense(whiten(mc.sym(T[4]) + a.delta * tau * torch.eye(d, device=dev), q), whiten(mc.sym(T[5]) + a.delta * tau * torch.eye(d, device=dev), q))
        CUh, CYCUh = Dn.eu(U, w, kap - w)
        frh = Dn.frame(U)
        Wd = (kap - w).double()
        Nh = w * frh["t1"] + Wd @ frh["s"]
        Qh = w * w * frh["t2"] + 2 * w * (Wd @ frh["zeta"]) + Wd @ frh["H"] @ Wd
        evh = dict(CU=CUh, CYCU=CYCUh, c=(Nh / Qh).item(), s=frh["s"])
        rho_h = ((frh["t2"] - 2 * frh["zeta"].sum() + frh["H"].sum()) / (frh["t1"] - frh["s"].sum())).item()   # tr((PCP)²) / tr(PC)
        gh_raw, gh_nw = newton_dir(U, w, kap, evh, rho_h)
        del Dn
        # ---- snr: independent all-pairs estimates on disjoint subsets of the later updates
        snr = dict(n_post=len(post), c_heldout=evh["c"], rho=rho_h, heldout=dict(raw=gh_raw.square().sum().item(), newton=gh_nw.square().sum().item()))

        def grads(idx):
            ev = Subset(Zw(idx)).ev(U, w, kap)
            ev["c"] = evh["c"]
            return newton_dir(U, w, kap, ev, rho_h)

        for label, groups in (("halves", [post[i::2] for i in range(2)]), ("quarters", [post[i::4] for i in range(4)]),
                              ("eighths", [post[i::8] for i in range(8)]),
                              ("pairs", [post[2 * i:2 * i + 2] for i in range(len(post) // 2)])):
            gs = [grads(g_) for g_ in groups]
            rec = dict(n_blocks=len(groups[0]), n_est=len(gs))
            for j, key in enumerate(("raw", "newton")):
                tot = sum(g_[j] for g_ in gs)
                sq = sum(g_[j].square().sum().item() for g_ in gs)
                ne = len(gs)
                sig = (tot.square().sum().item() - sq) / (ne * (ne - 1))
                rec[key] = dict(signal=sig, var=sq / ne - sig, cos_mean_heldout=((tot * (gh_raw, gh_nw)[j]).sum() / (tot.norm() * (gh_raw, gh_nw)[j].norm())).item(),
                                mean_sq=(tot / ne).square().sum().item())
            snr[label] = rec
            print(f"   snr {label:8s} ({rec['n_est']} estimates of {rec['n_blocks']} updates): raw signal {rec['raw']['signal']:.3e} var {rec['raw']['var']:.3e} cos(held-out) {rec['raw']['cos_mean_heldout']:+.3f} | "
                  f"newton signal {rec['newton']['signal']:.3e} var {rec['newton']['var']:.3e} cos(held-out) {rec['newton']['cos_mean_heldout']:+.3f}", flush=True)
            del gs
        out["snr"] = snr
        # ---- lag dependence of the cross statistics at the reference member
        lag = []
        Zp = Zw(post)
        Vp = [z @ U for z in Zp]
        for l in (1, 2, 3, 6, 12, 24, 48):
            qs, bs, gaps = [], [], []
            for i in range(len(post) - l):
                X = Zp[i] @ Zp[i + l].T
                G = X - Vp[i] @ Vp[i + l].T
                qs.append((w * G + (Vp[i] * kap) @ Vp[i + l].T).square().sum().item())
                bs.append(G.square().sum().item())
                gaps.append(fit_t[post[i + l]] - fit_t[post[i]])
            qt, bt = torch.tensor(qs), torch.tensor(bs)
            lag.append(dict(lag=l, mean_gap_steps=sum(gaps) / len(gaps), n=len(qs), Q=qt.mean().item(), Q_se=(qt.std() / math.sqrt(len(qs))).item(),
                            b=bt.mean().item(), b_se=(bt.std() / math.sqrt(len(bs))).item()))
            print(f"   lag {l:2d} (≈{lag[-1]['mean_gap_steps']:.0f} steps, {len(qs)} pairs): Q^ {lag[-1]['Q']:.4e} ± {lag[-1]['Q_se']:.1e}  b^ {lag[-1]['b']:.4e} ± {lag[-1]['b_se']:.1e}", flush=True)
        out["lag"] = lag
        del Zp, Vp
        # ---- batch limit: all-pairs Gauss-Newton sweeps on half the later updates, forward acceptance on the other half
        out["batch"] = []
        for t in steps:
            if t <= a.ref:
                continue
            idx = [i for i in post if fit_t[i] <= t]
            if len(idx) < 16:
                continue
            SA = Subset(Zw(idx[0::2]))
            Bi = idx[1::2]
            SB, SB1, SB2 = Subset(Zw(Bi)), Subset(Zw(Bi[0::2])), Subset(Zw(Bi[1::2]))
            Ub, wb, kb = U.clone(), w, kap.clone()
            log = []
            for sw in range(40):
                evA = SA.ev(Ub, wb, kb, grad=False, frame=True)
                wn, kn, bad = solve_pos(evA["frame"], wb, kb)
                jB = lambda Ux, S_=SB: S_.ev(Ux, wn, kn, grad=False)["J"]
                j_keep, j_new = SB.ev(Ub, wb, kb, grad=False)["J"], jB(Ub)
                d1 = SB1.ev(Ub, wb, kb, grad=False)["J"] - SB1.ev(Ub, wn, kn, grad=False)["J"]
                d2 = SB2.ev(Ub, wb, kb, grad=False)["J"] - SB2.ev(Ub, wn, kn, grad=False)["J"]
                acc_w = (j_keep - j_new) > abs(d1 - d2) / 2
                if not acc_w:
                    wn, kn = wb, kb
                evA = SA.ev(Ub, wn, kn)
                frA = SA.ev(Ub, wn, kn, grad=False, frame=True)["frame"]
                rhoA = ((frA["t2"] - 2 * frA["zeta"].sum() + frA["H"].sum()) / (frA["t1"] - frA["s"].sum())).item()
                _, stepA = newton_dir(Ub, wn, kn, evA, rhoA)
                j0 = jB(Ub)
                best = None
                for tg in [2.0 ** e_ for e_ in range(6, -9, -1)]:
                    Uc = retract(Ub + tg * stepA)
                    drop = j0 - jB(Uc)
                    se = abs((jB(Ub, SB1) - jB(Uc, SB1)) - (jB(Ub, SB2) - jB(Uc, SB2))) / 2
                    if drop > se and (best is None or drop > best[0]):
                        best = (drop, se, tg, Uc)
                rec = dict(sweep=sw, weights_accepted=bool(acc_w), clamped=bad, J_B=j0, step_sq_per_col=(stepA.square().sum() / k).item(),
                           accepted=None if best is None else dict(t=best[2], drop=best[0], se=best[1]))
                log.append(rec)
                wb, kb = wn, kn
                if best is None:
                    break
                Ub = best[3]
            del SA, SB, SB1, SB2
            Tb, tau, Dp = coords() if t == steps[-1] else (None, None, None)
            res = dict(step=t, n_A=len(idx[0::2]), n_B=len(Bi), sweeps=log, moved=1.0 - ((U.T @ Ub).square().sum() / k).item())
            if t == steps[-1]:
                m_ref_now = q / (tau * Dp)
                C4, C5 = target(T[4], tau, Dp).double(), target(T[5], tau, Dp).double()
                Sx = lambda Ux, wx, kx: jx64(C4, C5, (-m_ref_now.log(), float(wx), Ux, torch.diag(kx - float(wx))))
                ws0, ws1 = wsolve(U, m_ref_now, tau, Dp), wsolve(Ub, m_ref_now, tau, Dp)
                res.update(J_ref_frozen=Sx(U, w, kap), J_batch_own=Sx(Ub, wb, kb), J_ref_solved=Sx(U, *ws0) if ws0 else None,
                           J_batch_solved=Sx(Ub, *ws1) if ws1 else None)
                del C4, C5
            out["batch"].append(res)
            print(f"   batch to step {t}: {len(idx)} later updates, {len(log)} sweeps, accepted {[x['accepted']['t'] if x['accepted'] else 0 for x in log]}, "
                  f"moved {res['moved']:.4f}, J× {res.get('J_ref_solved')} -> {res.get('J_batch_solved')} (own scalars {res.get('J_ref_frozen')} -> {res.get('J_batch_own')})", flush=True)
    if not a.no_diag and ref_state is not None:
        # ---- erm: the in-memory limit of ANY online rule for the directions. Start: the exact top-k of the sample average
        # at the last step (the fallback), D fixed. 30 sweeps of [scalars by the normal equations, a 1 / L gradient step
        # with an in-sample line search] on the all-pairs objective of the last --erm_n fit updates (uniform weights,
        # no own-step products); J× after selected sweeps.
        Tb, tau, Dp = coords()
        m_e = ref_state["m"]
        q = tau * Dp * m_e / (1.0 - cb ** steps[-1])
        C4, C5 = target(T[4], tau, Dp).double(), target(T[5], tau, Dp).double()
        Sx = lambda Ux, wx, kx: jx64(C4, C5, (-m_e.log(), float(wx), Ux, torch.diag(kx - float(wx))))
        out["erm"] = {}
        for n_e in [int(x) for x in a.erm_n.split(",") if int(x) <= len(fit_t)]:
            idx = list(range(len(fit_t) - n_e, len(fit_t)))
            SE = Subset([fit_Z[i] * q.rsqrt() for i in idx])
            Utop = topk(m_e, Tb, tau, Dp)[0]
            ws0 = wsolve(Utop, m_e, tau, Dp)
            erm = dict(n=len(idx), pairs=len(idx) * (len(idx) - 1) // 2)
            print(f"   erm on the last {n_e} fit updates ({erm['pairs']} pairs)", flush=True)
            for kind in (("L", "scaled") if n_e == 50 else ("scaled",)):
                # "L": the rule's 1 / L gradient direction; "scaled": consistent_alt's per-column direction P E sign(W_i) / λ_i
                Ue, (we, ke) = Utop.clone(), ws0
                erm[kind] = []

                def record(sw, tg):
                    wd = wsolve(Ue, m_e, tau, Dp)
                    rec = dict(sweep=sw, t=tg, J_in=SE.ev(Ue, we, ke, grad=False)["J"], Jx_own=Sx(Ue, we, ke), Jx_solved=Sx(Ue, *wd) if wd else None,
                               overlap_top=((Utop.T @ Ue).square().sum() / k).item())
                    erm[kind].append(rec)
                    print(f"   erm[{kind}] sweep {sw:2d} (step t {tg}): in-sample J^ {rec['J_in']:.4f}  J× own scalars {rec['Jx_own']:.4f}  dense scalars {rec['Jx_solved']:.4f}  "
                          f"overlap with top-k {rec['overlap_top']:.3f}", flush=True)

                record(0, None)
                for sw in range(1, 31):
                    ev = SE.ev(Ue, we, ke, grad=False, frame=True)
                    we, ke, _ = solve_pos(ev["frame"], we, ke)
                    ev = SE.ev(Ue, we, ke, grad=True, frame=True)
                    fr = ev["frame"]
                    rho = ((fr["t2"] - 2 * fr["zeta"].sum() + fr["H"].sum()) / (fr["t1"] - fr["s"].sum())).item()
                    Eperp, stp = newton_dir(Ue, we, ke, ev, rho)
                    if kind == "scaled":
                        stp = Eperp * (torch.sign(ke - we) / ev["s"].float().clamp_min(1e-30))
                    best = (ev["J"], 0.0, Ue)
                    for tg in [2.0 ** e_ for e_ in range(8, -9, -1)]:
                        Uc = retract(Ue + tg * stp)
                        jc = SE.ev(Uc, we, ke, grad=False)["J"]
                        if jc < best[0]:
                            best = (jc, tg, Uc)
                    Ue = best[2]
                    if sw in (1, 2, 3, 5, 10, 20, 30) or best[1] == 0.0:
                        record(sw, best[1])
                    if best[1] == 0.0:
                        break
            out["erm"][str(n_e)] = erm
            del SE
        del C4, C5
    out["total_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"ONLINE_FAMILY_OK {a.side} rows {len(out['rows'])} of {len(steps)} variants {len(states)} of {len(names)} total {out['total_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

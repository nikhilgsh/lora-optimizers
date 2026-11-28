"""Debiased, prior-free window statistics for the diagonal + rank-k family, and the refresh rules that use them, on
captured early-training rows (same files as scripts/diag/dmm_replay.py), scored on the next interval against an
independent reference.

Streams. Training steps are split three ways, stream j = steps with t % 3 == j, each an EMA with decay b = β₂³ per
update (the time constant of the production sketch in steps; one update per 3 steps instead of per 2):
  stream 0   everything is FITTED on it: polon's sketch, the raw diagonal (diag T0), the window statistics
  streams 1, 2   dense EMAs T1, T2, only scored against.
Scores of a metric Q̂ (X = Q̂⁻¹, all in the coordinates D_t = diag T0 / max + δ of the scoring step, M_j = T_j / max
diag T0 + δ I whitened by D_t):
  J    = 1 - tr(X C0) / sqrt(d tr(X C0 X C0))                 the sample score (the fit stream's own dense EMA)
  J×   = 1 - tr(X C̄) / sqrt(d tr(X C1 X C2)),  C̄ = (C1 + C2)/2   the cross score: C1, C2 independent of the fit and of
         each other, so neither the numerator nor the quadratic form carries a same-sample term.

Window statistics (the estimators). Between two refreshes polon's basis U (d x k, orthonormal in the coordinates Dw =
raw at the last refresh) and probe columns G are fixed. Per stream-0 update u with rows Zw = Z Dw^-1/2 (C_u = ZwᵀZw is
one sample of the population C; the r rows of an update share one minibatch gradient, so the independent unit is the
update), with EMA weights w_u = (1 - b) b^age restarted at the refresh (no re-seeded prior enters):
  linear     Y = Σ w_u C_u U (d x k),  x = Σ w_u diag C_u,  s1 = Σ w_u            -> S = UᵀY / s1,  t1 = Σx / s1
  quadratic  only products of DIFFERENT updates, weight c = s1² - Σ w_u²:
     E  = [(PY)ᵀ(PY) - Σ w_u² (P C_u U)ᵀ(P C_u U)] / c        (UᵀC P C U;  P = I - UUᵀ)
     S2 = [(UᵀY)² - Σ w_u² (UᵀC_uU)²] / c                      (S²),   Z = E + S2  (UᵀC²U)
     b  = (d/p) [‖Σ w_u P C_u P G‖² - Σ w_u² ‖P C_u P G‖²] / c   (tr (PCP)²; Hutchinson on the p probe columns)
     t2 = b + 2 tr E + tr S2                                   (tr C²),   a = t1 - tr S   (tr PCP)
  These are unbiased for the window's population C when updates are independent; the window's weights are the EMA's
  own, renormalized (s1, c), so a window estimates the same population the full EMA does and differs from it by
  variance only (plus drift inside the EMA's memory). A window with fewer than two updates has c = 0: no quadratic
  statistic exists and every rule falls back to polon at that refresh.
  Cost per update beyond the sketch's own Zwᵀ(Zw [U | G]): the r x r Gram Zw Zwᵀ (r² d), k x k products, and
  P Zwᵀ(Zw P G) (2 r d p + 4 d k p).
Rules (what is written at a refresh; same rank, same step cost; `w0` = weight of the complement in X = Q̂⁻¹, polon's
is 1 in unit-diagonal coordinates):
  R0   polon (KL selection, K = Nyström Ritz values, level 1).
  R1   polon's new U, K;  level z = (b / a)(d / t1) = S2/S1 of what the PREVIOUS basis left, in unit-mean-diagonal
       coordinates:  K <- K / z.
  R2   polon's new U; K_i = Rayleigh quotients of the window's C on the new basis, from the previous basis's linear
       statistics: with V = sc ∘ U_new (old coordinates), V = U M + R:  VᵀCV = MᵀSM + MᵀUᵀCR + (·)ᵀ + RᵀCR, the first
       three terms from Y (exact), RᵀCR modeled as (a / (d - k)) RᵀR (the complement's mean level: C outside span(U)
       is not in the statistics);  level as R1. No quadratic statistic of the new basis exists (C² V needs C R), so
       J-optimal diagonal weights cannot be formed honestly: Rayleigh quotients are what the data gives.
  R3   the basis deployed during the window (lagged one refresh), full core and level in closed form:
       N = S⁻¹ - w0 S⁻¹ E S⁻¹,  w0 = (a - tr S⁻¹E) / (b - tr (S⁻¹E)²);  Q̂ = Dw^1/2 [(1/w0) P + U N⁻¹ Uᵀ] Dw^1/2.
  R3d  as R3 with a DIAGONAL core in the lagged basis (k weights instead of k²; every statistic it reads is debiased,
       where R3's S⁻¹ is a plug-in):  X = w0 P + U diag(n) Uᵀ,  n = H⁻¹(s - w0 e),  w0 = (a - eᵀH⁻¹s) / (b - eᵀH⁻¹e),
       s = diag S, e = diag E, H = S ∘ S from products of different updates.
  R4   polon's new U, K shrunk toward the complement: X = I + θ U (1/K - 1) Uᵀ, θ in [0, 1] the closed-form optimum on
       the line for the previous basis and its K:  θ = (f1 q0 - f0 q1) / (f0 q2 - f1 q1),  f0 = t1, f1 = tr(B S),
       q0 = t2, q1 = tr(B Z), q2 = tr(B S B S) (cross-update), B = diag(1/K - 1).
  R1p, R5   prequential coefficients. The previous refresh wrote polon's (U, K); the window that followed is exactly
       its deployment interval, and the statistics score any metric of the linear family X = Σ_i c_i B_i,
       B_i = α_i I + U diag(β_i(K)) Uᵀ, on it without a same-sample term: f = cᵀφ, q = cᵀΨc,
       φ_i = α_i t1 + β_iᵀs,  Ψ_ij = α_i α_j t2 + α_i β_jᵀζ + α_j β_iᵀζ + β_iᵀ H β_j   (s = diag S, ζ = diag Z,
       H = S ∘ S), J-optimal c = Ψ⁻¹φ. The same c is then applied to polon's NEW (U, K) (what was best for the last
       fit over its interval, for the next one): X = x0 I + U diag(xu - x0) Uᵀ with x0 = Σ c_i α_i,
       xu = x0 + Σ c_i β_i(K_new), i.e. K <- x0 / xu.
         R1p  family {P, U K⁻¹ Uᵀ}: the level given polon's K (one ratio).
         R5   family {I, U Uᵀ, U K⁻¹ Uᵀ}: level, shrinkage of K toward the level and core scale together (contains
              R1p and R4's line). When the optimum leaves the positive cone (x0 + c2 < 0: a negative weight on
              the directions with the largest K) the boundary c2 = -x0 is taken, which is R1p's family.
  R1x, R3x   R1 / R3 with the statistics of the held-out streams themselves (S, a from C̄; E, b from C1 · C2): not
       causal, and in-sample for J×: what the rule would give without estimator error.
  R1n   R1 with the window's quadratic statistics NOT debiased (b from ‖Σ w_u P C_u P G‖² / s1²): prior-free only.
Levels logged per refresh (unit-mean-diagonal, off the basis deployed during the window): z_est (debiased), z_naive
(with the same-update terms), z_ref (tr(P A1 P A2) / tr(P Ā P) of the held-out EMAs: no sampling term), z_samp (the
same of the fit stream's own EMA: S2/S1 of a sample).

    python scripts/diag/dmm_debiased.py --side 3.up_proj.B --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_replay import ROWS, dense_c, due, lowrank_j  # noqa: E402
from lora_playground.warm_sketch import probe_columns, refresh, reseed  # noqa: E402

RULES = ("R0", "R1", "R1p", "R2", "R3", "R3d", "R4", "R5", "R1n", "R1x", "R3x")
LAGS = (0, 10, 50, 100, 200)


def sym(M):
    return 0.5 * (M + M.T)


def jx_low(C1, C2, U, K, m=None):
    """1 - tr(X C̄) / sqrt(d tr(X C1 X C2)) for Q̂ = (D m)^1/2 (I + U (K - 1) Uᵀ) (D m)^1/2 (U orthonormal, K (k,)),
    C_j in the coordinates D. C1 is C2: the sample score (`dmm_replay.lowrank_j`)."""
    d = C1.shape[0]
    F = (1.0 / K - 1.0).double()
    mi = torch.ones(d, device=C1.device) if m is None else m.rsqrt()
    w = mi.square().double()
    Um = mi.unsqueeze(1) * U
    CU1 = mi.unsqueeze(1) * (C1 @ Um)
    CU2 = CU1 if C2 is C1 else mi.unsqueeze(1) * (C2 @ Um)
    G1, G2 = (U.T @ CU1).double(), (U.T @ CU2).double()
    num = 0.5 * ((w * C1.diagonal().double()).sum() + (w * C2.diagonal().double()).sum()
                 + (F * G1.diagonal()).sum() + (F * G2.diagonal()).sum())
    t12 = w @ ((C1 * C2).double() @ w)
    cross = (F * (CU1 * CU2).sum(0).double()).sum()
    q = t12 + 2.0 * cross + ((F.unsqueeze(1) * G1 * F.unsqueeze(0)) * G2.T).sum()
    return (1.0 - num / (d * q).sqrt()).item()


def jx_diag(C1, C2):
    d = C1.shape[0]
    return (1.0 - 0.5 * (C1.diagonal().sum() + C2.diagonal().sum()).double()
            / (d * (C1 * C2).sum().double()).sqrt()).item()


def jx_dense(C0, C1, C2):
    """The fit stream's own dense metric, scored on the held-out pair."""
    Xi = torch.linalg.inv(C0.double())
    A1, A2 = Xi @ C1.double(), Xi @ C2.double()
    return (1.0 - 0.5 * (A1.diagonal().sum() + A2.diagonal().sum()) / (C0.shape[0] * (A1 * A2.T).sum()).sqrt()).item()


def core_level(S, E, a, b):
    """The J-optimal (N, w0) of X = w0 P + U N Uᵀ from S = UᵀCU, E = UᵀCPCU, a = tr PCP, b = tr (PCP)² (fp64).
    Returns (N, w0, clamped): a non-positive level or core is clamped as dmm_leftover.best_core does."""
    S, E = sym(S.double()), sym(E.double())
    ev, Q = torch.linalg.eigh(S)
    Si = (Q / ev.clamp_min(ev[-1] * 1e-6)) @ Q.T
    SE = Si @ E
    w0 = (a - SE.diagonal().sum()) / (b - (SE * SE.T).sum())
    N = sym(Si - w0 * SE @ Si)
    nv, V = torch.linalg.eigh(N)
    clamped = bool(nv[0] <= nv[-1] * 1e-6) or not bool(w0 > 0) or not math.isfinite(float(w0))
    if clamped:
        N = (V * nv.clamp_min(nv[-1] * 1e-6)) @ V.T
        NS = N @ S
        c1, c2, c3 = NS.diagonal().sum(), (N * E).sum(), (NS * NS.T).sum()
        w0 = (a * c3 - c1 * c2) / (b * c1 - a * c2)
    return N, float(w0), clamped


def diag_core_level(st):
    """R3d: (n, w0, clamped) of X = w0 P + U diag(n) Uᵀ from s = diag S, e = diag E, H = S ∘ S, a, b (fp64)."""
    s_, e_, H = st["S"].diagonal(), st["E"].diagonal(), st["H"]
    ev, Q = torch.linalg.eigh(H)
    Hi = (Q / ev.clamp_min(ev[-1] * 1e-6)) @ Q.T
    w0 = (st["a"] - e_ @ Hi @ s_) / (st["b"] - e_ @ Hi @ e_)
    nvec = Hi @ (s_ - w0 * e_)
    clamped = bool(nvec.min() <= nvec.max() * 1e-6) or not bool(w0 > 0) or not math.isfinite(float(w0))
    if clamped:
        nvec = nvec.clamp_min(nvec.max() * 1e-6)
        c1, c2, c3 = nvec @ s_, nvec @ e_, nvec @ H @ nvec
        w0 = (st["a"] * c3 - c1 * c2) / (st["b"] * c1 - st["a"] * c2)
    return nvec, float(w0), clamped


def family_fit(st, fam):
    """c = Ψ⁻¹φ for the family [(α_i, β_i)] (β_i (k,) fp64) from the window statistics; None if Ψ is not PD."""
    s_, zt, H, t1, t2 = st["S"].diagonal(), st["Z"].diagonal(), st["H"], st["t1"], st["t2"]
    m = len(fam)
    phi = torch.zeros(m, dtype=torch.float64, device=H.device)
    Psi = torch.zeros(m, m, dtype=torch.float64, device=H.device)
    for i, (ai, bi) in enumerate(fam):
        phi[i] = ai * t1 + bi @ s_
        for j, (aj, bj) in enumerate(fam):
            Psi[i, j] = ai * aj * t2 + ai * (bj @ zt) + aj * (bi @ zt) + bi @ H @ bj
    Psi = sym(Psi)
    if not bool(torch.linalg.eigvalsh(Psi)[0] > 0):
        return None
    return torch.linalg.solve(Psi, phi)


def family_apply(c, fam_new, Kn):
    """K <- x0 / xu for X = Σ c_i (α_i I + U diag(β_i) Uᵀ) on the new basis; None if not positive."""
    x0 = sum(float(ci) * ai for ci, (ai, _) in zip(c, fam_new))
    xu = x0 + sum(ci * bi for ci, (_, bi) in zip(c, fam_new))
    if not (x0 > 0 and bool(xu.min() > 0)):
        return None
    return (x0 / xu).clamp_min(1e-8).float()


def core_to_uk(U, N, w0):
    """Q̂ ∝ I + U (w0 N⁻¹ - I) Uᵀ as (U V, K)."""
    nv, V = torch.linalg.eigh(sym(N))
    K = (w0 / nv.clamp_min(nv[-1] * 1e-8)).clamp_min(1e-8)
    return U @ V.float(), K.float()


class Window:
    """The window statistics of one basis (see the module docstring)."""

    def __init__(self, U, G, K):
        d, k = U.shape
        dev = U.device
        self.U, self.p = U, G.shape[1]
        self.PG = G - U @ (U.T @ G)
        self.B = (1.0 / K - 1.0).double()
        self.Y = torch.zeros(d, k, device=dev)
        self.HG = torch.zeros(d, self.p, device=dev)
        self.x = torch.zeros(d, device=dev)
        z = lambda: torch.zeros(k, k, device=dev, dtype=torch.float64)
        self.Eself, self.S2self, self.Hself = z(), z(), z()
        self.bself = self.q2self = self.s1 = self.s2 = 0.0
        self.n = 0

    def observe(self, Zw, b):
        U = self.U
        w = 1.0 - b
        ZU = Zw @ U
        Gr = Zw @ Zw.T
        Su = (ZU.T @ ZU).double()
        SS = Su @ Su
        YY = (ZU.T @ (Gr @ ZU)).double()                     # (C_u U)ᵀ(C_u U)
        HGu = Zw.T @ (Zw @ self.PG)
        HGu = HGu - U @ (U.T @ HGu)
        BS = self.B.unsqueeze(1) * Su
        self.Y.mul_(b).add_(Zw.T @ ZU, alpha=w)
        self.HG.mul_(b).add_(HGu, alpha=w)
        self.x.mul_(b).add_(Zw.square().sum(0), alpha=w)
        self.Eself.mul_(b * b).add_(YY - SS, alpha=w * w)
        self.S2self.mul_(b * b).add_(SS, alpha=w * w)
        self.Hself.mul_(b * b).add_(Su * Su, alpha=w * w)
        self.bself = b * b * self.bself + w * w * HGu.double().square().sum().item()
        self.q2self = b * b * self.q2self + w * w * (BS * BS.T).sum().item()
        self.s1 = b * self.s1 + w
        self.s2 = b * b * self.s2 + w * w
        self.n += 1

    def stats(self):
        """dict of the normalized statistics, or None when no pair of distinct updates exists."""
        c = self.s1 * self.s1 - self.s2
        if self.n < 2 or c <= 0:
            return None
        U, d = self.U, self.U.shape[0]
        UY = (U.T @ self.Y).double()
        PY = (self.Y - U @ (U.T @ self.Y)).double()
        S = sym(UY) / self.s1
        t1 = self.x.double().sum().item() / self.s1
        hg2 = self.HG.double().square().sum().item() * d / self.p
        E = sym(PY.T @ PY - self.Eself) / c
        S2 = sym(UY @ UY - self.S2self) / c
        b = (hg2 - self.bself * d / self.p) / c
        BS = self.B.unsqueeze(1) * UY
        return dict(S=S, E=E, S2=S2, Z=E + S2, H=sym(UY * UY.T - self.Hself) / c, t1=t1, a=t1 - S.diagonal().sum().item(), b=b,
                    t2=b + 2.0 * E.diagonal().sum().item() + S2.diagonal().sum().item(),
                    q2=((BS * BS.T).sum().item() - self.q2self) / c, b_naive=hg2 / (self.s1 * self.s1),
                    Y=self.Y / self.s1, x=self.x / self.s1, n=self.n)


def ref_stats(U, A1, A2):
    """S, E, a, b of the pair (A1, A2) off the basis U: products of the two matrices only (A1 is A2: a sample's)."""
    AU1 = A1 @ U
    AU2 = AU1 if A2 is A1 else A2 @ U
    G1, G2 = (U.T @ AU1).double(), (U.T @ AU2).double()
    S = sym(0.5 * (G1 + G2))
    t1 = 0.5 * (A1.diagonal().sum() + A2.diagonal().sum()).double().item()
    E = sym((AU1.T @ AU2).double() - G1 @ G2)
    b = ((A1 * A2).sum().double() - 2.0 * (AU1 * AU2).sum().double() + (G1 * G2.T).sum()).item()
    return dict(S=S, E=E, t1=t1, a=t1 - S.diagonal().sum().item(), b=b)


def level(st, d):
    """z = (b / a)(d / t1), or None when it is not positive."""
    z = (st["b"] / st["a"]) * (d / st["t1"]) if st["a"] > 0 else float("nan")
    return z if (z > 0 and math.isfinite(z)) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--rules", default=",".join(RULES))
    ap.add_argument("--fits", default="16,32,64,128,200", help="refresh steps whose fitted metrics are kept and scored")
    ap.add_argument("--dense_floor", type=int, default=1, help="1: also score the fit stream's dense metric on J×")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows = f["rows"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    p, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** 3
    rules = a.rules.split(",")
    fits = [int(x) for x in a.fits.split(",")]
    score_at = {}                                      # step -> [(fit, lag)]
    for ft in fits:
        for lag in LAGS:
            if ft + lag <= n:
                score_at.setdefault(ft + lag, []).append((ft, lag))
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G = probe_columns(d, p, gen, "rademacher", torch.float32, dev)
    K = torch.ones(k, device=dev)
    Dw = torch.ones(d, device=dev)
    Om = torch.cat([U, G], 1)
    Ny = torch.zeros(d, k + p, device=dev)
    T = [torch.zeros(d, d, device=dev) for _ in range(3)]
    win, nref = None, 0
    deployed = {}                                      # fit -> {rule: (U, K, m or None)}
    out = dict(side=a.side, d=d, k=k, p=p, b=b, rules=rules, fits=fits, refresh=[], scores=[])

    def whitened(j, s):
        return T[j] * s.unsqueeze(1) * s.unsqueeze(0)

    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        j = t % 3
        T[j].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if j == 0:
            Zw = Z * Dw.rsqrt()
            Ny.mul_(b).add_(Zw.T @ (Zw @ Om), alpha=1.0 - b)
            if win is not None:
                win.observe(Zw, b)
        is_due = due(t, every, warm) and bool(Ny.abs().max() > 0)
        if is_due:
            raw = T[0].diagonal().clone()
            rawc = raw.clamp_min(raw.max() * 1e-12 + 1e-30)
            Un, Kn = refresh(Ny, Om, Dw, rawc, k, "kl")
            st = win.stats() if (win is not None and nref > 0) else None
            rec = dict(step=t, n_upd=0 if win is None else win.n, usable=st is not None)
            dep = {"R0": (Un, Kn, None)}
            if st is not None:
                s_old = Dw.rsqrt()
                A = [whitened(i, s_old) for i in range(3)]
                rs = ref_stats(U, A[1], A[2])
                ss = ref_stats(U, A[0], A[0])
                del A
                z_est = level(st, d)
                z_naive = level(dict(st, b=st["b_naive"]), d)
                z_ref, z_samp = level(rs, d), level(ss, d)
                rec.update(z_est=z_est, z_naive=z_naive, z_ref=z_ref, z_samp=z_samp, a=st["a"], b=st["b"],
                           b_naive=st["b_naive"], t1=st["t1"], t2=st["t2"], a_ref=rs["a"], b_ref=rs["b"],
                           t1_ref=rs["t1"])
                sc = (Dw / rawc).sqrt()
                for name, z in (("R1", z_est), ("R1n", z_naive), ("R1x", z_ref)):
                    dep[name] = (Un, Kn if z is None else (Kn / z).clamp_min(1e-8), None)
                # R2: Rayleigh quotients of the window's C on the new basis (old coordinates: V = sc ∘ U_new)
                V = sc.unsqueeze(1) * Un
                M = U.T @ V
                R = V - U @ M
                Md = M.double()
                UCR = (st["Y"].T @ R).double() - st["S"] @ (U.T @ R).double()       # Uᵀ C R (R ⟂ U up to rounding)
                ray = ((Md.T @ st["S"]) * Md.T).sum(1) + 2.0 * (Md * UCR).sum(0) \
                    + (st["a"] / (d - k)) * R.double().square().sum(0)
                gsc = d / (sc.double().square() * st["x"].double()).sum()            # unit mean diagonal, new coords
                K2 = (ray * gsc).clamp_min(1e-8).float()
                dep["R2"] = (Un, K2 if z_est is None else (K2 / z_est).clamp_min(1e-8), None)
                rec["R2_K_ratio"] = (K2.log() - Kn.clamp_min(1e-8).log()).mean().exp().item()
                # R3 / R3x: closed-form core and level on the basis deployed during the window (lagged)
                m3 = Dw / rawc
                for name, s_ in (("R3", st), ("R3x", rs)):
                    N, w0, cl = core_level(s_["S"], s_["E"], s_["a"], s_["b"])
                    ok = w0 > 0 and math.isfinite(w0)
                    rec[name + "_z"] = (1.0 / w0) * (d / s_["t1"]) if ok else None
                    rec[name + "_clamped"] = cl
                    dep[name] = (core_to_uk(U, N, w0) + (m3,)) if ok else (Un, Kn, None)
                nvec, w0, cl = diag_core_level(st)
                ok = w0 > 0 and math.isfinite(w0)
                rec.update(R3d_z=(1.0 / w0) * (d / st["t1"]) if ok else None, R3d_clamped=cl)
                dep["R3d"] = (U, (w0 / nvec).clamp_min(1e-8).float(), m3) if ok else (Un, Kn, None)
                # R1p / R5: prequential coefficients of a linear family, fitted on (U, K) of the window, applied to the new
                one, Ko, Kd = torch.ones(k, dtype=torch.float64, device=dev), K.double().clamp_min(1e-8), \
                    Kn.double().clamp_min(1e-8)
                fams = {"R1p": lambda kk: [(1.0, -one), (0.0, 1.0 / kk)],
                        "R5": lambda kk: [(1.0, 0.0 * one), (0.0, one), (0.0, 1.0 / kk)]}
                for name, fam in fams.items():
                    c = family_fit(st, fam(Kd))
                    Kf = None if c is None else family_apply(c, fam(Kn.double().clamp_min(1e-8)), Kn)
                    rec[name + "_c"] = None if c is None else (c / c.abs().max()).tolist()
                    rec[name + "_ok"] = Kf is not None
                    if Kf is None and name == "R5" and rec["R1p_ok"]:     # x0 + c2 < 0: the boundary c2 = -x0 is R1p
                        Kf = dep["R1p"][1]
                    dep[name] = (Un, Kn if Kf is None else Kf, None)
                # R4: K shrunk on the line X = I + θ U (1/K - 1) Uᵀ
                Bv = win.B
                f0, f1, q0 = st["t1"], (Bv * st["S"].diagonal()).sum().item(), st["t2"]
                q1, q2 = (Bv * st["Z"].diagonal()).sum().item(), st["q2"]
                th = (f1 * q0 - f0 * q1) / (f0 * q2 - f1 * q1)
                th_ok = math.isfinite(th)
                rec["R4_theta_raw"] = th if th_ok else None
                th = min(max(th, 0.0), 1.0) if th_ok else 1.0
                rec["R4_theta"] = th
                dep["R4"] = (Un, (1.0 / (1.0 + th * (1.0 / Kn.clamp_min(1e-8) - 1.0))).clamp_min(1e-8), None)
            for name in rules:
                dep.setdefault(name, dep["R0"])
            out["refresh"].append(rec)
            if t in fits:
                deployed[t] = {name: dep[name] for name in rules}
            U, K, Dw = Un, Kn, rawc
            G = probe_columns(d, p, gen, "rademacher", U.dtype, dev)
            Om, Ny = reseed(U, K, G)
            win = Window(U, G, K)
            nref += 1
        if t in score_at:
            tau = T[0].diagonal().amax()
            C0 = dense_c(T[0], delta)
            isq = (T[0].diagonal() / tau + delta).rsqrt()
            Cs = []
            for i in (1, 2):
                Ci = sym((T[i] / tau) * isq.unsqueeze(1) * isq.unsqueeze(0))
                Ci.diagonal().add_(delta * isq.square())
                Cs.append(Ci)
            base = dict(step=t, J_diag=jx_diag(C0, C0), Jx_diag=jx_diag(*Cs))
            if a.dense_floor:
                base["Jx_dense"] = jx_dense(C0, *Cs)
            for ft, lag in score_at[t]:
                if ft not in deployed:
                    continue
                row = dict(base, fit=ft, lag=lag, J={}, Jx={})
                for name, (Ud, Kd, md) in deployed[ft].items():
                    row["J"][name] = jx_low(C0, C0, Ud, Kd, md)
                    row["Jx"][name] = jx_low(Cs[0], Cs[1], Ud, Kd, md)
                out["scores"].append(row)
            if a.seed == 0 and t == min(score_at):     # the trace form against dmm_replay's
                Ud, Kd, _ = next(iter(deployed.values()))["R0"] if deployed else (U, K, None)
                ref = lowrank_j(C0, C0.square().sum(), Ud, Kd)
                assert abs(ref - jx_low(C0, C0, Ud, Kd)) < 2e-4, (ref, jx_low(C0, C0, Ud, Kd))
            del C0, Cs
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    Fm = lambda v, w=6: " " * (w - 1) + "-" if v is None else f"{v:{w}.3f}"
    print(f"## {a.side} d={d} k={k}  (3-stream split, b = β³ = {b:.4f})")
    for key, title in (("Jx", "CROSS score J× (held-out streams 1, 2)"), ("J", "SAMPLE score J (fit stream's own EMA)")):
        print(f"{title}: fit +lag | diag  dense | " + " ".join(f"{x:>6}" for x in rules))
        for x in out["scores"]:
            dg = x["Jx_diag"] if key == "Jx" else x["J_diag"]
            dn = x.get("Jx_dense") if key == "Jx" else 0.0
            print(f"  {x['fit']:4d} +{x['lag']:<3d} | {Fm(dg)} {Fm(dn)} | " + " ".join(Fm(x[key][nm]) for nm in rules))
    print("LEVELS (unit-mean-diagonal, off the basis deployed during the window): step n_upd | z_est z_naive | z_ref "
          "z_samp | R3 z (clamped) R3x z R3d z | R4 θ | R2 K / polon K (geo-mean)")
    for x in out["refresh"]:
        if x["usable"]:
            print(f"  {x['step']:4d} {x['n_upd']:3d} | {Fm(x['z_est'], 8)} {Fm(x['z_naive'], 8)} | {Fm(x['z_ref'], 8)} "
                  f"{Fm(x['z_samp'], 8)} | {Fm(x['R3_z'], 8)}{'!' if x['R3_clamped'] else ' '} {Fm(x['R3x_z'], 8)}"
                  f"{'!' if x['R3x_clamped'] else ' '} {Fm(x['R3d_z'], 8)}{'!' if x['R3d_clamped'] else ' '} | {Fm(x['R4_theta'])} | {Fm(x['R2_K_ratio'])}")
        else:
            print(f"  {x['step']:4d} {x['n_upd']:3d} | no pair of updates in the window: polon")
    print(f"DMM_DEBIASED_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

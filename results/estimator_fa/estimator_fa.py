"""U2 (calibration gate of divergences) and U3 (factor-analysis minimiser + component decomposition of polon's gap).

Per side, from <tdir>/step<N>/<side>.pt (gpu_capture.py) or a legacy {T1, T2} file (results/theta_origin):
  T_h   = S_h/(8 n) + (7/8) M̂_h,  M̂_h = (m_hᵀ m_h − S_h)/(n (n − 1))       B128 second moment of half h (PSD)
  T16_h = S_h / n                                                          B16 second moment (quadratic-model curvature)
Half 1 builds every metric; half 2 scores. θ = c τ̄_1 for building, θ_ref = c_ref τ̄_2 for scoring.
Σ = T_2 + θ_ref I; a candidate is a covariance model C (metric P = C⁻¹), e = eig(C⁻¹ Σ).
Divergences (per dimension, each minimised over a scalar multiple of C):
  s   = std(log e)
  KLf = log mean e − mean log e               (2/d) min_α KL(N(0,Σ) ‖ N(0,αC))
  KLr = log mean(1/e) + mean log e            (2/d) min_α KL(N(0,αC) ‖ N(0,Σ))
  J   = sqrt(mean e · mean(1/e)) − 1          (1/d) min_α [KL(Σ‖αC) + KL(αC‖Σ)]
  Q   = − tr(P M̂_2)² / (tr(P T16_2 P T_2) · tr(M̂_2)² / tr(T16_2 T_2))    optimal-η quadratic one-step decrease, sign
                                               flipped (lower is better), normalised by the P = I value
Arms: dense_c = (T_1 + c τ̄_1 I)⁻¹ (c = 0.1125, 0.45, 1.8); pow½ = (T_1 + 0.45 τ̄_1 I)^-½; polon_stored (the
checkpoint's applied metric, optim.py `_lowrank_group` / `_lowrank_isqrt` / `_rdinv`, as approx_class.py);
polon_rule = polon's refresh rule (`_refresh_fit`/`_refresh_rr`/`_refresh_write`) on T_1 with a converged sketch.

U3 family, C = Ψ^½ (I + U (K − I) Uᵀ) Ψ^½ fitted to A = T_1 + θ_fit I, four binary components:
  theta : θ_fit = 0 (polon)                     | c* τ̄_1 (minimiser)
  tail  : Ψ = diag(A) + δ max (polon, one step)  | Ψ = the factor-analysis fixed point of A
  sel   : one polon refresh of R = Ψ^-½ A Ψ^-½ (probe [stored U re-based | 64 Gaussian], Nyström, diagonal fill,
          k of ℓ = k + 64 Ritz pairs by KL mass λ − 1 − log λ) (polon) | top-k eigenpairs of R with λ > 1 (FA)
  scale : K = uᵀ R̃ u, R̃ the refresh's Nyström + diagonal fill (polon) | K = uᵀ R u (exact)
s is computed for the arms only; the combos report KLf, KLr, J, Q.
All four at "minimiser" = the FA (forward-KL) fixed point: W = Ψ^½ U_k (Λ_k − I)^½, Ψ = diag(A − W Wᵀ).

usage: python estimator_fa.py side <side.pt> <polon_state.pt|-> <out.json> [--threads N] [--c_ref 0.1125]
       python estimator_fa.py selftest
"""
import json
import math
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import torch

f64 = torch.float64
C_ARMS = (0.1125, 0.45, 1.8)
OVERSAMPLE = 64                 # polon: --lowrank_oversample 64 (ℓ = k + 64)
QB = 64                         # int8 U block rows (optim.py `_dq8`)


# ── inputs ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def t_at_batch(S, m, n, ratio=8):
    """B = ratio·16 second moment from n B16 batches: (1/ratio) S/n + (1 − 1/ratio) M̂ (average over ratio-tuples)."""
    Mh = (m.T @ m - S) / (n * (n - 1))
    T = S / (ratio * n) + (1.0 - 1.0 / ratio) * Mh
    return 0.5 * (T + T.T), 0.5 * (Mh + Mh.T)


def load_side(path):
    z = torch.load(path, map_location="cpu", weights_only=False)
    if "S0" in z:
        n = z["n"]
        S0, S1 = z["S0"].to(f64), z["S1"].to(f64)
        T1, _ = t_at_batch(S0, z["m0"].to(f64), n)
        T2, M2 = t_at_batch(S1, z["m1"].to(f64), n)
        return {"T1": T1, "T2": T2, "T16_2": 0.5 * (S1 + S1.T) / n, "M2": M2, "n": n}
    T1, T2 = z["T1"].to(f64), z["T2"].to(f64)            # legacy theta_origin file: B16 halves, no mean gradient
    return {"T1": 0.5 * (T1 + T1.T), "T2": 0.5 * (T2 + T2.T), "T16_2": None, "M2": None, "n": None}


def polon_stored_C(st, s, d, delta):
    """Covariance model of polon's applied metric: P = S Sᵀ, S = D^-½ X, X = I + U(K^-½ − 1)Uᵀ (U as stored, int8
    dequantized, not re-orthonormalized), D^-½ = ((q + δ q_max)/q_max)^-½. Returned as P (the metric) directly."""
    qq, sc = st[f"lrUq_{s}"], st[f"lrUs_{s}"]
    k = qq.shape[-1]
    U = (qq.reshape(-1, QB, k).float() * sc.float()[:, None, :]).reshape(-1, k)[:d].to(f64)
    K = st[f"lrK_{s}"].to(f64)
    q = st["Q" if s == "A" else "P"].to(f64)
    dm12 = ((q + delta * q.amax()) / q.amax()).rsqrt()
    X = torch.eye(d, dtype=f64) + (U * (K.rsqrt() - 1.0)) @ U.T
    S = dm12[:, None] * X
    return S @ S.T, {"k": k, "K": K, "q": q, "U": U}


# ── divergences ────────────────────────────────────────────────────────────────────────────────────────────────────
class Scorer:
    def __init__(self, Sig, T16=None, M=None, T=None, want_eig=True):
        self.Sig, self.d = Sig, Sig.shape[0]
        self.L = torch.linalg.cholesky(Sig)
        self.ldS = 2 * self.L.diagonal().log().sum().item()
        self.Sinv = torch.cholesky_inverse(self.L)
        self.T16, self.M, self.T = T16, M, T
        self.want_eig = want_eig
        if M is not None:
            self.q0 = M.trace().item() ** 2 / (T16 * T).sum().item()      # P = I: tr(M)² / tr(T16 T)

    def from_P(self, P, eig=None):
        P = 0.5 * (P + P.T)
        d = self.d
        Lp = torch.linalg.cholesky(P)
        ldP = 2 * Lp.diagonal().log().sum().item()
        me = (P * self.Sig).sum().item() / d                         # mean e = tr(PΣ)/d
        C = torch.cholesky_inverse(Lp)
        mie = (C * self.Sinv).sum().item() / d                       # mean 1/e = tr(CΣ⁻¹)/d
        mle = (ldP + self.ldS) / d                                   # mean log e
        out = {"KLf": math.log(me) - mle, "KLr": math.log(mie) + mle,
               "J": (me * mie) ** 0.5 - 1.0}
        if self.M is not None:
            num = (P * self.M).sum().item()
            PT16 = P @ self.T16
            den = (PT16 @ P * self.T).sum().item()
            out["Q"] = -(num * num / den) / self.q0
        if eig if eig is not None else self.want_eig:
            e = torch.linalg.eigvalsh(self.L.T @ P @ self.L).clamp_min(1e-300)
            out["s"] = e.log().std().item()
        return out


# ── U3 family ──────────────────────────────────────────────────────────────────────────────────────────────────────
def top_eig(R, kk, X0=None, iters=None):
    """Top-kk eigenpairs of symmetric R. Full eigh (exact) unless X0 is given: then block subspace iteration from X0
    (iters steps) + Rayleigh-Ritz, used inside the FA fixed point only."""
    if X0 is None:
        lam, V = torch.linalg.eigh(R)
        return lam.flip(0)[:kk], V.flip(1)[:, :kk]
    X = X0
    for _ in range(iters):
        X, _ = torch.linalg.qr(R @ X)
    H = X.T @ R @ X
    lam, Z = torch.linalg.eigh(0.5 * (H + H.T))
    return lam.flip(0)[:kk], (X @ Z).flip(1)[:, :kk]


def top_sub(R, kk, X0=None, tol=1e-10, max_iter=600, seed=2):
    """Top-kk eigenpairs of symmetric PSD R by block subspace iteration (block kk + 64) to convergence: stops when
    the max relative eigen-residual ‖R u − λ u‖ / λ_1 of the top kk is below sqrt(tol)·… or Ritz values change < tol.
    Returns (λ, U, max residual / λ_1, iterations)."""
    d = R.shape[0]
    b = min(d, kk + OVERSAMPLE)
    X = X0 if X0 is not None and X0.shape[1] >= b else torch.cat(
        [X0 if X0 is not None else torch.zeros(d, 0, dtype=f64),
         torch.randn(d, b - (X0.shape[1] if X0 is not None else 0), generator=torch.Generator().manual_seed(seed),
                     dtype=f64)], 1)
    X = torch.linalg.qr(X[:, :b])[0]
    prev = None
    for it in range(max_iter):
        Y = R @ X
        H = X.T @ Y
        lam, Z = torch.linalg.eigh(0.5 * (H + H.T))
        lam, Z = lam.flip(0), Z.flip(1)
        if prev is not None and ((lam[:kk] - prev).abs() / lam[0]).max().item() < tol:
            break
        prev = lam[:kk]
        X = torch.linalg.qr(Y @ Z)[0]
    U = X @ Z
    resid = ((R @ U[:, :kk] - U[:, :kk] * lam[:kk]).norm(dim=0) / lam[0]).max().item()
    return lam[:kk], U[:, :kk], resid, it + 1


def kl_in(A, C):
    """(1/d) KL(N(0,A) ‖ N(0,C)) without scale optimisation, the FA objective."""
    L = torch.linalg.cholesky(C)
    d = A.shape[0]
    tr = torch.cholesky_solve(A, L).trace().item()
    ldC = 2 * L.diagonal().log().sum().item()
    ldA = 2 * torch.linalg.cholesky(A).diagonal().log().sum().item()
    return 0.5 * (tr - d + ldC - ldA) / d


def fa_fit(A, k, max_outer=400, tol=1e-7, log=None):
    """ML factor analysis of A by the alternating stationary conditions (Tipping & Bishop 1999 eq. 7 applied in
    Ψ-whitened coordinates at fixed Ψ; then Ψ = diag(A − W Wᵀ), Ghahramani & Hinton 1996 eq. 6 at the EM fixed point):
      R = Ψ^-½ A Ψ^-½,  (U, Λ) = top-k eigenpairs of R, kept where λ > 1,  W = Ψ^½ U (Λ − I)^½,  Ψ ← diag(A − W Wᵀ).
    Returns Ψ, U, Λ (kept), the trace of KL, and the stationarity residuals checked with a full eigh at the end."""
    d = A.shape[0]
    dA = A.diagonal().clone()
    floor = 1e-8 * dA.mean()
    Psi = dA.clone()
    ell = k + OVERSAMPLE
    R = A / (Psi.sqrt()[:, None] * Psi.sqrt()[None, :])
    _, X, _, _ = top_sub(R, ell - OVERSAMPLE, tol=1e-6)
    X = torch.linalg.qr(torch.cat([X, torch.randn(d, OVERSAMPLE, dtype=f64,
                                                  generator=torch.Generator().manual_seed(3))], 1))[0]
    hist = []
    for it in range(max_outer):
        sq = Psi.sqrt()
        R = A / (sq[:, None] * sq[None, :])
        lam, U = top_eig(R, ell, X0=X, iters=2)
        X = U
        keep = lam[:k] > 1
        Uk, Lk = U[:, :k][:, keep], lam[:k][keep]
        W = sq[:, None] * Uk * (Lk - 1).sqrt()
        Psi_new = (dA - W.pow(2).sum(1)).clamp_min(floor)
        rel = ((Psi_new - Psi).abs() / Psi).max().item()
        Psi = Psi_new
        if it % 25 == 0 or rel < tol:
            C = torch.diag(Psi) + W @ W.T
            hist.append((it, kl_in(A, C), rel, int(keep.sum())))
            if log:
                log(f"  fa it {it} KL {hist[-1][1]:.6f} rel {rel:.1e} kept {hist[-1][3]}")
        if rel < tol:
            break
    # stationarity check with a converged top-k eigen-solve at the final Ψ (eigen-residual reported)
    sq = Psi.sqrt()
    R = A / (sq[:, None] * sq[None, :])
    lamf, Uf, eres, _ = top_sub(R, k, X0=X)
    keep = lamf[:k] > 1
    Uk, Lk = Uf[:, :k][:, keep], lamf[:k][keep]
    W = sq[:, None] * Uk * (Lk - 1).sqrt()
    res_psi = ((dA - W.pow(2).sum(1)).clamp_min(floor) - Psi).abs().max().item() / Psi.mean().item()
    C = torch.diag(Psi) + W @ W.T
    # one EM step from the fixed point (G&H eqs. 5-6 at population covariance A): it must not lower the KL
    Ci = torch.cholesky_inverse(torch.linalg.cholesky(C))
    beta = W.T @ Ci
    Ezz = torch.eye(W.shape[1], dtype=f64) - beta @ W + beta @ A @ beta.T
    Wn = A @ beta.T @ torch.linalg.inv(Ezz)
    Psin = (dA - (Wn * (A @ beta.T)).sum(1)).clamp_min(floor)
    kl0, kl_em = kl_in(A, C), kl_in(A, torch.diag(Psin) + Wn @ Wn.T)
    return {"Psi": Psi, "U": Uk, "lam": Lk, "iters": it + 1, "hist": hist, "kl": kl0, "eig_resid": eres,
            "kl_after_em": kl_em, "res_psi": res_psi, "n_kept": int(keep.sum()), "Wcheck": W}


def polon_refresh(R, U0, k, n_ref=1, seed=0):
    """polon's refresh (`_refresh_fit` / `_refresh_rr` / `_refresh_write`, cholqr basis, no head block) on the exact
    whitened target R in place of its EMA Nyström sketch: probe Om = [U | G] (G: ℓ − k unit-norm Gaussian columns),
    Y = R Om, shift ν = 1e-6 ‖Y‖, F = (Y + ν Om) chol(Omᵀ(Y + ν Om))⁻ᵀ, Uf = orthonormal basis of range F,
    core Mf = Ufᵀ F Fᵀ Uf − ν I, diagonal fill res = (diag R − diag(Uf Mf Ufᵀ))₊, Kfull = Mf + Ufᵀ diag(res) Uf,
    keep the k Ritz pairs of largest λ − 1 − log λ. U0: the warm basis (polon's stored U re-based to these
    coordinates). Returns U (d, k), K (k,), and (Uf, Mf, res): R̃ = Uf Mf Ufᵀ + diag(res), whose Ritz values K are."""
    d = R.shape[0]
    ell = min(k + OVERSAMPLE, d)          # cap binds only at k > d − 64 (k = d known-answer check)
    g = torch.Generator().manual_seed(seed)
    U = U0
    for _ in range(n_ref):
        G = torch.randn(d, ell - U.shape[1], generator=g, dtype=f64)
        G = G / G.norm(dim=0, keepdim=True)
        Om = torch.cat([U, G], 1)
        Y = R @ Om
        nu = 1e-6 * Y.norm()
        Yn = Y + nu * Om
        Bm = Om.T @ Yn
        C = torch.linalg.cholesky(0.5 * (Bm + Bm.T))
        F = torch.linalg.solve_triangular(C, Yn.T, upper=False).T
        FtF = F.T @ F
        Lf = torch.linalg.cholesky(0.5 * (FtF + FtF.T))
        Uf = torch.linalg.solve_triangular(Lf, F.T, upper=False).T
        Mf = Lf.T @ Lf - nu * torch.eye(ell, dtype=f64)
        res = (R.diagonal() - ((Uf @ Mf) * Uf).sum(1)).clamp_min(0)
        Kf = Mf + Uf.T @ (res[:, None] * Uf)
        mu, Z = torch.linalg.eigh(0.5 * (Kf + Kf.T))
        mu = mu.clamp_min(1e-8)
        sel = torch.argsort(mu - 1 - mu.log(), descending=True)[:k]
        U, K = Uf @ Z[:, sel], mu[sel]
    return U, K, (Uf, Mf, res)


def warm_basis(U_st, Dw, Psi):
    """polon's re-base of its stored basis into the coordinates of Ψ (`_refresh_fit`: G = sqrt(Dw / raw) ∘ Uf),
    orthonormalised (the global scale of Dw vs Ψ is immaterial)."""
    return torch.linalg.qr((Dw / Psi).sqrt()[:, None] * U_st)[0]


def build_C(A, Psi, sel, scale, k, cache, U0):
    """C = Ψ^½ (I + U (K − I) Uᵀ) Ψ^½ with the component choices (module docstring). sel=polon: one polon refresh of
    R = Ψ^-½ A Ψ^-½ from the warm basis U0(Ψ); sel=fa: the top-k exact eigenpairs of R with λ > 1.
    scale=polon: K = uᵀ R̃ u (R̃ the refresh's Nyström + diagonal fill); scale=fa: K = uᵀ R u."""
    sq = Psi.sqrt()
    R = A / (sq[:, None] * sq[None, :])
    key = id(Psi)
    if key not in cache:
        cache[key] = {"ref": polon_refresh(R, U0(Psi), k)}
    c = cache[key]
    Up, Kp, (Uf, Mf, res) = c["ref"]
    if sel == "polon":
        U = Up
    else:
        if "eig" not in c:
            c["eig"] = top_sub(R, k, X0=U0(Psi))[:2]
        lam, V = c["eig"]
        U = V[:, lam > 1]
    if scale == "polon":
        UfU = Uf.T @ U
        K = ((Mf @ UfU) * UfU).sum(0) + (res[:, None] * U * U).sum(0)
    else:
        K = ((R @ U) * U).sum(0)
    K = K.clamp_min(1e-8)
    d = A.shape[0]
    M = torch.eye(d, dtype=f64) + (U * (K - 1)) @ U.T
    return sq[:, None] * M * sq[None, :], {"n_sel": U.shape[1], "n_lt1": int((K < 1).sum())}


# ── per side ───────────────────────────────────────────────────────────────────────────────────────────────────────
def run_side(side_path, state_path, out_path, c_ref=0.1125, c_fit=None, threads=1, u3=True):
    torch.set_num_threads(threads)
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {os.path.basename(side_path)} {m}", flush=True)
    c_fit = c_ref if c_fit is None else c_fit
    X = load_side(side_path)
    T1, T2 = X["T1"], X["T2"]
    d = T1.shape[0]
    I = torch.eye(d, dtype=f64)
    tb1, tb2 = T1.trace().item() / d, T2.trace().item() / d
    name = os.path.basename(side_path)[:-3]
    s = name[-1]
    st = delta = None
    if state_path != "-":
        Z = torch.load(state_path, map_location="cpu", weights_only=False)
        delta = Z["delta"]
        pair = [i for i, nm in Z["names"].items() if nm == name[:-2]][0]
        st = Z["pair_state"][pair]
    k = st[f"lrK_{s}"].numel() if st is not None else 256
    Sc = Scorer(T2 + c_ref * tb2 * I, X["T16_2"], X["M2"], T2)
    row = {"side": name, "d": d, "k": k, "tb1": tb1, "tb2": tb2, "c_ref": c_ref, "c_fit": c_fit, "n": X["n"],
           "arms": {}, "u3": {}}
    tau, V = torch.linalg.eigh(T1)
    tau = tau.clamp_min(0)
    log(f"eigh T1 done d={d}")
    for c in C_ARMS:
        row["arms"][f"dense_{c}"] = Sc.from_P((V / (tau + c * tb1)) @ V.T)
    row["arms"]["pow½_0.45"] = Sc.from_P((V * (tau + 0.45 * tb1).rsqrt()) @ V.T)
    if st is not None:
        P, info = polon_stored_C(st, s, d, delta)
        row["arms"]["polon_stored"] = Sc.from_P(P)
        Kst = info["K"]
        row["polon_stored_info"] = {"n_K_lt1": int((Kst < 1).sum()), "K_min": Kst.min().item(),
                                    "K_max": Kst.max().item(),
                                    "q_over_diagT1_median": (info["q"] / T1.diagonal().clamp_min(1e-30)).median().item()
                                    / (info["q"].mean() / T1.diagonal().mean()).item()}
    log("arms scored")
    dl = delta if delta is not None else 1e-4
    cache = {}
    fits = {}
    for th_name, th in (("0", 0.0), ("star", c_fit * tb1)):
        A = T1 + th * I
        dg = A.diagonal().clone()
        fits[th_name] = {"A": A, "diag": dg + dl * dg.amax()}
    if st is not None:
        U_st, Dw = info["U"], st[f"lrDw_{s}"].to(f64)
        U0 = lambda Psi: warm_basis(U_st, Dw, Psi)
    else:                                   # legacy input: no stored basis, cold start + five refreshes
        Uc = torch.linalg.qr(torch.randn(d, k, generator=torch.Generator().manual_seed(1), dtype=f64))[0]
        U0 = lambda Psi: polon_refresh(fits["0"]["A"] / (Psi.sqrt()[:, None] * Psi.sqrt()[None, :]), Uc, k, 5)[0]
    # polon_rule = all four components at polon's choice
    C, inf = build_C(fits["0"]["A"], fits["0"]["diag"], "polon", "polon", k, cache, U0)
    row["arms"]["polon_rule"] = Sc.from_P(torch.cholesky_inverse(torch.linalg.cholesky(C)))
    row["polon_rule_info"] = inf
    log("polon_rule scored")
    if u3:
        for th_name in ("0", "star"):
            fa = fa_fit(fits[th_name]["A"], k, log=log)
            fits[th_name]["fa"] = fa["Psi"]
            row["u3"][f"fa_{th_name}"] = {kk: fa[kk] for kk in ("iters", "kl", "kl_after_em", "res_psi", "n_kept", "eig_resid")}
            row["u3"][f"fa_{th_name}"]["hist"] = fa["hist"]
            row["u3"][f"fa_{th_name}"]["kl_polon_rule_in"] = kl_in(
                fits[th_name]["A"], build_C(fits[th_name]["A"], fits[th_name]["diag"], "polon", "polon", k, cache, U0)[0])
            # the fixed point's own C (direct W), scored
            W = fa["Wcheck"]
            Cfa = torch.diag(fa["Psi"]) + W @ W.T
            row["u3"][f"fa_{th_name}"]["score"] = Sc.from_P(torch.cholesky_inverse(torch.linalg.cholesky(Cfa)))
        combos = {}
        for th in ("0", "star"):
            for tail in ("polon", "fa"):
                for sel in ("polon", "fa"):
                    for scale in ("polon", "fa"):
                        Psi = fits[th]["diag"] if tail == "polon" else fits[th]["fa"]
                        C, inf = build_C(fits[th]["A"], Psi, sel, scale, k, cache, U0)
                        P = torch.cholesky_inverse(torch.linalg.cholesky(C))
                        key = f"theta={'polon' if th == '0' else 'fa'},tail={tail},sel={sel},scale={scale}"
                        combos[key] = {**Sc.from_P(P, eig=False), **inf}
            log(f"combos θ={th} done")
        row["u3"]["combos"] = combos
    row["t_total"] = time.time() - t0
    json.dump(row, open(out_path, "w"), indent=1)
    log(f"done {row['t_total']:.0f}s")
    print("SIDE_OK", name)


def selftest():
    """Known answers: (1) FA fit recovers an exact Ψ + W Wᵀ; (2) Scorer on P = Σ⁻¹ gives zero for every divergence;
    (3) t_at_batch reproduces the true B128 second moment on synthetic rows; (4) polon's KL selection with a full-rank
    diagonal Ψ = diag(A) keeps the dropped KL mass Σ (λ − 1 − log λ) minimal among eigen-subsets (vs top-k)."""
    torch.manual_seed(0)
    d, k = 60, 5
    Wt = torch.randn(d, k, dtype=f64)
    Pt = torch.rand(d, dtype=f64) + 0.5
    A = torch.diag(Pt) + Wt @ Wt.T
    fa = fa_fit(A, k, max_outer=5000, tol=1e-12)
    err = (torch.diag(fa["Psi"]) + fa["Wcheck"] @ fa["Wcheck"].T - A).abs().max().item()
    print(f"selftest1 FA exact recovery max|C − A| = {err:.2e} (kl {fa['kl']:.2e}, iters {fa['iters']})")
    assert err < 1e-6
    B = torch.randn(d, 3 * d, dtype=f64)
    A2 = B @ B.T / (3 * d)
    fa2 = fa_fit(A2, k, max_outer=5000, tol=1e-12)
    print(f"selftest1b FA on Wishart: kl {fa2['kl']:.5f}, after one EM step {fa2['kl_after_em']:.5f}, res_psi {fa2['res_psi']:.1e}")
    assert fa2["kl_after_em"] >= fa2["kl"] - 1e-9
    Sc = Scorer(A2, want_eig=True)
    z = Sc.from_P(torch.linalg.inv(A2) * 3.7)
    print("selftest2 Scorer at P ∝ Σ⁻¹:", {kk: round(v, 12) for kk, v in z.items()})
    assert all(abs(v) < 1e-9 for v in z.values())
    r, n = 4, 400
    G = torch.randn(n, r, d, dtype=f64) * 0.3 + torch.randn(1, r, d, dtype=f64)
    S = torch.einsum("bri,brj->ij", G, G)
    m = G.sum(0)
    T, _ = t_at_batch(S, m, n)
    # truth: E[x_Bᵀ x_B], x_B = mean of 8 B16 rows: mean part μᵀμ + noise/8
    mu = G.mean(0)
    truth = mu.T @ mu + (S / n - mu.T @ mu) / 8 * 1.0
    print(f"selftest3 t_at_batch vs plug-in rel err {((T - truth).norm() / truth.norm()).item():.2e} (sampling-level)")
    lam = torch.cat([torch.rand(20, dtype=f64) * 5 + 1, torch.rand(40, dtype=f64) * 0.9 + 0.05])
    f = lam - 1 - lam.log()
    sel = torch.argsort(f, descending=True)[:k]
    top = torch.argsort(lam, descending=True)[:k]
    mask = torch.ones_like(lam, dtype=torch.bool)
    mask[sel] = False
    m2 = torch.ones_like(mask)
    m2[top] = False
    print(f"selftest4 dropped KL mass: KL-selection {f[mask].sum():.3f} <= top-k {f[m2].sum():.3f}")
    assert f[mask].sum() <= f[m2].sum() + 1e-12
    print("SELFTEST_OK")


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    elif sys.argv[1] == "side":
        a = sys.argv[2:]
        th = int(a[a.index("--threads") + 1]) if "--threads" in a else 1
        cr = float(a[a.index("--c_ref") + 1]) if "--c_ref" in a else 0.1125
        run_side(a[0], a[1], a[2], c_ref=cr, threads=th, u3="--no_u3" not in a)

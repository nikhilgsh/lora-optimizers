"""Rank-side (r x r) gradient-statistics filter and balanced r-side direction for a LoRA pair.

Pair: A (r, d_in), B (d_out, r), merged W = s B A. Factor gradients G_A = s B^T G_W (r, d_in), G_B = s G_W A^T
(d_out, r); momenta M_A, M_B (EMA beta1 of the gradients).

Statistics (all r x r):
  N_A = EMA_beta2[G_A G_A^T],  P_A = EMA_beta3[M_A M_A^T]      (A side; B side: N_B = EMA[G_B^T G_B], P_B = EMA[M_B^T M_B])
With a signal S and white (in time) noise Sigma, N = S + Sigma and the momentum's second moment is P = S + c Sigma,
c = (1 - beta1) / (1 + beta1) for a stationary EMA (c_t below for bias-corrected momentum at step t), so
  S_hat = (P - c N) / (1 - c).
For noise with lag-1 autocorrelation rho (AR(1) in time), c(rho) = c (1 + rho beta1) / (1 - rho beta1); rho is solved
from traces with L = EMA[sym(G_t G_{t-1}^T)] = S + rho Sigma (solve_noise_rho).

Filter (eigenvalues = signal fraction SNR / (1 + SNR), clipped to [0, 1]):
  F = clip01(N^{-1/2} S_hat N^{-1/2}),   K_A = N_A^{-1/2} F_A N_A^{1/2}   (left multiplier on dA),
                                          K_B = N_B^{1/2} F_B N_B^{-1/2}   (right multiplier on dB).
K_A is similar to F (same eigenvalues). Under a gauge change A -> G A, B -> B G^{-1} the statistics transform as
N_A -> G^{-T} N_A G^{-1}, N_B -> G N_B G^T, and K_A -> G K_A G^{-1}, K_B -> G K_B G^{-1}, which is what a left
multiplier on dA (dA -> G dA) and a right multiplier on dB (dB -> dB G^{-1}) need for the merged step to be unchanged.
The symmetric F placed between the r-side whitener and the polar factor (the form (B^T B)^{-1/2} F Phi(...)) is only
gauge covariant when F is expressed in the whitened frame; K_A F-similar on the factor side is the covariant placement.

Balanced r-side direction (DiMuon's d side kept, its r side replaced by the factor whitener):
  Z_A = (B^T B)^{-1/2} M_A,  dA = K_A (B^T B)^{-1/2} Phi(Z_A R_A) R_A,  R_A = cond(column energies of the WHITENED old
  momentum (B^T B)^{-1/2} M_A_old)  (DiMuon's d-side conditioner, computed in the whitened frame so it is gauge
  invariant: the whitened momentum changes by an orthogonal r x r rotation under a gauge change),
  dB = L_B Phi(L_B M_B (A A^T)^{-1/2}) (A A^T)^{-1/2} K_B,  L_B from row energies of M_B_old (A A^T)^{-1/2}.
The merged Frobenius rule with factor_norm='keep' then sets the per-pair merged size.
"""
import torch
from nlalib.spd import damped_inv_power  # noqa: F401  (re-exported)


def white_noise_c(beta1, t=None):
    """Noise-variance factor of the momentum relative to one gradient: c = (1-b)/(1+b). With t (1-based step), the
    factor of the BIAS-CORRECTED momentum m_t / (1 - b^t) started at 0: c (1 - b^{2t}) / (1 - b^t)^2 (= 1 at t = 1)."""
    c = (1.0 - beta1) / (1.0 + beta1)
    if t is None:
        return c
    return c * (1.0 - beta1 ** (2 * t)) / (1.0 - beta1 ** t) ** 2


def ar1_momentum_c(beta1, rho, t=None):
    """Momentum noise factor for AR(1) noise with lag-1 correlation rho (stationary limit, times white_noise_c's
    finite-t bias factor when t is given): c (1 + rho b) / (1 - rho b)."""
    return white_noise_c(beta1, t) * (1.0 + rho * beta1) / (1.0 - rho * beta1)


def solve_noise_rho(n_tr, l_tr, p_tr, beta1, t=None, lo=-0.9, hi=0.95, iters=60, c0=None):
    """rho from traces n = s + sig, l = s + rho sig, p = s + c(rho) sig: (n - l) / (n - p) = (1 - rho) / (1 - c(rho)).
    Tensors (...,) in, rho (...,) out; bisection (the right side is monotone decreasing in rho on [lo, hi] for
    beta1 in (0, 1)); rho clamped to [lo, hi]; where n - p <= 0 (no measurable noise) rho = 0. c0 (float or (...,)
    tensor): the white-noise factor to use in place of white_noise_c(beta1, t), c(rho) = c0 (1 + rho b) / (1 - rho b)."""
    n_tr, l_tr, p_tr = (x.double() for x in (n_tr, l_tr, p_tr))
    den = n_tr - p_tr
    ok = den > 1e-12 * n_tr.abs().clamp_min(1e-300)
    target = torch.where(ok, (n_tr - l_tr) / torch.where(ok, den, torch.ones_like(den)), torch.ones_like(den))

    def h(rho):
        if c0 is None:
            return (1.0 - rho) / (1.0 - ar1_momentum_c(beta1, rho, t))
        return (1.0 - rho) / (1.0 - c0 * (1.0 + rho * beta1) / (1.0 - rho * beta1))
    a = torch.full_like(target, lo)
    b = torch.full_like(target, hi)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        go_right = h(mid) > target                    # h decreasing: h(mid) > target -> root to the right
        a = torch.where(go_right, mid, a)
        b = torch.where(go_right, b, mid)
    rho = 0.5 * (a + b)
    return torch.where(ok, rho, torch.zeros_like(rho))


def signal_from_momentum(P, N, c):
    """S_hat = (P - c N) / (1 - c); c a float or a (...,) tensor."""
    if not torch.is_tensor(c):
        return (P - c * N) / (1.0 - c)
    c = c.to(P.dtype)[..., None, None]
    return (P - c * N) / (1.0 - c)


def _sym(X):
    return 0.5 * (X + X.transpose(-2, -1))


def sym_half_powers(N, rel_damp):
    """(N + rel_damp tr(N)/r I)^{-1/2} and ^{1/2} from one float64 eigh. A zero-trace N gives (I, I)."""
    S = _sym(N.double())
    r = S.shape[-1]
    eye = torch.eye(r, dtype=S.dtype, device=S.device)
    tr = torch.diagonal(S, dim1=-2, dim2=-1).sum(-1)
    lam, U = torch.linalg.eigh(S + (rel_damp * tr / r)[..., None, None] * eye)
    live = (tr > 0)[..., None, None]
    lam = lam.clamp_min(torch.finfo(torch.float64).tiny)
    inv = (U * lam.rsqrt()[..., None, :]) @ U.transpose(-2, -1)
    half = (U * lam.sqrt()[..., None, :]) @ U.transpose(-2, -1)
    return torch.where(live, inv, eye.expand_as(inv)), torch.where(live, half, eye.expand_as(half))


def signal_fraction_filter(N, S, rel_damp=1e-6):
    """F = clip01(N^{-1/2} S N^{-1/2}) (symmetric, eigenvalues w in [0, 1]); returns (F, w, N^{-1/2}, N^{1/2}), all
    float64. w ascending."""
    Ni, Nh = sym_half_powers(N, rel_damp)
    M = _sym(Ni @ S.double() @ Ni)
    w, U = torch.linalg.eigh(M)
    w = w.clamp(0.0, 1.0)
    F = (U * w[..., None, :]) @ U.transpose(-2, -1)
    return F, w, Ni, Nh


def filter_multipliers(N_A, S_A, N_B, S_B, rel_damp=1e-6):
    """K_A = N_A^{-1/2} F_A N_A^{1/2} (left on dA) and K_B = N_B^{1/2} F_B N_B^{-1/2} (right on dB), float64, plus the
    filter eigenvalues (w_A, w_B)."""
    FA, wA, NiA, NhA = signal_fraction_filter(N_A, S_A, rel_damp)
    FB, wB, NiB, NhB = signal_fraction_filter(N_B, S_B, rel_damp)
    return NiA @ FA @ NhA, NhB @ FB @ NiB, wA, wB


def balanced_dirs(A, B, MA_old, MB_old, MA, MB, cond, polar, KA=None, KB=None, rel_damp=1e-4):
    """Balanced r-side directions (module docstring). cond(m, dim) -> DiMuon conditioner of the energies of m summed
    over `dim` (dim=-2: per column, dim=-1: per row); polar(Z) -> polar factor. KA, KB (r x r) or None (= I).
    Stacked (n, ...) tensors; returns (dA, dB) in A's dtype. B = 0 gives (B^T B)^{-1/2} = I (and M_A = 0 there)."""
    dt = A.dtype
    WiB = damped_inv_power(B.transpose(-2, -1) @ B, 0.5, rel_damp).to(dt)        # (B^T B)^{-1/2}
    WiA = damped_inv_power(A @ A.transpose(-2, -1), 0.5, rel_damp).to(dt)        # (A A^T)^{-1/2}
    ZA_old, ZB_old = WiB @ MA_old.to(dt), MB_old.to(dt) @ WiA
    RA = cond(ZA_old, -2)                                                          # (n, d_in)
    LB = cond(ZB_old, -1)                                                          # (n, d_out)
    ZA = WiB @ MA.to(dt) * RA[..., None, :]
    ZB = LB[..., :, None] * (MB.to(dt) @ WiA)
    dA = WiB @ polar(ZA).to(dt) * RA[..., None, :]
    dB = LB[..., :, None] * polar(ZB).to(dt) @ WiA
    if KA is not None:
        dA = KA.to(dt) @ dA
    if KB is not None:
        dB = dB @ KB.to(dt)
    return dA, dB


def direction_covectors(A, B, U, Vv, scale):
    """r-space covectors x_i (A side) and y_i (B side) with x_i^T G_A = u_i^T G_W and G_B y_i = G_W v_i for
    G_A = s B^T G_W, G_B = s G_W A^T: x_i = (B^T B)^{-1} B^T u_i / s, y_i = (A A^T)^{-1} A v_i / s (u_i in col(B),
    v_i in row(A)). U (.., d_out, k), Vv (.., d_in, k); returns X (.., r, k), Y (.., r, k)."""
    A, B = A.double(), B.double()
    X = torch.linalg.solve(B.transpose(-2, -1) @ B, B.transpose(-2, -1) @ U.double()) / scale
    Y = torch.linalg.solve(A @ A.transpose(-2, -1), A @ Vv.double()) / scale
    return X, Y


def quad_along(M, X):
    """x_i^T M x_i for the columns x_i of X: (.., r, r), (.., r, k) -> (.., k)."""
    return (X * (M.double() @ X)).sum(-2)


def flatness_gamma(S, k):
    """OLS slope of ln k_i on ln S_i over directions (last axis), the KDIR gamma of a realized step."""
    x, y = torch.log(S.double()), torch.log(k.double().clamp_min(1e-300))
    x, y = x - x.mean(-1, keepdim=True), y - y.mean(-1, keepdim=True)
    return (x * y).sum(-1) / (x * x).sum(-1).clamp_min(1e-300)


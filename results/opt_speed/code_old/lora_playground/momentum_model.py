"""Signal + noise model of a LoRA factor's momentum, for the d-side metric oracle (docs/notes/momentum_model.md).

Per-step factor gradient (r x d, rows indexed by the rank, d the preconditioned side; m_B transposed):
    g_s = ḡ + ε_s,   rows of ε_s iid N(0, Σ), independent over steps s.
The truth's metric is the per-step second moment T = E[g_sᵀ g_s] / r = ḡᵀḡ / r + Σ.

Optimizer recursions (lora_playground/optim.py, CurvatureWhitenLoRA._cw_apply_grouped; β = beta1):
    m_t = β m_{t-1} + (1 - β) g_t                       (optim.py:4078 fp32 store, 4081-4083 bf16 store)
    m̂_t = β m_t + (1 - β) g_t = β² m_{t-1} + (1 - β²) g_t   (cw_nesterov, optim.py:4405; no bias correction)
    m_t / (1 - β^t)                                     (cw_nesterov=False, optim.py:4408)
With m_0 = 0 each is a ḡ + b G Σ^1/2 in law (G r x d iid N(0, 1)); ema_coeffs gives (a, b²).
SNR of the stepped vector: ρ_M = a² ‖ḡ‖² / (b² r tr Σ) = ρ_g a² / b², ρ_g = ‖ḡ‖² / (r tr Σ) the per-step SNR.
"""
import math

import torch


def ema_coeffs(beta, t=None, kind="ema"):
    """(a, b²) with M = a ḡ + b G Σ^1/2 in law after t steps from m_0 = 0 (t None: stationary, t -> inf).

    kind: "ema" the stored momentum m_t; "nesterov" the cw_nesterov lookahead m̂_t; "bc" m_t / (1 - β^t).
      ema:      a = 1 - β^t,      b² = (1 - β)(1 - β^2t) / (1 + β)
      nesterov: a = 1 - β^(t+1),  b² = (1 - β²)² + (1 - β)² β⁴ (1 - β^(2(t-1))) / (1 - β²)
      bc:       a = 1,            b² = ema's b² / (1 - β^t)²"""
    p = (lambda n: 0.0) if t is None else (lambda n: beta ** n)
    if t is not None and t < 1:
        raise ValueError(f"t must be >= 1, got {t}")
    if kind == "ema":
        return 1 - p(t), (1 - beta) * (1 - p(2 * t if t is not None else 1)) / (1 + beta)
    if kind == "nesterov":
        tail = 0.0 if t is not None and t == 1 else (1 - p(2 * (t - 1)) if t is not None else 1.0)
        return 1 - p(t + 1 if t is not None else 1), (1 - beta ** 2) ** 2 + (1 - beta) ** 2 * beta ** 4 * tail / (1 - beta ** 2)
    if kind == "bc":
        a, b2 = ema_coeffs(beta, t, "ema")
        return 1.0, b2 / a ** 2
    raise ValueError(f"kind must be ema / nesterov / bc, got {kind!r}")


def snr_gain(beta, t=None, kind="ema"):
    """ρ_M / ρ_g = a² / b²."""
    a, b2 = ema_coeffs(beta, t, kind)
    return a * a / b2


def split_signal_noise(T, G1, G2, r=None):
    """Signal / noise split of the truth.

    T (d x d) = E[gᵀg] / r (undamped); G1, G2 (r x d) the mean factor gradient of two disjoint truth passes, each
    ḡ + (independent estimation noise). Returns
      s2      = <G1, G2>                 unbiased ‖ḡ‖²
      rtrS    = r tr T - s2             unbiased r tr Σ  (E ‖ε‖² per step)
      rho_g   = s2 / rtrS               per-step SNR
      gbar    = Ḡ sqrt(s2 / ‖Ḡ‖²)        Ḡ = (G1 + G2)/2 shrunk to the unbiased norm (0 if s2 <= 0)
      Sigma   = T - gbarᵀ gbar / r        eigenvalues clamped at 0 (for sampling; tr Σ ≈ rtrS / r)"""
    r = G1.shape[0] if r is None else r
    s2 = (G1 * G2).sum()
    rtrS = r * T.diagonal().sum() - s2
    Gm = 0.5 * (G1 + G2)
    gbar = Gm * torch.sqrt(s2.clamp_min(0) / (Gm * Gm).sum())
    S = T - gbar.mT @ gbar / r
    w, V = torch.linalg.eigh(0.5 * (S + S.mT))
    Sigma = (V * w.clamp_min(0)) @ V.mT
    return dict(s2=s2.item(), rtrS=rtrS.item(), rho_g=(s2 / rtrS).item(), gbar=gbar, Sigma=Sigma,
                Sigma_half=(V * w.clamp_min(0).sqrt()) @ V.mT, Sigma_neg=(-w.clamp_max(0)).sum().item())


def cos2_pred(s2, rtrS, a, b2, gSg=0.0):
    """Ratio-of-expectations prediction of cos²(M, ḡ) (Frobenius) for M = a ḡ + b G Σ^1/2:
    (a² s2² + b² gSg) / (s2 (a² s2 + b² rtrS)), gSg = tr(ḡ Σ ḡᵀ) (= E<GΣ^1/2, ḡ>²)."""
    return (a * a * s2 * s2 + b2 * gSg) / (s2 * (a * a * s2 + b2 * rtrS))


def span_frac_pred(sig_P, noise_P, s2, rtrS, a, b2):
    """Predicted energy fraction ‖M P‖² / ‖M‖² for a projector P independent of M:
    (a² ‖ḡ P‖² + b² r tr(P Σ)) / (a² ‖ḡ‖² + b² r tr Σ); sig_P = ‖ḡP‖², noise_P = r tr(PΣ)."""
    return (a * a * sig_P + b2 * noise_P) / (a * a * s2 + b2 * rtrS)


def cross_cos2(M, G1, G2):
    """cos²(M, ḡ) per leading index, ḡ estimated by two independent passes: <M,G1><M,G2> / (‖M‖² <G1,G2>)
    (numerator and <G1,G2> unbiased for <M,ḡ>² and ‖ḡ‖² given M)."""
    num = (M * G1).sum((-2, -1)) * (M * G2).sum((-2, -1))
    return num / ((M * M).sum((-2, -1)) * (G1 * G2).sum())


def sample_momenta(n, gbar, Sigma_half, a, b, gen=None):
    """n draws of a ḡ + b G Σ^1/2, (n, r, d)."""
    r, d = gbar.shape
    G = torch.randn(n, r, d, dtype=gbar.dtype, device=gbar.device, generator=gen)
    return a * gbar + b * (G @ Sigma_half)


def surrogate_jt_signal(T, ds, U, K, C):
    """Small-r surrogate of the expected T-weighted step error when E[MᵀM] = C (msign acting as a scalar, ratio of
    expectations): J = 1 - tr(Q̂^-1 C) / sqrt(tr(Q̂^-1 T Q̂^-1 C) tr(T^-1 C)). With Â = T^1/2 Q̂^-1 T^1/2 and
    Ĉ = T^-1/2 C T^-1/2: J = 1 - tr(Â Ĉ) / sqrt(tr(Â² Ĉ) tr Ĉ), the Ĉ-weighted 1 - mean/rms of Â's spectrum.
    C = r T gives metric_oracle.surrogate_jt; C = a² ḡᵀḡ + b² r Σ the signal + noise model. T: the damped metric."""
    d = ds.numel()
    W = (1.0 / ds)[:, None] * (torch.eye(d, dtype=ds.dtype, device=ds.device) + U @ torch.diag(K.rsqrt() - 1) @ U.mT)
    Qi = W @ W.mT
    QiC = Qi @ C
    num = QiC.diagonal().sum()
    den1 = ((Qi @ T) * QiC.mT).sum()                          # tr(Q̂^-1 T Q̂^-1 C)
    den2 = torch.linalg.solve(T, C).diagonal().sum()           # tr(T^-1 C)
    return (1 - num / torch.sqrt(den1 * den2)).item()


def spearman(x, y):
    """Spearman rank correlation of two equal-length sequences (no tie correction)."""
    rx = torch.tensor(list(x), dtype=torch.float64).argsort().argsort().double()
    ry = torch.tensor(list(y), dtype=torch.float64).argsort().argsort().double()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = rx.norm() * ry.norm()
    return (rx * ry).sum().item() / den.item() if den > 0 else math.nan

"""CPU tests of lora_playground.snr_filter: filter limits, rho solve, gauge covariance of the balanced filtered step."""
import torch

from lora_playground import snr_filter as sf

torch.manual_seed(0)


def _psd(r, k=None, scale=1.0):
    X = torch.randn(r, k or 2 * r, dtype=torch.float64)
    return scale * X @ X.T / X.shape[1]


def _polar(Z):
    U, _, Vh = torch.linalg.svd(Z, full_matrices=False)
    return U @ Vh


def _cond(m, dim, power=0.25, damping=1e-4):
    e = (m * m).sum(dim=dim)
    return (e / e.amax(dim=-1, keepdim=True) + damping) ** -power


def test_filter_identity_without_noise():
    S = _psd(8)
    F, w, _, _ = sf.signal_fraction_filter(S, S, rel_damp=0.0)
    assert torch.allclose(F, torch.eye(8, dtype=F.dtype), atol=1e-8)
    KA, KB, wA, wB = sf.filter_multipliers(S, S, S, S, rel_damp=0.0)
    assert torch.allclose(KA, torch.eye(8, dtype=KA.dtype), atol=1e-8)
    assert torch.allclose(KB, torch.eye(8, dtype=KB.dtype), atol=1e-8)


def test_filter_vanishes_for_pure_noise():
    Sig = _psd(8)
    c = sf.white_noise_c(0.9)
    S_hat = sf.signal_from_momentum(c * Sig, Sig, c)            # P = c Sigma, N = Sigma, no signal
    F, w, _, _ = sf.signal_fraction_filter(Sig, S_hat)
    assert w.abs().max() < 1e-8 and F.abs().max() < 1e-8


def test_signal_recovered_and_fraction():
    S, Sig = _psd(6, 3), _psd(6)
    c = sf.white_noise_c(0.9)
    S_hat = sf.signal_from_momentum(S + c * Sig, S + Sig, c)
    assert torch.allclose(S_hat, S, atol=1e-10)
    # eigenvalues of F = generalized eigenvalues of (S, S + Sigma) = SNR / (1 + SNR)
    _, w, _, _ = sf.signal_fraction_filter(S + Sig, S_hat, rel_damp=0.0)
    ref = torch.linalg.eigvals(torch.linalg.solve(S + Sig, S)).real.sort().values
    assert torch.allclose(w, ref.clamp(0, 1), atol=1e-8)


def test_bias_corrected_c():
    assert abs(sf.white_noise_c(0.9, 1) - 1.0) < 1e-12
    assert abs(sf.white_noise_c(0.9, 10_000) - 1 / 19) < 1e-12
    # Monte Carlo: variance of the bias-corrected EMA of white noise at t = 5
    g = torch.randn(200_000, 5, dtype=torch.float64)
    m = torch.zeros(200_000, dtype=torch.float64)
    for t in range(5):
        m = 0.9 * m + 0.1 * g[:, t]
    assert abs((m / (1 - 0.9 ** 5)).var().item() - sf.white_noise_c(0.9, 5)) < 0.01


def test_rho_solve_recovers_ar1():
    s, sig = torch.tensor([0.3, 0.0, 1.0]), torch.tensor([1.0, 2.0, 0.5])
    for rho in (-0.3, 0.0, 0.4, 0.8):
        c = sf.ar1_momentum_c(0.9, rho)
        est = sf.solve_noise_rho(s + sig, s + rho * sig, s + c * sig, 0.9)
        assert torch.allclose(est, torch.full_like(est, rho, dtype=est.dtype), atol=1e-6), (rho, est)


def test_ar1_c_monte_carlo():
    n, T, rho = 100_000, 300, 0.5
    e = torch.zeros(n, dtype=torch.float64)
    m = torch.zeros(n, dtype=torch.float64)
    for _ in range(T):
        e = rho * e + (1 - rho ** 2) ** 0.5 * torch.randn(n, dtype=torch.float64)
        m = 0.9 * m + 0.1 * e
    assert abs(m.var().item() - sf.ar1_momentum_c(0.9, rho)) < 0.01


def _merged(A, B, dA, dB, s):
    U = s * (B @ dA + dB @ A)
    return U / U.norm()                                          # merged rule (keep): per-pair size set by lr


def test_gauge_covariance_of_filtered_step():
    r, d_in, d_out, s = 4, 12, 10, 1.0
    A = torch.randn(r, d_in, dtype=torch.float64)
    B = torch.randn(d_out, r, dtype=torch.float64)
    MAo, MBo = torch.randn(r, d_in, dtype=torch.float64), torch.randn(d_out, r, dtype=torch.float64)
    MA, MB = torch.randn(r, d_in, dtype=torch.float64), torch.randn(d_out, r, dtype=torch.float64)
    NA, NB = _psd(r), _psd(r)
    SA, SB = 0.4 * _psd(r, 2), 0.3 * _psd(r, 2)
    G = torch.randn(r, r, dtype=torch.float64) + 2 * torch.eye(r, dtype=torch.float64)
    Gi = torch.linalg.inv(G)

    def step(A, B, MAo, MBo, MA, MB, NA, SA, NB, SB, filt):
        KA, KB, _, _ = sf.filter_multipliers(NA, SA, NB, SB, rel_damp=0.0) if filt else (None, None, 0, 0)
        dA, dB = sf.balanced_dirs(A[None], B[None], MAo[None], MBo[None], MA[None], MB[None], _cond, _polar,
                                  None if KA is None else KA[None], None if KB is None else KB[None], rel_damp=0.0)
        return _merged(A, B, dA[0], dB[0], s)

    for filt in (False, True):
        U0 = step(A, B, MAo, MBo, MA, MB, NA, SA, NB, SB, filt)
        U1 = step(G @ A, B @ Gi, Gi.T @ MAo, MBo @ G.T, Gi.T @ MA, MB @ G.T,
                  Gi.T @ NA @ Gi, Gi.T @ SA @ Gi, G @ NB @ G.T, G @ SB @ G.T, filt)
        assert (U0 - U1).abs().max() < 1e-6, (filt, (U0 - U1).abs().max())
    # and the filter does change the step (the test is not vacuous)
    assert (step(A, B, MAo, MBo, MA, MB, NA, SA, NB, SB, True) -
            step(A, B, MAo, MBo, MA, MB, NA, SA, NB, SB, False)).abs().max() > 1e-3


def test_direction_covectors():
    r, d_in, d_out, s = 4, 9, 7, 0.5
    A = torch.randn(r, d_in, dtype=torch.float64)
    B = torch.randn(d_out, r, dtype=torch.float64)
    U, _, Vh = torch.linalg.svd(s * B @ A)
    U, V = U[:, :r], Vh[:r].T
    GW = torch.randn(d_out, d_in, dtype=torch.float64)
    X, Y = sf.direction_covectors(A, B, U, V, s)
    assert torch.allclose(X.T @ (s * B.T @ GW), U.T @ GW, atol=1e-10)
    assert torch.allclose((s * GW @ A.T) @ Y, GW @ V, atol=1e-10)


def test_flatness_gamma():
    S = torch.tensor([4.0, 2.0, 1.0, 0.5])
    assert abs(sf.flatness_gamma(S, S ** 0.3).item() - 0.3) < 1e-6

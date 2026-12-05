"""CPU checks of scripts/diag/mlp_wide_structure.py on a planted SwiGLU case.

Planted up_B-type truth: per token δu = φ ⊙ (Wᵀ δ), δ ~ N(0, S_δ) independent of φ (φ with a nonzero mean so E[φφᵀ]
is not diagonal), weight w = 1. Then the population T = E[δu δuᵀ] = (Wᵀ S_δ W) ⊙ E[φφᵀ] exactly (model c), while the
known-weight low-rank model a = Wᵀ S_δ W is rank 2048-analogue (here 6 of 16) and misses the gate."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "diag"))
from head_tail import kl_best_scale  # noqa: E402
from mlp_wide_structure import (accumulate, base_plus_rank, corr_cal, lr_diag_fit, swiglu_models,  # noqa: E402
                                whiten_curve)
from structure_kl import logdet  # noqa: E402

DT = torch.float64


def _planted(n=200_000, h=6, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(h, d, generator=g, dtype=DT) / h ** 0.5             # W_down-like: (hidden, wide)
    Ld = torch.randn(h, h, generator=g, dtype=DT)
    Sd = Ld @ Ld.T / h + 0.1 * torch.eye(h, dtype=DT)
    mu = torch.rand(d, generator=g, dtype=DT) + 0.2
    Lp = torch.randn(d, d, generator=g, dtype=DT) * 0.3
    Ephi = Lp @ Lp.T + mu[:, None] * mu[None, :]
    delta = torch.randn(n, h, generator=g, dtype=DT) @ torch.linalg.cholesky(Sd).T
    phi = mu + torch.randn(n, d, generator=g, dtype=DT) @ Lp.T
    du = phi * (delta @ W)
    return W, Sd, Ephi, delta, phi, du


def test_accumulate_matches_explicit_sums():
    W, Sd, Ephi, delta, phi, du = _planted(n=500)
    x = torch.randn(500, 6, dtype=DT)
    wu, wd = torch.rand(500, dtype=DT), torch.rand(500, dtype=DT)
    acc = {k: torch.zeros(16, 16, dtype=DT) for k in ("PP", "PPwu", "PPwd", "UUw")}
    acc.update({k: torch.zeros(6, 6, dtype=DT) for k in ("Sd", "Sdw", "Sx", "Sxw")})
    acc["ntok"] = 0
    accumulate(acc, phi, x, wu, wd, delta, du)
    torch.testing.assert_close(acc["UUw"], torch.einsum("t,ti,tj->ij", wu, du, du))
    torch.testing.assert_close(acc["PPwd"], torch.einsum("t,ti,tj->ij", wd, phi, phi))
    torch.testing.assert_close(acc["Sxw"], torch.einsum("t,ti,tj->ij", wd, x, x))
    assert acc["ntok"] == 500


def test_hadamard_model_exact_in_population_and_beats_lowrank():
    W, Sd, Ephi, *_ = _planted(n=10)
    T = (W.T @ Sd @ W) * Ephi
    P = swiglu_models(W, Sd, Sd, Ephi, Ephi, W, "B")
    Tt = T / torch.linalg.eigvalsh(T)[-1] + 1e-6 * torch.eye(16, dtype=DT)
    ld = logdet(Tt)
    kc = kl_best_scale(Tt, corr_cal(P["c"], Tt.diagonal(), eps=1e-12), ld)
    ka, _, _ = lr_diag_fit(Tt, P["a"], ld)
    kb, _, _ = lr_diag_fit(Tt, P["b"], ld)
    kdiag = kl_best_scale(Tt, torch.diag(Tt.diagonal()), ld)
    assert kc < 1e-4, kc
    assert ka > 10 * max(kc, 1e-3) and kb > 10 * max(kc, 1e-3)
    assert ka < kdiag + 1e-9            # c = small on the grid keeps the diagonal; the grid can only improve on it


def test_token_exact_matches_hadamard_under_independence():
    """Sample moments: the per-token second moment of δu (model d) agrees with the Hadamard of sample moments (model c)
    up to sampling error when δ and φ are independent."""
    W, Sd, Ephi, delta, phi, du = _planted()
    n = du.shape[0]
    Pd = du.T @ du / n
    Pc = (W.T @ (delta.T @ delta / n) @ W) * (phi.T @ phi / n)
    assert ((Pd - Pc).norm() / Pd.norm()).item() < 0.03
    # and a dependent gate (φ scaled by |δ_0|) breaks it
    phi2 = phi * delta[:, :1].abs()
    du2 = phi2 * (delta @ W)
    Pd2 = du2.T @ du2 / n
    Pc2 = (W.T @ (delta.T @ delta / n) @ W) * (phi2.T @ phi2 / n)
    assert ((Pd2 - Pc2).norm() / Pd2.norm()).item() > 0.1


def test_corr_cal_keeps_truth_diagonal():
    W, Sd, Ephi, *_ = _planted(n=10)
    P = (W.T @ Sd @ W) * Ephi
    dT = torch.rand(16, dtype=DT) + 1
    torch.testing.assert_close(corr_cal(P, dT).diagonal(), dT)


def test_whiten_curve_matches_explicit_base_plus_rank():
    W, Sd, Ephi, *_ = _planted(n=10)
    g = torch.Generator().manual_seed(3)
    X = torch.randn(16, 40, generator=g, dtype=DT)
    Tt = X @ X.T / 40 + 0.05 * torch.eye(16, dtype=DT)
    B = corr_cal((W.T @ Sd @ W) * Ephi, Tt.diagonal())
    ld = logdet(Tt)
    curve, lam, V, Lc = whiten_curve(Tt, B, (0, 2, 5, 16))
    assert abs(curve[0] - kl_best_scale(Tt, B, ld)) < 1e-9
    for k in (2, 5):
        assert abs(curve[k] - kl_best_scale(Tt, base_plus_rank(lam, V, Lc, k), ld)) < 1e-8
    assert curve[16] < 1e-9


def test_fit_models_planted_runs_and_hadamard_wins():
    """End-to-end fit_models on the planted population: (c) ≈ exact, beats (a) and diag; every model PD."""
    from mlp_wide_structure import fit_models
    W, Sd, Ephi, *_ = _planted(n=10)
    T = (W.T @ Sd @ W) * Ephi
    Tt = T / torch.linalg.eigvalsh(T)[-1] + 1e-6 * torch.eye(16, dtype=DT)
    ld = logdet(Tt)
    q = torch.linalg.qr(torch.randn(16, 2, dtype=DT))[0]
    q6 = torch.linalg.qr(torch.randn(6, 2, dtype=DT))[0]
    used = (Tt.diagonal().clone(), q, torch.ones(2, dtype=DT) * 2)
    reuse = (Sd.diagonal().clone(), q6, torch.ones(2, dtype=DT) * 2)
    st = dict(PP=Ephi, PPw=Ephi, S_w=Sd, S_u=Sd, Dtok=T, reuse_T=Sd)
    M, how, klfit = fit_models(Tt, ld, st, W, W, "B", used, reuse)
    for n, Mx in M.items():
        assert torch.linalg.eigvalsh(0.5 * (Mx + Mx.T)).min() > 0, n
    assert klfit["c"] < 1e-2 and klfit["b_reuse_T"] == klfit["b"]
    assert kl_best_scale(Tt, M["c"], ld) < kl_best_scale(Tt, M["diagT"], ld)
    assert kl_best_scale(Tt, M["e"], ld) <= kl_best_scale(Tt, M["c"], ld) + 1e-9


def test_hadamard_compressed_full_rank_is_exact_and_rank1_is_mean_gate():
    from mlp_wide_structure import hadamard_compressed
    W, Sd, Ephi, *_ = _planted(n=10)
    out = hadamard_compressed(W, Sd, Sd, Ephi, "B", (1, 16, 64))
    K = W.T @ Sd @ W
    torch.testing.assert_close(out["c_m16"], K * Ephi)
    torch.testing.assert_close(out["c_m64"], K * Ephi)
    torch.testing.assert_close(out["c_m1"].diagonal(), (K * Ephi).diagonal())   # diagonal kept exactly at any m
    lam, V = torch.linalg.eigh(Ephi)
    v = V[:, -1]
    off = lam[-1] * v[:, None] * K * v[None, :]
    torch.testing.assert_close(out["c_m1"] - torch.diag(out["c_m1"].diagonal()), off - torch.diag(off.diagonal()))


def test_silu_kernel_matches_monte_carlo():
    from mlp_wide_structure import silu_kernel, silu_kernel_mc_check
    g = torch.Generator().manual_seed(4)
    X = torch.randn(10, 30, generator=g, dtype=DT)
    Sig = X @ X.T / 30 + 0.05 * torch.eye(10, dtype=DT)
    mu = torch.randn(10, generator=g, dtype=DT) * 0.8 - 0.5
    Phi = silu_kernel(mu, Sig, n=16, tile=3)
    chk = silu_kernel_mc_check(mu, Sig, Phi, n_pairs=200, n_mc=200_000)
    assert chk["max_abs_over_se"] < 5, chk
    # diagonal by 1-D quadrature against a fine grid
    z = torch.linspace(-10, 10, 200_001, dtype=DT)
    pdf = torch.exp(-z ** 2 / 2) / (2 * torch.pi) ** 0.5
    i = 3
    a = mu[i] + Sig[i, i].sqrt() * z
    ref = ((a * torch.sigmoid(a)) ** 2 * pdf).sum() * (z[1] - z[0])
    assert abs(Phi[i, i] - ref) / ref < 1e-4         # 16-node Gauss-Hermite: ~6e-6


def test_silu_joint_kernel_matches_monte_carlo_and_reduces_to_product():
    """h = SiLU(g) ⊙ u with (g, u) = (W_g x, W_u x), x Gaussian: the GH joint kernel matches 4-d Monte Carlo; with u
    independent of g (Sug = 0) it equals E[φφᵀ] ⊙ (Suu + μ_u μ_uᵀ)."""
    from mlp_wide_structure import joint_kernel_mc_check, silu_joint_kernel, silu_kernel
    g = torch.Generator().manual_seed(5)
    h, d = 5, 8
    Wg, Wu = torch.randn(d, h, generator=g, dtype=DT) * 0.6, torch.randn(d, h, generator=g, dtype=DT) * 0.6
    X = torch.randn(h, 3 * h, generator=g, dtype=DT)
    C = X @ X.T / (3 * h) + 0.1 * torch.eye(h, dtype=DT)
    mu = torch.randn(h, generator=g, dtype=DT) * 0.5
    args = (Wg @ mu, Wu @ mu, Wg @ C @ Wg.T, Wu @ C @ Wg.T, Wu @ C @ Wu.T)
    Kh = silu_joint_kernel(*args, n=16, tile=3)
    chk = joint_kernel_mc_check(*args, Kh, n_pairs=100, n_mc=200_000)
    assert chk["max_abs_over_se"] < 5, chk
    Suu = args[4]
    K0 = silu_joint_kernel(args[0], args[1], args[2], torch.zeros_like(args[3]), Suu, n=16, tile=3)
    ref = silu_kernel(args[0], args[2], n=16) * (Suu + args[1][:, None] * args[1][None, :])
    torch.testing.assert_close(K0, ref, rtol=1e-8, atol=1e-10)


def test_isserlis_hadamard_matches_gaussian_monte_carlo():
    """E[(a ⊙ b)(a ⊙ b)ᵀ] for jointly Gaussian (a, b) with means: the Isserlis form equals the sample moment, and with
    zero cross-covariance it reduces to E[aaᵀ] ⊙ E[bbᵀ]."""
    from mlp_wide_structure import isserlis_hadamard
    g = torch.Generator().manual_seed(7)
    d = 6
    X = torch.randn(2 * d, 3 * d, generator=g, dtype=DT)
    C = X @ X.T / (3 * d) + 0.1 * torch.eye(2 * d, dtype=DT)
    mu = torch.randn(2 * d, generator=g, dtype=DT) * 0.7
    z = mu + torch.randn(400_000, 2 * d, generator=g, dtype=DT) @ torch.linalg.cholesky(C).T
    a_, b_ = z[:, :d], z[:, d:]
    e = a_ * b_
    emp = e.T @ e / z.shape[0]
    A, B, R = a_.T @ a_ / z.shape[0], b_.T @ b_ / z.shape[0], a_.T @ b_ / z.shape[0]
    model = isserlis_hadamard(A, B, R, a_.mean(0), b_.mean(0))
    assert ((model - emp).norm() / emp.norm()).item() < 0.02
    m0 = isserlis_hadamard(A, B, a_.mean(0)[:, None] * b_.mean(0)[None, :], a_.mean(0), b_.mean(0))
    torch.testing.assert_close(m0, A * B, rtol=1e-10, atol=1e-10)

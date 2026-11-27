"""lora_playground.warm_sketch: the refresh map against the optimizer itself, and the recursion's limits.

Checked: `refresh` reproduces LowRankCurvatureWhitenLoRA's forced eigh refresh (R̂ = I + U (K - 1) Uᵀ, basis-free) from
the optimizer's own sketch state, and `reseed` its re-seeded sketch; with a full-rank probe and diag(X) = 1 the
refresh is exact (no fill, top-k of X); the noiseless recursion converges to the population top-k from a random
start; the linearized theory reduces to exact top-k of the full EMA for well-separated pairs, and its stationary
variance matches the simulated recursion on a planted spectrum.
"""
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from lora_playground.warm_sketch import (WarmSketchSim, ema_neff, exact_pick, refresh, reseed, stationary_var,
                                         subspace_overlap)
from tests.test_lowrank_refresh_cholqr import PROD, Tiny


def _opt(steps=12):
    torch.manual_seed(0)
    m = Tiny()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    o = LR(m, lr=1e-2, **PROD, lowrank_rank=6, lowrank_oversample=8, lowrank_refresh_every=10 ** 9,
           lowrank_state="fp32", precond="one-sided")
    for t in range(1, steps + 1):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g) * (1 + torch.arange(p.shape[-1]) % 5)
        o.step()
    return o


def _rhat(U, K):
    return torch.eye(U.shape[0], dtype=U.dtype) + (U * (K - 1)) @ U.T


def test_refresh_and_reseed_match_optimizer():
    o = _opt()
    pre = {}
    for idxs, gkey in o._lr_groups.items():
        for side, dkey in (("A", "Q"), ("B", "P")):
            s = o._lr_store[(gkey, side)]
            Y = o._ny_get(s).double()
            U_all, G_all = o._U(s), o._G(s, idxs, side)
            for j, i in enumerate(idxs):
                Om = o._probe(o.pair_state[i], side, U_all[j], G_all[j]).double()
                pre[(gkey, side, j)] = (Y[j].clone(), Om.clone(), s["Dw"][j].double().clone(),
                                        o.pair_state[i][dkey].double().clone())
    o._lr_cache = {}
    o._lowrank_refresh(force=True)
    n = 0
    for (gkey, side, j), (Y, Om, Dw, raw) in pre.items():
        s = o._lr_store[(gkey, side)]
        k = s["K"].shape[-1]
        U, K = refresh(Y, Om, Dw, raw, k)
        Uo, Ko = o._U(s)[j].double(), s["K"][j].double()
        Ro, R = _rhat(Uo, Ko), _rhat(U, K)
        assert (R - Ro).norm() / (Ro - torch.eye(R.shape[0], dtype=R.dtype)).norm() < 1e-3
        G = o._G(s, [i for i, g in o._lr_groups.items() if g == gkey][0], side)[j].double()
        Om_new, Ny = reseed(Uo, Ko, G)
        torch.testing.assert_close(Ny, o._ny_get(s)[j].double(), rtol=1e-5, atol=1e-5)
        n += 1
    assert n >= 6


def _planted(d, k, gap, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    V = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=dtype)).Q
    lam = torch.cat([gap * (1 + torch.arange(k, 0, -1, dtype=dtype) / k), 0.5 + 0.5 * torch.rand(d - k, generator=g,
                                                                                            dtype=dtype)])
    lam = lam / lam.mean()
    T = (V * lam) @ V.T
    s = T.diagonal().rsqrt()
    return T * s[:, None] * s[None, :]                    # unit diagonal: raw = 1, whitened = raw coordinates


def test_full_probe_is_exact():
    d, k = 40, 6
    X = _planted(d, k, 6.0)
    Om = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(1), dtype=X.dtype)).Q
    one = torch.ones(d, dtype=X.dtype)
    U, K = refresh(X @ Om, Om, one, one, k, select="top")
    Ue, Ke = exact_pick(X, k, "top")
    torch.testing.assert_close(K.sort().values, Ke.sort().values, rtol=1e-6, atol=1e-6)
    assert subspace_overlap(U, Ue) > 1 - 1e-6     # the 1e-7 Gram jitter of optim.py


def test_noiseless_recursion_converges_to_top_k():
    d, k = 64, 6
    T = _planted(d, k, 8.0)
    w, V = torch.linalg.eigh(T)
    Th = (V * w.sqrt()) @ V.T
    sim = WarmSketchSim(Th, k, p=4, m=40000, b=0.98, n_upd=20, gen=torch.Generator().manual_seed(2),
                        select="top", track_full=False)
    ov = []
    for _ in range(6):
        sim.step()
        ov.append(subspace_overlap(sim.U, V[:, -k:]))
    assert ov[-1] > 0.995 and ov[-1] >= ov[0]


def test_separated_limit_equals_full_ema():
    lam = torch.tensor([100.0, 90.0, 80.0, 1e-3, 1e-3], dtype=torch.float64)
    a = 0.98 ** 100
    warm, exact, c = stationary_var(lam, 3, a, n_w=50.0)
    torch.testing.assert_close(warm, exact, rtol=2e-4, atol=0)
    n_w, n_full = ema_neff(0.98, 100)
    assert abs(n_full / n_w - (1 + a) / (1 - a)) < 1e-9


def test_theory_matches_simulated_stationary_variance():
    # planted gap λ_i / λ_m ≈ 3 (small angles): the simulated E‖V_⊥ᵀ U‖_F² against Σ Var θ of the linear recursion
    d, k, m, b, n_upd = 48, 4, 6, 0.9, 10
    g = torch.Generator().manual_seed(3)
    V = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64)).Q
    lam = torch.cat([torch.full((k,), 3.0, dtype=torch.float64), torch.ones(d - k, dtype=torch.float64)])
    lam = lam / lam.mean()
    T = (V * lam) @ V.T
    w, Vt = torch.linalg.eigh(T)
    Th = (Vt * w.sqrt()) @ Vt.T
    sim = WarmSketchSim(Th, k, p=0, m=m, b=b, n_upd=n_upd, gen=g, select="top", track_full=False, U0=V[:, :k].clone())
    errs = []
    for t in range(160):
        sim.step()
        if t >= 10:
            # angles in the population basis (raw is noisy, ≈ the diag of T: coordinates match to O(1/sqrt(n)))
            errs.append(((V[:, k:].T @ sim.U) ** 2).sum().item())
    n_w, _ = ema_neff(b, n_upd)
    warm, _, _ = stationary_var(lam.sort(descending=True).values, k, b ** n_upd, n_w * m)
    pred, got = warm.sum().item(), sum(errs) / len(errs)
    assert 0.6 < got / pred < 1.5, (got, pred)
    print(f"theory_vs_sim got {got:.4f} pred {pred:.4f}")


def test_commutator_is_gap_weighted_angle_at_first_order():
    from lora_playground.warm_sketch import commutator, gap_weighted
    d, k = 30, 5
    g = torch.Generator().manual_seed(4)
    V = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64)).Q
    lam = torch.linspace(5, 0.2, d, dtype=torch.float64)
    R = (V * lam) @ V.T
    Th = 1e-4 * torch.randn(d - k, k, generator=g, dtype=torch.float64)
    U = torch.linalg.qr(V[:, :k] + V[:, k:] @ Th).Q
    assert commutator(V[:, [0, 3, 7, 11, 20]], R) < 1e-12               # any eigenvectors: invariant
    torch.testing.assert_close(commutator(U, R), gap_weighted(Th ** 2, lam, k), rtol=1e-3, atol=0)


def _fa_model(d=40, k=4, seed=3):
    g = torch.Generator().manual_seed(seed)
    Psi0 = 0.5 + torch.rand(d, generator=g, dtype=torch.float64)
    Lam0 = torch.randn(d, k, generator=g, dtype=torch.float64) * 1.5
    return Psi0, Lam0, torch.diag(Psi0) + Lam0 @ Lam0.T


def test_fa_form_reproduces_scaled_shifted_model():
    from lora_playground.warm_sketch import fa_form
    Psi0, Lam0, T = _fa_model()
    D, U, K = fa_form(Psi0, Lam0, scale=2.0, shift=0.3)
    ds = D.sqrt()
    Q = ds[:, None] * _rhat(U, K) * ds[None, :]
    torch.testing.assert_close(Q, 2.0 * T + 0.3 * torch.eye(T.shape[0], dtype=T.dtype), rtol=1e-9, atol=1e-9)


def test_refresh_fa_full_probe_recovers_the_fa_model():
    from lora_playground.warm_sketch import refresh_fa
    Psi0, Lam0, T = _fa_model()
    d, k = T.shape[0], Lam0.shape[1]
    s = Psi0.rsqrt()
    X = T * s[:, None] * s[None, :]
    Om = torch.linalg.qr(torch.randn(d, d, generator=torch.Generator().manual_seed(1), dtype=T.dtype)).Q
    Psi, Lam = refresh_fa(X @ Om, Om, Psi0, T.diagonal().clone(), k, floor=1e-3)
    torch.testing.assert_close(Psi, Psi0, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(Lam @ Lam.T, Lam0 @ Lam0.T, rtol=1e-5, atol=1e-5)


def test_noiseless_fa_recursion_reaches_the_fa_fixed_point():
    Psi0, Lam0, T = _fa_model(d=48, k=4)
    w, V = torch.linalg.eigh(T)
    Th = (V * w.sqrt()) @ V.T
    sim = WarmSketchSim(Th, 4, p=4, m=200000, b=0.95, n_upd=40, gen=torch.Generator().manual_seed(2),
                        track_full=False, fa=True, fa_floor=1e-3)
    err0 = ((sim.raw - Psi0).abs() / Psi0).max().item()
    for _ in range(12):
        sim.step()
    err = ((sim.Psi - Psi0).abs() / Psi0).max().item()
    assert err < 0.05 and err < 0.2 * err0, (err0, err)


def test_mm_diag_multiplier_estimates_and_flat_tail_fixed_point():
    from lora_playground.warm_sketch import mm_diag_multiplier, probe_columns
    gen = torch.Generator().manual_seed(3)
    d, k, p = 40, 5, 6000
    A = torch.randn(d, d, generator=gen, dtype=torch.float64)
    X = A @ A.T / d + torch.eye(d, dtype=torch.float64)
    lam, V = torch.linalg.eigh(X)
    U = V[:, -k:]
    G = probe_columns(d, p, gen, "rademacher", torch.float64)
    Om = torch.cat([U, G], 1)
    mu, z, q, h, l = mm_diag_multiplier(X @ Om, Om, k, X.diagonal())
    P = torch.eye(d, dtype=torch.float64) - U @ U.T
    H = P @ X @ P
    torch.testing.assert_close(h, H.diagonal(), rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(q, (H @ H).diagonal(), rtol=0.1, atol=0.0)
    torch.testing.assert_close(l, torch.ones(d, dtype=torch.float64) * 0 + (U * U).sum(1))
    # flat tail (X = I + rank-k inside span U): H = P, the MM multiplier is 1 everywhere
    Xf = torch.eye(d, dtype=torch.float64) + U @ torch.diag(torch.arange(2.0, 2.0 + k, dtype=torch.float64)) @ U.T
    mu_f, z_f, *_ = mm_diag_multiplier(Xf @ Om, Om, k, Xf.diagonal())
    assert abs(z_f - 1) < 0.05
    torch.testing.assert_close(mu_f, torch.ones(d, dtype=torch.float64), rtol=0.05, atol=0.0)

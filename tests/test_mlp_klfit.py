"""CPU tests for scripts/diag/mlp_klfit.py: gradient of the best-scale KL through the constrained Hadamard / Isserlis
parametrization (finite differences on a tiny planted case), the L-BFGS fit recovering a planted member, and the
token-grouping helpers."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "diag"))
mk = pytest.importorskip("mlp_klfit")


def _setup(iss=None, ck=None, slr=0, seed=0, p=4, d=10, r=2):
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(p, d, generator=g, dtype=torch.float64)
    X = torch.randn(p, 3 * p, generator=g, dtype=torch.float64)
    S0 = X @ X.T / (3 * p) + 0.1 * torch.eye(p, dtype=torch.float64)
    Y = torch.randn(d, 3 * d, generator=g, dtype=torch.float64).abs()
    Phi = Y @ Y.T / (3 * d) + 0.05 * torch.eye(d, dtype=torch.float64)
    U0, b0 = mk.moment_init(Phi, r)
    if iss:
        ma = torch.randn(d, generator=g, dtype=torch.float64) * 0.3
        mb = torch.rand(d, generator=g, dtype=torch.float64)
        C0 = 0.05 * torch.randn(d, d, generator=g, dtype=torch.float64)
        iss = (ma, mb, C0)
    return mk.Family(W, S0, U0, b0, slr=slr, iss=iss, ck=ck), g


def _kl(Q, M, ldQ):
    from nlalib.spd import gaussian_kl_best_scale_grad
    return gaussian_kl_best_scale_grad(Q, M, ldQ)


@pytest.mark.parametrize("iss,ck,slr", [(None, None, 0), (None, None, 2), (True, "diag", 0), (True, "2", 0)])
def test_kl_gradient_through_family_matches_finite_differences(iss, ck, slr):
    fam, g = _setup(iss, ck, slr)
    d = fam.b0.numel()
    Z = torch.randn(d, 2 * d, generator=g, dtype=torch.float64)
    T = Z @ Z.T / (2 * d) + 0.1 * torch.eye(d, dtype=torch.float64)
    ldT = torch.linalg.slogdet(T)[1]
    with torch.no_grad():                        # move off the init so every block has a generic gradient
        for p_ in fam.parameters():
            p_.add_(0.05 * torch.randn(p_.shape, generator=g, dtype=p_.dtype))
    fam.zero_grad()
    M = fam()
    k, G = _kl(T, M.detach(), ldT)
    M.backward(G)
    h = 1e-6
    for name, p_ in fam.named_parameters():
        E = torch.randn(p_.shape, generator=g, dtype=p_.dtype)
        an = (p_.grad * E).sum().item()
        with torch.no_grad():
            p_.add_(h * E); kp = _kl(T, fam(), ldT)[0]
            p_.sub_(2 * h * E); km = _kl(T, fam(), ldT)[0]
            p_.add_(h * E)
        fd = (kp - km) / (2 * h)
        assert abs(fd - an) < 1e-5 * max(1.0, abs(fd)), (name, fd, an)


def test_fit_recovers_planted_member():
    fam, g = _setup()
    with torch.no_grad():
        for p_ in fam.parameters():
            p_.add_(0.3 * torch.randn(p_.shape, generator=g, dtype=p_.dtype))
        T = fam() + 1e-6 * torch.eye(fam.b0.numel(), dtype=torch.float64)
        for p_ in fam.parameters():
            p_.zero_()
        fam.Y.copy_(torch.eye(fam.Y.shape[0], dtype=torch.float64))
    ldT = torch.linalg.slogdet(T)[1]
    out, bad = mk.fit_family(fam, T, ldT, (0, 1, 3, 10, 60))
    ks = [out[s][0] for s in (0, 1, 3, 10, 60)]
    assert all(b <= a + 1e-9 for a, b in zip(ks, ks[1:])), ks
    assert ks[-1] < 1e-3 * ks[0], ks


def test_hadamard_family_equals_diag_plus_scaled_copies():
    fam, _ = _setup(r=3)
    with torch.no_grad():
        M = fam()
        K = fam.W.T @ fam.S() @ fam.W
        U = fam.U0
        ref = torch.diag(fam.b0 * K.diagonal()) + sum(U[:, j:j + 1] * K * U[:, j:j + 1].T for j in range(3))
    torch.testing.assert_close(M, ref)


def test_isserlis_diag_c_closed_form():
    """C diagonal: r rᵀ + R⊙Rᵀ − 2mmᵀ = (m+c)(m+c)ᵀ − mmᵀ + Diag(2mc + c²)."""
    fam0, _ = _setup()
    fam, _ = _setup(True, "diag")
    with torch.no_grad():
        extra = fam() - fam0()
        m = fam.ma * fam.mb
        c = fam.sc * fam.c
        ref = (m + c)[:, None] * (m + c)[None, :] - m[:, None] * m[None, :] + torch.diag(2 * m * c + c * c)
    torch.testing.assert_close(extra, ref)


def test_group_ids():
    tgt = torch.tensor([5, 7, -100, 9, 5])
    top = torch.tensor([7, 5] + list(range(100, 161)))
    assert mk.group_ids_target(tgt, top).tolist() == [1, 0, 64, 63, 1]
    Wd = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    sd = torch.tensor([1.0, 2.0])
    delta = torch.tensor([[2.0, 1.0], [-3.0, 0.0], [0.5, -4.0], [0.0, 0.0]])
    assert mk.group_ids_logit(delta, Wd, sd).tolist() == [0, 1, 3, 4]


def test_accumulate_groups_sums_to_pooled():
    g = torch.Generator().manual_seed(1)
    n, d, p, G = 50, 6, 3, 4
    du, phi, dl = (torch.randn(n, k, generator=g) for k in (d, d, p))
    gid = torch.randint(0, G, (n,), generator=g)
    acc = dict(UU=torch.zeros(G, d, d), PP=torch.zeros(G, d, d), SD=torch.zeros(G, p, p), n=[0] * G)
    mk.accumulate_groups(acc, gid, du, phi, dl, G)
    torch.testing.assert_close(acc["UU"].sum(0), du.T @ du, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(acc["SD"].sum(0), dl.T @ dl, rtol=1e-5, atol=1e-5)
    assert sum(acc["n"]) == n


def test_cond_family_gradient_matches_finite_differences():
    f1, g = _setup(seed=1)
    f2, _ = _setup(seed=2)
    W = f1.W
    S0s = [f1.L0 @ f1.L0.T, f2.L0 @ f2.L0.T]
    fam = mk.CondFamily(W, S0s, [f1.U0, f2.U0], [f1.b0, f2.b0])
    d = f1.b0.numel()
    Z = torch.randn(d, 2 * d, generator=g, dtype=torch.float64)
    T = Z @ Z.T / (2 * d) + 0.1 * torch.eye(d, dtype=torch.float64)
    ldT = torch.linalg.slogdet(T)[1]
    with torch.no_grad():
        for p_ in fam.parameters():
            if p_.requires_grad:
                p_.add_(0.05 * torch.randn(p_.shape, generator=g, dtype=p_.dtype))
        ref = sum(f() for f in fam.parts)
    torch.testing.assert_close(fam().detach(), fam.gam.exp()[:, None] * ref * fam.gam.exp()[None, :])
    M = fam()
    k, G = _kl(T, M.detach(), ldT)
    M.backward(G)
    h = 1e-6
    for name, p_ in fam.named_parameters():
        if not p_.requires_grad:
            continue
        E = torch.randn(p_.shape, generator=g, dtype=p_.dtype)
        an = (p_.grad * E).sum().item()
        with torch.no_grad():
            p_.add_(h * E); kp = _kl(T, fam(), ldT)[0]
            p_.sub_(2 * h * E); km = _kl(T, fam(), ldT)[0]
            p_.add_(h * E)
        assert abs((kp - km) / (2 * h) - an) < 1e-5 * max(1.0, abs(an)), name

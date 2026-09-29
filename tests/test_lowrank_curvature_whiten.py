"""LowRankCurvatureWhitenLoRA (kl-lowrank-polar-lora): diag + rank-k metric in O(r d k).

1. The rank-k terms of the r x r Grams equal A Q̂ Aᵀ / Bᵀ P̂ B formed densely.
2. The whitened direction equals msign(X Q̂^-1/2) Q̂^-1/2 with a dense Q̂^-1/2.
3. Before the first refresh the optimizer is kl-diag-polar-lora exactly.
4. After refreshes the factors stay finite and the update differs from the diagonal one.
"""
import torch
from torch import nn

from lora_playground.optim import CurvatureWhitenLoRA, LowRankCurvatureWhitenLoRA as LR

PROD = dict(betas=(0.9, 0.999), delta=1e-4, curvature_beta=0.99, ns_steps=8,
            polar_method="polar_express", cw_picard_iters=1, cw_nesterov=True,
            precond_method="gram_ns", higham_iters=8, kl_coupled=True, soap_v=False,
            diag_metric=True, use_polar=True)


def _metric(d, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    U = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64))[0]
    lam = torch.rand(k, generator=g, dtype=torch.float64) * 4 + 0.1
    D = torch.rand(d, generator=g, dtype=torch.float64) + 0.2
    R = torch.eye(d, dtype=torch.float64) + (U * (lam - 1)) @ U.T
    Qh = D.sqrt().unsqueeze(1) * R * D.sqrt().unsqueeze(0)
    lr = {s: (U.unsqueeze(0), (lam - 1).unsqueeze(0), (lam.rsqrt() - 1).unsqueeze(0)) for s in ("A", "B")}
    return D, Qh, lr


def _isqrt(M):
    w, V = torch.linalg.eigh(M)
    return (V * w.rsqrt()) @ V.T


def _msign(X):
    U, _, Vh = torch.linalg.svd(X, full_matrices=False)
    return U @ Vh


def test_gram_terms_match_dense():
    d, k, r = 12, 3, 4
    D, Qh, lr = _metric(d, k)
    A = torch.randn(1, r, d, dtype=torch.float64)
    B = torch.randn(1, d, r, dtype=torch.float64)
    CA = (A * D) @ A.transpose(-2, -1) + LR._lowrank_gram(lr, "A", A, D.unsqueeze(0))
    CB = B.transpose(-2, -1) @ (D.unsqueeze(-1) * B) + LR._lowrank_gram(lr, "B", B, D.unsqueeze(0))
    torch.testing.assert_close(CA[0], A[0] @ Qh @ A[0].T)
    torch.testing.assert_close(CB[0], B[0].T @ Qh @ B[0])


def test_whitened_direction_matches_dense_msign():
    d, k, r = 12, 3, 4
    D, Qh, lr = _metric(d, k)
    X = torch.randn(1, r, d, dtype=torch.float64)
    Dm = D.rsqrt()
    z = LR._lowrank_isqrt(lr, "A", X * Dm)
    W = LR._lowrank_isqrt(lr, "A", _msign(z[0]).unsqueeze(0)) * Dm
    Qm = _isqrt(Qh)
    torch.testing.assert_close(W[0], _msign(X[0] @ Qm) @ Qm)
    Y = torch.randn(1, d, r, dtype=torch.float64)                 # B side: metric on the left
    zb = LR._lowrank_isqrt(lr, "B", Dm.unsqueeze(-1) * Y)
    Wb = Dm.unsqueeze(-1) * LR._lowrank_isqrt(lr, "B", _msign(zb[0]).unsqueeze(0))
    torch.testing.assert_close(Wb[0], Qm @ _msign(Qm @ Y[0]))


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = Lora(24, 20, 4)
        self.l2 = Lora(20, 24, 4)


def _run(cls, steps, **kw):
    torch.manual_seed(0)
    m = Tiny()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    if cls is LR:                  # these tests read the fp32 layout unless they pick a state
        kw.setdefault("lowrank_state", "fp32")
    opt = cls(m, lr=1e-2, **PROD, **kw)
    for t in range(1, steps + 1):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        opt.step()
    return m, opt


def test_before_first_refresh_is_the_diagonal_step():
    m0, _ = _run(CurvatureWhitenLoRA, 5)
    m1, _ = _run(LR, 5, lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=10 ** 9)
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(p1, p0, rtol=1e-5, atol=1e-6)


def test_after_refresh_finite_and_different():
    m0, _ = _run(CurvatureWhitenLoRA, 12)
    m1, opt = _run(LR, 12, lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4)
    st = opt.pair_state[0]
    assert st["lrU_A"].shape == (24, 3) and st["lrU_B"].shape == (20, 3)
    torch.testing.assert_close(st["lrU_A"].T @ st["lrU_A"], torch.eye(3), rtol=0, atol=1e-4)
    assert (st["lrK_A"] > 0).all()
    assert all(torch.isfinite(p).all() for p in m1.parameters())
    assert any((p0 - p1).abs().max() > 1e-6 for p0, p1 in zip(m0.parameters(), m1.parameters()))


def test_build_optimizer_registers_it():
    from lora_playground.optim import build_optimizer
    torch.manual_seed(0)
    opt = build_optimizer(Tiny(), "kl-lowrank-polar-lora", lr=1e-2, precond_method="gram_ns",
                          cw_picard_iters=1, lowrank_rank=5, lowrank_oversample=3, lowrank_refresh_every=7)
    assert isinstance(opt, LR) and opt.lowrank_rank == 5 and opt.lowrank_refresh_every == 7


def test_live_spectrum_moves_K_between_refreshes():
    _, frozen = _run(LR, 7, lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4)
    _, live = _run(LR, 7, lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4,
                   lowrank_live_spectrum=True)
    kf, kl = frozen.pair_state[0]["lrK_A"], live.pair_state[0]["lrK_A"]
    assert kf.shape == kl.shape and (kl > 0).all()
    assert (kf - kl).abs().max() > 1e-6          # refresh at step 4, then 3 live updates


def test_refresh_survives_an_ill_conditioned_sketch():
    # A sketch whose core Omᵀ Y is indefinite in fp32 at the default shift (rank-1 Y with
    # a large entry) must still refresh: the shift is raised until the Cholesky succeeds.
    _, opt = _run(LR, 3, lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=10 ** 9)
    st = opt.pair_state[0]
    Om = torch.cat([st["lrU_A"], st["lrG_A"]], 1)
    v = torch.randn(Om.shape[0], 1)
    st["lrNy_A"].copy_(1e6 * v @ (v.T @ Om) - 1e-3 * Om)   # PSD-violating by rounding
    opt._lowrank_refresh(force=True)
    assert torch.isfinite(st["lrU_A"]).all() and torch.isfinite(st["lrK_A"]).all()


def test_stagger_refreshes_pairs_in_phases():
    _, opt = _run(LR, 2, lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4, lowrank_stagger=2)
    # refresh period 4, 2 phases: pair 0 at steps 4, 8, ...; pair 1 at steps 2, 6, ...
    assert int(opt.pair_state[0]["lrnref_A"]) == 0 and int(opt.pair_state[1]["lrnref_A"]) == 1
    assert opt._due(0, 4) and not opt._due(0, 2) and opt._due(1, 2) and not opt._due(1, 4)


def test_state_is_not_duplicated():
    _, opt = _run(LR, 5, lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4)
    st = opt.pair_state[0]
    assert "lrOm_A" not in st and st["lrG_A"].shape == (24, 2)
    s = opt._lr_store[((24, 20), "A")]
    assert st["lrU_A"].data_ptr() == s["U"][0].data_ptr()       # pair state is a view, not a copy


def test_legacy_probe_is_used_until_the_next_refresh():
    # A checkpoint written before G was stored separately restores its full probe Om as
    # lrOm_<side>; it must be used (the sketch was accumulated with it) and dropped at the
    # pair's next refresh.
    _, opt = _run(LR, 5, lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4)
    st = opt.pair_state[0]
    legacy = torch.linalg.qr(torch.randn(24, 5))[0]
    X = torch.randn(24, 24)
    st["lrOm_A"] = legacy
    st["lrNy_A"].copy_((X @ X.T / 24 + torch.eye(24)) @ legacy)   # a sketch built with that probe
    torch.testing.assert_close(opt._probe(st, "A", st["lrU_A"], st["lrG_A"]), legacy)
    opt._lowrank_refresh(force=True)
    assert "lrOm_A" not in st


# ── current-sample innovation (lowrank_innovation) ────────────────────────────
def test_inv_sqrt_one_plus_matches_dense():
    g = torch.Generator().manual_seed(3)
    d, r = 10, 3
    Z = torch.randn(1, r, d, generator=g, dtype=torch.float64)
    x = torch.randn(1, 4, d, generator=g, dtype=torch.float64)
    Em = _isqrt(torch.eye(d, dtype=torch.float64) + Z[0].T @ Z[0])
    _, opt = _run(LR, 1, lowrank_rank=0)
    torch.testing.assert_close(opt._inv_sqrt_one_plus(Z, left=False)(x)[0], x[0] @ Em, rtol=1e-3, atol=1e-4)
    Zc = Z.transpose(-2, -1)                                            # d x r, B side
    y = x.transpose(-2, -1)
    torch.testing.assert_close(opt._inv_sqrt_one_plus(Zc, left=True)(y)[0], Em @ y[0], rtol=1e-3, atol=1e-4)


def test_innovated_direction_matches_dense_msign():
    # Q̃ = Q̂ + γ XsᵀXs; the step applies E^-1/2 after the history whitening on both sides
    # of msign, which must equal msign(M Q̃^-1/2) Q̃^-1/2 with a dense Q̃^-1/2.
    d, k, r = 12, 3, 4
    D, Qh, lr = _metric(d, k)
    g = torch.Generator().manual_seed(5)
    Xs = torch.randn(1, r, d, generator=g, dtype=torch.float64)
    M = torch.randn(1, r, d, generator=g, dtype=torch.float64)
    gam = 0.7
    Dm = D.rsqrt()
    _, opt = _run(LR, 1, lowrank_rank=0)
    E = opt._inv_sqrt_one_plus(gam ** 0.5 * LR._lowrank_isqrt(lr, "A", Xs * Dm), left=False)
    z = E(LR._lowrank_isqrt(lr, "A", M * Dm))
    W = LR._lowrank_isqrt(lr, "A", E(_msign(z[0]).unsqueeze(0))) * Dm
    Qm = _isqrt(Qh + gam * Xs[0].T @ Xs[0])
    torch.testing.assert_close(W[0], _msign(M[0] @ Qm) @ Qm, rtol=1e-3, atol=1e-4)


def test_innovation_off_at_rank_zero_is_the_diagonal_step():
    m0, _ = _run(CurvatureWhitenLoRA, 5)
    m1, opt = _run(LR, 5, lowrank_rank=0)
    assert opt._lr_store == {}
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(p1, p0, rtol=1e-5, atol=1e-6)


def test_innovation_changes_the_step_and_stays_finite():
    m0, _ = _run(CurvatureWhitenLoRA, 6)
    for k in (0, 3):
        for mode in ("current", "previous"):
            m1, _ = _run(LR, 6, lowrank_rank=k, lowrank_oversample=2, lowrank_refresh_every=3,
                         lowrank_innovation=mode)
            assert all(torch.isfinite(p).all() for p in m1.parameters()), (k, mode)
            assert any((p0 - p1).abs().max() > 1e-6
                       for p0, p1 in zip(m0.parameters(), m1.parameters())), (k, mode)


def test_innovation_previous_first_step_is_history_only():
    m0, _ = _run(CurvatureWhitenLoRA, 1)
    m1, opt = _run(LR, 1, lowrank_rank=0, lowrank_innovation="previous")
    assert "innX_A" in opt.pair_state[0]
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(p1, p0, rtol=1e-5, atol=1e-6)


def test_innovation_matches_dense_normalized_metric():
    # k = 0: the step's d-side metric is Q̃ = O/μ + δ(1 - 1/μ) I with O = D + γ0 XᵀX, D the
    # relative-damped diagonal, X = C_B^-1/2 g_A / √r, γ0 = (1-β)/(β q_max), μ = λ_max(O).
    # The direction must be msign(M Q̃^-1/2) Q̃^-1/2 and C_A must be A Q̃ Aᵀ.
    _, opt = _run(LR, 1, lowrank_rank=0, lowrank_innovation="current")
    g = torch.Generator().manual_seed(11)
    n, r, di, do = 1, 4, 12, 10
    gA = torch.randn(n, r, di, generator=g); gB = torch.randn(n, do, r, generator=g)
    Aw = torch.randn(n, r, di, generator=g); Bw = torch.randn(n, do, r, generator=g)
    Q = torch.rand(n, di, generator=g) + 0.1; P = torch.rand(n, do, generator=g) + 0.1
    for q_scale in (1.0, 1e-9):                     # 1e-9: history ~0, sample dominates
        Qs, Ps = Q * q_scale, P * q_scale
        Qi = opt._rdinv(Qs); Pi = opt._rdinv(Ps)
        PAh = torch.eye(r).expand(n, r, r) * 0.7; QBh = torch.eye(r).expand(n, r, r) * 1.3
        out = opt._innovation((0,), gA=gA, gB=gB, Aw=Aw, Bw=Bw, PA=None, QB=None, PAh=PAh, QBh=QBh,
                              Q=Qs, P=Ps, Q_isqrt=Qi, P_isqrt=Pi, cb=0.99)
        X = (PAh @ gA / r ** 0.5)[0].double()
        D = Qi[0].double().square().reciprocal()
        O = torch.diag(D) + (0.01 / (0.99 * Qs.amax())).double() * X.T @ X
        mu = torch.linalg.eigvalsh(O).max()
        Qt = O / mu + 1e-4 * (1 - 1 / mu) * torch.eye(di, dtype=torch.float64)
        M = torch.randn(r, di, generator=g).double()
        Qm = _isqrt(Qt)
        W = out["A_out"](_msign(out["A_in"](M.float().unsqueeze(0))[0]).unsqueeze(0))[0]
        ref = _msign(M @ Qm) @ Qm
        torch.testing.assert_close(W.double() / W.norm(), ref / ref.norm(), rtol=0, atol=5e-3)


# ── compact state (int8 U, regenerated G) ─────────────────────────────────────
def test_q8_roundtrip_is_close():
    U = torch.linalg.qr(torch.randn(3, 200, 16))[0]
    q, sc = LR._q8(U)
    assert q.dtype == torch.int8 and q.shape == (3, 256, 16) and sc.shape == (3, 4, 16)
    err = (LR._dq8(q, sc, 200) - U).norm() / U.norm()
    assert err < 1e-2


def test_compact_before_first_refresh_is_the_diagonal_step():
    m0, _ = _run(CurvatureWhitenLoRA, 5)
    m1, opt = _run(LR, 5, lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=10 ** 9,
                   lowrank_state="compact")
    s = opt._lr_store[((24, 20), "A")]
    assert "U" not in s and "G" not in s and s["Uq"].dtype == torch.int8
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(p1, p0, rtol=1e-5, atol=1e-6)


def test_compact_tracks_fp32_after_refreshes():
    m0, o0 = _run(LR, 12, lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4)
    m1, o1 = _run(LR, 12, lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4,
                  lowrank_state="compact")
    assert all(torch.isfinite(p).all() for p in m1.parameters())
    assert int(o1.pair_state[0]["lrnref_A"]) == 3 and int(o1.pair_state[0]["lrgstep_A"]) == 12
    U = o1._U(o1._lr_store[((24, 20), "A")])[0]
    torch.testing.assert_close(U.T @ U, torch.eye(3), rtol=0, atol=3e-2)
    # different probes (CUDA/CPU generator) and int8 U: close to, not equal to, fp32
    rel = max(((p1 - p0).norm() / p0.norm()).item() for p0, p1 in zip(m0.parameters(), m1.parameters()))
    assert rel < 0.2


def test_defaults_are_k_equals_r_refresh_200_compact():
    torch.manual_seed(0)
    opt = LR(Tiny(), lr=1e-2, **PROD)        # Tiny: r = 4 on every pair
    assert opt.lowrank_rank == 4 and opt.lowrank_refresh_every == 200 and opt.lowrank_state == "compact"

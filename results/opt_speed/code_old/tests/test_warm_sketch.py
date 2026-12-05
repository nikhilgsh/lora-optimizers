"""lora_playground.warm_sketch: the refresh map against the optimizer itself, and the recursion's limits.

Checked: `refresh` reproduces LowRankCurvatureWhitenLoRA's forced eigh refresh (R̂ = I + U (K - 1) Uᵀ, basis-free) from
the optimizer's own sketch state, and `reseed` its re-seeded sketch; with a full-rank probe and diag(X) = 1 the
refresh is exact (no fill, top-k of X); the noiseless recursion converges to the population top-k from a random
start; the linearized theory reduces to exact top-k of the full EMA for well-separated pairs, and its stationary
variance matches the simulated recursion on a planted spectrum.
"""
import pytest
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


# ── lowrank_diag_mm: the learned d-side diagonal multiplier (optimizer against `mm_refresh`) ──────────────────────────

def _mm_opt(mm=True, state="fp32", ny="dense", model=None, **kw):
    torch.manual_seed(0)
    m = Tiny() if model is None else model
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    kw = {**dict(lowrank_probe="rademacher", precond="one-sided", lowrank_refresh_every=10 ** 9), **kw}
    if mm:
        kw["lowrank_diag_mm"] = True
    return m, LR(m, lr=1e-2, **PROD, lowrank_rank=6, lowrank_oversample=8, lowrank_state=state, lowrank_ny_store=ny,
                 **kw)


def _mm_grads(m, t):
    g = torch.Generator().manual_seed(1000 + t)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g) * (1 + torch.arange(p.shape[-1]) % 5)


def _mm_run(m, o, t0, t1):
    for t in range(t0, t1 + 1):
        _mm_grads(m, t)
        o.step()


def _mm_force(o):
    o._lr_cache = {}
    o._lowrank_refresh(force=True)


def _mm_members(o):
    for idxs, gkey in o._lr_groups.items():
        for side, dkey in (("A", "Q"), ("B", "P")):
            s = o._lr_store[(gkey, side)]
            for j, i in enumerate(idxs):
                yield idxs, gkey, side, dkey, s, j, i


def _mm_inputs(o):
    pre = {}
    for idxs, gkey, side, dkey, s, j, i in _mm_members(o):
        Om = o._probe(o.pair_state[i], side, o._U(s)[j], o._G(s, idxs, side)[j]).double()
        pre[(gkey, side, j)] = dict(
            Y=o._ny_get(s)[j].double().clone(), Om=Om.clone(), Dw=s["Dw"][j].double().clone(),
            raw=o.pair_state[i][dkey].double().clone(), xd=s["xd"][j].double().clone(),
            mlt=s["mlt"][j].double().clone(), mmA=s["mmA"][j].double().clone(), mmB=s["mmB"][j].double().clone(),
            mmn=int(s["mmn"][j]), ok=int(s["nref"][j]) > 0 and int(s["xdok"][j]) > 0)
    return pre


@pytest.mark.parametrize("state,ny", [("fp32", "dense"), ("compact", "dense"), ("compact", "resid8")])
def test_diag_mm_refresh_matches_mm_refresh(state, ny):
    from lora_playground.warm_sketch import mm_refresh
    m, o = _mm_opt(state=state, ny=ny)
    _mm_run(m, o, 1, 6)
    _mm_force(o)                                    # plain refresh: nref 0 -> 1, the re-seed makes xd exact
    for idxs, gkey, side, dkey, s, j, i in _mm_members(o):
        assert int(s["nref"][j]) == 1 and int(s["xdok"][j]) == 1 and int(s["mmn"][j]) == 0
        assert torch.equal(s["mlt"][j], torch.ones_like(s["mlt"][j]))
        assert o.pair_state[i][f"lrmlt_{side}"].data_ptr() == s["mlt"][j].data_ptr()     # pair_state holds the view
    t = 6
    for rnd in (1, 2):                              # round 1: g = 0 (no MM state yet); round 2: g = gamma
        _mm_run(m, o, t + 1, t + 6)
        t += 6
        pre = _mm_inputs(o)
        _mm_force(o)
        n = 0
        for idxs, gkey, side, dkey, s, j, i in _mm_members(o):
            x = pre[(gkey, side, j)]
            assert x["ok"] and x["mmn"] == rnd - 1
            k = s["K"].shape[-1]
            U, K, Dw_new, mlt_new, mmA, mmB = mm_refresh(x["Y"], x["Om"], x["Dw"], x["raw"], x["xd"], x["mlt"],
                                                         x["mmA"], x["mmB"], k, o.lowrank_diag_mm_gamma, x["mmn"] > 0)
            assert int(s["mmn"][j]) == rnd                                    # the MM branch ran on this member
            assert (s["mlt"][j] - x["mlt"].float()).abs().max() > 1e-3         # ... and moved the multiplier
            torch.testing.assert_close(s["mlt"][j].double(), mlt_new, rtol=2e-3, atol=0)
            torch.testing.assert_close(s["Dw"][j].double(), Dw_new, rtol=2e-3, atol=0)
            torch.testing.assert_close(s["mmA"][j].double(), mmA, rtol=2e-3, atol=0)
            torch.testing.assert_close(s["mmB"][j].double(), mmB, rtol=2e-3, atol=0)
            Uo, Ko = o._U(s)[j].double(), s["K"][j].double()
            torch.testing.assert_close(Ko.sort().values, K.sort().values, rtol=5e-3, atol=0)
            if state == "fp32":                     # compact rounds the stored U to int8
                Ro, R = _rhat(Uo, Ko), _rhat(U, K)
                assert (R - Ro).norm() / (Ro - torch.eye(R.shape[0], dtype=R.dtype)).norm() < 1e-3
                Om_new, Ny = reseed(Uo, Ko, o._G(s, idxs, side)[j].double())
                torch.testing.assert_close(Ny, o._ny_get(s)[j].double(), rtol=1e-5, atol=1e-5)
            # the re-seeded xd is the diagonal of R̂ with the U the step reads
            torch.testing.assert_close(s["xd"][j].double(), _rhat(Uo, Ko).diagonal(), rtol=1e-5, atol=1e-5)
            n += 1
        assert n >= 6


def test_diag_mm_multiplier_is_outside_the_damping_and_read_by_the_step():
    m, o = _mm_opt()
    _mm_run(m, o, 1, 6); _mm_force(o); _mm_run(m, o, 7, 12); _mm_force(o)
    for idxs, gkey, side, dkey, s, j, i in _mm_members(o):
        st = o.pair_state[i]
        x, other = (st["Q"], st["P"]) if side == "A" else (st["P"], st["Q"])
        damped = o._rdinv(x.float(), partner_trace=other.float().sum(-1, keepdim=True)).square().reciprocal()
        D, U, K = o.applied_dside_factors(i, side)
        torch.testing.assert_close(D, damped * s["mlt"][j], rtol=1e-5, atol=0)       # member j's own multiplier
        dense = o.realized_dside_metric(i, side)
        ref = D.double().sqrt()[:, None] * _rhat(U.double(), K.double()) * D.double().sqrt()[None, :]
        torch.testing.assert_close(dense, ref, rtol=1e-4, atol=1e-6)
    # the step reads it: perturbing one store's multiplier changes the next update
    m2, o2 = _mm_opt()
    _mm_run(m2, o2, 1, 6); _mm_force(o2); _mm_run(m2, o2, 7, 12); _mm_force(o2)
    for a, b in zip(m.parameters(), m2.parameters()):
        assert torch.equal(a, b)
    s2 = next(iter(o2._lr_store.values()))
    s2["mlt"].mul_(1.0 + torch.arange(s2["mlt"].shape[1]) % 3)
    _mm_run(m, o, 13, 13); _mm_run(m2, o2, 13, 13)
    assert any(not torch.equal(a, b) for a, b in zip(m.parameters(), m2.parameters()))


def test_diag_mm_xd_is_the_sketched_matrix_diagonal():
    """Track X densely beside the sketch (X <- cb X + (1 - cb) Zwᵀ Zw from the re-seeded R̂): X Om is the stored
    sketch and diag X is xd."""
    m, o = _mm_opt()
    _mm_run(m, o, 1, 6)
    _mm_force(o)
    X = {}
    for idxs, gkey, side, dkey, s, j, i in _mm_members(o):
        X[(gkey, side, j)] = _rhat(o._U(s)[j].double(), s["K"][j].double())
    cb = o.curvature_beta
    for t in range(7, 13):
        _mm_grads(m, t)
        for idxs, gkey, side, dkey, s, j, i in _mm_members(o):
            A, B = o.pairs[i]
            r = A.shape[0]
            Z = (A.grad if side == "A" else B.grad.T).double() / r ** 0.5
            Zw = Z / s["Dw"][j].double().sqrt()
            X[(gkey, side, j)] = cb * X[(gkey, side, j)] + (1 - cb) * Zw.T @ Zw
        o.step()
    n = 0
    for idxs, gkey, side, dkey, s, j, i in _mm_members(o):
        Xj = X[(gkey, side, j)]
        Om = torch.cat([o._U(s)[j], o._G(s, idxs, side)[j]], 1).double()
        torch.testing.assert_close(Xj @ Om, o._ny_get(s)[j].double(), rtol=1e-4, atol=1e-5)   # X is what Ny sketches
        torch.testing.assert_close(s["xd"][j].double(), Xj.diagonal(), rtol=1e-5, atol=1e-6)
        assert (Xj.diagonal() - 1).abs().max() > 1e-2                                          # and it is not just 1
        n += 1
    assert n >= 6


@pytest.mark.parametrize("state,ny", [("fp32", "dense"), ("compact", "resid8")])
def test_diag_mm_off_is_bitwise_default(state, ny):
    from tests.test_lowrank_sketch_stride import _state_tensors
    m0, o0 = _mm_opt(mm=False, state=state, ny=ny)
    m1, o1 = _mm_opt(mm=False, state=state, ny=ny, lowrank_diag_mm=False, lowrank_diag_mm_gamma=0.5)
    for m, o in ((m0, o0), (m1, o1)):
        _mm_run(m, o, 1, 6); _mm_force(o); _mm_run(m, o, 7, 10); _mm_force(o); _mm_run(m, o, 11, 12)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)
    t0, t1 = _state_tensors(o0), _state_tensors(o1)
    assert t0.keys() == t1.keys()
    for key in t0:
        assert torch.equal(t0[key], t1[key]), key
    names = tuple(f"lr{x}_" for x in LR.DMM_STATE)
    assert not any(k.startswith(names) for st in o1.pair_state.values() for k in st)     # no new state registered
    assert not any(x in s for s in o1._lr_store.values() for x in LR.DMM_STATE)


def test_diag_mm_resumes_a_flag_off_checkpoint(tmp_path):
    """The experiment: branch a lowrank_diag_mm run from a plain polon checkpoint. The missing keys keep their fresh
    values (mlt = 1, xdok = 0), the first refresh after the load skips the MM step (xd is exact only after a
    re-seed), the second takes it. A flag-on checkpoint round-trips, and is refused by a flag-off run."""
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper
    kw = dict(state="compact", ny="resid8")

    def save(wrapped, o, name, step):
        ckpt = ckpt_dir_for_step(tmp_path / name, step=step)
        save_checkpoint(ckpt, bare_model=wrapped, optimizer=o, scheduler=None, step=step, total_tokens=1,
                        resume_segment=0, cfg_snapshot={"command": "test"})
        return ckpt

    src_model = _PeftLikeWrapper(Tiny())
    _, src = _mm_opt(mm=False, model=src_model.inner, **kw)
    _mm_run(src_model.inner, src, 1, 6); _mm_force(src); _mm_run(src_model.inner, src, 7, 9)
    ckpt = save(src_model, src, "off", 9)

    dst_model = _PeftLikeWrapper(Tiny())
    _, dst = _mm_opt(mm=True, model=dst_model.inner, **kw)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    for (key, s) in dst._lr_store.items():
        assert bool((s["nref"] == 1).all()) and bool((s["xdok"] == 0).all()) and bool((s["mlt"] == 1).all())
        assert torch.equal(s["Dw"], src._lr_store[key]["Dw"])
    _mm_run(dst_model.inner, dst, 10, 12); _mm_run(src_model.inner, src, 10, 12)
    for a, b in zip(src_model.inner.parameters(), dst_model.inner.parameters()):
        assert torch.equal(a, b)                    # mlt = 1: the resumed steps are the flag-off run's
    _mm_force(dst)                                  # first refresh after the load: no MM step
    for s in dst._lr_store.values():
        assert bool((s["mmn"] == 0).all()) and bool((s["mlt"] == 1).all()) and bool((s["xdok"] == 1).all())
    _mm_run(dst_model.inner, dst, 13, 18)
    _mm_force(dst)                                  # second: the MM step runs
    for s in dst._lr_store.values():
        assert bool((s["mmn"] == 1).all()) and (s["mlt"] - 1).abs().max() > 1e-3
        assert all(bool(torch.isfinite(s[x]).all()) and bool((s[x] > 0).all()) for x in ("mlt", "Dw", "xd"))
    _mm_run(dst_model.inner, dst, 19, 21)
    assert all(bool(torch.isfinite(p).all()) for p in dst_model.inner.parameters())

    ckpt_on = save(dst_model, dst, "on", 21)
    re_model = _PeftLikeWrapper(Tiny())
    _, re = _mm_opt(mm=True, model=re_model.inner, **kw)
    load_checkpoint(ckpt_on, bare_model=re_model, optimizer=re, scheduler=None)
    _equal_state(dst, re)
    _mm_run(dst_model.inner, dst, 22, 24); _mm_force(dst); _mm_run(re_model.inner, re, 22, 24); _mm_force(re)
    _equal_state(dst, re)
    off_model = _PeftLikeWrapper(Tiny())
    _, off = _mm_opt(mm=False, model=off_model.inner, **kw)
    with pytest.raises(ValueError, match="lowrank_diag_mm"):
        load_checkpoint(ckpt_on, bare_model=off_model, optimizer=off, scheduler=None)


def test_diag_mm_compiled_step_tracks_eager():
    """CPU compiled static step, through refreshes: it reads the multiplier the refresh wrote in place (far from 1
    here) and keeps xd."""
    kw = dict(state="compact", ny="resid8", lowrank_refresh_every=3)
    (me, oe), (mc, oc) = _mm_opt(**kw), _mm_opt(**kw)
    oc.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    _mm_run(me, oe, 1, 13); _mm_run(mc, oc, 1, 13)
    for a, b in zip(me.parameters(), mc.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    for key, s in oc._lr_store.items():
        assert bool((s["mmn"] >= 2).all()) and (s["mlt"] - 1).abs().max() > 0.5
        torch.testing.assert_close(s["xd"], oe._lr_store[key]["xd"], rtol=1e-2, atol=1e-3)
        torch.testing.assert_close(s["mlt"], oe._lr_store[key]["mlt"], rtol=5e-2, atol=0)


@pytest.mark.parametrize("kw,match", [
    (dict(lowrank_refresh_core="ns"), "lowrank_refresh_core='eigh'"),
    (dict(precond="product"), "precond='one-sided'"),
    (dict(lowrank_probe="gauss"), "lowrank_probe='rademacher'"),
    (dict(lowrank_floor_ref="lambda_max"), "lowrank_floor_ref='diag_max'"),
    (dict(cw_lowp_gemms="sketch_batched"), "sketch_batched"),
    (dict(lowrank_diag_mm_gamma=1.0), "lowrank_diag_mm_gamma"),
])
def test_diag_mm_refuses_unsupported_configurations(kw, match):
    with pytest.raises(ValueError, match="lowrank_diag_mm requires.*" + match):
        _mm_opt(**kw)


def test_diag_mm_cli_flags_round_trip_and_are_never_dropped():
    from lora_playground.optim import build_optimizer
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    P = make_parser()
    a = P.parse_args([])
    assert a.lowrank_diag_mm is False and a.lowrank_diag_mm_gamma == 0.9
    assert P.parse_args(["--lowrank_diag_mm"]).lowrank_diag_mm is True
    assert P.parse_args(["--lowrank_diag_mm", "--no-lowrank_diag_mm"]).lowrank_diag_mm is False
    a = P.parse_args(["--lowrank_diag_mm", "--lowrank_diag_mm_gamma", "0.5"])
    assert a.lowrank_diag_mm is True and a.lowrank_diag_mm_gamma == 0.5

    def build(**kw):
        torch.manual_seed(0)
        return build_optimizer(Tiny(), optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", lowrank_rank=6, lowrank_oversample=8,
                               lowrank_probe="rademacher", polar_method="polar_express", muon_ns_steps=8, **kw)
    assert build().lowrank_diag_mm is False
    assert build(lowrank_diag_mm=False).lowrank_diag_mm is False
    if {"lowrank_diag_mm", "lowrank_diag_mm_gamma"} <= CONFIG_FIELDS:
        o = build(lowrank_diag_mm=True, lowrank_diag_mm_gamma=0.5)
        assert o.lowrank_diag_mm is True and o.lowrank_diag_mm_gamma == 0.5
    else:       # the builder forwards OptimizerConfig fields only: without them the flag must fail, not vanish
        with pytest.raises(ValueError, match="OptimizerConfig"):
            build(lowrank_diag_mm=True)

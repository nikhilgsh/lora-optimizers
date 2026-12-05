"""lowrank_track_diag (LowRankCurvatureWhitenLoRA, lowrank_track="oi"): the moment-matching D-step after each
update of (U, K, ℓ), at fixed R: D+_j = m+_j / N+_jj with m+ polon's debiased running diagonal including the block and
N+ = ℓ+ (I - U+U+ᵀ) + U+ K+ U+ᵀ, guarded at δ max D+. CPU, tiny tensors; float64 only as reference."""
import pytest
import torch

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_lowrank_refresh_cholqr import PROD, Tiny
from tests.test_track_oi import CB, D, K, R, _feed, _oi, _one, _ref_step, _spiked
from tests.test_dense_ref import _run

DELTA = PROD["delta"]


def _block(t, half):
    g = torch.Generator().manual_seed(1000 + t)
    return (torch.randn(R, D, generator=g) @ half).double() / R ** 0.5       # side A's rows Z = g_A / sqrt(r)


def _ndiag(U, Kd, l):
    return l * (1 - (U ** 2).sum(1)) + (U ** 2 * Kd).sum(1)


def test_one_update_matches_the_running_diagonal_and_the_next_block_is_whitened_by_it():
    """(a) After an update D+_j N+_jj = m+_j on every unguarded j, with m+ = (β q + ρ diag(ZᵀZ)) / (1 - β^t) from
    the pre-block q and the block (float64); the next block is read in D+'s coordinates; calibration is logged."""
    m, o = _one(lowrank_track_diag=True, lowrank_track_log_every=1)
    T, half = _spiked()
    _feed(m, o, half, 1, 64)                                            # polon through its refresh at step 64
    st = o._lr_store[((D, D), "A")]
    assert bool((st["oion"] == 1).all()) and bool((st["oiD"] == 0).all())
    for t in (65, 66):
        q0 = o.pair_state[0]["Q"].double().clone()
        U0, K0, l0, D0, m0 = (st[x][0].double().clone() for x in ("oiU", "oiK", "oil", "oiD", "oim"))
        if t == 65:     # the first tracked block (start "sketch"): polon's debiased damped diagonal; m starts at
            D0 = (q0 + DELTA * q0.max()) / (1 - CB ** (t - 1))      # the pre-block model's own diagonal D0 N0_jj
            m0 = D0 * _ndiag(U0, K0, l0)
        Z = _block(t, half)
        _feed(m, o, half, t, t)
        mp = CB * m0 + (1 - CB) * Z.square().sum(0)                 # raw running diagonal, never debiased
        torch.testing.assert_close(st["oim"][0].double(), mp, rtol=1e-5, atol=0)
        Un, Kn, ln = _ref_step(U0, K0, l0.item(), Z * D0.rsqrt(), CB)
        torch.testing.assert_close(st["oiK"][0].double(), Kn, rtol=2e-5, atol=0)
        assert st["oil"][0].item() == pytest.approx(ln.item(), rel=2e-5)
        Dn = st["oiD"][0].double()
        N = _ndiag(st["oiU"][0].double(), st["oiK"][0].double(), st["oil"][0].double())
        free = Dn > DELTA * Dn.max() * (1 + 1e-6)
        assert bool(free.all())
        torch.testing.assert_close(Dn * N, mp, rtol=1e-5, atol=0)
        cal = (D0 * _ndiag(U0, K0, l0) / mp).mean().item()
        assert o.last_track_oi["calibration"][f"{o._oi_names[0]}.A"] == pytest.approx(cal, rel=1e-5)
    # the step applies D+ itself (raw units, no normalization) with the tracked pair at its level
    o._lr_cache = {}
    Dm, U, Kd = o.applied_dside_factors(0, "A")
    torch.testing.assert_close(Dm, st["oiD"][0], rtol=1e-5, atol=0)
    torch.testing.assert_close(Kd, st["oiK"][0] / st["oil"][0])


def test_the_guard_binds_only_below_delta_max():
    torch.manual_seed(0)
    U = torch.linalg.qr(torch.randn(1, 12, 3, dtype=torch.float64)).Q
    Kd, l = torch.tensor([[5.0, 3.0, 2.0]], dtype=torch.float64), torch.tensor([0.5], dtype=torch.float64)
    mv = torch.rand(1, 12, dtype=torch.float64) + 0.5
    mv[0, 3] = 1e-9
    Dn = LR._oi_dstep(mv, U, Kd, l, 1e-4)
    raw = mv / _ndiag(U[0], Kd[0], l[0])
    torch.testing.assert_close(Dn[0, 3], 1e-4 * raw.max())
    keep = torch.arange(12) != 3
    torch.testing.assert_close(Dn[0, keep], raw[0, keep])


def test_at_an_exact_eigenbasis_the_moment_matched_diagonal_satisfies_theorem_2d():
    """(b) U = top-k eigenvectors of C = D^-1/2 M D^-1/2, K their eigenvalues, ℓ the complement's mean: at the
    fixed point D = diag(M) / N_jj (iterated in float64 with the optimizer's own D-step) (Y C)_jj = 1 for every j.
    Not at a generic D: the first iterate D = diag(M) misses it."""
    g = torch.Generator().manual_seed(4)
    d, k = 32, 4
    X = torch.randn(d, d, generator=g, dtype=torch.float64)
    S = (0.2 + 3 * torch.rand(d, generator=g, dtype=torch.float64)).sqrt()
    V = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64)).Q
    M = S[:, None] * (X @ X.T / d + (V * torch.tensor([40.0, 25.0, 12.0, 6.0], dtype=torch.float64)) @ V.T) * S[None, :]
    m = M.diagonal()

    def model(Dd):
        C = M / (Dd.sqrt()[:, None] * Dd.sqrt()[None, :])
        lam, W = torch.linalg.eigh(C)
        U, Kd = W[:, -k:], lam[-k:]
        return C, U, Kd, lam[:-k].mean()

    def resid(Dd):
        C, U, Kd, l = model(Dd)
        Y = (torch.eye(d, dtype=torch.float64) - U @ U.T) / l + (U / Kd) @ U.T
        return ((Y @ C).diagonal() - 1).abs().max().item()

    Dd = m.clone()
    assert resid(Dd) > 1e-2
    for _ in range(3000):
        C, U, Kd, l = model(Dd)
        Dn = LR._oi_dstep(m[None], U[None], Kd[None], l[None], 0.0)[0]
        if (Dn / Dd - 1).abs().max() < 1e-13:
            break
        Dd = Dn
    C, U, Kd, l = model(Dd)
    torch.testing.assert_close(Dd * _ndiag(U, Kd, l), m, rtol=1e-10, atol=0)
    assert resid(Dd) < 1e-8


def test_an_outlier_block_leaves_finite_positive_state():
    """(c) One block scaled 1e4 mid-tracking (the old exponentiated step overflowed on such a block)."""
    m, o = _one(lowrank_track_diag=True)
    T, half = _spiked()
    _feed(m, o, half, 1, 70)
    _feed(m, o, half * 1e4, 71, 71)
    _feed(m, o, half, 72, 90)
    for side in ("A", "B"):
        st = o._lr_store[((D, D), side)]
        for x in ("oiD", "oiK", "oil"):
            assert bool(torch.isfinite(st[x]).all()) and bool((st[x] > 0).all()), (side, x)
    assert all(bool(torch.isfinite(p).all()) for p in m.parameters())


def test_tracker_with_sketch_stride_above_one_raises():
    """(d)"""
    with pytest.raises(ValueError, match="lowrank_sketch_stride=1"):
        _oi(lowrank_sketch_stride=2)
    with pytest.raises(ValueError, match="lowrank_sketch_stride=1"):
        _oi(lowrank_sketch_stride=2, lowrank_track_diag=True, lowrank_track_start="first")


@pytest.mark.parametrize("start", ["sketch", "first"])
def test_diag_state_checkpoint_round_trip(tmp_path, start):
    """(e) oiD (and the rest of the tracked state) survives save / load mid-tracking; the resumed run is bitwise."""
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper
    kw = dict(state="compact", ny="resid8", lowrank_track_diag=True, lowrank_track_start=start)
    src_model = _PeftLikeWrapper(Tiny())
    _, src = _oi(model=src_model.inner, **kw)
    _run(src_model.inner, src, 1, 75)
    assert all(bool((st["oiD"] > 0).all()) for st in src._lr_store.values())
    ckpt = ckpt_dir_for_step(tmp_path / "oi", step=75)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=75, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    dst_model = _PeftLikeWrapper(Tiny())
    _, dst = _oi(model=dst_model.inner, **kw)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    for key, st in dst._lr_store.items():
        for x in LR.OI_STATE + ("oiD",):
            assert torch.equal(st[x], src._lr_store[key][x]), x
    _run(dst_model.inner, dst, 76, 120); _run(src_model.inner, src, 76, 120)
    assert all(torch.equal(a, b) for a, b in zip(src_model.inner.parameters(), dst_model.inner.parameters()))


def test_bf16_storage_of_u_tracks_the_fp32_run():
    """lowrank_track_u_dtype='bf16': U is stored in bf16 (reads promote to fp32), stays orthonormal to bf16 rounding,
    and its span stays close to the fp32-stored run's over 30 tracked updates; the rest of the state stays fp32."""
    out = {}
    for dt in ("fp32", "bf16"):
        m, o = _one(lowrank_track_diag=True, lowrank_track_u_dtype=dt)
        T, half = _spiked()
        _feed(m, o, half, 1, 94)
        out[dt] = o._lr_store[((D, D), "A")]
    sb, sf = out["bf16"], out["fp32"]
    assert sb["oiU"].dtype == torch.bfloat16 and sf["oiU"].dtype == torch.float32
    assert sb["oiK"].dtype == torch.float32 and sb["oiD"].dtype == torch.float32
    Ub, Uf = sb["oiU"][0].double(), sf["oiU"][0].double()
    k = Ub.shape[1]
    assert (Ub.T @ Ub - torch.eye(k, dtype=torch.float64)).abs().max().item() < 2e-2
    # principal-angle cosines between the two spans
    cos = torch.linalg.svdvals(torch.linalg.qr(Ub).Q.T @ Uf)
    assert cos.min().item() > 0.99
    torch.testing.assert_close(sb["oiK"][0], sf["oiK"][0], rtol=2e-2, atol=0)


def test_u_dtype_requires_the_tracker():
    with pytest.raises(ValueError, match="lowrank_track_u_dtype"):
        _one(track="off", lowrank_track_u_dtype="bf16")


def test_first_start_whitens_by_the_block_and_waits_on_a_zero_side():
    """Start "first" with the D-step: a side whose block is zero (B = 0 at init gives g_A = 0) does not start; the
    first nonzero block is whitened by its own diagonal D0 = diag(ZᵀZ) + δ max with prior N0 = I, m starts at D0,
    and after the update D+ N+_jj = m+ = β D0 + ρ diag(ZᵀZ) (raw, not debiased)."""
    m, o = _one(lowrank_track_diag=True, lowrank_track_start="first")
    T, half = _spiked()
    g = torch.Generator().manual_seed(1001)
    m.l1.lora_A["default"].weight.grad = torch.zeros(R, D)
    Bg = (torch.randn(R, D, generator=g) @ half).T.contiguous()
    m.l1.lora_B["default"].weight.grad = Bg.clone()          # the step may consume the grad buffer
    o.step()
    sa, sb = o._lr_store[((D, D), "A")], o._lr_store[((D, D), "B")]
    assert bool((sa["oion"] == 0).all()) and bool((sa["oiD"] == 0).all())
    assert bool((sb["oion"] == 1).all())
    Z = Bg.T.double() / R ** 0.5
    bd = Z.square().sum(0)
    D0 = bd + DELTA * bd.max()
    mp = CB * D0 + (1 - CB) * bd
    torch.testing.assert_close(sb["oim"][0].double(), mp, rtol=1e-5, atol=0)
    N = _ndiag(sb["oiU"][0].double(), sb["oiK"][0].double(), sb["oil"][0].double())
    Dn = sb["oiD"][0].double()
    free = Dn > DELTA * Dn.max() * (1 + 1e-6)
    torch.testing.assert_close((Dn * N)[free], mp[free], rtol=1e-4, atol=0)

"""lowrank_track="oi" options: lowrank_track_orth "ns1" (one Newton-Schulz step X (3I - XᵀX) / 2) and "gramns" (polar
factor X (XᵀX)^-1/2 by iterated Gram Newton-Schulz) instead of CholeskyQR2, and lowrank_track_u_dtype int8 / int4sr (quantized storage of the tracked U). CPU, tiny tensors;
float64 only as reference."""
import pytest
import torch

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_dense_ref import _run
from tests.test_lowrank_refresh_cholqr import Tiny
from tests.test_track_oi import D, _feed, _oi, _one, _spiked


def _polar_ref(X):
    W, _, Vh = torch.linalg.svd(X.double(), full_matrices=False)
    return W @ Vh


def _min_cos(A, B):
    """Smallest principal-angle cosine between span(A) and span(B) (d x k each)."""
    Qa, Qb = torch.linalg.qr(A.double()).Q, torch.linalg.qr(B.double()).Q
    return torch.linalg.svdvals(Qa.T @ Qb).min().item()


@pytest.mark.parametrize("spread", [0.05, 0.5])
def test_gram_ns_orth_is_the_polar_factor(spread):
    """Near-orthonormal X (the tracker's regime) and a wider spectrum: matches the SVD polar factor U Vᵀ."""
    g = torch.Generator().manual_seed(1)
    U = torch.linalg.qr(torch.randn(3, 200, 12, generator=g, dtype=torch.float64)).Q
    X = (U + spread * torch.randn(3, 200, 12, generator=g, dtype=torch.float64) / 200 ** 0.5).float()
    P = LR._gram_ns_orth(X)
    assert P.dtype == torch.float32
    torch.testing.assert_close(P.double(), _polar_ref(X), rtol=0, atol=2e-6)
    assert (P.mT @ P - torch.eye(12)).abs().max().item() < 1e-5


def test_gram_ns_orth_does_not_depend_on_column_order_and_spans_as_qr():
    g = torch.Generator().manual_seed(2)
    X = torch.linalg.qr(torch.randn(2, 96, 8, generator=g)).Q + 0.1 * torch.randn(2, 96, 8, generator=g) / 96 ** 0.5
    perm = torch.randperm(8, generator=g)
    torch.testing.assert_close(LR._gram_ns_orth(X[:, :, perm]), LR._gram_ns_orth(X)[:, :, perm], rtol=0, atol=2e-6)
    Q = LR._cholqr2(X)
    for j in range(2):
        assert _min_cos(Q[j], LR._gram_ns_orth(X)[j]) > 1 - 1e-6


def test_column_wise_k_is_the_rayleigh_quotient_to_second_order_for_both_orths():
    """K+_i = β K_i + ρ ‖V_i‖² stays attached to column i: |u+_iᵀ Ĉ u+_i / K+_i - 1| = O(ρ²) for QR and for the polar
    factor (Ĉ = β (ℓ P + U K Uᵀ) + ρ Z̃ᵀZ̃), columns in random K order."""
    g = torch.Generator().manual_seed(3)
    d, k, r = 160, 16, 16
    W = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64)).Q
    lam = 1.0 + 40.0 / torch.arange(1, d + 1, dtype=torch.float64)
    C = (W * lam) @ W.T
    U = torch.linalg.qr(W[:, :k] + 0.3 * torch.randn(d, k, generator=g, dtype=torch.float64) / d ** 0.5).Q
    U = U[:, torch.randperm(k, generator=g)]
    Kd = ((C @ U) * U).sum(0)
    ell = (C.trace() - Kd.sum()) / (d - k)
    Zt = torch.randn(r, d, generator=g, dtype=torch.float64) @ ((W * lam.sqrt()) @ W.T) / r ** 0.5
    N = ell * (torch.eye(d, dtype=torch.float64) - U @ U.T) + (U * Kd) @ U.T

    def qr_pos(X):
        Q, R = torch.linalg.qr(X)
        return Q * torch.sign(R.diagonal())

    errs = {"qr": [], "polar": []}
    for rho in (0.02, 0.01, 0.005):
        beta = 1 - rho
        V = Zt @ U
        X = U + (rho / beta) * (Zt.T @ (V / Kd))
        Kn = beta * Kd + rho * V.square().sum(0)
        Ch = beta * N + rho * Zt.T @ Zt
        for nm, f in (("qr", qr_pos), ("polar", _polar_ref)):
            Un = f(X)
            errs[nm].append((((Ch @ Un) * Un).sum(0) / Kn - 1).abs().max().item())
    for nm, e in errs.items():
        assert 3.2 < e[0] / e[1] < 4.8 and 3.2 < e[1] / e[2] < 4.8, (nm, e)


def test_ns1_orth_is_one_newton_schulz_step():
    g = torch.Generator().manual_seed(4)
    X = torch.linalg.qr(torch.randn(2, 80, 6, generator=g)).Q + 0.05 * torch.randn(2, 80, 6, generator=g) / 80 ** 0.5
    Xd = X.double()
    ref = Xd @ (3 * torch.eye(6, dtype=torch.float64) - Xd.mT @ Xd) / 2
    torch.testing.assert_close(LR._ns1_orth(X).double(), ref, rtol=0, atol=1e-6)
    # second order: the Gram of the result is I - (3/4) E² + O(E³), E = XᵀX - I
    E = Xd.mT @ Xd - torch.eye(6, dtype=torch.float64)
    G1 = ref.mT @ ref - torch.eye(6, dtype=torch.float64)
    assert (G1 + 0.75 * E @ E).abs().max().item() < 2 * E.abs().max().item() ** 3 * 6


@pytest.mark.parametrize("orth, tol", [("gramns", 1e-5), ("ns1", 5e-3)])
def test_tracker_stays_orthonormal_and_follows_the_cholqr2_span(orth, tol):
    """200 tracked updates on the spiked stream: ‖UᵀU - I‖ stays small (ns1: a bounded second-order error, not
    exact) and the span matches the CholeskyQR2 run. K is attached column-wise, so a different basis of the span
    moves the K's by O(ρ²) per update: they agree with the CholeskyQR2 run to a few percent, not to rounding."""
    out = {}
    for o_ in ("cholqr2", orth):
        m, o = _one(lowrank_track_diag=True, lowrank_track_orth=o_)
        T, half = _spiked()
        _feed(m, o, half, 1, 264)
        out[o_] = o
        assert o.lowrank_track_orth == o_
    for side in ("A", "B"):
        sg, sc = (out[x]._lr_store[((D, D), side)] for x in (orth, "cholqr2"))
        assert bool((sg["oion"] == 1).all())
        Ug, Uc = sg["oiU"][0], sc["oiU"][0]
        assert (Ug.mT @ Ug - torch.eye(Ug.shape[1])).abs().max().item() < tol
        assert _min_cos(Ug, Uc) > 0.999
        torch.testing.assert_close(sg["oiK"].sort(-1).values, sc["oiK"].sort(-1).values, rtol=5e-2, atol=0)


def test_orth_requires_the_tracker():
    with pytest.raises(ValueError, match="lowrank_track_orth"):
        _one(track="off", lowrank_track_orth="ns1")
    with pytest.raises(ValueError, match="lowrank_track_orth must be"):
        _one(lowrank_track_orth="qr")


@pytest.mark.parametrize("bits", ["int8", "int4sr"])
def test_quantizer_round_trip_and_unbiasedness(bits):
    g = torch.Generator().manual_seed(5)
    U = torch.linalg.qr(torch.randn(2, 100, 6, generator=g)).Q          # d = 100: a partial last 64-row block
    if bits == "int8":
        c, sc = LR._q8(U)
        V = LR._dq8(c, sc, 100)
        step = sc.amax().item()
        assert c.dtype == torch.int8 and tuple(c.shape) == (2, 128, 6)
        assert (V - U).abs().max().item() <= 0.5 * step * 1.0001
    else:
        c, sc = LR._q4sr(U, torch.Generator().manual_seed(0))
        assert c.dtype == torch.int8 and tuple(c.shape) == (2, 64, 6)    # two 4-bit codes per int8
        V = LR._dq4sr(c, sc, 100)
        assert (V - U).abs().max().item() <= sc.amax().item() * 1.0001  # within one step
        # stochastic rounding is unbiased: the mean over draws converges to U
        mean = torch.stack([LR._dq4sr(*LR._q4sr(U, torch.Generator().manual_seed(s)), 100)
                            for s in range(400)]).mean(0)
        assert (mean - U).abs().max().item() < 0.1 * sc.amax().item()
    assert tuple(V.shape) == (2, 100, 6) and V.dtype == torch.float32


def _tracked(dt, t1):
    m, o = _one(lowrank_track_diag=True, lowrank_track_u_dtype=dt)
    T, half = _spiked()
    _feed(m, o, half, 1, t1)
    return o


def test_u_dtype_quality_table():
    """Span of the stored U against the fp32-stored run after 100 tracked updates (steps 65-164) on the spiked toy.
    Printed (pytest -s); only dtype and finiteness are asserted (no quality threshold for int8 / int4sr)."""
    runs = {dt: _tracked(dt, 164) for dt in ("fp32", "bf16", "int8", "int4sr")}
    ref = {side: runs["fp32"]._lr_store[((D, D), side)] for side in ("A", "B")}
    print("\nu_dtype  side  min_cos_vs_fp32  max|UᵀU-I|  K_relerr_vs_fp32  bytes_of_U")
    for dt, o in runs.items():
        for side in ("A", "B"):
            st = o._lr_store[((D, D), side)]
            U = o._oi_U(st)
            assert U.dtype == torch.float32 and bool(torch.isfinite(U).all()) and bool(torch.isfinite(st["oiK"]).all())
            if dt in ("int8", "int4sr"):
                assert st["oiUc"].dtype == torch.int8 and st["oiUs"].dtype == torch.float32 and "oiU" not in st
                nbytes = st["oiUc"].numel() + 4 * st["oiUs"].numel()
            else:
                assert st["oiU"].dtype == (torch.bfloat16 if dt == "bf16" else torch.float32)
                nbytes = st["oiU"].numel() * st["oiU"].element_size()
            Uf = ref[side]["oiU"][0]
            ke = ((st["oiK"][0] - ref[side]["oiK"][0]).abs() / ref[side]["oiK"][0]).max().item()
            orth = (U[0].mT @ U[0] - torch.eye(U.shape[2])).abs().max().item()
            print(f"{dt:7s}  {side:4s}  {_min_cos(U[0], Uf):15.6f}  {orth:10.2e}  {ke:16.2e}  {nbytes:10d}")


def test_int4sr_is_reproducible_run_to_run():
    a, b = _tracked("int4sr", 80), _tracked("int4sr", 80)
    for key, st in a._lr_store.items():
        assert torch.equal(st["oiUc"], b._lr_store[key]["oiUc"]) and torch.equal(st["oiUs"], b._lr_store[key]["oiUs"])


@pytest.mark.parametrize("dt", ["fp32", "bf16", "int8", "int4sr"])
def test_u_dtype_checkpoint_round_trip(tmp_path, dt):
    """The tracked state (codes and scales under int8 / int4sr) survives save / load mid-tracking; the resumed run
    is bitwise the uninterrupted one (int4sr's noise is seeded by (step, store), not by a stream position)."""
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper
    kw = dict(state="compact", ny="resid8", lowrank_track_diag=True, lowrank_track_start="first",
              lowrank_track_u_dtype=dt)
    src_model = _PeftLikeWrapper(Tiny())
    _, src = _oi(model=src_model.inner, **kw)
    _run(src_model.inner, src, 1, 40)
    ckpt = ckpt_dir_for_step(tmp_path / "oi", step=40)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=40, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    dst_model = _PeftLikeWrapper(Tiny())
    _, dst = _oi(model=dst_model.inner, **kw)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    ukeys = ("oiUc", "oiUs") if dt in ("int8", "int4sr") else ("oiU",)
    for key, st in dst._lr_store.items():
        for x in ukeys + LR.OI_STATE[1:] + ("oiD",):
            assert torch.equal(st[x], src._lr_store[key][x]), x
        assert bool(torch.isfinite(dst._oi_U(st)).all())
    _run(dst_model.inner, dst, 41, 70); _run(src_model.inner, src, 41, 70)
    assert all(torch.equal(a, b) for a, b in zip(src_model.inner.parameters(), dst_model.inner.parameters()))


def test_resume_refuses_a_checkpoint_of_the_other_u_storage(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _PeftLikeWrapper
    src_model = _PeftLikeWrapper(Tiny())
    _, src = _oi(model=src_model.inner, lowrank_track_start="first", lowrank_track_u_dtype="fp32")
    _run(src_model.inner, src, 1, 10)
    ckpt = ckpt_dir_for_step(tmp_path / "oi", step=10)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=10, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    dst_model = _PeftLikeWrapper(Tiny())
    _, dst = _oi(model=dst_model.inner, lowrank_track_start="first", lowrank_track_u_dtype="int8")
    with pytest.raises(ValueError, match="lowrank_track_u_dtype it was written with"):
        load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)


def _ns1_errs(orth, scale, t1=564, out=(200, 350)):
    """‖UᵀU - I‖_max after every tracked update (side A), production tracker flags; the blocks at steps `out` carry
    `scale` times the running second moment (a dependent-row outlier)."""
    from tests.test_track_oi import R
    m, o = _one(lowrank_track_diag=True, lowrank_track_floor=True, lowrank_track_start="first",
                lowrank_track_orth=orth)
    _, half = _spiked()
    errs = {}
    for t in range(1, t1 + 1):
        g = torch.Generator().manual_seed(1000 + t)
        a = scale ** 0.5 if t in out else 1.0
        m.l1.lora_A["default"].weight.grad = a * (torch.randn(R, D, generator=g) @ half)
        m.l1.lora_B["default"].weight.grad = a * (torch.randn(R, D, generator=g) @ half).T.contiguous()
        o.step()
        st = o._lr_store[((D, D), "A")]
        if bool((st["oion"] == 1).all()):
            U = st["oiU"][0]
            errs[t] = (U.mT @ U - torch.eye(U.shape[1])).abs().max().item()
    return errs, o


@pytest.mark.parametrize("scale", [1.0, 10.0])
def test_ns1_orthogonality_error_stays_bounded_over_500_updates(scale):
    """ns1's error is a fixed point of the recursion (no growth over 500+ updates) and returns to it after an
    outlier block; cholqr2 stays at rounding. Measured: ns1 steady ~2e-3, 0.20 at a 10x block."""
    e1, o1 = _ns1_errs("ns1", scale)
    e0, o0 = _ns1_errs("cholqr2", scale)
    assert len(e1) >= 500 and max(e0.values()) < 2e-6
    late = [e1[t] for t in e1 if t > 400]
    mid = [e1[t] for t in e1 if 120 < t < 200]
    assert max(late) < 5e-3 and max(late) < 2 * max(mid)                       # bounded, no growth
    if scale > 1:
        assert max(e1[t] for t in (200, 201, 202)) > 1e-2                      # the outlier is felt ...
        assert max(e1[t] for t in range(260, 350)) < 5e-3                      # ... and recovered from
    for side in ("A", "B"):
        assert _min_cos(o1._lr_store[((D, D), side)]["oiU"][0], o0._lr_store[((D, D), side)]["oiU"][0]) > 0.97


def test_ns1_fails_loudly_at_a_100x_block_where_cholqr2_survives():
    _ns1_errs("cholqr2", 100.0, t1=220)
    with pytest.raises(FloatingPointError, match="nonpositive tracked state"):
        _ns1_errs("ns1", 100.0, t1=220)

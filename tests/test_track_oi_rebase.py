"""lowrank_track_rebase: lowrank_track="oi" re-expresses its (U, K, ℓ) in each block's diagonal before the update
(LowRankCurvatureWhitenLoRA; the section above `_oi_init` in lora_playground/optim.py; the replay's `reexpress`,
scripts/diag/online_linear.py:673). CPU, tiny tensors; float64 only as reference."""
import pytest
import torch

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_dense_ref import _members, _run
from tests.test_lowrank_refresh_cholqr import Tiny
from tests.test_lowrank_sketch_stride import _state_tensors
from tests.test_track_oi import CB, D, K, _feed, _oi, _one, _spiked
from tests.test_track_oi_coherent import _block, _nm, _same_params, online_linear


def _state(seed=0, d=40, k=6):
    g = torch.Generator().manual_seed(seed)
    U = torch.linalg.qr(torch.randn(d, k, generator=g, dtype=torch.float64)).Q
    Kd = torch.tensor([50.0, 30.0, 18.0, 11.0, 7.0, 4.0], dtype=torch.float64)[:k]
    return g, U, Kd, 0.8


def test_reexpress_is_the_replays_and_reproduces_the_top_k_member_of_SNS_for_a_small_change():
    o = _one()[1]
    d, k = 40, 6
    g, U, Kd, l = _state()
    N = l * (torch.eye(d, dtype=torch.float64) - U @ U.T) + (U * Kd) @ U.T
    for eps in (0.3, 0.02):
        sc = torch.exp(eps * torch.randn(d, generator=g, dtype=torch.float64))
        Un, Kn, ln = o._oi_reexpress(U.float().unsqueeze(0), Kd.float().unsqueeze(0), torch.tensor([l]),
                                     sc.float().unsqueeze(0))
        ref = dict(U=U.clone(), M=torch.diag(Kd), ell=l)
        online_linear.reexpress(ref, sc)                                    # float64, the same three formulas
        torch.testing.assert_close(Un[0].double(), ref["U"], rtol=0, atol=5e-6)
        torch.testing.assert_close(Kn[0].double(), ref["M"].diagonal(), rtol=2e-5, atol=0)
        assert ln.item() == pytest.approx(ref["ell"], rel=2e-5)
        SNS = sc[:, None] * N * sc[None, :]
        Ud = Un[0].double()
        assert (Ud.T @ Ud - torch.eye(k, dtype=torch.float64)).abs().max() < 1e-5
        torch.testing.assert_close(Kn[0].double(), ((SNS @ Ud) * Ud).sum(0), rtol=2e-5, atol=0)     # exact Rayleigh
        assert (d - k) * ln.item() + Kn.sum().item() == pytest.approx(SNS.diagonal().sum().item(), rel=1e-5)
    # the small change: the top-k member of S N S (dense eigendecomposition), to first order in log s
    lam, W = torch.linalg.eigh(SNS)
    assert ((W[:, -k:].T @ Ud) ** 2).sum().item() / k > 1 - 5e-4
    torch.testing.assert_close(Kn[0].double().sort().values, lam[-k:], rtol=5e-3, atol=0)
    assert ln.item() == pytest.approx(lam[:-k].mean().item(), rel=5e-3)
    # S = I: bitwise unchanged
    Uf, Kf, lf = U.float().unsqueeze(0), Kd.float().unsqueeze(0), torch.tensor([l])
    Un, Kn, ln = o._oi_reexpress(Uf, Kf, lf, torch.ones(1, d))
    assert torch.equal(Un, Uf) and torch.equal(Kn, Kf) and torch.equal(ln, lf)


def test_rebase_update_is_reexpress_then_the_replays_adf_step():
    m, o = _one(lowrank_track_rebase=True, lowrank_track_log_every=1)
    T, half = _spiked()
    _feed(m, o, half, 1, 65)                                    # hand-over at 64; the block of step 65 sets oiW
    st = o._lr_store[((D, D), "A")]
    wh = lambda q, n: ((q + 1e-4 * q.max()) / (1 - CB ** n)).rsqrt()
    assert bool((st["oiW"] > 0).all())
    for t in (66, 67):
        U0, K0, l0, W0 = (st[x][0].double().clone() for x in ("oiU", "oiK", "oil", "oiW"))
        q = o.pair_state[0]["Q"].double().clone()
        _feed(m, o, half, t, t)
        w1 = wh(q, t - 1)
        ref = dict(D=torch.ones(D, dtype=torch.float64), U=U0, M=torch.diag(K0), ell=l0.item(), n=0, step_sq=0.0)
        online_linear.reexpress(ref, w1 / W0)
        online_linear.adf_step(ref, _block(t, half) * w1, CB, "UKld", "jacobi", "orth")
        torch.testing.assert_close(st["oiK"][0].double(), ref["M"].diagonal(), rtol=5e-5, atol=0)
        assert st["oil"][0].item() == pytest.approx(ref["ell"], rel=5e-5)
        torch.testing.assert_close(st["oiU"][0].double(), ref["U"], rtol=0, atol=1e-5)
        torch.testing.assert_close(st["oiW"][0].double(), w1, rtol=1e-5, atol=0)
        ev = o.last_track_oi
        assert ev["rebase_rms_log_s"][_nm(o, "A")] == pytest.approx((w1 / W0).log().square().mean().sqrt().item(), rel=1e-3)
        assert 0 < ev["rebase_rms_log_s_centred"][_nm(o, "A")] <= ev["rebase_rms_log_s"][_nm(o, "A")]


def test_rebase_stationary_stream_converges_and_differs_from_the_plain_tracker():
    T, half = _spiked()
    (m0, o0), (m1, o1) = _one(), _one(lowrank_track_rebase=True)
    _feed(m0, o0, half, 1, 65); _feed(m1, o1, half, 1, 65)
    assert _same_params(m0, m1)                                 # the first tracked block has nothing to re-express
    _feed(m0, o0, half, 66, 700); _feed(m1, o1, half, 66, 700)
    assert not _same_params(m0, m1)
    dg = T.diagonal()
    Dp = dg / dg.max() + 1e-4
    C = (T / dg.max()) / (Dp.sqrt()[:, None] * Dp.sqrt()[None, :])
    lam, V = torch.linalg.eigh(C)
    for side in ("A", "B"):
        st = o1._lr_store[((D, D), side)]
        U = st["oiU"][0].double()
        assert (U.T @ U - torch.eye(K, dtype=torch.float64)).abs().max() < 1e-5
        assert ((V[:, -K:].T @ U) ** 2).sum().item() / K > 0.985
        Kq = ((C @ U) * U).sum(0)
        torch.testing.assert_close(st["oiK"][0].double(), Kq, rtol=0.15, atol=0)
        assert st["oil"][0].item() == pytest.approx(((C.diagonal().sum() - Kq.sum()) / (D - K)).item(), rel=0.05)


def test_rebase_is_deterministic_round_trips_and_its_flag_is_plumbed(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper
    kw = dict(state="compact", ny="resid8", lowrank_sketch_stride=2, lowrank_track_rebase=True)
    (ma, oa), (mb, ob) = _oi(**kw), _oi(**kw)
    _run(ma, oa, 1, 90); _run(mb, ob, 1, 90)
    assert _same_params(ma, mb)
    ta, tb = _state_tensors(oa), _state_tensors(ob)
    assert ta.keys() == tb.keys() and all(torch.equal(ta[x], tb[x]) for x in ta)
    for idxs, gkey, side, dkey, st, j, i in _members(oa):
        assert tuple(st["oiW"].shape) == (len(idxs), st["oiU"].shape[1]) and st["oiW"].dtype == torch.float32
        assert bool((st["oiW"] > 0).all())
        assert oa.pair_state[i][f"lroiW_{side}"].data_ptr() == st["oiW"][j].data_ptr()
    src_model = _PeftLikeWrapper(Tiny())
    _, src = _oi(model=src_model.inner, **kw)
    _run(src_model.inner, src, 1, 75)
    ckpt = ckpt_dir_for_step(tmp_path / "oi", step=75)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=75, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    dst_model = _PeftLikeWrapper(Tiny())
    _, dst = _oi(model=dst_model.inner, **kw)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    for key, st in dst._lr_store.items():
        assert torch.equal(st["oiW"], src._lr_store[key]["oiW"])
    _run(dst_model.inner, dst, 76, 140); _run(src_model.inner, src, 76, 140)
    assert _same_params(src_model.inner, dst_model.inner)
    off_model = _PeftLikeWrapper(Tiny())
    _, off = _oi(model=off_model.inner, **{**kw, "lowrank_track_rebase": False})
    with pytest.raises(ValueError, match="lowrank_track_rebase"):
        load_checkpoint(ckpt, bare_model=off_model, optimizer=off, scheduler=None)
    with pytest.raises(ValueError, match="require lowrank_track='oi'"):
        _oi(lowrank_track="off", lowrank_track_rebase=True)
    with pytest.raises(ValueError, match="not with lowrank_track_diag"):
        _oi(lowrank_track_rebase=True, lowrank_track_diag=True)
    (mc, oc), (md, od) = _oi(**{**kw, "lowrank_track_rebase": False}), _oi(state="compact", ny="resid8",
                                                                             lowrank_sketch_stride=2)
    _run(mc, oc, 1, 90); _run(md, od, 1, 90)
    assert _same_params(mc, md) and not any("oiW" in x for x in _state_tensors(oc))
    P = make_parser()
    assert P.parse_args([]).lowrank_track_rebase is False and P.parse_args(["--lowrank_track_rebase"]).lowrank_track_rebase
    assert P.parse_args(["--no-lowrank_track_rebase"]).lowrank_track_rebase is False
    assert "lowrank_track_rebase" in CONFIG_FIELDS

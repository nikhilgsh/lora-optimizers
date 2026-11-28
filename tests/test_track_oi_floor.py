"""lowrank_track_floor: the constrained family K_i >= ℓ of lowrank_track="oi" (LowRankCurvatureWhitenLoRA; see the
section above `_oi_init` in lora_playground/optim.py). CPU, tiny tensors; float64 only as reference."""
import itertools
import math

import pytest
import torch

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_dense_ref import _members, _run
from tests.test_lowrank_refresh_cholqr import Tiny
from tests.test_track_oi import CB, D, K, _feed, _oi, _one, _spiked
from tests.test_track_oi_coherent import _block, _nm, _same_params, online_linear


def test_clip_is_the_constrained_minimizer_by_enumeration():
    """`_oi_clip` against brute force at d = 40, k = 6 (float64): over every clipped set S, the KKT point (K_i = ℓ on
    S, c_i off S, ℓ = the pooled mean) where feasible, the smallest criterion value; and no random feasible point
    is below it. Φ(K, ℓ) = a / ℓ + Σ c_i / K_i + (d - k) log ℓ + Σ log K_i."""
    d, k = 40, 6
    g = torch.Generator().manual_seed(0)
    phi = lambda Kv, l, c, a: a / l + (c / Kv).sum() + (d - k) * math.log(l) + Kv.log().sum()
    seen = set()
    for trial in range(60):
        c = torch.rand(k, generator=g, dtype=torch.float64) * (3.0 if trial % 2 else 1.5) + 0.02
        l0 = float(torch.rand(1, generator=g, dtype=torch.float64)) * 1.5 + 0.2
        a = (d - k) * l0
        best = None
        for m in range(k + 1):
            for S in itertools.combinations(range(k), m):
                l = (a + c[list(S)].sum().item()) / (d - k + m)
                Kv = c.clone()
                Kv[list(S)] = l
                if bool((Kv >= l - 1e-14).all()):
                    v = phi(Kv, l, c, a).item()
                    if best is None or v < best[0] - 1e-13:
                        best = (v, Kv, l, m)
        Kc, lc, nc = LR._oi_clip(c.float().unsqueeze(0), torch.tensor([l0]), d)
        torch.testing.assert_close(Kc[0].double(), best[1], rtol=2e-6, atol=0)
        assert lc.item() == pytest.approx(best[2], rel=2e-6) and nc.item() == best[3]
        assert bool((Kc[0] >= lc).all())
        assert (d - k) * lc.item() + Kc.sum().item() == pytest.approx(a + c.sum().item(), rel=1e-5)    # trace kept
        for _ in range(50):                                                 # random feasible points
            l = best[2] * math.exp(0.3 * float(torch.randn(1, generator=g)))
            Kv = torch.maximum(best[1] * torch.exp(0.3 * torch.randn(k, generator=g, dtype=torch.float64)),
                               torch.tensor(l, dtype=torch.float64))
            assert phi(Kv, l, c, a).item() >= best[0] - 1e-12
        seen.add(best[3])
    assert {0, 1, 2} <= seen and max(seen) >= 3
    # nothing below the level: the input comes back bitwise
    Kin, lin = torch.tensor([[5.0, 3.0, 1.7]]), torch.tensor([0.7])
    Kc, lc, nc = LR._oi_clip(Kin, lin, d)
    assert torch.equal(Kc, Kin) and torch.equal(lc, lin) and nc.item() == 0


def test_floor_update_is_the_tracker_update_then_the_constrained_minimizer_and_keeps_K_above_the_level():
    T, half = _spiked()
    (m0, o0), (m1, o1) = _one(), _one(lowrank_track_floor=True, lowrank_track_log_every=1)
    _feed(m0, o0, half, 1, 70); _feed(m1, o1, half, 1, 70)
    assert _same_params(m0, m1)                                  # no weight below the level on this stream: bitwise
    assert o1.last_track_oi["n_clipped"][_nm(o1, "A")] == 0.0
    assert o0._lr_store[((D, D), "A")]["oiK"].equal(o1._lr_store[((D, D), "A")]["oiK"])
    st = o1._lr_store[((D, D), "A")]
    with torch.no_grad():                                        # two retained weights far below the level
        st["oiK"][0, -1] = 0.02 * st["oil"][0]
        st["oiK"][0, -2] = 0.05 * st["oil"][0]
    U0, K0, l0 = st["oiU"][0].double().clone(), st["oiK"][0].double().clone(), st["oil"][0].double().clone()
    q = o1.pair_state[0]["Q"].double().clone()
    _feed(m1, o1, half, 71, 71)
    Zt = _block(71, half) * ((q + 1e-4 * q.max()) / (1 - CB ** 70)).rsqrt()
    ref = dict(D=torch.ones(D, dtype=torch.float64), U=U0, M=torch.diag(K0), ell=l0.item(), n=0, step_sq=0.0)
    online_linear.adf_step(ref, Zt, CB, "UKld", "jacobi", "orth")
    c, a = ref["M"].diagonal(), (D - K) * ref["ell"]
    srt = c.sort().values
    mm = next(j for j in range(K + 1) if j == K or srt[j] >= (a + srt[:j].sum()) / (D - K + j))
    lref = (a + srt[:mm].sum()) / (D - K + mm)
    assert mm == 2
    torch.testing.assert_close(st["oiK"][0].double(), torch.maximum(c, lref), rtol=2e-5, atol=0)
    assert st["oil"][0].item() == pytest.approx(lref.item(), rel=2e-5)
    assert o1.last_track_oi["n_clipped"][_nm(o1, "A")] == 2.0
    _feed(m1, o1, half, 72, 200)
    for side in ("A", "B"):
        s = o1._lr_store[((D, D), side)]
        assert bool((s["oiK"] >= s["oil"].unsqueeze(-1)).all())
    assert all(bool(torch.isfinite(p).all()) for p in m1.parameters())


def test_floor_is_deterministic_round_trips_and_its_flag_is_plumbed(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper
    kw = dict(state="compact", ny="resid8", lowrank_sketch_stride=2, lowrank_track_floor=True)
    (ma, oa), (mb, ob) = _oi(**kw), _oi(**kw)
    _run(ma, oa, 1, 90); _run(mb, ob, 1, 90)
    assert _same_params(ma, mb)
    for idxs, gkey, side, dkey, st, j, i in _members(oa):
        assert bool((st["oiK"] >= st["oil"].unsqueeze(-1)).all())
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
    _run(dst_model.inner, dst, 76, 140); _run(src_model.inner, src, 76, 140)
    assert _same_params(src_model.inner, dst_model.inner)
    with pytest.raises(ValueError, match="require lowrank_track='oi'"):
        _oi(lowrank_track="off", lowrank_track_floor=True)
    P = make_parser()
    assert P.parse_args([]).lowrank_track_floor is False and P.parse_args(["--lowrank_track_floor"]).lowrank_track_floor
    assert P.parse_args(["--no-lowrank_track_floor"]).lowrank_track_floor is False
    assert "lowrank_track_floor" in CONFIG_FIELDS

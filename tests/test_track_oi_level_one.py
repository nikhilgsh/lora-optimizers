"""lowrank_track_level_one: lowrank_track="oi" deploys the tracked K at level 1 (polon's level) instead of K / ℓ
(LowRankCurvatureWhitenLoRA._lowrank_group in lora_playground/optim.py); the tracked state is unchanged. CPU, tiny
tensors."""
import pytest
import torch

from tests.test_lowrank_refresh_cholqr import Tiny
from tests.test_track_oi import D, _feed, _oi, _one, _spiked
from tests.test_track_oi_coherent import _same_params


def _deployed(o, side):
    """(stored oiK, stored oil, the lam - 1 that `_lowrank_group` hands the step) for the single group."""
    (idxs,) = list(o._lr_groups)
    o._lr_cache = {}
    st = o._lr_store[((D, D), side)]
    return st["oiK"], st["oil"], o._lowrank_group(idxs)[side][1]


@pytest.mark.parametrize("on", [False, True])
def test_level_one_deploys_the_stored_K_and_off_deploys_K_over_level(on):
    m, o = _one(lowrank_track_level_one=on)
    _, half = _spiked()
    _feed(m, o, half, 1, 70)                    # hand-over at 64: the member is tracking
    for side in ("A", "B"):
        K, l, lam1 = _deployed(o, side)
        assert not torch.allclose(l, torch.ones_like(l))        # ℓ != 1, so the two rules differ
        want = K if on else K / l.unsqueeze(-1)
        torch.testing.assert_close(lam1, want - 1.0, rtol=0, atol=0)


def test_level_one_leaves_the_tracked_state_alone_and_changes_the_step():
    _, half = _spiked()
    (m0, o0), (m1, o1) = _one(), _one(lowrank_track_level_one=True)
    _feed(m0, o0, half, 1, 120); _feed(m1, o1, half, 1, 120)
    assert all(torch.isfinite(p).all() for p in m1.parameters())
    assert not _same_params(m0, m1)
    for key, st in o0._lr_store.items():        # the state is fed by the gradients only, never by the deployed level
        for x in ("oiU", "oiK", "oil"):
            torch.testing.assert_close(o1._lr_store[key][x], st[x], rtol=0, atol=0)


def test_level_one_guards():
    with pytest.raises(ValueError, match="require lowrank_track='oi'"):
        _oi(lowrank_track="off", lowrank_track_level_one=True)
    with pytest.raises(ValueError, match="lowrank_track_level_one .*not with lowrank_track_diag"):
        _oi(lowrank_track_level_one=True, lowrank_track_diag=True)
    with pytest.raises(ValueError, match="lowrank_track_level_one .*not with lowrank_level_fit"):
        _oi(lowrank_track_level_one=True, lowrank_level_fit=True)


@pytest.mark.parametrize("flag,want", [([], False), (["--lowrank_track_level_one"], True),
                                       (["--no-lowrank_track_level_one"], False)])
def test_level_one_flag_reaches_the_optimizer(flag, want):
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import build_optimizer_from_args, make_parser
    assert "lowrank_track_level_one" in CONFIG_FIELDS
    a = make_parser().parse_args(["--optimizer", "kl-lowrank-polar-lora", "--lowrank_track", "oi", "--precond",
                                  "one-sided", "--cw_merged_fro", *flag])
    assert a.lowrank_track_level_one is want
    o, _ = build_optimizer_from_args(a, Tiny(), "kl-lowrank-polar-lora", None, None)
    assert o.lowrank_track_level_one is want and o._oi_level_one is want

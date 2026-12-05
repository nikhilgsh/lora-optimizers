"""lowrank_track_descent (LowRankCurvatureWhitenLoRA, lowrank_track="oi"): per side and rule, the cosine of the d-side
update direction W_t with minus the next update's gradient, logged in track_oi; read-only. CPU, tiny tensors."""
import math

import pytest
import torch

from tests.test_track_oi import _feed, _one, _spiked

RULES = {"cand": dict(lowrank_track_floor=True, lowrank_track_rebase=True),
         "phi": dict(lowrank_track_floor=True, lowrank_track_diag=True)}
BASE = dict(lowrank_track_start="first", lowrank_track_log_every=5)
T1 = 30


def _unit(x):
    x = x.double()
    return x / x.flatten(1).norm(dim=1).clamp_min(1e-300).view(-1, *([1] * (x.dim() - 1)))


def _arm(main, shadow="off", descent=False, watch=None):
    m, o = _one(**BASE, **RULES[main], lowrank_track_shadow=shadow, lowrank_track_descent=descent)
    _, half = _spiked()
    logs, dirs = {}, {}
    for t in range(1, T1 + 1):
        before = [p.detach().clone() for p in m.parameters()]
        _feed(m, o, half, t, t)
        if descent:
            dirs[t] = ({k: v.clone() for k, v in o._oi_dsW.items()},
                       [p.detach() - b for p, b in zip(m.parameters(), before)])
        if t % BASE["lowrank_track_log_every"] == 0:
            logs[t] = o.last_track_oi
    return m, o, logs, dirs


@pytest.mark.parametrize("main,shadow", [("cand", "phi"), ("phi", "cand")])
def test_descent_score_is_read_only_and_the_shadow_direction_is_the_other_rules_step(main, shadow):
    m0, o0, l0, _ = _arm(main, shadow)
    m1, o1, l1, d1 = _arm(main, shadow, descent=True)
    mo, oo, lo, do = _arm(shadow, descent=True)        # the shadow rule as the main rule, same gradients
    # (a) the trajectory, every store tensor and every pre-existing log column bitwise
    assert all(torch.equal(a, b) for a, b in zip(m0.parameters(), m1.parameters()))
    for key, st in o0._lr_store.items():
        for x in st:
            if isinstance(st[x], torch.Tensor):
                assert torch.equal(st[x], o1._lr_store[key][x]), (key, x)
    for t in l0:
        for col, v in l0[t].items():
            assert l1[t][col] == v, (t, col)
    # (b) the stored main W is the applied update (up to the per-pair magnitude), for both factors
    gkey = next(iter(o1._lr_store))[0]
    names = [n for n, _ in m1.named_parameters()]
    iA, iB = names.index(next(n for n in names if "lora_A" in n)), names.index(next(n for n in names if "lora_B" in n))
    for t in range(2, T1 + 1):
        W, delta = d1[t]
        for side, i in (("A", iA), ("B", iB)):
            # delta = p_new - p_old carries the fp32 rounding of p (|p| ~ 0.3, |step| ~ 1e-3): cosine, not entries
            cos = (_unit(W[("", (gkey, side))]) * _unit(delta[i].unsqueeze(0))).sum().item()
            assert cos > 1 - 1e-6, (t, side, cos)
        # (c) the shadow's W is the main W of the run whose main rule it is (fp32 tolerance)
        for side in ("A", "B"):
            torch.testing.assert_close(_unit(W[("sh", (gkey, side))]), _unit(do[t][0][("", (gkey, side))]),
                                       rtol=0, atol=1e-4)
            torch.testing.assert_close(W[("raw", (gkey, side))], do[t][0][("raw", (gkey, side))], rtol=0, atol=0)
    # (d) the logged scores: in [-1, 1], the shadow's equal to the other run's main, raw identical
    for t in l1:
        for n in l1[t]["descent_cos"]:
            for col in ("descent_cos", "shadow_descent_cos", "descent_cos_raw"):
                v = l1[t][col][n]
                assert math.isfinite(v) and -1.0 <= v <= 1.0, (t, col, n, v)
            assert l1[t]["shadow_descent_cos"][n] == pytest.approx(lo[t]["descent_cos"][n], abs=1e-4)
            assert l1[t]["descent_cos_raw"][n] == lo[t]["descent_cos_raw"][n]
            assert l1[t]["descent_cos_n"][n] == (4 if t == 5 else 5)


def test_descent_refusals():
    with pytest.raises(ValueError, match="lowrank_track_log_every > 0"):
        _one(**{**BASE, "lowrank_track_log_every": 0}, **RULES["cand"], lowrank_track_descent=True)
    with pytest.raises(ValueError, match="require lowrank_track='oi'"):
        _one(track="off", lowrank_track_descent=True)
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    assert "lowrank_track_descent" in CONFIG_FIELDS
    P = make_parser()
    assert P.parse_args([]).lowrank_track_descent is False
    assert P.parse_args(["--lowrank_track_descent"]).lowrank_track_descent is True

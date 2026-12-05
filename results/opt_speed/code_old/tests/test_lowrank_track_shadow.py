"""lowrank_track_shadow (LowRankCurvatureWhitenLoRA, lowrank_track="oi"): a second tracker state per side, updated
by the other d-side rule ("cand" = floor + rebase, "phi" = floor + diag) from the same rows Z, committed after the
step and never read by it. CPU, tiny tensors."""
import math

import pytest
import torch

from tests.test_dense_ref import _run
from tests.test_lowrank_refresh_cholqr import Tiny
from tests.test_track_oi import D, _feed, _oi, _one, _spiked

RULES = {"cand": dict(lowrank_track_floor=True, lowrank_track_rebase=True),
         "phi": dict(lowrank_track_floor=True, lowrank_track_diag=True)}
BASE = dict(lowrank_track_start="first", lowrank_track_log_every=5)
T1 = 40


def _arm(main, shadow="off"):
    m, o = _one(**BASE, **RULES[main], lowrank_track_shadow=shadow)
    _, half = _spiked()
    logs = {}
    for t in range(1, T1 + 1):
        _feed(m, o, half, t, t)
        if t % BASE["lowrank_track_log_every"] == 0:
            logs[t] = o.last_track_oi
    return m, o, logs


def _main_keys(st):
    return [x for x in st if x.startswith("oi")]


@pytest.mark.parametrize("main,shadow", [("cand", "phi"), ("phi", "cand")])
def test_shadow_leaves_the_main_trajectory_bitwise_and_equals_a_run_whose_main_rule_it_is(main, shadow):
    m0, o0, l0 = _arm(main)
    m1, o1, l1 = _arm(main, shadow)
    mo, oo, lo = _arm(shadow)                                   # the shadow rule as the main rule, same gradients
    # (1) the main trajectory: parameters, every main store tensor and every main log column bitwise
    assert all(torch.equal(a, b) for a, b in zip(m0.parameters(), m1.parameters()))
    for key, st in o0._lr_store.items():
        s1 = o1._lr_store[key]
        for x in _main_keys(st):
            assert torch.equal(st[x], s1[x]), (key, x)
    for t in l0:
        for col, v in l0[t].items():
            if isinstance(v, dict):
                assert l1[t][col] == v, (t, col)
    # (2) the shadow state is the other run's main state (fp32 tolerance) and its criterion its criterion
    for key, st in oo._lr_store.items():
        s1 = o1._lr_store[key]
        for x in _main_keys(st):
            if x.startswith("oiU"):
                torch.testing.assert_close(s1["sh" + x], st[x], rtol=0, atol=1e-5)
            else:
                torch.testing.assert_close(s1["sh" + x], st[x], rtol=1e-5, atol=1e-6)
    names = [n for n in l1[T1]["heldout_phi_profiled"]]
    assert len(names) == 2
    for t in l1:
        for col in ("heldout_phi_profiled", "heldout_scale", "level", "K_max_over_level", "n_clipped_mean"):
            for n in names:
                a, b = l1[t][f"shadow_{col}"][n], lo[t][col][n]
                assert a == pytest.approx(b, rel=1e-4, abs=1e-6), (t, col, n)
        for n in names:     # (3) both criteria finite at every log step
            assert math.isfinite(l1[t]["heldout_phi_profiled"][n]) and math.isfinite(
                l1[t]["shadow_heldout_phi_profiled"][n])
        assert l1[t]["shadow"] == shadow
    if shadow == "phi":
        for n in names:
            assert l1[T1]["shadow_calibration"][n] == pytest.approx(lo[T1]["calibration"][n], rel=1e-4)
    else:
        for n in names:
            assert l1[T1]["shadow_rebase_rms_log_s"][n] == pytest.approx(lo[T1]["rebase_rms_log_s"][n], rel=1e-4)


def test_shadow_round_trips_a_checkpoint_and_is_refused_where_it_does_not_apply(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper
    kw = dict(state="compact", ny="resid8", lowrank_sketch_stride=1, lowrank_track_start="first", **RULES["cand"], lowrank_track_shadow="phi")
    src_model = _PeftLikeWrapper(Tiny())
    _, src = _oi(model=src_model.inner, **kw)
    _run(src_model.inner, src, 1, 30)
    sh = [x for x in src.pair_state[0] if x.startswith("lrsh")]
    assert {x.rsplit("_", 1)[0] for x in sh} == {"lrshoiU", "lrshoiK", "lrshoil", "lrshoion", "lrshoiD", "lrshoim"}
    assert all(bool((st["shoion"] == 1).all()) and bool((st["shoiD"] > 0).all()) for st in src._lr_store.values())
    ckpt = ckpt_dir_for_step(tmp_path / "sh", step=30)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=30, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    dst_model = _PeftLikeWrapper(Tiny())
    _, dst = _oi(model=dst_model.inner, **kw)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    for key, st in dst._lr_store.items():
        for x in st:
            if x.startswith("shoi"):
                assert torch.equal(st[x], src._lr_store[key][x]), x
    _run(dst_model.inner, dst, 31, 50); _run(src_model.inner, src, 31, 50)
    assert all(torch.equal(a, b) for a, b in zip(src_model.inner.parameters(), dst_model.inner.parameters()))
    for key, st in dst._lr_store.items():
        for x in st:
            if x.startswith("shoi") or x.startswith("oi"):
                assert torch.equal(st[x], src._lr_store[key][x]), x
    off_model = _PeftLikeWrapper(Tiny())
    _, off = _oi(model=off_model.inner, **{**kw, "lowrank_track_shadow": "off"})
    with pytest.raises(ValueError, match="lowrank_track_shadow"):
        load_checkpoint(ckpt, bare_model=off_model, optimizer=off, scheduler=None)
    # refusals
    with pytest.raises(ValueError, match="the main rule itself"):
        _oi(lowrank_track_start="first", **RULES["cand"], lowrank_track_shadow="cand")
    with pytest.raises(ValueError, match="the main rule itself"):
        _oi(lowrank_track_start="first", **RULES["phi"], lowrank_track_shadow="phi")
    with pytest.raises(ValueError, match="require lowrank_track='oi'"):
        _oi(lowrank_track="off", lowrank_track_shadow="phi")
    with pytest.raises(ValueError, match="lowrank_track_start='first'"):
        _oi(**RULES["cand"], lowrank_track_shadow="phi")
    with pytest.raises(ValueError, match="lowrank_track_shadow must be"):
        _oi(lowrank_track_start="first", **RULES["cand"], lowrank_track_shadow="x")
    P = make_parser()
    assert P.parse_args([]).lowrank_track_shadow == "off"
    assert P.parse_args(["--lowrank_track_shadow", "phi"]).lowrank_track_shadow == "phi"
    assert "lowrank_track_shadow" in CONFIG_FIELDS


def test_shadow_off_has_no_shadow_state():
    m, o = _one(**BASE, **RULES["cand"])
    _, half = _spiked()
    _feed(m, o, half, 1, 10)
    assert not any(x.startswith("sh") for st in o._lr_store.values() for x in st)
    assert not any(x.startswith("lrsh") for ps in o.pair_state.values() for x in ps)
    assert "shadow" not in o.last_track_oi
    assert D == o._lr_store[next(iter(o._lr_store))]["oiU"].shape[1]

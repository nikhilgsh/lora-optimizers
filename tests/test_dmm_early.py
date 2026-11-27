"""lowrank_diag_mm at the refresh warmup (scripts/diag/dmm_early_toy.py: the real class, its dense run and polon / MM
shadows, on a synthetic stream of r = k rows per update). The first MM update reads q = diag(H²) of a sample leftover
whose window is ONE sketch update: its within-update square alone gives z = Σq / Σh ~ d / (2r), which the multiplier
absorbs as the level of the complement and keeps. LORA_DMM_FIX=1 removes that term and the raw_prev / raw_now factor.
CPU, small tensors."""
import importlib.util
import os

import pytest
import torch

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_dense_ref import _opt, _run

_spec = importlib.util.spec_from_file_location(
    "dmm_early_toy", os.path.join(os.path.dirname(__file__), "..", "scripts", "diag", "dmm_early_toy.py"))
toy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(toy)

KW = dict(d=256, r=8, p=4, every=40, steps=80, sides=("stationary", "stationary"))      # d / r = 32


@pytest.fixture(scope="module")
def runs():
    return {name: toy.run(name, **KW) for name in ("base", "fix")}


def test_first_mm_update_absorbs_the_one_update_sampling_level(runs):
    out, log = runs["base"]
    first = [x for x in log if x["ran"]][0]
    assert first["step"] == 4                                    # refreshes at 2 (re-seed, no MM), 4, 8, ...
    assert first["z"] > 5                                        # ~ 3/2 + d / (2 r) with the prior's identity
    for side in "AB":
        g4, jm4, jp4, _ = out[4][side]
        assert g4 > 5
        g, jm, jp, _ = out[80][side]
        assert g > 0.7 * g4                                      # kept: the prior's identity anchors the level
        assert jm > jp + 0.1                                     # and it costs step quality against the dense metric


def test_fix_removes_the_level_jump_and_is_not_worse_than_polon(runs):
    out, log = runs["fix"]
    first = [x for x in log if x["ran"]][0]
    assert first["z"] > 5 and first["z_cross"] < 3               # the same sketch; the cross-update part is small
    for side in "AB":
        assert out[4][side][0] < 2
        for t, rec in out.items():
            g, jm, jp, _ = rec[side]
            assert jm < jp + 0.02, (t, side, jm, jp)
        assert out[80][side][1] < runs["base"][0][80][side][1] - 0.1


def test_switch_is_off_by_default_and_validated(monkeypatch):
    monkeypatch.delenv("LORA_DMM_FIX", raising=False)
    _, o = _opt(dense=False, lowrank_diag_mm=True)
    assert o._dmm_fix == "" and not any("qs" in s for s in o._lr_store.values())
    assert not any(k.startswith("lrqs_") for st in o.pair_state.values() for k in st)
    monkeypatch.setenv("LORA_DMM_FIX", "yes")
    with pytest.raises(ValueError, match="LORA_DMM_FIX"):
        _opt(dense=False, lowrank_diag_mm=True)


@pytest.mark.parametrize("state,ny", [("fp32", "dense"), ("compact", "resid8")])
def test_self_term_of_a_real_diag_mm_run(monkeypatch, state, ny):
    """qs is registered state of a lowrank_diag_mm run, is zero right after a re-seed, and after one sketch update
    equals (1 - cb)² (d / p) Σ_c (P Zwᵀ Zw P G)_jc² for that update's rows."""
    monkeypatch.setenv("LORA_DMM_FIX", "1")
    m, o = _opt(dense=False, lowrank_diag_mm=True, state=state, ny=ny, lowrank_refresh_every=4)
    assert all(f"lrqs_{side}" in st for st in o.pair_state.values() for side in "AB")
    _run(m, o, 1, 4)                                             # refresh (re-seed) after step 4
    assert all(float(s["qs"].abs().max()) == 0 for s in o._lr_store.values())
    seen = {}
    orig = o._dmm_self

    def spy(s, idxs, side, Zw, cb):
        seen[id(s)] = (Zw.clone(), cb, o._U(s).clone(), o._G(s, idxs, side).clone())
        return orig(s, idxs, side, Zw, cb)

    o._dmm_self = spy
    _run(m, o, 5, 5)
    for s in o._lr_store.values():
        Zw, cb, U, G = (x.double() if isinstance(x, torch.Tensor) else x for x in seen[id(s)])
        d, p = G.shape[1], G.shape[2]
        P = torch.eye(d, dtype=torch.float64) - U @ U.transpose(-2, -1)
        HG = P @ Zw.transpose(-2, -1) @ Zw @ P @ G
        ref = (1 - cb) ** 2 * (d / p) * HG.square().sum(-1)
        torch.testing.assert_close(s["qs"].double(), ref, rtol=2e-3, atol=1e-6 * float(ref.max()))
        assert float(s["qs"].max()) > 0
    assert isinstance(o, LR) and all(int(s["mmn"].min()) == 0 for s in o._lr_store.values())

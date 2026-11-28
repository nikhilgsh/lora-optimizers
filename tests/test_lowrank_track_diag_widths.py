"""lowrank_track_diag_widths / _except (LowRankCurvatureWhitenLoRA, lowrank_track="oi", DIAGNOSTIC ONLY): the phi
rule (diag D-step, no rebase) on the stores of the listed side widths (resp. all but those), the cand rule (polon's
diagonal with rebase) on every other store. Tiny has side widths 64 and 48, each on two stores in two shape groups.
CPU, tiny tensors."""
import pytest
import torch

from tests.test_dense_ref import _run
from tests.test_track_oi import _oi

BASE = dict(lowrank_track_start="first", lowrank_track_floor=True, lowrank_track_log_every=5, lowrank_sketch_stride=1)
PHI = dict(lowrank_track_diag=True)
CAND = dict(lowrank_track_rebase=True)
T = 20


def _arm(steps=T, **kw):
    m, o = _oi(**BASE, **kw)
    _run(m, o, 1, steps)
    return m, o


def _width(key, o):
    return o._lr_store[key]["Dw"].shape[1]


def _bitwise(a, b):
    (ma, oa), (mb, ob) = a, b
    assert all(torch.equal(x, y) for x, y in zip(ma.parameters(), mb.parameters()))
    assert oa._lr_store.keys() == ob._lr_store.keys()
    for key, st in oa._lr_store.items():
        sb = ob._lr_store[key]
        oi = sorted(x for x in st if x.startswith("oi"))
        assert oi == sorted(x for x in sb if x.startswith("oi")), key
        for x in oi:
            assert torch.equal(st[x], sb[x]), (key, x)
    for i, ps in oa.pair_state.items():
        assert sorted(x for x in ps if x.startswith("lroi")) == sorted(x for x in ob.pair_state[i]
                                                                      if x.startswith("lroi"))


@pytest.mark.parametrize("kw", [dict(lowrank_track_diag_widths="64,48"), dict(lowrank_track_diag_widths_except="7")])
def test_every_width_phi_is_the_pure_phi_run_bitwise(kw):
    _bitwise(_arm(**PHI, **kw), _arm(**PHI))


@pytest.mark.parametrize("kw", [dict(lowrank_track_diag_widths="7"), dict(lowrank_track_diag_widths_except="48,64")])
def test_no_width_phi_is_the_pure_cand_run_bitwise(kw):
    _bitwise(_arm(**PHI, **kw), _arm(**CAND))


@pytest.mark.parametrize("kw,phi_w", [(dict(lowrank_track_diag_widths="64"), 64),
                                      (dict(lowrank_track_diag_widths_except="64"), 48)])
def test_one_width_selects_the_rule_per_store_and_matches_each_pure_run_while_uncoupled(kw, phi_w):
    """The sides of a pair couple through cw_merged_fro's per-pair magnitude, and a pair has one side of each width,
    so after the first step at which the two rules' applied metrics differ the trajectories part. Steps 1-2 are
    uncoupled: no tracked metric is applied at step 1 (phi's oiD is set at its commit, cand's tracker waits for a
    pre-block diagonal), so the step-2 rows are the same in all three runs and every store's state after step 2 is
    its rule's pure state, bitwise."""
    mix, phi, cand = _arm(2, **PHI, **kw)[1], _arm(2, **PHI)[1], _arm(2, **CAND)[1]
    n_phi = 0
    for key, st in mix._lr_store.items():
        is_phi = _width(key, mix) == phi_w
        n_phi += is_phi
        ref = (phi if is_phi else cand)._lr_store[key]
        oi = sorted(x for x in st if x.startswith("oi"))
        assert oi == sorted(x for x in ref if x.startswith("oi")), key
        assert ("oiD" in st) == is_phi and ("oiW" in st) == (not is_phi), key
        assert mix._oi_diag_at(next(ix for ix, g in mix._lr_groups.items() if g == key[0]), key[1]) == is_phi
        for x in oi:
            assert torch.equal(st[x], ref[x]), (key, x)
        assert bool((st["oion"] == 1).all()), key       # both rules have started by step 2
    assert n_phi == 2 and len(mix._lr_store) == 4
    # past the coupling the run still selects per store: the phi stores' applied D is the tracker's own
    m, o = _arm(**PHI, **kw)
    for idxs, gkey in o._lr_groups.items():
        for side, dkey in (("A", "Q"), ("B", "P")):
            st = o._lr_store[(gkey, side)]
            q = torch.stack([o.pair_state[i][dkey].float() for i in idxs])
            got = o._rdinv_side(list(idxs), side, q)
            if _width((gkey, side), o) == phi_w:
                assert torch.equal(got, st["oiD"].clamp_min(1e-30).rsqrt())
                assert bool((st["oiD"] > 0).all())
            else:
                assert torch.equal(got, o._rdinv(q))
                assert bool((st["oiW"] > 0).all())
    rec = o.last_track_oi
    assert rec["diag_widths"] == kw.get("lowrank_track_diag_widths", "")
    assert rec["diag_widths_except"] == kw.get("lowrank_track_diag_widths_except", "")
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_refusals_and_cli_round_trip():
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    with pytest.raises(ValueError, match="requires lowrank_track_diag"):
        _oi(**BASE, **CAND, lowrank_track_diag_widths="64")
    with pytest.raises(ValueError, match="exclusive"):
        _oi(**BASE, **PHI, lowrank_track_diag_widths="64", lowrank_track_diag_widths_except="48")
    with pytest.raises(ValueError, match="shadow"):
        _oi(**BASE, **PHI, lowrank_track_diag_widths="64", lowrank_track_shadow="cand")
    with pytest.raises(ValueError, match="comma list of ints"):
        _oi(**BASE, **PHI, lowrank_track_diag_widths="a,b")
    with pytest.raises(ValueError, match="require lowrank_track='oi'"):
        _oi(lowrank_track="off", lowrank_track_diag_widths="64")
    P = make_parser()
    a = P.parse_args([])
    assert a.lowrank_track_diag_widths == "" and a.lowrank_track_diag_widths_except == ""
    a = P.parse_args(["--lowrank_track_diag_widths", "8192", "--lowrank_track_diag_widths_except", "2048"])
    assert a.lowrank_track_diag_widths == "8192" and a.lowrank_track_diag_widths_except == "2048"
    assert {"lowrank_track_diag_widths", "lowrank_track_diag_widths_except"} <= CONFIG_FIELDS


def test_build_optimizer_forwards_the_widths():
    from lora_playground.optim import build_optimizer
    import inspect
    sig = inspect.signature(build_optimizer).parameters
    assert sig["lowrank_track_diag_widths"].default == "" and sig["lowrank_track_diag_widths_except"].default == ""

"""lowrank_track_diag_modules / _except (LowRankCurvatureWhitenLoRA, lowrank_track="oi", DIAGNOSTIC ONLY): the phi
rule (diag D-step, no rebase) on both sides of every pair of the listed modules (resp. all others), the cand rule
(polon's diagonal with rebase) on both sides of the rest. Tiny has modules l1 (64 -> 48), l2 (48 -> 64), l3
(64 -> 48): l1 and l3 share a shape, so listing one of them splits that shape group by rule. CPU, tiny tensors."""
import pytest
import torch

from tests.test_lowrank_track_diag_widths import BASE, CAND, PHI, _arm, _bitwise
from tests.test_track_oi import _oi

def _group_of(o, i):
    return next((ix, g) for ix, g in o._lr_groups.items() if i in ix)


def _member_state(o, i, side):
    """Pair i's slice of every oi* tensor of its store on that side."""
    idxs, gkey = _group_of(o, i)
    st, j = o._lr_store[(gkey, side)], list(idxs).index(i)
    return {x: st[x][j] for x in st if x.startswith("oi")}


@pytest.mark.parametrize("kw", [dict(lowrank_track_diag_modules="l1,l2,l3"),
                                dict(lowrank_track_diag_modules_except="q_proj")])
def test_every_module_phi_is_the_pure_phi_run_bitwise(kw):
    _bitwise(_arm(**PHI, **kw), _arm(**PHI))


@pytest.mark.parametrize("kw", [dict(lowrank_track_diag_modules="q_proj"),
                                dict(lowrank_track_diag_modules_except="l3,l1,l2")])
def test_no_module_phi_is_the_pure_cand_run_bitwise(kw):
    _bitwise(_arm(**PHI, **kw), _arm(**CAND))


@pytest.mark.parametrize("kw,phi", [(dict(lowrank_track_diag_modules="l1"), {0}),
                                    (dict(lowrank_track_diag_modules_except="l1"), {1, 2}),
                                    (dict(lowrank_track_diag_modules="l3,l2"), {1, 2})])
def test_same_shape_modules_follow_their_own_rule_per_member(kw, phi):
    """l1 and l3 are both 64 -> 48. Steps 1-2 are uncoupled (no tracked metric is applied at step 1, see the widths
    test), so after step 2 every member's state on BOTH sides is its rule's pure-run member state, bitwise, though the
    split group stacks fewer members than the pure run's."""
    mix, pphi, pcand = _arm(2, **PHI, **kw)[1], _arm(2, **PHI)[1], _arm(2, **CAND)[1]
    # no stacked group mixes rules, and the 64 -> 48 shape is split in two groups
    assert len(mix._lr_groups) == 3 and len(mix._lr_store) == 6
    for idxs, gkey in mix._lr_groups.items():
        rules = {i in phi for i in idxs}
        assert len(rules) == 1, (idxs, gkey)
        for side in ("A", "B"):
            assert mix._oi_diag_at(idxs, side) == (idxs[0] in phi)
    for i in range(3):
        ref = pphi if i in phi else pcand
        for side in ("A", "B"):     # both sides of a pair on one rule
            got, want = _member_state(mix, i, side), _member_state(ref, i, side)
            assert sorted(got) == sorted(want), (i, side)
            assert ("oiD" in got) == (i in phi) and ("oiW" in got) == (i not in phi), (i, side)
            for x in got:
                assert torch.equal(got[x], want[x]), (i, side, x)
            assert bool((got["oion"] == 1).all()), (i, side)
            for x in got:           # pair_state views alias the (split) stores
                assert mix.pair_state[i][f"lr{x}_{side}"].data_ptr() == got[x].data_ptr()
    # past the coupling: phi members apply the tracker's D, cand members polon's, per member
    m, o = _arm(**PHI, **kw)
    for idxs, gkey in o._lr_groups.items():
        for side, dkey in (("A", "Q"), ("B", "P")):
            st = o._lr_store[(gkey, side)]
            q = torch.stack([o.pair_state[i][dkey].float() for i in idxs])
            got = o._rdinv_side(list(idxs), side, q)
            if idxs[0] in phi:
                assert torch.equal(got, st["oiD"].clamp_min(1e-30).rsqrt())
                assert bool((st["oiD"] > 0).all())
            else:
                assert torch.equal(got, o._rdinv(q))
                assert bool((st["oiW"] > 0).all())
    rec = o.last_track_oi
    assert rec["diag_modules"] == kw.get("lowrank_track_diag_modules", "")
    assert rec["diag_modules_except"] == kw.get("lowrank_track_diag_modules_except", "")
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_cand_u_dtype_gives_each_rule_its_reference_storage():
    """Main rule bf16 U (the phi reference), cand stores fp32 U (the cand reference): after step 2 every member's
    state is that of the pure run with its rule AND its U dtype, bitwise."""
    kw = dict(lowrank_track_diag_modules="l1", lowrank_track_u_dtype="bf16", lowrank_track_cand_u_dtype="fp32")
    mix = _arm(2, **PHI, **kw)[1]
    pphi = _arm(2, **PHI, lowrank_track_u_dtype="bf16")[1]
    pcand = _arm(2, **CAND)[1]
    for i in range(3):
        ref = pphi if i == 0 else pcand
        for side in ("A", "B"):
            got, want = _member_state(mix, i, side), _member_state(ref, i, side)
            assert got["oiU"].dtype == (torch.bfloat16 if i == 0 else torch.float32)
            for x in got:
                assert got[x].dtype == want[x].dtype and torch.equal(got[x], want[x]), (i, side, x)
    # without the override the cand stores take the main rule's dtype
    o = _arm(1, **PHI, lowrank_track_diag_modules="l1", lowrank_track_u_dtype="bf16")[1]
    assert all(st["oiU"].dtype == torch.bfloat16 for st in o._lr_store.values())
    # and it works with the width selection too
    o = _arm(1, **PHI, lowrank_track_diag_widths="64", lowrank_track_u_dtype="bf16",
             lowrank_track_cand_u_dtype="fp32")[1]
    for key, st in o._lr_store.items():
        assert st["oiU"].dtype == (torch.bfloat16 if st["Dw"].shape[1] == 64 else torch.float32), key


def test_refusals_and_cli_round_trip():
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    with pytest.raises(ValueError, match="requires lowrank_track_diag"):
        _oi(**BASE, **CAND, lowrank_track_diag_modules="l1")
    with pytest.raises(ValueError, match="exclusive"):
        _oi(**BASE, **PHI, lowrank_track_diag_modules="l1", lowrank_track_diag_modules_except="l2")
    with pytest.raises(ValueError, match="exclusive"):
        _oi(**BASE, **PHI, lowrank_track_diag_modules="l1", lowrank_track_diag_widths="64")
    with pytest.raises(ValueError, match="shadow"):
        _oi(**BASE, **PHI, lowrank_track_diag_modules="l1", lowrank_track_shadow="cand")
    with pytest.raises(ValueError, match="module names"):
        _oi(**BASE, **PHI, lowrank_track_diag_modules=" , ")
    with pytest.raises(ValueError, match="require lowrank_track='oi'"):
        _oi(lowrank_track="off", lowrank_track_diag_modules="l1")
    with pytest.raises(ValueError, match="require lowrank_track='oi'"):
        _oi(lowrank_track="off", lowrank_track_cand_u_dtype="fp32")
    with pytest.raises(ValueError, match="cand_u_dtype requires"):
        _oi(**BASE, **PHI, lowrank_track_cand_u_dtype="fp32")
    with pytest.raises(ValueError, match="cand_u_dtype must be"):
        _oi(**BASE, **PHI, lowrank_track_diag_modules="l1", lowrank_track_cand_u_dtype="int8")
    with pytest.raises(ValueError, match="cand_u_dtype requires lowrank_track_u_dtype"):
        _oi(**BASE, **PHI, lowrank_track_diag_modules="l1", lowrank_track_u_dtype="int8",
            lowrank_track_cand_u_dtype="fp32")
    P = make_parser()
    a = P.parse_args([])
    assert (a.lowrank_track_diag_modules, a.lowrank_track_diag_modules_except, a.lowrank_track_cand_u_dtype) == \
        ("", "", "")
    a = P.parse_args(["--lowrank_track_diag_modules", "q_proj,k_proj", "--lowrank_track_diag_modules_except",
                      "down_proj", "--lowrank_track_cand_u_dtype", "fp32"])
    assert a.lowrank_track_diag_modules == "q_proj,k_proj" and a.lowrank_track_diag_modules_except == "down_proj"
    assert a.lowrank_track_cand_u_dtype == "fp32"
    assert {"lowrank_track_diag_modules", "lowrank_track_diag_modules_except",
            "lowrank_track_cand_u_dtype"} <= CONFIG_FIELDS


def test_build_optimizer_forwards_the_modules():
    import inspect
    from lora_playground.optim import build_optimizer
    sig = inspect.signature(build_optimizer).parameters
    for k in ("lowrank_track_diag_modules", "lowrank_track_diag_modules_except", "lowrank_track_cand_u_dtype"):
        assert sig[k].default == ""

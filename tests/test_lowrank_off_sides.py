"""lowrank_off_sides: identity rank-k correction on named module sides (LowRankCurvatureWhitenLoRA ablation, CPU).

Checked: "" is bitwise the default step; after refreshes the named sides' K is 1 (and Kc = Kh = I for the ns core), so
their realized d-side metric is the diagonal D, while the other members of the same shape group keep a non-trivial K;
bad tokens and unmatched modules raise.
"""
import pytest
import torch

from lora_playground.optim import build_optimizer
from lora_playground.utils import collect_lora_pairs_named
from tests.test_head_block_base import RECIPE, _model, _run


def test_empty_is_bitwise_default():
    m0, _ = _run(9)
    m1, _ = _run(9, lowrank_off_sides="")
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)


@pytest.mark.parametrize("state,core", [("fp32", "eigh"), ("compact", "eigh"), ("compact", "ns")])
def test_named_sides_are_diagonal(state, core):
    m, o = _run(10, lowrank_off_sides="q_proj.B,k_proj.B", lowrank_state=state, lowrank_refresh_core=core)
    names = [n for _, _, n in collect_lora_pairs_named(m)]
    off_seen = on_seen = 0
    for i, n in enumerate(names):
        M = o.realized_dside_metric(i, "B").float()
        offdiag = (M - torch.diag(M.diagonal())).abs().max().item()
        if "q_proj" in n or "k_proj" in n:
            assert offdiag < 1e-6 * M.diagonal().abs().max().item(), (n, offdiag)
            off_seen += 1
        elif "o_proj" in n or "v_proj" in n:      # same shape groups as q / k: correction still active
            assert offdiag > 1e-4 * M.diagonal().abs().max().item(), (n, offdiag)
            on_seen += 1
    assert off_seen == 4 and on_seen == 4


def test_changes_the_step():
    m0, _ = _run(10)
    m1, _ = _run(10, lowrank_off_sides="q_proj.B")
    assert any(not torch.equal(a, b) for a, b in zip(m0.parameters(), m1.parameters()))


@pytest.mark.parametrize("bad", ["q_proj", "q_proj.C", "gate_proj.B"])
def test_bad_tokens_raise(bad):
    with pytest.raises(ValueError, match="lowrank_off_sides"):
        build_optimizer(_model(), **RECIPE, lowrank_off_sides=bad)


@pytest.mark.parametrize("core", ["eigh", "ns"])
def test_fold_apply_matches_unfolded(core):
    kw = dict(lowrank_off_sides="q_proj.B,k_proj.B", lowrank_state="compact", lowrank_refresh_core=core)
    m0, _ = _run(10, **kw)
    m1, _ = _run(10, cw_fold_apply=True, **kw)
    for a, b in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)

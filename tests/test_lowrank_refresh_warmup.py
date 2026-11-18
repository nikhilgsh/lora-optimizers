"""lowrank_refresh_warmup: refresh schedule and an end-to-end CPU step on a tiny LoRA pair."""
import pytest
import torch

from lora_playground.optim import build_optimizer


class _Stub:
    from lora_playground.optim import LowRankCurvatureWhitenLoRA as _C
    _due = _C._due

    def __init__(self, K, S, warm):
        self.lowrank_refresh_every, self.lowrank_stagger, self.lowrank_refresh_warmup = K, S, warm


@pytest.mark.parametrize("warm,expected", [(False, [200, 400]), (True, [1, 2, 4, 8, 16, 32, 64, 128, 200, 400])])
def test_due_schedule(warm, expected):
    st = _Stub(200, 1, warm)
    assert [s for s in range(1, 401) if st._due(0, s)] == expected


def test_stagger_unchanged_after_warmup():
    on, off = _Stub(200, 4, True), _Stub(200, 4, False)
    for i in range(4):
        assert [s for s in range(200, 801) if on._due(i, s)] == [s for s in range(200, 801) if off._due(i, s)]


def _params_after(steps, warm):
    from tests.test_center_stats import _model, _noise
    m = _model()
    opt = build_optimizer(m, optimizer_type="kl-lowrank-polar-lora", lr=1e-2, precond_method="gram_ns",
                          cw_picard_iters=1, lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=16,
                          lowrank_state="fp32", lowrank_refresh_warmup=warm)
    assert opt.lowrank_refresh_warmup is warm          # flag reaches the class through build_optimizer
    out = []
    for t in range(1, steps + 1):
        for k, p in enumerate(m.parameters()):
            p.grad = _noise(t, k, p)
        opt.step()
        out.append([p.detach().clone() for p in m.parameters()])
    return out


def test_end_to_end_warmup_changes_updates_only_after_first_refresh():
    on, off = _params_after(4, True), _params_after(4, False)
    assert all(torch.equal(a, b) for a, b in zip(on[0], off[0]))          # refresh lands after step 1's update
    assert any(not torch.allclose(a, b) for a, b in zip(on[3], off[3]))   # rank-k part active from step 2 on

"""The normal step's launch-count rewrites of CurvatureWhitenLoRA / LowRankCurvatureWhitenLoRA leave
the update unchanged (CPU, fp32, tiny model with several shape groups, refreshes inside the run):

1. sigma_max skip: under the merged Frobenius rule the four sigma_max power iterations are run only
   on diagnostics steps; forcing them on every step (diagnostics_every=1) gives bitwise the same
   factors, so they never fed the update.
2. paired polar: both sides' PolarExpress polar in one Gram-space batch (`_polar_pair`) equals the
   two separate `_polar_ns_guarded` calls.
3. held probe columns (compact state): G held across steps equals G regenerated every step, and a
   refresh (which writes gstep) replaces the held copy with the new columns.
4. the multi-matrix PolarExpress equals the single-batch one per input.
"""
import pytest
import torch
from torch import nn

from lora_playground.optim import (LowRankCurvatureWhitenLoRA as LR, _polar_express_gram_batched,
                                   _polar_express_gram_multi)

PROD = dict(betas=(0.9, 0.999), delta=1e-4, curvature_beta=0.99, ns_steps=8,
            polar_method="polar_express", cw_picard_iters=1, cw_nesterov=True,
            precond_method="gram_ns", higham_iters=8, kl_coupled=True, soap_v=False,
            diag_metric=True, use_polar=True, cw_merged_fro=True)
LRK = dict(lowrank_rank=4, lowrank_oversample=2, lowrank_refresh_every=5)
STEPS = 30


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class Tiny(nn.Module):
    """Shape groups like a Llama block's: square, narrow output, wide output, wide input."""
    def __init__(self, r=4):
        super().__init__()
        for layer in range(2):
            for name, (d_in, d_out) in {"q": (32, 32), "k": (32, 8), "o": (32, 32),
                                        "up": (32, 64), "down": (64, 32)}.items():
                self.add_module(f"l{layer}{name}", Lora(d_in, d_out, r))


def _run(steps=STEPS, patch=None, **kw):
    torch.manual_seed(0)
    m = Tiny()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    opt = LR(m, lr=1e-2, **{**PROD, **LRK, **kw})
    if patch:
        patch(opt)
    traj = []
    for t in range(1, steps + 1):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        opt.step()
        traj.append(torch.cat([p.detach().flatten().clone() for p in m.parameters()]))
    return torch.stack(traj), opt


@pytest.mark.parametrize("precond", ["one-sided", "product"])
@pytest.mark.parametrize("state", ["compact", "fp32"])
def test_sigma_skip_does_not_touch_update(precond, state):
    base, o0 = _run(precond=precond, lowrank_state=state)
    diag, o1 = _run(precond=precond, lowrank_state=state, log_basic_diagnostics=True, diagnostics_every=1)
    assert "v_sigma_WA" not in o0.pair_state[0] and "v_sigma_WA" in o1.pair_state[0]   # premise: skipped vs ran
    assert int(o0.pair_state[0]["lrnref_A"]) == STEPS // LRK["lowrank_refresh_every"]
    assert torch.equal(base, diag)


@pytest.mark.parametrize("precond", ["one-sided", "product"])
def test_paired_polar_equals_separate(precond, monkeypatch):
    calls = {"pair": 0}
    orig = LR._polar_pair

    def counting(self, zA, zB):
        calls["pair"] += 1
        return orig(self, zA, zB)
    monkeypatch.setattr(LR, "_polar_pair", counting)
    paired, _ = _run(precond=precond)
    assert calls["pair"] == STEPS * 4                     # premise: every group took the paired path
    monkeypatch.setattr(LR, "_polar_pair_ok", lambda self, zA, zB, states: False)
    separate, _ = _run(precond=precond)
    # The paired path (msign_gram_shared) takes ‖Z‖ from the first Gram's trace and scales r x r factors; the
    # separate path divides Z first: the same algebra, different rounding. One step agrees to fp32 rounding; over 30
    # steps with refreshes every 5 the rounding compounds (~2e-4 relative), far below TF32's ~1e-3 per product.
    torch.testing.assert_close(paired[0], separate[0], rtol=1e-5, atol=1e-6)
    assert ((paired - separate).norm() / separate.norm()).item() < 1e-3


def test_held_probe_columns_equal_regenerated():
    held, o_held = _run(lowrank_state="compact")

    def drop_hold_each_step(opt):
        inner = opt.step

        def step(closure=None):
            opt.__dict__.pop("_G_eager", None)
            return inner(closure)
        opt.step = step
    regen, _ = _run(lowrank_state="compact", patch=drop_hold_each_step)
    assert torch.equal(held, regen)
    # after the last refresh the held G is the one the refresh step seeded
    for idxs, gkey in o_held._lr_groups.items():
        s = o_held._lr_store[(gkey, "A")]
        G = o_held._G(s, list(idxs), "A")
        d, p = G.shape[1], G.shape[2]
        fresh = o_held._gen_columns(idxs[0], "A", int(s["gstep"][0]), d, p, G.device)
        assert int(s["gstep"][0]) == STEPS
        assert torch.equal(G[0], fresh)


def test_polar_multi_matches_batched():
    torch.manual_seed(0)
    Xs = [torch.randn(3, 4, 32), torch.randn(2, 16, 4), torch.randn(5, 4, 4)]
    Xs = [X / X.flatten(1).norm(dim=1).view(-1, 1, 1) for X in Xs]
    outs = _polar_express_gram_multi(Xs, nsteps=8)
    for X, o in zip(Xs, outs):
        ref = _polar_express_gram_batched(X, nsteps=8, dtype=torch.float32, pre_norm="none")
        torch.testing.assert_close(o, ref, rtol=1e-6, atol=1e-7)
    with pytest.raises(ValueError, match="common small side"):
        _polar_express_gram_multi([torch.randn(1, 4, 32), torch.randn(1, 5, 32)])

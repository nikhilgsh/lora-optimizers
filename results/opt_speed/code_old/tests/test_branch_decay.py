"""--branch_decay_steps: resume a parent checkpoint and replace the rest of its lr schedule by a
linear decay from the parent's current lr to 0 over L steps, keeping the optimizer state.

CPU, tiny two-pair LoRA toy (tests/test_checkpoint.py fixtures), real save/load path and the
real optimizer factory (kl-lowrank-polar-lora, the Nystrom arm of the branch experiment)."""
from __future__ import annotations

import types

import pytest
import torch

from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
from lora_playground.optim import build_optimizer
from lora_playground.train import branch_decay_scheduler, build_scheduler
from tests.test_checkpoint import _PeftLikeWrapper, _ToyModel, _equal_state, _step_once

LR, N, S0, L = 0.055, 20, 8, 5     # parent: linear over N steps; branch from step S0 over L steps


def _make(model):
    return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=LR,
                           precond_method="gram_ns", cw_picard_iters=1, lowrank_rank=2,
                           lowrank_oversample=1, lowrank_refresh_every=3, lowrank_state="fp32")


def _sched(opt, max_steps):
    args = types.SimpleNamespace(lr_scheduler_type="linear", warmup_steps=0, max_steps=max_steps)
    return build_scheduler(args, opt)


def _init(model):
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.3)
    return model


def _parent(tmp_path):
    torch.manual_seed(0)
    model = _PeftLikeWrapper(_init(_ToyModel()))
    opt = _make(model.inner)
    sched = _sched(opt, N)
    x, y = torch.randn(2, 8), torch.randn(2, 8)
    for _ in range(S0):
        _step_once(model.inner, opt, x, y)
        sched.step()
    save_checkpoint(ckpt_dir_for_step(tmp_path, S0), bare_model=model, optimizer=opt, scheduler=sched,
                    step=S0, total_tokens=0, resume_segment=0, cfg_snapshot={"command": "test"})
    return model, opt, x, y


def _branch(tmp_path, max_steps=S0 + L):
    torch.manual_seed(99)
    model = _PeftLikeWrapper(_init(_ToyModel()))
    opt = _make(model.inner)
    sched = _sched(opt, max_steps)                  # what train.py builds from the branch's own flags
    state = load_checkpoint(tmp_path, bare_model=model, optimizer=opt, scheduler=sched)
    assert state["step"] == S0
    sched, event = branch_decay_scheduler(opt, sched, parent_step=state["step"], decay_steps=L,
                                          max_steps=max_steps)
    return model, opt, sched, event


def test_branch_lr_sequence_and_state_restore(tmp_path):
    p_model, p_opt, x, y = _parent(tmp_path)
    b_model, b_opt, b_sched, event = _branch(tmp_path)

    # Optimizer state (pair_state / group_state) restored exactly; weights too.
    _equal_state(p_opt, b_opt)
    for (k, a), (_, b) in zip(p_model.inner.named_parameters(), b_model.inner.named_parameters()):
        torch.testing.assert_close(b, a, rtol=0, atol=0, msg=k)

    lr0 = LR * (N - S0) / N                         # the parent's lr for step S0+1
    assert event["lr_start"] == pytest.approx([lr0])
    assert event["parent_step"] == S0 and event["decay_steps"] == L

    # Step S0+j uses lr0*(L-j+1)/L; after the last step the lr is 0.
    used = []
    for _ in range(L):
        used.append(b_opt.param_groups[0]["lr"])
        _step_once(b_model.inner, b_opt, x, y)
        b_sched.step()
    assert used == pytest.approx([lr0 * (L - j + 1) / L for j in range(1, L + 1)], rel=1e-12)
    assert b_sched.get_last_lr()[0] == pytest.approx(0.0, abs=1e-15)

    # The branch's first step is the parent's step S0+1 exactly (same state, same lr).
    p_model2, p_opt2, _, _ = _parent(tmp_path / "again")
    b_model2, b_opt2, _, _ = _branch(tmp_path / "again")
    assert p_opt2.param_groups[0]["lr"] == pytest.approx(lr0)    # set by the parent's scheduler
    _step_once(p_model2.inner, p_opt2, x, y)
    _step_once(b_model2.inner, b_opt2, x, y)
    for (k, a), (_, b) in zip(p_model2.inner.named_parameters(), b_model2.inner.named_parameters()):
        torch.testing.assert_close(b, a, rtol=1e-6, atol=1e-7, msg=k)


def test_branch_refuses_wrong_horizon(tmp_path):
    _parent(tmp_path)
    with pytest.raises(ValueError, match="must equal checkpoint step"):
        _branch(tmp_path, max_steps=S0 + L + 1)


def _pass_args(**kw):
    base = dict(max_steps=5062, batch_size=4, grad_accum_steps=32, branch_decay_steps=562,
                resume_parent_grad_accum_steps=4, data_pipeline_version="packed_v1.1",
                allow_multi_epoch=False)
    base.update(kw)
    return types.SimpleNamespace(**base)


def test_parent_accum_sets_replay_skip_and_single_pass_count():
    """A batch-128 branch (accum 32) from a batch-16 trunk (accum 4) at step 4500: the replayed stream
    skips 4500 x 4 microbatches, and the single-pass count is 4500*16 + 562*128 slots, not 5062*128."""
    from lora_playground.train import check_single_pass, resume_parent_grad_accum
    args = _pass_args()
    assert resume_parent_grad_accum(args) == 4
    assert resume_parent_grad_accum(_pass_args(resume_parent_grad_accum_steps=None)) == 32
    n_slots = 512_440                                   # openmath packed_v1.1 @ seq 2048
    check_single_pass(args, range(n_slots), 1, None)     # 143,936 slots: passes
    with pytest.raises(ValueError, match="Multi-epoch"):  # 5062*128 = 647,936 would be rejected
        check_single_pass(_pass_args(branch_decay_steps=None), range(n_slots), 1, None)
    with pytest.raises(ValueError, match="Multi-epoch"):
        check_single_pass(args, range(4500 * 16 + 562 * 128 - 1), 1, None)

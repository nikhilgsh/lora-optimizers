"""precond="one-sided" r x r slots (CurvatureWhitenLoRA / polon, CPU).

On the one-sided branch P_A, Q_B are pinned to I and U_A, U_B are read only by precond_method="eigh", so every pair's
four slots alias one shared identity and the step skips their write-back. Checked:
  * the shared layout is bitwise the private-slot layout (each pair its own slots, written back every step) over
    steps that cross a low-rank refresh;
  * one storage per (r, device), still the identity after the steps;
  * restoring a private-layout state into the shared layout (checkpoint.py's per-key `copy_`) and continuing stays
    bitwise equal to the private run;
  * branches that use the slots (product, eigh) keep private slots.
"""
import torch

from lora_playground.optim import build_optimizer
from tests.test_fold_mfro_state import _opt
from tests.test_lowrank_floor_prequential import Tiny
from tests.test_lowrank_sketch_stride import _grads

SLOTS = ("P_A", "Q_B", "U_A", "U_B")


def _privatize(o):
    """The previous layout: each pair owns its slots and the step writes the pinned I back."""
    o._rr_slots_shared = False
    for st in o.pair_state.values():
        for k in SLOTS:
            st[k] = st[k].clone()


def _run(o, m, t0, t1):
    for t in range(t0, t1):
        _grads(m, t); o.step()


def test_shared_is_bitwise_private():
    ms, os_ = _opt()
    mp, op = _opt()
    assert os_._rr_slots_shared
    _privatize(op)
    _run(os_, ms, 1, 9)
    _run(op, mp, 1, 9)
    for a, b in zip(ms.parameters(), mp.parameters()):
        assert torch.equal(a, b)
    ptrs = {st[k].untyped_storage().data_ptr() for st in os_.pair_state.values() for k in SLOTS}
    assert len(ptrs) == len({(st["P_A"].shape[0], st["P_A"].device) for st in os_.pair_state.values()})
    for st in os_.pair_state.values():
        assert torch.equal(st["P_A"], torch.eye(st["P_A"].shape[0]))
    for st in op.pair_state.values():          # what a private-layout checkpoint holds after a step
        for k in SLOTS:
            assert torch.equal(st[k], torch.eye(st[k].shape[0])), k


def test_restore_private_state_into_shared():
    mp, op = _opt()
    _privatize(op)
    _run(op, mp, 1, 5)
    saved = {i: {k: v.clone() for k, v in st.items() if isinstance(v, torch.Tensor)} for i, st in op.pair_state.items()}
    ms, os_ = _opt()
    _run(os_, ms, 1, 5)
    for i, entry in saved.items():             # checkpoint.load_checkpoint: cur.copy_(v) per key
        for k, v in entry.items():
            os_.pair_state[i][k].copy_(v)
    for a, b in zip(ms.parameters(), mp.parameters()):
        a.data.copy_(b.data)
    _run(os_, ms, 5, 9)
    _run(op, mp, 5, 9)
    for a, b in zip(ms.parameters(), mp.parameters()):
        assert torch.equal(a, b)


def test_other_branches_keep_private_slots():
    torch.manual_seed(0)
    m = Tiny(24)
    for kw in (dict(precond="product", precond_method="gram_ns"), dict(precond="one-sided", precond_method="eigh")):
        o = build_optimizer(m, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, cw_picard_iters=1, lowrank_rank=2,
                            **kw)
        assert not o._rr_slots_shared
        ptrs = [st["U_A"].untyped_storage().data_ptr() for st in o.pair_state.values()]
        assert len(set(ptrs)) == len(ptrs)

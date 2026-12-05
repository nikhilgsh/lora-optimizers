"""dimuon-dside-lora: vendored DiMuon with the r-side diagonal conditioner set to identity."""
import copy

import pytest
import torch

from lora_playground.dimuon_dside import DimuonDside
from lora_playground.third_party import dimuon as _dm
from lora_playground.third_party.dimuon import Dimuon as _DimuonRef

R, D_IN, D_OUT = 4, 12, 9


def _factors(seed=0):
    g = torch.Generator().manual_seed(seed)
    # two pairs, PEFT orientation: A (r, d_in), B (d_out, r); one pair of a second shape
    shapes = [(R, D_IN), (D_OUT, R), (R, D_IN), (D_OUT, R), (R, 7), (11, R)]
    return [torch.nn.Parameter(torch.randn(s, generator=g)) for s in shapes]


def _grads(ps, seed):
    g = torch.Generator().manual_seed(seed)
    for p in ps:
        p.grad = torch.randn(p.shape, generator=g)


def _run(opt, ps, steps=3):
    for t in range(steps):
        _grads(ps, 100 + t)
        opt.step()


def test_flag_off_matches_vendored_bitwise():
    p1, p2 = _factors(), _factors()
    _run(_DimuonRef(p1, lr=1e-2), p1)
    _run(DimuonDside(p2, lr=1e-2, rank=R, identity_rside=False), p2)
    for a, b in zip(p1, p2):
        assert torch.equal(a, b)


def test_flag_on_rside_identity_dside_vendored():
    # Capture the conditioners the step actually uses at step >= 2 (nonzero old momentum).
    ps = _factors()
    opt = DimuonDside(ps, lr=1e-2, rank=R, identity_rside=True)
    _grads(ps, 100)
    opt.step()
    olds = {id(p): opt.state[p]["momentum"].to(torch.float32).clone() for p in ps}
    seen = []
    orig_wrapper_factory = _dm._conditioner  # vendored, restored after step

    import lora_playground.dimuon_dside as dd
    real_factory = dd._rside_identity_conditioner

    def spy_factory(rank, counts):
        inner = real_factory(rank, counts)

        def cond(m_old, dim, damping):
            out = inner(m_old, dim, damping)
            seen.append((m_old.clone(), dim, out.clone()))
            return out
        return cond

    dd._rside_identity_conditioner = spy_factory
    try:
        _grads(ps, 101)
        opt.step()
    finally:
        dd._rside_identity_conditioner = real_factory
    assert _dm._conditioner is orig_wrapper_factory
    assert seen
    for m_old, dim, out in seen:
        ref = orig_wrapper_factory(m_old, dim, opt.damping)
        length = m_old.shape[-2] if dim == -1 else m_old.shape[-1]
        if length == R:
            assert torch.equal(out, torch.ones_like(ref))
            assert not torch.allclose(ref, torch.ones_like(ref))  # the ablation actually changes something
        else:
            assert torch.equal(out, ref)
    # The stacked old momenta the step saw are the stored ones.
    stacked = {tuple(m.shape[-2:]) for m, _, _ in seen}
    assert stacked == {tuple(p.shape) for p in ps}
    assert all(torch.isfinite(p).all() for p in ps)
    del olds


def test_flag_on_matches_manual_update():
    """Step 2 with flag on equals the vendored formula with ones on the r side."""
    ps = _factors()
    opt = DimuonDside(ps, lr=1e-2, rank=R)
    _grads(ps, 100)
    opt.step()
    before = [p.detach().clone() for p in ps]
    olds = [opt.state[p]["momentum"].to(torch.float32) for p in ps]
    _grads(ps, 101)
    opt.step()
    for p, p0, old in zip(ps, before, olds):
        m_new = 0.9 * old + 0.1 * p.grad
        left = _dm._conditioner(old[None], -1, 1e-4)[0]
        right = _dm._conditioner(old[None], -2, 1e-4)[0]
        if p.shape[0] == R:
            left = torch.ones_like(left)
        else:
            right = torch.ones_like(right)
        inner = left[:, None] * m_new * right[None, :]
        d = left[:, None] * _dm._polar_express(inner[None], "fp16")[0] * right[None, :]
        rank = min(d.shape)
        target = 1e-2 * rank ** 0.5 * (rank / 32) ** 0.175
        expect = p0 - target * d / d.norm()
        torch.testing.assert_close(p.detach(), expect, rtol=1e-5, atol=1e-6)


def test_rside_identification_and_ambiguous_shape():
    # A (r, d_in): r side is rows -> left (dim=-1); B (d_out, r): r side is columns -> right (dim=-2)
    counts = {"r": 0, "d": 0}
    import lora_playground.dimuon_dside as dd
    cond = dd._rside_identity_conditioner(R, counts)
    A = torch.randn(1, R, D_IN)
    B = torch.randn(1, D_OUT, R)
    assert torch.equal(cond(A, -1, 1e-4), torch.ones(1, R))          # A left = r side
    assert not torch.equal(cond(A, -2, 1e-4), torch.ones(1, D_IN))   # A right = d side
    assert torch.equal(cond(B, -2, 1e-4), torch.ones(1, R))          # B right = r side
    assert not torch.equal(cond(B, -1, 1e-4), torch.ones(1, D_OUT))  # B left = d side
    assert counts == {"r": 2, "d": 2}
    with pytest.raises(AssertionError):
        DimuonDside([torch.nn.Parameter(torch.randn(R, R))], lr=1e-2, rank=R)
    with pytest.raises(AssertionError):
        DimuonDside([torch.nn.Parameter(torch.randn(5, 6))], lr=1e-2, rank=R)

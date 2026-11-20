"""CPU checks for the CE LoRA toy's teacher_input_align knob (scripts/toy/lora_teacher_ce.align_teacher_input).

1. Default (and explicit 0) is bit for bit the problem the pre-knob make_problem built: the pre-knob teacher
   construction is re-stated below and compared at sweep-G problem knobs (d_in 256, kstar 16, a 1.5, beta 0.15).
2. align = 1 puts the teacher delta's input row space inside Σ_x's top-k eigenspace; align = 0.5 is in between.
3. Every align keeps the output signal energy tr(D1 Σ_x D1ᵀ) and the output-side singular vectors.
"""
import argparse
import math
import os
import sys

import pytest
import torch

TOY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "toy")


@pytest.fixture(scope="module")
def ce():
    # scripts/toy holds sibling-importing scripts, not a package (as in tests/test_toy_batched.py)
    sys.path.insert(0, TOY)
    import lora_teacher_ce as ce_
    yield ce_
    sys.path.remove(TOY)


def g_ns(ce, **over):
    ap = argparse.ArgumentParser()
    ce.add_args(ap)
    a_ = ap.parse_args([])
    a_.__dict__.update(dict(a=1.5, beta=0.15, base_scale=1.0, delta_scale=0.3, n_eval=64))   # sweep G problem
    a_.__dict__.update(over)
    return a_


def pre_knob_teacher(a_):
    """The teacher of make_problem before the knob existed (same generator, same draw order)."""
    g = torch.Generator().manual_seed(20_000 + a_.problem_seed)
    d_in, d_h, V = a_.d_in, a_.d_h, a_.V
    Vx, _ = torch.linalg.qr(torch.randn(d_in, d_in, generator=g))
    W1 = torch.randn(d_h, d_in, generator=g) / math.sqrt(d_in)
    W2 = torch.randn(V, d_h, generator=g) * (a_.base_scale / math.sqrt(d_h))
    shape = torch.arange(1, d_in + 1, dtype=torch.float32) ** ((1 - a_.beta) / 2)
    D1 = (torch.randn(d_h, a_.kstar, generator=g) / math.sqrt(a_.kstar)) @ \
        ((torch.randn(a_.kstar, d_in, generator=g) * shape[None, :]) @ Vx.T) / math.sqrt(d_in)
    D2 = (torch.randn(V, a_.kstar, generator=g) / math.sqrt(a_.kstar)) @ \
        (torch.randn(a_.kstar, d_h, generator=g) / math.sqrt(d_h))
    return dict(Vx=Vx, W1=W1, W2=W2, T1=W1 + a_.delta_scale * D1, T2=W2 + a_.delta_scale * D2)


def test_default_bit_identical(ce):
    ref = pre_knob_teacher(g_ns(ce))
    for over in ({}, dict(teacher_input_align=0.0)):
        pb = ce.make_problem(g_ns(ce, **over), "cpu")
        for k in ref:
            assert torch.equal(pb[k], ref[k]), (over, k)
    a0 = ce.make_problem(g_ns(ce), "cpu")
    a1 = ce.make_problem(g_ns(ce, teacher_input_align=0.0), "cpu")
    assert torch.equal(a0["x_eval"], a1["x_eval"]) and torch.equal(a0["p_eval"], a1["p_eval"])


def _parts(pb, a_):
    D1 = (pb["T1"] - pb["W1"]).double() / a_.delta_scale
    G = D1 @ pb["Vx"].double()                                         # in Σ_x's eigenbasis
    lam = torch.arange(1, a_.d_in + 1, dtype=torch.float64) ** (-a_.a)
    lam = lam / lam.mean()
    U, S, Vh = torch.linalg.svd(G, full_matrices=False)
    k = a_.kstar
    top = (Vh[:k, :k] ** 2).sum().item() / k                           # mean squared overlap with the top-k eigvecs
    return dict(energy=((G * G) @ lam).sum().item(), top=top, U=U[:, :k], S=S[:k])


def test_alignment_and_energy(ce):
    res = {al: _parts(ce.make_problem(g_ns(ce, teacher_input_align=al), "cpu"), g_ns(ce)) for al in (0.0, 0.5, 1.0)}
    k, d = 16, 256
    assert res[1.0]["top"] > 1 - 1e-5                                  # inside the top-k eigenspace
    assert res[0.0]["top"] < 4 * k / d                                  # today's teacher: near-random overlap (k/d)
    assert res[0.0]["top"] < res[0.5]["top"] < res[1.0]["top"]
    for al in (0.5, 1.0):
        assert abs(res[al]["energy"] / res[0.0]["energy"] - 1) < 1e-5
        # output side unchanged: same left singular subspace, same singular-value ratios
        P = res[al]["U"] @ res[al]["U"].T - res[0.0]["U"] @ res[0.0]["U"].T
        assert P.norm().item() < 1e-5
        r = res[al]["S"] / res[0.0]["S"]
        assert (r.max() / r.min()).item() - 1 < 1e-6

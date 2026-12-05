"""CPU checks for the CE toy's r-side direction-whitener variants (lora_teacher_ce_batched: nys_mfro_top{k},
nys_mfro_damp{δ}): the end points reproduce the existing arms bit for bit, and the interior operators have the
stated spectrum.

1. top{k >= r} and damp0 == nys_mfro (full C^-1/2: the production gram_ns call).
2. top0 and dampinf == nys_mfro_iddir (train.py --cw_rside_direction identity: identity direction, product estimator).
3. Interior topk / damp maps: eigenvectors of C, eigenvalues (max(λ, λ_(k)) + δ0 λ_max)^-1/2 / (λ + (δ0+δ) λ_max)^-1/2,
   and they change the trajectory.
"""
import argparse
import math
import os
import sys

import pytest
import torch

TOY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "toy")


@pytest.fixture(scope="module")
def mods():
    sys.path.insert(0, TOY)
    import lora_teacher_ce as ce
    import lora_teacher_ce_batched as tb
    yield ce, tb
    sys.path.remove(TOY)


def tiny_ns(ce, **over):
    ap = argparse.ArgumentParser()
    ce.add_args(ap)
    a_ = ap.parse_args([])
    a_.__dict__.update(dict(N=400, d_in=16, d_h=16, V=32, r=4, kstar=2, k=4, oversample=4, n_eval=256,
                            base_scale=1.0, delta_scale=0.3, T_ref=0))
    a_.__dict__.update(over)
    return a_


def _finals(tb, ce, opts, lr=0.3):
    base = tiny_ns(ce)
    cells = [tb.cell_namespace(base, opt=o, B=16, m=2, lr=lr, seed=s, beta1=None, step_compile=False)
             for o in opts for s in (0, 1)]
    res = tb.run_batch(cells, "cpu", rec_fracs=[0.5, 1.0])
    return {(r["opt"], r["seed"]): (r["final"], [c[1] for c in r["curve"]]) for r in res}


def test_endpoints_bit_identical(mods):
    ce, tb = mods
    out = _finals(tb, ce, ["nys_mfro", "nys_mfro_top4", "nys_mfro_top32", "nys_mfro_damp0", "nys_mfro_iddir",
                           "nys_mfro_top0", "nys_mfro_dampinf", "nys_mfro_top2", "nys_mfro_damp1"])
    for s in (0, 1):
        full = out[("nys_mfro", s)]
        assert full[0] is not None
        for o in ("nys_mfro_top4", "nys_mfro_top32", "nys_mfro_damp0"):
            assert out[(o, s)] == full, (o, s, out[(o, s)], full)
        idd = out[("nys_mfro_iddir", s)]
        assert idd[0] != full[0]                      # the identity direction is a different trajectory
        for o in ("nys_mfro_top0", "nys_mfro_dampinf"):
            assert out[(o, s)] == idd, (o, s, out[(o, s)], idd)
        for o in ("nys_mfro_top2", "nys_mfro_damp1"):   # interior: differs from both end points, still learns
            assert out[(o, s)][0] not in (full[0], idd[0]) and out[(o, s)][0] < out[(o, s)][1][0]


def test_interior_operator_spectrum(mods):
    ce, tb = mods
    g = torch.Generator().manual_seed(0)
    r = 6
    X = torch.randn(3, r, 2 * r, generator=g)
    Y = X * torch.logspace(0, -1.5, r)[None, :, None]           # anisotropic SPD batch
    C = Y @ Y.mT

    class Dummy:
        delta, higham_iters, _rs_r = 1e-4, 8, 6

        @staticmethod
        def _sym(M):
            return 0.5 * (M + M.mT)
    cls = tb._rside_op_class(type("LowRankCurvatureWhitenLoRA", (Dummy,), {}))
    lam, U = torch.linalg.eigh(C.double())
    for mode, val in (("topk", 2), ("topk", 4), ("damp", 0.1), ("damp", 1.0)):
        o = cls()
        o._rs_mode, o._rs_val = mode, val
        M = o._rr_frac_power(C, 0.75).double()
        if mode == "topk":
            want = (torch.maximum(lam, lam[..., r - val:r - val + 1]) + 1e-4 * lam[..., -1:]).rsqrt()
        else:
            want = (lam + (1e-4 + val) * lam[..., -1:]).rsqrt()
        got = (U.mT @ M @ U).diagonal(dim1=-2, dim2=-1)
        assert torch.allclose(got, want.float().double(), rtol=1e-4), (mode, val, got, want)
        off = U.mT @ M @ U - torch.diag_embed(got)
        assert off.abs().max() < 1e-4 * got.abs().max()

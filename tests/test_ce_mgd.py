"""Training-level MGD oracle in the CE toy (scripts/toy/ce_mgd.py), on a tiny problem on CPU.

1. The functional training run in prod mode equals the batched runner's dimuon_mfro bit for bit (final KL and curve).
2. Every arm at its init (X = Y = I, x = y = 1, c = 1) equals the base run exactly, in prod and fp32.
3. The REPLAY metagradient equals central finite differences in float64 for each arm, and does not depend on the
   segment length.
4. merged_rule equals optim.merged_fro_step(factor_norm='keep') in the forward; polar_express equals the vendored one.
5. Paper Def. 2 metasmoothness is 1 for an affine map of z and -1 for a sign flip.
"""
import argparse
import os
import sys

import pytest
import torch

TOY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "toy")


@pytest.fixture(scope="module")
def mods():
    sys.path.insert(0, TOY)   # scripts/toy holds sibling-importing scripts, not a package (as tests/test_kfac_rside.py)
    import ce_mgd as mg
    import lora_teacher_ce_batched as tb
    yield mg, tb
    sys.path.remove(TOY)


def tiny(mg, T=12):
    return mg.g_namespace(N=T * 4, m=8, d_in=12, d_h=10, V=16, r=3, kstar=3, k=3, oversample=3, n_eval=256, T_ref=0)


def test_prod_equals_runner(mods):
    mg, tb = mods
    a_ = tiny(mg)
    cells = [tb.cell_namespace(a_, opt="dimuon_mfro", B=4, lr=0.3, seed=s, beta1=None, step_compile=False) for s in (0, 1)]
    rec = [i / 12 for i in range(1, 13)]
    out = tb.run_batch(cells, "cpu", rec)
    toy = mg.Toy([0, 1], 4, 0.3, mode="prod", dev="cpu", a_=a_)
    st, _, curve = toy.run([], rec=range(1, 13))
    assert toy.kl(st).tolist() == [r["final"] for r in out]
    for j, r in enumerate(out):
        assert [k for t, k, _ in r["curve"][1:]] == [curve[t][j] for t in range(1, 13)]


@pytest.mark.parametrize("mode", ["prod", "fp32"])
def test_init_equals_base(mods, mode):
    mg, _ = mods
    a_ = tiny(mg)
    base = mg.Toy([0, 1], 4, 0.3, mode=mode, dev="cpu", a_=a_)
    ref = base.kl(base.run([])[0]).tolist()
    for arm in ("rside", "dside", "scalar", "svd"):
        t = mg.Toy([0, 1], 4, 0.3, arm=arm, mode=mode, dev="cpu", a_=a_)
        assert t.kl(t.run(mg.init_meta(arm, 4, a_.r, t.dims, "cpu", t.dt))[0]).tolist() == ref, arm


@pytest.mark.parametrize("arm", ["rside", "dside", "scalar", "svd"])
def test_metagrad_fd(mods, arm):
    mg, _ = mods
    a_ = tiny(mg)
    t = mg.Toy([0, 1], 4, 0.3, arm=arm, mode="fp64", dev="cpu", a_=a_)
    g0 = torch.Generator().manual_seed(3)
    z = [m + 0.1 * torch.randn(m.shape, generator=g0, dtype=t.dt) for m in mg.init_meta(arm, 4, a_.r, t.dims, "cpu", t.dt)]
    f, _, g = t.metagrad(z, seg=5)
    _, _, g1 = t.metagrad(z, seg=1)
    for a, b in zip(g, g1):
        assert torch.allclose(a, b, rtol=1e-10, atol=1e-14)
    for _ in range(2):
        u = [torch.randn(m.shape, generator=g0, dtype=t.dt) for m in z]
        gu = sum((a * b).sum() for a, b in zip(g, u)).item()
        eps = 1e-7                                    # the tiny problem is strongly curved in z: FD converges only below ~1e-6
        fp = t.kl(t.run([m + eps * x for m, x in zip(z, u)])[0]).mean().item()
        fm = t.kl(t.run([m - eps * x for m, x in zip(z, u)])[0]).mean().item()
        assert abs(gu - (fp - fm) / (2 * eps)) <= 1e-5 * abs(gu) + 1e-9


def test_svd_transform_is_least_squares(mods):
    """X dA = pinv(sB) U diag(kA) U^T (sB dA) and dB Y = (s dB A) V diag(kB) V^T pinv(sA), U S V^T = svd(sBA)."""
    mg, _ = mods
    g = torch.Generator().manual_seed(4)
    s = 0.7
    A, B = torch.randn(2, 3, 12, generator=g, dtype=torch.float64), torch.randn(2, 10, 3, generator=g, dtype=torch.float64)
    dA, dB = torch.randn(2, 3, 12, generator=g, dtype=torch.float64), torch.randn(2, 10, 3, generator=g, dtype=torch.float64)
    kA, kB = torch.rand(2, 3, generator=g, dtype=torch.float64) + 0.5, torch.rand(2, 3, generator=g, dtype=torch.float64) + 0.5
    X, Y = mg.svd_transforms(A, B, s, kA, kB)
    U, S, Vh = torch.linalg.svd(s * B @ A, full_matrices=False)
    U, V = U[..., :3], Vh[..., :3, :].transpose(-2, -1)
    refA = torch.linalg.pinv(s * B) @ (U * kA[:, None, :]) @ U.transpose(-2, -1) @ (s * B @ dA)
    refB = (s * dB @ A) @ (V * kB[:, None, :]) @ V.transpose(-2, -1) @ torch.linalg.pinv(s * A)
    assert torch.allclose(X @ dA, refA, atol=1e-10) and torch.allclose(dB @ Y, refB, atol=1e-10)
    X1, Y1 = mg.svd_transforms(A, B, s, torch.ones(2, 3, dtype=torch.float64), torch.ones(2, 3, dtype=torch.float64))
    assert torch.equal(X1, torch.eye(3, dtype=torch.float64).expand(2, 3, 3)) and torch.equal(Y1, X1)


def test_rule_and_pe(mods):
    mg, _ = mods
    from lora_playground.optim import merged_fro_step
    from lora_playground.third_party import dimuon as dm
    g = torch.Generator().manual_seed(0)
    A, B = torch.randn(2, 3, 12, generator=g), torch.randn(2, 10, 3, generator=g)
    dA, dB = torch.randn(2, 3, 12, generator=g), torch.randn(2, 10, 3, generator=g)
    ref = merged_fro_step(A, B, dA, dB, 0.37, 1.0, factor_norm="keep")
    got = mg.merged_rule(A, B, dA, dB, 0.37, 1.0)
    assert torch.equal(ref[0], got[0]) and torch.equal(ref[1], got[1])
    z = torch.randn(2, 10, 3, generator=g)
    assert torch.equal(mg.polar_express(z, "fp32"), dm._polar_express(z, "fp32"))


def test_metasmoothness(mods):
    mg, _ = mods
    th = torch.randn(50)
    assert mg.metasmoothness(th, th + 0.1, th + 0.2, 0.1) == pytest.approx(1.0)
    assert mg.metasmoothness(th, th + 0.1, th + 0.05, 0.1) == pytest.approx(-1.0)

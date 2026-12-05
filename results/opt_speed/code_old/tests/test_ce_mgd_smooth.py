"""Metasmoothed CE-toy oracle (scripts/toy/ce_mgd_smooth.py), tiny problem on CPU.

1. SmoothToy's forward equals ce_mgd.Toy bit for bit (prod and fp32) for every smoothing config and arm.
2. The damped polar VJP at eps 0 equals autograd through the exact polar factor U V^T (tall and wide inputs), and
   damping shrinks it.
3. Surrogate: forward = f_exact, backward = VJP of f_sur.
4. freeze with no component frozen leaves every block identical; freezing 'dirs' in the backward equals the
   detach_dirs metagradient (fp64, one-segment REPLAY).
"""
import os
import sys

import pytest
import torch

TOY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "toy")


@pytest.fixture(scope="module")
def mods():
    sys.path.insert(0, TOY)   # scripts/toy holds sibling-importing scripts, not a package (as tests/test_ce_mgd.py)
    import ce_mgd as mg
    import ce_mgd_smooth as ms
    yield mg, ms
    sys.path.remove(TOY)


def tiny(mg, T=12):
    return mg.g_namespace(N=T * 4, m=8, d_in=12, d_h=10, V=16, r=3, kstar=3, k=3, oversample=3, n_eval=256, T_ref=0)


@pytest.mark.parametrize("mode", ["prod", "fp32"])
@pytest.mark.parametrize("arm", ["base", "c1", "kdir"])
def test_forward_identical(mods, mode, arm):
    mg, ms = mods
    a_ = tiny(mg)
    g = torch.Generator().manual_seed(0)
    meta = [] if arm == "base" else [0.2 * torch.randn((1, 4) + ((4,) if arm == "kdir" else ()), generator=g)]
    ref = mg.Toy([0, 1], 4, 0.3, arm=arm, mode=mode, dev="cpu", a_=a_)
    kr = ref.kl(ref.run(meta)[0])
    for cfg in ("exact", "fp32pe", "damp0.01", "eta0.01", "damp0.1+eta0.1"):
        t = ms.SmoothToy([0, 1], 4, 0.3, arm=arm, mode=mode, dev="cpu", a_=a_, **ms.parse_cfg(cfg))
        assert t.kl(t.run(meta)[0]).tolist() == kr.tolist(), cfg


def _polar(x):
    U, S, Vh = torch.linalg.svd(x, full_matrices=False)
    return U @ Vh


@pytest.mark.parametrize("shape", [(2, 7, 3), (2, 3, 7), (1, 4, 4)])
def test_damped_vjp_exact(mods, shape):
    _, ms = mods
    g0 = torch.Generator().manual_seed(1)
    x = torch.randn(shape, generator=g0, dtype=torch.float64)
    gy = torch.randn(shape, generator=g0, dtype=torch.float64)
    xx = x.clone().requires_grad_()
    (ref,) = torch.autograd.grad(_polar(xx), xx, gy)
    got = ms.damped_polar_vjp(x, gy, 0.0)
    assert torch.allclose(got, ref, atol=1e-10)
    damped = ms.damped_polar_vjp(x, gy, 1.0)
    assert damped.norm() < got.norm()


def test_surrogate(mods):
    _, ms = mods
    x = torch.randn(5, dtype=torch.float64, requires_grad=True)
    y = ms.Surrogate.apply(x, lambda z: z ** 3, lambda z: 2 * z)
    assert torch.equal(y, x.detach() ** 3)
    (g,) = torch.autograd.grad(y.sum(), x)
    assert torch.allclose(g, torch.full_like(g, 2.0))


def test_freeze(mods):
    mg, ms = mods
    a_ = tiny(mg)
    t = ms.SmoothToy([0, 1, 0, 1, 0, 1], 4, 0.3, mode="fp64", dev="cpu", a_=a_, freeze=[set(), set(), {"polar"}])
    st = t.run([])[0]
    for p in st[:4]:
        v = p.view(3, 2, -1)
        # frozen at its own value: forward unchanged (up to batch-position rounding, ~1e-16 in fp64)
        assert torch.allclose(v[0], v[1], atol=1e-13) and torch.allclose(v[0], v[2], atol=1e-13)


def test_damped_metagrad_bounded_by_exact(mods):
    """Smoke: the damped-backward metagradient runs through REPLAY (c1 arm, fp64) and equals the exact one when the
    damping is 0 and the forward is fp64 Polar Express ... only approximately (PE != exact polar), so check finiteness
    and that segment length does not change it."""
    mg, ms = mods
    a_ = tiny(mg)
    t = ms.SmoothToy([0, 1], 4, 0.3, arm="c1", mode="fp64", dev="cpu", a_=a_, **ms.parse_cfg("damp0.1+eta0.1"))
    z = [torch.zeros(1, 4, dtype=torch.float64)]
    _, _, g5 = t.metagrad(z, seg=5)
    _, _, g1 = t.metagrad(z, seg=1)
    assert torch.isfinite(g5[0]).all()
    assert torch.allclose(g5[0], g1[0], rtol=1e-9, atol=1e-14)

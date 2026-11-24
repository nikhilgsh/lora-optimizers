"""msign_precision="fp16k" (lora_playground.kernels.gram_polar): the eager reference against an fp64 run of the same
Gram-space PolarExpress iteration (CPU), its Y output, the wiring through msign_gram_shared / DiMuon / the recipe, and
(CUDA with a working tl.dot only) the Triton kernels against the reference."""
import pytest
import torch

import lora_playground.optim as O
from lora_playground.kernels import triton_dot_ok
from lora_playground.kernels.gram_polar import polar_express_gram_fp16k, polar_express_gram_fp16k_ref
from tests.test_msign_shared import _mats, _recipe, _run, _dimuon_pair, _dm_run
from lora_playground.dimuon_gram import DimuonGramMsign

GPU = torch.cuda.is_available() and triton_dot_ok(0)


def _fp64(Zs, nsteps, eps=1e-8, Ys=None):
    """The same iteration in fp64 (Frobenius normalization outside, fp64 every product)."""
    nrm = [Z.double().flatten(1).norm(dim=1).view(-1, 1, 1) + eps for Z in Zs]
    Xs = [Z.double() / n for Z, n in zip(Zs, nrm)]
    Y = None if Ys is None else [y.double() / n for y, n in zip(Ys, nrm)]
    return O._polar_express_gram_multi(Xs, nsteps=nsteps, dtype=torch.float64, Ys=Y)


def _relerr(a, b):
    return ((a.double() - b.double()).flatten(1).norm(dim=1) / b.double().flatten(1).norm(dim=1))


def _cases(r=16, scale=1e-3, device="cpu"):
    X = _mats(n=6, r=r, d=6 * r, kappa=1e3) * scale
    Y = (_mats(n=4, r=r, d=3 * r, kappa=1e3, seed=1) * scale).transpose(-2, -1)     # tall, common small side
    return [X.to(device), Y.to(device)]


@pytest.mark.parametrize("nsteps", [5, 8])
def test_ref_close_to_fp64_same_iteration(nsteps):
    Zs = _cases()
    coeffs = O._polar_express_horizon_coeffs(nsteps)
    out = polar_express_gram_fp16k_ref(Zs, coeffs)
    ref = _fp64(Zs, nsteps)
    for o, r_, Z in zip(out, ref, Zs):
        assert o.dtype == torch.float32 and o.shape == Z.shape
        assert _relerr(o, r_).max() < 2e-2         # TF32-emulated fp32 path on the same inputs: max 1e-2


def test_ref_y_output_is_msign_times_t():
    Zs = _cases()
    g = torch.Generator().manual_seed(3)
    Ts = [torch.randn(Z.shape[-1], Z.shape[-1], generator=g) / Z.shape[-1] ** 0.5 for Z in Zs]
    Ys = [Z @ T for Z, T in zip(Zs, Ts)]
    coeffs = O._polar_express_horizon_coeffs(8)
    out = polar_express_gram_fp16k_ref(Zs, coeffs, Ys=Ys)
    ref = _fp64(Zs, 8, Ys=Ys)
    for o, r_ in zip(out, ref):
        assert _relerr(o, r_).max() < 5e-3


def test_zero_matrix_gives_zero():
    Z = torch.zeros(2, 16, 48)
    o = polar_express_gram_fp16k_ref([Z], O._polar_express_horizon_coeffs(8))[0]
    assert torch.equal(o, torch.zeros_like(o))


def test_msign_gram_shared_routes_fp16k():
    Zs = _cases()
    a = O.msign_gram_shared(Zs, 8, "fp16k")
    b = polar_express_gram_fp16k_ref(Zs, O._polar_express_horizon_coeffs(8))
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_recipe_fp16k_close_to_fp32():
    m0, o0 = _recipe(msign_precision="fp32")
    m1, o1 = _recipe(msign_precision="fp16k")
    assert o1._msign_kernel in (False, None) or torch.cuda.is_available()
    _run(m0, o0, 5)
    _run(m1, o1, 5)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.isfinite(b).all() and torch.allclose(a, b, atol=5e-3)


def test_dimuon_fp16k_key_and_step():
    m, o = _dimuon_pair(lambda ps: DimuonGramMsign(ps, lr=1e-2, ns_steps=8, msign_precision="fp16k"))
    assert o.polar_key in ("gram:fp16k:8:0", "gram:fp16k:8:1")
    calls = []
    real = O.msign_gram_shared
    O.msign_gram_shared = lambda *a, **k: calls.append((a[2], k.get("kernel"))) or real(*a, **k)
    try:
        _dm_run(m, o, 2)
    finally:
        O.msign_gram_shared = real
    assert calls and {c[0] for c in calls} == {"fp16k"} and all(isinstance(c[1], bool) for c in calls)
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_train_flag_accepts_fp16k():
    from lora_playground.train import make_parser
    assert make_parser().parse_args(["--msign_precision", "fp16k"]).msign_precision == "fp16k"


# ── GPU: kernels against the reference ──────────────────────────────────────────────────────────────────────────

@pytest.mark.skipif(not GPU, reason="needs CUDA and a Triton whose tl.dot compiles here")
@pytest.mark.parametrize("nsteps", [2, 5, 8])
@pytest.mark.parametrize("with_y", [False, True])
def test_kernel_matches_ref(nsteps, with_y):
    Zs = _cases(r=64, device="cuda")
    Ys = None
    if with_y:
        g = torch.Generator(device="cuda").manual_seed(3)
        Ys = [Z @ (torch.randn(Z.shape[-1], Z.shape[-1], device="cuda", generator=g) / Z.shape[-1] ** 0.5)
              for Z in Zs]
    coeffs = O._polar_express_horizon_coeffs(nsteps)
    k = polar_express_gram_fp16k(Zs, coeffs, Ys=Ys, kernel=True)
    r = polar_express_gram_fp16k_ref(Zs, coeffs, Ys=Ys)
    f = _fp64(Zs, nsteps, Ys=Ys)
    for a, b, c, Z in zip(k, r, f, Zs):
        assert a.shape == Z.shape and a.dtype == torch.float32
        assert _relerr(a, b).max() < 1e-2           # both ~3e-3 from fp64: rounding-noise level
        assert _relerr(a, c).max() < 5e-3


@pytest.mark.skipif(not GPU, reason="needs CUDA and a Triton whose tl.dot compiles here")
def test_kernel_zero_and_ragged_d():
    Z = torch.zeros(2, 64, 200, device="cuda")
    X = _mats(n=3, r=64, d=200).cuda()
    coeffs = O._polar_express_horizon_coeffs(8)
    o = polar_express_gram_fp16k([Z, X], coeffs, kernel=True)
    assert torch.equal(o[0], torch.zeros_like(o[0]))
    assert _relerr(o[1], _fp64([X], 8)[0]).max() < 5e-3


@pytest.mark.skipif(not GPU, reason="needs CUDA and a Triton whose tl.dot compiles here")
@pytest.mark.parametrize("with_y", [False, True])
def test_restart_h2_close_to_fp64_as_tf32x3(with_y):
    """restart_h2 (the r-space restart's products by kernels.gram.bmm_h2) on the grams_in and the Ys paths: within
    the fp16k bar of fp64 and as close as the tf32x3 restart (both are ~fp32; the rest of the iteration is fp16)."""
    Zs = _cases(r=64, device="cuda")
    coeffs = O._polar_express_horizon_coeffs(8)
    if with_y:
        g = torch.Generator(device="cuda").manual_seed(3)
        Ys = [Z @ (torch.randn(Z.shape[-1], Z.shape[-1], device="cuda", generator=g) / Z.shape[-1] ** 0.5)
              for Z in Zs]
        outs = [polar_express_gram_fp16k(Zs, coeffs, Ys=Ys, kernel=True, restart_h2=h) for h in (False, True)]
        f = _fp64(Zs, 8, Ys=Ys)
    else:
        from lora_playground.kernels.gram_polar import _orient
        Gs = [(_orient(Z)[0].double() @ _orient(Z)[0].double().transpose(-2, -1)).float() for Z in Zs]
        outs = [[q @ _orient(Z)[0] for q, Z in zip(polar_express_gram_fp16k(Zs, coeffs, kernel=True, grams_in=Gs,
                                                                            return_q=True, restart_h2=h), Zs)]
                for h in (False, True)]
        f = [O._polar_express_gram_multi([Z.double()], nsteps=8, dtype=torch.float64, gram_norm_eps=1e-8,
                                         grams_in=[G.double()], return_q=True, restart_mode="r")[0]
             @ _orient(Z)[0].double() for Z, G in zip(Zs, Gs)]
    for a3, ah, c in zip(*outs, f):
        e3, eh = _relerr(a3, c).max().item(), _relerr(ah, c).max().item()
        assert eh < 5e-3 and eh < 1.25 * e3 + 1e-4, (eh, e3)

"""cw_center_stats: centered curvature statistics for the kl-coupled curvature-whiten family.

The flag feeds (g - EMA mean of g) instead of g into the KL statistic (diagonal Q/P and, in
LowRankCurvatureWhitenLoRA, the rank-k sketch). Off must be identical to the default path.
"""
import torch
from torch import nn

from lora_playground.optim import CurvatureWhitenLoRA, LowRankCurvatureWhitenLoRA as LR

PROD = dict(kl_coupled=True, soap_v=False, diag_metric=True, use_polar=True,
            precond_method="gram_ns", higham_iters=8, cw_picard_iters=1, cw_nesterov=True,
            precond_delta_relative=True, delta=1e-4, curvature_beta=0.9)


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = Lora(24, 20, 4)
        self.l2 = Lora(20, 24, 4)


def _model():
    torch.manual_seed(0)
    m = Tiny()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    return m


def _run(steps, grad_fn, cls=LR, **kw):
    m = _model()
    if cls is LR:
        kw.setdefault("lowrank_state", "fp32")
        kw.setdefault("lowrank_rank", 3)
        kw.setdefault("lowrank_oversample", 2)
        kw.setdefault("lowrank_refresh_every", 4)
    opt = cls(m, lr=1e-2, **PROD, **kw)
    for t in range(1, steps + 1):
        for k, p in enumerate(m.parameters()):
            p.grad = grad_fn(t, k, p)
    # (step() is called inside the loop below; kept separate for clarity)
        opt.step()
    return m, opt


def _noise(t, k, p):
    g = torch.Generator().manual_seed(1000 * t + k)
    return torch.randn(p.shape, generator=g)


def test_off_is_identical_to_default():
    m0, o0 = _run(12, _noise)
    m1, o1 = _run(12, _noise, center_stats=False)
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(p0, p1)
    assert "gmean_A" not in o1.pair_state[0]


def test_requires_kl_coupled():
    m = _model()
    try:
        CurvatureWhitenLoRA(m, lr=1e-2, kl_coupled=False, center_stats=True)
    except ValueError:
        return
    raise AssertionError("center_stats without kl_coupled must raise")


def test_constant_gradient_centered_statistic_decays():
    """Noise-free gradients: after the step-1 warm-up the centered sample g_t - m_{t-1} is 0, so the
    centered statistic decays to ≈0 (only the uncentered step-1 term remains, × cb^(T-1)); the
    uncentered statistic does not."""
    const = {}

    def g_const(t, k, p):
        if k not in const:
            gen = torch.Generator().manual_seed(7 + k)
            const[k] = torch.randn(p.shape, generator=gen)
        return const[k].clone()

    _, oc = _run(80, g_const, cls=CurvatureWhitenLoRA, center_stats=True)
    _, ou = _run(80, g_const, cls=CurvatureWhitenLoRA, center_stats=False)
    qc = oc.pair_state[0]["Q"].abs().max().item()
    qu = ou.pair_state[0]["Q"].abs().max().item()
    assert qc < 1e-3 * qu, (qc, qu)
    gm = oc.pair_state[0]["gmean_A"]
    torch.testing.assert_close(gm / (1 - 0.9 ** 80), const[0], rtol=1e-4, atol=1e-5)


def test_step_one_equals_the_uncentered_statistic():
    """Lagged centering: m_0 = 0, so step 1 feeds g itself — identical to the flag-off step."""
    _, oc = _run(1, _noise, cls=CurvatureWhitenLoRA, center_stats=True)
    _, ou = _run(1, _noise, cls=CurvatureWhitenLoRA, center_stats=False)
    for k in ("Q", "P"):
        assert torch.equal(oc.pair_state[0][k], ou.pair_state[0][k]), k
    for pc, pu in zip(oc.param_groups[0]["params"], ou.param_groups[0]["params"]):
        assert torch.equal(pc, pu)


def test_centering_lowers_top_sketch_eigenvalue_under_a_strong_mean():
    """Gradients = strong fixed mean + noise: the uncentered rank-k metric's top eigenvalue is
    inflated by the mean; centering removes it (known-positive check of the mechanism)."""
    means = {}

    def g_mean_noise(t, k, p):
        if k not in means:
            gen = torch.Generator().manual_seed(11 + k)
            means[k] = 5.0 * torch.randn(p.shape, generator=gen)
        gen = torch.Generator().manual_seed(1000 * t + k)
        return means[k] + torch.randn(p.shape, generator=gen)

    _, oc = _run(41, g_mean_noise, center_stats=True, lowrank_refresh_every=10)
    _, ou = _run(41, g_mean_noise, center_stats=False, lowrank_refresh_every=10)
    kc = oc.pair_state[0]["lrK_A"].max().item()
    ku = ou.pair_state[0]["lrK_A"].max().item()
    assert kc < 0.5 * ku, (kc, ku)
    assert all(torch.isfinite(p).all() for p in oc.param_groups[0]["params"])


def test_checkpoint_roundtrip_of_center_state(tmp_path):
    """Production save/load (build_optimizer -> save_checkpoint -> fresh optimizer -> load_checkpoint)
    restores gmean_A / gmean_B exactly, and the next step matches an uninterrupted run."""
    from lora_playground.optim import build_optimizer
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _PeftLikeWrapper, _ToyModel, _step_once

    def make(model):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3,
                               precond_method="gram_ns", cw_picard_iters=1, lowrank_rank=2,
                               lowrank_oversample=2, lowrank_refresh_every=2, cw_center_stats=True)

    torch.manual_seed(0)
    src = _PeftLikeWrapper(_ToyModel())
    so = make(src.inner)
    assert so.center_stats
    x, y = torch.randn(2, 8), torch.randn(2, 8)
    for _ in range(3):
        _step_once(src.inner, so, x, y)
    ck = ckpt_dir_for_step(tmp_path, step=3)
    save_checkpoint(ck, bare_model=src, optimizer=so, scheduler=None, step=3, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    torch.manual_seed(99)
    dst = _PeftLikeWrapper(_ToyModel())
    do = make(dst.inner)
    assert load_checkpoint(ck, bare_model=dst, optimizer=do, scheduler=None) is not None
    for i in so.pair_state:
        for k in ("gmean_A", "gmean_B"):
            assert torch.equal(so.pair_state[i][k], do.pair_state[i][k]), (i, k)
    _step_once(src.inner, so, x, y)
    _step_once(dst.inner, do, x, y)
    sp = dict(src.inner.named_parameters())
    for k, v in dst.inner.named_parameters():
        torch.testing.assert_close(v, sp[k], rtol=1e-6, atol=1e-7)

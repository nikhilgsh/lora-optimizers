"""CurvatureWhitenLoRA (kl-diag-polar-lora) with LoRA rank r above a factor's width.

When r > d_out, B's r x r Gram B^T P B has rank <= d_out; the damped r x r inverse square root then amplifies
the r - d_out null directions by ~1/sqrt(precond_delta) and, before the small-side computation, the A step
landed almost entirely in null(B) (measured 99.97% at d_in 2048, d_out 512, r 1024 from step 2 on, so the
useful part B dA was ~19x too small; with TF32 + torch.compile the same amplification went non-finite).
These tests pin the fixed behaviour on CPU in fp32 with the production flags of
scripts/sweep/sweep_protagonist_generic.sh. Bit-identity of the r <= d path to the pre-patch code was checked
against a copy of the pre-patch optim.py when the patch was written (r <= d sides take the unchanged lines).
"""
import torch
import torch.nn as nn

from lora_playground.optim import build_optimizer

PROD = dict(
    optimizer_type="kl-diag-polar-lora", beta1=0.9, curvature_beta=0.99, precond_refresh_every=10,
    precond_delta=1e-4, polar_method="polar_express", muon_ns_steps=8, cw_picard_iters=1, cw_nesterov=True,
    cw_metric_init="1e-12", precond_method="gram_ns", higham_iters=8)


class FakeLoRA(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})

    def forward(self, x):
        return x @ self.lora_A["default"].weight.T @ self.lora_B["default"].weight.T


def _setup(d_in, d_out, r, seed=0, scale=0.02):
    torch.manual_seed(seed)
    m = FakeLoRA(d_in, d_out, r)
    with torch.no_grad():
        m.lora_A["default"].weight.normal_(0, scale)
        m.lora_B["default"].weight.normal_(0, scale)
    return m, build_optimizer(m, lr=6e-3, **PROD)


def _grads(m, seed):
    g = torch.Generator().manual_seed(seed)
    A = m.lora_A["default"].weight
    x = torch.randn(512, A.shape[1], generator=g)
    y = torch.randn(512, m.lora_B["default"].weight.shape[0], generator=g)
    m.zero_grad()
    ((m(x) - y) ** 2).mean().backward()


def _null_fraction(B, dA):
    """Fraction of ||dA||_F^2 in null(B) (dA is r x d_in, B is d_out x r)."""
    U, S, Vh = torch.linalg.svd(B.double(), full_matrices=False)
    V = Vh[S > S.max() * 1e-6].T                       # r x rank: row space of B
    dA = dA.double()
    return 1.0 - (V.T @ dA).square().sum().item() / dA.square().sum().item()


def test_r_gt_dout_A_step_stays_in_range_of_B():
    m, opt = _setup(512, 128, 256)
    A, B = m.lora_A["default"].weight, m.lora_B["default"].weight
    for t in range(1, 6):
        _grads(m, t)
        A0, B0 = A.detach().clone(), B.detach().clone()
        opt.step()
        dA = A.detach() - A0
        assert torch.isfinite(A).all() and torch.isfinite(B).all()
        assert _null_fraction(B0, dA) < 1e-3, f"step {t}: A step leaks into null(B)"


def test_r_gt_d_finite_over_many_steps():
    for shape in ((512, 128, 256), (128, 512, 256), (96, 64, 128)):
        m, opt = _setup(*shape, seed=1)
        for t in range(20):
            _grads(m, 100 + t)
            opt.step()
        for p in m.parameters():
            assert torch.isfinite(p).all(), shape


def test_r_le_d_still_runs_and_moves():
    m, opt = _setup(256, 192, 32, seed=2)
    A0 = m.lora_A["default"].weight.detach().clone()
    for t in range(5):
        _grads(m, 200 + t)
        opt.step()
    A = m.lora_A["default"].weight
    assert torch.isfinite(A).all() and not torch.equal(A, A0)

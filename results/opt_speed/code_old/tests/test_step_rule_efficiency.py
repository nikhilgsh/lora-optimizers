"""CPU tests of the step rules and the tangent-hook JVP in scripts/diag/step_rule_efficiency.py."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts", "diag"))
sre = pytest.importorskip("step_rule_efficiency")

torch.manual_seed(0)
R, DIN, DOUT, K = 4, 12, 10, 3


def _orth(n, k, g):
    return torch.linalg.qr(torch.randn(n, k, generator=g, dtype=torch.float64))[0]


def _setup(nys=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(R, DIN, generator=g, dtype=torch.float64)
    B = torch.randn(DOUT, R, generator=g, dtype=torch.float64)
    DA = torch.rand(DIN, generator=g, dtype=torch.float64) + 0.2
    DB = torch.rand(DOUT, generator=g, dtype=torch.float64) + 0.2
    sA = (DA, _orth(DIN, K, g), torch.rand(K, generator=g, dtype=torch.float64) * 5 + 0.5) if nys else (DA, None, None)
    sB = (DB, _orth(DOUT, K, g), torch.rand(K, generator=g, dtype=torch.float64) * 5 + 0.5) if nys else (DB, None, None)
    MA = torch.randn(R, DIN, generator=g, dtype=torch.float64)
    MB = torch.randn(DOUT, R, generator=g, dtype=torch.float64)
    return A, B, sA, sB, MA, MB


def _cos(x, y):
    return ((x * y).sum() / (x.norm() * y.norm())).item()


def test_whitener_is_a_square_root_of_the_metric_inverse():
    A, B, sA, sB, _, _ = _setup()
    o = sre.SideOps(A, B, sA, sB, 1e-4)
    FA = o.zA(torch.eye(DIN, dtype=torch.float64))            # rows of I times F_A = F_A
    Qinv = torch.linalg.inv(sre.dense_metric(*sA))
    torch.testing.assert_close(FA @ FA.T, Qinv, rtol=1e-9, atol=1e-9)
    FB = o.zB(torch.eye(DOUT, dtype=torch.float64))
    torch.testing.assert_close(FB.T @ FB, torch.linalg.inv(sre.dense_metric(*sB)), rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(o.Qh @ o.Qh, Qinv, rtol=1e-8, atol=1e-8)


def test_metric_half_matches_dense():
    A, B, sA, sB, _, _ = _setup()
    torch.testing.assert_close(sre.metric_half(*sA, A, right=True), A @ sre.dense_metric(*sA) @ A.T)
    torch.testing.assert_close(sre.metric_half(*sB, B, right=False), B.T @ sre.dense_metric(*sB) @ B)


def test_reductions_between_rules():
    A, B, sA, sB, MA, MB = _setup(nys=False)
    o = sre.SideOps(A, B, sA, sB, 1e-4)
    d = lambda r: sre.direction(r, o, MA, MB)
    for x, y in zip(d("recipe"), d("diag")):                   # U = 0: Nyström recipe = diagonal rule
        torch.testing.assert_close(x, y)
    for x, y in zip(d("nom_rid"), d("nom_rid_f")):             # diagonal metric: F = D^-1/2 is symmetric
        torch.testing.assert_close(x, y, rtol=1e-8, atol=1e-10)
    A, B, sA, sB, MA, MB = _setup()
    o = sre.SideOps(A, B, sA, sB, 1e-4)
    o.set_gates(torch.ones(R, dtype=torch.float64), torch.ones(R, dtype=torch.float64))
    rec = sre.direction("recipe", o, MA, MB)
    for r in ("gate_pre", "gate_post"):                         # unit gates = the recipe
        for x, y in zip(sre.direction(r, o, MA, MB), rec):
            torch.testing.assert_close(x, y, rtol=1e-8, atol=1e-10)
    o.CBh = 3.0 * torch.eye(R, dtype=torch.float64)            # scalar r slots: whitened direction ∝ recipe
    o.CAh = 0.5 * torch.eye(R, dtype=torch.float64)
    for x, y in zip(sre.direction("rwhite", o, MA, MB), rec):
        assert _cos(x, y) > 1 - 1e-10
    # identity metric: recipe = muon
    I = (torch.ones(DIN, dtype=torch.float64), None, None)
    J = (torch.ones(DOUT, dtype=torch.float64), None, None)
    o = sre.SideOps(A, B, I, J, 1e-4)
    for x, y in zip(sre.direction("recipe", o, MA, MB), sre.direction("muon", o, MA, MB)):
        torch.testing.assert_close(x, y)


def test_gate_changes_post_msign_energy_and_unit_step():
    A, B, sA, sB, MA, MB = _setup()
    o = sre.SideOps(A, B, sA, sB, 1e-4)
    o.set_gates(torch.tensor([1.0, 1.0, 1e-3, 1e-3], dtype=torch.float64), torch.ones(R, dtype=torch.float64))
    WA, _ = sre.direction("gate_post", o, MA, MB)
    e = (o.EB.T @ (WA / o.qA)).square().sum(1)                 # energy per C_B eigendirection (before F_Aᵀ)
    assert e[2:].max() < 1e-4 * e[:2].min()
    for r in sre.RULES:
        dA, dB, hit = sre.unit_step(A.float(), B.float(), *(x.float() for x in sre.direction(r, o, MA, MB)), 1.0, 1.0)
        assert not hit
        assert abs((B.float() @ dA + dB @ A.float()).norm().item() - 1) < 1e-4
        assert (dA * MA.float()).sum() + (dB * MB.float()).sum() < 0          # descent against the fed gradient


def test_snr_gate_and_best_scale():
    g = torch.Generator().manual_seed(1)
    Kd, d = 400, 50
    mu = torch.zeros(2, d, dtype=torch.float64)
    mu[0] = 3.0 / d ** 0.5                                        # row 0: SNR = 9 (noise unit variance per coord, sum d)
    P = mu + torch.randn(Kd, 2, d, generator=g, dtype=torch.float64) / d ** 0.5
    gam, snr = sre.snr_gate(P)
    assert abs(snr[0].item() - 9) < 1.5 and snr[1].item() < 0.1
    assert gam[0] > 0.9 and gam[1] < 0.3
    D, eta = sre.best_scale(torch.tensor([-2.0, -4.0]), torch.tensor([1.0, 3.0]))
    assert abs(D.item() - 9 / 4) < 1e-12 and abs(eta.item() - 1.5) < 1e-12


def test_tangent_hook_jvp_matches_parameter_jvp():
    """A toy two-layer network with LoRA-style A/B Linears: the hook-injected tangent equals the parameter JVP, per
    batch element, and elements without a plan get zero tangent."""
    g = torch.Generator().manual_seed(2)

    class Lora(torch.nn.Module):
        def __init__(self, d, r):
            super().__init__()
            self.base = torch.nn.Linear(d, d, bias=False)
            self.lora_A = torch.nn.Linear(d, r, bias=False)
            self.lora_B = torch.nn.Linear(r, d, bias=False)

        def forward(self, x):
            return self.base(x) + self.lora_B(self.lora_A(x)) * 1.0

    d, r = 6, 2
    net = torch.nn.Sequential(Lora(d, r), torch.nn.Tanh(), Lora(d, r)).double()
    x = torch.randn(1, 5, d, generator=g, dtype=torch.float64)
    dA = torch.randn(r, d, generator=g, dtype=torch.float64)
    dB = torch.randn(d, r, generator=g, dtype=torch.float64)
    m0 = net[0]
    hooks = sre.TangentHooks({0: (m0.lora_A, m0.lora_B)})
    hooks.plan = {0: (torch.tensor([1]), dA[None], dB[None])}
    xs = x.expand(3, -1, -1).contiguous()

    def f(t):
        hooks.t = t
        return net(xs)
    t0 = torch.zeros(3, dtype=torch.float64)
    with torch.no_grad():
        _, dy = torch.func.jvp(f, (t0,), (torch.ones_like(t0),))
    hooks.remove()
    names = {"0.lora_A.weight": m0.lora_A.weight, "0.lora_B.weight": m0.lora_B.weight}

    def fp(a, b):
        return torch.func.functional_call(net, {"0.lora_A.weight": a, "0.lora_B.weight": b}, (x,))
    with torch.no_grad():
        _, ref = torch.func.jvp(fp, tuple(names.values()), (dA, dB))
    torch.testing.assert_close(dy[1], ref[0], rtol=1e-10, atol=1e-12)
    assert dy[0].abs().max() == 0 and dy[2].abs().max() == 0

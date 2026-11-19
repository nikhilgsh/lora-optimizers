"""CPU checks for lora_playground/balance_probe.py (float64).

1. Aligned synthetic pair with conditioners diagonal in the aligned bases: the measured per-direction gains equal
   the derivation's eta l rho exactly, the polar alignment is 1, the conditioners' off-diagonal mass and d-side leak
   are 0, the direction is reconstructed, and the first-order drift of tr Delta_1 equals sum_i (g_A - g_B).
2. Plain Muon flow on an aligned matrix-factorization toy conserves Delta_1 (and the probe's drift is 0); a
   conditioned step with mismatched gains moves tr Delta_1 by the probe's predicted drift to first order.
3. Random-rotation baseline: aligned factors have comm = 0 and top-k overlap 1; random factors have comm / comm_rand
   near 1 and overlap near k / r.
4. The rotation identity cos(polar(X M), polar(M)) = tr(polar(X P)) / r (docs/notes/lora_effective_schedule.md s7).
5. dimuon_conds reproduces the vendored DiMuon step direction; cw_conds (the CurvatureWhitenLoRA capture)
   reproduces kl-diag-polar-lora's and kl-lowrank-polar-lora's directions, and the capture leaves the step bitwise
   unchanged.
"""
import math

import pytest
import torch
import torch.nn as nn

from lora_playground import balance_probe as bp

F64 = torch.float64


def orth(n, k, g):
    Q, _ = torch.linalg.qr(torch.randn(n, k, generator=g, dtype=F64))
    return Q


def aligned_case(r=6, d_in=20, d_out=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    O, U, V = orth(r, r, g), orth(d_out, r, g), orth(d_in, r, g)
    sA = torch.linspace(3.0, 0.5, r, dtype=F64)
    sB = torch.linspace(2.0, 0.8, r, dtype=F64) * torch.tensor([1.0, 1.3, 0.7, 1.1, 0.9, 1.2][:r], dtype=F64)
    A = O @ torch.diag(sA) @ V.T
    B = U @ torch.diag(sB) @ O.T
    return g, O, U, V, sA, sB, A, B


def test_aligned_gains_match_derivation():
    r, d_in, d_out = 6, 20, 24
    g, O, U, V, sA, sB, A, B = aligned_case(r, d_in, d_out)
    lA = torch.rand(r, generator=g, dtype=F64) + 0.5
    rhoA = torch.rand(r, generator=g, dtype=F64) + 0.5
    lB = torch.rand(r, generator=g, dtype=F64) + 0.5
    rhoB = torch.rand(r, generator=g, dtype=F64) + 0.5
    PV = torch.eye(d_in, dtype=F64) - V @ V.T
    PU = torch.eye(d_out, dtype=F64) - U @ U.T
    LA = O @ torch.diag(lA) @ O.T
    RA = V @ torch.diag(rhoA) @ V.T + 0.7 * PV
    LB = U @ torch.diag(lB) @ U.T + 1.3 * PU
    RB = O @ torch.diag(rhoB) @ O.T
    mA = torch.rand(r, generator=g, dtype=F64) + 0.1
    mB = torch.rand(r, generator=g, dtype=F64) + 0.1
    MA = -O @ torch.diag(mA) @ V.T                     # momentum aligned with the factors (descent grows them)
    MB = -U @ torch.diag(mB) @ O.T
    ZA, ZB = LA @ MA @ RA, LB @ MB @ RB
    etaA, etaB = 0.01, 0.02
    dA = -etaA * LA @ bp.polar(ZA) @ RA
    dB = -etaB * LB @ bp.polar(ZB) @ RB
    out = bp.pair_probe(A, B, dA, dB, cond_A=bp.FactorCond(left=LA, right=RA, inner=ZA),
                        cond_B=bp.FactorCond(left=LB, right=RB, inner=ZB), per_direction=True)
    d = out["dir"]
    # the probe's directions are sorted by merged singular value; match each to the construction's index by sigma_A
    idx = [int(torch.argmin((sA - s).abs())) for s in torch.tensor(d["sigma_A"], dtype=F64)]
    assert sorted(idx) == list(range(r))
    for i, j in enumerate(idx):
        assert d["g_A"][i] == pytest.approx(etaA * lA[j] * rhoA[j], rel=1e-9)
        assert d["g_B"][i] == pytest.approx(etaB * lB[j] * rhoB[j], rel=1e-9)
        assert d["pred_A"][i] == pytest.approx(d["g_A"][i], rel=1e-9)
        assert d["pred_B"][i] == pytest.approx(d["g_B"][i], rel=1e-9)
        assert d["sigma_B"][i] == pytest.approx(float(sB[j]), rel=1e-9)
        assert d["align_A"][i] == pytest.approx(1.0, abs=1e-9)
        assert d["align_B"][i] == pytest.approx(1.0, abs=1e-9)
    for k in ("offdiag_r_A", "offdiag_d_A", "offdiag_r_B", "offdiag_d_B", "leak_d_A", "leak_d_B", "comm"):
        assert out[k] == pytest.approx(0.0, abs=1e-9), k
    assert out["recon_cos_A"] == pytest.approx(1.0, abs=1e-12)
    assert out["recon_cos_B"] == pytest.approx(1.0, abs=1e-12)
    assert out["gain_slope_A"] == pytest.approx(1.0, abs=1e-9)
    assert out["gain_corr_diff"] == pytest.approx(1.0, abs=1e-9)
    assert out["drift_fo"] == pytest.approx(out["drift_aligned"], rel=1e-9)
    assert out["drift_pred"] == pytest.approx(out["drift_fo"], rel=1e-9)
    assert out["tr_delta1"] == pytest.approx(float(sA.sum() - sB.sum()), rel=1e-12)
    # vector (coordinate-diagonal) conditioners: same result as the equivalent diagonal matrices
    vA, vR = torch.rand(r, generator=g, dtype=F64) + 0.5, torch.rand(d_in, generator=g, dtype=F64) + 0.5
    ZA2 = vA[:, None] * MA * vR[None, :]
    dA2 = -etaA * vA[:, None] * bp.polar(ZA2) * vR[None, :]
    o1 = bp.pair_probe(A, B, dA2, dB, cond_A=bp.FactorCond(left=vA, right=vR, inner=ZA2),
                       cond_B=bp.FactorCond(left=LB, right=RB, inner=ZB))
    o2 = bp.pair_probe(A, B, dA2, dB, cond_A=bp.FactorCond(left=torch.diag(vA), right=torch.diag(vR), inner=ZA2),
                       cond_B=bp.FactorCond(left=LB, right=RB, inner=ZB))
    for k in ("drift_pred", "gain_slope_A", "offdiag_r_A", "rot_cos_A", "mis_mean"):
        assert o1[k] == pytest.approx(o2[k], rel=1e-9, abs=1e-12), k
    assert o1["recon_cos_A"] == pytest.approx(1.0, abs=1e-12)


def test_muon_flow_conserves_delta1():
    """Matrix factorization 1/2 ||B A - T||^2 with T = U diag(t) V^T and aligned, unbalanced init. Plain Muon
    (dX = -eta polar(G_X)) moves every direction of both factors by the same eta, so Delta_1 is conserved."""
    r, d_in, d_out = 5, 12, 10
    g, O, U, V, sA, sB, A, B = aligned_case(r, d_in, d_out, seed=1)
    T = U @ torch.diag(torch.linspace(4.0, 2.0, r, dtype=F64)) @ V.T
    D0 = bp.psd_sqrt(A @ A.T) - bp.psd_sqrt(B.T @ B)
    loss0 = 0.5 * float((B @ A - T).norm() ** 2)
    eta = 1e-3
    for _ in range(200):
        R = B @ A - T
        GA, GB = B.T @ R, R @ A.T
        dA, dB = -eta * bp.polar(GA), -eta * bp.polar(GB)
        out = bp.pair_probe(A, B, dA, dB)
        assert abs(out["drift_fo"]) < 1e-12
        assert out["drift_pred"] == pytest.approx(0.0, abs=1e-12)
        A, B = A + dA, B + dB
    D1 = bp.psd_sqrt(A @ A.T) - bp.psd_sqrt(B.T @ B)
    assert float((D1 - D0).norm()) < 1e-9
    assert 0.5 * float((B @ A - T).norm() ** 2) < loss0


def test_mismatched_gains_drift_first_order():
    r, d_in, d_out = 5, 12, 10
    g, O, U, V, sA, sB, A, B = aligned_case(r, d_in, d_out, seed=2)
    l = torch.linspace(0.5, 2.0, r, dtype=F64)
    LA = O @ torch.diag(l) @ O.T                         # r-side conditioner on A only: gains mismatch
    MA = -O @ torch.diag(torch.ones(r, dtype=F64)) @ V.T
    MB = -U @ O.T
    ZA = LA @ MA
    eta = 1e-6
    dA, dB = -eta * LA @ bp.polar(ZA), -eta * bp.polar(MB)
    out = bp.pair_probe(A, B, dA, dB, cond_A=bp.FactorCond(left=LA, inner=ZA))
    t0 = float(torch.trace(bp.psd_sqrt(A @ A.T) - bp.psd_sqrt(B.T @ B)))
    t1 = float(torch.trace(bp.psd_sqrt((A + dA) @ (A + dA).T) - bp.psd_sqrt((B + dB).T @ (B + dB))))
    assert (t1 - t0) == pytest.approx(out["drift_pred"], rel=1e-5)
    assert out["drift_pred"] == pytest.approx(eta * float(l.sum() - r), rel=1e-9)
    # mismatch is all r side (A's l); d side contributes nothing
    assert out["mis_r_share"] == pytest.approx(1.0, abs=1e-9)
    assert out["mis_d_sd"] == pytest.approx(0.0, abs=1e-9)


def test_rotation_baseline():
    r = 16
    g, O, U, V, sA, sB, A, B = aligned_case(6, 20, 24)
    out = bp.pair_probe(A, B, 1e-3 * A, 1e-3 * B, ks=[2])
    assert out["comm"] == pytest.approx(0.0, abs=1e-10)
    assert out["comm_rand"] > 0.1
    g = torch.Generator().manual_seed(5)
    ratios, ovs = [], []
    for s in range(20):
        # anisotropic Grams with independent Haar eigenbases: AA^T and B^TB unrelated
        A = orth(r, r, g) @ (torch.linspace(2, 0.2, r, dtype=F64)[:, None] * orth(64, r, g).T)
        B = (orth(48, r, g) * torch.linspace(0.3, 3, r, dtype=F64)[None, :]) @ orth(r, r, g).T
        o = bp.pair_probe(A, B, 1e-3 * A, 1e-3 * B, ks=[4], seed=s)
        ratios.append(o["comm_ratio"])
        ovs.append(o["ov_4"])
    assert 0.6 < sum(ratios) / len(ratios) < 1.4
    assert abs(sum(ovs) / len(ovs) - 4 / r) < 0.15


def test_rotation_identity():
    g = torch.Generator().manual_seed(3)
    r, d = 6, 30
    M = torch.randn(r, d, generator=g, dtype=F64)
    Y = torch.randn(r, r, generator=g, dtype=F64)
    X = Y @ Y.T + 0.5 * torch.eye(r, dtype=F64)
    P = bp.psd_sqrt(M @ M.T)
    lhs = float((bp.polar(X @ M) * bp.polar(M)).sum()) / r
    assert lhs == pytest.approx(float(torch.trace(bp.polar(X @ P))) / r, abs=1e-12)
    out = bp.pair_probe(torch.randn(r, d, generator=g, dtype=F64), torch.randn(20, r, generator=g, dtype=F64),
                        -1e-3 * X @ bp.polar(X @ M), torch.zeros(20, r, dtype=F64),
                        cond_A=bp.FactorCond(left=X, inner=X @ M))
    assert out["rot_cos_A"] == pytest.approx(lhs, abs=1e-10)
    assert out["recon_cos_A"] == pytest.approx(1.0, abs=1e-12)


def test_dimuon_conds_reproduce_vendored_step():
    from lora_playground.third_party.dimuon import Dimuon
    g = torch.Generator().manual_seed(0)
    r, d_in, d_out = 4, 24, 20
    A = nn.Parameter(torch.randn(r, d_in, generator=g, dtype=F64))
    B = nn.Parameter(torch.randn(d_out, r, generator=g, dtype=F64) * 0.3)
    opt = Dimuon([A, B], lr=0.01, precision="fp64", state_dtype=F64, momentum_dtype=F64)
    for step in range(4):
        A.grad = torch.randn(r, d_in, generator=g, dtype=F64) * torch.linspace(3, 0.1, d_in, dtype=F64)
        B.grad = torch.randn(d_out, r, generator=g, dtype=F64)
        old = [opt.state[p]["momentum"].clone() if "momentum" in opt.state[p] else torch.zeros_like(p)
               for p in (A, B)]
        A0, B0 = A.detach().clone(), B.detach().clone()
        opt.step()
        mA = 0.9 * old[0] + 0.1 * A.grad
        mB = 0.9 * old[1] + 0.1 * B.grad
        cA, cB = bp.dimuon_conds(old[0], old[1], mA, mB, opt.damping)
        out = bp.pair_probe(A0, B0, A.detach() - A0, B.detach() - B0, cond_A=cA, cond_B=cB)
        # Polar Express (5 steps) is not the exact polar: the reconstruction is close, not exact
        assert out["recon_cos_A"] > 0.98 and out["recon_cos_B"] > 0.98, (step, out["recon_cos_A"], out["recon_cos_B"])


class _Lin(nn.Module):
    def __init__(self, d_in, d_out, r, g):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})
        with torch.no_grad():
            self.lora_A["default"].weight.copy_(torch.randn(r, d_in, generator=g) / math.sqrt(d_in))
            self.lora_B["default"].weight.copy_(torch.randn(d_out, r, generator=g) * 0.1)


class _Net(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.m1 = _Lin(32, 24, 4, g)
        self.m2 = _Lin(24, 40, 4, g)


_POLORA = ["--beta1", "0.9", "--curvature_beta", "0.99", "--precond_refresh_every", "10", "--precond_delta", "1e-4",
           "--polar_method", "polar_express", "--muon_ns_steps", "8", "--cw_picard_iters", "1", "--cw_nesterov",
           "--cw_metric_init", "1e-12", "--cw_rebalance_every", "0", "--precond_method", "gram_ns",
           "--higham_iters", "8"]
_LOWRANK = ["--lowrank_rank", "4", "--lowrank_oversample", "4", "--lowrank_refresh_every", "2",
            "--no-lowrank_live_spectrum", "--lowrank_stagger", "1", "--lowrank_innovation", "off",
            "--lowrank_state", "compact"]


def _cw_run(argv, capture_steps, n_steps=6):
    from lora_playground.train import build_optimizer_from_args, make_parser
    net = _Net()
    args = make_parser().parse_args(argv + ["--lr", "0.05", "--lora_r", "4", "--lora_alpha", "4",
                                            "--no-log_basic_diagnostics"])
    opt, _ = build_optimizer_from_args(args, net, args.optimizer, None, None)
    g = torch.Generator().manual_seed(7)
    probes = []
    for t in range(n_steps):
        opt.zero_grad(set_to_none=True)
        x = torch.randn(64, 32, generator=g) * torch.linspace(2, 0.2, 32)
        h = x @ torch.ones(32, 24) / 8 + x @ (net.m1.lora_B["default"].weight @ net.m1.lora_A["default"].weight).T
        y = h @ (net.m2.lora_B["default"].weight @ net.m2.lora_A["default"].weight).T
        (y.square().mean() + (y - 1).pow(3).mean().abs()).backward()
        due = t in capture_steps
        pre = [(m.lora_A["default"].weight.detach().clone(), m.lora_B["default"].weight.detach().clone())
               for m in (net.m1, net.m2)]
        if due:
            opt._balance_capture = {}
        opt.step()
        if due:
            for i, (m, (A0, B0)) in enumerate(zip((net.m1, net.m2), pre)):
                cA, cB = bp.cw_conds(opt._balance_capture[i])
                probes.append(bp.pair_probe(A0, B0, m.lora_A["default"].weight.detach() - A0,
                                            m.lora_B["default"].weight.detach() - B0, cond_A=cA, cond_B=cB))
            opt._balance_capture = None
    final = [p.detach().clone() for p in net.parameters()]
    return probes, final


@pytest.mark.parametrize("argv", [["--optimizer", "kl-diag-polar-lora"] + _POLORA,
                                  ["--optimizer", "kl-lowrank-polar-lora"] + _POLORA + _LOWRANK,
                                  ["--optimizer", "kl-diag-polar-lora", "--cw_merged_fro"] + _POLORA])
def test_cw_capture_reconstructs_and_is_passive(argv):
    probes, fin_on = _cw_run(argv, capture_steps={1, 3, 5})
    _, fin_off = _cw_run(argv, capture_steps=set())
    for a, b in zip(fin_on, fin_off):
        assert torch.equal(a, b), "capture changed the trajectory"
    for out in probes:
        # 8-step Polar Express in fp32: close to the exact polar, not equal
        assert out["recon_cos_A"] > 0.99 and out["recon_cos_B"] > 0.99, (out["recon_cos_A"], out["recon_cos_B"])


TOY_ARMS = ("dimuon", "dimuon_mfro", "nys", "nys_mfro", "muon_f", "muon_mfro")


def test_toy_runner_probe_is_passive():
    """The CE toy's batched runner with balance_fracs on every arm of the balance-probe runs: the trajectories equal
    the probe-off run bitwise, every probe record is complete, and the conditioners reproduce the applied step."""
    import os
    import sys
    toy = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "toy")
    sys.path.insert(0, toy)
    try:
        import lora_teacher_ce as ce
        import lora_teacher_ce_batched as tb
        import argparse
        ap = argparse.ArgumentParser()
        ce.add_args(ap)
        base = ap.parse_args([])
        base.__dict__.update(dict(N=480, d_in=16, d_h=16, V=32, r=4, kstar=4, k=4, oversample=4, n_eval=256,
                                  base_scale=1.0, delta_scale=0.3, T_ref=0, step_compile=False))
        lrs = dict(dimuon=0.03, dimuon_mfro=0.3, nys=0.3, nys_mfro=0.3, muon_f=0.03, muon_mfro=0.3)

        def cells(probe):
            return [tb.cell_namespace(base, opt=o, B=16, m=2, lr=lrs[o], seed=0, beta1=None,
                                      balance_fracs=[0.1, 0.5, 1.0] if probe else None) for o in TOY_ARMS]
        on = tb.run_batch(cells(True), "cpu", [0.5, 1.0])
        off = tb.run_batch(cells(False), "cpu", [0.5, 1.0])
    finally:
        sys.path.remove(toy)
    for a, b in zip(on, off):
        assert a["curve"] == b["curve"] and a["final"] == b["final"], a["opt"]
        recs = [p for p in a["probes"] if p["kind"] == "balance"]
        assert [p["step"] for p in recs] == [3, 15, 30], a["opt"]
        for p in recs:
            for s_ in ("m1", "m2"):
                q = p[s_]
                assert len(q["dir"]["g_A"]) == 4
                # muon_*: DiMuon at power 0, so the conditioners are ones and the inner matrix is the momentum
                assert q["recon_cos_A"] > 0.97 and q["recon_cos_B"] > 0.97, (a["opt"], s_, q["recon_cos_A"],
                                                                           q["recon_cos_B"])

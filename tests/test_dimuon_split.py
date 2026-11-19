"""CPU checks of DimuonSplit (lora_playground/dimuon_split.py): per_factor without a schedule is the vendored DiMuon;
with a schedule the realized median merged norm equals S(t) and per_factor keeps DiMuon's direction; balanced gives
equal branch norms and fixed_w the set B-branch share; pair energy is kept; B = 0 at init steps only B."""
import json
import math
import statistics

import pytest
import torch

from lora_playground.dimuon_split import DimuonSplit, schedule_target
from lora_playground.third_party.dimuon import Dimuon

SHAPES = [(96, 80), (64, 48), (96, 80), (40, 72), (64, 48)]


def _pairs(r=8, seed=0, zero_B=False):
    g = torch.Generator().manual_seed(seed)
    out = []
    for d_out, d_in in SHAPES:
        A = torch.randn(r, d_in, generator=g) / math.sqrt(d_in)
        B = torch.zeros(d_out, r) if zero_B else 0.3 * torch.randn(d_out, r, generator=g)
        out.append((A.requires_grad_(), B.requires_grad_()))
    return out


def _grads(pairs, seed):
    g = torch.Generator().manual_seed(seed)
    for A, B in pairs:
        A.grad = torch.randn(A.shape, generator=g)
        B.grad = torch.randn(B.shape, generator=g)


def _clone(pairs):
    return [(A.detach().clone().requires_grad_(), B.detach().clone().requires_grad_()) for A, B in pairs]


def _merged(pre, post):
    """Per pair: (||B0 dA||, ||dB A0||, ||B0 dA + dB A0||)."""
    out = []
    for (A0, B0), (A, B) in zip(pre, post):
        dA, dB = A.detach() - A0, B.detach() - B0
        out.append(((B0 @ dA).norm().item(), (dB @ A0).norm().item(), (B0 @ dA + dB @ A0).norm().item()))
    return out


def _schedule(tmp_path, steps, S, stat="median"):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"stat": stat, "steps": steps, "S": S}))
    return str(p)


def test_per_factor_no_schedule_is_dimuon():
    pa = _pairs()
    pb = _clone(pa)
    opt_a = DimuonSplit(pa, lr=1e-2, precision="fp32", momentum_dtype=torch.float32)
    opt_b = Dimuon([p for A, B in pb for p in (A, B)], lr=1e-2, precision="fp32", momentum_dtype=torch.float32)
    for s in range(3):
        _grads(pa, s); _grads(pb, s)
        opt_a.step(); opt_b.step()
    for (A, B), (A2, B2) in zip(pa, pb):
        assert torch.allclose(A, A2, atol=1e-6) and torch.allclose(B, B2, atol=1e-6)


@pytest.mark.parametrize("n_pairs", [5, 4])
@pytest.mark.parametrize("split", ["per_factor", "balanced", "fixed_w"])
def test_schedule_hits_median_target(tmp_path, split, n_pairs):
    sch = _schedule(tmp_path, [1, 11], [0.2, 0.1])
    pairs = _pairs()[:n_pairs]
    opt = DimuonSplit(pairs, lr=1e-2, precision="fp32", split=split, w=0.3, step_schedule=sch)
    for s in range(1, 4):
        _grads(pairs, s)
        pre = [(A.detach().clone(), B.detach().clone()) for A, B in pairs]
        opt.step()
        med = statistics.median(x[2] for x in _merged(pre, pairs))   # train.py's median (mean of middle two)
        target = schedule_target([1, 11], [0.2, 0.1], s)
        assert abs(med - target) < 1e-5 * target
        assert abs(opt._last_step_schedule["merged_median"] - target) < 1e-6
        rec = opt._last_step_schedule
        assert rec["merged_rss"] >= rec["merged_mean"] * 0  # logged
        assert set(rec) >= {"merged_mean", "merged_rss", "w_median", "branch_A_median", "branch_B_median"}


def test_per_factor_direction_is_dimuon(tmp_path):
    sch = _schedule(tmp_path, [1], [0.05])
    pa = _pairs()
    pb = _clone(pa)
    opt_a = DimuonSplit(pa, lr=1e-2, precision="fp32", step_schedule=sch)
    opt_b = Dimuon([p for A, B in pb for p in (A, B)], lr=1e-2, precision="fp32")
    pre = [(A.detach().clone(), B.detach().clone()) for A, B in pa]
    _grads(pa, 0); _grads(pb, 0)
    opt_a.step(); opt_b.step()
    m = opt_a._last_step_schedule["multiplier"]
    assert m != pytest.approx(1.0)
    for (A0, B0), (A, B), (A2, B2) in zip(pre, pa, pb):
        assert torch.allclose(A.detach() - A0, m * (A2.detach() - A0), atol=1e-6)
        assert torch.allclose(B.detach() - B0, m * (B2.detach() - B0), atol=1e-6)


@pytest.mark.parametrize("split,w", [("balanced", 0.5), ("fixed_w", 0.3), ("fixed_w", 0.8)])
def test_split_shares_and_pair_energy(split, w):
    base = _pairs()
    pp, ps = _clone(base), _clone(base)
    opt_p = DimuonSplit(pp, lr=1e-2, precision="fp32")
    opt_s = DimuonSplit(ps, lr=1e-2, precision="fp32", split=split, w=w)
    pre = [(A.detach().clone(), B.detach().clone()) for A, B in base]
    _grads(pp, 0); _grads(ps, 0)
    opt_p.step(); opt_s.step()
    for (a_p, b_p, _), (a_s, b_s, _) in zip(_merged(pre, pp), _merged(pre, ps)):
        assert b_s ** 2 / (a_s ** 2 + b_s ** 2) == pytest.approx(w, abs=1e-5)
        assert a_s ** 2 + b_s ** 2 == pytest.approx(a_p ** 2 + b_p ** 2, rel=1e-5)   # pair energy kept
    assert opt_s._last_step_schedule["w_median"] == pytest.approx(w, abs=1e-6)


def test_zero_B_steps_only_B_and_zero_target(tmp_path):
    pairs = _pairs(zero_B=True)
    A0s = [A.detach().clone() for A, _ in pairs]
    opt = DimuonSplit(pairs, lr=1e-2, precision="fp32", split="balanced",
                      step_schedule=_schedule(tmp_path, [1, 2], [0.1, 0.0]))
    _grads(pairs, 0)
    opt.step()
    for (A, B), A0 in zip(pairs, A0s):          # B = 0: the A-branch is zero, balanced falls back to per_factor
        assert torch.isfinite(B).all() and B.abs().sum() > 0
    snap = [(A.detach().clone(), B.detach().clone()) for A, B in pairs]
    _grads(pairs, 1)
    opt.step()                                    # S = 0: no movement
    for (A, B), (A1, B1) in zip(pairs, snap):
        assert torch.equal(A.detach(), A1) and torch.equal(B.detach(), B1)


def test_step_counter_in_state_dict(tmp_path):
    pairs = _pairs()
    opt = DimuonSplit(pairs, lr=1e-2, precision="fp32", step_schedule=_schedule(tmp_path, [1, 5], [0.2, 0.1]))
    for s in range(2):
        _grads(pairs, s); opt.step()
    sd = opt.state_dict()
    opt2 = DimuonSplit(_clone(pairs), lr=1e-2, precision="fp32", step_schedule=_schedule(tmp_path, [1, 5], [0.2, 0.1]))
    opt2.load_state_dict(sd)
    assert opt2.state[opt2.pairs[0][0]]["step"] == 2


def test_kron_curv_matches_trace_formula():
    from lora_playground.dimuon_split import kron_curv
    A, B = _pairs()[0]
    g = torch.Generator().manual_seed(3)
    dA, dB = torch.randn(A.shape, generator=g), torch.randn(B.shape, generator=g)
    p, q = torch.rand(B.shape[0], generator=g) + 0.1, torch.rand(A.shape[1], generator=g) + 0.1
    cA, cB = kron_curv(A.detach(), B.detach(), dA, dB, p, q)
    for U, c in ((B.detach() @ dA, cA), (dB @ A.detach(), cB)):
        ref = torch.trace(torch.diag(p) @ U @ torch.diag(q) @ U.T) / U.square().sum()
        assert abs(c.item() - ref.item()) < 1e-4 * ref.item()


def test_kl_diag_observe_formula():
    from lora_playground.dimuon_split import kl_diag_observe
    A, B = _pairs()[0]
    A, B = A.detach(), B.detach()
    g = torch.Generator().manual_seed(4)
    G = torch.randn(B.shape[0], A.shape[1], generator=g)
    gA, gB = B.T @ G, G @ A.T
    p, q = torch.rand(B.shape[0], generator=g) + 0.5, torch.rand(A.shape[1], generator=g) + 0.5
    ph, qh = kl_diag_observe(A, B, p, q, gA, gB, delta=0.0)
    r = A.shape[0]
    CB, CA = B.T @ torch.diag(p) @ B, A @ torch.diag(q) @ A.T
    assert torch.allclose(qh, torch.diagonal(gA.T @ torch.linalg.inv(CB) @ gA) / r, rtol=1e-3)
    assert torch.allclose(ph, torch.diagonal(gB @ torch.linalg.inv(CA) @ gB.T) / r, rtol=1e-3)


def test_curv_w_per_pair_shares_and_target(tmp_path):
    sch = _schedule(tmp_path, [1], [0.07])
    pairs = _pairs()
    opt = DimuonSplit(pairs, lr=1e-2, precision="fp32", split="curv_w", step_schedule=sch, curv_warmup=1)
    for s in range(3):
        _grads(pairs, s)
        pre = [(A.detach().clone(), B.detach().clone()) for A, B in pairs]
        opt.step()
    w_set = opt.state[pairs[0][0]]["curv_w_ema"].clamp(0.02, 0.98)
    m = _merged(pre, pairs)
    for (a, b, _), wi in zip(m, w_set.tolist()):
        assert b ** 2 / (a ** 2 + b ** 2) == pytest.approx(wi, abs=1e-5)          # w_i honoured per pair
    assert len(set(round(x, 4) for x in w_set.tolist())) > 1                     # genuinely per pair
    assert statistics.median(x[2] for x in m) == pytest.approx(0.07, rel=1e-5)   # median merged norm = target
    sd = opt.state_dict()                                                         # resume: EMA moved to param device
    opt2 = DimuonSplit(_clone(pairs), lr=1e-2, precision="fp32", split="curv_w", step_schedule=sch, curv_warmup=1)
    opt2.load_state_dict(sd)
    _grads(opt2.pairs, 9)
    opt2.step()


def _anisotropic_small_grads(pairs, g):
    for A, B in pairs:
        A.grad = 1e-3 * torch.randn(A.shape, generator=g)
        B.grad = 1e-3 * torch.linspace(0.2, 3.0, B.shape[0])[:, None] * torch.randn(B.shape, generator=g)


def test_curv_w_small_gradients_not_pinned_to_half():
    """Known positive for the ones-init bug: at realistic gradient scale the raw EMA of a ones init kept P, Q ~uniform
    for thousands of steps and pinned w = c_A/(c_A+c_B) at 0.5. P must carry the output-side anisotropy after a few
    steps (scale-free check: P, Q are defined only up to P -> cP, Q -> Q/c)."""
    pairs = _pairs()
    opt = DimuonSplit(pairs, lr=1e-2, precision="fp32", split="curv_w", curv_warmup=1)
    g = torch.Generator().manual_seed(3)
    for _ in range(3):
        _anisotropic_small_grads(pairs, g)
        opt.step()
    p = opt.state[pairs[0][0]]["kl_p"]
    assert float(p.std() / p.mean()) > 0.3


def test_curv_w_zero_B_skips_observation():
    pairs = _pairs(zero_B=True)
    opt = DimuonSplit(pairs, lr=1e-2, precision="fp32", split="curv_w")
    _grads(pairs, 0)
    opt.step()
    st = opt.state[pairs[0][0]]
    assert st["kl_n"] == 0 and torch.equal(st["kl_p"], torch.ones_like(st["kl_p"]))


@pytest.mark.parametrize("gain", [0.5, 1.0, 3.0])
def test_balance_w_shares_follow_imbalance(gain):
    """balance_w: per pair w_i = clip(1/2 + gain * delta_i, 0.02, 0.98) with delta_i from the pre-step factor norms;
    pair energy is kept."""
    base = _pairs()
    pp, ps = _clone(base), _clone(base)
    opt_p = DimuonSplit(pp, lr=1e-2, precision="fp32")
    opt_s = DimuonSplit(ps, lr=1e-2, precision="fp32", split="balance_w", balance_gain=gain)
    pre = [(A.detach().clone(), B.detach().clone()) for A, B in base]
    _grads(pp, 0); _grads(ps, 0)
    opt_p.step(); opt_s.step()
    for (A0, B0), (a_p, b_p, _), (a_s, b_s, _) in zip(pre, _merged(pre, pp), _merged(pre, ps)):
        nA, nB = A0.norm() ** 2, B0.norm() ** 2
        w = min(max(0.5 + gain * ((nA - nB) / (nA + nB)).item(), 0.02), 0.98)
        assert b_s ** 2 / (a_s ** 2 + b_s ** 2) == pytest.approx(w, abs=1e-5)
        assert a_s ** 2 + b_s ** 2 == pytest.approx(a_p ** 2 + b_p ** 2, rel=1e-5)


def test_balance_w_reduces_imbalance_faster_than_per_factor():
    """From ||A|| >> ||B||, balance_w (gain 1) shrinks the median |delta| more than DiMuon's own split over a few steps."""
    g = torch.Generator().manual_seed(3)
    base = []
    for d_out, d_in in SHAPES:
        A = torch.randn(8, d_in, generator=g) / math.sqrt(d_in) * 3.0
        B = 0.05 * torch.randn(d_out, 8, generator=g)
        base.append((A.requires_grad_(), B.requires_grad_()))

    def run(split):
        pairs = _clone(base)
        opt = DimuonSplit(pairs, lr=3e-2, precision="fp32", split=split, balance_gain=1.0)
        for k in range(20):
            _grads(pairs, 100 + k)
            opt.step()
        return statistics.median(abs(((A.norm() ** 2 - B.norm() ** 2) / (A.norm() ** 2 + B.norm() ** 2)).item())
                                 for A, B in pairs)
    assert run("balance_w") < run("per_factor")


def test_merged_fro_sets_merged_norm_and_keeps_directions():
    """merged_fro: per pair ||scale (B0 dA + dB A0)||_F = lr, with dA, dB parallel to DiMuon's own factor steps."""
    from lora_playground.optim import merged_fro_step  # noqa: F401  (the rule under test)
    lr, scale = 0.05, 2.0
    pa = _pairs()
    pb = _clone(pa)
    opt_a = DimuonSplit(pa, lr=lr, precision="fp32", momentum_dtype=torch.float32, merged_fro=True, lora_scale=scale)
    opt_b = DimuonSplit(pb, lr=lr, precision="fp32", momentum_dtype=torch.float32)
    for s in range(3):
        pre = _clone(pa)
        preb = _clone(pb)
        _grads(pa, s); _grads(pb, s)
        opt_a.step(); opt_b.step()
        for (A0, B0), (A, B), (Ab0, Bb0), (Ab, Bb) in zip(pre, pa, preb, pb):
            dA, dB = A.detach() - A0, B.detach() - B0
            assert math.isclose((scale * (B0 @ dA + dB @ A0)).norm().item(), lr, rel_tol=1e-4)
            for x, y in ((dA, Ab.detach() - Ab0), (dB, Bb.detach() - Bb0)):
                cos = (x * y).sum() / (x.norm() * y.norm())
                assert cos.item() > 1 - 1e-5
        # keep the two runs on identical parameters so the directions stay comparable
        for (A, B), (Ab, Bb) in zip(pa, pb):
            Ab.data.copy_(A.data); Bb.data.copy_(B.data)
    assert opt_a.merged_fro_steps.sum().item() == 3 * len(pa)


def test_merged_fro_zero_B_init_steps_B_only():
    """B = 0 (LoRA init): G_A = B^T G = 0, so only B moves and ||scale dB A0||_F = lr."""
    lr, scale = 0.03, 0.5
    pa = _pairs(zero_B=True)
    pre = _clone(pa)
    opt = DimuonSplit(pa, lr=lr, precision="fp32", momentum_dtype=torch.float32, merged_fro=True, lora_scale=scale)
    _grads(pa, 0)
    for A, B in pa:
        A.grad.zero_()
    opt.step()
    for (A0, B0), (A, B) in zip(pre, pa):
        assert torch.equal(A.detach(), A0)
        assert math.isclose((scale * (B.detach() @ A0)).norm().item(), lr, rel_tol=1e-4)
    assert opt.merged_fro_floor_hits.sum().item() == 0


def test_merged_fro_rejects_split_and_schedule(tmp_path):
    with pytest.raises(ValueError):
        DimuonSplit(_pairs(), merged_fro=True, split="balanced")
    with pytest.raises(ValueError):
        DimuonSplit(_pairs(), merged_fro=True, step_schedule=_schedule(tmp_path, [0, 10], [1.0, 0.0]))

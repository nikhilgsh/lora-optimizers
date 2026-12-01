"""damped_placement (LowRankCurvatureWhitenLoRA): polon's d-side metric T̂ = D^1/2 R̂ D^1/2 damped to
(T̂ + θ̃ I)^-1 ("raw") or (T̂ + θ' D)^-1 ("whitened"), θ̃ from `damping_theta` (rules boundary / fixed / spectral).

Checks: the raw factor S (S Sᵀ = the applied inverse metric) against a dense fp64 (T̂ + θ̃ I)^-1, including θ̃/δ = 1e4;
θ̃ -> 0 recovers polon's metric; the whitened placement equals the K shift; flags off (and damped runs before their
first refresh) are bitwise polon; the q ≡ 0 guard; the boundary formula against a hand computation; the window
bookkeeping (ρ_p, N_tok, lr sum) at a real refresh; checkpoint round trip.
"""
import math

import pytest
import torch
from torch import nn

from lora_playground.optim import (LowRankCurvatureWhitenLoRA as LR, damping_theta, ema_nesterov_noise_factor,
                                   EULER_GAMMA)

PROD = dict(kl_coupled=True, soap_v=False, diag_metric=True, use_polar=True, cw_nesterov=True,
            precond_method="gram_ns", cw_picard_iters=1, precond="one-sided", cw_merged_fro=True, delta=1e-4)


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


def _make(zero_B=False, **kw):
    torch.manual_seed(0)
    m = Tiny()
    for name, p in m.named_parameters():
        nn.init.normal_(p, std=0.3)
        if zero_B and "lora_B" in name:
            nn.init.zeros_(p)
    kw.setdefault("lowrank_state", "fp32")
    opt = LR(m, lr=1e-2, **PROD, lowrank_rank=3, lowrank_oversample=2, **kw)
    if getattr(opt, "_dmp_on", False):
        opt.damped_lr_sum = 1e-2 * 50
    return m, opt


def _run(m, opt, steps, n_tok=64.0):
    t0 = int(opt.pair_state[0]["step"])
    for t in range(t0 + 1, t0 + steps + 1):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        if getattr(opt, "_dmp_on", False):
            opt.damped_observe_tokens(n_tok)
        opt.step()
    return m, opt


def _constructed(opt, side="A", K=(40.0, 1e-3, 0.3), theta=None):
    """Pair 0's `side`: a diagonal over 3 decades, an orthonormal rank-3 part, Q (or P) = Dw so the live D is the
    refresh's; then the sync forms θ̃ (fixed rule) and the factor as after a refresh."""
    s = opt._lr_store[((24, 20), side)]
    d, k = s["Dw"].shape[1], s["K"].shape[1]
    g = torch.Generator().manual_seed(7)
    Dw = torch.logspace(-3, 0, d)[torch.randperm(d, generator=g)] * 2.5
    U = torch.linalg.qr(torch.randn(d, k, generator=g))[0]
    s["U"][0].copy_(U)
    s["K"][0].copy_(torch.tensor(K))
    s["Dw"][0].copy_(Dw)
    opt.pair_state[0]["Q" if side == "A" else "P"].copy_(Dw)
    opt.pair_state[0]["P" if side == "A" else "Q"].fill_(1.0)
    s["nref"][0] += 1
    s["Xlw"][0] = 1.0
    opt._dmp_sync()
    return s, Dw.double(), U.double(), torch.tensor(K, dtype=torch.float64)


def _that(Dw, U, K, delta):
    D = Dw / Dw.max() + delta
    R = torch.eye(len(D), dtype=torch.float64) + (U * (K - 1)) @ U.T
    return D.sqrt()[:, None] * R * D.sqrt()[None]


def _factor(opt, side):
    """The step's d-side factor S on pair 0, S = D_eff^-1/2 N (N = I + V C Vᵀ, the rank-k root `_lowrank_isqrt`
    applies), from polon's own apply functions, in fp64: the step whitens by S (A: on the right; B: Sᵀ on the left)."""
    idxs = [0]
    x = opt.pair_state[0]["Q" if side == "A" else "P"].unsqueeze(0)
    Dm = opt._rdinv_side(idxs, side, x)[0].double()         # D_eff^-1/2
    lr = opt._lowrank_group(idxs)
    opt._lr_cache = {}
    N = opt._lowrank_isqrt({side: tuple(t[:1] for t in lr[side])}, side, torch.eye(len(Dm)).unsqueeze(0))[0].double()
    return Dm[:, None] * N


def _whiten_err(S, M):
    """‖Sᵀ M S - I‖₂: 0 iff S Sᵀ = M^-1 (S a factor of the inverse metric)."""
    E = S.T @ M @ S
    return torch.linalg.matrix_norm(E - torch.eye(len(E), dtype=E.dtype), 2).item()


# fp32 accuracy of polon's OWN factor on `_constructed` (K down to 1e-3, D over 3 decades, δ = 1e-4): ‖SᵀMS - I‖₂ =
# 1.2e-4 (A) and 3.2e-4 (B), measured by test_theta_to_zero_recovers_polon; the damped factor must be as accurate.
WHITEN_TOL = 5e-4


@pytest.mark.parametrize("side", ["A", "B"])
@pytest.mark.parametrize("ratio", [1.0, 120.0, 1e4])
def test_raw_factor_matches_dense_inverse(side, ratio):
    """S Sᵀ = (T̂ + θ̃ I)^-1 against a dense fp64 T̂ + θ̃ I at θ̃/δ in {1, 120, 1e4}: 120 is the proposal's median, 1e4
    above its q90 (Λ reaches 1 + θ̃/δ = 1e4 on the smallest-D coordinates)."""
    m, opt = _make(lowrank_refresh_every=10 ** 9, damped_placement="raw", damped_theta_rule="fixed",
                   damped_theta_value=ratio * 1e-4)
    _run(m, opt, 1)
    s, Dw, U, K = _constructed(opt, side)
    th = ratio * 1e-4
    assert abs(float(s["Xth"][0]) / th - 1) < 1e-6 and opt._dmp_active[id(s)]
    ref_m = _that(Dw, U, K, 1e-4) + th * torch.eye(len(Dw), dtype=torch.float64)
    assert _whiten_err(_factor(opt, side), ref_m) < WHITEN_TOL
    # the realized metric (diagnostics) is the damped one too
    dense = opt.realized_dside_metric(0, side)
    assert ((dense - ref_m).norm() / ref_m.norm()) < 1e-5


@pytest.mark.parametrize("side", ["A", "B"])
def test_theta_to_zero_recovers_polon(side):
    """θ̃ -> 0: the damped factor whitens polon's metric D^1/2 R̂ D^1/2 as accurately as polon's own factor does."""
    m, opt = _make(lowrank_refresh_every=10 ** 9, damped_placement="raw", damped_theta_rule="fixed",
                   damped_theta_value=1e-12)
    _run(m, opt, 1)
    s, Dw, U, K = _constructed(opt, side)
    m0, o0 = _make(lowrank_refresh_every=10 ** 9)          # polon on the same U, K, Dw, Q / P
    _run(m0, o0, 1)
    s0 = o0._lr_store[((24, 20), side)]
    for key in ("U", "K", "Dw"):
        s0[key][0].copy_(s[key][0])
    for key in ("Q", "P"):
        o0.pair_state[0][key].copy_(opt.pair_state[0][key])
    M = _that(Dw, U, K, 1e-4)
    e_polon, e_damped = _whiten_err(_factor(o0, side), M), _whiten_err(_factor(opt, side), M)
    assert e_polon < WHITEN_TOL and e_damped < WHITEN_TOL, (e_polon, e_damped)
    # the realized metrics agree (the representation, free of the root's fp32 error)
    a, b = opt.realized_dside_metric(0, side), o0.realized_dside_metric(0, side)
    assert ((a - b).norm() / b.norm()) < 1e-6


@pytest.mark.parametrize("side", ["A", "B"])
def test_whitened_is_the_K_shift(side):
    """Whitened: the applied metric is D^1/2 (R̂ + θ' I) D^1/2 up to the scalar 1 + θ', with θ' = θ̃ d / tr D_r, i.e.
    polon with K -> (K + θ')/(1 + θ')."""
    m, opt = _make(lowrank_refresh_every=10 ** 9, damped_placement="whitened", damped_theta_rule="fixed",
                   damped_theta_value=0.05)
    _run(m, opt, 1)
    s, Dw, U, K = _constructed(opt, side)
    D = Dw / Dw.max() + 1e-4
    thp = 0.05 * len(D) / D.sum()
    torch.testing.assert_close(s["Xw"][0].double(), thp, rtol=1e-6, atol=0)
    dense = opt.realized_dside_metric(0, side)
    ref = (_that(Dw, U, K, 1e-4) + thp * torch.diag(D)) / (1 + thp)
    assert ((dense - ref).norm() / ref.norm()) < 1e-6
    _, Up, Kp = opt.applied_dside_factors(0, side)
    torch.testing.assert_close(Kp.double(), (K + thp) / (1 + thp), rtol=1e-6, atol=0)
    assert _whiten_err(_factor(opt, side), ref) < WHITEN_TOL


@pytest.mark.parametrize("placement", ["raw", "whitened"])
@pytest.mark.parametrize("state", ["fp32", "compact"])
def test_bitwise_polon_off_and_before_first_refresh(placement, state):
    """Flag off is polon's step bitwise and adds no state; a damped run is bitwise polon through its first refresh
    step (θ̃ = 0 until a refresh closes a window) and differs after it."""
    m0, o0 = _make(lowrank_refresh_every=4, lowrank_state=state)
    m1, o1 = _make(lowrank_refresh_every=4, lowrank_state=state, damped_placement="off")
    m2, o2 = _make(lowrank_refresh_every=4, lowrank_state=state, damped_placement=placement,
                   damped_theta_rule="fixed", damped_theta_value=0.01)
    for _ in range(4):
        _run(m0, o0, 1), _run(m1, o1, 1), _run(m2, o2, 1)
        for a, b, c in zip(m0.parameters(), m1.parameters(), m2.parameters()):
            assert torch.equal(a, b) and torch.equal(a, c)
    assert not any(k.startswith("lrX") for st in o1.pair_state.values() for k in st)
    assert o2._dmp_first == 4 and any(o2._dmp_active.values())
    _run(m0, o0, 1), _run(m2, o2, 1)
    assert any(not torch.equal(a, c) for a, c in zip(m0.parameters(), m2.parameters()))
    assert all(torch.isfinite(p).all() for p in m2.parameters())


def test_q_zero_guard_at_init():
    """B = 0 at init: the A side's gradient Bᵀ G is 0, q ≡ 0 (only the init fill). θ̃ = 0 there for every rule (no
    0/0), the step is finite and polon's. Also a side with a window but q ≡ 0 later stays undamped."""
    m, opt = _make(zero_B=True, lowrank_refresh_every=10 ** 9, damped_placement="raw")
    m0, o0 = _make(zero_B=True, lowrank_refresh_every=10 ** 9)
    t0 = 1
    for o, mm in ((opt, m), (o0, m0)):
        g = torch.Generator().manual_seed(5)
        for name, p in mm.named_parameters():
            p.grad = torch.randn(p.shape, generator=g)
        if o is opt:
            o.damped_observe_tokens(64.0)
        o.step()
    for a, b in zip(m.parameters(), m0.parameters()):
        assert torch.equal(a, b) and torch.isfinite(a).all()
    # force a refresh with Q at its init fill (q ≡ 0 on the A side): the rule must return 0, not NaN / inf
    for st in opt.pair_state.values():
        st["Q"].fill_(float(opt._metric_init_eps) * opt.curvature_beta ** int(opt.pair_state[0]["step"]))
    for rule_kw in ({}, ):
        s = opt._lr_store[((24, 20), "A")]
        s["nref"] += 1
        opt._dmp_sync()
        assert torch.equal(s["Xth"], torch.zeros_like(s["Xth"]))
        assert torch.equal(s["XLh"], torch.ones_like(s["XLh"]))
    _, st = opt._dmp_side_stats([0], [0], "A", int(opt.pair_state[0]["step"]))
    for rule, kw in (("boundary", {}), ("fixed", {"value": 0.1}), ("spectral", {"G": 0.15})):
        st["rho"] = torch.ones(1)
        th, th0 = damping_theta(st, 1e-2, {"lr_sum": 1.0}, 64.0, rule=rule, nu=0.07, **kw)
        assert th.item() == 0.0 and th0.item() == 0.0, rule


def test_boundary_formula_by_hand():
    """θ₀ = (r/N_tok) √(ν tr T/(ln d + γ)) / S, S = ρ_p Σ η, θ̃ = θ₀ / max_j T_jj, against plain-python arithmetic."""
    trT, Tmax, d, r = 3.7e-3, 2.1e-5, 2048, 256
    rho, lr_sum, n_tok, beta = 0.63, 0.12 * 9000 / 2, 23456.0, 0.9
    nu = ema_nesterov_noise_factor(beta)
    assert abs(nu - 0.0706) < 5e-4
    S = rho * lr_sum
    th0 = (r / n_tok) * math.sqrt(nu * trT / (math.log(d) + 0.5772156649015329)) / S
    st = {"trT": torch.tensor([trT, 0.0]), "Tmax": torch.tensor([Tmax, Tmax]), "d": d, "r": r,
          "rho": torch.tensor([rho, rho])}
    th, t0 = damping_theta(st, 0.1, {"lr_sum": lr_sum}, n_tok, rule="boundary", nu=nu)
    assert abs(t0[0].item() / th0 - 1) < 1e-6 and abs(th[0].item() / (th0 / Tmax) - 1) < 1e-6
    assert th[1].item() == 0.0                                       # tr T = 0
    st["rho"] = torch.tensor([0.0, rho])                             # empty window: undefined S -> 0
    th, _ = damping_theta(st, 0.1, {"lr_sum": lr_sum}, n_tok, rule="boundary", nu=nu)
    assert th[0].item() == 0.0
    th, _ = damping_theta(st, 0.1, {"lr_sum": lr_sum}, n_tok, rule="spectral", G=0.15, nu=nu)
    assert abs(th[1].item() - 0.15 / math.sqrt(d) * 0.0) < 1e-12
    assert EULER_GAMMA == pytest.approx(0.5772156649015329)


def test_boundary_inputs_at_a_real_refresh():
    """The sync's inputs on a short run: ρ_p = Σ s_p / Σ η over the window (the merged rule's s), N_tok the running
    mean of the observed counts, tr T and max T_jj from Q with the r factor and bias correction; θ̃ matches the formula
    recomputed from those, and the window restarts."""
    m, opt = _make(lowrank_refresh_every=5, damped_placement="raw")
    s_hist = []
    orig = opt._dmp_accum

    def spy(idxs, s_m, lr):
        if tuple(idxs) == tuple(opt._pair_groups()[next(iter(opt._pair_groups()))]):
            s_hist.append((s_m.clone(), float(lr)))
        return orig(idxs, s_m, lr)
    opt._dmp_accum = spy
    toks = [50.0, 70.0, 64.0, 60.0, 66.0]
    for t, n in enumerate(toks):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        opt.damped_observe_tokens(n)
        if t == len(toks) - 1:
            Qpre = None
        opt.step()
    rec = opt.damped_pop_log()
    assert len(rec) == 1 and rec[0]["step"] == 5 and opt._dmp_first == 5
    assert rec[0]["n_tok"] == pytest.approx(sum(toks) / len(toks))
    gk = next(iter(opt._pair_groups()))
    idxs = opt._pair_groups()[gk]
    i0 = idxs[0]
    rho = sum(sm[0].item() for sm, _ in s_hist) / sum(lr for _, lr in s_hist)
    q = opt.pair_state[i0]["Q"].double()
    cb, t = opt.curvature_beta, 5
    init = float(opt._metric_init_eps) * cb ** t
    r = opt.pairs[i0][0].shape[0]
    trT = r * (q - init).clamp_min(0).sum().item() / (1 - cb ** t)
    Tmax = r * q.max().item() / (1 - cb ** t)
    d = q.numel()
    th0 = (r / (sum(toks) / len(toks))) * math.sqrt(opt._dmp_nu * trT / (math.log(d) + EULER_GAMMA)) \
        / (rho * opt.damped_lr_sum)
    side_rec = [x for x in rec[0]["sides"] if x["pair"] == opt._dmp_names[i0] and x["side"] == "A"][0]
    assert side_rec["rho"] == pytest.approx(rho, rel=1e-5)
    assert side_rec["theta0"] == pytest.approx(th0, rel=1e-4)
    assert side_rec["theta"] == pytest.approx(th0 / Tmax, rel=1e-4)
    s = opt._lr_store[(gk, "A")]
    assert torch.equal(s["Xlw"], torch.zeros_like(s["Xlw"])) and torch.equal(s["Xn"], s["nref"])


def test_checkpoint_round_trip_keeps_the_damped_state():
    """The damped state lives in pair_state (lrX*_<side>) and a resumed run continues bitwise."""
    m, opt = _make(lowrank_refresh_every=3, damped_placement="raw")
    _run(m, opt, 4)
    keys = sorted(k for k in opt.pair_state[0] if k.startswith("lrX"))
    assert keys == sorted(f"lr{n}_{sd}" for n in ("Xth", "Xt0", "Xn", "Xsw", "Xlw", "XLh", "XC") for sd in "AB")
    snap_p = [p.detach().clone() for p in m.parameters()]
    snap_s = {i: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
              for i, st in opt.pair_state.items()}
    _run(m, opt, 3)
    ref = [p.detach().clone() for p in m.parameters()]
    m2, o2 = _make(lowrank_refresh_every=3, damped_placement="raw")
    with torch.no_grad():
        for p, q in zip(m2.parameters(), snap_p):
            p.copy_(q)
    for i, st in snap_s.items():
        for k, v in st.items():
            if torch.is_tensor(o2.pair_state[i].get(k)):
                o2.pair_state[i][k].copy_(v)
            else:
                o2.pair_state[i][k] = v
    o2._dmp_tok = list(opt._dmp_tok)
    o2._dmp_tok[1] -= 3
    o2._dmp_tok[0] -= 3 * 64.0
    o2.after_checkpoint_load()
    _run(m2, o2, 3)
    for a, b in zip(m2.parameters(), ref):
        assert torch.equal(a, b)


def test_bad_configs_raise():
    with pytest.raises(ValueError, match="damped_placement"):
        _make(damped_placement="bogus")
    with pytest.raises(ValueError, match="fixed"):
        _make(damped_placement="raw", damped_theta_rule="fixed")
    with pytest.raises(ValueError, match="lowrank_floor_ref"):
        _make(damped_placement="raw", lowrank_floor_ref="lambda_max")
    with pytest.raises(ValueError, match="need damped_placement"):
        _make(damped_theta_value=0.1)


@pytest.mark.parametrize("steps", [1, 7])
def test_trace_units_match_the_scorer_side_moments(steps):
    """tr T is the trace of the ROW-SUMMED second moment, the offline scorer's SideMoments (Σ_b x_bᵀ x_b / n over the
    side's gradient rows x = g_A, or g_Bᵀ; lora_playground.metric_score_full.SideMoments), not polon's row mean q:
    with the same gradient every step, the bias-corrected EMA equals that moment exactly, so tr T = ‖x‖_F² and
    max_j T_jj = max_j Σ_rows x_ij² (polon's q is 1/r of these; taking Σ q would put θ̃ √r too high)."""
    m, opt = _make(lowrank_refresh_every=10 ** 9, damped_placement="raw", damped_theta_rule="fixed",
                   damped_theta_value=0.0)
    g = torch.Generator().manual_seed(3)
    grads = {n: torch.randn(p.shape, generator=g) for n, p in m.named_parameters()}
    for _ in range(steps):
        for n, p in m.named_parameters():
            p.grad = grads[n].clone()
        opt.step()
    t = int(opt.pair_state[0]["step"])
    A = grads["l1.lora_A.default.weight"]                 # (r, d_in) = the A side's rows
    Bt = grads["l1.lora_B.default.weight"].T              # (r, d_out) = the B side's rows
    for side, x in (("A", A), ("B", Bt)):
        M = x.double().T @ x.double()                    # SideMoments: Σ_b x_bᵀ x_b / n, n identical batches
        _, st = opt._dmp_side_stats([0], [0], side, t)
        assert st["r"] == 4
        torch.testing.assert_close(st["trT"][0].double(), M.trace(), rtol=2e-5, atol=0)
        torch.testing.assert_close(st["Tmax"][0].double(), M.diagonal().max(), rtol=2e-5, atol=0)
        q = opt.pair_state[0]["Q" if side == "A" else "P"].double()
        torch.testing.assert_close(q.sum() * 4 / (1 - opt.curvature_beta ** t), M.trace(), rtol=2e-5, atol=0)

"""lowrank_forward_est: the online forward (prequential) estimate of the deployed d-side metric's step error
(conventions of scripts/diag/dmm_prequential.py). CPU, tiny tensors; float64 only as the reference."""
import json

import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_dense_ref import _opt, _rhat, _run, _stream
from tests.test_lowrank_refresh_cholqr import PROD, Tiny
from tests.test_lowrank_sketch_stride import _state_tensors

V = LR.FWD_VARIANTS


def _events(capsys, name="forward_est"):
    return [json.loads(l) for l in capsys.readouterr().out.splitlines() if f'"{name}"' in l]


@pytest.mark.parametrize("mode", ["polon", "mm", "dense"])
def test_forward_est_does_not_perturb_training(mode, capsys):
    """Flag on / off: identical parameters and optimizer state through warmup refreshes and periodic ones
    (compact / resid8 state, stride 2, refresh warmup on), for plain polon, lowrank_diag_mm and the dense run with
    its shadows."""
    kw = dict(state="compact", ny="resid8", lowrank_sketch_stride=2, lowrank_refresh_warmup=True,
              lowrank_refresh_every=8)
    kw.update({"polon": dict(dense=False), "mm": dict(dense=False, lowrank_diag_mm=True),
               "dense": dict(lowrank_dense_shadow=True)}[mode])
    (m0, o0), (m1, o1) = _opt(**kw), _opt(lowrank_forward_est=True, **kw)
    _run(m0, o0, 1, 33); _run(m1, o1, 1, 33)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)
    t0, t1 = _state_tensors(o0), _state_tensors(o1)
    assert t0.keys() == t1.keys()
    for key in t0:
        assert torch.equal(t0[key], t1[key]), key
    ev = _events(capsys)
    assert [e["step"] for e in ev] == [2, 4, 8, 16, 24, 32] and [e["fit_step"] for e in ev] == [1, 2, 4, 8, 16, 24]
    e = ev[-1]
    assert e["n_sides"] == 6 and set(e["n_updates"].values()) == {4.0} and set(e["n_pairs"].values()) == {3.0}
    for v in V:
        assert len(e[f"Jhat_{v}"]) == 6 and all(x is not None and x < 1 for x in e[f"Jhat_{v}"].values()), v
        assert all(x is not None and x >= 0 for x in e[f"Jhat_se_{v}"].values())
        assert {f"Jhat_{v}_med_d48", f"Jhat_{v}_med_d64", f"Jhat_{v}_med_l1.A", f"Jhat_{v}_med_l2.B"} <= e.keys()
    assert ("Jhat_M_polon" in e) == (mode == "dense") and "Jhat_dense" not in e
    assert all(x is None for x in ev[0]["Jhat_se_polon"].values())      # one update: no pair, no jackknife
    assert e == json.loads(json.dumps(o1.last_forward_est))


def _stationary(d_cov_seed=0):
    sig, sq = {}, {}
    for d in (64, 48):
        g = torch.Generator().manual_seed(d + d_cov_seed)
        U0 = torch.linalg.qr(torch.randn(d, 3, generator=g, dtype=torch.float64)).Q
        K0 = torch.tensor([30.0, 15.0, 8.0], dtype=torch.float64)
        Dg = 0.5 + torch.rand(d, generator=g, dtype=torch.float64)
        sig[d] = Dg.sqrt()[:, None] * _rhat(U0, K0) * Dg.sqrt()[None, :]
        sq[d] = (_rhat(U0, K0.sqrt()) * Dg.sqrt()[None, :]).float()
    return sig, _stream(sq)


def test_forward_est_agrees_with_the_exact_population_score():
    """Stationary rows with known population second moment Σ: C = s0 wz Σ wz + diag(e) in the fit's coordinates,
    X = w0 I + U diag(g) Uᵀ, J = 1 - tr(XC) / sqrt(d tr(XCXC)). Ĵ over a 300-update interval agrees with J within
    its jackknife error for every variant, and orders the variants as J does."""
    sig, grads = _stationary()
    torch.manual_seed(0)
    m = Tiny()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    o = LR(m, lr=1e-3, **PROD, lowrank_rank=6, lowrank_oversample=8, lowrank_probe="rademacher", precond="one-sided",
           lowrank_refresh_every=300, lowrank_state="fp32", lowrank_forward_est=True)
    _run(m, o, 1, 300, grads)
    assert o.last_forward_est is None and len(o._fwd) == 4          # the first interval opens at the first refresh
    exact = {}
    for (gkey, side, tag), a in o._fwd.items():
        d = a["wz"].shape[-1]
        U = o._U(a["store"]).double()
        for t, i in enumerate(a["idxs"]):
            wz, e = a["wz"][t].double(), a["e"][t].double()
            C = a["s0"] * wz[:, None] * sig[d] * wz[None, :] + torch.diag(e)
            for v, vn in enumerate(V):
                X = a["w0"][v].double() * torch.eye(d, dtype=torch.float64) + (U[t] * a["g"][t, v].double()) @ U[t].T
                XC = X @ C
                exact[(f"{o._fwd_names[i]}.{side}", vn)] = (1 - XC.diagonal().sum() / (d * (XC * XC.T).sum()).sqrt()).item()
    _run(m, o, 301, 600, grads)
    e = o.last_forward_est
    assert e["step"] == 600 and e["fit_step"] == 300 and set(e["n_pairs"].values()) == {299.0}
    worst, n_ord = 0.0, 0
    for name in e["Jhat_polon"]:
        for vn in V:
            jh, se, jx = e[f"Jhat_{vn}"][name], e[f"Jhat_se_{vn}"][name], exact[(name, vn)]
            assert 0 < se < 0.05
            worst = max(worst, abs(jh - jx) / se)
            assert abs(jh - jx) < 4 * se + 2e-3, (name, vn, jh, jx, se)
        for a_ in V:
            for b_ in V:          # ordering: wherever the exact scores are separated by more than the noise
                gap = exact[(name, a_)] - exact[(name, b_)]
                if gap > 4 * (e[f"Jhat_se_{a_}"][name] + e[f"Jhat_se_{b_}"][name]):
                    assert e[f"Jhat_{a_}"][name] > e[f"Jhat_{b_}"][name], (name, a_, b_)
                    n_ord += 1
        assert exact[(name, "polon")] < exact[(name, "diag")] and e["Jhat_polon"][name] < e["Jhat_diag"][name]
    assert n_ord >= 20 and worst < 4.5


def test_forward_est_jackknife_matches_a_direct_delete_one_recomputation():
    g = torch.Generator().manual_seed(0)
    m, every = 9, LR.FWD_L_EVERY
    n, x = 1 + torch.rand(m, 2, 3, generator=g), 1 + torch.rand(m - 1, 2, 3, generator=g)
    l = 0.1 * torch.rand((m + every - 1) // every, 2, 3, generator=g)
    xe, xexe, s0, d = 0.2 * torch.ones(2, 3), 0.01 * torch.ones(2, 3), 0.9, 7

    def jh(keep):
        N = s0 * n[keep].mean(0) + xe
        pairs = [i for i in range(m - 1) if i in keep and i + 1 in keep]
        ls = [i // every for i in keep if i % every == 0]
        Q = s0 * s0 * x[pairs].mean(0) + 2 * s0 * l[ls].mean(0) + xexe
        return 1 - N / (d * Q).sqrt()
    J, se = LR._fwd_jhat(n, x, l, xe, xexe, s0, d)
    torch.testing.assert_close(J, jh(list(range(m))), rtol=1e-5, atol=1e-6)
    loo = torch.stack([jh([i for i in range(m) if i != k]) for k in range(m)])
    torch.testing.assert_close(se, ((m - 1) / m * (loo - loo.mean(0)).square().sum(0)).sqrt(), rtol=1e-4, atol=1e-6)


def test_forward_est_dense_metric_behind_the_env(monkeypatch, capsys):
    monkeypatch.setenv("LORA_FORWARD_EST_DENSE", "1")
    monkeypatch.setenv("LORA_SHADOW_SHARD", "0/2")              # pairs 0 and 2 only
    m, o = _opt(lowrank_dense_shadow=True, lowrank_forward_est=True, lowrank_refresh_every=10)
    _run(m, o, 1, 31)
    e = _events(capsys)[-1]
    assert e["step"] == 30 and len(e["Jhat_dense"]) == 4 and len(e["Jhat_polon"]) == 6 and len(e["Jhat_M_polon"]) == 6
    assert all(v is not None and v < 1 for v in e["Jhat_dense"].values())
    assert all(n.startswith(("l1", "l3")) for n in e["Jhat_dense"])


@pytest.mark.parametrize("kw,match", [
    (dict(precond="product"), "precond='one-sided'"),
    (dict(lowrank_floor_ref="lambda_max"), "lowrank_floor_ref='diag_max'"),
    (dict(cw_lowp_gemms="sketch_batched"), "sketch_batched"),
    (dict(lowrank_stagger=2, lowrank_refresh_every=4), "lowrank_stagger=1"),
    (dict(lowrank_refresh_core="ns"), "lowrank_refresh_core='eigh'"),
])
def test_forward_est_refuses_unsupported_configurations(kw, match):
    with pytest.raises(ValueError, match="lowrank_forward_est requires.*" + match):
        _opt(dense=False, lowrank_forward_est=True, **kw)


def test_forward_est_is_eager_only_and_its_cli_flag_round_trips():
    from lora_playground.optim import build_optimizer
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    _, o = _opt(dense=False, lowrank_forward_est=True)
    with pytest.raises(ValueError, match="eager-only"):
        o.enable_step_compile(mode="default", fullgraph=True, static_step=True)
    P = make_parser()
    assert P.parse_args([]).lowrank_forward_est is False
    assert P.parse_args(["--lowrank_forward_est"]).lowrank_forward_est is True
    assert P.parse_args(["--lowrank_forward_est", "--no-lowrank_forward_est"]).lowrank_forward_est is False
    assert "lowrank_forward_est" in CONFIG_FIELDS

    def build(**kw):
        torch.manual_seed(0)
        return build_optimizer(Tiny(), optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", lowrank_rank=6, lowrank_oversample=8,
                               lowrank_probe="rademacher", polar_method="polar_express", muon_ns_steps=8, **kw)
    assert build().lowrank_forward_est is False and build(lowrank_forward_est=True).lowrank_forward_est is True

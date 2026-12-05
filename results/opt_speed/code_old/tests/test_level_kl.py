"""lowrank_level_rule "kl" / "klf": the level and the selection of the linear (KL) criterion K(Y) = tr(Y C) - log det Y
for LowRankCurvatureWhitenLoRA's family: ℓ = tr(P C) / (d - k), the Ritz pairs of largest KL mass at that level.
CPU, tiny tensors; float64 only as reference."""
import itertools
import json
import math

import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_dense_ref import _force, _members, _opt, _run
from tests.test_lowrank_refresh_cholqr import PROD, Lora, Tiny
from tests.test_lowrank_sketch_stride import _state_tensors

D, R, K = 64, 16, 6
CB = PROD["curvature_beta"]


def _kl(rule="kl", **kw):
    return _opt(dense=False, **{**dict(cw_merged_fro=True, lowrank_level_fit=True, lowrank_level_rule=rule), **kw})


class _One(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = Lora(D, D, R)


def _one(rule, every=10 ** 9):
    torch.manual_seed(0)
    m = _One()
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    return m, LR(m, lr=1e-3, **PROD, lowrank_rank=K, lowrank_oversample=8, lowrank_probe="rademacher",
                 precond="one-sided", lowrank_refresh_every=every, lowrank_state="fp32", lowrank_level_fit=True,
                 lowrank_level_rule=rule, cw_merged_fro=True)


def test_scan_is_the_criterions_optimal_retained_set_and_level():
    """Against enumeration of every k-subset of the l Ritz values, with d - l unsketched directions that are in every
    complement: the value K - const = (d - k) log ℓ - Σ_complement log λ (the unsketched logs are a common constant)."""
    g = torch.Generator().manual_seed(0)
    d, ell, k = 40, 9, 4
    for trial in range(40):
        lam = torch.sort(torch.exp(1.2 * torch.randn(ell, generator=g, dtype=torch.float64))).values
        lam = lam * (0.6 * d) / lam.sum() if trial % 2 else lam * (0.2 * d) / lam.sum()       # Σ λ < d
        best = None
        for ret in itertools.combinations(range(ell), k):
            comp = [i for i in range(ell) if i not in ret]
            lev = (d - lam[list(ret)].sum().item()) / (d - k)
            v = (d - k) * math.log(lev) - lam[comp].log().sum().item()
            if best is None or v < best[0] - 1e-12:
                best = (v, set(ret), lev)
        sel, lev, jb = LR._kl_scan(lam.unsqueeze(0), d, k)
        assert set(sel[0].tolist()) == best[1]
        assert lev[0].item() == pytest.approx(best[2], rel=1e-12)
        assert set(sel[0].tolist()) == set(range(int(jb[0]))) | set(range(ell - k + int(jb[0]), ell))
        # the same set as "the k largest KL masses f(λ / ℓ) at the level's own value" among the Ritz values
        f = lam / lev[0] - 1 - (lam / lev[0]).log()
        assert set(torch.argsort(f, descending=True)[:k].tolist()) == best[1]
    # no positive level (Σ retained λ >= d for every j): the k largest at level 1
    sel, lev, jb = LR._kl_scan(torch.full((1, ell), 20.0, dtype=torch.float64), d, k)
    assert lev[0] == 1 and jb[0] == 0 and sel[0].tolist() == list(range(ell - k, ell))


def _inject(o, a=0.0, seed=3):
    """Both sides' sketches of R = (1 - a) W Wᵀ + a I (unit diagonal, W of rank l - 4 with unit rows), in the
    coordinates of the current diagonal. Returns R (float64)."""
    st = o._lr_store[((D, D), "A")]
    ell = o._ny_dims(st)[2]
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(D, ell - 4, generator=g, dtype=torch.float64) * torch.logspace(0, -0.5, ell - 4, dtype=torch.float64)
    W = W / W.norm(dim=1, keepdim=True)
    Rm = (1 - a) * W @ W.T + a * torch.eye(D, dtype=torch.float64)
    raw = 0.5 + torch.rand(D, generator=g)
    for side, dkey in (("A", "Q"), ("B", "P")):
        s = o._lr_store[((D, D), side)]
        Om = torch.cat([o._U(s)[0], o._G(s, (0,), side)[0]], 1).double()
        o._ny_set(s, (Rm @ Om).float().unsqueeze(0))
        o.pair_state[0][dkey].copy_(raw)
        s["Dw"][0].copy_(raw)
    return Rm


@pytest.mark.parametrize("rule", ["kl", "klf"])
def test_in_sample_level_is_the_mean_of_the_complement_of_the_deployed_basis(rule):
    m, o = _one(rule)
    Rm = _inject(o)
    _force(o)
    for side in ("A", "B"):
        st = o._lr_store[((D, D), side)]
        U, Kd = o._U(st)[0].double(), st["K"][0].double()
        assert st["lvl"][0].item() == pytest.approx(((D - Kd.sum()) / (D - K)).item(), rel=1e-5)       # the formula
        # dense reference tr(P R) / (d - k). The refresh holds the Ritz values of its Nyström + diagonal-fill model,
        # not u_iᵀ R u_i: they agree here because R has rank l - 4, so the Nyström part is exact (with a 2% / 30%
        # identity part added to R the Ritz values fall short and this level comes out 6% / 15% high)
        Kq = ((Rm @ U) * U).sum(0)
        assert st["lvl"][0].item() == pytest.approx(((Rm.diagonal().sum() - Kq.sum()) / (D - K)).item(), rel=2e-2)
        assert st["lvw"][0].item() == pytest.approx(1 / st["lvl"][0].item(), rel=1e-6) and st["lvk"][0] == 1
        assert abs(st["lvl"][0].item() - 1) > 0.05                      # deployed at the FIRST refresh (in-sample)
        nb = int(st["nbot"][0])
        lam = torch.linalg.eigvalsh(Rm)
        torch.testing.assert_close(Kd.sort().values[nb:], lam[-(K - nb):], rtol=3e-2, atol=0)
        grp = o._lowrank_group([0])
        torch.testing.assert_close(grp[side][1][0], st["K"][0] / st["lvl"][0] - 1.0)
        o._lr_cache = {}


def test_fresh_level_is_the_same_formula_on_the_updates_after_the_refresh():
    """klf: after each sketch update the level is EMA_u[‖Z̃_u‖² - ‖Z̃_u U‖²] / (d - k) + tr(P E) / (d - k) over the
    updates since the refresh, Z̃ in the current diagonal's coordinates (float64 transcription), and for a
    stationary stream it is close to the population's tr(P C) / (d - k) at that basis."""
    from tests.test_track_oi import _spiked
    T, half = _spiked()
    m, o = _one("klf", every=40)

    def feed(t0, t1, rec=None):
        for t in range(t0, t1 + 1):
            g = torch.Generator().manual_seed(1000 + t)
            gA = torch.randn(R, D, generator=g) @ half
            m.l1.lora_A["default"].weight.grad = gA
            m.l1.lora_B["default"].weight.grad = (torch.randn(R, D, generator=g) @ half).T.contiguous()
            if rec is not None:
                rec.append((t, gA.double() / R ** 0.5, o.pair_state[0]["Q"].double().clone()))
            o.step()

    feed(1, 80)
    st = o._lr_store[((D, D), "A")]
    lvl_in = st["lvl"][0].item()
    assert st["kfd"][0] == 0 and lvl_in == pytest.approx(((D - st["K"][0].sum()) / (D - K)).item(), rel=1e-5)
    rec = []
    feed(81, 110, rec)
    U = o._U(st)[0].double()
    num = den = 0.0
    for t, Z, q in rec:
        D0 = q / q.max() + 1e-4
        Zt = Z * (D0.rsqrt() * ((1 - CB ** (t - 1)) / q.max()).sqrt())
        num = CB * num + (1 - CB) * (Zt.square().sum() - (Zt @ U).square().sum()).item()
        den = CB * den + (1 - CB)
    e = 1e-4 / D0
    ref = (num / den + e.sum().item() - (U.square() * e.unsqueeze(1)).sum().item()) / (D - K)
    assert st["lvl"][0].item() == pytest.approx(ref, rel=1e-4) and st["lvl"][0].item() != lvl_in
    dg = T.diagonal()
    Dp = dg / dg.max() + 1e-4
    C = (T / dg.max()) / (Dp.sqrt()[:, None] * Dp.sqrt()[None, :])
    pop = ((C.diagonal().sum() - ((C @ U) * U).sum()) / (D - K)).item()
    assert st["lvl"][0].item() == pytest.approx(pop, rel=0.08)
    assert torch.equal(o._lr_store[((D, D), "A")]["lvl"], st["lvl"])
    feed(111, 120)                                                      # the refresh at 120 restarts the fresh level
    assert st["kfd"][0] == 0 and st["lvl"][0].item() == pytest.approx(((D - st["K"][0].sum()) / (D - K)).item(), rel=1e-5)


def test_rules_change_the_step_but_leave_the_r1p_default_path_and_the_estimators_inputs_alone(capsys):
    kw = dict(state="compact", ny="resid8", lowrank_refresh_every=6, lowrank_sketch_stride=2, lowrank_forward_est=True)
    (m0, o0), (m1, o1), (m2, o2) = _kl("r1p", **kw), _kl("kl", **kw), _kl("klf", **kw)
    _run(m0, o0, 1, 26); _run(m1, o1, 1, 26)
    capsys.readouterr()
    _run(m2, o2, 1, 26)
    ev = [json.loads(l) for l in capsys.readouterr().out.splitlines() if '"forward_est"' in l][-1]
    assert "kl_nbot" in ev and "level_next" in ev and "level" in ev        # deployed KL level beside the r1p ratio
    assert any(not torch.equal(a, b) for a, b in zip(m0.parameters(), m1.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(m1.parameters(), m2.parameters()))
    for key, st in o1._lr_store.items():
        d, k = st["Dw"].shape[1], st["K"].shape[1]
        torch.testing.assert_close(st["lvl"], (d - st["K"].sum(-1)) / (d - k), rtol=1e-5, atol=0)
        assert "kfn" not in st and not any(k_.startswith("lrkf") for ps in o1.pair_state.values() for k_ in ps)
        assert "kfn" in o2._lr_store[key] and "nbot" not in o0._lr_store[key]
    for i in o0.pair_state:         # the diagonal statistics do not depend on the rule
        assert torch.equal(o0.pair_state[i]["Q"], o1.pair_state[i]["Q"])
    for idxs, gkey, side, dkey, st, j, i in _members(o2):
        for x in LR.KLF_STATE:
            assert o2.pair_state[i][f"lr{x}_{side}"].data_ptr() == st[x][j].data_ptr() and st[x].dtype == torch.float32


def test_klf_checkpoint_round_trip(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper
    kw = dict(state="compact", ny="resid8", lowrank_refresh_every=6)
    src_model = _PeftLikeWrapper(Tiny())
    _, src = _kl("klf", model=src_model.inner, **kw)
    _run(src_model.inner, src, 1, 15)
    ckpt = ckpt_dir_for_step(tmp_path / "klf", step=15)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=15, total_tokens=1,
                    resume_segment=0, cfg_snapshot={"command": "test"})
    dst_model = _PeftLikeWrapper(Tiny())
    _, dst = _kl("klf", model=dst_model.inner, **kw)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    for key, st in dst._lr_store.items():
        assert bool((st["kfd"] > 0).all()) and torch.equal(st["kfn"], src._lr_store[key]["kfn"])
        assert torch.equal(st["lvl"], src._lr_store[key]["lvl"])
    _run(dst_model.inner, dst, 16, 30); _run(src_model.inner, src, 16, 30)
    for a, b in zip(src_model.inner.parameters(), dst_model.inner.parameters()):
        assert torch.equal(a, b)        # the level, its running sums and the selection do not read the dropped block


@pytest.mark.parametrize("kw,match", [
    (dict(lowrank_select="top"), "requires lowrank_select='kl'"),
    (dict(lowrank_level_fit=False), "requires lowrank_level_fit"),
    (dict(lowrank_level_rule="mean"), "lowrank_level_rule must be"),
])
def test_kl_rules_refuse_unsupported_configurations(kw, match):
    with pytest.raises(ValueError, match=match):
        _kl(**kw)


def test_kl_rules_cli_round_trip():
    from lora_playground.optim import build_optimizer
    from lora_playground.train import make_parser
    P = make_parser()
    for rule in ("kl", "klf"):
        assert P.parse_args(["--lowrank_level_fit", "--lowrank_level_rule", rule]).lowrank_level_rule == rule
        torch.manual_seed(0)
        o = build_optimizer(Tiny(), optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                            cw_picard_iters=1, precond="one-sided", lowrank_rank=6, lowrank_oversample=8,
                            lowrank_probe="rademacher", polar_method="polar_express", muon_ns_steps=8,
                            cw_merged_fro=True, lowrank_level_fit=True, lowrank_level_rule=rule)
        assert o.lowrank_level_rule == rule and o._lvl_kl

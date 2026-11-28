"""lowrank_track_dense_cos (LowRankCurvatureWhitenLoRA, lowrank_track="oi" + descent + a shadow): the dense d-side
reference's direction W_dense on the same momentum and its Frobenius and Td-weighted cosines with the main / shadow /
raw directions; read-only. CPU, tiny tensors; float64 only as reference."""
import math

import pytest
import torch

from lora_playground.metric_oracle import cos_err
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_track_oi import _feed, _one, _spiked

RULES = {"cand": dict(lowrank_track_floor=True, lowrank_track_rebase=True),
         "phi": dict(lowrank_track_floor=True, lowrank_track_diag=True)}
BASE = dict(lowrank_track_start="first", lowrank_track_log_every=5, lowrank_track_descent=True)
T1 = 30
COLS = ("dense_cos", "shadow_dense_cos", "raw_dense_cos", "dense_cosT", "shadow_dense_cosT", "raw_dense_cosT")


def _unit(x):
    x = x.double()
    return x / x.flatten(1).norm(dim=1).clamp_min(1e-300).view(-1, *([1] * (x.dim() - 1)))


def _arm(main, shadow, dense_cos, record=False, **kw):
    m, o = _one(**BASE, **RULES[main], lowrank_track_shadow=shadow, lowrank_track_dense_cos=dense_cos, **kw)
    rec = []
    if record:      # the inputs of each step's accumulation, and the reference state they were scored against
        orig = o._oi_dc_group

        def wrap(gkey, dirs, Wd):
            rec.append(dict(W={"": tuple(x.double().clone() for x in dirs[""]),
                               "sh": tuple(x.double().clone() for x in dirs["sh"]),
                               "raw": tuple(x.double().clone() for x in dirs["raw"]),
                               "dn": tuple(x.double().clone() for x in Wd)},
                            T={s: o._lr_store[(gkey, s)]["dcTd"].double().clone() for s in ("A", "B")}))
            return orig(gkey, dirs, Wd)
        o._oi_dc_group = wrap
    _, half = _spiked()
    logs = {}
    for t in range(1, T1 + 1):
        _feed(m, o, half, t, t)
        if t % BASE["lowrank_track_log_every"] == 0:
            logs[t] = o.last_track_oi
    return m, o, logs, rec


@pytest.mark.parametrize("main,shadow", [("cand", "phi"), ("phi", "cand")])
def test_dense_cos_is_read_only(main, shadow):
    m0, o0, l0, _ = _arm(main, shadow, False)
    m1, o1, l1, _ = _arm(main, shadow, True)
    assert all(torch.equal(a, b) for a, b in zip(m0.parameters(), m1.parameters()))
    for key, st in o0._lr_store.items():
        for x in st:
            if isinstance(st[x], torch.Tensor):
                assert torch.equal(st[x], o1._lr_store[key][x]), (key, x)
    for t in l0:
        for col, v in l0[t].items():
            assert l1[t][col] == v, (t, col)
        for col in COLS:
            assert col in l1[t] and col + "_n" in l1[t], (t, col)


@pytest.mark.parametrize("damping", [None, 0.05])
def test_dense_direction_is_the_dense_runs_applied_step(damping):
    """W_dense of the tracker run = the applied update direction of a lowrank_dense_ref run on the same gradients."""
    kw = {} if damping is None else {"lowrank_dense_damping": damping}
    m1, o1 = _one(**BASE, **RULES["cand"], lowrank_track_shadow="phi", lowrank_track_dense_cos=True, **kw)
    md, od = _one(track="off", lowrank_dense_ref=True, **kw)
    got = []
    orig = o1._oi_dc_dir
    o1._oi_dc_dir = lambda *a: got.append(orig(*a)) or got[-1]
    _, half = _spiked()
    names = [n for n, _ in md.named_parameters()]
    iA, iB = names.index(next(n for n in names if "lora_A" in n)), names.index(next(n for n in names if "lora_B" in n))
    nref = 0
    for t in range(1, T1 + 1):
        _feed(m1, o1, half, t, t)
        before = [p.detach().clone() for p in md.parameters()]
        _feed(md, od, half, t, t)
        delta = [p.detach() - b for p, b in zip(md.parameters(), before)]
        WA, WB = got[-1]
        for W, i in ((WA, iA), (WB, iB)):
            if float(delta[i].abs().max()) == 0:      # A side while B = 0: no step to compare
                continue
            cos = (_unit(-W) * _unit(delta[i].unsqueeze(0))).sum().item()
            assert cos > 1 - 1e-5, (t, cos)
        nref += 1
        st = o1._lr_store[next(iter(o1._lr_store))]
        std = od._lr_store[next(iter(od._lr_store))]
        torch.testing.assert_close(st["dcTd"], std["Td"], rtol=0, atol=0)
        torch.testing.assert_close(st["dcTh"], std["Th"], rtol=0, atol=0)
    assert bool(st["dcTh"].abs().amax() > 0)        # the reference left C = I (warmup refreshes ran)


def test_logged_cosines_match_float64():
    _, o, logs, rec = _arm("cand", "phi", True, record=True)
    L = BASE["lowrank_track_log_every"]
    want = {}       # (step, side, col) -> list of per-member values (n,)
    for t, r in enumerate(rec, start=1):
        for si, side in enumerate(("A", "B")):
            ud = _unit(r["W"]["dn"][si])
            Tw = r["T"][side]
            for col, tag in LR.DC_COS:
                u = _unit(r["W"][tag][si])
                a, b = (u, ud) if side == "A" else (u.transpose(-2, -1), ud.transpose(-2, -1))
                fl = LR.DC_TNORM_FLOOR * Tw.diagonal().amax()
                ok = (((a @ Tw) * a).sum((-2, -1)) > fl) & (((b @ Tw) * b).sum((-2, -1)) > fl) & (fl > 0)
                want.setdefault((t, side, col + "T"), []).append((1 - cos_err(a, b, Tw), ok))
                want.setdefault((t, side, col), []).append(((u * ud).sum((-2, -1)), (u.flatten(1).norm(dim=1) > 0)
                                                            & (ud.flatten(1).norm(dim=1) > 0)))
    nq = 0
    for t_log, lg in logs.items():
        for name in lg["dense_cos"]:
            side, j = name.rsplit(".", 1)[1], 0
            for col in COLS:
                got = lg[col][name]
                vals = [(v[j], lv[j]) for t in range(t_log - L + 1, t_log + 1)
                        for v, lv in want.get((t, side, col), [])]
                n = sum(bool(lv) for _, lv in vals)
                assert lg[col + "_n"][name] == n, (t_log, side, col)
                if n == 0:
                    assert got is None or math.isnan(got)
                    continue
                ref = sum(float(v) for v, lv in vals if lv) / n
                assert -1.0 <= got <= 1.0
                assert got == pytest.approx(ref, abs=1e-4), (t_log, side, col)
                nq += 1
    assert nq > 0
    last = logs[max(logs)]
    assert all(last[c + "T_n"][nm] > 0 for c, _ in LR.DC_COS for nm in last["dense_cos"])   # the floor admits them


def test_dense_cos_refusals():
    with pytest.raises(ValueError, match="lowrank_track_dense_cos requires lowrank_track_descent"):
        _one(**{**BASE, "lowrank_track_descent": False}, **RULES["cand"], lowrank_track_shadow="phi",
             lowrank_track_dense_cos=True)
    with pytest.raises(ValueError, match="lowrank_track_shadow"):
        _one(**BASE, **RULES["cand"], lowrank_track_dense_cos=True)
    with pytest.raises(ValueError, match="require lowrank_track='oi'"):
        _one(track="off", lowrank_track_dense_cos=True)
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    assert "lowrank_track_dense_cos" in CONFIG_FIELDS
    P = make_parser()
    assert P.parse_args([]).lowrank_track_dense_cos is False
    assert P.parse_args(["--lowrank_track_dense_cos"]).lowrank_track_dense_cos is True

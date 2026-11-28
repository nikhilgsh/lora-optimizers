"""lowrank_track_energy (LowRankCurvatureWhitenLoRA, lowrank_track="oi" + descent + a shadow): where the main / shadow /
raw d-side directions put their energy (tracked span, model- and Td-weighted cost, top-κ coordinates); read-only.
CPU, tiny tensors; float64 only as reference."""
import math

import pytest
import torch

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
from tests.test_track_oi import _feed, _one, _spiked

RULES = {"cand": dict(lowrank_track_floor=True, lowrank_track_rebase=True),
         "phi": dict(lowrank_track_floor=True, lowrank_track_diag=True)}
BASE = dict(lowrank_track_start="first", lowrank_track_log_every=5, lowrank_track_descent=True)
T1 = 30
FRACS = ("energy_span", "energy_span_shU", "energy_span_w", "energy_top1", "energy_top10")


def _arm(main, shadow, energy, dense_cos=False, record=False):
    m, o = _one(**BASE, **RULES[main], lowrank_track_shadow=shadow, lowrank_track_energy=energy,
                lowrank_track_dense_cos=dense_cos)
    rec = []
    if record:      # each step's inputs and the main / shadow state they are scored on
        orig = o._oi_en_group

        def wrap(idxs, gkey, dirs, Q, P):
            r = {"W": {tag: tuple(x.double().clone() for x in dirs[tag]) for _, tag in LR.EN_TAGS}, "st": {}}
            for side, x, y in (("A", Q, P), ("B", P, Q)):
                st = o._lr_store[(gkey, side)]
                r["st"][side] = dict(
                    U=o._oi_U(st).double().clone(), Us=o._oi_U(st, o._oi_sh).double().clone(),
                    lam=(st["oiK"] / st["oil"].unsqueeze(-1)).double().clone(),
                    dh=o._rdinv_side(idxs, side, x, partner_trace=y.sum(-1, keepdim=True)).double().reciprocal(),
                    T=st["dcTd"].double().clone() if dense_cos else None)
            rec.append(r)
            return orig(idxs, gkey, dirs, Q, P)
        o._oi_en_group = wrap
    _, half = _spiked()
    logs = {}
    for t in range(1, T1 + 1):
        _feed(m, o, half, t, t)
        if t % BASE["lowrank_track_log_every"] == 0:
            logs[t] = o.last_track_oi
    return m, o, logs, rec


@pytest.mark.parametrize("main,shadow", [("cand", "phi"), ("phi", "cand")])
def test_energy_is_read_only(main, shadow):
    m0, o0, l0, _ = _arm(main, shadow, False)
    m1, o1, l1, _ = _arm(main, shadow, True)
    assert all(torch.equal(a, b) for a, b in zip(m0.parameters(), m1.parameters()))
    for key, st in o0._lr_store.items():
        for x in st:
            if isinstance(st[x], torch.Tensor):
                assert torch.equal(st[x], o1._lr_store[key][x]), (key, x)
    for t in l0:
        for col, v in l0[t].items():
            assert l1[t][col] == v or (v != v and l1[t][col] != l1[t][col]), (t, col)
        for pre, _ in LR.EN_TAGS:
            for c in LR.EN_COLS:
                if c == "energy_costT":
                    assert pre + c not in l1[t]        # needs lowrank_track_dense_cos
                    continue
                assert pre + c in l1[t] and pre + c + "_n" in l1[t], (t, pre + c)


def _ref(r, side, tag):
    """float64 reference columns of one step, one side, one direction: (values (n,), live (n,))."""
    s = r["st"][side]
    W = r["W"][tag][0 if side == "A" else 1]
    if side == "B":
        W = W.transpose(-2, -1)
    U, Us, lam, dh, T = s["U"], s["Us"], s["lam"], s["dh"], s["T"]
    n, d, k = U.shape
    ss = W.square().sum((-2, -1))
    out = {"energy_span": (W @ U).square().sum((-2, -1)) / ss,
           "energy_span_shU": (W @ Us).square().sum((-2, -1)) / ss}
    Wt = W * dh.unsqueeze(1)
    out["energy_span_w"] = (Wt @ U).square().sum((-2, -1)) / Wt.square().sum((-2, -1))
    Dh = torch.diag_embed(dh)
    R = torch.eye(d, dtype=U.dtype) + U @ torch.diag_embed(lam - 1.0) @ U.transpose(-2, -1)
    M = Dh @ R @ Dh
    tr = lambda X: X.diagonal(dim1=-2, dim2=-1).sum(-1)
    out["energy_costN"] = tr(W @ M @ W.transpose(-2, -1)) / (ss * tr(M) / d)
    if T is not None:
        out["energy_costT"] = tr(W @ T @ W.transpose(-2, -1)) / (ss * tr(T) / d)
    kap = (U.square() * lam.unsqueeze(1)).sum(-1)
    e = W.square().sum(1)
    order = kap.argsort(dim=-1, descending=True)
    for nm, f in (("energy_top1", 0.01), ("energy_top10", 0.1)):
        out[nm] = e.gather(-1, order[:, :max(1, math.ceil(f * d))]).sum(-1) / ss
    return out, ss > 0


@pytest.mark.parametrize("main,shadow", [("cand", "phi"), ("phi", "cand")])
def test_logged_energy_matches_float64(main, shadow):
    _, o, logs, rec = _arm(main, shadow, True, dense_cos=True, record=True)
    L = BASE["lowrank_track_log_every"]
    nq = 0
    for t_log, lg in logs.items():
        for name in lg["energy_span"]:
            side, j = name.rsplit(".", 1)[1], 0
            for pre, tag in LR.EN_TAGS:
                refs = [_ref(rec[t - 1], side, tag) for t in range(t_log - L + 1, t_log + 1)]
                for c in LR.EN_COLS:
                    got = lg[pre + c][name]
                    vals = [(v[c][j], lv[j] and bool(v[c][j] == v[c][j])) for v, lv in refs]   # nan: tr(Td) = 0
                    n = sum(bool(lv) for _, lv in vals)
                    assert lg[pre + c + "_n"][name] == n, (t_log, side, pre + c)
                    if n == 0:
                        assert got is None or math.isnan(got)
                        continue
                    ref = sum(float(v) for v, lv in vals if lv) / n
                    if c in FRACS:
                        assert 0.0 <= got <= 1.0, (pre + c, got)
                    else:
                        assert got > 0, (pre + c, got)
                    assert got == pytest.approx(ref, rel=1e-4, abs=1e-5), (t_log, side, pre + c)
                    nq += 1
    assert nq > 0
    last = logs[max(logs)]
    assert all(last["energy_span_n"][nm] > 0 for nm in last["energy_span"])


def test_energy_refusals():
    with pytest.raises(ValueError, match="lowrank_track_energy requires lowrank_track_descent"):
        _one(**{**BASE, "lowrank_track_descent": False}, **RULES["cand"], lowrank_track_shadow="phi",
             lowrank_track_energy=True)
    with pytest.raises(ValueError, match="lowrank_track_shadow"):
        _one(**BASE, **RULES["cand"], lowrank_track_energy=True)
    with pytest.raises(ValueError, match="require lowrank_track='oi'"):
        _one(track="off", lowrank_track_energy=True)
    from lora_playground.optim_config import CONFIG_FIELDS
    from lora_playground.train import make_parser
    assert "lowrank_track_energy" in CONFIG_FIELDS
    P = make_parser()
    assert P.parse_args([]).lowrank_track_energy is False
    assert P.parse_args(["--lowrank_track_energy"]).lowrank_track_energy is True

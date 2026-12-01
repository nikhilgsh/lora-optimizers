"""precond_sharpness.noise_probe / measure(): the noise spectra use held-out contexts disjoint from the GN contexts
by default; overlap raises unless LORA_SHARP_NOISE_OVERLAP=1. CPU, dummy probes (no model)."""
from types import SimpleNamespace

import pytest
import torch

from lora_playground import precond_sharpness as ps


def _probe(n, t=5):
    ctx = [{"input_ids": torch.full((1, t), k)} for k in range(n)]
    masks = [torch.ones(t - 1) * (1 + (k % 2)) for k in range(n)]
    return SimpleNamespace(ctx=ctx, masks=masks, ntok=float(sum(m.sum() for m in masks)), model=None, factors=[])


def _gn_view(p, n_gn):
    return SimpleNamespace(ctx=p.ctx[:n_gn], masks=p.masks[:n_gn], ntok=float(sum(m.sum() for m in p.masks[:n_gn])))


def test_default_split_is_disjoint():
    p = _probe(8)
    g = _gn_view(p, 3)
    v = ps.noise_probe(p, g)
    assert v is not p and len(v.ctx) == 5 and len(v.masks) == 5
    assert not ({id(c) for c in v.ctx} & {id(c) for c in g.ctx})
    assert [c["input_ids"][0, 0].item() for c in v.ctx] == [3, 4, 5, 6, 7]
    assert v.ntok == pytest.approx(float(sum(m.sum() for m in p.masks[3:])))
    assert len(p.ctx) == 8 and p.ntok == pytest.approx(float(sum(m.sum() for m in p.masks)))   # original untouched


def test_overlap_raises():
    p = _probe(4)
    with pytest.raises(ValueError, match="GN probe"):
        ps.noise_probe(p, p)                       # GN on all contexts (LORA_SHARP_GN_CTX unset)


def test_opt_in_allows_overlap():
    p = _probe(4)
    assert ps.noise_probe(p, p, allow_overlap=True) is p


def _patched_measure(monkeypatch, p, env):
    seen = {}
    monkeypatch.setattr(ps, "HeldoutProbe", lambda model, factors, ctx, masks: SimpleNamespace(
        ctx=ctx, masks=masks, ntok=float(sum(m.sum() for m in masks)), restore=lambda: None))
    monkeypatch.setattr(ps, "_measure_realized", lambda *a, **k: {})

    def fake_mean(opt, cap, deltas, probe, gprobe, **k):
        seen["noise"], seen["gn"], seen["ns"] = probe, gprobe, k["ns"]
        return {}
    monkeypatch.setattr(ps, "_measure_mean", fake_mean)
    monkeypatch.setattr(ps, "_bseq_from_env", lambda: 16.0)
    for k in ("LORA_SHARP_GN_CTX", "LORA_SHARP_NOISE_OVERLAP", "LORA_SHARP_NOISE_N"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LORA_SHARP_MEAN", "1")
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return ps.measure(None, None, None, p), seen


def test_measure_passes_disjoint_noise_view(monkeypatch):
    p = _probe(8)
    out, seen = _patched_measure(monkeypatch, p, {"LORA_SHARP_GN_CTX": "3"})
    assert out["n_ctx_curvature"] == 3 and out["n_ctx_noise"] == 5 and seen["ns"] == [5]
    assert not ({id(c) for c in seen["noise"].ctx} & {id(c) for c in seen["gn"].ctx})


def test_measure_gn_unset_raises_unless_opt_in(monkeypatch):
    p = _probe(4)
    with pytest.raises(ValueError):
        _patched_measure(monkeypatch, p, {})
    out, seen = _patched_measure(monkeypatch, p, {"LORA_SHARP_NOISE_OVERLAP": "1"})
    assert seen["noise"] is p and out["n_ctx_noise"] == 4

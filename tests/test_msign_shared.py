"""The shared msign routine (optim.msign_gram_shared): half-precision Gram-space PolarExpress for the Nystrom recipe
(--msign_precision) and DiMuon (--dimuon_msign gram). Defaults leave both optimizers unchanged; the half path
agrees with the fp32 path at the same iteration count; the restart is what keeps it there; refusals; wrapper
rendering. CPU only (CPU half GEMMs)."""
import os
import stat
import subprocess
from pathlib import Path

import pytest
import torch
from torch import nn

import lora_playground.optim as O
from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR, build_optimizer
from lora_playground.dimuon_gram import DimuonGramMsign
from lora_playground.third_party.dimuon import Dimuon
from tests.test_lowrank_floor_prequential import PROD, Tiny
from tests.test_dimuon_lora import _TinyLoRAModel, _lora_params

REPO = Path(__file__).resolve().parents[1]
RECIPE = dict(PROD, polar_method="polar_express", ns_steps=8)


def _mats(n=6, r=16, d=96, kappa=1e3, seed=0):
    """(n, r, d) with singular values log-spaced over [1/sqrt(kappa), 1] (Gram condition kappa), Frobenius-normed."""
    g = torch.Generator().manual_seed(seed)
    U = torch.linalg.qr(torch.randn(n, r, r, generator=g))[0]
    V = torch.linalg.qr(torch.randn(n, d, r, generator=g))[0]
    s = torch.logspace(0, -0.5 * torch.log10(torch.tensor(kappa)).item(), r)
    X = U @ torch.diag_embed(s.expand(n, r)) @ V.transpose(-2, -1)
    return X / X.flatten(1).norm(dim=1).view(-1, 1, 1)


def _cos(a, b):
    return ((a * b).flatten(1).sum(1) / (a.flatten(1).norm(dim=1) * b.flatten(1).norm(dim=1)))


@pytest.mark.parametrize("nsteps", [5, 8])
def test_fp16_matches_fp32_same_iterations(nsteps):
    X = _mats()
    Y = _mats(d=40, seed=1).transpose(-2, -1)          # tall: (n, 40, 16), common small side 16
    ref = O._polar_express_gram_multi([X, Y], nsteps=nsteps)
    out = O._polar_express_gram_multi([X, Y], nsteps=nsteps, precision="fp16")
    for o, r in zip(out, ref):
        assert o.dtype == torch.float32 and o.shape == r.shape
        assert _cos(o, r).min() > 0.9999


def test_default_precision_is_the_fp32_path():
    X = _mats()
    a = O._polar_express_gram_multi([X], nsteps=5)[0]
    b = O._polar_express_gram_multi([X], nsteps=5, precision="fp32")[0]
    assert torch.equal(a, b)
    c = O.msign_gram_shared((X * 3.0,), 5, "fp32")[0]          # shared helper: Frobenius pre-normalization
    assert torch.allclose(a, c, atol=1e-5)


def test_bad_precision_refused():
    with pytest.raises(ValueError, match="precision"):
        O._polar_express_gram_multi([_mats()], nsteps=5, precision="fp8")


def _recipe(seed=0, **kw):
    torch.manual_seed(seed)
    m = Tiny(24)
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    return m, LR(m, lr=1e-2, **RECIPE, lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4,
                 lowrank_state="fp32", **kw)


def _run(m, o, steps):
    for t in range(1, steps + 1):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        o.step()


def test_recipe_default_bitwise_and_fp16_close():
    m0, o0 = _recipe()
    m1, o1 = _recipe(msign_precision="fp32")
    m2, o2 = _recipe(msign_precision="fp16")
    assert o0.msign_precision == "fp32"
    calls = []
    real = O.msign_gram_shared
    O.msign_gram_shared = lambda *a, **k: calls.append(a[2]) or real(*a, **k)
    try:
        for m, o in ((m0, o0), (m1, o1), (m2, o2)):
            _run(m, o, 5)
    finally:
        O.msign_gram_shared = real
    # every precision runs the one shared routine DiMuon (dimuon_msign="gram") calls
    assert calls and set(calls) == {"fp32", "fp16"}
    for a, b, c in zip(m0.parameters(), m1.parameters(), m2.parameters()):
        assert torch.equal(a, b)
        assert torch.isfinite(c).all() and torch.allclose(a, c, atol=5e-3)


def test_recipe_refusals():
    with pytest.raises(ValueError, match="msign_precision must be"):
        _recipe(msign_precision="fp8")
    torch.manual_seed(0)
    with pytest.raises(ValueError, match="paired PolarExpress"):
        LR(Tiny(24), lr=1e-2, **dict(RECIPE, polar_method="ns"), lowrank_rank=3, lowrank_oversample=2,
           lowrank_state="fp32", msign_precision="fp16")
    with pytest.raises(ValueError, match="expected_gram"):
        _recipe(msign_precision="fp16", cw_rside_whiten="expected_gram")


def _dimuon_pair(cls_kw, seed=0):
    torch.manual_seed(seed)
    m = _TinyLoRAModel()
    return m, cls_kw(_lora_params(m))


def _dm_run(m, o, steps):
    for t in range(steps):
        g = torch.Generator().manual_seed(7 + t)
        for p in _lora_params(m):
            p.grad = torch.randn(p.shape, generator=g)
        o.step()


def test_dimuon_gram_body_matches_vendored_step():
    """With the vendored routine plugged into DimuonGramMsign's body, its step is the vendored Dimuon's step (to
    float rounding: the target enters as one float32 scalar), first step (no momentum) included."""
    mA, oA = _dimuon_pair(lambda ps: Dimuon(ps, lr=1e-2, precision="fp32"))
    mB, oB = _dimuon_pair(lambda ps: DimuonGramMsign(ps, lr=1e-2))
    oB.polar_key = "fp32"
    _dm_run(mA, oA, 4)
    _dm_run(mB, oB, 4)
    for a, b in zip(_lora_params(mA), _lora_params(mB)):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-6)
        assert torch.equal(oA.state[a]["momentum"], oB.state[b]["momentum"])


def test_dimuon_gram_uses_shared_routine_and_step_norm():
    m, o = _dimuon_pair(lambda ps: DimuonGramMsign(ps, lr=1e-2, ns_steps=5, msign_precision="fp16"))
    before = [p.detach().clone() for p in _lora_params(m)]
    calls = []
    real = O.msign_gram_shared
    O.msign_gram_shared = lambda *a, **k: calls.append(a[1:3]) or real(*a, **k)
    try:
        _dm_run(m, o, 1)
    finally:
        O.msign_gram_shared = real
    assert calls and set(calls) == {(5, "fp16")}
    r = 4
    target = 1e-2 * r ** 0.5 * (r / 32) ** 0.175
    for p, p0 in zip(_lora_params(m), before):
        assert abs((p - p0).norm().item() - target) < 1e-4 * target + 1e-6


def test_build_dimuon_switch_and_refusals():
    m = _TinyLoRAModel()
    assert type(build_optimizer(m, "dimuon-lora", lr=1e-2)) is Dimuon
    o = build_optimizer(m, "dimuon-lora", lr=1e-2, dimuon_msign="gram", msign_precision="fp16", muon_ns_steps=5)
    assert type(o) is DimuonGramMsign and o.polar_key == "gram:fp16:5"
    with pytest.raises(ValueError, match="dimuon_msign='gram'"):
        build_optimizer(m, "dimuon-lora", lr=1e-2, msign_precision="fp16")
    with pytest.raises(ValueError, match="dimuon_msign must be"):
        build_optimizer(m, "dimuon-lora", lr=1e-2, dimuon_msign="bogus")


def test_train_flags_and_guards():
    from lora_playground.train import build_optimizer_from_args, make_parser
    P = make_parser()
    a = P.parse_args([])
    assert a.msign_precision == "fp32" and a.dimuon_msign == "vendored"
    a = P.parse_args(["--optimizer", "adamw", "--msign_precision", "fp16"])
    with pytest.raises(ValueError, match="does not reach"):
        build_optimizer_from_args(a, _TinyLoRAModel(), "adamw", None, None)
    a = P.parse_args(["--optimizer", "dimuon-split-lora", "--dimuon_msign", "gram"])
    with pytest.raises(ValueError, match="dimuon-lora option"):
        build_optimizer_from_args(a, _TinyLoRAModel(), "dimuon-split-lora", None, None)


def _render(tmp_path, wrapper, pos):
    stub = tmp_path / "python"
    out = tmp_path / "argv"
    stub.write_text(f'#!/bin/bash\nif [ "$1" = "-m" ]; then exec {os.environ.get("PYTHON_REAL", "python3")} "$@"; '
                    f'fi\nprintf "%s\\n" "$@" > {out}\n')
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "COMPILE": "0", "STEP_COMPILE_MODE": "off",
           "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "ic")}
    env.pop("CHECKPOINT_DIR", None)
    r = subprocess.run(["bash", str(REPO / wrapper), *pos], env=env, cwd=REPO, capture_output=True, text=True)
    return r, (out.read_text().split("\n")[:-1] if r.returncode == 0 else None)


def _val(argv, flag):
    return argv[argv.index(flag) + 1]


def test_recipe_wrapper_renders_explicitly(tmp_path, monkeypatch):
    import sys
    from lora_playground.train import make_parser
    monkeypatch.setenv("PYTHON_REAL", sys.executable)
    W = "scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh"
    pos = ["0.2", "kl-lowrank-polar-lora"] + [""] * 51           # positionals 52 / 53 = msign_precision / msign_iters
    r, argv = _render(tmp_path, W, pos)
    assert r.returncode == 0, r.stderr
    assert _val(argv, "--msign_precision") == "fp32" and _val(argv, "--muon_ns_steps") == "8"
    assert _val(argv, "--lowrank_refresh_core") == "ns"              # 51 untouched: the default
    pos[51], pos[52] = "fp16", "6"
    r, argv = _render(tmp_path, W, pos)
    assert r.returncode == 0, r.stderr
    ns, _ = make_parser().parse_known_args(argv[1:])
    assert ns.msign_precision == "fp16" and ns.muon_ns_steps == 6 and ns.lowrank_refresh_core == "ns"
    pos[51] = "fp8"
    r, _ = _render(tmp_path, W, pos)
    assert r.returncode == 2 and "msign_precision (52)" in r.stderr


def test_dimuon_wrapper_renders_explicitly(tmp_path, monkeypatch):
    import sys
    from lora_playground.train import make_parser
    monkeypatch.setenv("PYTHON_REAL", sys.executable)
    W = "scripts/sweep/sweep_dimuon_generic.sh"
    pos = ["3e-2", "dimuon-lora", "0", "m", "d", "256", "constant"] + [""] * 13
    pos[7:10] = ["4", "100", "50"]
    r, argv = _render(tmp_path, W, pos)
    assert r.returncode == 0, r.stderr
    assert (_val(argv, "--dimuon_msign"), _val(argv, "--msign_precision"), _val(argv, "--muon_ns_steps")) == \
        ("vendored", "fp32", "5")
    pos[17:20] = ["gram", "fp16", "5"]
    r, argv = _render(tmp_path, W, pos)
    assert r.returncode == 0, r.stderr
    ns, _ = make_parser().parse_known_args(argv[1:])
    assert (ns.dimuon_msign, ns.msign_precision, ns.muon_ns_steps) == ("gram", "fp16", 5)
    pos[17:20] = ["vendored", "fp16", "5"]
    r, _ = _render(tmp_path, W, pos)
    assert r.returncode == 2 and "dimuon_msign (18)" in r.stderr

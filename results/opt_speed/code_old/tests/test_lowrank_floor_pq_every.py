"""--lowrank_floor_pq_every N (lowrank_floor_ref="prequential"): the ridge selector observes the gradient only on steps
t % N == 0; and --lowrank_refresh_every_frac F (refresh every max(1, round(F * max_steps)) steps).

Checked: N = 1 is the default and equals an omitted flag bitwise; with N > 1 the window moments (a1, a2, a3) and count
are exactly the N = 1 run's per-step increments summed over the sampled steps (same gradients, same frozen metric);
the first window's CV fold counts hold only sampled steps; a checkpoint resumed mid-window continues the subsampled
window bitwise; N < 1 and N != 1 without "prequential" refuse; the train.py resolver and guards; the recipe wrapper
renders both flags explicitly (positionals 47, 48), the argv re-parses to the same values, and a conflicting
positional 14 exits 2.
"""
import os
import stat
import subprocess
from pathlib import Path

import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR, build_optimizer
from tests.test_lowrank_floor_prequential import PROD, Tiny, _plant

REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh"
KEY = ((24, 20), "A")


def _opt(**kw):
    torch.manual_seed(0)
    m = Tiny(24)
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    kw.setdefault("lowrank_state", "fp32")
    kw.setdefault("lowrank_floor_ref", "prequential")
    return m, LR(m, lr=1e-2, **PROD, lowrank_rank=3, lowrank_oversample=2, **kw)


def _grads(m, t):
    g = torch.Generator().manual_seed(1000 + t)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g)


def test_default_is_one_and_bitwise_equal_to_omitted():
    m0, o0 = _opt(lowrank_refresh_every=4)
    m1, o1 = _opt(lowrank_refresh_every=4, lowrank_floor_pq_every=1)
    assert o0.lowrank_floor_pq_every == 1
    for t in range(1, 10):
        _grads(m0, t)
        _grads(m1, t)
        o0.step()
        o1.step()
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)
    for k, s in o0._lr_store.items():
        for name in ("Pc", "Pm", "Pn", "Ph", "Pk"):
            assert torch.equal(s[name], o1._lr_store[k][name]), (k, name)


def test_moments_are_the_sampled_steps_increments():
    """In a planted refreshed window (c fixed until the next refresh, so N does not change the trajectory of the
    planted side's metric), N = 3's (a1, a2, a3) = Σ over t in {3, 6} of the N = 1 run's per-step increments."""
    N, T = 3, 7
    runs = {}
    for n in (1, N):
        m, o = _opt(lowrank_refresh_every=10 ** 9, lowrank_floor_pq_every=n)
        o._pq_fill()
        s = _plant(o)
        incs = []
        for t in range(1, T + 1):
            before = s["Pm"][0].clone()
            _grads(m, t)
            o.step()
            incs.append(s["Pm"][0] - before)
        runs[n] = (s, incs)
    s1, inc1 = runs[1]
    sN, incN = runs[N]
    want = sum(inc1[t - 1] for t in range(1, T + 1) if t % N == 0)
    torch.testing.assert_close(sN["Pm"][0], want, rtol=1e-6, atol=0)
    assert float(sN["Pn"][0]) == T // N and float(s1["Pn"][0]) == T
    for t in range(1, T + 1):
        if t % N:
            assert torch.equal(incN[t - 1], torch.zeros_like(incN[t - 1]))
    assert (inc1[0] > 0).all()                  # a1, a2, a3 > 0: the planted window was observed


def test_first_window_cv_counts_only_sampled_steps():
    m, o = _opt(lowrank_refresh_every=10 ** 9, lowrank_floor_pq_every=2)
    for t in range(1, 8):
        _grads(m, t)
        o.step()
    for s in o._lr_store.values():
        assert torch.equal(s["Pk"].sum(-1), torch.full_like(s["Pk"].sum(-1), 3.0))     # t = 2, 4, 6
        assert (s["Pc"] > o._pq_cnum).all() and torch.isfinite(s["Pc"]).all()


def test_checkpoint_resume_mid_window_is_bitwise(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper, _step_once, _ToyModel

    def make(model):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", lowrank_rank=2, lowrank_oversample=1,
                               lowrank_refresh_every=4, lowrank_state="fp32", lowrank_floor_ref="prequential",
                               lowrank_floor_pq_every=3)

    def init(model):
        for p in model.parameters():
            nn.init.normal_(p, std=0.3)
        return model
    x, y = torch.randn(2, 8), torch.randn(2, 8)
    torch.manual_seed(0)
    Wrap = _PeftLikeWrapper
    src_model = Wrap(init(_ToyModel()))
    src = make(src_model.inner)
    assert src.lowrank_floor_pq_every == 3                     # reaches the class through build_optimizer
    for _ in range(7):                                         # refresh at 4; window 5..7 sampled at 6
        _step_once(src_model.inner, src, x, y)
    assert float(src.pair_state[0]["lrPn_A"]) == 1.0
    ckpt = ckpt_dir_for_step(tmp_path / "pq", step=7)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=7,
                    total_tokens=1, resume_segment=0, cfg_snapshot={"command": "test"})
    torch.manual_seed(99)
    dst_model = Wrap(init(_ToyModel()))
    dst = make(dst_model.inner)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    for _ in range(6):                                         # samples 9, 12; refreshes at 8, 12
        _step_once(src_model.inner, src, x, y)
        _step_once(dst_model.inner, dst, x, y)
    for (k, a), (_, b) in zip(src_model.inner.named_parameters(), dst_model.inner.named_parameters()):
        assert torch.equal(a, b), k
    for k, s in src._lr_store.items():
        for name in ("Pc", "Pm", "Pn"):
            assert torch.equal(s[name], dst._lr_store[k][name]), (k, name)


def test_refusals():
    with pytest.raises(ValueError, match=">= 1"):
        _opt(lowrank_floor_pq_every=0)
    for floor in ("diag_max", "lambda_max"):
        with pytest.raises(ValueError, match="prequential"):
            _opt(lowrank_floor_ref=floor, lowrank_floor_pq_every=10)
    _opt(lowrank_floor_ref="diag_max", lowrank_floor_pq_every=1)


def test_train_resolver_and_guards():
    from lora_playground.train import build_optimizer_from_args, lowrank_refresh_every_from_args, make_parser
    P = make_parser()
    a = P.parse_args([])
    assert a.lowrank_refresh_every is None and a.lowrank_refresh_every_frac is None and a.lowrank_floor_pq_every == 1
    assert lowrank_refresh_every_from_args(a) == 200
    assert lowrank_refresh_every_from_args(P.parse_args(["--lowrank_refresh_every", "25"])) == 25
    a = P.parse_args(["--max_steps", "1125", "--lowrank_refresh_every_frac", "0.1"])
    assert lowrank_refresh_every_from_args(a) == 112                     # round(112.5) (banker's) = 112
    a = P.parse_args(["--max_steps", "9000", "--lowrank_refresh_every_frac", "0.1"])
    assert lowrank_refresh_every_from_args(a) == 900
    assert lowrank_refresh_every_from_args(P.parse_args(["--max_steps", "3", "--lowrank_refresh_every_frac",
                                                         "0.01"])) == 1
    assert P.parse_args(["--lowrank_refresh_every_frac", "none"]).lowrank_refresh_every_frac is None
    with pytest.raises(ValueError, match="mutually exclusive"):
        lowrank_refresh_every_from_args(P.parse_args(["--lowrank_refresh_every", "200",
                                                      "--lowrank_refresh_every_frac", "0.1"]))
    with pytest.raises(ValueError, match="> 0"):
        lowrank_refresh_every_from_args(P.parse_args(["--lowrank_refresh_every_frac", "0"]))
    for flag, val in (("--lowrank_floor_pq_every", "10"), ("--lowrank_refresh_every_frac", "0.1")):
        a = P.parse_args(["--optimizer", "kl-diag-polar-lora", flag, val])
        with pytest.raises(ValueError, match="kl-lowrank-polar-lora option"):
            build_optimizer_from_args(a, Tiny(), "kl-diag-polar-lora", None, None)


def _render(tmp_path, pos):
    stub = tmp_path / "python"
    out = tmp_path / "argv"
    stub.write_text(f'#!/bin/bash\nif [ "$1" = "-m" ]; then exec {os.environ.get("PYTHON_REAL", "python3")} "$@"; '
                    f'fi\nprintf "%s\\n" "$@" > {out}\n')
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "COMPILE": "0", "STEP_COMPILE_MODE": "off",
           "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "ic")}
    env.pop("CHECKPOINT_DIR", None)
    r = subprocess.run(["bash", str(WRAPPER), *pos], env=env, cwd=REPO, capture_output=True, text=True)
    return r, (out.read_text().split("\n")[:-1] if r.returncode == 0 else None)


def _pos(**at):
    p = ["0.2", "kl-lowrank-polar-lora"] + [""] * 46            # 48 positionals; "" = wrapper default
    for i, v in at.items():
        p[int(i[1:]) - 1] = v
    return p


@pytest.fixture
def real_python(monkeypatch):
    import sys
    monkeypatch.setenv("PYTHON_REAL", sys.executable)


def test_wrapper_renders_both_flags_explicitly(tmp_path, real_python):
    from lora_playground.train import lowrank_refresh_every_from_args, make_parser
    r, argv = _render(tmp_path, _pos())
    assert r.returncode == 0, r.stderr
    i = argv.index("--lowrank_floor_pq_every")
    assert argv[i + 1] == "1"
    assert argv[argv.index("--lowrank_refresh_every") + 1] == "200"
    assert argv[argv.index("--lowrank_refresh_every_frac") + 1] == "none"
    ns, _ = make_parser().parse_known_args(argv[1:])
    assert ns.lowrank_floor_pq_every == 1 and lowrank_refresh_every_from_args(ns) == 200

    r, argv = _render(tmp_path, _pos(p46="prequential", p47="10", p48="0.1", p20="1125"))
    assert r.returncode == 0, r.stderr
    assert "--lowrank_refresh_every" not in argv
    assert argv[argv.index("--lowrank_refresh_every_frac") + 1] == "0.1"
    assert argv[argv.index("--lowrank_floor_pq_every") + 1] == "10"
    ns, _ = make_parser().parse_known_args(argv[1:])
    assert ns.lowrank_floor_pq_every == 10 and ns.lowrank_floor_ref == "prequential"
    assert lowrank_refresh_every_from_args(ns) == 112

    r, argv = _render(tmp_path, _pos(p14="200", p48="0.1"))     # the generator writes the default literally
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("at,msg", [(dict(p14="100", p48="0.1"), "conflicts"),
                                    (dict(p47="0"), "lowrank_floor_pq_every (47)"),
                                    (dict(p47="x"), "lowrank_floor_pq_every (47)")])
def test_wrapper_rejects(tmp_path, real_python, at, msg):
    r, _ = _render(tmp_path, _pos(**at))
    assert r.returncode == 2 and msg in r.stderr, r.stderr

"""--cw_rside_whiten {msign, expected_gram} (kl-lowrank-polar-lora, precond one-sided): the r side of the direction is
msign's instantaneous Gram (default) or the EMA Gram L of the whitened gradients plus a held-out ridge.

Checked: the default equals an omitted flag bitwise and adds no state; at step 1 (L = the step's own whitened-gradient
Gram, tau = RSW_TAU0, and the Nesterov input proportional to the gradient) the expected_gram step equals the msign
step with its polar replaced by an eigh float64 L^-1/2; _rsw_apply matches an eigh reference on stored folds; the
ridge selector picks the same tau as scripts/diag/rside_msign_vs_gram.ridge_select (same grid points); a run resumed
from a mid-run checkpoint continues bitwise; an msign run refuses expected_gram state; the compiled step and
unsupported configs refuse; train.py and the recipe wrapper (positional 49) render the flag explicitly.
"""
import importlib.util
import os
import stat
import subprocess
from pathlib import Path

import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR, build_optimizer
from tests.test_lowrank_floor_prequential import PROD, Tiny

REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh"


def _opt(seed=0, **kw):
    torch.manual_seed(seed)
    m = Tiny(24)
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    kw.setdefault("lowrank_state", "fp32")
    return m, LR(m, lr=1e-2, **PROD, lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4, **kw)


def _grads(m, t):
    g = torch.Generator().manual_seed(1000 + t)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g)


def _run(m, o, steps, t0=1):
    for t in range(t0, t0 + steps):
        _grads(m, t)
        o.step()


def test_default_is_bitwise_and_stateless():
    m0, o0 = _opt()
    m1, o1 = _opt(cw_rside_whiten="msign")
    assert o0.cw_rside_whiten == "msign" and not o0._rsw_on
    _run(m0, o0, 9)
    _run(m1, o1, 9)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)
    assert not any(k.startswith("rs") for st in o1.pair_state.values() for k in st)


def test_step1_equals_msign_step_with_eigh_expected_gram_core():
    m1, o1 = _opt(cw_rside_whiten="expected_gram")
    m0, o0 = _opt()
    tau0 = LR.RSW_TAU0

    def isqrt64(L):
        lam, V = torch.linalg.eigh(L.double())
        return (V * lam.rsqrt().unsqueeze(-2)) @ V.transpose(-2, -1)

    def core(zA, zB):
        # step 1: the Nesterov input b1 m_1 + (1 - b1) g is proportional to g, so z ∝ Z_g, and the EMA L is the
        # step's own Gram exactly; L^-1/2 is scale-free up to the ridge, which is relative (tau tr(L)/r).
        out = []
        for X, LA in ((zA, zA @ zA.transpose(-2, -1)), (zB, zB.transpose(-2, -1) @ zB)):
            r = LA.shape[-1]
            LA = LA.double()
            LA = LA + (tau0 * LA.diagonal(dim1=-2, dim2=-1).sum(-1) / r).view(-1, 1, 1) * torch.eye(r).double()
            out.append(isqrt64(LA))
        return (out[0] @ zA.double()).float(), (zB.double() @ out[1]).float()
    o0._polar_pair = core
    o0._polar_pair_ok = lambda *a: True        # route the msign step through the patched pair polar
    _grads(m0, 1)
    _grads(m1, 1)
    P0 = [p.detach().clone() for p in m0.parameters()]
    o0.step()
    o1.step()
    for p0, a, b in zip(P0, m0.parameters(), m1.parameters()):
        da, db = a - p0, b - p0
        assert ((da - db).norm() / da.norm()).item() < 1e-4
    assert all(torch.isnan(s["T"]).all() for st in o1._rsw_store.values() for s in st.values())   # no selection at t=1


def test_selection_and_state_shapes():
    m, o = _opt(cw_rside_whiten="expected_gram")
    _run(m, o, 12)
    for p in m.parameters():
        assert torch.isfinite(p).all()
    for idxs, st in o._rsw_store.items():
        r = o.pairs[idxs[0]][0].shape[0]
        for s in st.values():
            assert s["G"].shape == (len(idxs), 2, r, r) and s["W"].shape == (len(idxs), 2)
            assert torch.isfinite(s["T"]).all() and (s["W"] > 0).all()
    assert o.pair_state[0]["rsG_A"].shape == (2, 4, 4) and o.pair_state[0]["rsT_B"].shape == ()


def test_apply_matches_eigh_reference():
    m, o = _opt(cw_rside_whiten="expected_gram")
    _run(m, o, 5)
    for idxs, st in o._rsw_store.items():
        n, r = len(idxs), o.pairs[idxs[0]][0].shape[0]
        zA, zB = torch.randn(n, r, 17), torch.randn(n, 13, r)
        gA, gB = o._rsw_apply(list(idxs), zA, zB)
        ref = []
        for side in ("A", "B"):
            s = st[side]
            Lf = s["G"].double() / s["W"].double().unsqueeze(-1).unsqueeze(-1)
            L = Lf.mean(1)
            c = s["T"].double() * L.diagonal(dim1=-2, dim2=-1).sum(-1) / r
            lam, V = torch.linalg.eigh(L + c.view(-1, 1, 1) * torch.eye(r).double())
            ref.append((V * lam.rsqrt().unsqueeze(-2)) @ V.transpose(-2, -1))
        rA, rB = ref[0] @ zA.double(), zB.double() @ ref[1]
        assert ((gA.double() - rA).norm() / rA.norm()).item() < 1e-4
        assert ((gB.double() - rB).norm() / rB.norm()).item() < 1e-4


def _offline_module():
    spec = importlib.util.spec_from_file_location("rside_msign_vs_gram", REPO / "scripts/diag/rside_msign_vs_gram.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_selector_matches_offline_ridge_select():
    off = _offline_module()
    assert set(round(t, 9) for t in LR.RSW_TAUS) <= set(round(float(t), 9) for t in off.TAUS)
    g = torch.Generator().manual_seed(3)
    n, r, N = 6, 8, 10
    # per pair a planted spectrum; folds = mean Grams of N draws each
    S = torch.zeros(n, 2, r, r)
    for f in range(2):
        for _ in range(N):
            X = torch.randn(n, r, 40, generator=g) * torch.logspace(0, -2, r).view(1, r, 1)
            S[:, f] += X @ X.transpose(-2, -1) / 40
    c_off, tau_off, _ = off.ridge_select(S[:, 0], S[:, 1], N, N)
    m, o = _opt(cw_rside_whiten="expected_gram")
    s = {"G": S / N, "W": torch.ones(n, 2), "T": torch.full((n,), float("nan"))}
    tau, edge = o._rsw_select(s)
    assert torch.allclose(tau, tau_off, rtol=1e-5), (tau, tau_off)


def test_checkpoint_resume_is_bitwise(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper, _step_once, _ToyModel

    def make(model, whiten="expected_gram"):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", cw_merged_fro=True, lowrank_rank=2,
                               lowrank_oversample=1, lowrank_refresh_every=4, lowrank_state="fp32",
                               cw_rside_whiten=whiten)

    def init(model):
        for p in model.parameters():
            nn.init.normal_(p, std=0.3)
        return model
    x, y = torch.randn(2, 8), torch.randn(2, 8)
    torch.manual_seed(0)
    src_model = _PeftLikeWrapper(init(_ToyModel()))
    src = make(src_model.inner)
    assert src._rsw_on                                        # reaches the class through build_optimizer
    for _ in range(13):                                       # selections at 2, 10; refreshes at 4, 8, 12
        _step_once(src_model.inner, src, x, y)
    ckpt = ckpt_dir_for_step(tmp_path / "rsw", step=13)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=13,
                    total_tokens=1, resume_segment=0, cfg_snapshot={"command": "test"})
    torch.manual_seed(99)
    dst_model = _PeftLikeWrapper(init(_ToyModel()))
    dst = make(dst_model.inner)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    for _ in range(9):                                        # crosses the selection at 20
        _step_once(src_model.inner, src, x, y)
        _step_once(dst_model.inner, dst, x, y)
    for a, b in zip(src_model.parameters(), dst_model.parameters()):
        assert torch.equal(a, b)
    torch.manual_seed(5)
    ms_model = _PeftLikeWrapper(init(_ToyModel()))
    with pytest.raises(ValueError, match="cw_rside_whiten='expected_gram' state"):
        load_checkpoint(ckpt, bare_model=ms_model, optimizer=make(ms_model.inner, "msign"), scheduler=None)


def test_refusals():
    with pytest.raises(ValueError, match="msign' or 'expected_gram"):
        _opt(cw_rside_whiten="x")
    with pytest.raises(ValueError, match="requires precond='one-sided'"):
        torch.manual_seed(0)
        m = Tiny(24)
        LR(m, lr=1e-2, **{**PROD, "precond": "product"}, lowrank_rank=3, lowrank_oversample=2,
           lowrank_state="fp32", cw_rside_whiten="expected_gram")
    with pytest.raises(ValueError, match="requires precond='one-sided'"):
        torch.manual_seed(0)
        LR(Tiny(24), lr=1e-2, **{**PROD, "cw_merged_fro": False}, lowrank_rank=3, lowrank_oversample=2,
           lowrank_state="fp32", cw_rside_whiten="expected_gram")
    m, o = _opt(cw_rside_whiten="expected_gram")
    with pytest.raises(ValueError, match="eager-only"):
        o.enable_step_compile()


def test_train_flag_and_guard():
    from lora_playground.train import build_optimizer_from_args, make_parser
    P = make_parser()
    assert P.parse_args([]).cw_rside_whiten == "msign"
    assert P.parse_args(["--cw_rside_whiten", "expected_gram"]).cw_rside_whiten == "expected_gram"
    a = P.parse_args(["--optimizer", "kl-diag-polar-lora", "--cw_rside_whiten", "expected_gram"])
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
    p = ["0.2", "kl-lowrank-polar-lora"] + [""] * 47            # 49 positionals; "" = wrapper default
    for i, v in at.items():
        p[int(i[1:]) - 1] = v
    return p


def test_wrapper_renders_flag_explicitly(tmp_path, monkeypatch):
    import sys
    from lora_playground.train import make_parser
    monkeypatch.setenv("PYTHON_REAL", sys.executable)
    r, argv = _render(tmp_path, _pos())
    assert r.returncode == 0, r.stderr
    assert argv[argv.index("--cw_rside_whiten") + 1] == "msign"
    r, argv = _render(tmp_path, _pos(p29="one-sided", p28="1", p49="expected_gram"))
    assert r.returncode == 0, r.stderr
    assert argv[argv.index("--cw_rside_whiten") + 1] == "expected_gram"
    ns, _ = make_parser().parse_known_args(argv[1:])
    assert ns.cw_rside_whiten == "expected_gram"
    r, _ = _render(tmp_path, _pos(p49="bogus"))
    assert r.returncode == 2 and "cw_rside_whiten (49)" in r.stderr

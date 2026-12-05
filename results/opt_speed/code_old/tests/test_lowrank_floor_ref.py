"""lowrank_floor_ref (LowRankCurvatureWhitenLoRA): the d-side metric's damping floor relative to λ_max of the full
diag + rank-k metric instead of its max diagonal.

"diag_max" (default) must be bitwise the existing step and add no state. "lambda_max" applies
M' = M0 + δ·λ_max(M0)·I, M0 = D0^1/2 R̂ D0^1/2 (D0 = q/q_max undamped), in the I + U'(K' - I)U'ᵀ closed form; checked
against a dense eigh reference on a constructed metric with λ_max ≫ max diag. With no rank-k part it reduces to the
diag_max step. Its state round-trips through a checkpoint, an old checkpoint without it refits at the first step,
the wrapper renders the flag explicitly (positional 46) and train.py parses it back.
"""
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR, build_optimizer

REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh"
PROD = dict(kl_coupled=True, soap_v=False, diag_metric=True, use_polar=True, cw_nesterov=True,
            precond_method="gram_ns", cw_picard_iters=1)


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


def _run(steps, m=None, opt=None, **kw):
    if m is None:
        torch.manual_seed(0)
        m = Tiny()
        for p in m.parameters():
            nn.init.normal_(p, std=0.3)
        kw.setdefault("lowrank_state", "fp32")
        opt = LR(m, lr=1e-2, **PROD, lowrank_rank=3, lowrank_oversample=2, **kw)
    t0 = int(opt.pair_state[0]["step"])
    for t in range(t0 + 1, t0 + steps + 1):
        g = torch.Generator().manual_seed(1000 + t)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        opt.step()
    return m, opt


@pytest.mark.parametrize("state", ["fp32", "compact"])
def test_default_is_diag_max_bitwise_and_adds_no_state(state):
    m0, o0 = _run(9, lowrank_refresh_every=4, lowrank_state=state)
    m1, o1 = _run(9, lowrank_refresh_every=4, lowrank_state=state, lowrank_floor_ref="diag_max")
    assert o0.lowrank_floor_ref == "diag_max" and not o0._lf_on
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(p0, p1)
    assert not any(k.startswith("lrF") for st in o0.pair_state.values() for k in st)


def test_no_lowrank_part_is_the_diag_max_step():
    """Before the first refresh (K = 1) λ_max(M0) = max D0 = 1, so c = δ and the step is bitwise diag_max's."""
    m0, _ = _run(5, lowrank_refresh_every=10 ** 9)
    m1, o1 = _run(5, lowrank_refresh_every=10 ** 9, lowrank_floor_ref="lambda_max")
    assert o1._lf_on
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(p0, p1)
    # a refit of a pair whose rank-k part is the identity (K = 1) gives λ_max(M0) = max D0 = 1 and K' = 1
    s = o1._lr_store[((24, 20), "A")]
    s["nref"].fill_(1)
    o1._lf_refit(s, [0])
    torch.testing.assert_close(s["Fl"][0], torch.tensor(1.0), rtol=1e-6, atol=0)
    torch.testing.assert_close(s["FK"][0], torch.ones(3), rtol=0, atol=1e-6)


def _constructed(opt, side="A", K=(40.0, 1e-6, 0.3)):
    """Pair 0's `side`: a diagonal spread over 3 decades and a rank-3 part whose K = 40 direction sits on the
    top-D coordinates, so λ_max(M0) ≫ max diag(M0); one K below every floor. Q (or P) = Dw, so the live D0 is the
    refresh's."""
    s = opt._lr_store[((24, 20), side)]
    d, k = s["Dw"].shape[1], s["K"].shape[1]
    g = torch.Generator().manual_seed(7)
    Dw = torch.logspace(-3, 0, d)[torch.randperm(d, generator=g)] * 2.5
    top = Dw.argsort(descending=True)
    X = torch.randn(d, k, generator=g)
    X[:, 0] = 0
    X[top[:6], 0] = 1.0
    U = torch.linalg.qr(X)[0]
    s["U"][0].copy_(U)
    s["K"][0].copy_(torch.tensor(K))
    s["Dw"][0].copy_(Dw)
    s["nref"][0] = 1
    opt.pair_state[0]["Q" if side == "A" else "P"].copy_(Dw)
    opt.pair_state[0]["P" if side == "A" else "Q"].fill_(1.0)
    return Dw, U, torch.tensor(K)


@pytest.mark.parametrize("side", ["A", "B"])
def test_closed_form_matches_dense_and_floors_the_spectrum(side):
    _, opt = _run(1, lowrank_refresh_every=10 ** 9, lowrank_floor_ref="lambda_max")
    Dw, U, K = _constructed(opt, side)
    opt._lf_sync()                                              # Fn = 0 != nref = 1: refit
    s = opt._lr_store[((24, 20), side)]
    assert int(s["Fn"][0]) == 1
    D0 = (Dw / Dw.max()).double()
    U, K = U.double(), K.double()
    M0 = D0.sqrt()[:, None] * (torch.eye(len(D0), dtype=torch.float64) + (U * (K - 1)) @ U.T) * D0.sqrt()[None]
    lam0 = torch.linalg.eigvalsh(M0)
    assert lam0[-1] / D0.max() > 10           # the regime the change targets: λ_max(M0) ≫ max D0 = 1
    torch.testing.assert_close(s["Fl"][0].double(), lam0[-1], rtol=1e-5, atol=0)
    delta = opt._lf_delta()
    c = delta * lam0[-1]
    ref = M0 + c * torch.eye(len(D0), dtype=torch.float64)
    D, Up, Kp = opt.applied_dside_factors(0, side)
    Dd = D.double()
    Mp = Dd.sqrt()[:, None] * (torch.eye(len(D0), dtype=torch.float64)
                               + (Up.double() * (Kp.double() - 1)) @ Up.double().T) * Dd.sqrt()[None]
    torch.testing.assert_close(Mp, ref, rtol=0, atol=2e-6 * lam0[-1].item())
    lmin = torch.linalg.eigvalsh(Mp)[0]
    assert lmin >= c * (1 - 1e-3), (lmin.item(), c.item())
    # the diag_max operator's floor sits below δ·λ_max(M0): what the option fixes
    Mold = (D0 + delta).sqrt()[:, None] * (torch.eye(len(D0), dtype=torch.float64) + (U * (K - 1)) @ U.T) \
        * (D0 + delta).sqrt()[None]
    assert torch.linalg.eigvalsh(Mold)[0] < 0.5 * c
    # the step's whitening is a factor of M'^-1 (A: x Φ, Φ = D^-1/2 N on the right; B mirrored on the left)
    idxs = [0]
    lr = opt._lowrank_group(idxs)
    x = Dw.unsqueeze(0)
    Dm = opt._rdinv_side(idxs, side, x)
    torch.testing.assert_close(Dm[0].square().reciprocal(), D, rtol=1e-6, atol=0)
    d = len(D0)
    eye = torch.eye(d).unsqueeze(0)
    if side == "A":
        Wh = opt._lowrank_isqrt(lr, "A", eye * Dm.unsqueeze(1))[0].double()
        got = Wh @ Wh.T
    else:
        Wh = opt._lowrank_isqrt(lr, "B", Dm.unsqueeze(-1) * eye)[0].double()
        got = Wh.T @ Wh
    torch.testing.assert_close(got, torch.linalg.inv(ref), rtol=2e-4, atol=2e-4 / c.item() * 1e-3)
    opt._lr_cache = {}


def test_floored_run_is_finite_and_differs_after_refresh():
    m0, _ = _run(9, lowrank_refresh_every=4)
    m1, o1 = _run(9, lowrank_refresh_every=4, lowrank_floor_ref="lambda_max")
    assert all(torch.isfinite(p).all() for p in m1.parameters())
    assert any((p0 - p1).abs().max() > 1e-7 for p0, p1 in zip(m0.parameters(), m1.parameters()))
    for s in o1._lr_store.values():
        assert torch.equal(s["Fn"], s["nref"]) and (s["Fl"] >= 1 - 1e-6).all() and (s["FK"] > 0).all()


def test_refusals_and_rank_zero():
    with pytest.raises(ValueError, match="lowrank_floor_ref must be"):
        _run(0, lowrank_floor_ref="trace")
    with pytest.raises(ValueError, match="lowrank_floor_ref='lambda_max' requires"):
        _run(0, lowrank_floor_ref="lambda_max", lowrank_innovation="current")
    torch.manual_seed(0)
    m = Tiny()
    opt = LR(m, lr=1e-2, **PROD, lowrank_rank=0, lowrank_floor_ref="lambda_max")
    assert not opt._lf_on


def _ckpt_helpers():
    from tests.test_checkpoint import _PeftLikeWrapper, _ToyModel, _equal_state, _step_once
    return _PeftLikeWrapper, _ToyModel, _equal_state, _step_once


@pytest.mark.parametrize("state", ["fp32", "compact"])
def test_checkpoint_roundtrip_and_old_checkpoint_refits(tmp_path, state):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    Wrap, Toy, equal_state, step_once = _ckpt_helpers()

    def make(model, floor):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, lowrank_rank=2, lowrank_oversample=1, lowrank_refresh_every=2,
                               lowrank_state=state, lowrank_floor_ref=floor)

    def init(model):
        for p in model.parameters():
            nn.init.normal_(p, std=0.3)
        return model

    x, y = torch.randn(2, 8), torch.randn(2, 8)
    for src_floor in ("lambda_max", "diag_max"):
        torch.manual_seed(0)
        src_model = Wrap(init(Toy()))
        src_opt = make(src_model.inner, src_floor)
        assert src_opt.lowrank_floor_ref == src_floor                  # flag reaches the class via build_optimizer
        for _ in range(4):                                             # refreshes at 2 and 4
            step_once(src_model.inner, src_opt, x, y)
        ckpt = ckpt_dir_for_step(tmp_path / src_floor, step=4)
        save_checkpoint(ckpt, bare_model=src_model, optimizer=src_opt, scheduler=None, step=4,
                        total_tokens=1, resume_segment=0, cfg_snapshot={"command": "test"})
        torch.manual_seed(99)
        dst_model = Wrap(init(Toy()))
        dst_opt = make(dst_model.inner, "lambda_max")
        load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst_opt, scheduler=None)
        if src_floor == "lambda_max":
            assert "lrFT_A" in src_opt.pair_state[0]
            equal_state(src_opt, dst_opt)
            for _ in range(3):
                step_once(src_model.inner, src_opt, x, y)
                step_once(dst_model.inner, dst_opt, x, y)
            for (k, a), (_, b) in zip(src_model.inner.named_parameters(), dst_model.inner.named_parameters()):
                assert torch.equal(a, b), k
        else:                                                          # no floor state saved: refit on first step
            assert all(int(s["Fn"].max()) == 0 for s in dst_opt._lr_store.values())
            ref = {key: s["nref"].clone() for key, s in dst_opt._lr_store.items()}
            dst_opt._lf_sync()
            for key, s in dst_opt._lr_store.items():
                assert torch.equal(s["Fn"], ref[key]) and int(ref[key].max()) > 0
            for _ in range(2):
                step_once(dst_model.inner, dst_opt, x, y)
            assert all(torch.isfinite(p).all() for p in dst_model.inner.parameters())


def test_metric_vs_truth_reads_the_floored_operator():
    sys.path.insert(0, str(REPO / "scripts" / "diag"))   # bootstrap: diagnostic script, not a package
    from metric_vs_truth import used_dense, used_state
    _, opt = _run(1, lowrank_refresh_every=10 ** 9, lowrank_floor_ref="lambda_max")
    _constructed(opt, "A")
    opt._lf_sync()
    D, U, K, nref, _ = used_state(opt, [0])[(0, "A")]
    D2, U2, K2 = opt.applied_dside_factors(0, "A")
    assert nref == 1 and torch.equal(D, D2) and torch.equal(U, U2) and torch.equal(K, K2)
    lam = torch.linalg.eigvalsh(used_dense(D.double(), U.double(), K.double()))
    assert lam[0] >= opt._lf_delta() * float(opt._lr_store[((24, 20), "A")]["Fl"][0]) * (1 - 1e-3)


def test_train_guard_other_optimizer():
    from lora_playground.train import build_optimizer_from_args, make_parser
    a = make_parser().parse_args(["--optimizer", "kl-diag-polar-lora", "--lowrank_floor_ref", "lambda_max"])
    with pytest.raises(ValueError, match="kl-lowrank-polar-lora option"):
        build_optimizer_from_args(a, Tiny(), "kl-diag-polar-lora", None, None)
    assert make_parser().parse_args([]).lowrank_floor_ref == "diag_max"


@pytest.mark.parametrize("val", ["diag_max", "lambda_max"])
def test_wrapper_argv_roundtrip(tmp_path, val):
    """The wrapper renders --lowrank_floor_ref explicitly for both values (positional 46), train.py's parser reads
    the same value back, and the omitted positional renders diag_max."""
    stub = tmp_path / "python"
    out = tmp_path / "argv"
    stub.write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" > {out}\n')
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "COMPILE": "0", "STEP_COMPILE_MODE": "off",
           "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "ic")}
    env.pop("CHECKPOINT_DIR", None)
    pos = ["0.2", "kl-lowrank-polar-lora"] + [""] * 43          # 45 positionals; "" = wrapper default
    for args in ([*pos, val], pos if val == "diag_max" else None):
        if args is None:
            continue
        subprocess.run(["bash", str(WRAPPER), *args], env=env, check=True, cwd=REPO)
        argv = out.read_text().split("\n")[:-1]
        assert argv[0] == "train_lora.py"
        i = argv.index("--lowrank_floor_ref")
        assert argv[i + 1] == val
        from lora_playground.train import make_parser
        ns, _ = make_parser().parse_known_args(argv[1:])
        assert ns.lowrank_floor_ref == val


def test_wrapper_rejects_bad_value(tmp_path):
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    (tmp_path / "python").write_text("#!/bin/bash\nexit 0\n")
    (tmp_path / "python").chmod(0o755)
    pos = ["0.2"] + [""] * 44 + ["bogus"]
    r = subprocess.run(["bash", str(WRAPPER), *pos], env=env, cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 2 and "lowrank_floor_ref (46)" in r.stderr


def test_floor_state_into_diag_max_run_refuses(tmp_path, monkeypatch):
    """A lambda_max checkpoint resumed with diag_max raises at load (the step's metric would change silently);
    LOWRANK_FLOOR_ALLOW_DROP=1 discards the state and the run continues on diag_max."""
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    Wrap, Toy, _, step_once = _ckpt_helpers()

    def make(model, floor):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, lowrank_rank=2, lowrank_oversample=1, lowrank_refresh_every=2,
                               lowrank_floor_ref=floor)
    torch.manual_seed(0)
    src = Wrap(Toy())
    for p in src.parameters():
        nn.init.normal_(p, std=0.3)
    opt = make(src.inner, "lambda_max")
    x, y = torch.randn(2, 8), torch.randn(2, 8)
    for _ in range(3):
        step_once(src.inner, opt, x, y)
    ckpt = ckpt_dir_for_step(tmp_path, step=3)
    save_checkpoint(ckpt, bare_model=src, optimizer=opt, scheduler=None, step=3, total_tokens=1, resume_segment=0,
                    cfg_snapshot={"command": "test"})
    dst = Wrap(Toy())
    monkeypatch.delenv("LOWRANK_FLOOR_ALLOW_DROP", raising=False)
    with pytest.raises(ValueError, match="lowrank_floor_ref='lambda_max' state"):
        load_checkpoint(ckpt, bare_model=dst, optimizer=make(dst.inner, "diag_max"), scheduler=None)
    monkeypatch.setenv("LOWRANK_FLOOR_ALLOW_DROP", "1")
    o2 = make(dst.inner, "diag_max")
    load_checkpoint(ckpt, bare_model=dst, optimizer=o2, scheduler=None)
    assert not any(k.startswith("lrF") for st in o2.pair_state.values() for k in st)
    step_once(dst.inner, o2, x, y)
    assert all(torch.isfinite(p).all() for p in dst.inner.parameters())

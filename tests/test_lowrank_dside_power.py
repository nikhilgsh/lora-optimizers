"""--lowrank_dside_power {1, 0.5} (kl-lowrank-polar-lora): net d-side power of the direction.

p = 1 (default): z = M S, W = msign(z) Sᵀ, S = D^-1/2 (I + U(K^-1/2 - I)Uᵀ), S Sᵀ = Q̂^-1.
p = 1/2 (DiMuon's split): S½ = D^-1/4 (I + U(K^-1/4 - I)Uᵀ), S½ S½ᵀ = N^-1, N = D^1/4 R̂^1/2 D^1/4.

Checked: p = 1 equals an omitted flag bitwise; the applied S½ equals the dense D^-1/4 R̂^-1/4 and S½ S½ᵀ the dense
D^-1/4 R̂^-1/2 D^-1/4 (= Q̂^-1/2 when D is constant); the step's pre-msign matrix is the p = 1 one times S⁻¹ S½ and its
W is msign(z) S½ᵀ; refusals; a checkpoint resumed mid-run continues bitwise; train.py forwards and records the flag;
the recipe wrapper renders it explicitly (positional 50) and rejects other values.
"""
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
    kw.setdefault("lowrank_refresh_every", 3)
    return m, LR(m, lr=1e-2, **PROD, lowrank_rank=3, lowrank_oversample=2, **kw)


def _grads(m, t):
    g = torch.Generator().manual_seed(1000 + t)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g)


def _run(m, o, t0, t1):
    for t in range(t0, t1):
        _grads(m, t)
        o.step()


def test_default_is_one_and_bitwise_equal_to_omitted():
    m0, o0 = _opt()
    m1, o1 = _opt(lowrank_dside_power=1.0)
    assert o0.lowrank_dside_power == 1.0 and not o0._dside_half
    _run(m0, o0, 1, 11)
    _run(m1, o1, 1, 11)
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)


def _group_ops(o):
    """Per shape group: (idxs, D^-1/2 (n, d) per side, lr dict) of the state the next step reads."""
    out = []
    for idxs in o._lr_groups:
        idxs = list(idxs)
        Q = torch.stack([o.pair_state[i]["Q"] for i in idxs])
        P = torch.stack([o.pair_state[i]["P"] for i in idxs])
        Qi = o._rdinv_side(idxs, "A", Q, partner_trace=P.sum(-1, keepdim=True))
        Pi = o._rdinv_side(idxs, "B", P, partner_trace=Q.sum(-1, keepdim=True))
        lr = o._lowrank_group(idxs)
        o._lr_cache = {}
        out.append((idxs, {"A": Qi, "B": Pi}, lr))
    return out


def _sym_pow(X, p):
    lam, V = torch.linalg.eigh(0.5 * (X + X.T))
    return (V * lam.pow(p)) @ V.T


def test_half_operator_vs_dense():
    m, o = _opt(lowrank_dside_power=0.5)
    _run(m, o, 1, 8)                                        # refreshes at 3, 6: U, K nonzero
    for idxs, Di, lr in _group_ops(o):
        for side in ("A", "B"):
            U, km1, kq = lr[side]
            K = km1 + 1.0
            assert (K - 1.0).abs().max() > 1e-2             # a nontrivial rank-k part
            for j in range(len(idxs)):
                d = U.shape[1]
                I = torch.eye(d)
                Dq = Di[side][j].sqrt()                     # D^-1/4
                # the step's S½ (A: right action on rows; B: left action on columns)
                if side == "A":
                    S = o._lowrank_isqrt({side: tuple(x[j:j + 1] for x in lr[side])}, side,
                                         (I * Dq.unsqueeze(1)).unsqueeze(0))[0]
                else:
                    # z_B = X (D^-1/4 M_B): left operator X D^-1/4; its transpose is the row-form S½ = D^-1/4 X
                    S = (o._lowrank_isqrt({side: tuple(x[j:j + 1] for x in lr[side])}, side,
                                          I.unsqueeze(0))[0] * Dq.unsqueeze(0)).T
                Uj = U[j]
                R = I + (Uj * km1[j]) @ Uj.T                # R̂ = I + U(K - I)Uᵀ
                Rq = _sym_pow(R, -0.25)
                torch.testing.assert_close(Rq, I + (Uj * (K[j].pow(-0.25) - 1)) @ Uj.T, atol=2e-5, rtol=1e-4)
                torch.testing.assert_close(S, Dq.unsqueeze(1) * Rq, atol=2e-5, rtol=1e-4)
                ref = Dq.unsqueeze(1) * _sym_pow(R, -0.5) * Dq.unsqueeze(0)      # D^-1/4 R̂^-1/2 D^-1/4
                torch.testing.assert_close(S @ S.T, ref, atol=2e-5, rtol=1e-4)
                # constant D: N^-1 = Q̂^-1/2 exactly
                c = Dq.mean()
                Qhat = (c ** -4) * R
                torch.testing.assert_close((c * Rq) @ (c * Rq).T, _sym_pow(Qhat, -0.5), atol=2e-5, rtol=1e-4)


def _capture(o):
    rec = []
    o._maybe_dump_pre_polar = lambda t, idxs, zA, zB: rec.append((list(idxs), zA.clone(), zB.clone()))
    return rec


def test_step_is_msign_split_of_the_same_momentum():
    m1, o1 = _opt(lowrank_dside_power=1.0)
    mh, oh = _opt(lowrank_dside_power=0.5)
    _run(m1, o1, 1, 8)
    oh.load_state_dict(o1.state_dict())                    # same momentum / metric state in both
    for i in o1.pair_state:
        for k, v in o1.pair_state[i].items():
            if torch.is_tensor(v) and k in oh.pair_state[i] and oh.pair_state[i][k].shape == v.shape:
                oh.pair_state[i][k].copy_(v)
    for k, s in o1._lr_store.items():
        for name, v in s.items():
            oh._lr_store[k][name].copy_(v)
    for a, b in zip(m1.parameters(), mh.parameters()):
        b.data.copy_(a.data)
    ops1 = {tuple(g): (Di, lr) for g, Di, lr in _group_ops(o1)}
    opsh = {tuple(g): (Di, lr) for g, Di, lr in _group_ops(oh)}
    r1, rh = _capture(o1), _capture(oh)
    P0 = [p.detach().clone() for p in mh.parameters()]
    _grads(m1, 8)
    _grads(mh, 8)
    o1.step()
    oh.step()
    pars = list(mh.parameters())
    for (g, z1A, z1B), (_, zhA, zhB) in zip(r1, rh):
        Di1, lr1 = ops1[tuple(g)]
        Dih, lrh = opsh[tuple(g)]
        for j, i in enumerate(g):
            for side, z1, zh in (("A", z1A[j], zhA[j]), ("B", z1B[j], zhB[j])):
                U, km1, _ = lr1[side]
                K = km1[j] + 1.0
                d = U.shape[1]
                I = torch.eye(d)
                R = I + (U[j] * km1[j]) @ U[j].T
                D = Di1[side][j]                            # D^-1/2
                S1 = D.unsqueeze(1) * _sym_pow(R, -0.5)
                Sh = D.sqrt().unsqueeze(1) * _sym_pow(R, -0.25)
                if side == "A":                             # z_A = M S (row form)
                    M = z1 @ torch.linalg.inv(S1)
                    torch.testing.assert_close(zh, M @ Sh, atol=1e-4, rtol=1e-3)
                    Uz, _, Vz = torch.linalg.svd(zh, full_matrices=False)
                    W = (Uz @ Vz) @ Sh.T
                    dX = P0[2 * i] - pars[2 * i].detach()
                else:
                    M = torch.linalg.inv(S1.T) @ z1          # z_B = Sᵀ M_B (left operator)
                    torch.testing.assert_close(zh, Sh.T @ M, atol=1e-4, rtol=1e-3)
                    Uz, _, Vz = torch.linalg.svd(zh, full_matrices=False)
                    W = Sh @ (Uz @ Vz)
                    dX = P0[2 * i + 1] - pars[2 * i + 1].detach()
                cos = (W * dX).sum() / (W.norm() * dX.norm())
                assert cos > 0.99, (i, side, cos.item())


def test_refusals():
    with pytest.raises(ValueError, match="1 or 0.5"):
        _opt(lowrank_dside_power=0.25)
    with pytest.raises(ValueError, match="diag_max"):
        _opt(lowrank_dside_power=0.5, lowrank_floor_ref="lambda_max")
    with pytest.raises(ValueError, match="lowrank_rank > 0"):
        torch.manual_seed(0)
        LR(Tiny(24), lr=1e-2, **PROD, lowrank_rank=0, lowrank_dside_power=0.5)
    _opt(lowrank_dside_power=0.5)


def test_checkpoint_resume_is_bitwise(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper, _step_once, _ToyModel

    def make(model):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", cw_merged_fro=True, lowrank_rank=2,
                               lowrank_oversample=1, lowrank_refresh_every=4, lowrank_state="fp32",
                               lowrank_dside_power=0.5)

    def init(model):
        for p in model.parameters():
            nn.init.normal_(p, std=0.3)
        return model
    x, y = torch.randn(2, 8), torch.randn(2, 8)
    torch.manual_seed(0)
    src_model = _PeftLikeWrapper(init(_ToyModel()))
    src = make(src_model.inner)
    assert src.lowrank_dside_power == 0.5 and src._dside_half          # reaches the class through build_optimizer
    for _ in range(6):
        _step_once(src_model.inner, src, x, y)
    ckpt = ckpt_dir_for_step(tmp_path / "dp", step=6)
    save_checkpoint(ckpt, bare_model=src_model, optimizer=src, scheduler=None, step=6,
                    total_tokens=1, resume_segment=0, cfg_snapshot={"command": "test"})
    torch.manual_seed(99)
    dst_model = _PeftLikeWrapper(init(_ToyModel()))
    dst = make(dst_model.inner)
    load_checkpoint(ckpt, bare_model=dst_model, optimizer=dst, scheduler=None)
    _equal_state(src, dst)
    for _ in range(6):
        _step_once(src_model.inner, src, x, y)
        _step_once(dst_model.inner, dst, x, y)
    for (k, a), (_, b) in zip(src_model.inner.named_parameters(), dst_model.inner.named_parameters()):
        assert torch.equal(a, b), k


def test_train_parser_and_guard():
    from lora_playground.train import build_optimizer_from_args, make_parser
    P = make_parser()
    assert P.parse_args([]).lowrank_dside_power == 1.0
    assert P.parse_args(["--lowrank_dside_power", "0.5"]).lowrank_dside_power == 0.5
    with pytest.raises(SystemExit):
        P.parse_args(["--lowrank_dside_power", "0.25"])
    a = P.parse_args(["--optimizer", "kl-diag-polar-lora", "--lowrank_dside_power", "0.5"])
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
    p = ["0.2", "kl-lowrank-polar-lora"] + [""] * 48            # 50 positionals; "" = wrapper default
    for i, v in at.items():
        p[int(i[1:]) - 1] = v
    return p


@pytest.fixture
def real_python(monkeypatch):
    import sys
    monkeypatch.setenv("PYTHON_REAL", sys.executable)


def test_wrapper_renders_flag_explicitly(tmp_path, real_python):
    from lora_playground.train import make_parser
    for val, want in (("", "1.0"), ("1", "1.0"), ("0.5", "0.5")):
        r, argv = _render(tmp_path, _pos(p50=val))
        assert r.returncode == 0, r.stderr
        assert argv[argv.index("--lowrank_dside_power") + 1] == want
        ns, _ = make_parser().parse_known_args(argv[1:])
        assert ns.lowrank_dside_power == float(want)
    r, _ = _render(tmp_path, _pos(p50="0.25"))
    assert r.returncode == 2 and "lowrank_dside_power (50)" in r.stderr, r.stderr

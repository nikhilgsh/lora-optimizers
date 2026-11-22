"""head_block_base: head-block-diagonal base under the Nystrom rank-k part (LowRankCurvatureWhitenLoRA).

Off must be bitwise the current step; head_dim = 1 must reduce to the diagonal base; the block EMA and the damped
blocks are SPD; the whitening / un-whitening the step applies equal the explicit formula for
M = H̃^1/2 (I + U(K-I)Uᵀ) H̃^1/2; non-head sides' directions are untouched; a run resumed from an off state
starts from the diagonal it had; the wrapper renders the flag explicitly both ways and train.py parses it back.
"""
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import lora_playground.optim as optim_mod
from lora_playground.optim import build_optimizer, head_block_damped_isqrt
from lora_playground.utils import collect_lora_pairs_named

REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh"


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class Attn(nn.Module):
    def __init__(self, d, H, Hkv, h, r):
        super().__init__()
        self.q_proj = Lora(d, H * h, r)
        self.k_proj = Lora(d, Hkv * h, r)
        self.v_proj = Lora(d, Hkv * h, r)
        self.o_proj = Lora(H * h, d, r)
        self.up_proj = Lora(d, 2 * d, r)          # a non-attention pair (no head side)


class Tiny(nn.Module):
    def __init__(self, H=4, Hkv=2, h=4, r=3):
        super().__init__()
        d = H * h
        self.config = SimpleNamespace(num_attention_heads=H, num_key_value_heads=Hkv, head_dim=h, hidden_size=d)
        self.layers = nn.ModuleList([Attn(d, H, Hkv, h, r) for _ in range(2)])


def _model(**kw):
    torch.manual_seed(0)
    m = Tiny(**kw)
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    return m


def _noise(t, k, p):
    g = torch.Generator().manual_seed(1000 * t + k)
    # correlated within heads so the block statistic has real off-diagonal mass
    x = torch.randn(p.shape, generator=g)
    return x + 0.8 * x.roll(1, dims=-1) + 0.5 * x.roll(1, dims=0)


RECIPE = dict(optimizer_type="kl-lowrank-polar-lora", lr=1e-2, precond_method="gram_ns", cw_picard_iters=1,
              cw_nesterov=True, polar_method="polar_express", muon_ns_steps=8, precond="one-sided", cw_merged_fro=True,
              lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4, lowrank_state="fp32",
              curvature_beta=0.9)


def _run(steps, model_kw=None, m=None, opt=None, t0=0, **kw):
    if m is None:
        m = _model(**(model_kw or {}))
        opt = build_optimizer(m, **{**RECIPE, **kw})
    for t in range(t0 + 1, t0 + steps + 1):
        for k, p in enumerate(m.parameters()):
            p.grad = _noise(t, k, p)
        opt.step()
    return m, opt


def test_off_is_bitwise_default():
    m0, o0 = _run(9)
    m1, o1 = _run(9, head_block_base="off")
    assert o1.head_block_base == "off" and not o1._hb_on
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)


def test_layout_from_config():
    m = _model()
    opt = build_optimizer(m, **RECIPE, head_block_base="on")
    names = [n for _, _, n in collect_lora_pairs_named(m)]
    exp = [{"B": 4} if any(x in n for x in ("q_proj", "k_proj", "v_proj")) else {"A": 4} if "o_proj" in n else {}
           for n in names]
    assert opt._hb_layout == exp


@pytest.mark.parametrize("state", ["fp32", "compact"])
def test_head_dim_one_equals_diagonal(state):
    # h = 1: every head block is 1 x 1 = the diagonal entry, so the base is D exactly (rounding only),
    # across refreshes (steps 4, 8).
    kw = dict(model_kw=dict(H=16, Hkv=8, h=1, r=3), lowrank_state=state)
    m0, _ = _run(10, head_block_base="off", **kw)
    m1, o1 = _run(10, head_block_base="on", **kw)
    assert o1._hb_on
    for a, b in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


def _group_Q_P(opt, idxs):
    S = opt.pair_state
    return torch.stack([S[i]["Q"] for i in idxs]), torch.stack([S[i]["P"] for i in idxs])


def test_blocks_spd_and_offdiag_present():
    m, opt = _run(10, head_block_base="on")
    n_side = 0
    for i, lay in enumerate(opt._hb_layout):
        for side, h in lay.items():
            H = opt.pair_state[i][f"hbH_{side}"]
            ev = torch.linalg.eigvalsh(0.5 * (H + H.mT))
            assert ev.min() >= -1e-6 * ev.max(), (i, side, ev.min())
            off = H - torch.diag_embed(H.diagonal(dim1=-2, dim2=-1))
            assert off.norm() > 0.05 * H.norm()                         # the statistic is not diagonal
            q = opt.pair_state[i]["Q" if side == "A" else "P"]
            isq, lam, _ = head_block_damped_isqrt(H.unsqueeze(0), q.unsqueeze(0), opt.delta)
            assert lam.min() >= opt.delta * (1 - 1e-5)
            # diag of H̃ = the diagonal base D (relative-damped, variant A)
            Ht = torch.linalg.inv(isq[0] @ isq[0])
            D = (q / q.max() + opt.delta)
            torch.testing.assert_close(Ht.diagonal(dim1=-2, dim2=-1).flatten(), D, rtol=1e-3, atol=1e-6)
            Hw = opt.pair_state[i][f"hbHw_{side}"]
            assert torch.linalg.eigvalsh(0.5 * (Hw + Hw.mT)).min() >= -1e-6 * Hw.abs().max()
            n_side += 1
    assert n_side == 8


def test_applied_metric_equals_formula():
    """The step's whitening Φ(x) = x H̃^-1/2 R̂^-1/2 and un-whitening Ψ(y) = y R̂^-1/2 H̃^-1/2 (A side; B mirrored):
    Φ(I) Φ(I)ᵀ = M⁻¹ for M = H̃^1/2 R̂ H̃^1/2 (realized_dside_metric), and the polar direction
    Ψ(msign(Φ(m))) = msign(m M^-1/2) M^-1/2 (PoLoRA's direction with the dense metric)."""
    m, opt = _run(9, head_block_base="on")                           # refreshes at 4, 8
    done = 0
    for idxs in opt._lr_groups:
        idxs = list(idxs)
        Q, P = _group_Q_P(opt, idxs)
        opt._hb_cur = {}                         # fresh eigh, as realized_dside_metric (and an eigh step) uses
        opt._hb_prepare(idxs, Q, P)
        lr = opt._lowrank_group(idxs)
        for side in ("A", "B"):
            for j in opt._hb_sel(idxs, side):
                i = idxs[j]
                M = opt.realized_dside_metric(i, side)
                d = M.shape[0]
                lam, V = torch.linalg.eigh(M)
                Mih = (V * lam.rsqrt()) @ V.T
                n = len(idxs)
                if side == "A":
                    eye = torch.eye(d).expand(n, d, d).clone()
                    Phi = lambda x: opt._lowrank_isqrt(lr, "A", opt._hb_apply(idxs, "A", x, x.clone()))
                    Psi = lambda y: opt._hb_apply(idxs, "A", opt._lowrank_isqrt(lr, "A", y),
                                                  opt._lowrank_isqrt(lr, "A", y).clone())
                    Wh = Phi(eye)[j].double()
                    torch.testing.assert_close(Wh @ Wh.T, torch.linalg.inv(M), rtol=2e-3, atol=2e-3)
                    mm = torch.randn(n, 3, d)
                    z = Phi(mm)
                    U_, _, Vt = torch.linalg.svd(z[j].double(), full_matrices=False)
                    dirA = Psi((U_ @ Vt).float().expand(n, -1, -1).clone())[j].double()
                    U2, _, V2t = torch.linalg.svd(mm[j].double() @ Mih, full_matrices=False)
                    ref = (U2 @ V2t) @ Mih
                else:
                    eye = torch.eye(d).expand(n, d, d).clone()
                    Phi = lambda x: opt._lowrank_isqrt(lr, "B", opt._hb_apply(idxs, "B", x, x.clone()))
                    Psi = lambda y: opt._hb_apply(idxs, "B", opt._lowrank_isqrt(lr, "B", y),
                                                  opt._lowrank_isqrt(lr, "B", y).clone())
                    Wh = Phi(eye)[j].double()
                    torch.testing.assert_close(Wh.T @ Wh, torch.linalg.inv(M), rtol=2e-3, atol=2e-3)
                    mm = torch.randn(n, d, 3)
                    z = Phi(mm)
                    U_, _, Vt = torch.linalg.svd(z[j].double(), full_matrices=False)
                    dirA = Psi((U_ @ Vt).float().expand(n, -1, -1).clone())[j].double()
                    U2, _, V2t = torch.linalg.svd(Mih @ mm[j].double(), full_matrices=False)
                    ref = Mih @ (U2 @ V2t)
                torch.testing.assert_close(dirA, ref, rtol=2e-3, atol=2e-4)
                done += 1
    assert done == 8


def test_non_head_sides_unchanged(monkeypatch):
    """Same state on both arms, with a non-diagonal block EMA injected in the on arm: the pre-magnitude directions
    W_A, W_B that merged_fro_step receives are bitwise equal on every non-head side and differ on the head sides."""
    seen = {"off": [], "on": []}
    real = optim_mod.merged_fro_step
    arm = {"cur": None}

    def spy(Aw, Bw, WA, WB, *a, **k):
        if arm["cur"] is not None:
            seen[arm["cur"]].append((WA.clone(), WB.clone()))
        return real(Aw, Bw, WA, WB, *a, **k)

    monkeypatch.setattr(optim_mod, "merged_fro_step", spy)
    m0, o0 = _run(5, head_block_base="off")
    m1, o1 = _run(5, head_block_base="on")
    # put the on arm in the off arm's exact state, then make its block statistic non-diagonal
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        p1.data.copy_(p0.data)
    for i in o0.pair_state:
        for k, v in o0.pair_state[i].items():
            if isinstance(v, torch.Tensor) and k in o1.pair_state[i]:
                o1.pair_state[i][k].copy_(v)
            elif not isinstance(v, torch.Tensor):
                o1.pair_state[i][k] = v
    for st, lay in zip(o1.pair_state.values(), o1._hb_layout):
        for side in lay:
            H = st[f"hbH_{side}"]
            X = torch.randn(H.shape[0], H.shape[1], 2 * H.shape[1]) * 1e-2
            H.add_(X @ X.mT)
    o1._hb_cur = {}                              # recompute the eigenbasis on the next step (as after a load)
    for name, (m, o) in (("off", (m0, o0)), ("on", (m1, o1))):
        arm["cur"] = name
        _run(1, m=m, opt=o, t0=5)
    assert len(seen["off"]) == len(seen["on"]) > 0
    n_head = n_other = 0
    for (WA0, WB0), (WA1, WB1), idxs in zip(seen["off"], seen["on"], o1._lr_groups):
        for j, i in enumerate(idxs):
            lay = o1._hb_layout[i]
            for side, W0, W1 in (("A", WA0, WA1), ("B", WB0, WB1)):
                if side in lay:
                    assert not torch.allclose(W0[j], W1[j], atol=1e-4)
                    n_head += 1
                else:
                    assert torch.equal(W0[j], W1[j]), (i, side)
                    n_other += 1
    assert n_head == 8 and n_other == 2 * 10 - 8


def test_resume_from_off_state_starts_from_diagonal():
    """An on optimizer loaded with an off run's state (no hb keys) seeds H = diag(Q|P), Hw = diag(Dw), so its first
    step equals the off run's next step (rounding), including the sketch update."""
    m0, o0 = _run(6, head_block_base="off")                         # refresh at 4: Dw != 1
    m1 = _model()
    o1 = build_optimizer(m1, **RECIPE, head_block_base="on")
    for p0, p1 in zip(m0.parameters(), m1.parameters()):
        p1.data.copy_(p0.data)
    for i in o0.pair_state:
        for k, v in o0.pair_state[i].items():
            if isinstance(v, torch.Tensor):
                o1.pair_state[i][k].copy_(v)
            else:
                o1.pair_state[i][k] = v
    _run(1, m=m0, opt=o0, t0=6)       # one step: afterwards the block EMA has off-diagonal mass and the arms differ
    _run(1, m=m1, opt=o1, t0=6)
    for a, b in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)
    for key, s0 in o0._lr_store.items():
        torch.testing.assert_close(s0["Ny"], o1._lr_store[key]["Ny"], rtol=1e-4, atol=1e-6)


def test_refusals():
    m = _model()
    opt = build_optimizer(m, **RECIPE, head_block_base="on")
    with pytest.raises(ValueError, match="eager-only"):
        opt.enable_step_compile(mode="reduce-overhead")
    with pytest.raises(ValueError, match="one-sided"):
        build_optimizer(_model(), **{**RECIPE, "precond": "product"}, head_block_base="on")
    with pytest.raises(ValueError, match="head_block_base must be"):
        build_optimizer(_model(), **RECIPE, head_block_base="yes")
    m = _model()
    del m.config
    with pytest.raises(ValueError, match="num_attention_heads"):
        build_optimizer(m, **RECIPE, head_block_base="on")
    m = _model()
    m.config.head_dim = 3                                           # 16 = 4 heads x 4, not x 3
    with pytest.raises(ValueError, match="heads x 3"):
        build_optimizer(m, **RECIPE, head_block_base="on")


def test_train_guard_other_optimizer():
    from lora_playground.train import build_optimizer_from_args, make_parser
    a = make_parser().parse_args(["--optimizer", "kl-diag-polar-lora", "--head_block_base", "on"])
    with pytest.raises(ValueError, match="kl-lowrank-polar-lora option"):
        build_optimizer_from_args(a, _model(), "kl-diag-polar-lora", None, None)


@pytest.mark.parametrize("val", ["off", "on"])
def test_wrapper_argv_roundtrip(tmp_path, val):
    """The wrapper renders --head_block_base explicitly for both values (positional 44), and train.py's parser
    reads the same value back; the omitted positional renders off."""
    stub = tmp_path / "python"
    out = tmp_path / "argv"
    stub.write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" > {out}\n')
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "COMPILE": "0", "STEP_COMPILE_MODE": "off",
           "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "ic")}
    env.pop("CHECKPOINT_DIR", None)
    pos = ["0.2", "kl-lowrank-polar-lora"] + [""] * 41          # 43 positionals; "" = wrapper default
    for args in ([*pos, val], pos if val == "off" else None):
        if args is None:
            continue
        subprocess.run(["bash", str(WRAPPER), *args], env=env, check=True, cwd=REPO)
        argv = out.read_text().split("\n")[:-1]
        assert argv[0] == "train_lora.py"
        i = argv.index("--head_block_base")
        assert argv[i + 1] == val
        from lora_playground.train import make_parser
        ns, _ = make_parser().parse_known_args(argv[1:])
        assert ns.head_block_base == val


def test_wrapper_rejects_bad_value(tmp_path):
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    (tmp_path / "python").write_text("#!/bin/bash\nexit 0\n")
    (tmp_path / "python").chmod(0o755)
    pos = ["0.2"] + [""] * 42 + ["bogus"]
    r = subprocess.run(["bash", str(WRAPPER), *pos], env=env, cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 2 and "head_block_base (44)" in r.stderr

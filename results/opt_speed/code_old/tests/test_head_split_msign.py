"""head_split_msign: per-attention-head msign of the q_proj / k_proj B direction (CurvatureWhitenLoRA).

Off must be bitwise the current step; on with one head per q/k pair must equal off; on, each head's
h x r block of the pre-normalization direction (the polar output z_B) is orthonormal; non-q/k pairs
are unchanged; the sweep wrapper renders the flag explicitly both ways and train.py parses it back.
"""
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lora_playground.optim import build_optimizer

REPO = Path(__file__).resolve().parents[1]
WRAPPER = REPO / "scripts/sweep/sweep_protagonist_lowrank_9k_preempt.sh"


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class Attn(nn.Module):
    """q: H x h rows, k/v: Hkv x h rows, o: d_model rows -- q and o share a shape group, k and v too."""

    def __init__(self, d, H, Hkv, h, r):
        super().__init__()
        self.q_proj = Lora(d, H * h, r)
        self.k_proj = Lora(d, Hkv * h, r)
        self.v_proj = Lora(d, Hkv * h, r)
        self.o_proj = Lora(H * h, d, r)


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
    return torch.randn(p.shape, generator=g)


RECIPE = dict(optimizer_type="kl-lowrank-polar-lora", lr=1e-2, precond_method="gram_ns", cw_picard_iters=1,
              cw_nesterov=True, polar_method="polar_express", muon_ns_steps=8, precond="one-sided", cw_merged_fro=True,
              lowrank_rank=3, lowrank_oversample=2, lowrank_refresh_every=4, lowrank_state="fp32")


def _run(steps, model_kw=None, **kw):
    m = _model(**(model_kw or {}))
    opt = build_optimizer(m, **{**RECIPE, **kw})
    for t in range(1, steps + 1):
        for k, p in enumerate(m.parameters()):
            p.grad = _noise(t, k, p)
        opt.step()
    return m, opt


def _names(m):
    return [n for n, _ in m.named_parameters()]


def test_off_is_bitwise_default():
    m0, o0 = _run(9)
    m1, o1 = _run(9, head_split_msign="off")
    assert o1.head_split_msign == "off"
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)


def test_one_head_equals_off():
    # H = Hkv = 1: each q/k head block is the whole d_out x r matrix -> same msign as off.
    kw = dict(model_kw=dict(H=1, Hkv=1, h=8, r=3))
    m0, _ = _run(9, head_split_msign="off", **kw)
    m1, o1 = _run(9, head_split_msign="qk", **kw)
    assert o1.head_split_msign == "qk"
    for a, b in zip(m0.parameters(), m1.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_per_head_blocks_orthonormal_and_others_unchanged():
    m = _model()
    opt = build_optimizer(m, **RECIPE, head_split_msign="qk")
    names = [n for _, _, n in __import__("lora_playground.utils", fromlist=["x"]).collect_lora_pairs_named(m)]
    dims = opt._head_split_dim
    assert [bool(d) for d in dims] == [("q_proj" in n or "k_proj" in n) for n in names]
    h = 4
    # Capture z_B before and after the head split in the real grouped step.
    seen = []
    orig = opt._head_split_B

    def spy(zB_pre, zB_out, idxs):
        out = orig(zB_pre, zB_out, idxs)
        seen.append((list(idxs), zB_out.clone(), out.clone()))
        return out

    opt._head_split_B = spy
    for k, p in enumerate(m.parameters()):
        p.grad = _noise(1, k, p)
    opt.step()
    assert seen
    n_split = 0
    for idxs, before, after in seen:
        for j, gi in enumerate(idxs):
            if dims[gi]:
                blocks = after[j].reshape(-1, h, after.shape[-1])          # (heads, h, r)
                sv = torch.linalg.svdvals(blocks)
                torch.testing.assert_close(sv, torch.ones_like(sv), rtol=0, atol=2e-2)
                # and the whole-matrix msign is NOT per-head orthonormal (the split changed something)
                assert not torch.allclose(before[j], after[j], atol=1e-3)
                n_split += 1
            else:
                assert torch.equal(before[j], after[j])               # non-q/k rows untouched
    assert n_split == 4                                                # q, k in each of 2 layers


def test_non_qk_updates_unchanged():
    m0, _ = _run(1, head_split_msign="off")
    m1, _ = _run(1, head_split_msign="qk")
    for n, a, b in zip(_names(m0), m0.parameters(), m1.parameters()):
        if "q_proj" in n or "k_proj" in n:
            if "lora_B" in n:
                assert not torch.allclose(a, b)
        else:
            assert torch.equal(a, b), n


def test_step_compile_refused():
    m = _model()
    opt = build_optimizer(m, **RECIPE, head_split_msign="qk")
    with pytest.raises(ValueError, match="eager-only"):
        opt.enable_step_compile(mode="reduce-overhead")


def test_needs_heads_in_config():
    m = _model()
    del m.config
    with pytest.raises(ValueError, match="num_attention_heads"):
        build_optimizer(m, **RECIPE, head_split_msign="qk")


@pytest.mark.parametrize("val", ["off", "qk"])
def test_wrapper_argv_roundtrip(tmp_path, val):
    """The wrapper renders --head_split_msign explicitly for both values (positional 43), and train.py's parser
    reads the same value back; the omitted positional renders off."""
    stub = tmp_path / "python"
    out = tmp_path / "argv"
    stub.write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" > {out}\n')
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "COMPILE": "0", "STEP_COMPILE_MODE": "off",
           "TORCHINDUCTOR_CACHE_DIR": str(tmp_path / "ic")}
    env.pop("CHECKPOINT_DIR", None)
    pos = ["0.2", "kl-lowrank-polar-lora"] + [""] * 40          # 42 positionals; "" = wrapper default
    for args in ([*pos, val], pos if val == "off" else None):
        if args is None:
            continue
        subprocess.run(["bash", str(WRAPPER), *args], env=env, check=True, cwd=REPO)
        argv = out.read_text().split("\n")[:-1]
        assert argv[0] == "train_lora.py"
        i = argv.index("--head_split_msign")
        assert argv[i + 1] == val
        from lora_playground.train import make_parser
        ns, _ = make_parser().parse_known_args(argv[1:])
        assert ns.head_split_msign == val


def test_wrapper_rejects_bad_value(tmp_path):
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    (tmp_path / "python").write_text("#!/bin/bash\nexit 0\n")
    (tmp_path / "python").chmod(0o755)
    pos = ["0.2"] + [""] * 41 + ["bogus"]
    r = subprocess.run(["bash", str(WRAPPER), *pos], env=env, cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 2 and "head_split_msign (43)" in r.stderr

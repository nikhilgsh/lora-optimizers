"""The port of `lora_playground.checkpoint` onto `ml_utils.checkpoint`.

Pins the three things the port could break silently:
  - a checkpoint written by the PRE-port code (`optimizer.pt`) still resumes,
    and the resumed trajectory is bit-identical to an uninterrupted one;
  - the post-port format resumes bit-identically too;
  - the streamed PEFT adapter file is what `save_pretrained` would have
    written (same keys, same bytes) and `load_adapter` reads it;
plus the atomic-commit hygiene: a killed save's `.tmp` dir is never resolved
and the next save removes it.

CPU-only.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

from lora_playground.checkpoint import (
    LEGACY_OPTIM_FILE,
    OPTIM_STATE_NAME,
    ckpt_dir_for_step,
    load_checkpoint,
    load_optimizer_payload,
    prune_checkpoints,
    save_checkpoint,
)
from tests import legacy_checkpoint_be54dfb as legacy
from tests.test_checkpoint import (
    _PeftLikeWrapper,
    _ToyModel,
    _equal_state,
    _make_optimizer,
    _step_once,
)

_OPTIMIZERS = [
    "adam-lin-lora",
    "adam-polar-product-lora-coupled-spectral-chord-tight",
    "kl-diag-polar-lora",
    "adamw",
]

# kl-diag-polar-lora is built with the precond_method its production sweeps
# pass (gram_ns). Under the build_optimizer default ("eigh") the optimizer's
# `_q_initialized` flag is an attribute, not pair_state, so a resumed run
# re-seeds U_A/U_B with a fresh eigh where the uninterrupted one continues
# with QR -- a pre-existing gap, identical under the pre-port and post-port
# formats, that no checkpoint format can close.
_KWARGS = {"kl-diag-polar-lora": {"precond_method": "gram_ns"}}


def _make(model, optimizer_type):
    from lora_playground.optim import build_optimizer
    return build_optimizer(model, optimizer_type=optimizer_type, lr=1e-3,
                           **_KWARGS.get(optimizer_type, {}))


def _run(save_fn, optimizer_type, tmp_path, K=3, J=4):
    """(reference, resumed) model+optimizer after K+J steps, the resumed one
    saved with `save_fn` at K and loaded by the CURRENT `load_checkpoint`."""
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(2, 8, generator=gen)
    y = torch.randn(2, 8, generator=gen)

    torch.manual_seed(0)
    ref_model = _PeftLikeWrapper(_ToyModel())
    ref_opt = _make(ref_model.inner, optimizer_type)
    for _ in range(K + J):
        _step_once(ref_model.inner, ref_opt, x, y)

    torch.manual_seed(0)
    trial_model = _PeftLikeWrapper(_ToyModel())
    trial_opt = _make(trial_model.inner, optimizer_type)
    for _ in range(K):
        _step_once(trial_model.inner, trial_opt, x, y)
    save_fn(
        ckpt_dir_for_step(tmp_path, step=K),
        bare_model=trial_model, optimizer=trial_opt, scheduler=None,
        step=K, total_tokens=11, resume_segment=0, cfg_snapshot={"k": K},
    )
    del trial_model, trial_opt

    torch.manual_seed(0)
    res_model = _PeftLikeWrapper(_ToyModel())
    res_opt = _make(res_model.inner, optimizer_type)
    info = load_checkpoint(tmp_path, bare_model=res_model, optimizer=res_opt)
    assert info is not None and info["step"] == K and info["total_tokens"] == 11
    for _ in range(J):
        _step_once(res_model.inner, res_opt, x, y)
    return ref_model, ref_opt, res_model, res_opt


def _assert_bit_identical(ref_model, ref_opt, res_model, res_opt):
    ref = dict(ref_model.inner.named_parameters())
    for k, v in res_model.inner.named_parameters():
        assert torch.equal(v, ref[k]), (
            f"{k}: max abs diff {(v - ref[k]).abs().max().item():.3e}")
    _equal_state(ref_opt, res_opt)
    if not getattr(ref_opt, "pair_state", None):
        sa, sb = ref_opt.state_dict()["state"], res_opt.state_dict()["state"]
        assert sa.keys() == sb.keys()
        for i in sa:
            for k, v in sa[i].items():
                assert torch.equal(torch.as_tensor(v), torch.as_tensor(sb[i][k])), (i, k)


@pytest.mark.parametrize("optimizer_type", _OPTIMIZERS)
def test_pre_port_checkpoint_resumes_bit_identically(tmp_path, optimizer_type):
    ref_model, ref_opt, res_model, res_opt = _run(
        legacy.save_checkpoint, optimizer_type, tmp_path)
    ck = ckpt_dir_for_step(tmp_path, 3)
    assert (ck / LEGACY_OPTIM_FILE).is_file(), "legacy writer did not write optimizer.pt"
    assert not (ck / f"{OPTIM_STATE_NAME}.safetensors").exists()
    _assert_bit_identical(ref_model, ref_opt, res_model, res_opt)


@pytest.mark.parametrize("optimizer_type", _OPTIMIZERS)
def test_post_port_checkpoint_resumes_bit_identically(tmp_path, optimizer_type):
    ref_model, ref_opt, res_model, res_opt = _run(
        save_checkpoint, optimizer_type, tmp_path)
    ck = ckpt_dir_for_step(tmp_path, 3)
    assert not (ck / LEGACY_OPTIM_FILE).exists()
    assert (ck / f"{OPTIM_STATE_NAME}.safetensors").is_file()
    meta = json.loads((ck / "meta.json").read_text())
    assert meta["optimizer_state_format"].startswith("ml_utils.checkpoint/")
    _assert_bit_identical(ref_model, ref_opt, res_model, res_opt)


def test_both_formats_yield_the_same_payload(tmp_path):
    """`load_optimizer_payload` gives analysis code one dict shape for both."""
    torch.manual_seed(0)
    model = _PeftLikeWrapper(_ToyModel())
    opt = _make_optimizer(model.inner, "kl-diag-polar-lora")
    for _ in range(2):
        _step_once(model.inner, opt, torch.randn(2, 8), torch.randn(2, 8))
    kw = dict(bare_model=model, optimizer=opt, scheduler=None, step=2,
              total_tokens=0, resume_segment=0, cfg_snapshot={})
    torch.manual_seed(5)
    legacy.save_checkpoint(tmp_path / "old" / "ckpt_step2", **kw)
    torch.manual_seed(5)
    save_checkpoint(tmp_path / "new" / "ckpt_step2", **kw)
    old = load_optimizer_payload(tmp_path / "old" / "ckpt_step2" / LEGACY_OPTIM_FILE)
    new = load_optimizer_payload(tmp_path / "new" / "ckpt_step2")
    assert old.keys() == new.keys()
    assert old["pair_state"].keys() == new["pair_state"].keys()
    for i in old["pair_state"]:
        a, b = old["pair_state"][i], new["pair_state"][i]
        assert a.keys() == b.keys()
        for k in a:
            if isinstance(a[k], torch.Tensor):
                assert torch.equal(a[k], b[k]) and a[k].dtype == b[k].dtype, (i, k)
            else:
                assert a[k] == b[k], (i, k)
    assert torch.equal(old["rng_state"]["torch_cpu"], new["rng_state"]["torch_cpu"])


def test_killed_save_tmp_is_ignored_and_cleaned(tmp_path):
    torch.manual_seed(0)
    model = _PeftLikeWrapper(_ToyModel())
    opt = _make_optimizer(model.inner, "adam-lin-lora")
    kw = dict(bare_model=model, optimizer=opt, scheduler=None,
              total_tokens=0, resume_segment=0, cfg_snapshot={})
    save_checkpoint(ckpt_dir_for_step(tmp_path, 3), step=3, **kw)

    # What an OOM-kill mid-save leaves: a newer-step .tmp, even one that got
    # as far as its meta.json.
    stale = tmp_path / "ckpt_step5.tmp"
    stale.mkdir()
    (stale / "meta.json").write_text(json.dumps({"step": 5}))
    (tmp_path / "ckpt_step2.old").mkdir()

    dst = _PeftLikeWrapper(_ToyModel())
    info = load_checkpoint(tmp_path, bare_model=dst,
                           optimizer=_make_optimizer(dst.inner, "adam-lin-lora"))
    assert info["step"] == 3

    save_checkpoint(ckpt_dir_for_step(tmp_path, 4), step=4, **kw)
    assert not stale.exists() and not (tmp_path / "ckpt_step2.old").exists()
    prune_checkpoints(tmp_path, keep_last=1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt_step4"]


def test_failed_save_leaves_previous_checkpoint_and_no_tmp(tmp_path):
    torch.manual_seed(0)
    model = _PeftLikeWrapper(_ToyModel())
    opt = _make_optimizer(model.inner, "adam-lin-lora")
    kw = dict(bare_model=model, optimizer=opt, scheduler=None, step=3,
              total_tokens=0, resume_segment=0, cfg_snapshot={})
    ck = ckpt_dir_for_step(tmp_path, 3)
    save_checkpoint(ck, **kw)

    class Boom(RuntimeError):
        pass

    def bad_save(path):
        raise Boom()

    model.save_pretrained = bad_save
    with pytest.raises(Boom):
        save_checkpoint(ck, **kw)
    assert (ck / "meta.json").is_file()
    assert not (tmp_path / "ckpt_step3.tmp").exists()


# ── real PEFT adapter ──────────────────────────────────────────────────────

class _Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(16, 16, bias=False)
        self.up_proj = nn.Linear(16, 24, bias=False)

    def forward(self, x):
        return self.up_proj(self.q_proj(x))


def _peft(seed):
    peft = pytest.importorskip("peft")
    torch.manual_seed(0)
    base = _Base()
    m = peft.get_peft_model(base, peft.LoraConfig(
        r=4, lora_alpha=4, target_modules=["q_proj", "up_proj"], lora_dropout=0.0))
    torch.manual_seed(seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_" in n:
                p.normal_()
    return m


def test_streamed_peft_adapter_matches_save_pretrained_and_loads(tmp_path):
    from safetensors.torch import load_file

    src = _peft(seed=1)
    opt = _make_optimizer(src, "adam-lin-lora")
    ck = ckpt_dir_for_step(tmp_path / "ck", 1)
    save_checkpoint(ck, bare_model=src, optimizer=opt, scheduler=None, step=1,
                    total_tokens=0, resume_segment=0, cfg_snapshot={})

    src.save_pretrained(str(tmp_path / "reference"))
    ours = load_file(str(ck / "adapter" / "adapter_model.safetensors"))
    ref = load_file(str(tmp_path / "reference" / "adapter_model.safetensors"))
    assert ours.keys() == ref.keys() and len(ref) == 4
    for k in ref:
        assert torch.equal(ours[k], ref[k]) and ours[k].dtype == ref[k].dtype, k
    assert (ck / "adapter" / "adapter_config.json").is_file()

    dst = _peft(seed=2)
    assert not all(torch.equal(a, b) for a, b in zip(
        [p for n, p in src.named_parameters() if "lora_" in n],
        [p for n, p in dst.named_parameters() if "lora_" in n]))
    load_checkpoint(ck, bare_model=dst, optimizer=_make_optimizer(dst, "adam-lin-lora"))
    for (n, a), (_, b) in zip(src.named_parameters(), dst.named_parameters()):
        assert torch.equal(a, b), n

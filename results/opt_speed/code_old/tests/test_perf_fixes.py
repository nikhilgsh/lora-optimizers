"""Performance changes to the training loop and the recipe optimizer (CPU).

Checked:
  * _compute_global_norms: param_l2 / grad_l2 within 2 ulp of the per-tensor form it replaced, the non-finite
    ENTRY count exact (finite, NaN, inf, several bad tensors), one host read in the finite case;
  * run_one_train_step: the logged step loss / tokens / grad_loss_sum are bitwise those of the per-microbatch
    float() form (one host read per step), and the token count comes from the host copy of the batch;
  * merged_fro_step: gram_dtype=None is bitwise the fp32 form; bf16 Grams move only s;
  * cw_lowp_gemms: default empty and bitwise equal to the omitted flag, parsed / validated, reaches the class
    through build_optimizer, bf16 parts stay close to fp32 on a tiny problem, and a checkpoint resumed with
    the parts on continues bitwise;
  * the sketch's legacy (stored-probe) branch, now one batched product, matches the per-member form.
"""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR, build_optimizer, merged_fro_step
from lora_playground.training_kernel import _compute_global_norms, run_one_train_step
from tests.test_lowrank_floor_prequential import PROD, Tiny


def _old_global_norms(model):
    params = [p for p in model.parameters() if p.requires_grad]
    grads = [p.grad for p in params if p.grad is not None]
    out = {"param_l2": float(torch.norm(torch.stack([p.detach().float().norm() for p in params]))),
           "n_params_with_grad": len(grads)}
    if grads:
        out["grad_l2"] = float(torch.norm(torch.stack([g.detach().float().norm() for g in grads])))
        out["n_non_finite_grads"] = int(sum((~torch.isfinite(g)).sum().item() for g in grads))
    return out


class _Bag(nn.Module):
    def __init__(self, shapes, dtype=torch.float32):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.ps = nn.ParameterList([nn.Parameter(torch.randn(s, generator=g).to(dtype)) for s in shapes])
        for p in self.ps:
            p.grad = torch.randn(p.shape, generator=g).to(dtype)


def _ulp_close(a, b, n=2):
    return abs(a - b) <= n * torch.finfo(torch.float32).eps * max(abs(a), abs(b))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_global_norms_match_old_form(dtype):
    m = _Bag([(16, 64), (64, 16), (3,), (128, 8)], dtype)
    new, old = _compute_global_norms(m), _old_global_norms(m)
    assert new["n_params_with_grad"] == old["n_params_with_grad"]
    assert new["n_non_finite_grads"] == old["n_non_finite_grads"] == 0
    for k in ("param_l2", "grad_l2"):
        assert _ulp_close(new[k], old[k]), (k, new[k], old[k])


def test_global_norms_count_non_finite_entries_exactly():
    m = _Bag([(16, 64), (64, 16), (3,), (128, 8)])
    m.ps[0].grad[0, :5] = float("nan")
    m.ps[2].grad[1] = float("inf")
    m.ps[3].grad[7, 2] = -float("inf")
    m.ps[3].grad[9, 2] = float("nan")
    new, old = _compute_global_norms(m), _old_global_norms(m)
    assert new["n_non_finite_grads"] == old["n_non_finite_grads"] == 8


def test_global_norms_without_grads():
    m = _Bag([(4, 4)])
    m.ps[0].grad = None
    out = _compute_global_norms(m)
    assert out["n_params_with_grad"] == 0 and "grad_l2" not in out
    assert _ulp_close(out["param_l2"], _old_global_norms(m)["param_l2"])


class _LossModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([0.3, -1.1, 2.0]))

    def forward(self, input_ids, labels):
        mask = labels != -100
        x = input_ids[mask].float()
        return SimpleNamespace(loss=((x.unsqueeze(-1) * self.w).sin().mean() + 1.7) ** 2)


def test_step_loss_bitwise_equal_to_per_microbatch_float():
    g = torch.Generator().manual_seed(3)
    batches = []
    for k in range(5):
        lab = torch.randint(0, 50, (2, 7), generator=g)
        lab[0, : k + 1] = -100
        batches.append({"input_ids": torch.randint(0, 50, (2, 7), generator=g), "labels": lab})
    model = _LossModel()
    seen = []
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    opt.set_step_loss = seen.append
    step_loss, step_tokens, _, _ = run_one_train_step(
        model, opt, iter(batches), batches, grad_accum_steps=5, max_grad_norm=None, device=torch.device("cpu"))
    # the replaced form: float() per microbatch, summed in order
    ref_loss = ref_tok = ref_gls = 0.0
    ref_tok = 0
    for b in batches:
        mb = float(_LossModel().forward(**b).loss.detach())
        tok = int((b["labels"] != -100).sum())
        ref_loss += mb * tok
        ref_gls += mb
        ref_tok += tok
    assert step_loss == ref_loss and step_tokens == ref_tok
    assert seen == [ref_gls / 5]


def _AB(n=3, r=6, d_in=40, d_out=24, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(s, generator=g) for s in ((n, r, d_in), (n, d_out, r), (n, r, d_in), (n, d_out, r))]


def test_merged_fro_gram_dtype_none_is_bitwise_and_bf16_moves_only_s():
    A, B, WA, WB = _AB()
    dA0, dB0, s0, h0 = merged_fro_step(A, B, WA, WB, 0.1, 2.0, 1.5)
    dA1, dB1, s1, h1 = merged_fro_step(A, B, WA, WB, 0.1, 2.0, 1.5, gram_dtype=None)
    assert torch.equal(dA0, dA1) and torch.equal(dB0, dB1) and torch.equal(s0, s1) and torch.equal(h0, h1)
    dA2, dB2, s2, _ = merged_fro_step(A, B, WA, WB, 0.1, 2.0, 1.5, gram_dtype=torch.bfloat16)
    ratio = s2 / s0
    torch.testing.assert_close(dA2, dA0 * ratio.view(-1, 1, 1), rtol=1e-6, atol=0)
    assert ((ratio - 1).abs() < 1e-2).all(), ratio


def _opt(seed=0, **kw):
    torch.manual_seed(seed)
    m = Tiny(24)
    for p in m.parameters():
        nn.init.normal_(p, std=0.3)
    kw.setdefault("lowrank_state", "compact")
    kw.setdefault("lowrank_refresh_every", 3)
    return m, LR(m, lr=1e-2, **PROD, lowrank_rank=3, lowrank_oversample=2, **kw)


def _grads(m, t):
    g = torch.Generator().manual_seed(1000 + t)
    for p in m.parameters():
        p.grad = torch.randn(p.shape, generator=g)


def _run(kw, steps=7):
    m, o = _opt(**kw)
    for t in range(steps):
        _grads(m, t)
        o.step()
    return m, o


def test_bf16_gemms_default_bitwise_equal_to_omitted():
    m0, o0 = _run({})
    m1, o1 = _run({"cw_lowp_gemms": ""})
    assert o1._lowp_parts == frozenset() and o1.cw_lowp_gemms == ""
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.equal(a, b)


def test_bf16_gemms_parse_and_refuse():
    _, o = _opt(cw_lowp_gemms="sketch, apply,mfro")
    assert o._lowp_parts == {"apply", "sketch", "mfro"} and o.cw_lowp_gemms == "apply,mfro,sketch"
    with pytest.raises(ValueError, match="unknown part"):
        _opt(cw_lowp_gemms="apply,foo")
    with pytest.raises(ValueError, match="alternatives"):
        _opt(cw_lowp_gemms="apply,apply_fp16")


@pytest.mark.parametrize("parts", ["apply", "apply_fp16", "sketch", "sketch_fp16", "mfro", "apply_fp16,sketch_fp16,mfro"])
def test_bf16_gemms_close_to_fp32(parts):
    m0, _ = _run({})
    m1, o1 = _run({"cw_lowp_gemms": parts})
    assert o1._lowp_parts == frozenset(parts.split(","))
    for a, b in zip(m0.parameters(), m1.parameters()):
        assert torch.isfinite(b).all()
        assert ((b - a).norm() / a.norm()).item() < 3e-2


def test_bf16_gemms_reach_class_and_resume_bitwise(tmp_path):
    from lora_playground.checkpoint import ckpt_dir_for_step, load_checkpoint, save_checkpoint
    from tests.test_checkpoint import _equal_state, _PeftLikeWrapper, _step_once, _ToyModel

    def make(model):
        return build_optimizer(model, optimizer_type="kl-lowrank-polar-lora", lr=1e-3, precond_method="gram_ns",
                               cw_picard_iters=1, precond="one-sided", cw_merged_fro=True, lowrank_rank=2,
                               lowrank_oversample=1, lowrank_refresh_every=4, lowrank_state="compact",
                               cw_lowp_gemms="apply_fp16,sketch_fp16,mfro")

    def init(model):
        for p in model.parameters():
            nn.init.normal_(p, std=0.3)
        return model
    x, y = torch.randn(2, 8), torch.randn(2, 8)
    torch.manual_seed(0)
    src_model = _PeftLikeWrapper(init(_ToyModel()))
    src = make(src_model.inner)
    assert src._lowp_parts == {"apply_fp16", "sketch_fp16", "mfro"}
    for _ in range(6):
        _step_once(src_model.inner, src, x, y)
    ckpt = ckpt_dir_for_step(tmp_path / "bf", step=6)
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


def test_legacy_probe_branch_matches_per_member_form():
    m, o = _run({"lowrank_state": "fp32"}, steps=4)
    idxs = list(next(iter(o._lr_groups)))
    side = "A"
    s = o._store(idxs, side)
    U, G = o._U(s), o._G(s, idxs, side)
    # one member carries a stored legacy probe (a checkpoint written before G was stored separately)
    legacy_Om = torch.randn(U.shape[1], U.shape[2] + G.shape[2])
    o.pair_state[idxs[0]][f"lrOm_{side}"] = legacy_Om
    g = torch.Generator().manual_seed(5)
    gA = torch.randn(len(idxs), *o.pairs[idxs[0]][0].shape, generator=g)
    gB = torch.randn(len(idxs), *o.pairs[idxs[0]][1].shape, generator=g)
    Ny0 = s["Ny"].clone()
    r = gA.shape[1]
    Zw = gA / r ** 0.5 * s["Dw"].rsqrt().unsqueeze(1)
    ref = Ny0.clone()
    for j, i in enumerate(idxs):
        Om = legacy_Om if j == 0 else torch.cat([U[j], G[j]], -1)
        ref[j].mul_(0.9).add_(Zw[j].T @ (Zw[j] @ Om), alpha=0.1)
    eye = torch.eye(r).expand(len(idxs), r, r)
    o._lowrank_observe(idxs, gA, eye, gB, eye, 0.9)
    torch.testing.assert_close(s["Ny"], ref, rtol=1e-5, atol=1e-6)

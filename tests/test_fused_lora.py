"""lorakit.layers.fused_lora: fused LoRA MLP/attention vs stock PEFT on a tiny Llama (CPU)."""
import copy

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

from lorakit.layers.fused_lora import apply_fused_lora, fused_call_counts


def _tiny(dtype, dropout=0.0, r=8, alpha=16, seed=0):
    torch.manual_seed(seed)
    cfg = LlamaConfig(hidden_size=64, intermediate_size=160, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=97,
                      max_position_embeddings=64)
    cfg._attn_implementation = "sdpa"
    m = LlamaForCausalLM(cfg).to(dtype)
    m = get_peft_model(m, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                                     target_modules="all-linear", task_type="CAUSAL_LM"))
    # Non-zero B so every LoRA gradient path is exercised.
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)
    return m


def _batch(seed=1):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, 97, (2, 24), generator=g)
    return {"input_ids": ids, "labels": ids.clone()}


def _loss_and_grads(model, batch):
    model.zero_grad(set_to_none=True)
    out = model(**batch)
    out.loss.backward()
    grads = {n: p.grad.detach().float().clone()
             for n, p in model.named_parameters() if p.requires_grad}
    return out.loss.detach().float(), grads


def _rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize("mode", ["fp32", "bf16"])
def test_fp32_model_matches_peft(mode):
    """fp32 base: both modes compute in fp32, so loss/grads match to fp32 roundoff."""
    ref = _tiny(torch.float32)
    fused = copy.deepcopy(ref)
    counts = apply_fused_lora(fused, mode=mode)
    assert counts == {"mlp": 2, "attn": 2}
    assert fused_call_counts(fused) == {"mlp_fused": 2, "mlp_fallback": 0,
                                        "attn_fused": 2, "attn_fallback": 0}
    b = _batch()
    l0, g0 = _loss_and_grads(ref, b)
    l1, g1 = _loss_and_grads(fused, b)
    assert abs(l0 - l1) < 1e-5
    assert g0.keys() == g1.keys() and len(g0) == 2 * 7 * 2
    for n in g0:
        assert _rel(g1[n], g0[n]) < 1e-4, n


def test_bf16_model_peft_precision_mode():
    """bf16 base + fp32 adapters (PEFT autocast): fp32 mode stays within bf16 roundoff."""
    ref = _tiny(torch.bfloat16)
    # PEFT auto-casts adapters to fp32 on a bf16 base: the production layout.
    assert next(p for p in ref.parameters() if p.requires_grad).dtype == torch.float32
    b = _batch()
    l0, g0 = _loss_and_grads(ref, b)
    for mode, tol in (("fp32", 3e-2), ("bf16", 5e-2)):
        fused = copy.deepcopy(ref)
        apply_fused_lora(fused, mode=mode)
        l1, g1 = _loss_and_grads(fused, b)
        assert abs(l0 - l1) / l0 < 1e-2, mode
        for n in g0:
            assert g1[n].dtype == torch.float32
            assert _rel(g1[n], g0[n]) < tol, (mode, n, _rel(g1[n], g0[n]))


def test_dropout_and_hooks_fall_back():
    ref = _tiny(torch.float32, dropout=0.1)
    fused = copy.deepcopy(ref)
    apply_fused_lora(fused, mode="bf16")
    fused.train()
    assert fused_call_counts(fused)["mlp_fused"] == 0
    fused.eval()  # dropout inactive in eval → fused path eligible
    assert fused_call_counts(fused)["mlp_fused"] == 2
    torch.manual_seed(3)
    ref.train(); fused.train()
    b = _batch()
    torch.manual_seed(5); l0, _ = _loss_and_grads(ref, b)
    torch.manual_seed(5); l1, _ = _loss_and_grads(fused, b)
    assert torch.equal(l0, l1)  # fallback is the stock PEFT forward

    m = _tiny(torch.float32)
    apply_fused_lora(m)
    q = m.base_model.model.model.layers[0].self_attn.q_proj
    h = q.lora_A["default"].register_forward_hook(lambda *a: None)
    assert fused_call_counts(m)["attn_fallback"] == 1
    h.remove()
    assert fused_call_counts(m)["attn_fallback"] == 0


def test_unsupported_model_raises():
    m = torch.nn.Sequential(torch.nn.Linear(4, 4))
    with pytest.raises(ValueError):
        apply_fused_lora(m)
    with pytest.raises(ValueError):
        apply_fused_lora(_tiny(torch.float32), mode="fp16")

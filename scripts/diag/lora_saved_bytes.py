# Unique bytes saved for backward: A trainable (standard LoRA) vs A frozen (LoRA-FA, B only).
# The difference is what caching X for A's gradient actually costs on top of tensors already saved.
import os, torch, collections
from datasets import load_from_disk
from lora_playground.data import PackingCollator
from lora_playground.training_kernel import build_peft_model
dev = torch.device("cuda")
peft = build_peft_model(model_name="meta-llama/Llama-3.2-1B", training_mode="lora", target_modules="all-linear",
    lora_r=16, lora_alpha=16, lora_dropout=0.0, dtype=torch.bfloat16, attn_implementation="sdpa", use_liger=False,
    liger_flce=False, gradient_checkpointing=False, compile_mode=None, device=dev, world_size=1, local_rank=0)
bare, model = peft.bare_model, peft.train_model
ds = load_from_disk("data/openmath_instruct_2_2m_packed_seq2048_llama32/train").select(range(2))
batch = {k: v.to(dev) for k, v in PackingCollator(seq_length=2048, mask_dtype=torch.bfloat16)([ds[0], ds[1]]).items()}
def audit(train_A):
    for n, p in bare.named_parameters():
        if "lora_A" in n: p.requires_grad_(train_A)
    seen = {}
    def pack(t):
        s = t.untyped_storage(); seen[s.data_ptr()] = s.nbytes(); return t
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = model(**batch).loss
    loss.backward(); bare.zero_grad(set_to_none=True)
    return sum(seen.values()) / 2**20
a, fa = audit(True), audit(False)
print(f"saved MiB  A trainable: {a:.0f}   A frozen: {fa:.0f}   extra for A-grad X: {a-fa:.0f} ({100*(a-fa)/a:.1f}%)")
print("adapter dtype:", next(p.dtype for n, p in bare.named_parameters() if "lora_A" in n))
for n, p in bare.named_parameters():
    if "lora_" in n: p.data = p.data.to(torch.bfloat16)
a2, fa2 = audit(True), audit(False)
print(f"bf16 adapters: A trainable: {a2:.0f}   A frozen: {fa2:.0f}   extra for A-grad X: {a2-fa2:.0f} ({100*(a2-fa2)/a2:.1f}%)")

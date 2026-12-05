# Regenerate LoRA A0 for the polon run (seed 0) on CPU, validate against the step-112 A.
import torch
from transformers import set_seed
from safetensors.torch import load_file, save_file
import lora_playground.train as T
set_seed(0)
peft = T.build_peft_model(model_name="meta-llama/Llama-3.2-1B", training_mode="lora",
    target_modules=T.parse_target_modules("all-linear"), lora_r=256, lora_alpha=256, lora_dropout=0.0,
    lora_layers=None, dtype=torch.bfloat16, attn_implementation="sdpa", use_liger=False, liger_flce=False,
    gradient_checkpointing=False, compile_mode=None, random_init_base=False, random_init_overrides=None,
    fused_lora="off", device=torch.device("cpu"), world_size=1, local_rank=0)
A0 = {n: p.detach().float().clone().contiguous() for n, p in peft.bare_model.named_parameters() if "lora_A" in n}
print(len(A0), next(iter(A0)))
save_file(A0, "/mnt/ceph/users/nghosh/lora_ckpt/polon_geometry/A0.safetensors")

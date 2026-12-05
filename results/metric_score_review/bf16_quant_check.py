"""Size of the bf16 weight-rounding error in LoraLLMNet._gn_mb's central difference, in weight space.

LoraLLMNet.hidden runs under torch.autocast(bf16), so every adapted linear uses bf16(W0 + (B±ΔB)(A±ΔA)). The central
difference then sees ΔW_q = (bf16(W+ΔW) - bf16(W-ΔW))/2 instead of ΔW = BΔA + ΔBA. This measures
ρ = ‖ΔW_q - ΔW‖_F / ‖ΔW‖_F for a merged-Frobenius step at the scorer's lr_eff on real step-250 factors, with the
direction from the stored momentum (m_A, m_B) and, as a white contrast, Gaussian directions.
"""
import sys
import torch
from safetensors import safe_open
sys.path.insert(0, "/mnt/home/nghosh/lora/.claude/worktrees/agent-a9ff541596e3e2169")  # review-only import of the branch
from lora_playground.applied_metric import Checkpoint
from lora_playground.optim import merged_fro_step

CK = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12/ckpt250"
BASE = sorted(__import__("glob").glob("/mnt/home/nghosh/ceph/hf_cache/hub/models--meta-llama--Llama-3.2-1B/snapshots/*/model.safetensors"))[0]
LR = 0.12 * (1 - 250 / 9000)
ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ck = Checkpoint(CK)
ad = safe_open(CK + "/adapter/adapter_model.safetensors", "pt")
base = safe_open(BASE, "pt")
akeys = list(ad.keys())
for L, mod in [(0, "q_proj"), (0, "v_proj"), (7, "o_proj"), (8, "down_proj"), (15, "gate_proj"), (15, "k_proj")]:
    grp = "self_attn" if mod in ORDER[:4] else "mlp"
    nm = f"model.layers.{L}.{grp}.{mod}"
    ka = [k for k in akeys if k.endswith(nm + ".lora_A.weight")][0]
    A, B = ad.get_tensor(ka).float(), ad.get_tensor(ka.replace("lora_A", "lora_B")).float()
    W0 = base.get_tensor(nm + ".weight").float()
    W = W0 + B @ A
    st = ck.ps[7 * L + ORDER.index(mod)]
    out = []
    g = torch.Generator().manual_seed(0)
    for tag, (WA, WB) in [("momentum", (st["m_A"].float(), st["m_B"].float())),
                          ("gauss", (torch.randn(A.shape, generator=g), torch.randn(B.shape, generator=g)))]:
        dA, dB, s, _ = merged_fro_step(A[None], B[None], WA[None], WB[None], LR)
        dA, dB = dA[0], dB[0]
        dW = B @ dA + dB @ A
        dWq = ((W + dW).bfloat16().float() - (W - dW).bfloat16().float()) / 2
        e = dWq - dW
        rho = (e.norm() / dW.norm()).item()
        cos = (dWq * dW).sum().item() / (dWq.norm() * dW.norm()).item()
        out.append(f"{tag}: ‖ΔW‖={dW.norm():.3e} rms entry {dW.pow(2).mean().sqrt():.2e} | bf16 ulp at rms|W| "
                   f"{torch.finfo(torch.bfloat16).eps * W.pow(2).mean().sqrt():.2e} | rho={rho:.3f} cos={cos:.4f}")
    print(nm, "\n   " + "\n   ".join(out))

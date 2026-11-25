# Displacement balance: B vs ΔA = A − A0 (merged-Fro gives ‖ΔA_t‖_F = ‖ΔB_t‖_F every step).
import torch, numpy as np
from safetensors.torch import load_file
R="/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1/ckpt_step"
A0={k.split("model.layers.")[1].split(".lora_A")[0]:v.double() for k,v in load_file(f"/mnt/ceph/users/nghosh/lora_ckpt/polon_geometry/A0.safetensors").items()}
def psqrt(M):
    e,V=torch.linalg.eigh(M); return (V*e.clamp_min(0).sqrt())@V.T
def rel(X,Y): return ((X-Y).norm()/(0.5*(X.norm()+Y.norm()))).item()
for s in (112,281,562,844,1125):
    ad=load_file(f"{R}{s}/adapter/adapter_model.safetensors"); rows=[]
    for kA in sorted(k for k in ad if "lora_A" in k):
        A=ad[kA].double(); B=ad[kA.replace("lora_A","lora_B")].double(); dA=A-A0[kA.split("model.layers.")[1].split(".lora_A")[0]]
        sB, sdA, sA = psqrt(B.T@B), psqrt(dA@dA.T), psqrt(A@A.T)
        rows.append(dict(fro_ratio=(B.norm()/dA.norm()).item(),   # 1 if equal coherence
                         rel_disp=rel(sB, sdA),                    # √(BᵀB) vs √(ΔAΔAᵀ)
                         rel_raw=rel(sB, sA)))                     # √(BᵀB) vs √(AAᵀ)  (paper's Δ1, normalized)
    print(s, "  ".join(f"{k} {np.median([r[k] for r in rows]):.2f}[{np.percentile([r[k] for r in rows],10):.2f},{np.percentile([r[k] for r in rows],90):.2f}]" for k in rows[0]))

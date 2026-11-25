import torch, numpy as np, sys
from safetensors.torch import load_file
R="/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1/ckpt_step"
def psqrt(M):
    e,V=torch.linalg.eigh(M); return (V*e.clamp_min(0).sqrt())@V.T
for s in (112,562,1125):
    ad=load_file(f"{R}{s}/adapter/adapter_model.safetensors")
    ks=sorted(k for k in ad if "lora_A" in k)
    rows=[]
    for kA in ks:
        A=ad[kA].double(); B=ad[kA.replace("lora_A","lora_B")].double()
        AA=A@A.T; BB=B.T@B; r=A.shape[0]
        d1=psqrt(BB)-psqrt(AA)               # paper's Muon invariant Δ1
        rows.append(dict(rel=((BB-AA).norm()/(0.5*(BB.norm()+AA.norm()))).item(),
          rel_sqrt=(d1.norm()/(0.5*(psqrt(BB).norm()+psqrt(AA).norm()))).item(),
          tr_ratio=(BB.trace()/AA.trace()).item(),
          A_vs_init=(AA.trace()/(r/3)).item()))   # PEFT kaiming init: E AAᵀ ≈ I/3
    print(s, {k:f"{np.median([x[k] for x in rows]):.2f} [{np.percentile([x[k] for x in rows],10):.2f},{np.percentile([x[k] for x in rows],90):.2f}]" for k in rows[0]})

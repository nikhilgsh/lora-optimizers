# Test Muon-flow conservation of Δ1 = √(BᵀB) − √(AAᵀ) (Rhee/Simon/Karkada 2606.30509 §3) on the polon run.
import torch, numpy as np
from safetensors.torch import load_file
R="/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1/ckpt_step"
A0=load_file(f"/mnt/ceph/users/nghosh/lora_ckpt/polon_geometry/A0.safetensors")
def psqrt(M):
    e,V=torch.linalg.eigh(M); return (V*e.clamp_min(0).sqrt())@V.T
def norm_key(k): return k.split("model.layers.")[1]
A0={norm_key(k):v.double() for k,v in A0.items()}
for s in (112,281,562,844,1125):
    ad=load_file(f"{R}{s}/adapter/adapter_model.safetensors")
    rows=[]
    for kA in sorted(k for k in ad if "lora_A" in k):
        k0=next(k for k in A0 if k.split(".lora_A")[0]==norm_key(kA).split(".lora_A")[0])
        a0=A0[k0]; A=ad[kA].double(); B=ad[kA.replace("lora_A","lora_B")].double()
        D0=-psqrt(a0@a0.T); D=psqrt(B.T@B)-psqrt(A@A.T); n0=D0.norm()
        g=torch.Generator().manual_seed(1); a0n=torch.empty_like(a0).uniform_(-1,1,generator=g)*a0.abs().max()
        D0n=-psqrt(a0n@a0n.T)               # null: an independent init of the same law
        rows.append(dict(cosA=(A*a0).sum().item()/(A.norm()*a0.norm()).item(),
            cons=((D-D0).norm()/n0).item(), cons_null=((D-D0n).norm()/n0).item(),
            size=(D.norm()/n0).item(), cos_D=((D*D0).sum()/(D.norm()*n0)).item()))
    print(s, "  ".join(f"{k} {np.median([r[k] for r in rows]):.2f}[{np.percentile([r[k] for r in rows],10):.2f},{np.percentile([r[k] for r in rows],90):.2f}]" for k in rows[0]))

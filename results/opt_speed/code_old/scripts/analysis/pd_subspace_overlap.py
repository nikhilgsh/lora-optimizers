"""Do progress P and floor displacement D share directions? Per LoRA pair, overlap of the top-k right (input-side) and
left (output-side) singular subspaces of P = BA_b,drained - BA_a,drained and D = BA_a,pre - BA_a,drained:
||V_P,k^T V_D,k||_F^2 / k (1 = same subspace), against the random baseline k/d. k = 16 at r16, scaled with rank.
Usage: python scripts/analysis/pd_subspace_overlap.py"""
import re, numpy as np, torch
from safetensors.torch import load_file
E9 = "/mnt/ceph/users/nghosh/lora_ckpt/e9_drained_adapters_qwen05/task_{}_{}.safetensors"
E9B = "/mnt/ceph/users/nghosh/lora_ckpt/e9b_drained_adapters_qwen05_{}/task_{}_{}.safetensors"
SPEC = {16: (E9.format(0, "{}"), E9.format(1, "{}")), 256: (E9.format(2, "{}"), E9.format(3, "{}")),
        32: (E9B.format("r32r64", 0, "{}"), E9B.format("r32r64", 1, "{}")), 64: (E9B.format("r32r64", 2, "{}"), E9B.format("r32r64", 3, "{}")),
        128: (E9B.format("r128", 0, "{}"), E9B.format("r128", 1, "{}"))}
def merged(p):
    sd = load_file(p); return {re.sub(r"^.*?base_model\.model\.", "", k[:-2]): sd[k[:-2] + ".B"] @ sd[k] for k in sd if k.endswith(".A")}
import sys
for r in [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "16,32,64,128,256").split(",")]:
    fa, fb = SPEC[r]; Wa, Wb, Wp = merged(fa.format("drained")), merged(fb.format("drained")), merged(fa.format("pre"))
    for k in sorted({8, 16, max(16, r // 2)}):
        oi, oo, base = [], [], []
        for n in Wa:
            P, D = (Wb[n] - Wa[n]).cuda() if torch.cuda.is_available() else Wb[n] - Wa[n], (Wp[n] - Wa[n])
            D = D.to(P.device)
            Up, _, Vp = torch.linalg.svd(P, full_matrices=False); Ud, _, Vd = torch.linalg.svd(D, full_matrices=False)
            kk = min(k, Vp.shape[0], Vd.shape[0])
            oi.append(((Vp[:kk] @ Vd[:kk].T).square().sum() / kk).item()); oo.append(((Up[:, :kk].T @ Ud[:, :kk]).square().sum() / kk).item())
            base.append(kk / min(P.shape))
        print(f"r{r} k={k}: input-side overlap {np.median(oi):.2f}  output-side {np.median(oo):.2f}  random {np.median(base):.3f}", flush=True)

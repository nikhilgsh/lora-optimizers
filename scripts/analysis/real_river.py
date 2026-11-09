"""River test on real adapters: P = BA(lr_{j+1}) - BA(lr_j) between adjacent-rate final adapters (same seed, 2000 steps,
undrained), per LoRA pair; Frobenius energy fraction of P in its top-k singular directions (median over pairs).
Adapters: /mnt/ceph/users/nghosh/lora_ckpt/e7b_qwen05_adapters_r{16,256}/task_{i}_final_adapter.safetensors
(lrs from logs/e7b_qwen05_adapters_r*/run_info/logs/log_i.out). Undrained, so the floor's high-rank part dilutes P:
the fractions are lower bounds on how concentrated the progress is."""
import torch, numpy as np
from safetensors.torch import load_file
ROOT = "/mnt/ceph/users/nghosh/lora_ckpt/e7b_qwen05_adapters_r{}/task_{}_final_adapter.safetensors"
LR = {16: [0.003, 0.006, 0.012, 0.048], 256: [0.0015, 0.003, 0.006, 0.024]}
KS = (1, 4, 16, 64)
def merged(r, i):
    sd = load_file(ROOT.format(r, i)); dev = "cuda" if torch.cuda.is_available() else "cpu"
    return {k[:-2]: sd[k[:-2] + ".B"].float().to(dev) @ sd[k].float().to(dev) for k in sd if k.endswith(".A")}
for r in (16, 256):
    W = [merged(r, i) for i in range(4)]
    for a, b in ((0, 1), (1, 2), (2, 3)):
        fr = {k: [] for k in KS}; frW = {k: [] for k in KS}; rel = []
        for n in W[a]:
            P = W[b][n] - W[a][n]; s = torch.linalg.svdvals(P).square(); s = s / s.sum()
            sw = torch.linalg.svdvals(W[b][n]).square(); sw = sw / sw.sum()
            rel.append((P.norm() / W[b][n].norm()).item())
            for k in KS:
                fr[k].append(s[:k].sum().item()); frW[k].append(sw[:k].sum().item())
        print(f"r{r} lr {LR[r][a]}->{LR[r][b]} ({len(rel)} pairs, |P|/|BA| {np.median(rel):.2f}): P top-1/4/16/64 "
              + " ".join(f"{np.median(fr[k]):.2f}" for k in KS) + " | BA top-1/4/16/64 " + " ".join(f"{np.median(frW[k]):.2f}" for k in KS))

"""Side participation of the step-2000 top-20 Ritz vectors of M (results/flipflop ritz_vectors.pt, Z space, unit norm).
w_ks = ||v_k restricted to side s||^2; PR_k = 1 / sum_s w_ks^2 (effective number of sides); dim share = sum_s w_ks
weighted by dim_s / D (what an isotropic vector would put on the same sides).
usage: python results/repair_noise/side_spread.py"""
import json
import numpy as np
import torch

C = "/mnt/ceph/users/nghosh/lora_ckpt/flipflop"
out = {}
for arm in ("lin_cand_lr0.12", "lin_cand_l1_lr0.12"):
    r = torch.load(f"{C}/{arm}/ritz_vectors.pt", mmap=True, weights_only=False)
    V, shapes, names = r["V"], r["shapes"], r["names"]
    sizes = [int(np.prod(s)) for s in shapes]
    off = np.concatenate([[0], np.cumsum(sizes)])
    W = np.zeros((V.shape[0], len(sizes)))
    for s in range(len(sizes)):
        W[:, s] = (V[:, off[s]:off[s + 1]].double() ** 2).sum(1).numpy()
    pr = 1 / (W ** 2).sum(1)
    iso = np.array(sizes) / sum(sizes)
    out[arm] = dict(n_sides=len(sizes), PR=pr.tolist(), PR_iso=float(1 / (iso ** 2).sum()), W=W.tolist(),
                    names=[str(n) for n in names], shapes=shapes)
    print(f"{arm}: {len(sizes)} sides; isotropic PR {1 / (iso ** 2).sum():.1f}")
    for k in range(V.shape[0]):
        top = np.argsort(W[k])[::-1][:3]
        print(f"  k{k + 1:2d} PR {pr[k]:6.1f}  top sides " + ", ".join(f"{names[t]}:{W[k, t]:.2f}" for t in top))
json.dump(out, open("/mnt/home/nghosh/lora/results/repair_noise/side_spread.json", "w"))
print("SIDE_SPREAD_OK")

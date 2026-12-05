"""Does PoLoRA's query subspace stay small? Quick test on a kl-rotdiag checkpoint.

For the Q side of each LoRA pair (A: r x d_in, momentum M_A), the dense step
queries Q only on S = span(Aᵀ, Z), Z = Q^-1 M_Aᵀ (B side symmetric with
Bᵀ... here: B, Z = P^-1 M_B). Reports, per side:
  d90 / d99   eigen-directions of the (damped) dense statistic holding 90% / 99%
              of its trace: how many directions recent gradients occupy.
  capM_k      fraction of ||M||_F^2 inside Q's top-k eigenvectors.
  capZ_k      the same for Z = Q^-1 Mᵀ (Q^-1 amplifies Q's small-eigenvalue tail).
  capA_k      the same for the factor itself (Aᵀ / B).
Truth is Cd (the dense EMA statistic), damped as the optimizer damps it.
"""
import argparse
import json
import os
import re

import torch

from lora_playground.spectral import lambda_max_power_iter_psd_batched

ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def damp(X, delta):
    lam, _ = lambda_max_power_iter_psd_batched(X.unsqueeze(0), n_iters=30)
    X = 0.5 * (X + X.T) / lam.clamp_min(1e-30)
    return X + delta * torch.eye(X.shape[0], device=X.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--ks", default="256,512,1024")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    ks = [int(x) for x in a.ks.split(",")]
    ps = torch.load(os.path.join(a.ckpt, "optimizer.pt"), map_location="cpu",
                    weights_only=False, mmap=True)["pair_state"]
    from safetensors.torch import load_file
    ad = load_file(os.path.join(a.ckpt, "adapter", "adapter_model.safetensors"))
    mods = sorted({re.sub(r"\.lora_[AB](\.default)?\.weight$", "", k) for k in ad},
                  key=lambda n: (int(re.search(r"layers\.(\d+)\.", n).group(1)),
                                 ORDER.index(re.search(r"(\w+_proj)$", n).group(1))))
    rows = []
    for i in [int(x) for x in a.pairs.split(",")]:
        st = ps[i]; n = mods[i]
        A = next(v for k, v in ad.items() if k.startswith(n + ".lora_A")).float().to(dev)
        B = next(v for k, v in ad.items() if k.startswith(n + ".lora_B")).float().to(dev)
        row = {"pair": i, "module": n.split("layers.")[-1]}
        for side in ("A", "B"):
            Q = damp(st[f"Cd_{side}"].to(dev).float(), a.delta)
            R = st[f"R_{side}"].to(dev).float()
            m = st[f"m_{side}"].to(dev).float()
            Mt = (m @ R.T).T if side == "A" else R @ m          # d x r, columns = query directions
            F = A.T if side == "A" else B                         # d x r factor columns
            lam, U = torch.linalg.eigh(Q)
            lam, U = lam.flip(0), U.flip(1)
            c = torch.cumsum(lam, 0) / lam.sum()
            row[f"{side}_d"] = Q.shape[0]
            row[f"{side}_d90"] = int((c < 0.9).sum()) + 1
            row[f"{side}_d99"] = int((c < 0.99).sum()) + 1
            Z = torch.linalg.solve(Q, Mt)
            for k in ks:
                if k >= Q.shape[0]:
                    continue
                Uk = U[:, :k]
                cap = lambda X: ((Uk.T @ X).square().sum() / X.square().sum()).item()
                row[f"{side}_capM_{k}"] = cap(Mt)
                row[f"{side}_capZ_{k}"] = cap(Z)
                row[f"{side}_capF_{k}"] = cap(F)
        rows.append(row)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

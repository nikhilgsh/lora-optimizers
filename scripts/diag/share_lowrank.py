"""Can kl-lowrank-polar-lora's d-side metrics be shared across matrices, within a layer and across layers?

Each side (A: input side d_in, B: output side d_out) of each LoRA pair stores, in coordinates whitened by its
diagonal Dw, the metric R_j = I + U_j (K_j - I) U_j^T (U_j: d x k orthonormal, int8 + block scales in the compact
state; K_j: k eigenvalues). This is the optimizer's own metric (LowRankCurvatureWhitenLoRA refresh), taken as truth.

For a group of sides with the same d, a SHARED rank-k metric is built from the group mean
    Rbar = mean_j R_j,  U_s = top-k eigenvectors of Rbar by KL mass (lam - 1 - log lam),
and each member keeps its own eigenvalues along U_s (refit K'_i = u_i^T R_j u_i) and its own diagonal.
Reported per member (KL at the KL-optimal scale, structure_kl.kl):
    closed_shared = 1 - KL(R_j || R_s) / KL(R_j || I)      shared basis from the whole group
    closed_borrow = 1 - KL(R_j || R_b) / KL(R_j || I)      basis from the OTHER members only (held out)
KL(R_j || I) is what the diagonal metric (kl-diag-polar-lora) leaves on the table relative to member j's own rank-k
metric, so closed = 1 means sharing loses nothing, 0 means it is no better than the diagonal.

Groups: within a layer (attn_in = q/k/v A, mlp_in = gate/up A, resid_out = o/down B, mlp_channel = gate/up B, down A)
and across consecutive layers (the same side of the same module in layers L and L+1, TEON's grouping).

Usage (GPU): python scripts/diag/share_lowrank.py --ckpt <ckpt_stepN dir> --layers 0,7 --out <json>
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from structure_kl import kl  # noqa: E402

from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR  # noqa: E402

MODS = ["q", "k", "v", "o", "gate", "up", "down"]
WITHIN = {
    "attn_in": [("q", "A"), ("k", "A"), ("v", "A")],
    "mlp_in": [("gate", "A"), ("up", "A")],
    "resid_out": [("o", "B"), ("down", "B")],
    "mlp_channel": [("gate", "B"), ("up", "B"), ("down", "A")],
}
SIDES = [(m, s) for m in MODS for s in ("A", "B")]
SHAPE = {"q": (2048, 2048), "k": (512, 2048), "v": (512, 2048), "o": (2048, 2048),
         "gate": (8192, 2048), "up": (8192, 2048), "down": (2048, 8192)}     # (d_out, d_in), Llama-3.2-1B


def side_metric(ps, L, m, s, dev):
    e = ps[7 * L + MODS.index(m)]
    d = SHAPE[m][1] if s == "A" else SHAPE[m][0]
    U = LR._dq8(e[f"lrUq_{s}"].unsqueeze(0).to(dev), e[f"lrUs_{s}"].unsqueeze(0).to(dev), d)[0].float()
    K = e[f"lrK_{s}"].to(dev).float()
    assert U.shape[0] == d, (L, m, s, U.shape, d)
    R = torch.eye(d, device=dev) + (U * (K - 1)) @ U.T
    return 0.5 * (R + R.T), K.clamp_min(1e-12).log().sum().item()


def shared_fit(Rj, Rbar, k):
    lam, V = torch.linalg.eigh(Rbar)
    lam = lam.clamp_min(1e-12)
    idx = torch.argsort(lam - 1 - lam.log(), descending=True)[:k]
    Us = V[:, idx]
    Kp = (Us * (Rj @ Us)).sum(0).clamp_min(1e-12)
    return torch.eye(Rj.shape[0], device=Rj.device) + (Us * (Kp - 1)) @ Us.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--layers", default="0,7")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    ps = torch.load(os.path.join(a.ckpt, "optimizer.pt"), map_location="cpu", weights_only=False, mmap=True)["pair_state"]
    assert len(ps) == 112
    for L in range(16):                                    # pair order check: shapes of the stored factors
        for m in MODS:
            e = ps[7 * L + MODS.index(m)]
            assert tuple(e["m_B"].shape)[0] == SHAPE[m][0] and tuple(e["m_A"].shape)[1] == SHAPE[m][1], (L, m)
    k = ps[0]["lrK_A"].numel()
    groups = []
    for L in [int(x) for x in a.layers.split(",")]:
        for g, mem in WITHIN.items():
            groups.append((f"within:{g}", [(L, m, s) for m, s in mem]))
        for m, s in SIDES:
            groups.append((f"cross:{m}_{s}", [(L, m, s), (L + 1, m, s)]))
    rows = []
    for name, mem in groups:
        Rs, lds = zip(*[side_metric(ps, L, m, s, dev) for L, m, s in mem])
        Rbar = sum(Rs) / len(Rs)
        for j, ((L, m, s), Rj, ld) in enumerate(zip(mem, Rs, lds)):
            I = torch.eye(Rj.shape[0], device=dev)
            kl_diag = kl(Rj, I, ld)
            others = sum(R for i, R in enumerate(Rs) if i != j) / (len(Rs) - 1)
            row = dict(group=name, layer=L, member=f"{m}_{s}", d=Rj.shape[0], k=k, kl_diag=kl_diag,
                       closed_shared=1 - kl(Rj, shared_fit(Rj, Rbar, k), ld) / kl_diag,
                       closed_borrow=1 - kl(Rj, shared_fit(Rj, others, k), ld) / kl_diag,
                       sec=round(time.time() - t0, 1))
            rows.append(row)
            print(json.dumps({q: (round(v, 4) if isinstance(v, float) else v) for q, v in row.items()}), flush=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)
    print(f"SHARE_LOWRANK_OK {a.out} rows {len(rows)} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

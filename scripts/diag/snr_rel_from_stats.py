"""Split-half reliability of the per-direction SNR from streamed snrstats parts (dimuon_cond_onestep.py --prep snrstats).
Reduces the given part files per draw parity, computes s from even draws and from odd draws (eig and coord bases;
cond_decomp.snr_per_coord's estimator from sums), and reports per (module type, side, basis) the median over layers of
Spearman(s_even, s_odd) and its Spearman-Brown projection to all draws, R = 2r/(1+r).
Usage: python scripts/diag/snr_rel_from_stats.py <shared_dir> <out.json> <part files...>
"""
import json
import os
import re
import statistics
import sys

import torch

TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
IN_GROUP = {"q_proj": "attn", "k_proj": "attn", "v_proj": "attn", "o_proj": "o", "gate_proj": "mlp", "up_proj": "mlp",
            "down_proj": "down"}


def s_from(S1, S2, N, side, V):
    m = S1 / N
    if V is not None:
        m = m @ V if side == "A" else V.T @ m
    m2 = m.pow(2).sum(0 if side == "A" else 1)
    v = (S2 - N * m2) / (N - 1)
    return (m2 - v / N).clamp_min(0) / v.clamp_min(1e-30)


def spearman(x, y):
    rx = torch.argsort(torch.argsort(x)).double()
    ry = torch.argsort(torch.argsort(y)).double()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return ((rx * ry).sum() / (rx.norm() * ry.norm())).item()


def main(shared, out, *parts):
    P = [torch.load(p) for p in parts]
    n_pairs = len(P[0]["stats"][0]["S1A"])
    st = {par: {k: (sum(p["stats"][par][k] for p in P) if k == "n" else
                    [sum(p["stats"][par][k][i] for p in P) for i in range(n_pairs)])
                for k in P[0]["stats"][par]} for par in (0, 1)}
    N = st[0]["n"] + st[1]["n"]
    rows = []
    for i in range(n_pairs):
        L, typ = i // 7, TYPES[i % 7]
        for side, fn in (("A", f"in_{L}_{IN_GROUP[typ]}.pt"), ("B", f"out_{i}.pt")):
            V = torch.load(os.path.join(shared, "kfac", fn))["V"].float()
            for basis in ("eig", "coord"):
                Vb = V if basis == "eig" else None
                s = [s_from(st[par]["S1" + side][i], st[par][("S2e" if basis == "eig" else "S2c") + side][i],
                            st[par]["n"], side, Vb) for par in (0, 1)]
                rows.append(dict(i=i, type=typ, side=side, basis=basis, r=spearman(*s)))
    summ = {}
    for t in TYPES:
        for side in "AB":
            for basis in ("eig", "coord"):
                r = statistics.median(x["r"] for x in rows if x["type"] == t and x["side"] == side and x["basis"] == basis)
                summ[f"{t}/{side}/{basis}"] = dict(r_half=r, R_all=2 * r / (1 + r))
    json.dump(dict(N=N, n_even=st[0]["n"], n_odd=st[1]["n"], parts=list(parts), summary=summ, rows=rows),
              open(out, "w"), indent=1)
    print(f"N = {N} ({st[0]['n']} even / {st[1]['n']} odd)")
    for k, v in summ.items():
        print(f"{k} | half r {v['r_half']:.3f} | SB R_N {v['R_all']:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])

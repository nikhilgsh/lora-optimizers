"""SNR per curvature eigendirection, both LoRA sides (noise-amplification hypothesis).

d side: per-direction SNR s_i in the eigenbasis of S̃_in (A's d_in) / S̃_out (B's d_out) from the streamed N=640 snrstats
(the same estimator as dimuon_cond_onestep.s_from_stats), against the eigenvalue λ_i.
r side: per-direction SNR in the eigenbasis of F_A = Bᵀ S_out B (A's r side) / F_B = A S_in Aᵀ (B's r side) from the
cached per-draw gradients (draws.pt, draws2.pt, gbatch.pt: 96 production-batch gradients), against F's eigenvalue.
Per module side: median s over the bottom and top deciles of the eigenvalue, their ratio, and Spearman(s, λ);
reported as the median over the 16 layers per module type.
Usage: python scripts/diag/snr_eigdir.py <shared_dir> <out.json>
"""
import json
import os
import statistics
import sys

import torch

from lora_playground.cond_decomp import snr_per_coord

TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
IN_GROUP = {"q_proj": "attn", "k_proj": "attn", "v_proj": "attn", "o_proj": "o", "gate_proj": "mlp", "up_proj": "mlp",
            "down_proj": "down"}


def spearman(x, y):
    rx = torch.argsort(torch.argsort(x)).double()
    ry = torch.argsort(torch.argsort(y)).double()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return ((rx * ry).sum() / (rx.norm() * ry.norm())).item()


def deciles(s, lam):
    o = torch.argsort(lam)
    k = max(1, lam.numel() // 10)
    bot, top = s[o[:k]].median().item(), s[o[-k:]].median().item()
    return dict(s_bottom=bot, s_top=top, ratio_bottom_over_top=bot / max(top, 1e-30), spearman=spearman(s, lam))


def main(shared, out):
    torch.set_num_threads(32)
    P = [torch.load(os.path.join(shared, "snrstats", f)) for f in sorted(os.listdir(os.path.join(shared, "snrstats")))]
    n = len(P[0]["stats"][0]["S1A"])
    N = sum(p["stats"][par]["n"] for p in P for par in (0, 1))
    S1 = {sd: [sum(p["stats"][par]["S1" + sd][i] for p in P for par in (0, 1)) for i in range(n)] for sd in "AB"}
    S2 = {sd: [sum(p["stats"][par]["S2e" + sd][i] for p in P for par in (0, 1)) for i in range(n)] for sd in "AB"}
    dr = torch.load(os.path.join(shared, "draws.pt"))["draws"] + torch.load(os.path.join(shared, "draws2.pt"))["draws"]
    dr += torch.load(os.path.join(shared, "gbatch.pt"))["gb"]
    rows = []
    adapters = torch.load(os.path.join(shared, "adapters_fp32.pt"))
    for i in range(n):
        L, typ = i // 7, TYPES[i % 7]
        ein = torch.load(os.path.join(shared, "kfac", f"in_{L}_{IN_GROUP[typ]}.pt"))
        eout = torch.load(os.path.join(shared, "kfac", f"out_{i}.pt"))
        lin, Vin = (ein["lam"] - 1e-4).clamp_min(0), ein["V"].float()
        lout, Vout = (eout["lam"] - 1e-4).clamp_min(0), eout["V"].float()
        # d side (streamed stats, N draws)
        for sd, V, lam in (("A", Vin, lin), ("B", Vout, lout)):
            m = S1[sd][i] / N
            m = m @ V if sd == "A" else V.T @ m
            m2 = m.pow(2).sum(0 if sd == "A" else 1)
            v = (S2[sd][i] - N * m2) / (N - 1)
            s = (m2 - v / N).clamp_min(0) / v.clamp_min(1e-30)
            rows.append(dict(i=i, type=typ, side=f"{sd}_d", N=N, **deciles(s, lam)))
        # r side (96 cached draws)
        A, B = adapters[i]
        Sout = (Vout * lout) @ Vout.T
        Sin = (Vin * lin) @ Vin.T
        FA = B.T @ Sout @ B
        FB = A @ Sin @ A.T
        for sd, F, j in (("A", FA, 0), ("B", FB, 1)):
            ev, U = torch.linalg.eigh(0.5 * (F + F.T).double())
            U = U.float()
            Gs = torch.stack([d[j][i].float() for d in dr])          # A: (K, r, d_in); B: (K, d_out, r)
            s = snr_per_coord(Gs, "B" if sd == "A" else "A", U)     # r coordinates: rows of Uᵀ G_A / columns of G_B U
            rows.append(dict(i=i, type=typ, side=f"{sd}_r", N=len(dr), **deciles(s, ev.float().clamp_min(0))))
        if i % 14 == 0:
            print(json.dumps({"event": "pair", "i": i}), flush=True)
    summ = {}
    for t in TYPES:
        for side in ("A_d", "B_d", "A_r", "B_r"):
            sel = [r for r in rows if r["type"] == t and r["side"] == side]
            summ[f"{t}/{side}"] = {k: statistics.median(r[k] for r in sel)
                                   for k in ("s_bottom", "s_top", "ratio_bottom_over_top", "spearman")}
    json.dump(dict(summary=summ, rows=rows), open(out, "w"), indent=1)
    print("module/side (A_d: d_in, B_d: d_out, A_r/B_r: r side) | s bottom-decile λ | s top-decile λ | ratio | Spearman(s, λ)")
    for k, v in summ.items():
        print(f"{k} | {v['s_bottom']:.3e} | {v['s_top']:.3e} | {v['ratio_bottom_over_top']:.3f} | {v['spearman']:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])

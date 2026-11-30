"""Stale-metric test at w̄ (step-1000 lag-test shares; each rule's own run and own applied state, results/common/states.py).
Per side: k = rank of the rule's tracked U; Q_m = orth(D^1/2 U) (the metric's damped span, raw coordinates, as lag_an.py);
Q_c = top-k eigenvectors of T_fish at w̄ (current curvature up to the scalar N_tok, sampled targets, centred);
f_m, f_c = split-half mean-gradient energy fraction in Q_m, Q_c: Σ(Ḡ1 Q)(Ḡ2 Q) / tr(Ḡ1 Ḡ2ᵀ);
ov = ‖Q_mᵀ Q_c‖_F² / k (1 = same span); ov_floor = same overlap between the top-k spans of the two halves' T_fish
(h0 vs h1 sums), the split-half estimation floor of Q_c.
Prediction, stale metric on a curving valley: f_m > f_c and ov < ov_floor; static river in high curvature: f_m ≈ f_c,
ov ≈ ov_floor.
usage: python stale_span.py <rule> <ckpt copy> <share dir1,dir2> <out json>"""
import json
import os
import sys

import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
from states import Checkpoint, pair_index, side  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: share readers
from jfun import dev  # noqa: E402

rule, ckp, shares, outp = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
ck = Checkpoint(ckp)
stems = sorted(s[:-3] for s in os.listdir(shares[0]) if s.startswith("L"))


def topk(M, k):
    return torch.linalg.eigh(M)[1][:, -k:]


def frac(G, Q, tot):
    return ((G[0] @ Q) * (G[1] @ Q)).sum().item() / tot


res = []
for stem in stems:
    P = [torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location=dev) for dd in shares]
    name, s = P[0]["name"], P[0]["side"]
    r = P[0]["zsum_emp"].shape[0]
    G = [p["zsum_emp"].double() * r ** 0.5 / sum(p["n_half"]) for p in P]
    nf = sum(sum(p["n_half"]) for p in P)
    Tf = sum(p["fish_h0"].double() * p["n_half"][0] + p["fish_h1"].double() * p["n_half"][1] for p in P) / nf
    zf = sum(p["zsum_fish"].double() for p in P) / nf
    Tf = Tf - zf.T @ zf
    Th = [sum(p[f"fish_h{j}"].double() * p["n_half"][j] for p in P) / sum(p["n_half"][j] for p in P) for j in (0, 1)]
    f = side(ck, pair_index(name), s, rule, dev=dev)
    Qm = torch.linalg.qr(f["D"].sqrt()[:, None] * f["U"])[0]
    k = Qm.shape[1]
    Qc = topk(Tf, k)
    tot = (G[0] * G[1]).sum().item()
    fm, fc = frac(G, Qm, tot), frac(G, Qc, tot)
    ov = (Qm.T @ Qc).pow(2).sum().item() / k
    Q0, Q1 = topk(Th[0], k), topk(Th[1], k)
    ovf = (Q0.T @ Q1).pow(2).sum().item() / k
    res.append({"name": name, "side": s, "d": Qm.shape[0], "k": k, "f_metric": fm, "f_curv": fc, "overlap": ov,
                "overlap_floor": ovf})
    print(f"== {rule} {stem} k {k} f_m {fm:.3f} f_c {fc:.3f} ov {ov:.3f} floor {ovf:.3f}", flush=True)
json.dump(res, open(outp, "w"), indent=1)
print("STALE_SPAN_OK", rule, len(res))

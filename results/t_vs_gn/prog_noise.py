"""Measured progress and stiff-span noise per rule, from the lag-test data (results/long_pair, lr 0.05, B16): each rule's
own 40 saved iterates after the checkpoint and the true-target mean gradient at their mean w̄ (2 x 25-batch halves).
Per side (38: L3/L11 q A/B, v B, down A, up B + every layer's q_proj A/B; or all 224 factors from gradient-only shares, progress only), in the r x d row form of the shares
(A side: A; B side: Bᵀ), G = mean gradient (both halves pooled), w_b the iterates b = 1..40:
  R      = -G · (w_40 - w_1) / 39: the first-order loss decrease per step of the actual trajectory (positive = progress);
           R_se from 4 blocks of 10 steps (block means of -G · Δw);
  R_span = the same with G and Δw projected on Q_c, the top-k (k = 256) eigenvectors of T_fish at w̄;
  e_b    = w_b minus the per-coordinate least-squares line in b (detrended jitter);
  N_tot  = mean_b ||e_b||²,  N_span = mean_b ||e_b Q_c||²  (jitter energy, all directions and stiff span);
  F_q    = ½ mean_b tr(e_b H_d e_bᵀ), H_d = N_TOK T_fish (the jitter's quadratic loss cost on this side, as lag_an.py).
usage: python prog_noise.py <rule> <iter dir> <share dir1,dir2> <out json>"""
import json
import os
import sys

import torch
from safetensors import safe_open

dev = "cuda" if torch.cuda.is_available() else "cpu"
N_TOK = 23401.0
K = 256
rule, itd, shares, outp = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
files = sorted(os.listdir(itd), key=lambda f: int(f.split("step")[1].split(".")[0]))
assert len(files) == 40, len(files)
stems = sorted(s[:-3] for s in os.listdir(shares[0]) if s.startswith("L"))
assert len(stems) in (38, 224), len(stems)
FISH = None
handles = [safe_open(os.path.join(itd, f), "pt", device="cpu") for f in files]
res = []
for stem in stems:
    P = [torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location=dev) for dd in shares]
    name, s = P[0]["name"], P[0]["side"]
    r = P[0]["zsum_emp"].shape[0]
    n = sum(sum(p["n_half"]) for p in P)
    G = sum(p["zsum_emp"].double() for p in P) * r ** 0.5 / n                      # mean gradient, r x d
    fish = "fish_h0" in P[0]           # 224-factor gradient-only shares carry no curvature: progress only
    nf = n
    Tf = None if not fish else sum(p["fish_h0"].double() * p["n_half"][0] + p["fish_h1"].double() * p["n_half"][1] for p in P) / nf
    if fish:
        zf = sum(p["zsum_fish"].double() for p in P) / nf
        Tf = Tf - zf.T @ zf
        Qc = torch.linalg.eigh(Tf)[1][:, -K:]
    key = f"_orig_mod.base_model.model.{name}[default].{s}"
    W = torch.stack([h.get_tensor(key).to(dev).double() for h in handles])           # 40 x (r x d_in | d_out x r)
    if s == "B":
        W = W.transpose(1, 2)
    assert W.shape[1:] == G.shape, (W.shape, G.shape)
    dW = W[1:] - W[:-1]                                                                # 39 steps
    per = -(dW * G).sum((1, 2))                                                        # loss decrease per step
    R = per.mean().item()
    blocks = torch.stack([per[i * 10:(i + 1) * 10].mean() for i in range(3)] + [per[30:].mean()])
    R_se = (blocks.std() / 2).item()
    res.append({"name": name, "side": s, "R": R, "R_se": R_se})
    if not fish:
        print(f"== {rule} {stem} R {R:.3e} ± {R_se:.1e}", flush=True)
        continue
    GQ = G @ Qc
    R_span = -((dW @ Qc) * GQ).sum((1, 2)).mean().item()
    b = torch.arange(40, device=dev, dtype=torch.float64); b = b - b.mean()
    slope = (W * b[:, None, None]).sum(0) / b.square().sum()
    E = W - W.mean(0) - b[:, None, None] * slope
    N_tot = E.square().sum((1, 2)).mean().item()
    N_span = (E @ Qc).square().sum((1, 2)).mean().item()
    F_q = 0.5 * N_TOK * torch.einsum("brd,de,bre->b", E, Tf, E).mean().item()
    res[-1].update({"R_span": R_span, "N_tot": N_tot, "N_span": N_span, "F_q": F_q})
    print(f"== {rule} {stem} R {R:.3e} ± {R_se:.1e} R_span {R_span:.3e} N_span/N_tot {N_span / N_tot:.3f} F_q {F_q:.3e}",
          flush=True)
json.dump(res, open(outp, "w"), indent=1)
print("PROG_NOISE_OK", rule, len(res), "sum R", sum(x["R"] for x in res), "sum F_q", sum(x.get("F_q", 0) for x in res))

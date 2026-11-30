"""Drift at w̄ in each rule's own tracked span, and the offset (lag) energy over the tracked directions.
Per rule R (its own run, its own APPLIED state at step 1000 via results/common/states.py: Φ = oiD-diag rule of long_phi,
cand = long_cand's applied rule), per side (38: L3/L11 q A/B, v B, down A, up B + every layer's q_proj A/B):
  span basis Q = orth(D^1/2 U) (raw coordinates, U the rule's stored tracked U, D = Dinv^-2);
  drift energy (split-half, true targets at w̄, 2 x 50 batches): E_span = Σ_rows (Ḡ1 Q)·(Ḡ2 Q), E_comp = tr(Ḡ1 Ḡ2ᵀ) - E_span;
  lag energy over the tracked directions: modes u_i = Q w_i with QᵀH_d Q = W diag(h) Wᵀ, H_d = N_tok · T_fish (per-row
  d-side Gauss-Newton; T_fish = mean ZᵀZ with sampled targets at w̄, Z = g/√r; validated per block against the direct
  non-Kronecker curvature, results/t_vs_gn/cf_dir.py), E_lag = Σ_i Σ_rows (Ḡ1 u_i)(Ḡ2 u_i) / (2 h_i): the loss decrease a
  displacement inside the span could still buy at fixed H (partial: 38 of 224 factors, span only, no cross-side coupling).
  Also with results/opt_gain's row-summed convention (h × r), which gives E_lag / r.
usage: python lag_an.py <rule> <ckpt copy> <share dir1,dir2> <out json>"""
import json
import os
import sys

import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
from states import Checkpoint, pair_index, side  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: share readers
from jfun import dev, moments  # noqa: E402

N_TOK = 23401.0
rule, ckp, shares, outp = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
ck = Checkpoint(ckp)
stems = sorted(s[:-3] for s in os.listdir(shares[0]) if s.startswith("L"))
res = []
for stem in stems:
    P = [torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location=dev) for dd in shares]
    name, s = P[0]["name"], P[0]["side"]
    r = P[0]["zsum_emp"].shape[0]
    G = [p["zsum_emp"].double() * r ** 0.5 / sum(p["n_half"]) for p in P]               # per-share mean gradient
    nf = sum(sum(p["n_half"]) for p in P)
    Tf = sum(p["fish_h0"].double() * p["n_half"][0] + p["fish_h1"].double() * p["n_half"][1] for p in P) / nf
    zf = sum(p["zsum_fish"].double() for p in P) / nf
    Tf = (Tf - zf.T @ zf) * nf / (nf - 1)                                                 # centred (sampled targets)
    Hd = N_TOK * Tf
    f = side(ck, pair_index(name), s, rule, dev=dev)
    Q = torch.linalg.qr(f["D"].sqrt()[:, None] * f["U"])[0]
    tot = (G[0] * G[1]).sum().item()
    Es = ((G[0] @ Q) * (G[1] @ Q)).sum().item()
    h, W = torch.linalg.eigh(Q.T @ Hd @ Q)
    Uq = Q @ W
    g2 = ((G[0] @ Uq) * (G[1] @ Uq)).sum(0)
    keep = h > h.max() * 1e-10
    Elag = (g2[keep] / (2 * h[keep])).sum().item()
    res.append({"name": name, "side": s, "d": Q.shape[0], "k": Q.shape[1], "E_total": tot, "E_span": Es, "E_comp": tot - Es,
                "span_share": Es / tot, "E_lag": Elag, "E_lag_rowsummed_convention": Elag / r,
                "E_lag_pos_modes_only": (g2[keep].clamp_min(0) / (2 * h[keep])).sum().item(),
                # by curvature: modes whose h is in the top fraction q of this side's tracked modes (fast modes relax;
                # g²/(2h) on near-flat river modes is not a reachable offset)
                **{f"E_lag_top{int(qq * 100)}": (g2[keep] / (2 * h[keep]))[h[keep] >= torch.quantile(h[keep], 1 - qq)].sum().item()
                   for qq in (0.05, 0.1, 0.25, 0.5)},
                "h_max": h.max().item(), "h_median": h.median().item(),
                "frac_g2_neg": (g2[keep] < 0).double().mean().item()})
    print(f"== {rule} {stem} E_total {tot:.3e} span share {Es / tot:.3f} E_lag {Elag:.3e}", flush=True)
json.dump(res, open(outp, "w"), indent=1)
print("LAG_AN_OK", rule, "sum E_lag", sum(x["E_lag"] for x in res), "sum E_span", sum(x["E_span"] for x in res),
      "sum E_total", sum(x["E_total"] for x in res),
      " ".join(f"top{q}: {sum(x[f'E_lag_top{q}'] for x in res):.3e}" for q in (5, 10, 25, 50)))

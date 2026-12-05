"""Persistence of each tracked direction's excess curvature (the forecast-target test). For one rule's own lr-0.12 run:
directions u_i and coordinates Dinv fixed from the tracker state at step t; held-out true-target second moments at
t and t+τ (fresh batches, never seen by the tracker):
  C_t'      = Dinv_t T_ho(t') Dinv_t
  λ_ho,i(t') = u_iᵀ C_t' u_i / ℓ_t',   ℓ_t' = (tr C_t' − Σ_i u_iᵀ C_t' u_i) / (d − k)
  c_i(τ)    = (λ_ho,i(t+τ) − 1) / (λ_ho,i(t) − 1)        (1: excess curvature unchanged; 0: gone)
Noise floor: c at τ = 0 from the two independent halves at t (h1 against h0).
Reported per side: median c over the top 10 and all tracked directions (ranked by the rule's λ), and the τ = 0 floor.
usage: python persist.py <rule> <ckpt dir at t> <shares at t: dir1[,dir2]> <shares at t+τ: dir1[,dir2]> <out json>"""
import json
import os
import sys

import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
from states import Checkpoint, pair_index, side  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
rule, ckp, sh_t, sh_l, outp = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4].split(","), sys.argv[5]
ck = Checkpoint(ckp)


def load(dirs, stem):
    P = [torch.load(os.path.join(d, stem + ".pt"), weights_only=False, map_location=dev) for d in dirs]
    h = [sum(p[f"emp_h{j}"].double() * p["n_half"][j] for p in P) / sum(p["n_half"][j] for p in P) for j in (0, 1)]
    return P[0]["name"], P[0]["side"], h


stems = sorted(set(s[:-3] for s in os.listdir(sh_t[0]) if s.startswith("L")) &
               set(s[:-3] for s in os.listdir(sh_l[0]) if s.startswith("L")))
res = []
for stem in stems:
    name, s, ht = load(sh_t, stem)
    _, _, hl = load(sh_l, stem)
    f = side(ck, pair_index(name), s, rule, dev=dev)
    o = torch.argsort(f["lam"], descending=True)
    Uo, R = torch.linalg.qr(f["U"][:, o]); Uo = Uo * torch.sign(torch.diagonal(R))[None, :]
    Di = f["Dinv"]
    d, k = Uo.shape

    def lam(T):
        C = Di[:, None] * T * Di[None, :]
        Kh = torch.einsum("di,de,ei->i", Uo, C, Uo)
        return Kh / ((torch.trace(C) - Kh.sum()) / (d - k))

    l_t, l_l = lam((ht[0] + ht[1]) / 2), lam((hl[0] + hl[1]) / 2)
    c = (l_l - 1) / (l_t - 1)
    c0 = (lam(ht[1]) - 1) / (lam(ht[0]) - 1)
    res.append({"name": name, "side": s, "c_top10": c[:10].median().item(), "c_all": c.median().item(),
                "c0_top10": c0[:10].median().item(), "c0_all": c0.median().item(),
                "lam_t_top1": l_t[0].item(), "lam_l_top1": l_l[0].item()})
json.dump(res, open(outp, "w"), indent=1)
print("PERSIST_OK", rule, len(res))

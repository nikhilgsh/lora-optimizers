"""Are the tracker's near-zero leftovers real? Per side and rule (own lr-0.12 run, own checkpoint), in the rule's rescaled
coordinates C = Dinv T Dinv, with Uo = orthonormalized tracked U (d x k):
  tracker:   ψ_j = ℓ / N_jj,  N = Uo diag(K) Uoᵀ + ℓ (I − Uo Uoᵀ)
  held-out:  ψ_ho,j = res_j / C_ho,jj,  res_j = C_ho,jj − c_jᵀ Uo (Uoᵀ C_ho Uo)⁻¹ Uoᵀ c_j,  c_j = C_ho e_j
             (coordinate j's variance left after regressing it on the k tracked directions, on fresh batches)
  noise of a leftover estimate: Ψ from the two independent halves h0, h1 (25 batches each);
             relSE_j = |res_j(h0) − res_j(h1)| / √2 / res_j, rescaled to the tracker's memory n_eff = (1+β)/(1−β)
             = 199 steps (β = 0.99) as relSE · √(25 / 199).
Reported per side: over the coordinates with ψ_j < 0.1 (and over all): median log(ψ_ho / ψ), its split-half floor
median |log ψ_ho(h0) − log ψ_ho(h1)|, and median relSE at n_eff.
usage: python psi_ho.py <rule> <ckpt dir> <share dir> <out json>"""
import json
import math
import os
import sys

import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
from states import Checkpoint, pair_index, side  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
rule, ckp, sd, outp = sys.argv[1:5]
ck = Checkpoint(ckp)
res = []
for stem in sorted(s[:-3] for s in os.listdir(sd) if s.startswith("L")):
    p = torch.load(os.path.join(sd, stem + ".pt"), weights_only=False, map_location=dev)
    name, s = p["name"], p["side"]
    f = side(ck, pair_index(name), s, rule, dev=dev)
    Di = f["Dinv"]
    Uo, _ = torch.linalg.qr(f["U"])
    Njj = f["l"] * (1 - Uo.square().sum(1)).clamp_min(0) + (Uo.square() * (f["lam"] * f["l"])).sum(1)
    psi = f["l"] / Njj

    def resid(T):
        C = Di[:, None] * T.double() * Di[None, :]
        CU = C @ Uo
        sh = (CU * torch.linalg.solve(Uo.T @ CU, CU.T).T).sum(1)
        r = torch.diagonal(C) - sh
        return r, torch.diagonal(C)

    n0, n1 = p["n_half"]
    r0, c0 = resid(p["emp_h0"]); r1, c1 = resid(p["emp_h1"])
    rp, cp = resid((p["emp_h0"] * n0 + p["emp_h1"] * n1) / (n0 + n1))
    psi_ho = (rp / cp).clamp_min(1e-12)
    lr = torch.log(psi_ho / psi)
    fl = torch.log((r0 / c0).clamp_min(1e-12) / (r1 / c1).clamp_min(1e-12)).abs()
    rel = ((r0 - r1).abs() / math.sqrt(2) / rp.clamp_min(1e-30)) * math.sqrt(25 / 199)
    low = psi < 0.1
    r_ = {"name": name, "side": s, "n_low": int(low.sum()), "logratio_all": lr.median().item(),
          "floor_all": fl.median().item(), "relSE_all": rel.median().item()}
    if low.any():
        r_.update(logratio_low=lr[low].median().item(), floor_low=fl[low].median().item(),
                  relSE_low=rel[low].median().item(), psi_low_med=psi[low].median().item(),
                  psi_ho_low_med=psi_ho[low].median().item())
    res.append(r_)
json.dump(res, open(outp, "w"), indent=1)
print("PSI_HO_OK", rule, len(res))

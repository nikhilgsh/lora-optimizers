"""Is the tracked contrast λ_i = K_i/ℓ of each rule's d-side metric real on held-out data? (Heywood test, item 1)
Per side and rule (the rule's own run and checkpoint; results/common/states.py side()), in the rule's whitened
coordinates C = Dinv T Dinv (the tracker models C ≈ U K Uᵀ + ℓ (I − U Uᵀ)):
  T_ho   = the true-target second moment E[ZᵀZ] (Z = g/√r) at w̄ of the same run, on batches the tracker never saw
           (jfun_accum shares, 2 x 25-batch halves h0, h1 per share dir, 2 share dirs);
  Uo     = orthonormalized stored U (QR, column order kept);
  λ_ho,i = (Uo_iᵀ C_ho Uo_i) / ℓ_ho,  ℓ_ho = tr((I − Uo Uoᵀ) C_ho) / (d − k);
  κ_i    = λ_i / λ_ho,i: > 1 means the rule damps direction i more than the held-out curvature contrast warrants.
Split-half floor: κ from the h0 half against κ from the h1 half (same directions), as log ratio.
Reported per side: median and max of log κ over all k, over the top 10 by λ, the top-1; the h0/h1 floor; ψ_min = min_j
ℓ/N_jj (N = U K Uᵀ + ℓ(I − UUᵀ) diag; the uniqueness share, Heywood → 0).
usage: python heywood_cal.py <rule> <ckpt dir> <share dir1,dir2> <out json>"""
import json
import os
import sys

import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
from states import Checkpoint, pair_index, side  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
rule, ckp, shares, outp = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
ck = Checkpoint(ckp)
stems = sorted(s[:-3] for s in os.listdir(shares[0]) if s.startswith("L"))
assert len(stems) >= 1, len(stems)


def lam_ho(C, Uo):
    d, k = Uo.shape
    Kh = torch.einsum("di,de,ei->i", Uo, C, Uo)
    lh = (torch.trace(C) - Kh.sum()) / (d - k)
    return Kh / lh


res = []
for stem in stems:
    P = [torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location=dev) for dd in shares]
    name, s = P[0]["name"], P[0]["side"]
    Th = []
    for j in (0, 1):                      # half j pooled over share dirs
        w = sum(p["n_half"][j] for p in P)
        Th.append(sum(p[f"emp_h{j}"].double() * p["n_half"][j] for p in P) / w)
    T = (Th[0] * sum(p["n_half"][0] for p in P) + Th[1] * sum(p["n_half"][1] for p in P)) / sum(sum(p["n_half"]) for p in P)
    f = side(ck, pair_index(name), s, rule, dev=dev)
    Di = f["Dinv"]
    lam = f["lam"]
    order = torch.argsort(lam, descending=True)
    U = f["U"][:, order]; lam = lam[order]
    Uo, Rr = torch.linalg.qr(U)
    Uo = Uo * torch.sign(torch.diagonal(Rr))[None, :]
    C = Di[:, None] * T * Di[None, :]
    lk = torch.log(lam / lam_ho(C, Uo))
    l0 = lam_ho(Di[:, None] * Th[0] * Di[None, :], Uo)
    l1 = lam_ho(Di[:, None] * Th[1] * Di[None, :], Uo)
    floor = torch.log(l0 / l1).abs()
    N_jj = f["l"] * (1 - Uo.square().sum(1)).clamp_min(0) + (Uo.square() * (lam * f["l"])).sum(1)
    psi = (f["l"] / N_jj)
    r = {"name": name, "side": s, "d": U.shape[0], "k": U.shape[1], "lam_max": lam[0].item(),
         "lam_ho_max": lam_ho(C, Uo)[0].item(),
         "logk_med": lk.median().item(), "logk_top10_med": lk[:10].median().item(), "logk_top1": lk[0].item(),
         "logk_max": lk.max().item(), "floor_med": floor.median().item(), "floor_top10_med": floor[:10].median().item(),
         "psi_min": psi.min().item(), "n_psi_lt_1e-2": int((psi < 1e-2).sum())}
    res.append(r)
    print(f"== {rule} {stem} λmax {r['lam_max']:.1f} λho {r['lam_ho_max']:.1f} logκ top1 {r['logk_top1']:+.2f} "
          f"top10 {r['logk_top10_med']:+.2f} all {r['logk_med']:+.2f} floor10 {r['floor_top10_med']:.2f} ψmin {r['psi_min']:.1e}",
          flush=True)
json.dump(res, open(outp, "w"), indent=1)
print("HEYWOOD_CAL_OK", rule, len(res))

"""Mechanism (b) of the level (polar_step_flow.md §5h follow-up): does pinning the level ℓ := 1 move msign's row ratios?

The step W = (M Y Mᵀ)^-1/2 M Y has the implicit r-side whitener R = M Y Mᵀ ≈ S² + τ C_r (S² = Ḡ Y Ḡᵀ signal,
τ = ν tr(Y C_d) noise floor). Row directions with ρ_k = eig((τC_r)^-1/2 S² (τC_r)^-1/2) > 1 are orthogonalized, the
rest get a linear step. The level enters τ through the bulk. Per side, on the candidate's OWN lr-0.12 checkpoint
(states.side, rule "cand") and its redo shares bar<step>_s1 / _s2 (true targets, 50 B16 batches each):
  own     Y = Dinv (P + U diag(ℓ/K) Uᵀ) Dinv     (the candidate's applied metric, λ = K/ℓ)
  pinned  the same with ℓ := 1 (λ = K): polon's level, the only change
Moments, split-half S² and J: jfun.J_of (S² = sym(Ḡ1 Y Ḡ2ᵀ) from the two shares, PSD part; noise from their union).
Reported per side and level: ρ_k median / p90 / max / fraction > 1, J (Prop. 5), and
  bulk_tau  = tr(Dinv P Dinv C_d) / tr(Y C_d): bulk share of the noise floor τ,
  bulk_sig  = tr sym(Ḡ1 Dinv P Dinv Ḡ2ᵀ) / tr S²: bulk share of the split-half signal (before the PSD clip).
Prediction (§5h follow-up): pinning lowers τ relative to the span signal, moving a visible fraction of ρ_k across 1;
if almost none cross, mechanism (b) cannot matter at these states.
usage: python results/t_vs_gn/level_rho.py <step> <out json>"""
import json
import os
import sys

import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: jfun's split-half J
from states import Checkpoint, pair_index, side  # noqa: E402
from jfun import J_of, moments, dev  # noqa: E402

st = int(sys.argv[1]); outp = sys.argv[2]
F = f"/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12/"
ck = Checkpoint(F + f"ckpt{st}")
dirs = [F + f"bar{st}_s{i}" for i in (1, 2)]
stems = sorted(s[:-3] for s in os.listdir(dirs[0]) if s.startswith("L"))
res = []
for stem in stems:
    parts = []
    for dd in dirs:
        o = torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location=dev)
        r = o["zsum_emp"].shape[0]; nh = o["n_half"]; n = sum(nh)
        parts.append({"n": n, "sG": o["zsum_emp"].to(torch.float64) * r ** 0.5,
                      "sGG": o["rrsum_emp"].to(torch.float64) * r,
                      "sGtG": (o["emp_h0"].to(torch.float64) * nh[0] + o["emp_h1"].to(torch.float64) * nh[1]) * r})
        name, s = o["name"], o["side"]
        del o
    f = side(ck, pair_index(name), s, "cand", dev=dev)
    Uo = torch.linalg.qr(f["U"])[0]
    Di = f["Dinv"]
    d = Di.shape[0]
    P = torch.eye(d, dtype=torch.float64, device=dev) - Uo @ Uo.T
    Yb = Di[:, None] * P * Di[None, :]
    G1 = moments(parts[:1], r)[0]; G2 = moments(parts[1:], r)[0]
    _, _, Cd, _ = moments(parts, r)
    row = {"name": name, "side": s, "d": d, "k": Uo.shape[1], "l_own": f["l"].item(), "levels": {}}
    for tag, lam in (("own", f["lam"]), ("pinned", f["K"])):
        Y = Yb + (Di[:, None] * Uo) @ torch.diag(1.0 / lam) @ (Di[:, None] * Uo).T
        out = J_of(parts[:1], parts[1:], Y, r)
        out["bulk_tau"] = ((Yb * Cd).sum() / (Y * Cd).sum()).item()
        out["bulk_sig"] = ((G1 @ Yb * G2).sum() / (G1 @ Y * G2).sum()).item()
        row["levels"][tag] = out
        del Y
    res.append(row)
    a, b = row["levels"]["own"], row["levels"]["pinned"]
    print(f"{stem:16s} d={d} k={row['k']} ℓ={row['l_own']:.3f} | rho med/p90/max/frac>1 own {a['rho_median']:.3g}/"
          f"{a['rho_p90']:.3g}/{a['rho_max']:.3g}/{a['frac_rho_gt1']:.3f} pin {b['rho_median']:.3g}/{b['rho_p90']:.3g}/"
          f"{b['rho_max']:.3g}/{b['frac_rho_gt1']:.3f} | bulk_tau {a['bulk_tau']:.2f}->{b['bulk_tau']:.2f} bulk_sig "
          f"{a['bulk_sig']:.2f}->{b['bulk_sig']:.2f} | J {a['J']:.4g}->{b['J']:.4g}", flush=True)
    json.dump(res, open(outp, "w"), indent=1)
    del parts, P, Yb
    torch.cuda.empty_cache()
print("LEVEL_RHO_OK", st, len(res))

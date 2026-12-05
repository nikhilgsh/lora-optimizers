"""Heavy-tail check for kron.py's probe result: are the eig_heldout block deviations carried by a few batches?

Per side: t_b = ‖ζ_b‖_F² (test batches b < 128), max/median of t_b, the share of tr C_r from the top-5 batches, the
participation ratio n_eff = (Σt)²/Σt² (= n for equal batches), and the eig_heldout block means of ρ̃ (kron.blocks)
recomputed after dropping the k largest-t_b batches (k = 0, 6, 13: 0, 5, 10 %), ζ re-centred on the kept batches.
run: python results/kron_test/tails.py > results/kron_test/tails.log 2>&1   (CPU, a few minutes)
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling kron.py (results dir is not a package)
import kron  # noqa: E402

torch.manual_seed(0)
for L, m, s in kron.SIDES:
    k = kron.sname(L, m, s)
    G = torch.load(f"{kron.OUT}/{k}.pt")["g"]
    Gt, Gb = G[:128], G[128:].double()
    Zb = Gb - Gb.mean(0)
    Crb, Cdb = kron.moments(Zb)
    _, Vr = kron.eigh_desc(Crb); _, Vd = kron.eigh_desc(Cdb)
    Vp, Up = kron.cross(Vr.float(), Vd.float())
    Z = Gt - Gt.mean(0)
    t = (Z ** 2).sum((1, 2))
    srt = t.sort(descending=True)
    print(f"{k}: t max/median {(t.max() / t.median()).item():.2f}  top5 share {(srt.values[:5].sum() / t.sum()).item():.3f}"
          f"  n_eff {(t.sum() ** 2 / (t ** 2).sum()).item():.1f} of {len(t)}", flush=True)
    for drop in (0, 6, 13):
        keep = srt.indices[drop:]
        Zk = Gt[keep] - Gt[keep].mean(0)
        rho, _ = kron.probe_stats(Zk, Vp, Up, torch.ones(1, len(keep)))
        bl = kron.blocks(rho)
        print(f"   drop {drop:2d}: CV {(rho.std() / rho.mean()).item():.3f}  " +
              "  ".join(f"{b} {v:.3f}" for b, v in bl.items()), flush=True)

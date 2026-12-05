"""Whiten-then-accumulate vs polon's accumulate-then-whiten momentum, per step around a refresh (step-8000 checkpoint, refresh at
step 8200): 1 - cos between the two steps from recorded per-step gradients (staleness_maware.py --save_grads)."""
# whiten-then-accumulate vs polon's accumulate-then-whiten around the step-8200 refresh (offsets 180-220 from step 8000)
import json, torch
from lora_playground import metric_oracle as mo
C = "/mnt/ceph/users/nghosh/dside_kl_fit/b16r8"
mm = torch.load(f"{C}/moms8000_refresh_every1.pt", map_location="cpu", weights_only=False)
gg = torch.load(f"{C}/grads8000_refresh.pt", map_location="cpu", weights_only=False)["grads"]
b = 0.9
offs = sorted({o for o, _, _ in mm["moms"] if o >= 180})
print("offsets", offs[0], offs[-1], "U versions:", {k: [v[0] for v in L] for k, L in list(mm["live"].items())[:1]})
def W_at(i, side, o):            # metric applied by step o+1 is the one recorded at offset o
    D = mm["Dlive"][(o, i, side)][0].double()
    _, U, K = [v for v in mm["live"][(i, side)] if v[0] <= o][-1]
    return D.sqrt(), U.double(), K.double()
rows = []
for i, (L, mod) in sorted(mm["names"].items()):
    for side in "AB":
        m = mm["moms"][(180, i, side)].double()
        ds, U, K = W_at(i, side, 179) if (179, i, side) in mm["Dlive"] else W_at(i, side, 180)
        mt = mo.w_apply(m[None], ds, U, K)[0]          # whitened momentum at 180: exact while W was constant
        res, chk = [], []
        for t in range(181, offs[-1] + 1):
            g = gg[(t, i, side)].double()
            ds, U, K = W_at(i, side, t - 1)
            m = b * m + (1 - b) * g
            gw = mo.w_apply(g[None], ds, U, K)[0]
            mt = b * mt + (1 - b) * gw
            if (t, i, side) in mm["moms"]:
                ref = mm["moms"][(t, i, side)].double()
                chk.append(((m - ref).norm() / ref.norm()).item())
            N, Nt = b * m + (1 - b) * g, b * mt + (1 - b) * gw
            s1 = mo.lowrank_step(N[None], ds, U, K)[0]
            s2 = mo.wt_apply(mo.msign(Nt[None]), ds, U, K)[0]
            res.append((t, mo.cos_err(s1[None], s2[None]).item()))
        rows.append(dict(layer=L, module=mod, side=side, d=ds.numel(), err=res, mom_check=max(chk) if chk else None))
        e = dict(res)
        print(f"{L:>2} {mod:>9} {side} d={ds.numel():5d} mom-recon relerr {max(chk):.1e} | 1-cos at t=199 {e[199]:.4f} 201 {e[201]:.4f} 202 {e[202]:.4f} 205 {e[205]:.4f} 210 {e[210]:.4f} 220 {e[220]:.4f}")
json.dump(rows, open("/mnt/home/nghosh/lora/results/oracle_window/whiten_order_step8200.json", "w"))

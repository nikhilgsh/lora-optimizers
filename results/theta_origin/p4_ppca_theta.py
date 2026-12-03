"""P4: implied off-subspace θ of polon, polon δ=1e-8 (d8), the oi tracker at level 1 (L1) and cand (CPU, states only).

Deployed d-side metric of every rule (optim.py `_lowrank_group`): Q̂ ∝ D^½ (I + U(λ − 1)Uᵀ) D^½, D = (q + δ q_max)/q_max,
λ = polon's sketch K (polon, d8), tracker K (L1, --lowrank_track_level_one), tracker K/ℓ (cand). The head λ is on the
unit-diagonal whitened scale, so relative to it the complement sits at c = 1 (polon, d8, L1) or c = ℓ (cand).
θ_rule/τ̄ = c · HM(q̃)/AM(q) (delocalized-direction approximation, q̃ = q + δ q_max, τ̄ = AM of diag T ≈ AM(q)).
Also: the tracker's unit-diagonal check (ΣK + (d − k)ℓ)/d, and ℓ over steps for cand and L1.
usage: python p4_ppca_theta.py
"""
import numpy as np
import torch

from lora_playground.applied_metric import run_delta
from lora_playground.checkpoint import read_checkpoint

R = "/mnt/ceph/users/nghosh/lora_ckpt"
RUNS = {"polon": f"{R}/polon_seed1/polon", "d8": f"{R}/polon_seed1/d8",
        "L1": f"{R}/long_pair/lin_cand_l1_lr0.12", "cand": f"{R}/long_pair/lin_cand_lr0.12"}
qq = lambda a: f"{np.median(a):.3g} [{np.quantile(a, .1):.3g}, {np.quantile(a, .9):.3g}]"


def load(run, step):
    ck = read_checkpoint(f"{RUNS[run]}/ckpt_step{step}")
    ps, delta = ck["payload"]["pair_state"], run_delta(ck["meta"])
    rows = []
    for i in sorted(ps):
        st = ps[i]
        for s in "AB":
            q = st["Q" if s == "A" else "P"].double()
            qt = q + delta * q.max()
            hm, am = (1 / (1 / qt).mean()).item(), q.mean().item()
            c, tr = 1.0, float("nan")
            if f"lroil_{s}" in st:
                l = st[f"lroil_{s}"].double().item(); K = st[f"lroiK_{s}"].double()
                d, k = q.numel(), K.numel()
                tr = (K.sum().item() + (d - k) * l) / d
                if run == "cand":
                    c = l
                ell = l
            else:
                ell = float("nan")
            rows.append(dict(d=q.numel(), th=c * hm / am, hm_am=hm / am, ell=ell, tr=tr,
                             floor=(q < delta * q.max()).double().mean().item()))
    return delta, rows


res = {}
for run, step in [("polon", 2000), ("d8", 2000), ("L1", 2000), ("cand", 2000), ("polon", 4500), ("d8", 4500)]:
    delta, rows = load(run, step)
    res[(run, step)] = rows
    th = np.array([r["th"] for r in rows]); fl = np.array([r["floor"] for r in rows])
    print(f"{run:5s} s{step}  δ={delta:g}  θ/τ̄ = {qq(th)}   fraction of q below δ q_max = {qq(fl)}")
print()
print("Columns: ratio | median over sides [q10, q90] | fraction of sides with ratio < 1")
for (a, b) in [(("cand", 2000), ("L1", 2000)), (("L1", 2000), ("polon", 2000)), (("cand", 2000), ("polon", 2000)),
               (("d8", 2000), ("polon", 2000)), (("d8", 4500), ("polon", 4500)), (("L1", 2000), ("d8", 2000))]:
    x = np.array([ra["th"] / rb["th"] for ra, rb in zip(res[a], res[b])])
    print(f"  θ_{a[0]}/θ_{b[0]} s{a[1]} | {qq(x)} | {np.mean(x < 1):.2f}")
for run in ("cand", "L1"):
    l = np.array([r["ell"] for r in res[(run, 2000)]]); tr = np.array([r["tr"] for r in res[(run, 2000)]])
    print(f"  {run} s2000: ℓ = {qq(l)} ; unit-diagonal check (ΣK + (d−k)ℓ)/d = {qq(tr)}")
    for dd in (512, 2048, 8192):
        m = np.array([r["d"] == dd for r in res[(run, 2000)]])
        print(f"      d={dd}: ℓ = {qq(l[m])}  (n={m.sum()})")
print("ℓ over steps (median over sides [q10, q90]):")
for run in ("cand", "L1"):
    for step in (250, 500, 1000, 1500, 2000):
        _, rows = load(run, step)
        print(f"  {run} s{step}: {qq(np.array([r['ell'] for r in rows]))}")
print("P4_OK")

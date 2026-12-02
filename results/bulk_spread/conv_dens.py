"""Truncation convergence of the deflated-Lanczos bulk rule: cross-fit quadrature at k = 20, 30, 40 steps.

Sources: d40_{metric}.json (start seed 4000; full 40-step T_B, truncations = leading k x k blocks, exact for Lanczos)
and d40s1_{metric}.json (start seed 4001; step-20/30 dumps of T_B[:k,:k] written mid-run, plus the final 40-step T_B).
Rule: nodes eig(T_B[:k,:k]) (clipped at 0), counts |u0|^2 U[0]^2; f applied exactly at the nodes via the traj.py
EMA-Nesterov recursion (c = 1); the 20 deflated directions add < 1e-5 to the loss and are left out.
Per arm: retained = L_n(9000)/L_n(5000); D_n(t) = L_n(t) - L_n(9000). Paired by start seed:
dD_n(t) = D_n,d8(t) - D_n,polon(t); Δ retained = ΔL_n(9000)/ΔL_n(5000). Signal term dD_s(t) from late_deficit/tail.json.
# SPLIT: n/a, reads cross-fit compressions (basis from GN A = [0,64), compression on B = [64,128)); selects nothing
usage: OMP_NUM_THREADS=4 python conv_dens.py
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..")
T, BETA = 9000, 0.9
eta = 1 - np.arange(T) / T
TS = (2000, 3500, 5000, 6000, 7000, 8000, 9000)
MU2 = {"polon": 67.2, "polon_d8": 55.9}              # cross-fit bulk second moment tr(P M_B P M_C), b64 run, 8 probes
tail = json.load(open(os.path.join(R, "late_deficit", "tail.json")))
meas = {k: {int(t): v for t, v in r.items()} for k, r in tail["meas"].items()}
sig = {int(t): v["dDs"] for t, v in tail["model"]["as_run"]["rows"].items()}


def e_grid(z):
    z = np.asarray(z, float); S1 = eta.sum(); b = BETA; b2 = b * b
    Cxx = np.zeros_like(z); Cxm = np.zeros_like(z); Cmm = np.zeros_like(z); res = {}
    for t in range(T):
        q = z * eta[t] / (2 * S1)
        a_, bm, bx, c_ = 1 - q * (1 - b2), -q * b2, -q * (1 - b2), (1 - b)
        Cxx, Cxm, Cmm = (a_ * a_ * Cxx + 2 * a_ * bm * Cxm + bm * bm * Cmm + bx * bx,
                         a_ * c_ * Cxx + (a_ * b + bm * c_) * Cxm + bm * b * Cmm + bx * (1 - b),
                         c_ * c_ * Cxx + 2 * c_ * b * Cxm + b * b * Cmm + (1 - b) ** 2)
        if t + 1 in TS:
            res[t + 1] = 0.5 * Cxx
    return res


rules = {}                                            # (metric, seed, k) -> (TB, u0n2)
ZF = NTOK = None
for pfx in ("d40", "d40s1"):
    for m in MU2:
        f = os.path.join(HERE, f"{pfx}_{m}.json")
        if not os.path.exists(f):
            continue
        j = json.load(open(f)); ZF, NTOK = j["zfac"], j["ntok_step"]
        for p in j.get("dlanczos", []):
            TB = np.array(p["TB"])
            for k in (20, 30, 40):
                if TB.shape[0] >= k:
                    rules[(m, p["seed"], k)] = (TB[:k, :k], p["u0_norm2"])
        for d in j.get("dumps", []):
            for k, v in d["dumps"].items():
                rules.setdefault((m, d["seed"], int(k)), (np.array(v["TB"]), d["u0_norm2"]))

L, info = {}, {}
for key, (TB, n2) in sorted(rules.items()):
    lam, U = np.linalg.eigh(TB); lam = np.clip(lam, 0, None); n = n2 * U[0] ** 2; z = ZF * lam
    e = e_grid(z)
    L[key] = {t: float((n * e[t]).sum()) / NTOK for t in TS}
    tr = float((n * lam).sum()); mu2 = float((n * lam ** 2).sum())
    zs = np.sort(z)[::-1]
    info[key] = dict(tr=tr, mu2=mu2, nodes=len(z), n_z_gt1=float(n[z > 1].sum()), tr_z_gt1=float((n * lam)[z > 1].sum() / tr),
                     tr_z_gt10=float((n * lam)[z > 10].sum() / tr), lump_z=float(z[np.argmax(n)]), lump_n=float(n.max()))

print("== 1. per arm, seed and truncation k: rule statistics and noise loss")
print("  metric   seed  k | rule tr    | rule mu2 / meas | n(z>1)    tr share z>1, z>10 | heaviest node z (count) | L_n(5000)  L_n(9000) retained | D_n(5000)")
for key in sorted(L):
    m, s, k = key; i, Lt = info[key], L[key]
    print(f"  {m:8s} {s} {k:2d} | {i['tr']:.4e} | {i['mu2'] / MU2[m]:.3f}           | {i['n_z_gt1']:.3e} {i['tr_z_gt1']:.3f} {i['tr_z_gt10']:.3f} | "
          f"{i['lump_z']:.3f} ({i['lump_n']:.3e}) | {Lt[5000]:.4e} {Lt[9000]:.4e} {Lt[9000] / Lt[5000]:.3f} | {Lt[5000] - Lt[9000]:.4e}")
print(f"  measured total tail drop D polon(5000): {meas['orig(seed0)'][5000]['D_polon']:.3e} / {meas['rerun(seed1)'][5000]['D_polon']:.3e}")

print("\n== 2. paired d8 - polon by start seed and k: Δ retained, dD_n(t) (+ signal) vs measured dD seed0 / seed1")
out = {"L": {f"{a}_{b}_{c}": v for (a, b, c), v in L.items()}, "info": {f"{a}_{b}_{c}": v for (a, b, c), v in info.items()},
       "paired": {}}
for (m, s, k) in sorted(L):
    if m != "polon" or ("polon_d8", s, k) not in L:
        continue
    P_, Q_ = L[("polon", s, k)], L[("polon_d8", s, k)]
    dD = {t: (Q_[t] - Q_[9000]) - (P_[t] - P_[9000]) for t in TS}
    dret = (Q_[9000] - P_[9000]) / (Q_[5000] - P_[5000])
    out["paired"][f"{s}_{k}"] = dict(dD=dD, delta_retained=dret)
    print(f"  seed {s} k {k}: ΔL_n(5000) {Q_[5000] - P_[5000]:+.3e} ΔL_n(9000) {Q_[9000] - P_[9000]:+.3e} Δ retained {dret:.3f} | "
          + " ".join(f"t{t}: {dD[t] + sig[t]:+.2e}" for t in TS[:-1]))
print("  measured dD:         " + " ".join(f"t{t}: {meas['orig(seed0)'][t]['dD']:+.2e}/{meas['rerun(seed1)'][t]['dD']:+.2e}" for t in TS[:-1]))
json.dump(out, open(os.path.join(HERE, "conv_dens.json"), "w"), indent=1, default=float)
print("CONV_OK")

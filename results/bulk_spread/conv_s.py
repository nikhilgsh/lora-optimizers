"""Bulk density from the symmetrized cross-fit Lanczos (bspread_wrap.py MS_MODE=slanczos), per dump step k.

S = 1/2 (P M_A P P M_B P + P M_B P P M_A P), P = I - QQ^T (Q: 20-step A-Krylov basis); E S = (P Mbar P)^2 for
independent GN sets A = [0,64), B = [64,128), so S's spectrum estimates the squared population bulk eigenvalues without
either set's in-sample spikes. Rule from T_S[:k,:k] (start u0 = P z, seed 4000, shared by both arms): nodes s_i = eig,
counts n_i = |u0|^2 U[0,i]^2; lambda_i = sqrt(max(s_i, 0)) (negative nodes: weight reported, mapped to lambda = 0);
z_i = zfac lambda_i. Checks: sum n s vs measured cross-fit mu2 (67.2 polon, 55.9 d8, b64 run, 8 probes); sum n lambda vs
measured tau (8.52e3, 7.96e3). f applied exactly at the lambda nodes (traj.py EMA-Nesterov recursion, c = 1).
# SPLIT: n/a, reads the cross-fit S compression (Q from A; S built from A and B jointly, no in-sample square); selects nothing
usage: OMP_NUM_THREADS=4 python conv_s.py
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..")
T, BETA = 9000, 0.9
eta = 1 - np.arange(T) / T
TS = (2000, 3500, 5000, 6000, 7000, 8000, 9000)
MU2 = {"polon": 67.2, "polon_d8": 55.9}
TAU = {"polon": 8.522e3, "polon_d8": 7.960e3}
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


L, out = {}, {"rules": {}, "paired": {}}
for m in MU2:
    f = os.path.join(HERE, f"s30_{m}.json")
    if not os.path.exists(f):
        continue
    j = json.load(open(f)); ZF, NTOK = j["zfac"], j["ntok_step"]
    for p in j.get("slanczos", []):
        for k, v in sorted(p["dumps"].items(), key=lambda kv: int(kv[0])):
            th, U = np.linalg.eigh(np.array(v["TS"])); n = p["u0_norm2"] * U[0] ** 2
            lam = np.sqrt(np.clip(th, 0, None)); z = ZF * lam; e = e_grid(z)
            Lt = {t: float((n * e[t]).sum()) / NTOK for t in TS}
            key = (m, p["seed"], int(k)); L[key] = Lt
            o = np.argsort(z)[::-1]; L5 = n * e[5000]
            rows = [dict(z=float(z[i]), n=float(n[i]), tr_share=float(n[i] * lam[i] / (n * lam).sum()),
                         L5_share=float(L5[i] / L5.sum()), ret=float(e[9000][i] / e[5000][i]) if e[5000][i] > 0 else None) for i in o]
            out["rules"][f"{m}_{p['seed']}_{k}"] = dict(rows=rows, L=Lt)
            print(f"\n== {m} seed {p['seed']} k {k}: sum n s {float((n * th).sum()):.3e} (meas mu2 {MU2[m]}) | sum n lambda "
                  f"{float((n * lam).sum()):.3e} (meas tau {TAU[m]:.3e}) | neg-node weight {float(n[th < 0].sum()):.3e} "
                  f"(sum n s over neg {float((n * th)[th < 0].sum()):.2e})")
            print(f"   L_n(5000) {Lt[5000]:.4e} L_n(9000) {Lt[9000]:.4e} retained {Lt[9000] / Lt[5000]:.3f} | D_n(5000) "
                  f"{Lt[5000] - Lt[9000]:.4e} (measured total polon 3.13e-2 / 3.05e-2) | D_n(2000) {Lt[2000] - Lt[9000]:.4e}")
            print("     z          | count     | trace share | L(5000) share | e9000/e5000")
            for r_ in rows:
                if r_["L5_share"] > 2e-3 or r_["tr_share"] > 2e-3:
                    print(f"     {r_['z']:10.3f} | {r_['n']:.3e} | {r_['tr_share']:.4f}      | {r_['L5_share']:.4f}        | "
                          f"{r_['ret'] if r_['ret'] is None else round(r_['ret'], 3)}")

print("\n== paired d8 - polon (same start seed, same k): Δ retained, dD_n(t) + signal vs measured seed0 / seed1")
for (m, s, k) in sorted(L):
    if m != "polon" or ("polon_d8", s, k) not in L:
        continue
    P_, Q_ = L[("polon", s, k)], L[("polon_d8", s, k)]
    dD = {t: (Q_[t] - Q_[9000]) - (P_[t] - P_[9000]) for t in TS}
    dret = (Q_[9000] - P_[9000]) / (Q_[5000] - P_[5000])
    out["paired"][f"{s}_{k}"] = dict(dD=dD, delta_retained=dret)
    print(f"  seed {s} k {k}: ΔL_n(5000) {Q_[5000] - P_[5000]:+.3e} ΔL_n(9000) {Q_[9000] - P_[9000]:+.3e} Δ retained {dret:.3f} | "
          + " ".join(f"t{t}: {dD[t] + sig[t]:+.2e}" for t in TS[:-1]))
print("  measured dD:  " + " ".join(f"t{t}: {meas['orig(seed0)'][t]['dD']:+.2e}/{meas['rerun(seed1)'][t]['dD']:+.2e}" for t in TS[:-1]))
json.dump(out, open(os.path.join(HERE, "conv_s.json"), "w"), indent=1, default=float)
print("CONV_S_OK")

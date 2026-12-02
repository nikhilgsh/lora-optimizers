"""Where does the model's noise Δ (d8 - polon) sit in z, and how much of it survives 5000 -> 9000?
(a) per-node retained fraction r(z) = e(9000)/e(5000) of the EMA-Nesterov recursion, weighted by |Δ| contribution;
(b) scan of the z multiplier c: Δn(5000), Δn(9000), retained ratio. Reuses traj.py definitions. usage: python zscan.py
"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..")
src = open(os.path.join(R, "delta_traj", "traj.py")).read()
MARK = 'res = {"meas": meas'
assert src.count(MARK) == 1
g = {"__file__": os.path.join(R, "delta_traj", "traj.py"), "__name__": "traj_lib"}
exec(compile(src.split(MARK)[0], "traj.py", "exec"), g)
keys, lam, wts, owner, ZF, D, NTOK = (g[k] for k in ("keys", "lam", "wts", "owner", "ZF", "D", "NTOK"))
T, eta, BETA = g["T"], g["eta"], g["BETA"]


def node_e(c, ts=(3500, 5000, 9000)):
    """per-node e(t) = 1/2 Cxx (same recursion as traj.noise_traj, n = 1 always)."""
    z = c * ZF * lam; S1 = eta.sum(); b = BETA; b2 = b * b
    Cxx = np.zeros_like(z); Cxm = np.zeros_like(z); Cmm = np.zeros_like(z); out = {}
    for t in range(T):
        q = z * eta[t] / (2 * S1)
        a, bm, bx, c_ = 1 - q * (1 - b2), -q * b2, -q * (1 - b2), (1 - b)
        Cxx, Cxm, Cmm = (a * a * Cxx + 2 * a * bm * Cxm + bm * bm * Cmm + bx * bx,
                         a * c_ * Cxx + (a * b + bm * c_) * Cxm + bm * b * Cmm + bx * (1 - b),
                         c_ * c_ * Cxx + 2 * c_ * b * Cxm + b * b * Cmm + (1 - b) ** 2)
        if t + 1 in ts:
            out[t + 1] = 0.5 * Cxx
    return z, out


sgn = np.array([(+1 if keys[o][0] == "polon_d8" else -1 if keys[o][0] == "polon" else 0) for o in owner]) / 5.0
res = {}
for cname, c in (("as_run", 1.0), ("lr0.12_nest", g["CASES"]["lr0.12_nest"])):
    z, e = node_e(c)
    contrib = {t: D * wts * e[t] / NTOK for t in e}            # per-node loss
    d = {t: float((sgn * contrib[t]).sum()) for t in e}         # Δn(t) d8 - polon
    print(f"\n== {cname} c={c:.4f}: Δn(3500) {d[3500]:+.3e}  Δn(5000) {d[5000]:+.3e}  Δn(9000) {d[9000]:+.3e}  "
          f"ratio 9000/5000 {d[9000]/d[5000]:.3f}")
    bins = [0, 1, 3, 10, 30, 100, 300, 1e3, 1e9]
    print("   z-bin | Δn(5000) | Δn(9000) | retained r=e9000/e5000 (Δ-weighted) | polon L(5000) share")
    Lp = contrib[5000] * (sgn < 0)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (z >= lo) & (z < hi)
        d5 = (sgn * contrib[5000])[m].sum(); d9 = (sgn * contrib[9000])[m].sum()
        print(f"  [{lo:g},{hi:g}) | {d5:+.2e} | {d9:+.2e} | {d9/d5 if d5 else float('nan'):.3f} | {Lp[m].sum()/Lp.sum():.3f}")
    res[cname] = dict(c=c, d=d)
print("\n== scan of z multiplier (c relative to as_run): Δn(5000), Δn(9000), ratio")
scan = {}
for c in (0.545, 1, 2, 4, 8, 16, 32, 64, 128):
    z, e = node_e(c, ts=(5000, 9000))
    d5 = float((sgn * D * wts * e[5000] / NTOK).sum()); d9 = float((sgn * D * wts * e[9000] / NTOK).sum())
    Lp5 = float(((sgn < 0) * D * wts * e[5000] / NTOK).sum() * -5 * -1 / 5 * 5) / 5
    scan[c] = dict(d5=d5, d9=d9, ratio=d9 / d5)
    print(f"  c={c:7.3f}  Δn(5000) {d5:+.3e}  Δn(9000) {d9:+.3e}  ratio {d9/d5:.3f}")
json.dump(dict(res=res, scan=scan), open(os.path.join(HERE, "zscan.json"), "w"), indent=1)
print("ZSCAN_OK")

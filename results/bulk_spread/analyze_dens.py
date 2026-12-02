"""Resolved bulk density of M at polon s4500 (deflated Lanczos) and its noise-loss annealing; d8 - polon tail gap.

Inputs: d40_{metric}.json (bspread_wrap.py MS_MODE=dlanczos). Per probe (start u0 = P z, seed 4000 + p, shared across
metrics): Lanczos on P M_A P (A = GN [0,64)), basis V; cross-fit compression T_B = V^T M_B V (B = [64,128)).
Bulk rule: nodes lambda_i = eig(T_B), counts n_i = |u0|^2 U[0,i]^2 (sum = |u0|^2 ~ D - 20), z_i = zfac lambda_i.
Top: the 20 deflated directions, eig of the m_spectrum seed-1000 T_B[:20,:20], count 1 each (loss share ~1e-5).
Noise model (results/delta_traj/traj.py, c = 1 as run): e_z(t) = 1/2 Cxx(t) of the EMA-Nesterov recursion (beta 0.9,
eta_t = 1 - t/9000); L_n(t) = sum_i n_i e_{z_i}(t) / N_tok. f is applied exactly at each node.
Reported: node table; per-arm L_n(t) and retained e(9000)/e(5000) = L_n(9000)/L_n(5000); per-arm tail drop
D_n(t) = L_n(t) - L_n(9000); paired (same start seed) d8 - polon dD_n(t) = D_n,d8(t) - D_n,polon(t), plus the signal
term of results/late_deficit/tail.json, against the measured dD(t).
# SPLIT: n/a, reads cross-fit outputs (Q and V from GN A = [0,64); nodes and weights from the compression on
# B = [64,128)); selects nothing
usage: OMP_NUM_THREADS=4 python analyze_dens.py [prefix (default d40)]
"""
import json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..")
MS = os.path.join(R, "m_spectrum")
SAVED = {"polon": "k64_polon.json", "polon_d8": "k64_polon_d8_s1000.json", "I": "k64_I_s1000.json"}
PFX = sys.argv[1] if len(sys.argv) > 1 else "d40"
T, BETA = 9000, 0.9
eta = 1 - np.arange(T) / T
TS = (2000, 3500, 5000, 6000, 7000, 8000, 9000)
J = {m: json.load(open(os.path.join(HERE, f"{PFX}_{m}.json"))) for m in SAVED if os.path.exists(os.path.join(HERE, f"{PFX}_{m}.json"))}
J = {m: j for m, j in J.items() if j.get("dlanczos")}
meta = next(iter(J.values())); ZF, NTOK = meta["zfac"], meta["ntok_step"]
tail = json.load(open(os.path.join(R, "late_deficit", "tail.json")))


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


top = {}
for m in J:
    TB = np.array(json.load(open(os.path.join(MS, SAVED[m])))["probes"][0]["TB"])[:20, :20]
    th = np.clip(np.linalg.eigvalsh(0.5 * (TB + TB.T)), 0, None); e = e_grid(ZF * th)
    top[m] = {t: float(e[t].sum()) / NTOK for t in TS}

out = {"probes": {}, "paired": {}}
L = {}
print("== 1. per metric and probe: checks, resolved bulk rule (cross-fit nodes of T_B), noise loss")
for m, j in J.items():
    for p in j["dlanczos"]:
        TB = np.array(p["TB"]); lam, U = np.linalg.eigh(TB); lam = np.clip(lam, 0, None)
        n = p["u0_norm2"] * U[0] ** 2; z = ZF * lam; e = e_grid(z)
        Lt = {t: float((n * e[t]).sum()) / NTOK + top[m][t] for t in TS}
        L[(m, p["seed"])] = Lt
        tr = float((n * lam).sum())
        # in-sample Ritz residuals of the (m-1)-step tridiagonal: beta_{m-1} |Y[m-2, i]| / theta_i (lanczos_full returns
        # m-1 betas, so the wrap's own ritz_resid is zero by construction and is not used)
        al, be = np.array(p["alpha"]), np.array(p["beta"]); k1 = len(al) - 1
        th1, Y1 = np.linalg.eigh(np.diag(al[:k1]) + np.diag(be[:k1 - 1], 1) + np.diag(be[:k1 - 1], -1))
        oo = np.argsort(th1)[::-1]; th1, Y1 = th1[oo], Y1[:, oo]
        rr = be[k1 - 1] * np.abs(Y1[k1 - 1]) / np.maximum(np.abs(th1), 1e-300)
        print(f"\n  {m:8s} seed {p['seed']} m {p['m']} | TB asym {p['TB_asym']:.1e} leak into Q {p['leak_Q']:.1e} | "
              f"bulk trace (rule) {tr:.4e} | in-sample Ritz rel resid: top3 {np.round(rr[:3], 4).tolist()} "
              f"median {np.median(rr):.3f}")
        MU2 = {"polon": 67.2, "polon_d8": 55.9, "I": 1653.0}   # cross-fit bulk second moment tr(P M_B P M_C), b64 run, 8 probes
        mu2r = float((n * lam ** 2).sum())
        print(f"    rule second moment sum n lambda^2 {mu2r:.3e} vs measured cross-fit mu2 {MU2[m]:.3e} (ratio {mu2r / MU2[m]:.3f}); "
              f"rule r_eff/D {tr ** 2 / mu2r / n.sum():.2e}")
        print(f"    L_n(5000) {Lt[5000]:.4e} L_n(9000) {Lt[9000]:.4e} retained {Lt[9000] / Lt[5000]:.3f} | D_n(5000) "
              f"{Lt[5000] - Lt[9000]:.4e} D_n(2000) {Lt[2000] - Lt[9000]:.4e}")
        o = np.argsort(z)[::-1]
        print("     node z     | count n   | trace share | L(5000) share | L(9000) share | e9000/e5000")
        L5, L9 = n * e[5000], n * e[9000]
        for i in o:
            if L5[i] / L5.sum() < 2e-3 and n[i] * lam[i] / tr < 2e-3:
                continue
            print(f"     {z[i]:10.3f} | {n[i]:.3e} | {n[i] * lam[i] / tr:.4f}      | {L5[i] / L5.sum():.4f}        | "
                  f"{L9[i] / L9.sum():.4f}        | {e[9000][i] / e[5000][i]:.3f}")
        bins = [0, 0.1, 1, 10, 100, 1e3, 1e9]
        sh = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = (z >= lo) & (z < hi)
            sh.append(f"[{lo:g},{hi:g}): n {n[s].sum():.2e} tr {(n * lam)[s].sum() / tr:.3f} L5 {L5[s].sum() / L5.sum():.3f}")
        print("     z bins: " + " | ".join(sh))
        out["probes"][f"{m}_{p['seed']}"] = dict(z=z.tolist(), n=n.tolist(), L=Lt, retained=Lt[9000] / Lt[5000],
                                                 ritz_rel_resid=rr.tolist())

print("\n== 2. paired d8 - polon (same start seed): dD_n(t) = D_n,d8(t) - D_n,polon(t); + signal; measured dD seed0 / seed1")
meas = {k: {int(t): v["dD"] for t, v in r.items()} for k, r in tail["meas"].items()}
measD = {k: {int(t): v["D_polon"] for t, v in r.items()} for k, r in tail["meas"].items()}
sig = {int(t): v["dDs"] for t, v in tail["model"]["as_run"]["rows"].items()}
seeds = sorted(s for (m, s) in L if m == "polon" and ("polon_d8", s) in L)
for s in seeds:
    P_, Q_ = L[("polon", s)], L[("polon_d8", s)]
    dD = {t: (Q_[t] - Q_[9000]) - (P_[t] - P_[9000]) for t in TS}
    dret = (Q_[9000] - P_[9000]) / (Q_[5000] - P_[5000])
    out["paired"][s] = dict(dD=dD, delta_retained=dret)
    print(f"  seed {s}: ΔL_n(5000) {Q_[5000] - P_[5000]:+.3e} ΔL_n(9000) {Q_[9000] - P_[9000]:+.3e} Δ retained {dret:.3f}")
    for t in TS:
        print(f"     t={t:5d} dD_n {dD[t]:+.3e} | +signal {dD[t] + sig[t]:+.3e} | measured {meas['orig(seed0)'][t]:+.2e} / "
              f"{meas['rerun(seed1)'][t]:+.2e} | D_n polon {P_[t] - P_[9000]:.3e} vs measured total D polon "
              f"{measD['orig(seed0)'][t]:.3e}")
json.dump(out, open(os.path.join(HERE, f"analyze_dens_{PFX}.json"), "w"), indent=1, default=float)
print("ANALYZE_DENS_OK")

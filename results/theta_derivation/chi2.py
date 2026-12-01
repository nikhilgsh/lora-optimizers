import sys, math, numpy as np
sys.path.insert(0, "/tmp/thetaderiv"); sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")
import fam, nm
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True); dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NTOK, T = 23456, 9000; Z = 1.5 * T * 4e-4
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith("s4500_cand|")})
cases = [(56, 1), (1, 56)]
out = {c: ([], [], []) for c in cases}
for sd in sides:
    tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
    spec = tau[tau > 0].astype(np.float64); cT = r / NTOK; S = s_p * T / (2 * eta)
    K = 2 * S / (cT * math.sqrt(nm.NU)); fl = 1e-4 * dmax[sd]
    th1 = fam.theta_fam_rho(spec, K, Z, 1.0)
    if th1 <= 0: continue
    for cn, cs in cases:
        th = fam.theta_fam_rho(spec, cn * K, Z, cs / cn)
        out[(cn, cs)][0].append(th == 0); out[(cn, cs)][1].append(th / fl); out[(cn, cs)][2].append(th / th1)
for c, (z, f, r) in out.items():
    print(f"χ_n={c[0]} χ_s={c[1]}: n={len(z)} θ=0 share {np.mean(z):.2f}  median θ/floor {np.median(f):.2f}  median θ/θ(1,1) {np.median(r):.3g}", flush=True)

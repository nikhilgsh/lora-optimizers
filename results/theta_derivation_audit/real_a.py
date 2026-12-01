import sys, math, numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/theta_derivation"); sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")
import fam, nm, rot
def dv(a, b):
    return a / b if b > 0 and np.isfinite(b) else float("nan")
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True)
dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NTOK, T, GAM = 23456, 9000, 0.5772156649
states = sys.argv[1].split(",") if len(sys.argv) > 1 else ["s4500_cand"]
stride = int(sys.argv[2]) if len(sys.argv) > 2 else 1
sides = sorted({k.rsplit("|", 1)[0] for k in C.files})
q = lambda a: (np.nanmedian(a), np.nanpercentile(a, 90) / np.nanpercentile(a, 10))
for st in states:
    R = {k: [] for k in "fb f0 z0 over56 r56 fl1 fl56 zst X rZ3 rZ5 pfit flb".split()}
    for sd in [s for s in sides if s.startswith(st + "|")][::stride]:
        tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]; d = int(d)
        spec = np.append(tau, np.full(d - len(tau), max(nb, 0.0))); spec = spec[spec > 0]
        cT = r / NTOK; S = s_p * T / (2 * eta); K = 2 * S / (cT * math.sqrt(nm.NU))
        Z = 1.5 * T * 4e-4
        th1, z1 = fam.theta_fam(spec, K, Z)
        thb = fam.theta_bnd(spec, K, 1.0)
        th0 = cT / S * math.sqrt(nm.NU * trT / (math.log(d) + GAM))
        th56, _ = fam.theta_fam(spec, 56 * K, Z)
        R["fb"].append(dv(th1, thb)); R["f0"].append(dv(th1, th0)); R["zst"].append(z1)
        R["X"].append(d * th1 / (trT / rot.H(1.0, d)) if th1 > 0 else np.nan)
        R["over56"].append(th56 == 0.0); R["r56"].append(th56 / th1 if th1 > 0 else np.nan)
        fl = 1e-4 * (dmax.get(sd, np.nan))
        R["fl1"].append(th1 / fl); R["fl56"].append(th56 / fl); R["flb"].append(th0 / fl)
        for sig, key in ((3e-4, "rZ3"), (5e-4, "rZ5")):
            R[key].append(dv(fam.theta_fam(spec, K, 1.5 * T * sig)[0], th1))
        R["pfit"].append(rot.fit_p(tau, d)[0])
    print(f"{st} (n={len(R['fb'])}): θ_fam/θ_bnd {q(R['fb'])[0]:.2f} [{q(R['fb'])[1]:.1f}]  θ_fam/θ0 {q(R['f0'])[0]:.2f} [{q(R['f0'])[1]:.1f}]  "
          f"ζ* {q(R['zst'])[0]:.2f}  X_p1 {q(R['X'])[0]:.2f}  σ̄3e-4/4e-4 {q(R['rZ3'])[0]:.2f}  5e-4/4e-4 {q(R['rZ5'])[0]:.2f}  "
          f"θ_fam/floor {q(R['fl1'])[0]:.0f}  θ0/floor {q(R['flb'])[0]:.0f}  | χ=56: θ=0 share {np.mean(R['over56']):.2f}  θ56/θ1 {q(R['r56'])[0]:.4f}  θ56/floor {q(R['fl56'])[0]:.2f}  "
          f"zero-θ1 share {np.mean(np.array(R['fl1'])==0):.2f}  bnd-noroot {np.mean(np.isnan(R['fb'])):.2f}  p_fit {q(R['pfit'])[0]:.2f}")

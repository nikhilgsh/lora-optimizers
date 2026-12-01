"""theta_fam under the revised model (pinched Fisher noise term, chi = 1; consumed persistent signal sigma = b =
1.8e-4 from results/link_L2): ratios to theta_0 (NM (15)) and to polon's floor, all 224 sides per state.
usage: python revised_theta.py <state>"""
import math, sys
import numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")        # bootstrap: NM helpers, not a package
sys.path.insert(0, "/mnt/home/nghosh/lora/results/theta_derivation")
import fam, nm  # noqa: E402
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True)
dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NTOK, T, GAM, B = 23456, 9000, 0.5772156649, 1.8e-4
st = sys.argv[1]
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith(st + "|")})
r0, rf, z0 = [], [], []
for sd in sides:
    tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
    spec = tau[tau > 0].astype(np.float64); cT = r / NTOK; S = s_p * T / (2 * eta)
    K = 2 * S / (cT * math.sqrt(nm.NU))
    th, _ = fam.theta_fam(spec, K, 1.5 * T * B)
    th0 = cT / S * math.sqrt(nm.NU * trT / (math.log(d) + GAM))
    r0.append(th / th0); rf.append(th / (1e-4 * dmax[sd])); z0.append(th == 0)
q = lambda a: f"{np.median(a):.2f} [q10 {np.quantile(a, .1):.2f}, q90 {np.quantile(a, .9):.2f}]"
print(f"{st} n={len(sides)}: theta/theta0 {q(r0)}  theta/floor {q(rf)}  zero share {np.mean(z0):.2f}")

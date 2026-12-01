"""Model-predicted final-loss change for polon floor delta 1e-4 -> 1e-8 (theta = delta*max T_jj), cached spectra."""
import sys, math, numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/theta_derivation"); sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")
import fam, nm
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True); dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NTOK, T = 23456, 9000; sig = float(sys.argv[2]) if len(sys.argv) > 2 else 4e-4; Z = 1.5*T*sig; zh = fam.z_head(Z)
st = sys.argv[1] if len(sys.argv) > 1 else "s4500_cand"
sides = sorted({k.rsplit("|",1)[0] for k in C.files if k.startswith(st+"|")})
def L(th, spec, K):   # side loss / (c_T sigma/2), at coupling already folded into K; prefactor 1/chi applied outside
    return fam.F(th, spec, K, Z)[0]
res = {}
chistar = []
for sd in sides:
    tau = C[sd+"|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd+"|sc"]
    spec = tau[tau > 0].astype(np.float64); cT = r/NTOK; S = s_p*T/(2*eta); K = 2*S/(cT*math.sqrt(nm.NU))
    cs = zh*math.sqrt((1/spec).sum())/K; chistar.append(cs)
    f4, f8 = 1e-4*dmax[sd], 1e-8*dmax[sd]
    for name, chi in (("1", 1.0), ("chistar", cs), ("4.4", 4.4), ("56", 56.0)):
        pre = cT*sig/(2*chi)
        dl = pre*(L(f8, spec, chi*K) - L(f4, spec, chi*K))
        base = pre*L(f4, spec, chi*K)
        res.setdefault(name, []).append((dl, base))
print(f"{st} sigma={sig} Z={Z:.2f} z_h={zh:.3f} n={len(sides)}  chi* median {np.median(chistar):.2f} q10 {np.quantile(chistar,.1):.2f} q90 {np.quantile(chistar,.9):.1f} share chi*<56 {np.mean(np.array(chistar)<56):.2f}")
for k, v in res.items():
    a = np.array(v)
    print(f"chi={k:8s}: sum dL(1e-8 minus 1e-4) {a[:,0].sum():+.3e}  share sides dL>0 {np.mean(a[:,0]>0):.2f}  sum model loss at 1e-4 {a[:,1].sum():.3e}  rel {a[:,0].sum()/a[:,1].sum():+.2e}")

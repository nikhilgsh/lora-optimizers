"""Persistent-signal fraction pi (P7): threshold existence, and floor-removal sign at chi = 1, 4.4, 56."""
import sys, math, numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic"); import nm
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True); dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NTOK, T, sig = 23456, 9000, 4e-4; Z = 1.5*T*sig
zz = np.logspace(-6, math.log10(200), 20000)
zp = zz*nm.psi(zz)/Z
print(f"Z={Z}: max_z zψ(z)/Z = {zp.max():.4f} at z={zz[zp.argmax()]:.2f}")
for pi in (0.0, 0.02, 0.05, 0.08, 0.1, 0.2):
    gp = -(1-pi)*np.exp(-zz) - pi + zp
    print(f"  pi={pi}: g' sign changes {int((np.diff(np.sign(gp))!=0).sum())}, first root z_h={zz[np.argmax(gp>0)] if (gp>0).any() else float('nan'):.3f}")
def g(z, pi): return (1-pi)*np.exp(-z) - pi*z + z**2*nm.phi(z)/(2*Z)
sides = sorted({k.rsplit("|",1)[0] for k in C.files if k.startswith("s4500_cand|")})
for pi in (0.0, 0.1, 0.3, 1.0):
    for chi in (1.0, 4.4, 56.0):
        tot = 0.0; pos = 0
        for sd in sides:
            tau = C[sd+"|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd+"|sc"]
            spec = tau[tau>0].astype(np.float64); cT = r/NTOK; S = s_p*T/(2*eta); K = chi*2*S/(cT*math.sqrt(nm.NU))
            def F(th):
                w = spec/(spec+th); zeta = K/math.sqrt((spec/(spec+th)**2).sum()); return g(zeta*w, pi).sum()
            dl = cT*sig/(2*chi)*(F(1e-8*dmax[sd]) - F(1e-4*dmax[sd])); tot += dl; pos += dl > 0
        print(f"pi={pi} chi={chi}: sum dL(floor 1e-4 -> 1e-8) {tot:+.3e}, share sides worse {pos/len(sides):.2f}", flush=True)

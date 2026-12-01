import math, sys, numpy as np
sys.path.insert(0, "/tmp/thetaderiv"); sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")
import fam, nm, toy
for c in (30.0, 300.0):
    cfg = toy.config("x", c=c); tau = cfg["n"]; T = cfg["T"]; S = T / 2
    sig = 0.05 * nm.NU; Z = 1.5 * T * sig
    K = 2 * S / (c * math.sqrt(nm.NU))
    thf, zf = fam.theta_fam(tau, K, Z); thb = fam.theta_bnd(tau, K, 1.0)
    # exact momentum loss scan around
    eps = 1 - np.arange(T) / T; x0 = np.sqrt(cfg["s2"]) / cfg["h"]
    def Lm(th):
        y = toy.normalize(1 / (tau + th), tau)
        return nm.loss_mom_exact(eps[:, None] * y[None], cfg["h"], tau, x0).sum()
    grid = thb * np.logspace(-1, 1, 81); L = np.array([Lm(t) for t in grid]); i = L.argmin()
    print(f"c={c}: Z={Z:.2f} θ_bnd={thb:.3e} θ_fam(cont)={thf:.3e} ratio {thf/thb:.2f} ζ*={zf:.3f} cov@θ_fam={fam.cov_cond(thf,tau,K,Z):.1e}; "
          f"exact-mom best/θ_bnd={grid[i]/thb:.2f}; exact excess at θ_fam vs best {(Lm(thf)-L[i])/L[i]:+.2e}")

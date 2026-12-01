import sys, math, numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/theta_derivation"); sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")
import fam, nm
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
NTOK, T = 23456, 9000; Z = 1.5*T*4e-4
sides = sorted({k.rsplit("|",1)[0] for k in C.files if k.startswith("s4500_cand|")})[::3]
e_loc, e_44, e_lam = [], [], []
for sd in sides:
    tau = C[sd+"|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd+"|sc"]
    spec = tau[tau>0].astype(np.float64); cT = r/NTOK; S = s_p*T/(2*eta); K = 2*S/(cT*math.sqrt(nm.NU))
    t1 = fam.theta_fam(spec, K, Z)[0]; t2 = fam.theta_fam(spec, 1.05*K, Z)[0]; t4 = fam.theta_fam(spec, 4.4*K, Z)[0]
    if t1 > 0 and t2 > 0: e_loc.append(math.log(t2/t1)/math.log(1.05))
    if t1 > 0 and t4 > 0: e_44.append(math.log(t4/t1)/math.log(4.4))
    # P3 check: rule run on lam*tau, effective damping on T = theta_hat/lam, vs theta(tau)
    lam = 1.1; th = fam.theta_fam(lam*spec, K, Z)[0]
    if t1 > 0 and th > 0: e_lam.append(math.log(th/lam/t1)/math.log(lam))
q = lambda a: f"{np.median(a):.2f} [{np.quantile(a,.1):.2f}, {np.quantile(a,.9):.2f}] n={len(a)}"
print("e_K local (chi 1->1.05):", q(e_loc)); print("e_K secant (1->4.4, positive both):", q(e_44))
print("effective-theta elasticity to a uniform T-hat scale (rule on lam*tau, /lam):", q(e_lam))

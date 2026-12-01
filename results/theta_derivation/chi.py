import sys, math, numpy as np
sys.path.insert(0, "/tmp/thetaderiv"); sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")
import fam, nm
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True); dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
NTOK, T = 23456, 9000; Z = 1.5 * T * 4e-4; zh = fam.z_head(Z)
st = sys.argv[1]
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith(st + "|")})
R = {k: [] for k in ("dec_r", "dec_fl", "coh_r_pos", "coh_fl_pos", "pred_over", "obs_over", "r4", "fl4")}
for sd in sides:
    tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]; d = int(d)
    spec = tau[tau > 0].astype(np.float64)
    cT = r / NTOK; S = s_p * T / (2 * eta); K = 2 * S / (cT * math.sqrt(nm.NU)); fl = 1e-4 * dmax[sd]
    th1, _ = fam.theta_fam(spec, K, Z)
    if th1 <= 0: continue
    thd, _ = fam.theta_fam(spec, K, Z / 56)          # χ_r = 1, χ_n = 56
    thc, _ = fam.theta_fam(spec, 56 * K, Z)          # χ_r = χ_n = 56
    th4, _ = fam.theta_fam(spec, 4.4 * K, Z)
    R.setdefault("dec0", []).append(thd == 0); R.setdefault("c40", []).append(th4 == 0)
    R["dec_r"].append(thd / th1); R["dec_fl"].append(thd / fl)
    R["r4"].append(th4 / th1); R["fl4"].append(th4 / fl)
    R["pred_over"].append(56 * K / math.sqrt((1 / spec).sum()) >= zh); R["obs_over"].append(thc == 0)
    if thc > 0: R["coh_r_pos"].append(thc / th1); R["coh_fl_pos"].append(thc / fl)
m = lambda k: np.median(R[k]) if R[k] else float("nan")
print("dec θ=0 share", np.mean(R["dec0"]), "χ=4.4 θ=0 share", np.mean(R["c40"])); print(f"{st}: n={len(R['dec_r'])} z_h={zh:.2f} | decorrelated (χ_r=1, Z/56): θ/θ(χ=1) {m('dec_r'):.3f}, /floor {m('dec_fl'):.1f} | "
      f"χ=4.4: θ/θ1 {m('r4'):.3f} /floor {m('fl4'):.1f} | coherent χ=56: θ=0 share {np.mean(R['obs_over']):.2f} (predicted by ζ0≥z_h {np.mean(R['pred_over']):.2f}, agree {np.mean(np.array(R['pred_over'])==np.array(R['obs_over'])):.2f}); "
      f"positive sides θ/θ1 {m('coh_r_pos'):.2e} /floor {m('coh_fl_pos'):.2f}")

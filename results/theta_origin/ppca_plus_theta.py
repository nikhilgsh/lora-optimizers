"""Is polon's off-sketch level = PPCA level + θ? Per side (28, polon s4500, T1 eigenvalues, T units):
  ℓ_polon  = HM(q̃) rescaled to T units (D_T = q̃·τ̄/AM(q), as in analyze.py)
  τ̄_off   = mean of T's eigenvalues outside the top k  (PPCA's off-subspace level in T units)
  θ_impl   = ℓ_polon − τ̄_off   (the damping polon adds on top of PPCA, if positive)
Reported relative to τ̄ = tr T/d and to τ_k (k-th eigenvalue)."""
import numpy as np, torch
d = torch.load("/mnt/ceph/users/nghosh/theta_origin_T/gpu_pass.pt", map_location="cpu", weights_only=False)
R = []
for name, v in d["sides"].items():
    tau = np.sort(np.asarray(v["tau"], dtype=np.float64))[::-1]; k = int(v["k"]); dd = int(v["d"])
    if k >= dd: continue
    qt = np.asarray(v["qt"], dtype=np.float64); q = np.asarray(v["q"], dtype=np.float64); tbar = tau.mean()
    hm = (1 / np.mean(1 / qt)) * tbar / q.mean()
    off = tau[k:].mean(); th = hm - off
    R.append((dd, hm / tbar, off / tbar, th / tbar, th / tau[k - 1], off / hm))
R = np.array(R); qq = lambda a: f"{np.median(a):.3g} [{np.quantile(a,.1):.3g}, {np.quantile(a,.9):.3g}]"
print(f"{len(R)} sides with k < d. Each cell: median [q10, q90]; τ̄ = tr T/d")
print(f"  ℓ_polon / τ̄  (HM(q̃) in T units)          {qq(R[:,1])}")
print(f"  τ̄_off / τ̄    (PPCA level, T units)       {qq(R[:,2])}")
print(f"  τ̄_off / ℓ_polon                          {qq(R[:,5])}")
print(f"  θ_impl / τ̄  = (ℓ_polon − τ̄_off)/τ̄      {qq(R[:,3])}   positive on {np.mean(R[:,3]>0):.0%} of sides")
print(f"  θ_impl / τ_k                             {qq(R[:,4])}")
for dd in sorted(set(R[:,0])):
    m = R[:,0]==dd; print(f"  d={int(dd)}: n={m.sum()}  τ̄_off/ℓ_polon {np.median(R[m,5]):.3g}  θ_impl/τ̄ {np.median(R[m,3]):.3g}")

"""Inputs to the Part A prediction, measured on the real rows before any arm runs: per side, T = E[ZᵀZ] over
14 disjoint B128 steps (Z = mean of 8 B16 batches of batches 0..111, / √r), x = diag T / max diag T, θ = c·mean x.
Reports x_max/θ and x quantiles over θ (FA's amplification), and in D-whitened coordinates (D = diag T, as cand's
rebase whitens by polon's diagonal) the PPCA energy ratio R = Σ_{i≤k} λ_i / Σ_{i>k} λ_i of C = D^-½ T D^-½ (cand's
second-order ℓ bias factor (k/d)(1+R)) and the raw head/bulk split of (T + θI) used for the rotation factor
√(E_h/E_b)."""
import sys, json, torch
torch.set_num_threads(4)
C_, K = 0.1, 256
for side in sys.argv[1:]:
    X = torch.load(f"/mnt/ceph/users/nghosh/estimator_fa_T/rows562_seed21/{side}.pt", map_location="cpu",
                   weights_only=False, mmap=True)["X"]
    r, d = X.shape[1], X.shape[2]
    T = torch.zeros(d, d, dtype=torch.float64)
    for g in range(14):
        Z = X[8 * g:8 * g + 8].double().mean(0) / r ** 0.5
        T += Z.T @ Z / 14
    q = T.diagonal().clone()
    x = q / q.max(); th = C_ * x.mean()
    Dm = q.clamp_min(1e-30)
    Cw = T / Dm.sqrt()[:, None] / Dm.sqrt()[None, :]
    ev = torch.linalg.eigvalsh(Cw).flip(0)
    R = (ev[:K].sum() / ev[K:].sum()).item()
    evr = torch.linalg.eigvalsh(T).flip(0) / q.max()
    # held-out-row energy of Σ⁻¹-weighted step: head = top-k eigvecs of T, Σ = T + θ_raw I
    Eh, Eb = evr[:K].sum().item(), evr[K:].sum().item()
    # rotation factor: a head column i rotated by angle φ toward a uniformly random bulk direction j gives step error²
    # φ² avg_j (λ_i-μ_j)²(λ_i+μ_j)/((λ_i+θ)(μ_j+θ))² (g ~ T); relative to ‖Σ⁻¹g‖² = Σ λ/(λ+θ)²; A_rot = sqrt(ratio).
    lh, mb = evr[:K].clamp_min(0)[:, None], evr[K:].clamp_min(0)[None, :]
    num = ((lh - mb) ** 2 * (lh + mb) / ((lh + th) * (mb + th)) ** 2).mean(1).sum()
    den = (evr.clamp_min(0) / (evr.clamp_min(0) + th) ** 2).sum()
    A_rot = (num / den).sqrt().item()
    print(json.dumps(dict(side=side, d=d, A_rot=A_rot, theta=th.item(), xmax_over_theta=(1 / th).item(),
                          x_over_theta_q50=(x.median() / th).item(), x_over_theta_q99=(x.quantile(0.99) / th).item(),
                          frac_x_gt_10theta=(x > 10 * th).double().mean().item(),
                          R_whitened=R, kd_1pR=K / d * (1 + R), Eh_over_Eb_raw=Eh / Eb,
                          lam_k_over_theta=(evr[K - 1] / th).item(), lam_kp1_over_theta=(evr[K] / th).item())),
          flush=True)

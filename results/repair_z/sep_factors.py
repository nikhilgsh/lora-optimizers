"""Per-direction factor split of sep's z: z_exact = p̃·H_kk (GN diag), z_Fisher = p̃·N_tok·τ_k. p̃ (gain y and S) is
common, so z_exact/z_Fisher = H_kk/(N_tok τ_k) = κ_exact/κ_Fisher. τ_k is not saved; z_Fisher is reconstructed from
the selection grid (64 targets log-spaced over [0.05, 20] per side, sorted ascending; capped at the side max)."""
import numpy as np, glob, math
P = "/mnt/home/nghosh/lora/results/theta_coupling/sep_partial_npz/sep_slice%d.npz"
sl = [np.load(P % q) for q in range(4)]
d0 = sl[0]; K = len(d0["side"])
Hd = np.full(K, np.nan)
for d in sl:
    for c, k in enumerate(d["mine"]):
        Hd[k] = d["cols"][k, c]
side = d0["side"]; names = [str(x) for x in d0["side_names"]]
p = d0["ptil0"]; t = d0["t_sel"]; th0 = d0["th0"]
grid = np.exp(np.linspace(math.log(0.05), math.log(20), 64))
print(f"{'side':32s} {'m':>3s} {'t/θ0':>9s} {'zFisher~':>9s} {'z_exact':>9s} {'ratio':>7s}")
rows = []
for k in np.where(~np.isnan(Hd))[0]:
    q = side[k]; m = k - np.where(side == q)[0][0]
    ze = p[k] * Hd[k]
    rows.append((names[q], m, t[k] / th0[q], grid[m], ze))
for r in sorted(rows):
    print(f"{r[0]:32s} {r[1]:3d} {r[2]:9.3g} {r[3]:9.3g} {r[4]:9.3g} {r[4]/r[3]:7.3f}")

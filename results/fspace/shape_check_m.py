"""Signal reservoir with the coupled curvature: R_j = 1/2 s2net_j / (m_j kappa_j), m_j = 1 + c^4 (Z_l - zeta_j)/zeta_j
(the model's head coupling, log-corr 0.90 with measured head m, real_coupled_calib.log), at polon gains, alpha = 1.
Prediction: refit amplitude beta ~ 1 (was 0.068 with R_j = 1/2 s2net_j / kappa_j). Then the clean-ladder and the
delta = 1e-8 shape check (real +1.03e-3). Also with m_j / 0.68 (model head m is 0.68x measured in median).
# SPLIT: n/a (cached statistics; selects nothing)
"""
import importlib.util, json, numpy as np, torch
spec = importlib.util.spec_from_file_location("co", "/mnt/home/nghosh/lora/results/fspace/coupled_opt.py")
co = importlib.util.module_from_spec(spec); spec.loader.exec_module(co)
raw = co.d["side_stats"]["raw"]
ry = {k: {m: np.asarray(v["y"][m], dtype=np.float64)[: len(v["tau"])] for m in v["y"]} for k, v in raw.items()}
gains = lambda m: torch.tensor(np.concatenate([ry[s["key"]][m] for s in co.sides]), device=co.DEV)
y_pol = gains("polon"); R0 = co.own_reservoir(y_pol)
z, _ = co.zeta_of(y_pol, 1.0)
Zl = torch.zeros(co.L_MODES, dtype=co.f64, device=co.DEV).index_add_(0, co.MODE, z)
mj = 1 + co.C ** 4 * (Zl[co.MODE] - z) / z.clamp_min(1e-300)
print(f"model m_j: median {mj.median():.1f}, q10 {mj.quantile(.1):.1f}, q90 {mj.quantile(.9):.1f}; R-weighted harmonic "
      f"{(R0.sum() / (R0 / mj).sum()).item():.1f}", flush=True)
lad = json.load(open("/mnt/home/nghosh/lora/results/fspace/polon_ladder_clean.json"))
A = np.array([lr for lr, _ in lad]) / 0.12; Lr = np.array([l for _, l in lad]); i1 = int(np.argmin(abs(A - 1)))
for tag, R in [("R/m", R0 / mj), ("R/(m/0.68)", R0 * 0.68 / mj)]:
    N, S = [], []
    for a in A:
        _, n_, s_, _ = co.loss_grad_own(y_pol, float(a), R, beta=1.0, want_grad=False); N.append(n_); S.append(s_)
    N, S = np.array(N), np.array(S); dN, dS, dR = N - N[i1], S - S[i1], Lr - Lr[i1]
    beta = float((dS @ (dR - dN)) / (dS @ dS))
    print(f"[{tag}] fitted beta {beta:.3f}; rms resid fitted {np.sqrt(np.mean((dN + beta*dS - dR)**2)):.4f}, at beta=1 {np.sqrt(np.mean((dN + dS - dR)**2)):.4f}")
    for a, p1, pf, rr in zip(A, dN + dS, dN + beta * dS, dR):
        print(f"   alpha {a:.3f}: model(beta=1) {p1:+.4f}  model(fit) {pf:+.4f}  real {rr:+.4f}")
    for b_ in (1.0, beta):
        L0 = co.loss_grad_own(y_pol, 1.0, R, beta=b_, want_grad=False)[0]
        L8 = co.loss_grad_own(gains("th1e-08"), 1.0, R, beta=b_, want_grad=False)[0]
        print(f"   beta {b_:.3f}: th1e-08 - polon model {L8 - L0:+.5f}  (real +0.00103)", flush=True)
print("SHAPE_M_DONE")

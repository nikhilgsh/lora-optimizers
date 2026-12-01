"""Step-like or displacement-like? From the 40 saved mode coordinates x_k,t (results/flipflop/*_modes.pt, steps
2001..2040) and the random-direction coordinates:
  (1) ACF lags 1..5 (pooled-centred per series);
  (2) R(w) = Var_t(sum of w consecutive x) / (w Var x), w = 1..40 (overlapping windows): fresh white steps -> 1;
      momentum-correlated steps -> grows to the long-run factor then, with restoring, falls as 1/w; a displacement
      series (x already a position) -> falls as 1/w from w = 1;
  (3) the linear EMA-Nesterov recursion at each mode's z (floor_model.py's A, b; beta 0.9; stationary, z < z_c only):
      step ACF and R(w) of the step, and the ACF of the displacement y.
usage: python results/repair_noise/step_vs_disp.py"""
import numpy as np
import torch
from scipy.linalg import solve_discrete_lyapunov

B = 0.9; ZC = 2 * (1 + B) / ((1 - B) * (1 + 2 * B))
b = np.array([-(1 - B ** 2), 1 - B])


def model(z, W=40, L=5):
    A = np.array([[1 - (1 - B ** 2) * z, -B ** 2], [(1 - B) * z, B]])
    if np.max(np.abs(np.linalg.eigvals(A))) >= 1:
        return None
    S = solve_discrete_lyapunov(A, np.outer(b, b)); cv = (A - np.eye(2))[0]
    def cov_step(k):                                  # Cov(D_{t+k}, D_t), D_t = cv s_t + b0 xi_t
        if k == 0:
            return cv @ S @ cv + b[0] ** 2
        Ak1 = np.linalg.matrix_power(A, k - 1)
        return cv @ (A @ Ak1) @ S @ cv + cv @ Ak1 @ b * b[0]
    c0 = cov_step(0)
    acf = [cov_step(k) / c0 for k in range(1, L + 1)]
    R = []
    for w in (1, 2, 5, 10, 20, 40):
        R.append((w * c0 + 2 * sum((w - k) * cov_step(k) for k in range(1, w))) / (w * c0))
    accy = [np.linalg.matrix_power(A, k)[0] @ S[:, 0] / S[0, 0] for k in range(1, L + 1)]
    return acf, R, accy


def acf_of(x, L=5):
    x = x - x.mean(); return [float((x[k:] * x[:-k]).sum() / (x * x).sum()) for k in range(1, L + 1)]


def R_of(x):
    out = []
    for w in (1, 2, 5, 10, 20, 40):
        if w == 40:
            out.append(np.nan); continue
        s = np.convolve(x - x.mean(), np.ones(w), "valid")
        out.append(float(s.var() / (w * x.var())))
    return out


for run in ("lin_cand_lr0.12", "lin_cand_l1_lr0.12"):
    r = torch.load(f"/mnt/home/nghosh/lora/results/flipflop/{run}_modes.pt", weights_only=False)
    X = r["x_direct"].numpy(); Y = r["y_random"].numpy(); z = np.array(r["z"])
    print(f"\n== {run}: R(w) at w = 1,2,5,10,20 | ACF lags 1..5 | model (step) and model displacement ACF lag 1, 5")
    ra = np.mean([acf_of(y) for y in Y], 0); rR = np.nanmean([R_of(y) for y in Y], 0)
    print(f"random(20)     ACF {' '.join(f'{a:+.2f}' for a in ra)} | R {' '.join(f'{a:.2f}' for a in rR[:5])}")
    for k in range(len(z)):
        a = acf_of(X[k]); R = R_of(X[k]); m = model(z[k])
        if m is None:
            ms = "model: z > z_c, no stationary linear solution"
        else:
            ms = (f"model step ACF {' '.join(f'{v:+.2f}' for v in m[0])} R {' '.join(f'{v:.2f}' for v in m[1][:5])} | "
                  f"disp ACF1 {m[2][0]:+.2f} ACF5 {m[2][4]:+.2f}")
            # verdict by lag-1 and lag-5 distance to step vs displacement model
            ds = abs(a[0] - m[0][0]) + abs(a[4] - m[0][4]); dd = abs(a[0] - m[2][0]) + abs(a[4] - m[2][4])
            ms += f" | closer to {'step' if ds < dd else 'disp'} ({ds:.2f} vs {dd:.2f})"
        print(f"k{k + 1:2d} z {z[k]:6.2f} ACF {' '.join(f'{v:+.2f}' for v in a)} | R {' '.join(f'{v:.2f}' for v in R[:5])} | {ms}")
print("\nstationary model for a generic slow mode (z = 0.01):", [np.round(v, 2).tolist() for v in model(0.01)])

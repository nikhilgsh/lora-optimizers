"""Signal amplitude beta of the coupled model from the real polon lr ladder (kl-lowrank-polar-lora, 9000 steps, openmath,
r256, load_runs): L(alpha, beta) = N(alpha) + beta S(alpha), alpha = lr / 0.12, gains = polon's.
beta by least squares on L(alpha) - L(1) against the ladder's per-lr medians; residuals are the out-of-sample shape check.
# SPLIT: n/a (cached statistics; selects nothing)
"""
import importlib.util, math, sys
import numpy as np, torch
spec = importlib.util.spec_from_file_location("co", "/mnt/home/nghosh/lora/results/fspace/coupled_opt.py")
co = importlib.util.module_from_spec(spec); spec.loader.exec_module(co)
torch.set_num_threads(16)
y = torch.tensor(np.concatenate([s["y"]["polon"] for s in co.sides])); rho2 = co.floor_rho2(y)
ladder = {0.01: [0.35771, 0.35799, 0.35835, 0.3589, 0.35894, 0.3595, 0.36143, 0.36199, 0.36202, 0.36288],
          0.03: [0.34961, 0.34972, 0.35186, 0.35562, 0.35564, 0.35612, 0.35787, 0.35822, 0.36272],
          0.055: [0.34551, 0.34573, 0.34651, 0.34835], 0.08: [0.34426], 0.12: [0.34405], 0.19: [0.3468], 0.3: [0.35549]}
A = np.array(sorted(ladder)) / 0.12; Lr = np.array([np.median(ladder[k]) for k in sorted(ladder)])
N, S = [], []
for a in A:
    L, n_, s_, _ = co.loss_grad(y, float(a), rho2, False); N.append(n_); S.append(s_)
    print(f"alpha {a:.3f}: noise {n_:.5f} signal(beta=1) {s_:.5f}", flush=True)
N, S = np.array(N), np.array(S); i1 = int(np.argmin(abs(A - 1)))
dN, dS, dR = N - N[i1], S - S[i1], Lr - Lr[i1]
beta = float((dS @ (dR - dN)) / (dS @ dS))
pred = dN + beta * dS
print(f"beta = {beta:.2f}  (signal reservoir x beta: {beta * 256 * 0.5 * rho2.sum().item():.3f} nats)")
for a, p, rr in zip(A, pred, dR): print(f"  alpha {a:.3f}: model dL {p:+.4f}  real dL {rr:+.4f}")
aa = np.exp(np.linspace(np.log(A[0]), np.log(A[-1]), 40))
print("COUPLED_LR_FIT_DONE")
np.save("/mnt/home/nghosh/lora/results/fspace/coupled_lr_fit.npy", np.array([A, N, S, Lr]))

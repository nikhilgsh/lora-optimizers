"""FD check of loss_grad_own (own-channel signal) at polon gains."""
import importlib.util, numpy as np, torch
spec = importlib.util.spec_from_file_location("co", "/mnt/home/nghosh/lora/results/fspace/coupled_opt.py"); co = importlib.util.module_from_spec(spec); spec.loader.exec_module(co)
torch.set_num_threads(4)
y = torch.tensor(np.concatenate([s["y"]["polon"] for s in co.sides])); R = co.own_reservoir(y)
L, n_, s_, (gy, ga) = co.loss_grad_own(y, 1.0, R); print(f"polon own-variant L {L:.5f} noise {n_:.5f} signal {s_:.5f}", flush=True)
for i in np.random.default_rng(1).choice(len(y), 4, replace=False):
    h = 1e-4 * y[i].item(); yp = y.clone(); yp[i] += h; ym = y.clone(); ym[i] -= h
    fd = (co.loss_grad_own(yp, 1.0, R, want_grad=False)[0] - co.loss_grad_own(ym, 1.0, R, want_grad=False)[0]) / (2 * h)
    print(f"  y[{i}] fd {fd:.4e} analytic {gy[i].item():.4e}", flush=True)
fd = (co.loss_grad_own(y, 1 + 1e-4, R, want_grad=False)[0] - co.loss_grad_own(y, 1 - 1e-4, R, want_grad=False)[0]) / 2e-4
print(f"  alpha fd {fd:.4e} analytic {ga.item():.4e}"); print("OWN_CHECK_DONE")

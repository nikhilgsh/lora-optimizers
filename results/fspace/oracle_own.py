"""Unrestricted per-direction gains (|log y/y_polon| <= log 8) and lr scale alpha minimizing the coupled model's final
loss with own-channel signal (coupled_opt.loss_grad_own, beta from the lr ladder). Projected Adam on phi = log(y/y_polon)
and log alpha; FD check of the gradient first. Device from CO_DEVICE. Saves coupled_oracle_own.pt.
# SPLIT: n/a (cached statistics; selects nothing)
"""
import importlib.util, math, sys, time
import numpy as np, torch
spec = importlib.util.spec_from_file_location("co", "/mnt/home/nghosh/lora/results/fspace/coupled_opt.py")
co = importlib.util.module_from_spec(spec); spec.loader.exec_module(co)
NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 200
y_pol = torch.tensor(np.concatenate([s["y"]["polon"] for s in co.sides]), device=co.DEV); R = co.own_reservoir(y_pol)
t0 = time.time(); L, n_, s_, (gy, ga) = co.loss_grad_own(y_pol, 1.0, R)
if co.DEV.type == "cuda": torch.cuda.synchronize()
print(f"polon L {L:.5f} noise {n_:.5f} signal {s_:.5f} [{time.time()-t0:.1f}s/eval]", flush=True)
for i in np.random.default_rng(1).choice(len(y_pol), 3, replace=False):
    h = 1e-4 * y_pol[i].item(); yp = y_pol.clone(); yp[i] += h; ym = y_pol.clone(); ym[i] -= h
    fd = (co.loss_grad_own(yp, 1.0, R, want_grad=False)[0] - co.loss_grad_own(ym, 1.0, R, want_grad=False)[0]) / (2 * h)
    print(f"  FD y[{i}] fd {fd:.4e} analytic {gy[i].item():.4e}", flush=True)
fd = (co.loss_grad_own(y_pol, 1 + 1e-4, R, want_grad=False)[0] - co.loss_grad_own(y_pol, 1 - 1e-4, R, want_grad=False)[0]) / 2e-4
print(f"  FD alpha fd {fd:.4e} analytic {ga.item():.4e}", flush=True)
phi = torch.zeros_like(y_pol); la = 0.0; BOX = math.log(8)
m1, v1, ma, va, b1, b2, lr = torch.zeros_like(phi), torch.zeros_like(phi), 0.0, 0.0, 0.9, 0.999, 0.05
best = (float("inf"), None, None); t0 = time.time()
for it in range(1, NIT + 1):
    y = y_pol * phi.exp(); al = math.exp(la)
    L, n_, s_, (gy, ga) = co.loss_grad_own(y, al, R)
    gphi = gy * y; gla = ga.item() * al
    if L < best[0]: best = (L, phi.clone(), al)
    m1 = b1 * m1 + (1 - b1) * gphi; v1 = b2 * v1 + (1 - b2) * gphi ** 2
    ma = b1 * ma + (1 - b1) * gla; va = b2 * va + (1 - b2) * gla ** 2
    bc1, bc2 = 1 - b1 ** it, 1 - b2 ** it
    vh = (v1 / bc2).sqrt()
    phi = (phi - lr * (m1 / bc1) / (vh + 1e-8 * vh.max() + 1e-300)).clamp(-BOX, BOX)
    la = la - lr * (ma / bc1) / (math.sqrt(va / bc2) + 1e-300)
    if it % 10 == 0 or it == 1:
        print(f"it {it:4d} L {L:.6f} (noise {n_:.6f} signal {s_:.6f}) alpha {al:.3f} |phi| {phi.abs().mean():.3f} "
              f"at-box {(phi.abs() > BOX - 1e-6).double().mean():.3f} [{time.time()-t0:.0f}s]", flush=True)
torch.save({"phi": best[1].cpu(), "alpha": best[2], "L": best[0], "y_pol": y_pol.cpu(), "tau": co.TAU.cpu(),
            "sid": co.SID.cpu(), "mode": co.MODE.cpu(), "R": R.cpu()}, "/mnt/home/nghosh/lora/results/fspace/coupled_oracle_own.pt")
print(f"best L {best[0]:.6f} alpha {best[2]:.3f}"); print("ORACLE_OWN_DONE")

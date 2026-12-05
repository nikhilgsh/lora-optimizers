"""Unrestricted per-direction gains (box |log y/y_polon| <= log 8) and global lr scale alpha minimizing the coupled
model's final loss (coupled_opt.py); projected Adam in phi = log(y / y_polon) and log alpha. Saves the best gains.
# SPLIT: n/a (cached statistics; selects nothing)
"""
import importlib.util, math, sys, time
import numpy as np, torch
spec = importlib.util.spec_from_file_location("co", "/mnt/home/nghosh/lora/results/fspace/coupled_opt.py")
co = importlib.util.module_from_spec(spec); spec.loader.exec_module(co)
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 16)
y_pol = torch.tensor(np.concatenate([s["y"]["polon"] for s in co.sides])); rho2 = co.floor_rho2(y_pol)
phi = torch.zeros_like(y_pol); la = 0.0; BOX = math.log(8)
m1, v1, ma, va, b1, b2, lr = torch.zeros_like(phi), torch.zeros_like(phi), 0.0, 0.0, 0.9, 0.999, 0.05
best = (float("inf"), None, None); t0 = time.time()
for it in range(1, 151):
    y = y_pol * phi.exp(); al = math.exp(la)
    L, n_, s_, (gy, ga) = co.loss_grad(y, al, rho2)
    gphi = gy * y; gla = ga.item() * al
    if L < best[0]:
        best = (L, phi.clone(), al)
    m1 = b1 * m1 + (1 - b1) * gphi; v1 = b2 * v1 + (1 - b2) * gphi ** 2
    ma = b1 * ma + (1 - b1) * gla; va = b2 * va + (1 - b2) * gla ** 2
    bc1, bc2 = 1 - b1 ** it, 1 - b2 ** it
    phi = (phi - lr * (m1 / bc1) / ((v1 / bc2).sqrt() + 1e-12 * (v1 / bc2).sqrt().max() + 1e-300)).clamp(-BOX, BOX)
    la = la - lr * (ma / bc1) / (math.sqrt(va / bc2) + 1e-300)
    if it % 10 == 0 or it == 1:
        print(f"it {it:4d} L {L:.6f} (noise {n_:.6f} signal {s_:.6f}) alpha {al:.3f} |phi| mean {phi.abs().mean():.3f} "
              f"at-box {(phi.abs() > BOX - 1e-6).double().mean():.3f} [{time.time()-t0:.0f}s]", flush=True)
torch.save({"phi": best[1], "alpha": best[2], "L": best[0], "y_pol": y_pol, "tau": co.TAU, "sid": co.SID, "mode": co.MODE},
           "/mnt/home/nghosh/lora/results/fspace/coupled_oracle.pt")
print(f"best L {best[0]:.6f} alpha {best[2]:.3f}")
print("COUPLED_ORACLE_DONE")

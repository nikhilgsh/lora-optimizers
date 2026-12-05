"""Secular eigensolver vs dense eigh: eigenvalues, reconstruction, and loss_grad_own (L, gradient) at polon and Y_theta=1."""
import importlib.util, os, time, numpy as np, torch
def load(sec):
    os.environ["CO_SECULAR"] = "1" if sec else "0"
    spec = importlib.util.spec_from_file_location(f"co{sec}", "/mnt/home/nghosh/lora/results/fspace/coupled_opt.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
a, b = load(False), load(True)
y = torch.tensor(np.concatenate([s["y"]["polon"] for s in a.sides]), device=a.DEV)
z, _ = a.zeta_of(y, 1.0); Zp, w, pad, G, lam0, V0 = a.blocks(z)
sync = (lambda: torch.cuda.synchronize()) if a.DEV.type == "cuda" else (lambda: None)
t = time.time(); _, _, _, _, lam1, V1 = b.blocks(z); sync(); print(f"secular {time.time()-t:.2f}s", flush=True)
print("lam rel err", ((lam1.sort(1).values - lam0.sort(1).values).abs().max() / lam0.max()).item())
print("reconstruction rel err", ((V1 * lam1[:, None, :]) @ V1.transpose(1, 2) - G.clamp_min(0) * 0 - (V0 * lam0[:, None, :]) @ V0.transpose(1, 2)).abs().max().item() / lam0.max().item())
print("orthogonality err", (V1.transpose(1, 2) @ V1 - torch.eye(V1.shape[1], dtype=V1.dtype, device=V1.device)).abs().max().item())
R = a.own_reservoir(y)
mt = torch.zeros(a.NS, dtype=a.f64, device=a.DEV).index_add_(0, a.SID, a.TAU) / torch.bincount(a.SID).to(a.f64)
for nm, yy in [("polon", y), ("ytheta1", 1 / (a.TAU + mt[a.SID]))]:
    t = time.time(); r0 = a.loss_grad_own(yy, 1.0, R); sync(); t0 = time.time() - t
    t = time.time(); r1 = b.loss_grad_own(yy, 1.0, R); sync(); t1 = time.time() - t
    g0, g1 = r0[3][0], r1[3][0]
    print(f"{nm}: L eigh {r0[0]:.8f} secular {r1[0]:.8f}; grad rel err {((g1-g0).norm()/g0.norm()).item():.2e}; alpha-grad {r0[3][1].item():.6e} {r1[3][1].item():.6e}; time {t0:.1f}s vs {t1:.1f}s", flush=True)
print("SECULAR_CHECK_DONE")

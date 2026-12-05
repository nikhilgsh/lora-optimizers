"""Unrestricted final-loss optimal per-side metric vs damped inverse (T+theta I)^-1 vs inverse vs identity,
each at its tuned lr, on the coherent function-space toy (lora_playground/toy/fspace_metric.py)."""
import math, sys, time
import torch
from lora_playground.toy import fspace_metric as fm
torch.set_num_threads(8)
T_run = int(sys.argv[1]) if len(sys.argv) > 1 else 200
P = fm.make_problem(alpha_sig=3.2, snr_scale=0.2)
Ts = fm.side_T(P)
lrs = [10 ** x for x in torch.linspace(-3, 2, 26).tolist()]
t0 = time.time()
I = fm.normalize([torch.eye(P["d"], dtype=fm.f64) for _ in Ts], Ts)
inv = fm.normalize([torch.linalg.inv(T) for T in Ts], Ts)
print("coherence m (inverse metric) per side:", [round(x, 1) for x in fm.noise_coherence(P, inv)])
r0, J, N = P["r0"], P["J"], P["N"]
for s in range(2):
    w, V = torch.linalg.eigh(J[s].T @ J[s] / N)
    snr = (V.T @ J[s].T @ r0) ** 2 / w
    print(f"side {s} SNR_j (top, mid, bottom of T): {snr[-1]:.2e} {snr[len(snr)//2]:.2e} {snr[0]:.2e}")
res = {}
for name, Ys in [("identity", I), ("inverse", inv)]:
    L, lr, edge = fm.tuned(P, Ys, T_run, lrs); res[name] = (L, lr); print(f"{name:10s} L {L:.6e} lr {lr:.3g} edge {edge}")
best_d = None
for th in [10 ** x for x in torch.linspace(-4, 2, 13).tolist()]:
    Ys = fm.normalize(fm.damped(Ts, th), Ts); L, lr, edge = fm.tuned(P, Ys, T_run, lrs)
    print(f"damped theta {th:8.2e} L {L:.6e} lr {lr:.3g} edge {edge}")
    if best_d is None or L < best_d[0]: best_d = (L, th, lr, Ys)
print(f"best damped theta {best_d[1]:.2e} L {best_d[0]:.6e}   [{time.time()-t0:.0f}s]")
L_or, Y_or, lr_or = fm.oracle(P, Ts, T_run, best_d[2], iters=int(sys.argv[2]) if len(sys.argv) > 2 else 300, init=best_d[3])
L_or2, lr2, _ = fm.tuned(P, Y_or, T_run, lrs)
print(f"oracle L {min(L_or, L_or2):.6e} lr {lr_or:.3g}   [{time.time()-t0:.0f}s]")
L0 = 0.5 * (r0 @ r0).item()
print(f"initial loss {L0:.6e}; drop: identity {L0-res['identity'][0]:.4e} inverse {L0-res['inverse'][0]:.4e} "
      f"damped {L0-best_d[0]:.4e} oracle {L0-min(L_or, L_or2):.4e}")
for s in range(2):
    w, yo = fm.gains(Y_or[s], Ts[s]); _, yd = fm.gains(best_d[3][s], Ts[s]); _, yi = fm.gains(inv[s], Ts[s])
    print(f"side {s}: tau, y_oracle, y_damped, y_inverse (every 3rd direction)")
    for j in range(0, len(w), 3):
        print(f"   {w[j]:.3e}  {yo[j]:.3e}  {yd[j]:.3e}  {yi[j]:.3e}")
torch.save({"Y_or": Y_or, "best_d": best_d[:3], "res": res}, "results/fspace/toy_compare.pt")
print("TOY_COMPARE_DONE")

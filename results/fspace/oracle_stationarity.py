"""Is the toy oracle a stationary point of the per-side Lyapunov form T_s Y_s + Y_s T_s = P_s / lambda_s,
P_s = -dL_T/dY_s (raw Y, lr held)? Reports cosine(P_s, T_s Y_s + Y_s T_s) and the sign of lambda_s per side."""
import torch
from lora_playground.toy import fspace_metric as fm
d = torch.load("results/fspace/toy_compare.pt")
P = fm.make_problem(alpha_sig=3.2, snr_scale=0.2); Ts = fm.side_T(P)
Y = [y.clone().requires_grad_(True) for y in d["Y_or"]]
L = fm.final_loss(P, Y, torch.tensor(d["best_d"][2] * 0 + 0.00314, dtype=fm.f64), 200)
L.backward()
cos, lam = [], []
for y, T in zip(Y, Ts):
    Pm = -0.5 * (y.grad + y.grad.T); A = T @ y.detach() + y.detach() @ T
    c = (Pm * A).sum() / (Pm.norm() * A.norm()); cos.append(c.item()); lam.append(((Pm * A).sum() / (A * A).sum()).item())
print("cos(P_s, T Y + Y T) per side:", [round(c, 3) for c in cos])
print("lambda_s per side:", [f"{l:.2e}" for l in lam])
print("ORACLE_STATIONARITY_DONE")

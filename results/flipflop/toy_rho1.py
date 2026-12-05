"""Predicted lag-1 curve: results/norm_edge/toy_msign.py's matrix toy (polar (msign) EMA-Nesterov step, beta = 0.9, loss
lam/2 X_00^2 on an n x n parameter, pure-noise bulk), extended to report the lag-1 autocorrelation of the sharp
coordinate's STEP, rho1 = corr(dX_t, dX_{t+1}) with dX_t = -lr msign(u_t)_00, against z0/z_c.
z0 = lam lr g0 (g0 = noise-averaged d msign(u)_00 / d u_00, as in toy_msign.py), z_c = 2(1+b)/((1-b)(1+2b)) = 13.57.
Control: a bulk coordinate (1,1) with no curvature, same run (its rho1 is the momentum-filtered noise's).
rms columns are in units of lr; step_ratio = rms(dX_00) / rms(dX_11), the sharp step relative to a bulk entry's.
rho1 per replicate over the second half of the run, mean over R replicates, SE = std / sqrt(R)."""
import os
import torch
torch.manual_seed(0); torch.set_default_dtype(torch.float64); torch.set_num_threads(4)
b = 0.9; zc = 2 * (1 + b) / ((1 - b) * (1 + 2 * b))
n = 48; R = 32; T = 3000


def msign(u):
    U, S, Vh = torch.linalg.svd(u); return U @ Vh


# g0 by finite differences on stationary noise momentum (identical to toy_msign.py)
m = torch.zeros(R, n, n)
for _ in range(200):
    g = torch.randn(R, n, n); m = b * m + (1 - b) * g
u = b * m + (1 - b) * g; h = 1e-5; E = torch.zeros(n, n); E[0, 0] = 1
g0 = ((msign(u + h * E) - msign(u - h * E))[:, 0, 0] / (2 * h)).mean().item()
lr = 1.0


def lag1(x):            # x: (R, T') -> per-replicate lag-1 autocorrelation
    x = x - x.mean(1, keepdim=True)
    return (x[:, 1:] * x[:, :-1]).mean(1) / (x * x).mean(1)


print(f"z_c={zc:.2f} g0={g0:.4f}")
print("z0/zc  rho1_sharp   SE     rho1_bulk   SE     rms_X00  rms_dX00  rms_dX11  step_ratio")
rows = []
RATIOS = [float(x) for x in os.environ.get("FF_RATIOS", "0.3,0.5,0.7,0.9,1.1,1.25,1.5,2").split(",")]
for ratio in RATIOS:
    lam = ratio * zc / (lr * g0)
    X = torch.zeros(R); m = torch.zeros(R, n, n); dx, db, xs = [], [], []
    for t in range(T):
        g = torch.randn(R, n, n); g[:, 0, 0] += lam * X
        m = b * m + (1 - b) * g; u = b * m + (1 - b) * g
        F = msign(u); X = X - lr * F[:, 0, 0]
        if t >= T // 2:
            dx.append(-lr * F[:, 0, 0]); db.append(-lr * F[:, 1, 1]); xs.append(X)
    dx = torch.stack(dx, 1); db = torch.stack(db, 1); xs = torch.stack(xs, 1)
    rs, rb = lag1(dx), lag1(db)
    row = dict(ratio=ratio, rho1=rs.mean().item(), rho1_se=(rs.std() / R ** 0.5).item(), rho1_bulk=rb.mean().item(),
               rho1_bulk_se=(rb.std() / R ** 0.5).item(), rms_X=xs.pow(2).mean().sqrt().item(),
               rms_dx=dx.pow(2).mean().sqrt().item(), rms_db=db.pow(2).mean().sqrt().item())
    row["step_ratio"] = row["rms_dx"] / row["rms_db"]
    rows.append(row)
    print(f"{ratio:5.2f}  {row['rho1']:+.3f}  {row['rho1_se']:.3f}    {row['rho1_bulk']:+.3f}  {row['rho1_bulk_se']:.3f}"
          f"    {row['rms_X']:.3f}    {row['rms_dx']:.4f}    {row['rms_db']:.4f}    {row['step_ratio']:.2f}", flush=True)
import json, os
json.dump({"z_c": zc, "g0": g0, "n": n, "R": R, "T": T, "beta": b, "rows": rows},
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("FF_JSON", "toy_rho1.json")), "w"), indent=1)

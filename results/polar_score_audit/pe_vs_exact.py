"""Optimizer's polar-express msign (fp32, 6 and 8 steps) vs the scorer's exact msign (fp64 Gram eigh) on r x d blocks
with controlled singular spectra: relative Frobenius error and the scalar map applied to the smallest σ."""
import sys, torch
sys.path.insert(0, "/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3")   # audit of the worktree's code
from lora_playground.optim import _polar_express_gram, _polar_express
torch.manual_seed(0)
def exact(y):
    y = y.double(); e, V = torch.linalg.eigh(y @ y.T)
    return ((V * e.clamp_min(e.max() * 1e-14).rsqrt()) @ V.T) @ y
for r, d in ((256, 512), (256, 2048), (256, 8192)):
    for cond in (3, 30, 300, 3000):
        U, _ = torch.linalg.qr(torch.randn(d, r, dtype=torch.float64)); Vr, _ = torch.linalg.qr(torch.randn(r, r, dtype=torch.float64))
        s = torch.logspace(0, -torch.log10(torch.tensor(float(cond))).item(), r, dtype=torch.float64)
        X = (Vr * s) @ U.T
        ex = exact(X)
        out = []
        for ns in (6, 8):
            for f, nm in ((_polar_express_gram, "gram"), (_polar_express, "plain")):
                try:
                    P = f(X.float(), nsteps=ns).double()
                    err = ((P - ex).norm() / ex.norm()).item()
                    smin = (Vr[:, -1] @ P @ U[:, -1]).item()
                    out.append(f"{nm}{ns}: err {err:.1e} σmin→{smin:.3f}")
                except Exception as e:
                    out.append(f"{nm}{ns}: {type(e).__name__}")
        print(f"r={r} d={d} cond={cond}: " + "; ".join(out))

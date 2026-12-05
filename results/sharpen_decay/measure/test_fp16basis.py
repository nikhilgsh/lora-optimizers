"""CPU check of run.lanczos_fp16basis on an operator with a known spectrum (top 22 separated, bulk |N(0,9)|-0.5,
rotated in blocks of 64 coordinates): top-20 Ritz values vs exact, Lanczos vs true residuals of Ritz vectors 1/10/20.
Prints PASS when every top-20 relative error < 1e-4 and the converged pairs' true residual < 2e-3."""
import importlib.util

import numpy as np
import torch

spec = importlib.util.spec_from_file_location("run", "/mnt/home/nghosh/lora/results/sharpen_decay/measure/run.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
from nlalib.lanczos import ritz_top  # noqa: E402
from nlalib.slq import rademacher  # noqa: E402

d = 64 * 4000
g = torch.Generator().manual_seed(0)
top = torch.tensor([300., 200, 180, 150, 120, 110, 100, 90, 85, 80, 70, 65, 60, 55, 52, 50, 47, 45, 42, 40, 38, 36])
lam = torch.cat([top, torch.randn(d - 22, generator=g).abs() * 3 - 0.5]).double()
U, _ = torch.linalg.qr(torch.randn(64, 64, generator=g, dtype=torch.float64))


def prod(q):
    y = (q.double().view(-1, 64) @ U).reshape(-1) * lam
    return (y.view(-1, 64) @ U.T).reshape(-1).float()


lz = r.lanczos_fp16basis(prod, rademacher(d, 0, "cpu", torch.float32), 40, 10, torch.device("cpu"))
th, W, res = ritz_top(lz["alpha"], lz["beta"], 20, lz["beta_last"])
ex = np.sort(lam.numpy())[::-1][:20]
err = np.abs(th - ex) / ex
print("rel err top20", np.array2string(err, precision=2))
print("lanczos rel resid", np.array2string(res / th, precision=2))
Y = torch.cat([y for _, _, y in lz["Q"].combine(W)], 1)
ok = err.max() < 1e-4
for i in (0, 9, 19):
    y = Y[i] / Y[i].norm()
    tr = ((prod(y) - th[i] * y).norm() / th[i]).item()
    print(f"y{i + 1}: true rel resid {tr:.2e} (lanczos {res[i] / th[i]:.2e}), |y| {Y[i].norm().item():.6f}")
    ok &= tr < max(2e-3, 2 * res[i] / th[i])
print("PASS" if ok else "FAIL")

"""Frequent-directions rule: per side, ρ_k/τ̄ for k ∈ {64..1024} ≤ d/2, raw (λ_{k+1}(T_1)/τ̄) and Ψ-whitened
(λ_{k+1}(Ψ^-½ T_1 Ψ^-½), Ψ = diag T_1; equals ρ in θ units / τ̄ since mean Ψ = τ̄). T_1 from the n = 512 capture.
usage: python fd_rho.py <side.pt> <out.json>"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package (results/ dir)
from estimator_fa import f64, t_at_batch  # noqa: E402

z = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
T1, _ = t_at_batch(z["S0"].to(f64), z["m0"].to(f64), z["n"])
d = T1.shape[0]
tb = T1.trace().item() / d
raw = torch.linalg.eigvalsh(T1).flip(0)
s = T1.diagonal().rsqrt()
wh = torch.linalg.eigvalsh(s[:, None] * T1 * s[None, :]).flip(0)
ks = [k for k in (64, 128, 256, 512, 1024) if k <= d // 2]
json.dump({"side": os.path.basename(sys.argv[1])[:-3], "d": d,
           "raw": {k: raw[k].item() / tb for k in ks}, "white": {k: wh[k].item() for k in ks}}, open(sys.argv[2], "w"))
print("FD_OK")

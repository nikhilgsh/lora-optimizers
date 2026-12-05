"""Where does each rank put its merged norm, and how curved are those matrices? (docs/notes/sstar_rank_invariance.md §9.)

Per adapted matrix i: share s_i = ||Delta_i||_F^2 / sum_j ||Delta_j||_F^2 of the averaged adapter, and per-entry curvature
c_i = E||xi_i||^2 / (d_out d_in) (noise energy = Fisher trace up to a rank-free factor, from r<r>_ema1024.json).
A random direction with the adapter's per-matrix norms sees mean curvature sum_i s_i c_i. Its change r16 -> r256 is split
into allocation (shares change, c at r16) and curvature (c changes, shares at r256), which add exactly.
Usage: python scripts/analysis/norm_allocation.py   (CPU)
"""
import json

import torch

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package: reuse its reader
from projected_snr import load_factors  # noqa: E402

O = "results/assumption_tests/llama_S0.036"
E = "/mnt/ceph/users/nghosh/lora_ckpt/e12_frob_ema"
res = {}
for r in (16, 256):
    fac = load_factors(f"{E}/r{r}_S0.036_b0.99.safetensors", "cpu")
    n2 = {n.replace("[default]", ""): ((B.T @ B) * (A @ A.T)).sum().item() for n, (B, A) in fac.items()}
    pm = {x["name"]: x for x in json.load(open(f"{O}/r{r}_ema1024.json"))["per_matrix"]}
    shp = {n: (B.shape[0] * A.shape[1]) for n, (B, A) in fac.items()}
    tot = sum(n2.values())
    res[r] = {n: dict(s=n2[n] / tot, c=pm[n]["Exi2"] / shp[n], noise=pm[n]["Exi2"]) for n in n2}
names = sorted(res[16])
mc = lambda sr, cr: sum(res[sr][n]["s"] * res[cr][n]["c"] for n in names)
a, b, cc = mc(16, 16), mc(256, 16), mc(256, 256)
print(f"mean per-entry curvature seen by the norm: r16 {a:.4g}  r256 {cc:.4g}  ratio {cc / a:.3f}")
print(f"  allocation (shares r16->r256, c of r16): x{b / a:.3f}   curvature (c r16->r256, shares of r256): x{cc / b:.3f}")
by = {}
for n in names:
    t = n.split(".")[-1]
    by.setdefault(t, [0, 0]); by[t][0] += res[16][n]["s"]; by[t][1] += res[256][n]["s"]
print("norm share by module type (r16 -> r256):", "  ".join(f"{t} {v[0]:.3f}->{v[1]:.3f}" for t, v in sorted(by.items())))
x = torch.tensor([res[16][n]["c"] for n in names]).log(); y = torch.tensor([res[256][n]["s"] / res[16][n]["s"] for n in names]).log()
print(f"corr(ln c_i, ln share ratio r256/r16) over {len(names)} matrices: {torch.corrcoef(torch.stack([x, y]))[0, 1].item():+.3f}")
top = sorted(names, key=lambda n: -res[256][n]["s"])[:5]
for n in top:
    print(f"  {n}: share {res[16][n]['s']:.3f} -> {res[256][n]['s']:.3f}  c {res[16][n]['c']:.3g} -> {res[256][n]['c']:.3g}")
json.dump({str(r): v for r, v in res.items()}, open(f"{O}/norm_allocation.json", "w"))
print("NORM_ALLOCATION_OK")

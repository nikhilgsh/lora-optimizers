"""Is the trained factorization already balanced, and what would balancing buy PoLoRA's magnitude rule?

P = Q = I, per LoRA pair, with the run's relative damping (C + delta*lambda_max(C) I):
  u_A = b_min / (||A||_2 + ||B||_2)      A-side per-mode merged step / eta under the current rule
  u_B = a_min / (||A||_2 + ||B||_2)      (b_i, a_i: singular values of B, A; *_min damped)
  balanced (B' = U S^1/2, A' = S^1/2 V^T for BA = U S V^T): u' = sqrt(s_min/s_max + delta) / 2 on both sides
Reported: ||B||/||A||, u_A, u_B, u', and the gain u'/u per side.
"""
import sys, json, re, torch, statistics as st
from safetensors.torch import load_file
ckpt, delta = sys.argv[1], float(sys.argv[2])
sd = load_file(f"{ckpt}/adapter/adapter_model.safetensors")
rows = []
for k in sd:
    if "lora_A" not in k: continue
    A = sd[k].double(); B = sd[k.replace("lora_A", "lora_B")].double()
    a = torch.linalg.svdvals(A); b = torch.linalg.svdvals(B)
    den = a[0] + b[0]
    dmin = lambda s: (s[-1]**2 + delta * s[0]**2).sqrt()
    uA, uB = (dmin(b) / den).item(), (dmin(a) / den).item()
    # s(BA) via the r x r core: BA = Qb Rb Ra^T Qa^T
    Rb = torch.linalg.qr(B).R; Ra = torch.linalg.qr(A.T).R
    s = torch.linalg.svdvals(Rb @ Ra.T)
    ub = 0.5 * (s[-1] / s[0] + delta).sqrt().item()
    rows.append(dict(name=re.sub(r".*layers\.", "", k), ratio=(b[0] / a[0]).item(),
                     uA=uA, uB=uB, ubal=ub, gainA=ub / uA, gainB=ub / uB,
                     condA=(a[0]/a[-1]).item(), condB=(b[0]/b[-1]).item(), condBA=(s[0]/s[-1]).item()))
json.dump(rows, open(sys.argv[3], "w"))
q = lambda key: [round(st.quantiles([r[key] for r in rows], n=10)[i], 4) for i in (0, 4, 8)]
print("pairs", len(rows))
for key in ["ratio", "uA", "uB", "ubal", "gainA", "gainB", "condA", "condB", "condBA"]:
    print(f"{key:7s} p10/p50/p90", q(key))

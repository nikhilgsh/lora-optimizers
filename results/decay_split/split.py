"""Three-term split of the 40-step loss change at decay-phase states (results/step_decomp/three_terms.py's split, plus
the restoring term), for the units in results/decay_split/ and, as a check of the code, the step-250 reference units.

Per unit (M[s, t] = <g(w_s), Delta_t>, a_t = <g(wbar), Delta_t>, L(w_s); K = sym(M[1:] - M[:-1]) ~ Delta_s^T H Delta_t):
  (1) signal first order   T1 = sum_t a_t = 40 <g(wbar), Dbar>
  (2) signal curvature     T2 = (1/2) * 40 Dbar^T H Dbar = (1/2) K.sum()/40   (split-half: (1/2) 40 Dbar_1^T H Dbar_2)
  (3) noise curvature      T3 = (1/2) sum_t xi_t^T H xi_t = (1/2) trace K - T2
  (4) restoring            T4 = sum_t (M[t, t] - a_t) = sum_t <g(w_t) - g(wbar), Delta_t> ~ sum_t <H delta_t, Delta_t>
  T1 + T2 + T3 + T4 = sum_t (M[t,t] + M[t+1,t])/2 (the trapezoid rule), compared with the measured dL = L(w_40) - L(w_0).
eta = lr multiplier at the window start, 1 - s/9000 (hold_frac 0, linear decay).

usage: python results/decay_split/split.py            (merges <unit>_p*.pt into <unit>.pt where needed; writes split.json)
"""
import glob
import json
import os

import numpy as np
import torch

O = "/mnt/home/nghosh/lora/results/decay_split"
REF = "/mnt/home/nghosh/lora/results/step_decomp"


def merge(unit):
    out = f"{O}/{unit}.pt"
    if os.path.exists(out):
        return out
    parts = sorted(glob.glob(f"{O}/{unit}_p*.pt"))
    if not parts:
        return None
    rs = [torch.load(p, weights_only=False) for p in parts]
    m = {k: rs[0][k] for k in ("step", "N", "D_norm")}
    for k in ("kind", "idx", "L", "L_tok", "gnorm", "gD"):
        m[k] = sum((r[k] for r in rs), [])
    if len(m["kind"]) < 42:
        return None
    torch.save(m, out)
    return out


def terms(path):
    r = torch.load(path, weights_only=False)
    key = {(k, i): j for j, (k, i) in enumerate(zip(r["kind"], r["idx"]))}
    M = np.stack([r["gD"][key[("w", s)]].double().numpy() for s in range(41)])
    a = r["gD"][key[("wbar", -1)]].double().numpy()
    L = np.array([r["L"][key[("w", s)]] for s in range(41)])
    K = M[1:41] - M[0:40]; K = 0.5 * (K + K.T)
    n = 40
    sig = K.sum() / n
    sig_sh = n * K[0:20, 20:40].sum() / 400
    T1 = a.sum(); T2 = 0.5 * sig; T3 = 0.5 * (np.trace(K) - sig); T4 = (np.diag(M[:40]) - a).sum()
    dL = L[40] - L[0]
    st = int(r["step"])
    return dict(step=st, eta=1 - st / 9000, dL=dL, T1=T1, T2=T2, T2_sh=0.5 * sig_sh, T3=T3,
                T3_sh=0.5 * (np.trace(K) - sig_sh), T4=T4, sum=T1 + T2 + T3 + T4, sum_minus_dL=T1 + T2 + T3 + T4 - dL,
                L_w0=L[0], L_wbar=r["L"][key[("wbar", -1)]], D_norm_mean=r["D_norm"].mean().item())


res = {}
for u, p in (("cand_250", f"{REF}/iter250.pt"), ("l1_250", f"{REF}/iter250_l1.pt")):
    res[u] = terms(p)
for arm, tag in (("lin_cand_lr0.12", "cand"), ("lin_cand_l1_lr0.12", "l1")):
    for s in (4500, 6000, 7500, 8500):
        p = merge(f"{arm}_{s}")
        if p:
            res[f"{tag}_{s}"] = terms(p)
json.dump(res, open(f"{O}/split.json", "w"), indent=1, default=float)
cols = ("eta", "dL", "T1", "T2", "T2_sh", "T3", "T4", "sum_minus_dL")
print(f"{'unit':10s}" + "".join(f"{c:>13s}" for c in cols))
for u, d in res.items():
    print(f"{u:10s}" + "".join(f"{d[c]:13.3e}" for c in cols))
print("\nl1 - cand T1, and l1/cand ratios of T3 (noise curvature) and T4 (restoring):")
for s in (250, 4500, 6000, 7500, 8500):
    if f"cand_{s}" in res and f"l1_{s}" in res:
        c, l = res[f"cand_{s}"], res[f"l1_{s}"]
        print(f"step {s:5d} eta {c['eta']:.3f}: dT1 {l['T1'] - c['T1']:+.3e}  T3 ratio {l['T3'] / c['T3']:.3f}  "
              f"T4 ratio {l['T4'] / c['T4']:.3f}  dT3 {l['T3'] - c['T3']:+.3e}  ddL {l['dL'] - c['dL']:+.3e}")

"""Level sensitivity of flatness: Var(a)/E[a²] and a_max/E[a] of a = eig(Y^1/2 T̂ Y^1/2), Y = D^-1/2 R D^-1/2,
R = (1/ℓ')(I-UUᵀ) + U K^-1 Uᵀ, ℓ' ∈ {0.5ℓ, ℓ, 2ℓ}; same U, K, D (phi = oiD, cand_m = m) as flatness.py; K_i ≥ ℓ'
not re-enforced (count of K_i < ℓ' reported). usage: python flat_level.py <blocks dir> <out json> [substrings...]"""
import glob, json, os, sys, time
import numpy as np
import torch

DIR, OUTJ = sys.argv[1], sys.argv[2]
SEL = sys.argv[3:]
SC = [0.5, 1.0, 2.0]


def run(path):
    t0 = time.time()
    rec = torch.load(path, weights_only=False, map_location="cpu", mmap=True)
    Z = rec["Z"]
    T, r, d = Z.shape
    U = torch.linalg.qr(rec["U"].double())[0]
    K, l = rec["K"].double(), rec["l"].double()
    That = torch.zeros(d, d, dtype=torch.float64)
    for t in range(T):
        zt = Z[t].double()
        That += zt.T @ zt
    That /= T
    out = dict(name=rec["name"], side=rec["side"], d=d, l=l.item(), K_min=K.min().item(), K_max=K.max().item(),
               n_K_below={str(s): int((K < s * l).sum()) for s in SC}, rules={})
    for nm, key in (("phi", "D"), ("cand_m", "m")):
        Di = rec[key].double().rsqrt()
        M = That * Di[:, None] * Di[None, :]
        out["rules"][nm] = {}
        for s in SC:
            lp = s * l

            def Nis(X):
                XU = X @ U
                return lp.rsqrt() * (X - XU @ U.T) + (XU * K.rsqrt()) @ U.T

            Ht = Nis(Nis(M).T)
            a = torch.linalg.eigvalsh(0.5 * (Ht + Ht.T)).numpy()
            out["rules"][nm][str(s)] = dict(flat=float(a.var() / np.mean(a ** 2)), max_over_mean=float(a.max() / a.mean()),
                                            mean_a=float(a.mean()), max_a=float(a.max()))
    out["sec"] = time.time() - t0
    return out


paths = sorted(glob.glob(os.path.join(DIR, "*.pt")))
if SEL:
    paths = [p for p in paths if any(s in p for s in SEL)]
paths.sort(key=os.path.getsize)
allres = json.load(open(OUTJ)) if os.path.exists(OUTJ) else []
for p in paths:
    o = run(p)
    allres = [x for x in allres if (x["name"], x["side"]) != (o["name"], o["side"])] + [o]
    json.dump(allres, open(OUTJ, "w"), indent=1)
    print(f"== {o['name']} {o['side']} d={o['d']} l={o['l']:.4g} K∈[{o['K_min']:.4g},{o['K_max']:.4g}] "
          f"#K<l'={o['n_K_below']} {o['sec']:.0f}s")
    for nm, R in o["rules"].items():
        print(f"   {nm:7s} " + "  ".join(f"x{s}: flat={v['flat']:.4f} max/mean={v['max_over_mean']:.2f}" for s, v in R.items()), flush=True)
print("DONE", len(allres))

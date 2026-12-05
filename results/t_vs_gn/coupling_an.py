"""Gradient–preconditioner coupling cost per rule, from coupling_dump.sh dumps (own run, lr 0.12, 40 steps after t0).
Per side and step t, from the dumped main-rule state: X_t = I + U (kp − 1) Uᵀ, S_t = diag(Dinv) X_t, Y_t = S_t S_tᵀ
(the linearized step direction is m Y, results/common/states.py). With ḡ the held-out mean gradient at w̄ of the same
continuation (redo shares, two independent batch sets pooled) and m_t the momentum the step consumed:
  π(Y, m)  = ⟨ḡ, m Y⟩ / ‖m Y‖_F                       first-order progress per unit step
  C_k(t)   = π(Y_{t−k}, m_t) − π(Y_t, m_t)            progress lost by using the metric that has seen m_t's batches
             (> 0: coupling costs progress; staleness of Y_{t−k} biases C_k toward < 0, so > 0 is conservative)
  motion_t = ‖Y_t − Y_{t−1}‖_F / ‖Y_t‖_F
Reported per side: mean over t of π(Y_t, m_t), C_k for k = 1, 5, 10, 20 (and C_k / π), motion; SE of C_k from 4 blocks.
usage: python coupling_an.py <rule> <dump dir> <t0> <share dir1,dir2> <out json>"""
import json
import os
import sys

import torch

dev = "cuda" if torch.cuda.is_available() else "cpu"
rule, dd, t0, shares, outp = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(","), sys.argv[5]
KS = (1, 5, 10, 20)
steps = list(range(t0 + 1, t0 + 41))
tags = sorted({f.split("_", 1)[1][:-3] for f in os.listdir(dd) if f.startswith("step")})
res = []
for tag in tags:
    L, mod, s = tag.split(".")
    stem = f"L{L[1:] if L.startswith('L') else L}_{mod}_{s}"
    P = [torch.load(os.path.join(d, stem + ".pt"), weights_only=False, map_location=dev) for d in shares]
    r = P[0]["zsum_emp"].shape[0]
    G = sum(p["zsum_emp"].double() for p in P) * r ** 0.5 / sum(sum(p["n_half"]) for p in P)
    Y, M = {}, {}
    for t in steps:
        f = os.path.join(dd, f"step{t}_{tag}.pt")
        if not os.path.exists(f):
            continue
        rec = torch.load(f, weights_only=False, map_location=dev)
        st = rec["main"]
        U, kp, Di = st["U"].double(), st["kp"].double(), st["Dinv"].double()
        d = U.shape[0]
        X = torch.eye(d, dtype=torch.float64, device=dev) + (U * (kp - 1.0)) @ U.T
        S = Di[:, None] * X
        Y[t] = S @ S.T
        M[t] = rec["m"].double()
    assert G.shape == next(iter(M.values())).shape, (tag, G.shape, next(iter(M.values())).shape)

    def pi(Yx, m):
        W = m @ Yx
        return ((G * W).sum() / W.norm()).item()

    ts = sorted(Y)
    base = {t: pi(Y[t], M[t]) for t in ts}
    out = {"tag": tag, "n_steps": len(ts), "pi": sum(base.values()) / len(base),
           "motion": sum((Y[t] - Y[t - 1]).norm().item() / Y[t].norm().item() for t in ts if t - 1 in Y) / max(1, len(ts) - 1)}
    for k in KS:
        c = [pi(Y[t - k], M[t]) - base[t] for t in ts if t - k in Y]
        if len(c) >= 4:
            ct = torch.tensor(c)
            blocks = torch.stack([b.mean() for b in torch.tensor_split(ct, 4)])
            out[f"C{k}"] = ct.mean().item(); out[f"C{k}_se"] = (blocks.std() / 2).item()
            out[f"C{k}_rel"] = ct.mean().item() / out["pi"] if out["pi"] != 0 else float("nan")
    res.append(out)
    print(f"== {rule} {tag} π {out['pi']:.3e} motion {out['motion']:.4f} " +
          " ".join(f"C{k} {out.get(f'C{k}', float('nan')):+.2e}±{out.get(f'C{k}_se', float('nan')):.1e}" for k in KS), flush=True)
json.dump(res, open(outp, "w"), indent=1)
print("COUPLING_AN_OK", rule, len(res))

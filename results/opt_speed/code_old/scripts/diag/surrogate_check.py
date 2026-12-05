"""Does the small-r surrogate J_w = 1 - cos_T(Q̂^-1, T^-1) rank polon's d-side metric candidates like the measured step
error does, and does the choice of step geometry (Frobenius vs T- vs T^-1-weighted cosine) change the ranking?

Per module side of the step-8000 window (same inputs, damping and candidates as oracle_window.py / score_window):
  J_fro   mean over the window's momenta of 1 - cos(Δ, Δ_ref) (Frobenius; what oracle_window reports)
  J_T     same with <X, Y> = tr(X T Yᵀ)   (loss-curvature norm if T ~ Fisher)
  J_Ti    same with <X, Y> = tr(X T^-1 Yᵀ)
  J_w     lora_playground.metric_oracle.surrogate_jw (closed form, no momenta)
Summary: per side, Spearman rank correlation over the candidates of J_w / J_T / J_Ti against J_fro.

    python scripts/diag/surrogate_check.py --moms m.pt --acc a.pt,b.pt --out <json> [--layer L]
"""
import argparse
import json
import os
import sys
import time

import torch

from lora_playground.metric_oracle import (candidate_forms, dense_step, lowrank_step, surrogate_jt, surrogate_jw,
                                          sym_pow)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import truth  # noqa: E402


def wcos_err(X, Y, W=None):
    """1 - cos per leading index with <X, Y> = tr(X W Yᵀ) (W None: Frobenius)."""
    XW = X if W is None else X @ W
    YW = Y if W is None else Y @ W
    num = (XW * Y).sum((-2, -1))
    return 1 - num / torch.sqrt((XW * X).sum((-2, -1)) * (YW * Y).sum((-2, -1)))


def spearman(a, b):
    ra = torch.tensor(a).argsort().argsort().double()
    rb = torch.tensor(b).argsort().argsort().double()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return ((ra * rb).sum() / (ra.norm() * rb.norm())).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layer", type=int, default=None)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.float64 if dev.type == "cpu" else torch.float32
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    moms, fixed, names = mm["moms"], mm["fixed"], mm["names"]
    pays = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")]
    pay = merge(pays) if len(pays) > 1 else pays[0]
    win = sorted({o for o, _, _ in moms})[1:]
    rows = []
    for i, (L, mod) in sorted(names.items()):
        if a.layer is not None and L != a.layer:
            continue
        for side in "AB":
            f = fixed[(i, side)]
            D, q, U, K = (f[x].to(dev, dt) for x in ("D", "q", "U", "K"))
            A_ = torch.stack([q, torch.ones_like(q)], 1).double()
            ca, cb = torch.linalg.lstsq(A_, D.double().unsqueeze(1)).solution.squeeze(1).tolist()
            T = (ca * truth(pay, i, side, dev)[0].double()
                 + cb * torch.eye(D.numel(), dtype=torch.float64, device=dev)).to(dt)
            Ms = torch.stack([moms[(o, i, side)] for o in win]).to(dev, dt)
            Tis = sym_pow(T, -0.5)
            refs = dense_step(Ms, Tis)
            forms, _, not_pd, _, _ = candidate_forms(T, D, U, K, Ms, refs)
            Ti = torch.linalg.inv(T)
            tr_ti = Ti.diagonal().sum()
            res = {}
            for n, (ds_, U_, K_) in forms.items():
                St = lowrank_step(Ms, ds_, U_, K_)
                res[n] = dict(J_fro=wcos_err(St, refs).mean().item(), J_T=wcos_err(St, refs, T).mean().item(),
                              J_Ti=wcos_err(St, refs, Ti).mean().item(), J_w=surrogate_jw(T, ds_, U_, K_, tr_ti), J_Tw=surrogate_jt(T, ds_, U_, K_))
            names_c = list(res)
            row = dict(layer=L, module=mod, side=side, d=D.numel(), not_pd=not_pd, cand=res,
                       rho={m: spearman([res[n]["J_fro"] for n in names_c], [res[n][m] for n in names_c])
                            for m in ("J_w", "J_T", "J_Ti")},
                       rho_T={m: spearman([res[n]["J_T"] for n in names_c], [res[n][m] for n in names_c])
                              for m in ("J_Tw", "J_w")})
            rows.append(row)
            print(json.dumps(dict(layer=L, module=mod, side=side, d=D.numel(),
                                  rho={k_: round(v, 2) for k_, v in row["rho"].items()},
                                  **{n: (round(r_["J_fro"], 3), round(r_["J_w"], 3)) for n, r_ in res.items()})),
                  flush=True)
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump(dict(moms=a.moms, acc=a.acc, rows=rows), open(a.out, "w"), indent=1)
    print(f"SURROGATE_CHECK_OK rows {len(rows)} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

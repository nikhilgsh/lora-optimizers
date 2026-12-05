"""down_A: joint Gaussian SwiGLU kernel E[w h hᵀ] with the x covariance taken from the stored up_A Nystrom metric.

h = SiLU(W_g x) ⊙ (W_u x) with x ~ N(μ, C). Variants (μ = μ_w = E[w x]/E[w] from the fit-rows gather, 2048 stored
numbers; w = ‖B_dᵀδ‖²):
  jk_w        C = C_w, the w-weighted covariance of x from the gather (2048² stored)          [TABLE J's jk_w]
  jk_xnys     C = s·N_upA, N_upA = the stored up_proj A-side Nystrom metric (already kept by the recipe), s one
              scalar matching tr C_w
  jk_xnys_c   C = s·N_upA − μμᵀ projected to PSD (N_upA read as a second moment), s matching tr(C_w + μμᵀ)
u_<m> = m + rank-256 KL-mass correction fit on T̃_fit (the recipe's Nystrom sketch on top of the base).
Held-out as downA_structure score_mix: gather inside the fit block, scored on the other dside block.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from downA_structure import ACC, C8, kl_fit_choose, load_blocks, pair_index, u_correct  # noqa: E402
from mlp_wide_structure import silu_joint_kernel, truth_block  # noqa: E402
from structure_kl import damp, logdet  # noqa: E402


def main():
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", default=ACC)
    ap.add_argument("--gathers", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    t0 = time.time()
    ps = load_blocks(a.acc)
    meta = ps[0]["meta"]
    delta = meta["delta"]
    L = a.layer
    i = pair_index(meta, L)
    Nys = used_dense(*(x.to(dev).double() for x in ps[0]["used"][f"{i}|A"]))
    Nup = used_dense(*(x.to(dev).double() for x in ps[0]["used"][f"{pair_index(meta, L, 'up_proj')}|A"]))
    span = lambda p: (p["meta"]["data_start"], p["meta"]["data_start"] + p["meta"]["N"] * p["meta"]["rows_per_draw"])
    res = {"layer": L, "folds": [], "stored": {"jk_w": 2048 * 2048 + 2048, "jk_xnys": 2048 + 1, "jk_xnys_c": 2048 + 1}}
    for k in list(res["stored"]):
        res["stored"][f"u_{k}"] = res["stored"][k] + 256 * 8192 + 8192
    for gf in a.gathers.split(","):
        gb = torch.load(gf, weights_only=False, mmap=True)
        s0 = gb["meta"]["data_start"]
        pf = next(j for j, p in enumerate(ps) if span(p)[0] <= s0 < span(p)[1])
        Tf = damp(truth_block(ps[pf], i, "A", dev), delta)
        Ts = damp(truth_block(ps[1 - pf], i, "A", dev), delta)
        ldf, lds = logdet(Tf), logdet(Ts)
        sc = lambda M: kl_best_scale(Ts, M, lds)
        g = lambda k: gb["acc"][f"{L}|{k}"]
        Wg, Wu = gb["extra"][f"{L}|W_gate"].to(dev).double(), gb["extra"][f"{L}|W_up"].to(dev).double()
        sw = sum(g(f"phi|sw{c}") for c in range(C8))
        S2 = sum(g(f"phi|Sxw{c}").to(dev).double() for c in range(C8)) / sw
        mu = sum(g(f"phi|mxw{c}").to(dev).double() for c in range(C8)) / sw
        Cw = S2 - mu[:, None] * mu[None, :]
        Cs = {"jk_w": Cw, "jk_xnys": Nup * (Cw.diagonal().sum() / Nup.diagonal().sum())}
        X = Nup * (S2.diagonal().sum() / Nup.diagonal().sum()) - mu[:, None] * mu[None, :]
        lam, V = torch.linalg.eigh(0.5 * (X + X.T))
        Cs["jk_xnys_c"] = (V * lam.clamp_min(1e-6 * lam.max())) @ V.T
        kl, how = {"nys": sc(Nys)}, {}
        for nm, C in Cs.items():
            Kh = silu_joint_kernel((Wg @ mu).float(), (Wu @ mu).float(), (Wg @ C @ Wg.T).float(),
                                   (Wu @ C @ Wg.T).float(), (Wu @ C @ Wu.T).float()).double()
            Mx, how[nm] = kl_fit_choose(Tf, ldf, Kh, delta)
            kl[nm] = sc(Mx)
            kl[f"u_{nm}"] = sc(u_correct(Tf, Mx))
            print(json.dumps({"L": L, "fold": pf, nm: round(kl[nm], 1), "u": round(kl[f"u_{nm}"], 1), "how": how[nm],
                              "sec": round(time.time() - t0, 1)}), flush=True)
        res["folds"].append(dict(fit=pf, kl=kl, how=how))
        del Tf, Ts
        torch.cuda.empty_cache()
    res["kl"] = {k: sum(f["kl"][k] for f in res["folds"]) / len(res["folds"]) for k in res["folds"][0]["kl"]}
    res["ratio"] = {k: v / res["kl"]["nys"] for k, v in res["kl"].items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "ratio": {k: round(v, 3) for k, v in sorted(res["ratio"].items())}}), flush=True)


if __name__ == "__main__":
    main()

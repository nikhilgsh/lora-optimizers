"""down_A: compressed per-group joint Gaussian kernel mixtures (the deployable forms of score_mix's jk_mix<C>).

Per token group c (phi = gate-pattern k-means, x = x-direction k-means; C = 4 merged or 8), π_c = sw_c / n
(w-mass share), μ_c = E_c[w x]/E_c[w], C_c = E_c[w xxᵀ]/E_c[w] − μ_c μ_cᵀ. M = Σ_c π_c K(μ_c, C'_c) with K the joint
Gaussian SwiGLU kernel E[h hᵀ] (silu_joint_kernel). Variants of C'_c (stored numbers per side):
  full     C'_c = C_c                                           C·(2048² + 2048)
  lr<k>    C'_c = diag + rank-k (KL-sense) of C_c                C·(2048·(k+2))
  shared   C'_c = C_w (global w-weighted covariance)             2048² + C·2048
  xnys     C'_c = s_c N_upA (stored up_A Nystrom metric, one scalar s_c = tr C_c / tr N_upA per group)  C·(2048 + 1)
u_<m> = + rank-256 KL-mass correction fit on T̃_fit (adds 256·8192 + 8192).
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
from structure_kl import damp, logdet, lowrank  # noqa: E402

P_, D_ = 2048, 8192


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
    res = {"layer": L, "folds": [], "stored": {}}
    Ip = torch.eye(P_, dtype=torch.float64, device=dev)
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
        n = g("n")
        kern = lambda mu, C: silu_joint_kernel((Wg @ mu).float(), (Wu @ mu).float(), (Wg @ C @ Wg.T).float(),
                                               (Wu @ C @ Wg.T).float(), (Wu @ C @ Wu.T).float()).double()
        kl, how = {"nys": sc(Nys)}, {}
        swT = sum(g(f"phi|sw{c}") for c in range(C8))
        S2T = sum(g(f"phi|Sxw{c}").to(dev).double() for c in range(C8)) / swT
        muT = sum(g(f"phi|mxw{c}").to(dev).double() for c in range(C8)) / swT
        Cw = S2T - muT[:, None] * muT[None, :]
        for kind in ("phi", "x"):
            mp = gb["extra"][f"{L}|{kind}|map4"].tolist()
            for C in (4, 8):
                grp = {c: [c] for c in range(C8)} if C == 8 else {j: [c for c in range(C8) if mp[c] == j]
                                                                    for j in range(4)}
                grp = {j: v for j, v in grp.items() if sum(g(f"{kind}|sw{c}") for c in v) > 0}
                nG = len(grp)
                Ms = {f"{v}": torch.zeros(D_, D_, dtype=torch.float64, device=dev)
                      for v in ("full", "lr16", "lr64", "shared", "xnys")}
                for j, cs in grp.items():
                    sw = sum(g(f"{kind}|sw{c}") for c in cs)
                    mu = sum(g(f"{kind}|mxw{c}").to(dev).double() for c in cs) / sw
                    Cc = sum(g(f"{kind}|Sxw{c}").to(dev).double() for c in cs) / sw - mu[:, None] * mu[None, :]
                    Cc = 0.5 * (Cc + Cc.T)
                    pi = sw / n
                    Ms["full"] += pi * kern(mu, Cc)
                    for k in (16, 64):
                        Clr = lowrank((Cc + 1e-8 * Cc.diagonal().mean() * Ip).cpu(), k).to(dev)   # CPU eigh: GPU
                        # syevd fails to converge on some of these 2048² covariances
                        Ms[f"lr{k}"] += pi * kern(mu, Clr)
                    Ms["shared"] += pi * kern(mu, Cw)
                    Ms["xnys"] += pi * kern(mu, Nup * (Cc.diagonal().sum() / Nup.diagonal().sum()))
                st = {"full": nG * (P_ * P_ + P_), "lr16": nG * P_ * 18, "lr64": nG * P_ * 66,
                      "shared": P_ * P_ + nG * P_, "xnys": nG * (P_ + 1)}
                for v, X in Ms.items():
                    nm = f"jkm{C}_{kind}_{v}"
                    res["stored"][nm] = st[v]
                    res["stored"][f"u_{nm}"] = st[v] + 256 * D_ + D_
                    Mx, how[nm] = kl_fit_choose(Tf, ldf, X, delta)
                    if Mx is None:
                        kl[nm] = kl[f"u_{nm}"] = float("inf")
                        continue
                    kl[nm] = sc(Mx)
                    try:
                        kl[f"u_{nm}"] = sc(u_correct(Tf, Mx))
                    except torch.linalg.LinAlgError:
                        kl[f"u_{nm}"] = float("inf")
                    print(json.dumps({"L": L, "fold": pf, nm: round(kl[nm], 1), "u": round(kl[f"u_{nm}"], 1),
                                      "how": how[nm], "sec": round(time.time() - t0, 1)}), flush=True)
                del Ms
                torch.cuda.empty_cache()
        res["folds"].append(dict(fit=pf, kl=kl, how=how))
        del Tf, Ts
        torch.cuda.empty_cache()
    keys = set.intersection(*(set(f["kl"]) for f in res["folds"]))
    res["kl"] = {k: sum(f["kl"][k] for f in res["folds"]) / len(res["folds"]) for k in keys}
    res["ratio"] = {k: v / res["kl"]["nys"] for k, v in res["kl"].items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "ratio": {k: round(v, 3) for k, v in sorted(res["ratio"].items())}}), flush=True)


if __name__ == "__main__":
    main()

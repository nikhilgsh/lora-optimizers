"""down_A: diag + low-rank metrics built from per-token-group Gaussian SwiGLU moments (closed-form M^-1/2).

Per group c (phi = gate-pattern k-means, x = x-direction k-means; C = 4 merged or 8): π_c = sw_c / n,
x ~ N(μ_c, C_c) (w-weighted moments), K_c = E[h hᵀ] under that Gaussian (silu_joint_kernel), m_c = E[h] (1-D
Gauss-Hermite: g_i = a_i + s_i z, E[u_i | z] = μu_i + α_i z), D = diag(Σ_c π_c K_c).
  mean_<kind><C>   M = D + Σ_c π_c m_c m_cᵀ                                  (form a: full diag + rank C)
  meanr_<kind><C>  M = diag(D − Σ_c π_c m_c²) + Σ_c π_c m_c m_cᵀ             (form b: per-group diag_c = diag(K_c − m_c m_cᵀ))
  eig<k>_<kind><C> M = diag remainder + Σ_c π_c V_c,k Λ_c,k V_c,kᵀ (top-k eigenpairs of each K_c; rank C·k)
  mean16           form b over the union of the 8 phi and 8 x groups (π halved; rank 16)
Every model also as a base under the rank-256 KL-mass correction fit on T̃_fit (u_ prefix). Total low-rank
dimension of u_<m> = rank(m) + 256 in the base's diag-whitened frame; still diag + low rank, closed-form inverse root.
Stored numbers: diag d + rank·(d + 1) (+ 256·d for u_).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from downA_structure import ACC, C8, kl_fit_choose, load_blocks, pair_index, u_correct  # noqa: E402
from mlp_wide_structure import silu_joint_kernel, truth_block  # noqa: E402
from structure_kl import damp, logdet  # noqa: E402

D_ = 8192


def gauss_mean_h(mu_g, mu_u, var_g, cov_ug, n=48):
    """E[SiLU(g_i) u_i] per channel for (g_i, u_i) bivariate Gaussian."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    x = torch.tensor(x, dtype=mu_g.dtype, device=mu_g.device)
    w = torch.tensor(w / w.sum(), dtype=mu_g.dtype, device=mu_g.device)
    s = var_g.clamp_min(1e-30).sqrt()
    g = mu_g[:, None] + s[:, None] * x[None, :]
    u = mu_u[:, None] + (cov_ug / s)[:, None] * x[None, :]
    return ((g * torch.sigmoid(g)) * u * w[None, :]).sum(1)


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
    span = lambda p: (p["meta"]["data_start"], p["meta"]["data_start"] + p["meta"]["N"] * p["meta"]["rows_per_draw"])
    res = {"layer": L, "folds": [], "stored": {}, "rank": {}, "checks": []}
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
        kl, how = {"nys": sc(Nys)}, {}
        P = {}
        parts = {}                                       # (kind, C) -> list of (π, m, diagK, (lam, V) top-64)
        for kind in ("phi", "x"):
            mp = gb["extra"][f"{L}|{kind}|map4"].tolist()
            for C in (4, 8):
                grp = {c: [c] for c in range(C8)} if C == 8 else {j: [c for c in range(C8) if mp[c] == j]
                                                                    for j in range(4)}
                lst = []
                for j, cs in grp.items():
                    sw = sum(g(f"{kind}|sw{c}") for c in cs)
                    if sw <= 0:
                        continue
                    mu = sum(g(f"{kind}|mxw{c}").to(dev).double() for c in cs) / sw
                    Cc = sum(g(f"{kind}|Sxw{c}").to(dev).double() for c in cs) / sw - mu[:, None] * mu[None, :]
                    Cc = 0.5 * (Cc + Cc.T)
                    mg, mu_u = Wg @ mu, Wu @ mu
                    Sgg, Sug, Suu = Wg @ Cc @ Wg.T, Wu @ Cc @ Wg.T, Wu @ Cc @ Wu.T
                    K = silu_joint_kernel(mg.float(), mu_u.float(), Sgg.float(), Sug.float(), Suu.float()).double()
                    m = gauss_mean_h(mg, mu_u, Sgg.diagonal(), Sug.diagonal())
                    lam, V = torch.linalg.eigh(K)
                    lst.append((sw / n, m, K.diagonal().clone(), lam[-64:].flip(0), V[:, -64:].flip(1)))
                    if C == 8 and len(res["checks"]) < 4:
                        # m mᵀ ≤ K (Cauchy-Schwarz): K − m mᵀ must be PSD; report its min eigenvalue / λ_max(K)
                        e = torch.linalg.eigvalsh(K - m[:, None] * m[None, :])
                        res["checks"].append(dict(L=L, kind=kind, c=j, min_eig_rel=(e.min() / lam[-1]).item(),
                                                  mean_frac_of_diag=(m.square().sum() / K.diagonal().sum()).item()))
                    del K, Sgg, Sug, Suu
                parts[(kind, C)] = lst
        torch.cuda.empty_cache()

        def lowrank_model(terms, diag_total, remainder):
            U = torch.cat([t for t in terms], 1)
            low = U @ U.T
            dg = (diag_total - (U.square().sum(1) if remainder else 0)).clamp_min(1e-6 * diag_total.mean())
            return low + torch.diag(dg), U.shape[1]

        for (kind, C), lst in parts.items():
            Dt = sum(pi * dk for pi, _, dk, _, _ in lst)
            means = [(pi ** 0.5) * m[:, None] for pi, m, _, _, _ in lst]
            for tag, rem in (("mean", False), ("meanr", True)):
                P[f"{tag}_{kind}{C}"] = lowrank_model(means, Dt, rem)
            for k in (4, 16, 64):
                if C * k > 512:
                    continue
                eig = [(pi ** 0.5) * V[:, :k] * lam[:k].clamp_min(0).sqrt() for pi, _, _, lam, V in lst]
                P[f"eig{k}_{kind}{C}"] = lowrank_model(eig, Dt, True)
        u8 = parts[("phi", 8)] + parts[("x", 8)]
        Dt = sum(0.5 * pi * dk for pi, _, dk, _, _ in u8)
        P["meanr16"] = lowrank_model([((0.5 * pi) ** 0.5) * m[:, None] for pi, m, _, _, _ in u8], Dt, True)
        for nm, (X, R) in P.items():
            res["rank"][nm] = R
            res["rank"][f"u_{nm}"] = R + 256
            res["stored"][nm] = D_ + R * (D_ + 1)
            res["stored"][f"u_{nm}"] = D_ + R * (D_ + 1) + 256 * D_
            Mx, how[nm] = kl_fit_choose(Tf, ldf, X, delta)
            if Mx is None:
                kl[nm] = kl[f"u_{nm}"] = float("inf")
                continue
            kl[nm] = sc(Mx)
            try:
                kl[f"u_{nm}"] = sc(u_correct(Tf, Mx))
            except torch.linalg.LinAlgError:
                kl[f"u_{nm}"] = float("inf")
            print(json.dumps({"L": L, "fold": pf, nm: round(kl[nm], 1), "u": round(kl[f"u_{nm}"], 1), "rank": R,
                              "how": how[nm], "sec": round(time.time() - t0, 1)}), flush=True)
        res["folds"].append(dict(fit=pf, kl=kl, how=how))
        del Tf, Ts, P, parts
        torch.cuda.empty_cache()
    keys = set.intersection(*(set(f["kl"]) for f in res["folds"]))
    res["kl"] = {k: sum(f["kl"][k] for f in res["folds"]) / len(res["folds"]) for k in keys}
    res["ratio"] = {k: v / res["kl"]["nys"] for k, v in res["kl"].items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "checks": res["checks"],
                      "ratio": {k: round(v, 3) for k, v in sorted(res["ratio"].items())}}), flush=True)


if __name__ == "__main__":
    main()

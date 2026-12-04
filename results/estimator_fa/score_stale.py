"""Stale-metric gate: arms built from step-281 data (stale), stale basis with live step-562 eigenvalues (live), and
from step-562 data (fresh), all scored against step 562.

Per pair (both sides). T_s = B128 second moment at step 281 pooled over both capture halves; T_1, T_2 = step-562 halves
(n = 512 each). τ̄ = tr/d of the matrix the arm is built from. Families, c ∈ CS:
  stale  dense_c P = V_s (Λ_s + c τ̄_s)^-1 V_sᵀ, pow½ (c = 0.45) with power ½, polon = stored state at 281
  live   V_s kept, Λ_live = diag(V_sᵀ T_1 V_s) (Rayleigh quotients of T_1 in the stale basis; τ̄_1 = mean Λ_live);
         polon_live: stored U, Dw at 281, K_live = α diag(Uᵀ Dw^-½ T_1 Dw^-½ U) (optim.py live-spectrum EMA target:
         K ← EMA diag(Uᵀ Zwᵀ Zw U), Zw = Z Dw^-½ with the refresh-time Dw), tail D from the step-562 q;
         α = median over directions of K_562 / diag(U_562ᵀ Dw_562^-½ T_1 Dw_562^-½ U_562) on the 562 stored state (maps
         T_1 units to the optimizer's sketch units)
  fresh  dense/pow½ from T_1; polon = stored state at 562
Metric scores (estimator_fa.Scorer): KLf, KLr, s against Σ = T_2 + 0.1125 τ̄_2 I. Dense argmins of KLf, KLr over
c ∈ logspace(−3, 1.5, 91) (parabola-refined in log c) for each family.
Post-msign (score_msign map; 562 factors B, A; seed-21 step-562 rows, B128 = 8-batch averages): dist_fresh =
1 − cos(ΔW_arm, ΔW of fresh dense_0.1125); dist_stale = same with target stale dense_0.1125. Median over batches.
usage: python score_stale.py <pair name> <tdir_281> <tdir_562_n512> <rows_562> <out.json>
"""
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package (results/ dir)
from estimator_fa import QB, Scorer, f64, t_at_batch  # noqa: E402
from score_msign import msign  # noqa: E402

CS = (0.03, 0.1125, 0.45, 1.8)
FAMS = ("stale", "live", "fresh")
CGRID = np.logspace(-3, 1.5, 91)


def refine(cs, v):
    i = int(np.argmin(v))
    if 0 < i < len(cs) - 1:
        xs = np.log(cs[i - 1:i + 2])
        a, b, _ = np.polyfit(xs, v[i - 1:i + 2], 2)
        if a > 0:
            return float(np.exp(np.clip(-b / (2 * a), xs[0], xs[-1])))
    return float(cs[i])


def polon_parts(st, s, d):
    qq, sc = st[f"lrUq_{s}"], st[f"lrUs_{s}"]
    k = qq.shape[-1]
    U = (qq.reshape(-1, QB, k).float() * sc.float()[:, None, :]).reshape(-1, k)[:d].to(f64)
    return U, st[f"lrK_{s}"].to(f64), st["Q" if s == "A" else "P"].to(f64), st[f"lrDw_{s}"].to(f64)


def polon_P(U, K, q, delta):
    """P = S Sᵀ, S = D^-½ (I + U(K^-½ − 1)Uᵀ), D^-½ = ((q + δ q_max)/q_max)^-½ (estimator_fa.polon_stored_C)."""
    d = U.shape[0]
    dm12 = ((q + delta * q.amax()) / q.amax()).rsqrt()
    S = dm12[:, None] * (torch.eye(d, dtype=f64) + (U * (K.clamp_min(1e-12).rsqrt() - 1.0)) @ U.T)
    return S @ S.T


def main(name, t281, t562, rows, out_path):
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    st = {}
    for tag, td in (("281", t281), ("562", t562)):
        Z = torch.load(os.path.join(td, "polon_state.pt"), map_location="cpu", weights_only=False)
        pair = [i for i, nm in Z["names"].items() if nm == name][0]
        st[tag] = (Z["pair_state"][pair], Z["delta"])
    F = torch.load(os.path.join(rows, "factors.pt"), map_location="cpu", weights_only=False)[name]
    Bf, Af = F["B"].to(f64), F["A"].to(f64)
    out = {"pair": name, "sides": {}}
    roots, X = {}, {}
    for s in "AB":
        z = torch.load(os.path.join(t281, f"{name}_{s}.pt"), map_location="cpu", weights_only=False)
        Ts, _ = t_at_batch(z["S0"].to(f64) + z["S1"].to(f64), z["m0"].to(f64) + z["m1"].to(f64), 2 * z["n"])
        y = torch.load(os.path.join(t562, f"{name}_{s}.pt"), map_location="cpu", weights_only=False)
        T1, _ = t_at_batch(y["S0"].to(f64), y["m0"].to(f64), y["n"])
        T2, _ = t_at_batch(y["S1"].to(f64), y["m1"].to(f64), y["n"])
        d = Ts.shape[0]
        I = torch.eye(d, dtype=f64)
        tb2 = T2.trace().item() / d
        Sc = Scorer(T2 + 0.1125 * tb2 * I)
        lam_s, V_s = torch.linalg.eigh(Ts)
        lam_s = lam_s.clamp_min(0)
        lam_l = ((V_s.T @ T1) * V_s.T).sum(1).clamp_min(0)            # diag(V_sᵀ T_1 V_s)
        lam_f, V_f = torch.linalg.eigh(T1)
        lam_f = lam_f.clamp_min(0)
        spec = {"stale": (V_s, lam_s), "live": (V_s, lam_l), "fresh": (V_f, lam_f)}
        U8, K8, q8, Dw8 = polon_parts(st["281"][0], s, d)
        U5, K5, q5, Dw5 = polon_parts(st["562"][0], s, d)
        rq = lambda U, Dw: ((U.T * Dw.rsqrt()[None, :]) @ T1 * (U.T * Dw.rsqrt()[None, :])).sum(1)
        ratio = K5 / rq(U5, Dw5)
        alpha = ratio.median().item()
        K_live = alpha * rq(U8, Dw8)
        Pm, Sm = {}, {}
        for fam, (V, lam) in spec.items():
            tb = lam.sum().item() / d
            for c in CS:
                Pm[f"{fam}:dense_{c}"] = (V / (lam + c * tb)) @ V.T
                Sm[f"{fam}:dense_{c}"] = (V * (lam + c * tb).rsqrt()) @ V.T
            Pm[f"{fam}:pow½_0.45"] = (V * (lam + 0.45 * tb).rsqrt()) @ V.T
            Sm[f"{fam}:pow½_0.45"] = (V * (lam + 0.45 * tb).pow(-0.25)) @ V.T
        Pm["stale:polon"] = polon_P(U8, K8, q8, st["281"][1])
        Pm["live:polon"] = polon_P(U8, K_live, q5, st["562"][1])
        Pm["fresh:polon"] = polon_P(U5, K5, q5, st["562"][1])
        for f in FAMS:
            Sm[f"{f}:polon"] = torch.linalg.cholesky(0.5 * (Pm[f"{f}:polon"] + Pm[f"{f}:polon"].T))
        sc = {a: Sc.from_P(P) for a, P in Pm.items()}
        am = {}
        for fam, (V, lam) in spec.items():
            tb = lam.sum().item() / d
            v = [Sc.from_P((V / (lam + c * tb)) @ V.T, eig=False) for c in CGRID]
            am[fam] = {key: refine(CGRID, np.array([r[key] for r in v])) for key in ("KLf", "KLr")}
        out["sides"][s] = {"d": d, "scores": sc, "argmin": am, "alpha": alpha,
                           "alpha_iqr": [ratio.quantile(0.25).item(), ratio.quantile(0.75).item()],
                           "K_live_over_K281_median": (K_live / K8).median().item()}
        roots[s] = Sm
        Xs = torch.load(os.path.join(rows, f"{name}_{s}.pt"), map_location="cpu", weights_only=False)["X"]
        nb = Xs.shape[0] // 8
        X[s] = Xs[:nb * 8].to(f64).reshape(nb, 8, *Xs.shape[1:]).mean(1)
        print(f"{name} {s} metric scores done, alpha {alpha:.3g}", flush=True)

    arms = list(roots["A"])
    cos = lambda a, b: ((a * b).sum() / (a.norm() * b.norm())).item()
    res = {a: {"dist_fresh": [], "dist_stale": []} for a in arms}
    for j in range(X["A"].shape[0]):
        dW = {}
        for a in arms:
            Wh = {}
            for s in "AB":
                W = msign(X[s][j] @ roots[s][a]) @ roots[s][a].T
                Wh[s] = W / W.norm()
            dW[a] = Bf @ Wh["A"] + Wh["B"].T @ Af
        for a in arms:
            res[a]["dist_fresh"].append(1 - cos(dW[a], dW["fresh:dense_0.1125"]))
            res[a]["dist_stale"].append(1 - cos(dW[a], dW["stale:dense_0.1125"]))
    out["msign_median"] = {a: {k: float(np.median(v)) for k, v in res[a].items()} for a in arms}
    json.dump(out, open(out_path, "w"), indent=1)
    print("STALE_OK", name)


if __name__ == "__main__":
    main(*sys.argv[1:6])

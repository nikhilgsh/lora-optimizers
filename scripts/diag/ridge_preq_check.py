"""Offline checks of the prequential ridge selector (lowrank_floor_ref="prequential") on dense held-out moments.

Input: scripts/diag/ridge_preq_gather.py's file (per side H_0, H_1 = Σ XᵀX over even / odd steps of the resumed frozen
stream, and the stored metric's D, U, K). Family: M_c = M0 + c I, M0 = D0^1/2 X^-2 D0^1/2 (the realized stored metric
with no floor, D0 = D - δ_stored, X = I + U(K^-1/2 - 1)Uᵀ through metric_vs_truth.applied_form), c > 0 absolute.
Score (Gaussian -2 log-lik per row at the best scale, the selector's J):
  J(c) = log det M_c + d log(tr(M_c⁻¹ H) / d)
Exact (dense eigh of M0, fp64; offline only): T(c) = tr(M_c⁻¹ H) = Σ_i a_i / (μ_i + c), a_i = v_iᵀ H v_i.
Selector (what the optimizer can afford): from the moments of the window at the current c0 only,
  s_j = tr(M_c0^-(j+1) H),  j = 0..2m   (m + 1 applications of M_c0⁻¹ to the samples)
the Gauss-Radau rule of σ = Σ a_i y_i δ(y_i), y = 1/(μ + c0) ∈ (0, 1/c0], with its fixed node at y = 0 (for c > c0) or
y = 1/c0 (c < c0) is an UPPER bound U(c) ≥ T(c), exact at c0 (Golub & Meurant 2010, Thm 6.4: the sign of the
remainder is that of f^(2m+1) times ∫(y - a)π² dσ, f(y) = y⁰/(1 + (c - c0) y)). Minimizing
  J_U(c) = log det M_c + d log(U(c)/d)
is a majorize-minimize step on J: J(c_new) ≤ J_U(c_new) ≤ J_U(c0) = J(c0). Iterated across windows its fixed points are
stationary points of J.
Reports per side: exact c* (and in relL units c*/λ_max to compare with delta_lik_preq_*.json), MM trajectories from a
start c for m = 1, 2 (each MM step on the pooled H, and alternating halves = consecutive windows), and the online
accumulators' agreement with the dense moments when present.
Usage:
  python scripts/diag/ridge_preq_check.py --gather /mnt/ceph/users/$USER/ridge_preq/H_1125.pt \
      --ref results/damping_rescore/delta_lik_preq_1125.json --out results/damping_rescore/ridge_preq_check_1125.json
"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from metric_vs_truth import applied_form, used_dense  # noqa: E402

LN10 = math.log(10.0)
CNUM = 4.0 * 1.1920928955078125e-07          # the optimizer's numerics floor (PQ_NUM_ULPS eps32, D0 units)


def gauss_from_moments(t):
    """m-point Gauss rule (nodes, weights) of a positive measure from its moments t_0..t_{2m-1} (fp64): nodes are the
    generalized eigenvalues of the shifted / plain Hankel pair (H1, H0), weights solve the Vandermonde system
    Σ w z^j = t_j, j < m. Drops to fewer nodes if H0 is numerically singular."""
    m = len(t) // 2
    while m >= 1:
        H0 = torch.tensor([[t[i + j] for j in range(m)] for i in range(m)], dtype=torch.float64)
        H1 = torch.tensor([[t[i + j + 1] for j in range(m)] for i in range(m)], dtype=torch.float64)
        try:
            L = torch.linalg.cholesky(H0)
        except Exception:
            m -= 1
            continue
        Li = torch.linalg.inv(L)
        z = torch.linalg.eigvalsh(Li @ H1 @ Li.T)
        Vd = torch.stack([z ** j for j in range(m)])
        w = torch.linalg.solve(Vd, torch.tensor(t[:m], dtype=torch.float64))
        if (w <= 0).any() or (z <= 0).any():
            m -= 1
            continue
        return z, w
    return torch.zeros(0, dtype=torch.float64), torch.zeros(0, dtype=torch.float64)


def radau_upper(s, b):
    """Upper-bound closures U_hi(Δ) (Δ = c - c0 > 0, fixed node y = 0) and U_lo(Δ) (Δ < 0, fixed node y = b) of
    T = ∫ dσ(y) / (1 + Δ y) from σ's moments s_0..s_2m on [0, b]."""
    m = (len(s) - 1) // 2
    out = {}
    for a in (0.0, b):
        # τ = (y - a) dσ for a = 0, (b - y) dσ for a = b (both positive measures)
        t = [s[j + 1] for j in range(2 * m)] if a == 0.0 else [b * s[j] - s[j + 1] for j in range(2 * m)]
        z, w = gauss_from_moments(t)
        if a == 0.0:
            om = w / z
        else:
            om = w / (b - z)
        oa = s[0] - om.sum().item()
        out[a] = (z, om, max(oa, 0.0))

    def U(delta):
        z, om, oa = out[0.0] if delta >= 0 else out[b]
        a = 0.0 if delta >= 0 else b
        return oa / (1.0 + delta * a) + (om / (1.0 + delta * z)).sum().item()
    return U


def minimize_log(f, lo, hi, n_scan=200, iters=60):
    """argmin of f(log c) on [lo, hi] (natural-log bounds): a scan then golden-section refinement (offline only)."""
    xs = torch.linspace(lo, hi, n_scan).tolist()
    fs = [f(x) for x in xs]
    k = min(range(n_scan), key=fs.__getitem__)
    a, b = xs[max(k - 1, 0)], xs[min(k + 1, n_scan - 1)]
    g = (math.sqrt(5) - 1) / 2
    for _ in range(iters):
        c1, c2 = b - g * (b - a), a + g * (b - a)
        if f(c1) < f(c2):
            b = c2
        else:
            a = c1
    x = 0.5 * (a + b)
    return x, f(x)


def side_check(D, U, K, delta, Hs, starts, n_mm):
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    D0 = (D.double() - delta).clamp_min(0).to(dev)
    d = D0.shape[0]
    if U is not None:
        Up, Kp = applied_form(U.to(dev), K.to(dev))
        M0 = used_dense(D0, Up, Kp)
    else:
        M0 = torch.diag(D0)
    mu, V = torch.linalg.eigh(0.5 * (M0 + M0.T))
    del M0
    mu = mu.clamp_min(0)
    lmax = mu[-1].item()
    A = [((H.to(dev).double() @ V) * V).sum(0).clamp_min(0) for H in Hs]
    del V
    A.append(A[0] + A[1])

    def ld(c):
        return torch.log(mu + c).sum().item()

    def J(a, x):
        c = math.exp(x)
        return ld(c) + d * math.log((a / (mu + c)).sum().item() / d)

    lo, hi = math.log(lmax * 1e-12), math.log(lmax * 1e3)
    res = dict(d=d, lmax=lmax, mu_min=mu[0].item(), trM0_over_d=mu.mean().item())
    for name, a in (("pooled", A[2]), ("h0", A[0]), ("h1", A[1])):
        x, Jx = minimize_log(lambda x: J(a, x), lo, hi)
        res[f"cstar_{name}"] = math.exp(x)
        res[f"J_{name}"] = Jx
    res["J_pooled_at"] = {f"{c:.1e}": J(A[2], math.log(c)) for c in (CNUM, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)}
    res["dstar_relL_pooled"] = res["cstar_pooled"] / lmax
    # MM trajectories
    for m in (1, 2):
        for start_name, c_start in starts.items():
            for mode in ("pooled", "alt"):
                c0, traj = c_start, [c_start]
                for it in range(n_mm):
                    a = A[2] if mode == "pooled" else A[it % 2]
                    y = 1.0 / (mu + c0)
                    s = [(a * y.pow(j + 1)).sum().item() for j in range(2 * m + 1)]
                    b = 1.0 / c0
                    # normalize y by b for conditioning: moments of ŷ = y / b, then rescale Δ
                    sn = [s[j] / b ** j for j in range(2 * m + 1)]
                    Ub = radau_upper(sn, 1.0)

                    def JU(x):
                        c = math.exp(x)
                        return ld(c) + d * math.log(max(Ub((c - c0) * b), 1e-300) / d)
                    x, _ = minimize_log(JU, lo, hi)
                    c0 = math.exp(x)
                    traj.append(c0)
                res[f"mm_m{m}_{start_name}_{mode}"] = traj
    # The deployed rule (LowRankCurvatureWhitenLoRA._pq_select): exact Newton in x = log c from the window's
    # moments at c0 (T, T', T'' : a1, a2, a3, 2 applications per step) and the closed-form log det derivatives,
    # one step per window, clipped to ±1 decade; J_xx <= 0 -> a 1-decade step downhill.
    for start_name, c_start in starts.items():
        for mode in ("pooled", "alt"):
            c0, traj, nonconvex = c_start, [c_start], 0
            for it in range(n_mm):
                a = A[2] if mode == "pooled" else A[it % 2]
                y = 1.0 / (mu + c0)
                T, T1, T2 = (a * y).sum().item(), -(a * y * y).sum().item(), 2 * (a * y ** 3).sum().item()
                l1, l2 = y.sum().item(), -(y * y).sum().item()
                g = l1 + d * T1 / T
                gp = l2 + d * (T2 / T - (T1 / T) ** 2)
                Jx, Jxx = c0 * g, c0 * g + c0 * c0 * gp
                if Jxx > 0:
                    dx = -Jx / Jxx
                else:
                    nonconvex += 1
                    dx = -math.copysign(LN10, Jx)
                dx = max(-LN10, min(LN10, dx))
                c0 = max(math.exp(math.log(c0) + dx), CNUM)
                traj.append(c0)
            res[f"newton_{start_name}_{mode}"] = traj
            res[f"newton_{start_name}_{mode}_nonconvex"] = nonconvex
            # held-out regret of each window's c on the pooled H, nats per row (½ΔJ)
            res[f"newton_{start_name}_{mode}_regret"] = [0.5 * (J(A[2], math.log(c)) - res["J_pooled"]) for c in traj]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gather", required=True)
    ap.add_argument("--ref", default="results/damping_rescore/delta_lik_preq_1125.json")
    ap.add_argument("--n_mm", type=int, default=8)
    ap.add_argument("--sides", default="", help="comma list i|s to restrict")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    g = torch.load(a.gather, weights_only=False)
    meta = g["meta"]
    ref = {}
    if a.ref and os.path.exists(a.ref):
        for r in json.load(open(a.ref))["rows"]:
            ref[(r["layer"], r["module"], r["side"])] = r
    rows = []
    keys = sorted(g["stored"].keys(), key=lambda k: (int(k.split("|")[0]), k.split("|")[1]))
    if a.sides:
        keys = [k for k in keys if k in a.sides.split(",")]
    for key in keys:
        i, s = int(key.split("|")[0]), key.split("|")[1]
        D, U, K = g["stored"][key]
        Hs = [g["H"][f"{i}|{s}|{h}"] for h in (0, 1)]
        L, mod = meta["names"][i]
        rr = ref.get((L, mod, s))
        starts = {"d1e-4": meta["delta"], "cnum": CNUM}   # the deployed floor's δ·max D0 = δ; the numerics floor
        res = side_check(D, U, K, meta["delta"], Hs, starts, a.n_mm)
        res.update(pair=i, side=s, layer=L, module=mod)
        if rr is not None:
            res["ref_relL_dstar"] = rr["relL"]["dstar"]
            res["ref_relL_cstar"] = rr["relL"]["dstar"] * res["lmax"]
        rows.append(res)
        print(json.dumps({k: (v if not isinstance(v, list) else [f"{x:.2e}" for x in v]) for k, v in res.items()}),
              flush=True)
        json.dump(dict(meta={k: v for k, v in meta.items() if k != "names"}, rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

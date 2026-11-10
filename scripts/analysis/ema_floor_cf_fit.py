"""Fit the averaged-weights floor against the central-flow prediction, to separate a wrong curvature cutoff
(effective learning rate) from a wrong overall constant in  F = (1/4) tr(J C).

Data per rank (Qwen2.5-0.5B, step-2000 checkpoints of results/step_response):
  floor_ema(b, n)   results/step_response/ema_r<r>.log, events ema_eval: L(w_n) - L(EMA_b of the last n iterates),
                    b in {0.9, 0.98, 0.99, 0.995}, n = 250 (step 2250) and 500 (step 2500)
  trJC              results/step_response/resp_r<r>.json:  -cross_cov / kappa  (momentum as checkpointed)
  mu_j, theta_j     results/tangent_noise/ch_r<r>_hi.json ritz_proj.noise0: Gauss weights of one gradient-noise sample
                    over Ritz values of the tangent-space Hessian (share of noise energy at curvature theta_j)
  ell_tab           results/tangent_noise/table_hi.json 'ell' (effective learning rate of the merged-tangent model)

Model. One curvature mode with noise variance c, linear Nesterov-momentum SGD at effective learning rate ell
(a = ell * lambda is the per-step relaxation rate):
    m' = beta1 m + (1-beta1)(lambda d + xi),  d' = d - ell (beta1 m' + (1-beta1)(lambda d + xi))
State z = (d, m), z' = A z + bvec xi; stationary covariance P solves P = A P A^T + c bvec bvec^T; lag-k
autocovariance of d is (A^k P)[0, 0] =: r_k. With EMA weights w_j = (1-b) b^j / (1 - b^n), j < n,
    E dbar^2 = sum_{j,k} w_j w_k r_|j-k|,
    floor seen by the EMA = (lambda / 2) (r_0 - E dbar^2) =: (ell c / 4) * G(a; b, n),
so G -> 1 for a fast mode and a long average, and G -> 0 for a mode slower than the averaging window.
A mode not yet equilibrated at step T_run carries the extra factor 1 - exp(-2 a T_run).
The averaged iterate also lags the mean path: with the loss falling at rate rdot per step, L(EMA) is higher by
rdot * (mean age of the EMA weights), which lowers the measured floor by that amount.

    floor_ema(b, n) + rdot * age(b, n)  =  K * (trJC / 4) * sum_{theta_j > 0} mu_j G(s ell_tab theta_j; b, n)

Fitted per rank: s (multiplier on ell_tab, log grid) and K (closed form). Negative Ritz values are left out.
The fitted (s, K) then predict the drain floor, with share_drain(s ell_tab) the drain filter of
lora_playground/plotting/sstar_mechanism_figs._drain_share, as an out-of-sample check.

Usage: python scripts/analysis/ema_floor_cf_fit.py [--out results/step_response/ema_floor_cf_fit.json]   (CPU, seconds)"""
import argparse
import json
import math

import numpy as np

B1 = 0.9
KAPPA = (1 - B1) * (1 + B1)
RANKS = [16, 32, 64, 128, 256]
T_RUN, T_DRAIN = 2000, 500


def mode_autocov(a, n):
    """r_k, k < n, of the jitter of one mode with relaxation rate a, per unit (ell c): ell = 1, lambda = a, c = 1."""
    A = np.array([[1 - a * KAPPA, -B1 ** 2], [(1 - B1) * a, B1]])
    bv = np.array([-KAPPA, 1 - B1])
    P = np.linalg.solve(np.eye(4) - np.kron(A, A), np.outer(bv, bv).reshape(4)).reshape(2, 2)
    out, v = np.empty(n), P[:, 0].copy()          # (A^k P)[0, 0] = e0^T A^k P e0
    Pk = P.copy()
    for k in range(n):
        out[k] = Pk[0, 0]
        Pk = A @ Pk
    return out


def G_ema(a, b, n):
    """Floor seen by the EMA relative to ell c / 4 (see module docstring)."""
    w = (1 - b) * b ** np.arange(n) / (1 - b ** n)
    Wd = np.correlate(w, w, mode="full")[n - 1:]              # Wd[d] = sum_j w_j w_{j+d}
    r = mode_autocov(a, n)
    dbar2 = r[0] * Wd[0] + 2 * (r[1:] * Wd[1:]).sum()
    return 2 * a * (r[0] - dbar2)


def drain_share(theta, mu, ell):
    th = np.clip(theta, 0, None)
    eq = 1 - np.exp(-2 * ell * th * T_RUN)
    return float((mu * np.where(th > 0, (eq - 0.1) * (1 - np.exp(-0.2 * ell * th * T_DRAIN)), 0)).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/step_response/ema_floor_cf_fit.json")
    a = ap.parse_args()
    tab = {r["rank"]: r for r in json.load(open("results/tangent_noise/table_hi.json"))}
    s_grid = np.logspace(-2.5, 1.5, 81)
    res = {}
    for rk in RANKS:
        ema, ev = [], {}
        for line in open(f"results/step_response/ema_r{rk}.log"):
            if not line.startswith("{"):
                continue
            e = json.loads(line)
            if e.get("event") == "ema_eval":
                ema.append((e["beta"], e["n_avg"], e["floor_ema"], e["step"]))
                ev[e["step"]] = e["eval_loss"]
        for line in open(f"results/step_response/train_r{rk}.log"):
            if line.startswith("{") and '"event": "eval"' in line:
                e = json.loads(line); ev[e["step"]] = e["eval_loss"]
        rdot = (ev[2000] - ev[2500]) / 500                       # loss decrease per step of the run, steps 2000..2500
        rec = next(x for x in json.load(open(f"results/step_response/resp_r{rk}.json"))
                   if x["momentum"] == "checkpointed" and x["grad_accum"] == 4)
        F_all = -rec["cross_cov"] / KAPPA / 4
        p = json.load(open(f"results/tangent_noise/ch_r{rk}_hi.json"))["ritz_proj"]["noise0"]
        th, mu = np.array(p["theta"]), np.array(p["weight"])
        pos = th > 0
        ell = tab[rk]["ell"]
        age = lambda b, n: float((np.arange(n) * b ** np.arange(n)).sum() / (b ** np.arange(n)).sum())
        y = np.array([f + rdot * age(b, n) for b, n, f, _ in ema])           # lag-corrected measured floor
        y_raw = np.array([f for _, _, f, _ in ema])

        def basis(s):
            return np.array([sum(m * G_ema(s * ell * t, b, n) * (1 - math.exp(-2 * s * ell * t * (T_RUN + n)))
                                 for t, m in zip(th[pos], mu[pos])) for b, n, _, _ in ema]) * F_all

        best = None
        for s in s_grid:
            X = basis(s)
            K = float((X * y).sum() / (X * X).sum())
            rel = float(np.sqrt(np.mean(((K * X - y) / y) ** 2)))
            if best is None or rel < best[2]:
                best = (float(s), K, rel, X)
        X1 = basis(1.0)
        K1 = float((X1 * y).sum() / (X1 * X1).sum())
        rel1 = float(np.sqrt(np.mean(((K1 * X1 - y) / y) ** 2)))
        s, K, rel, X = best
        Fd = tab[rk]["F_meas"]
        Fd_corr = Fd - rdot * 0.1 * T_DRAIN                      # progress made during the drain at lr / 10
        sh1, shs = drain_share(th, mu, ell), drain_share(th, mu, s * ell)
        res[rk] = dict(rdot=rdot, F_all=F_all, ell_tab=ell, s_fit=s, K_fit=K, rel_rms=rel, K_at_s1=K1, rel_rms_s1=rel1,
                       points=[dict(beta=b, n_avg=n, step=st, floor_ema=f, lag=rdot * age(b, n), pred=float(K * x),
                                    pred_K1=float(x)) for (b, n, f, st), x in zip(ema, X)],
                       drain=dict(F_meas=Fd, F_meas_minus_progress=Fd_corr, share_s1=sh1, share_fit=shs,
                                  pred_s1_K1=F_all * sh1, pred_fit_K1=F_all * shs, pred_fit=K * F_all * shs),
                       pos_share=float(mu[pos].sum()), neg_share=float(mu[th < 0].sum()))
        d = res[rk]["drain"]
        print(f"r{rk:<4d} rdot {rdot:.2e}  F_all {F_all:.5f} | s_fit {s:7.3f} K {K:.3f} rel-rms {rel:.3f} | s=1: K {K1:.3f} rel-rms {rel1:.3f}"
              f" | drain: meas {Fd:.5f} (-progress {Fd_corr:.5f}) share {sh1:.2f}->{shs:.2f} pred(s,K) {d['pred_fit']:.5f} pred(s,K=1) {d['pred_fit_K1']:.5f}")
        for q in res[rk]["points"]:
            print(f"      b {q['beta']:<6g} n {q['n_avg']:<4d} floor_ema {q['floor_ema']:.5f} +lag {q['lag']:.5f} = {q['floor_ema'] + q['lag']:.5f}"
                  f"   pred {q['pred']:.5f}   pred(K=1) {q['pred_K1']:.5f}")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

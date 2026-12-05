"""Split the rank dependence of the back-propagation gain into a same-position part and a reweighting part
(docs/notes/sstar_rank_invariance.md, the noise factorisation (8a) and the bound on r[N]).

Input: the npz from noise_factors.py --per_token_out: per target position t (same positions at every adapter),
e2_t = ||p_t - y_t||^2, the token loss l_t, and d2_t = ||delta_t||^2 per matrix.
Per matrix, gain Gbar(r) = sum_t d2_t / sum_t e2_t, and with w_t = e2_t / sum e2 (error share), G_t = d2_t / e2_t:
  ln Gbar(r) - ln Gbar(r0) = ln[sum_t w_t(r0) G_t(r) / Gbar(r0)]        same-position part (J_t changes, weights frozen)
                           + ln[Gbar(r) / sum_t w_t(r0) G_t(r)]          reweighting part (error moves between positions)
  sum_t w_t(r0) G_t(r) = sum_t e2_t(r0) d2_t(r) / e2_t(r) / sum e2(r0); positions with e2_t < E2_MIN at either rank
  are dropped from that sum (G_t is ill-defined there because delta_t also carries error from later positions through
  attention) and the dropped share of d2 is printed.
Bound on the reweighting part (Cauchy-Schwarz, first order): |Cov_w(G/Gbar, dln w)| <= CV_w(G) * sd_w(dln w).
Logit part: E e2 and the churn E|l_t(r) - l_t(r0)| against |L(r) - L(r0)|, which sets how tight the loss bound is.
Exponents: Theil-Sen slope of each part against ln r over all ranks (r0 = smallest rank), and the leave-one-rank-out
range. Usage: python scripts/analysis/gain_split.py <npz> [--out json]
"""
import argparse
import itertools
import json
import math

import numpy as np

E2_MIN = 1e-3


def theil_sen(x, y):
    return float(np.median([(y[j] - y[i]) / (x[j] - x[i]) for i, j in itertools.combinations(range(len(x)), 2)]))


def slope_with_range(ranks, vals):
    x = [math.log(r) for r in ranks]
    ts = theil_sen(x, vals)
    loo = [theil_sen(x[:k] + x[k + 1:], vals[:k] + vals[k + 1:]) for k in range(len(x))]
    return {"theil_sen": ts, "loo_range": (min(loo), max(loo))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    z = np.load(a.npz)
    tags = sorted({k.split("|")[0] for k in z.files}, key=lambda t: int(t[1:]))
    ranks = [int(t[1:]) for t in tags]
    mats = sorted({k.split("|")[1] for k in z.files} - {"e2", "loss"})
    t0 = tags[0]
    e2 = {t: z[f"{t}|e2"].astype(np.float64) for t in tags}
    ls = {t: z[f"{t}|loss"].astype(np.float64) for t in tags}
    out = {"n_positions": int(e2[t0].size), "logit": {}, "matrices": {}}

    L = [ls[t].mean() for t in tags]; E = [e2[t].mean() for t in tags]
    churn = [np.abs(ls[t] - ls[t0]).mean() for t in tags]
    out["logit"] = {"L": L, "E_e2": E, "mean_abs_dl": churn, "abs_dL": [abs(x - L[0]) for x in L],
                    "r[L]": slope_with_range(ranks, [math.log(x) for x in L]),
                    "r[E e2]": slope_with_range(ranks, [math.log(x) for x in E])}
    print(f"positions {out['n_positions']}")
    print("logit: r[L] %+.3f  r[E e2] %+.3f  churn E|dl|/|dL| at top rank %.1f" % (
        out["logit"]["r[L]"]["theil_sen"], out["logit"]["r[E e2]"]["theil_sen"], churn[-1] / max(abs(L[-1] - L[0]), 1e-12)))

    for n in mats:
        d2 = {t: z[f"{t}|{n}"].astype(np.float64) for t in tags}
        gbar = [d2[t].sum() / e2[t].sum() for t in tags]
        same, rew, cs, dropped = [0.0], [0.0], [0.0], [0.0]
        w0 = e2[t0] / e2[t0].sum()
        for t in tags[1:]:
            ok = (e2[t0] >= E2_MIN) & (e2[t] >= E2_MIN)
            G_r = np.where(ok, d2[t] / np.where(ok, e2[t], 1), 0.0)
            G_0 = np.where(ok, d2[t0] / np.where(ok, e2[t0], 1), 0.0)
            frozen_r = (w0[ok] * G_r[ok]).sum() / w0[ok].sum(); frozen_0 = (w0[ok] * G_0[ok]).sum() / w0[ok].sum()
            s = math.log(frozen_r / frozen_0)
            same.append(s); rew.append(math.log(gbar[tags.index(t)] / gbar[0]) - s)
            w1 = e2[t] / e2[t].sum()
            wo, w1o = w0[ok] / w0[ok].sum(), w1[ok] / w1[ok].sum()
            dlw = np.log(w1o / wo)
            g = G_r[ok] / (wo * G_r[ok]).sum()
            cv = math.sqrt((wo * (g - 1) ** 2).sum())
            sd = math.sqrt((wo * (dlw - (wo * dlw).sum()) ** 2).sum())
            cs.append(cv * sd)
            dropped.append(1 - d2[t][ok].sum() / d2[t].sum())
        res = {"gbar": gbar, "same_position": same, "reweighting": rew, "cs_bound": cs, "dropped_d2_share": dropped,
               "r[Gbar]": slope_with_range(ranks, [math.log(g) for g in gbar]),
               "r[same]": slope_with_range(ranks, same), "r[reweight]": slope_with_range(ranks, rew),
               "r[cs_bound]": cs[-1] / math.log(ranks[-1] / ranks[0])}
        out["matrices"][n] = res
        print("%-34s r[Gbar] %+.3f = same %+.3f + reweight %+.3f | CS bound on reweight %.3f | dropped d2 %.2f" % (
            n.replace("model.layers.", "L"), res["r[Gbar]"]["theil_sen"], res["r[same]"]["theil_sen"],
            res["r[reweight]"]["theil_sen"], res["r[cs_bound]"], dropped[-1]))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

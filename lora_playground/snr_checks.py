"""Robustness guards and internal-consistency checks for the per-matrix gradient statistics of
docs/notes/sstar_rank_invariance.md (§6, §8): SNR_W = sum_i gbar2_i / sum_i Exi2_i, SNR_f = sum_i xbar2_i / sum_i Ezeta2_i,
the (9) prediction sum_i lam_i gbar2_i / sum_i lam_i Exi2_i and 1 + rho = (9) / SNR_W.

Input per rank: a list of per-matrix dicts with keys name, gbar2, Exi2, xbar2, Ezeta2 and (optionally) lam, plus the
jackknife SEs of the pooled statistics. Every check returns rows of (check, rank or '-', value, flag) so a caller can
print them or assert that no flag fired.

Guards against outliers
  n_eff          effective number of matrices carrying a pooled sum, (sum w)^2 / sum w^2; flag below N_EFF_MIN.
  drop_one       largest relative change of SNR_W / SNR_f when one matrix is removed; flag above DROP_ONE_MAX, and the
                 statistic is re-reported without that matrix.
  exponent       rank exponent by least squares, Theil-Sen (median pairwise slope) and the r_min -> r_max endpoints,
                 plus its leave-one-rank-out range; flag when the estimators disagree by more than EXP_SPREAD_MAX.
  scatter        chi^2/dof of the power-law fit with the jackknife SEs; above 4 the SEs (draw noise only) understate the
                 rank-to-rank scatter, which then comes from the weights differing between runs; the exponent SE is
                 inflated by sqrt(chi^2/dof).
Internal consistency
  identity       SNR_f/SNR_W == [SNR_f/(9)] * (1+rho) (arithmetic of the decomposition; must hold to rounding).
  F1             SNR_f/(9) within F1_TOL of 1 at every rank.
  monotone       adjacent ranks whose difference has the opposite sign to the fitted trend by more than 3 SEs.
"""
from __future__ import annotations

import math
import statistics

N_EFF_MIN = 10.0
DROP_ONE_MAX = 0.10
EXP_SPREAD_MAX = 0.05
F1_TOL = 0.15


def pooled(rows, skip=None):
    s = {k: sum(r[k] for r in rows if r["name"] != skip) for k in ("gbar2", "Exi2", "xbar2", "Ezeta2")}
    out = {"snr_W": s["gbar2"] / s["Exi2"], "snr_f": s["xbar2"] / s["Ezeta2"]}
    if all("lam" in r for r in rows):
        lg = sum(r["lam"] * r["gbar2"] for r in rows if r["name"] != skip)
        lx = sum(r["lam"] * r["Exi2"] for r in rows if r["name"] != skip)
        out["pred9"] = lg / lx
    return out


def n_eff(w):
    return sum(w) ** 2 / sum(x * x for x in w)


def _fit(x, y, w=None):
    w = w or [1.0] * len(x)
    sw = sum(w); mx = sum(a * b for a, b in zip(w, x)) / sw; my = sum(a * b for a, b in zip(w, y)) / sw
    sxx = sum(a * (b - mx) ** 2 for a, b in zip(w, x))
    b = sum(a * (p - mx) * (q - my) for a, p, q in zip(w, x, y)) / sxx
    chi2 = sum(a * (q - my - b * (p - mx)) ** 2 for a, p, q in zip(w, x, y))
    return b, math.sqrt(1 / sxx), chi2


def exponent_checks(ranks, vals, ses, label):
    x = [math.log(r) for r in ranks]; y = [math.log(v) for v in vals]
    w = [1 / (s / v) ** 2 for s, v in zip(ses, vals)] if ses else None
    b, se, chi2 = _fit(x, y, w)
    dof = len(x) - 2
    red = chi2 / dof if (w and dof > 0) else float("nan")
    ts = statistics.median((y[j] - y[i]) / (x[j] - x[i]) for i in range(len(x)) for j in range(i + 1, len(x)))
    ep = (y[-1] - y[0]) / (x[-1] - x[0])
    loo = [_fit(x[:k] + x[k + 1:], y[:k] + y[k + 1:], (w[:k] + w[k + 1:]) if w else None)[0] for k in range(len(x))]
    spread = max(b, ts, ep, *loo) - min(b, ts, ep, *loo)
    if not w:                                   # no SEs: residual-based SE
        se *= math.sqrt(chi2 / dof) if dof > 0 else float("nan")
    rows = [(f"exponent {label}", "-", f"lsq {b:+.3f} ± {se * math.sqrt(max(red, 1)) if w else se:.3f}, "
             f"Theil-Sen {ts:+.3f}, endpoints {ep:+.3f}, leave-one-rank-out {min(loo):+.3f}..{max(loo):+.3f}",
             spread > EXP_SPREAD_MAX)]
    if w:
        rows.append((f"scatter {label}", "-", f"chi2/dof {red:.1f} (SEs are draw noise only)", red > 4))
    for i in range(len(x) - 1):
        d = vals[i + 1] - vals[i]
        if ses and d * b < 0 and abs(d) > 3 * math.hypot(ses[i], ses[i + 1]):
            rows.append((f"monotone {label}", f"r{ranks[i]}->r{ranks[i + 1]}", f"{vals[i]:.4g} -> {vals[i + 1]:.4g}", True))
    return rows


ADMISSIBLE_DELTA = 0.05   # exponent units; divided by kappa+nu (2-3) it is ~0.02 in the exponent of S*, below the
                          # ~0.03 the S* grid resolves, so a perturbation smaller than this cannot change the conclusion


def _theil_sen(x, y):
    return statistics.median((y[j] - y[i]) / (x[j] - x[i]) for i in range(len(x)) for j in range(i + 1, len(x)))


def admissible_exponent(per_rank, q, delta=ADMISSIBLE_DELTA):
    """Rank exponent of the pooled statistic q ('snr_W' or 'snr_f'), with an admissibility bar against outliers.

    Reported value: Theil-Sen (median pairwise slope; one bad rank cannot move it by much). Perturbations:
      least squares; endpoints; Theil-Sen with each rank left out; Theil-Sen with the single most influential matrix
      (largest drop-one change, at any rank) removed from every rank.
    Admissible iff every perturbation lies within delta of the reported value. Otherwise the exponent is reported as
    the interval spanned by the perturbations, never as a point."""
    ranks = sorted(per_rank)
    x = [math.log(r) for r in ranks]
    y = [math.log(pooled(per_rank[r])[q]) for r in ranks]
    ts = _theil_sen(x, y)
    pert = {"lsq": _fit(x, y)[0], "endpoints": (y[-1] - y[0]) / (x[-1] - x[0])}
    for k in range(len(x)):
        pert[f"without r{ranks[k]}"] = _theil_sen(x[:k] + x[k + 1:], y[:k] + y[k + 1:])
    infl = {}
    for r in ranks:
        p = pooled(per_rank[r])[q]
        for row in per_rank[r]:
            infl[row["name"]] = max(infl.get(row["name"], 0), abs(pooled(per_rank[r], skip=row["name"])[q] / p - 1))
    top = max(infl, key=infl.get)
    pert[f"without {top}"] = _theil_sen(x, [math.log(pooled(per_rank[r], skip=top)[q]) for r in ranks])
    worst = max(pert, key=lambda k: abs(pert[k] - ts))
    ok = abs(pert[worst] - ts) <= delta
    vals = [ts, *pert.values()]
    return {"stat": q, "theil_sen": ts, "admissible": ok, "interval": (min(vals), max(vals)), "worst": worst,
            "perturbations": pert}


def check_ranks(per_rank, ses=None):
    """per_rank: {rank: rows}; ses: {rank: {"snr_W_se":..., "snr_f_se":...}} (optional). Returns check rows."""
    out = []
    ranks = sorted(per_rank)
    for r in ranks:
        rows = per_rank[r]; p = pooled(rows)
        for stat, key in (("signal", "gbar2"), ("noise", "Exi2")):
            w = [x.get("lam", 1.0) * x[key] for x in rows]
            ne = n_eff(w)
            out.append((f"n_eff {stat}", f"r{r}", f"{ne:.1f} of {len(rows)} matrices", ne < N_EFF_MIN))
        for q in ("snr_W", "snr_f"):
            ch = {x["name"]: abs(pooled(rows, skip=x["name"])[q] / p[q] - 1) for x in rows}
            top = max(ch, key=ch.get)
            out.append((f"drop_one {q}", f"r{r}", f"{ch[top]:.1%} from {top}; without it {pooled(rows, skip=top)[q]:.4g}",
                        ch[top] > DROP_ONE_MAX))
        if "pred9" in p:
            f1 = p["snr_f"] / p["pred9"]; one_rho = p["pred9"] / p["snr_W"]
            out.append(("F1 SNR_f/(9)", f"r{r}", f"{f1:.3f}", abs(f1 - 1) > F1_TOL))
            out.append(("F2 1+rho", f"r{r}", f"{one_rho:.3f}", abs(one_rho - 1) > F1_TOL))
            idn = (p["snr_f"] / p["snr_W"]) / (f1 * one_rho) - 1
            out.append(("identity", f"r{r}", f"{idn:.1e}", abs(idn) > 1e-9))
    for q in ("snr_W", "snr_f"):
        vals = [pooled(per_rank[r])[q] for r in ranks]
        s = [ses[r][q + "_se"] for r in ranks] if ses else None
        out += exponent_checks(ranks, vals, s, q)
    return out


def report(rows):
    flagged = [r for r in rows if r[3]]
    for c, rk, v, f in rows:
        print(f"{'FLAG' if f else '    '}  {c:<22} {rk:<12} {v}")
    print(f"{len(flagged)} of {len(rows)} checks flagged")
    return flagged

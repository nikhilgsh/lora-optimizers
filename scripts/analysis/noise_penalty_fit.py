"""Fit of the reachable-noise-penalty ansatz for the rank dependence of the weight-space gradient noise N(r)
(note: /mnt/home/nghosh/scikb/docs/notes_noise_penalty.md).

Ansatz. Matrix i has base output-side noise covariance C_i with eigenvalues lam_1 >= lam_2 >= ... and participation
ratio D_i. A rank-r adapter reaches r_eff = r D_i / (r + D_i) top eigen-directions, and training removes a fraction rho
of the noise in each reachable direction:
    N_i(r) = N_i^0 (1 - rho Phi_i(r)),   Phi_i(r) = sum_{k <= r_eff} lam_k / sum_k lam_k  (linear in the fractional part)
    N(r) = sum_i N_i(r) = N^0 (1 - rho Phibar(r)),   Phibar(r) = sum_i w_i Phi_i(r),  w_i = N_i^0 / N^0.
Fit: ln N(r) = c + ln(1 - rho Phibar(r)), weighted least squares with the probe SEs, c profiled out analytically.
Inputs: results/noise_spectrum/base_spectra_*.json (noise_spectrum.py), the mean_path_snr probes
results/assumption_tests/llama_S0.036/r{r}_ema1024.json, and the fisher_check T-scan JSONs.
Usage: python scripts/analysis/noise_penalty_fit.py [--out results/noise_spectrum/fit.json]
"""
import argparse
import glob
import json
import math
import os

import numpy as np

RANKS = (16, 32, 64, 128, 256)
PROBE = "results/assumption_tests/llama_S0.036/r{r}_ema1024.json"
TSCAN = {1000: "results/assumption_tests/llama_S0.036/tscan/fisher_T1000.json",
         2000: "results/assumption_tests/llama_S0.036/fisher_check.json",
         4000: "results/assumption_tests/llama_S0.036/tscan/fisher_T4000.json"}
S_REF = 0.036


def r_eff(r, D):
    return r * D / (r + D)


def phi(eig, trC, D, r):
    """Fraction of tr C in the top r_eff eigenvalues (eig sorted descending); linear in the fractional part of r_eff."""
    e = np.asarray(eig, dtype=float)
    k = r_eff(r, D)
    n = int(math.floor(k))
    if n >= len(e):
        raise ValueError(f"r_eff {k:.1f} beyond the {len(e)} saved eigenvalues")
    return (e[:n].sum() + (k - n) * e[n]) / trC


def phibar(rows, weights, r, key="eig_mid"):
    """Noise-share weighted Phi over matrices; rows carry eig lists, trC, D."""
    w = np.asarray(weights, dtype=float); w = w / w.sum()
    return float(sum(wi * phi(row[key], row["trC"], row["D"], r) for wi, row in zip(w, rows)))


def fit_rho(Pb, lnN, se):
    """Weighted LSQ of lnN = c + ln(1 - rho Pb) over rho in [0, 1/max(Pb)), c profiled out. Returns rho, c, chi2, resid."""
    Pb, lnN, se = map(np.asarray, (Pb, lnN, se))
    w = 1.0 / se ** 2

    def prof(rho):
        f = np.log1p(-rho * Pb)
        c = np.sum(w * (lnN - f)) / w.sum()
        res = lnN - c - f
        return np.sum(w * res ** 2), c, res

    hi = min(1.0, 1.0 / Pb.max()) * (1 - 1e-9)
    grid = np.linspace(0.0, hi, 20001)
    chis = np.array([prof(g)[0] for g in grid])
    j = int(chis.argmin())
    lo_, hi_ = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
    for _ in range(60):   # golden-section refine
        a, b = lo_ + 0.382 * (hi_ - lo_), lo_ + 0.618 * (hi_ - lo_)
        if prof(a)[0] < prof(b)[0]:
            hi_ = b
        else:
            lo_ = a
    rho = 0.5 * (lo_ + hi_)
    chi2, c, res = prof(rho)
    # 1-sigma interval from delta chi2 = 1 on the grid
    ok = grid[chis <= chi2 + 1.0]
    return dict(rho=rho, c=c, chi2=chi2, resid=res.tolist(), rho_lo=float(ok.min()), rho_hi=float(ok.max()),
                at_edge=bool(j == 0 or j == len(grid) - 1))


def fit_linear(x, lnN, se):
    """Weighted lnN = c + b x; returns b, c, chi2, resid."""
    x, lnN, se = map(np.asarray, (x, lnN, se))
    W = np.diag(1 / se ** 2); X = np.stack([np.ones_like(x), x], 1)
    beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ lnN)
    res = lnN - X @ beta
    return dict(c=float(beta[0]), b=float(beta[1]), chi2=float(res @ W @ res), resid=res.tolist())


def fit_const(lnN, se):
    lnN, se = np.asarray(lnN), np.asarray(se)
    w = 1 / se ** 2; c = np.sum(w * lnN) / w.sum(); res = lnN - c
    return dict(c=float(c), chi2=float(np.sum(w * res ** 2)), resid=res.tolist())


def rho_two_point(P_lo, P_hi, ratio):
    """Solve (1 - rho P_hi) / (1 - rho P_lo) = ratio for rho (free offset, two ranks)."""
    return (1 - ratio) / (P_hi - ratio * P_lo)


def gamma_from_rho(rho, S, T):
    return -math.log(1 - rho) / (S * T)


def load_spectra(root):
    rows = {}
    for f in sorted(glob.glob(os.path.join(root, "results/noise_spectrum/base_spectra_L*.json"))):
        for row in json.load(open(f))["rows"]:
            ei, cv = np.asarray(row["eig_in"]), np.asarray(row["eig_cv"])
            row["eig_mid"] = (0.5 * (ei + cv)).tolist()   # central value between the two brackets
            ok = np.cumsum(cv) / np.cumsum(ei) >= 0.9     # leading k whose top-k sum the two estimates agree on to 10%
            row["n_resolved90"] = int(np.argmin(ok)) if not ok.all() else len(ok)
            rows[row["name"]] = row                       # later files (dedicated high-n runs) override
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--out", default="results/noise_spectrum/fit.json")
    ap.add_argument("--fisher_S051", default="results/noise_spectrum/fisher_S0.051.json")
    a = ap.parse_args()
    R = a.root
    spec = load_spectra(R)
    out = {"n_matrices_with_spectrum": len(spec)}
    # ---- spectra summary
    out["spectra"] = {n: dict(D=s["D"], trC=s["trC"], n_resolved90=s["n_resolved90"],
                              r_eff={r: r_eff(r, s["D"]) for r in RANKS},
                              Phi_cv={r: phi(s["eig_cv"], s["trC"], s["D"], r) for r in RANKS},
                              Phi_in={r: phi(s["eig_in"], s["trC"], s["D"], r) for r in RANKS}) for n, s in spec.items()}
    # ---- step 2: pooled fit on the mean_path_snr probes
    probes = {r: json.load(open(os.path.join(R, PROBE.format(r=r)))) for r in RANKS}
    N = np.array([probes[r]["summary"]["Exi2"] for r in RANKS]); se = np.array([probes[r]["summary"]["Exi2_se"] for r in RANKS])
    lnN, slnN = np.log(N), se / N
    names = [m["name"] for m in probes[16]["per_matrix"]]
    assert set(names) <= set(spec), f"missing spectra: {sorted(set(names) - set(spec))[:5]}"
    rows = [spec[n] for n in names]
    shares = {"base_trC": [spec[n]["trC"] for n in names],
              "r16_probe": [m["Exi2"] for m in probes[16]["per_matrix"]]}
    fits = {}
    for wname, w in shares.items():
        for key in ("eig_cv", "eig_mid", "eig_in"):
            Pb = [phibar(rows, w, r, key) for r in RANKS]
            f = fit_rho(Pb, lnN, slnN); f["Phibar"] = Pb
            fits[f"{wname}/{key}"] = f
    fits["null_const"] = fit_const(lnN, slnN)
    fits["power_law"] = fit_linear(np.log(RANKS), lnN, slnN)
    out["pooled"] = dict(ranks=RANKS, N=N.tolist(), N_se=se.tolist(), lnN=lnN.tolist(), lnN_se=slnN.tolist(), fits=fits)
    # ---- per-matrix shape check: predicted vs measured N_i(256)/N_i(16) with the pooled rho
    rho = fits["base_trC/eig_mid"]["rho"]
    pm = []
    for i, n in enumerate(names):
        s = spec[n]
        P = {r: phi(s["eig_mid"], s["trC"], s["D"], r) for r in RANKS}
        meas = probes[256]["per_matrix"][i]["Exi2"] / probes[16]["per_matrix"][i]["Exi2"]
        pm.append(dict(name=n, D=s["D"], share=shares["r16_probe"][i] / sum(shares["r16_probe"]),
                       pred=(1 - rho * P[256]) / (1 - rho * P[16]), meas=meas,
                       rho_own=rho_two_point(P[16], P[256], meas)))
    out["per_matrix_256_over_16"] = pm
    # ---- step 3: T dependence from the fisher_check N_emp sums over its 8 matrices (r16, r256; same 64 sequences)
    tres = {}
    for T, f in TSCAN.items():
        d = json.load(open(os.path.join(R, f)))["results"]
        mats = list(d["r16"]["matrices"])
        rows8 = [spec[n] for n in mats]
        w8 = [d["r16"]["matrices"][n]["N_emp"] for n in mats]          # r16 shares; base shares compared below
        wb = [spec[n]["trC"] for n in mats]
        N8 = {t: sum(d[t]["matrices"][n]["N_emp"] for n in mats) for t in d}
        res = dict(N8=N8, ratio=N8["r256"] / N8["r16"])
        for wn, w in (("r16_share", w8), ("base_share", wb)):
            P16, P256 = phibar(rows8, w, 16), phibar(rows8, w, 256)
            rr = rho_two_point(P16, P256, res["ratio"])
            res[wn] = dict(P16=P16, P256=P256, rho=rr,
                           gamma=gamma_from_rho(rr, S_REF, T) if 0 < rr < 1 else None)
        if "base" in d:   # anchor N^0 = base noise (not part of the ansatz's free-offset fit; a check)
            P16, P256 = res["base_share"]["P16"], res["base_share"]["P256"]
            res["base_anchor_rho"] = {t: (1 - N8[t] / N8["base"]) / P for t, P in (("r16", P16), ("r256", P256))}
        tres[T] = res
    out["T_scan"] = tres
    rhos = {T: tres[T]["base_share"]["rho"] for T in tres}
    g = [gamma_from_rho(rhos[T], S_REF, T) for T in sorted(rhos) if 0 < rhos[T] < 1]
    if len(g) == len(rhos):
        # single gamma: least squares on rho(T) = 1 - exp(-gamma S T)
        Ts = np.array(sorted(rhos)); rv = np.array([rhos[T] for T in Ts])
        gg = np.linspace(1e-6, 5 * max(g), 200001)
        sse = [np.sum((rv - (1 - np.exp(-x * S_REF * Ts))) ** 2) for x in gg[::100]]
        g0 = gg[::100][int(np.argmin(sse))]
        fine = np.linspace(g0 * 0.9, g0 * 1.1, 20001)
        sse_f = np.array([np.sum((rv - (1 - np.exp(-x * S_REF * Ts))) ** 2) for x in fine])
        gbest = float(fine[sse_f.argmin()])
        out["gamma_fit"] = dict(gamma=gbest, per_T={int(T): x for T, x in zip(Ts, g)},
                                rho_pred={int(T): float(1 - np.exp(-gbest * S_REF * T)) for T in Ts},
                                rho_meas={int(T): float(rhos[T]) for T in Ts})
    # ---- S x T check at S = 0.051 (if the fisher_check run exists): ranks present there vs S = 0.036 T = 2000
    fS = os.path.join(R, a.fisher_S051)
    if os.path.exists(fS):
        d51 = json.load(open(fS))["results"]; d36 = json.load(open(os.path.join(R, TSCAN[2000])))["results"]
        mats = list(d51[next(iter(d51))]["matrices"])
        rows8 = [spec[n] for n in mats]; wb = [spec[n]["trC"] for n in mats]
        rk = sorted(int(t[1:]) for t in d51 if t[0] == "r" and t[1:].isdigit())
        lo, hi = rk[0], rk[-1]
        Plo, Phi_ = phibar(rows8, wb, lo), phibar(rows8, wb, hi)
        sx = {}
        for S, d, T in ((0.051, d51, 2000), (0.036, d36, 2000)):
            n_lo = sum(d[f"r{lo}"]["matrices"][n]["N_emp"] for n in mats); n_hi = sum(d[f"r{hi}"]["matrices"][n]["N_emp"] for n in mats)
            rr = rho_two_point(Plo, Phi_, n_hi / n_lo)
            sx[S] = dict(T=T, ST=S * T, ranks=(lo, hi), ratio=n_hi / n_lo, rho=rr,
                         gamma=gamma_from_rho(rr, S, T) if 0 < rr < 1 else None)
        out["S_x_T"] = sx
    os.makedirs(os.path.dirname(os.path.join(R, a.out)), exist_ok=True)
    json.dump(out, open(os.path.join(R, a.out), "w"), indent=1, default=float)
    # ---- printout
    print("pooled fits (chi2 with probe SEs; 5 ranks):")
    for k, f in fits.items():
        extra = f" rho {f['rho']:.3f} [{f['rho_lo']:.3f},{f['rho_hi']:.3f}] Phibar {np.round(f['Phibar'], 4).tolist()}" if "rho" in f else (f" b {f['b']:+.4f}" if "b" in f else "")
        print(f"  {k:22s} chi2 {f['chi2']:9.2f}{extra}  resid(1e-3) {np.round(np.array(f['resid']) * 1e3, 2).tolist()}")
    pr = np.array([p["pred"] for p in pm]); me = np.array([p["meas"] for p in pm]); Dv = np.array([p["D"] for p in pm])
    print(f"per-matrix N(256)/N(16): measured {me.min():.3f}-{me.max():.3f}, predicted {pr.min():.3f}-{pr.max():.3f}; "
          f"corr(pred, meas) {np.corrcoef(pr, me)[0, 1]:+.2f}; corr(ln D, meas) {np.corrcoef(np.log(Dv), me)[0, 1]:+.2f}")
    for T, r_ in tres.items():
        print(f"T {T}: N8 ratio r256/r16 {r_['ratio']:.4f}  rho(base shares) {r_['base_share']['rho']:.3f} rho(r16 shares) "
              f"{r_['r16_share']['rho']:.3f}  gamma {r_['base_share']['gamma']}  base-anchor rho {r_.get('base_anchor_rho')}")
    if "gamma_fit" in out:
        print("gamma fit:", out["gamma_fit"])
    if "S_x_T" in out:
        print("S x T:", out["S_x_T"])
    print("NOISE_PENALTY_FIT_OK", a.out)


if __name__ == "__main__":
    main()

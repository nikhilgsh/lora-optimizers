"""Band table for link L4 from l4_gamma.py outputs (attn.json/npz, mlp.json/npz).

Bands on held-out τ_j relative to the side's θ₀ (gate json): lo [θ₀/9, θ₀/3), mid [θ₀/3, 3θ₀], hi (3θ₀, 9θ₀].
Per side and band (definitions in l4_gamma.py):
  chi_pool = (Σ_band XL / Σ_band LL) / Γ_E          pooled regression gain over the band, uniform part removed
  chi_med  = median_j (XL_j / LL_j) / Γ_E
  amp_med  = median_j √(XX_j / LL_j) / Γ_E          amplitude ratio (includes the part not explained linearly)
  R2_med   = median_j XL_j² / (XX_j LL_j)
  chi_g    = (Σ GL / Σ LL) / Γ_E(ḡ-ref)             the F(m_b) - F(ḡ) variant
  theta_fac = chi_pool(mid)^(-ELAST)                 θ shift when χ at the boundary band replaces 1
  zeta_j = g_j κ_j / η, g_j = XZ_j/ZZ_j, κ_j = τ_j/(c_T ρ_s)   (DC) relaxation per step at peak lr
"""
import json
import sys

import numpy as np

ELAST = 1.6
D = sys.argv[1] if len(sys.argv) > 1 else "/mnt/home/nghosh/lora/results/link_L4"
BANDS = {"lo": (1 / 9, 1 / 3), "mid": (1 / 3, 3), "hi": (3, 9)}
MOD_ORDER = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

rows, top = [], []
eta_T_half = 9000 / 2   # Σ_t ε_t / ε_peak on the linear decay
for part in sys.argv[2:] or ["attn", "mlp"]:
    try:
        meta = json.load(open(f"{D}/{part}.json"))
    except FileNotFoundError:
        continue
    arr = np.load(f"{D}/{part}.npz")
    cT, eta = meta["c_T"], meta["eta"]
    gate_m = {}
    import glob as _g
    for f in _g.glob(f"{D}/../theta0_gate/s4500_*.json"):
        for kk, vv in json.load(open(f))["per_side"].items():
            gate_m[kk] = vv.get("marg_over_exact_band", np.nan)
    rho_mod = {}
    for k, v in meta["per_side"].items():
        if np.isfinite(v["rho_inband"]):
            rho_mod.setdefault(v["module"], []).append(v["rho_inband"])
    for k, v in meta["per_side"].items():
        A = {f: arr[f"{k}_{f}"] for f in ("tau", "XL", "LL", "XX", "XZ", "ZZ", "LZ", "GL", "GG")}
        rho = v["rho_inband"] if np.isfinite(v["rho_inband"]) else float(np.median(rho_mod[v["module"]]))
        th, GE, GEg = v["theta0"], v["Gamma_E"], v["Gamma_E_gbar"]
        u = A["tau"] / th
        g_all = A["XZ"] / A["ZZ"]
        z_all = g_all * A["tau"] / (cT * rho) / eta
        near = (u >= 0.8) & (u <= 1.25)
        top.append({"side": k, "module": v["module"], "zeta_top": float(z_all[np.argmax(A["tau"])]),
                    "diag_share": float((A["XZ"] ** 2 / A["ZZ"]).sum() / A["XX"].sum()),
                    "lin_diag_share": float((A["LZ"] ** 2 / A["ZZ"]).sum() / A["LL"].sum()),
                    "marg_over_own": gate_m.get(k, np.nan),
                    "z_run_theta": float(np.median(z_all[near]) * eta_T_half) if near.sum() >= 3 else np.nan})
        for bn, (lo, hi) in BANDS.items():
            m = (u >= lo) & (u < hi) if bn != "mid" else (u >= lo) & (u <= hi)
            if bn == "hi":
                m = (u > lo) & (u <= hi)
            nb = int(m.sum())
            if nb < 3:
                rows.append({"side": k, "module": v["module"], "s": v["side"], "band": bn, "n": nb})
                continue
            gj = A["XZ"][m] / A["ZZ"][m]
            gl = GE * A["LZ"][m] / A["ZZ"][m]
            kap = A["tau"][m] / (cT * rho)
            z = gj * kap / eta
            zl = gl * kap / eta
            rows.append({
                "side": k, "module": v["module"], "s": v["side"], "band": bn, "n": nb,
                "chi_pool": A["XL"][m].sum() / A["LL"][m].sum() / GE,
                "chi_shape": (A["XL"][m].sum() / A["LL"][m].sum()) / (A["XL"].sum() / A["LL"].sum()),
                "chi_med": float(np.median(A["XL"][m] / A["LL"][m])) / GE,
                "amp_med": float(np.median(np.sqrt(A["XX"][m] / A["LL"][m]))) / GE,
                "R2_med": float(np.median(A["XL"][m] ** 2 / (A["XX"][m] * A["LL"][m]))),
                "chi_g": A["GL"][m].sum() / A["LL"][m].sum() / GEg,
                "zeta_med": float(np.median(z)), "zeta_q90": float(np.quantile(z, 0.9)),
                "frac_fail": float((z > 1 - 0.9).mean()), "frac_fail_03": float((z > 0.03).mean()),
                "zeta_lin_med": float(np.median(zl)), "rho": rho,
                "share_LL": A["LL"][m].sum() / A["LL"].sum(),
            })


def q(xs, fmt="{:.3f}"):
    xs = np.asarray([x for x in xs if np.isfinite(x)])
    if not len(xs):
        return "n=0"
    return (fmt.format(np.median(xs)) + " [" + fmt.format(np.quantile(xs, .25)) + ", "
            + fmt.format(np.quantile(xs, .75)) + f"] n={len(xs)}")


ok = [r for r in rows if "chi_pool" in r]
print(f"sides: {len({r['side'] for r in rows})}; side-bands with >=3 dirs: {len(ok)} / {len(rows)}")
for bn in BANDS:
    print(f"\n=== band {bn} {BANDS[bn]} x θ₀ ===")
    for m in MOD_ORDER + ["ALL"]:
        rs = [r for r in ok if r["band"] == bn and (m == "ALL" or r["module"] == m)]
        if not rs:
            continue
        print(f"{m:9s} χ_shape {q([r['chi_shape'] for r in rs])} | χ_pool {q([r['chi_pool'] for r in rs])} | χ_med {q([r['chi_med'] for r in rs])} | "
              f"amp {q([r['amp_med'] for r in rs])} | R² {q([r['R2_med'] for r in rs])} | "
              f"χ(ḡ-ref) {q([r['chi_g'] for r in rs])}")
        print(f"{'':9s} ζ_DC med {q([r['zeta_med'] for r in rs], '{:.3g}')} | ζ q90 "
              f"{q([r['zeta_q90'] for r in rs], '{:.3g}')} | frac ζ>0.1 {q([r['frac_fail'] for r in rs])} | "
              f"frac ζ>0.03 {q([r['frac_fail_03'] for r in rs])} | ζ_lin med {q([r['zeta_lin_med'] for r in rs], '{:.3g}')}"
              f" | n dirs {q([r['n'] for r in rs], '{:.0f}')}")
# propagation
print("\n=== θ propagation, θ ∝ (c_T/χ)^%.1f ===" % ELAST)
for m in MOD_ORDER + ["ALL"]:
    rs = [r for r in ok if r["band"] == "mid" and (m == "ALL" or r["module"] == m)]
    if rs:
        print(f"{m:9s} θ factor χ_mid^-{ELAST} {q([r['chi_pool'] ** -ELAST for r in rs])} | shape only "
              f"(χ_mid/χ_side)^-{ELAST} {q([r['chi_shape'] ** -ELAST for r in rs])} | χ_mid/χ_side {q([r['chi_shape'] for r in rs])}")
by = {}
for r in ok:
    by.setdefault(r["side"], {})[r["band"]] = r
cont = [v["hi"]["chi_pool"] / v["lo"]["chi_pool"] for v in by.values() if "hi" in v and "lo" in v]
print(f"contrast χ_hi/χ_lo over sides {q(cont)}; slope d lnχ / d lnτ {q(np.log(cont) / np.log(27))}")
print(f"ζ on the top T-direction (Fisher κ extrapolated): {q([t['zeta_top'] for t in top], '{:.3g}')}")
print(f"run-integrated z = ζ_peak T/2 at τ∈[0.8,1.25]θ₀ (θ₀ construction expects ≈1): "
      f"{q([t['z_run_theta'] for t in top], '{:.3g}')}")
print(f"diag-gain share of the real noise-step energy Σ_j g_j² ZZ_j / Σ XX: {q([t['diag_share'] for t in top])}; "
      f"same for the linearization {q([t['lin_diag_share'] for t in top])}")
print(f"gate marginal/own κ in band (whole-network vs own curvature): {q([t['marg_over_own'] for t in top])}")
# pooled over all bands: fraction of all band directions failing DC
json.dump(rows, open(f"{D}/bands.json", "w"), indent=1)

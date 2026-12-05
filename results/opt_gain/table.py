"""Print the per-side and model-level tables from opt_gain.json. usage: python table.py <opt_gain.json>"""
import json
import sys

R = json.load(open(sys.argv[1]))
K = ("phi", "cand", "I", "qinv")
print("side | slope log(y h) vs log h (modes) phi cand I qinv | A6 n/h / c (median) | A6 slope log n vs log h | frac g2<=0")
for s in R["sides"]:
    print(s["stem"], " ".join(f"{s['rules'][k]['slope_modes']:+.3f}" for k in K), f"{s['A6_ratio_over_c']:.2f}",
          f"{s['A6_slope_log_n_vs_log_h']:.2f}", f"{s['frac_modes_g2_le0']:.2f}")
for key, M in R["model"].items():
    print(f"\n{key}: shared-lr per-side L (x1e-4 loss) phi cand I qinv | phi-cand | per-factor-min phi-cand | ref | opt exponent | g2<=0 share of phi-cand")
    for s in R["sides"]:
        nm = s["name"] + "." + s["side"]
        Lp = {k: M["rules"][k]["per_side"][nm] for k in K}
        neg = M["rules"]["phi"]["per_side_g2_le0"][nm] - M["rules"]["cand"]["per_side_g2_le0"][nm]
        st = s["settings"][key]
        fm = st["rules"]["phi"]["L_factor_min"] - st["rules"]["cand"]["L_factor_min"]
        print(s["stem"], " ".join(f"{1e4 * Lp[k]:+.3f}" for k in K), f"{1e4 * (Lp['phi'] - Lp['cand']):+.4f}", f"{1e4 * fm:+.4f}",
              f"{1e4 * st['ref_per_mode']:+.3f}", f"{st['opt_exponent_slope']:+.3f}", f"{1e4 * neg:+.4f}")
    r = M["rules"]
    print("MODEL L* x1e-4:", " ".join(f"{k} {1e4 * r[k]['L_star']:+.3f} (dL {1e4 * r[k]['dL_vs_ref_per_mode']:+.3f}, g2<=0 share {r[k]['frac_dL_from_g2_le0']:.2f})" for k in K),
          f"| phi-cand {1e4 * M['phi_minus_cand']:+.4f} (g2<=0 part {1e4 * M['phi_minus_cand_from_g2_le0']:+.4f})")

"""Print the summary of a branch_draw_gram JSON (results/ab_split/branch_scalar_{p,px,tok}.json). Usage: python scripts/analysis/branch_scalar_p_read.py <json>"""
import json, sys
d = json.load(open(sys.argv[1]))
s = d["summary_over_pairs"]; j = d["joint"]; K = d["config"]["n_draws"]
print("K =", K)
for k in "AB":
    J = j[k]
    print(f"joint {k}: p_loo {J['p_loo']:.3f} m_loo {J['m_loo']:.3f} p_all {J['p_all']:.3f} offdiag {J['mean_offdiag_cos']:.3f} "
          f"resid top1 {J['resid_pca']['top1_frac']:.3f} top2 {J['resid_pca']['top2_frac']:.3f} PR {J['resid_pca']['participation_ratio']:.2f} (rank<= {K-1})")
    for q in ("p_loo", "m_loo", "p_all", "mean_offdiag_cos", "resid_top1_frac", "resid_top2_frac", "resid_participation_ratio", "cos_loo_all_draws"):
        v = s[f"{q}_{k}"]; print(f"  pairs {q}_{k}: med {v['median']:.3f} [q1 {v['q1']:.3f}, q3 {v['q3']:.3f}] [q10 {v['q10']:.3f}, q90 {v['q90']:.3f}]")
if "resid_curv" in j:
    for k in "AB":
        r = j["resid_curv"][k]; print(f"joint resid curv {k}: c_pc1 {r['c_pc1']:.3g} c_pc2 {r['c_pc2']:.3g} c_bulk {r['c_bulk']:.3g} c_mean_dir {r['c_mean_dir']:.3g}")
if "noise_cross_cos" in j:
    x = j["noise_cross_cos"]; print(f"joint A/B noise GN cross-cos: mean {x['mean_cos']:.3f} sd {x['sd_cos']:.3f} pooled {x['pooled_cos']:.3f}")
if "noise_cross_cos_pair_mean" in s:
    v = s["noise_cross_cos_pair_mean"]; print(f"pairs noise cross-cos: med {v['median']:.3f} [{v['q1']:.3f}, {v['q3']:.3f}] [q10 {v['q10']:.3f}, q90 {v['q90']:.3f}]")
for key in ("tokens_mean_step", "tokens_noise_pooled"):
    if key in j:
        print(key, {k: round(v, 3) for k, v in j[key].items() if k != "ntok"})

"""Summary tables for scripts/diag/kron_mu_momentum.py outputs.

Part 1 (results/kron_headroom/mu_rank1_<tag>.json): per module type (median over layers), each model at its best δ
(min held-out NLL over the δ grid, per module), the fraction of the gap g = NLL(diag_obs) - NLL(dense_full) closed:
    frac(X) = (NLL(diag_obs) - NLL(X)) / g
for X in q:mu, q:top1, q:rk{1,4,16,64}, q:dense (d_in side structured, P diagonal) and p:rk64, p:dense (the mirror);
and cos² of u_μ with the top whitened eigvec of S_Q (geometry at the run's δ).
Part 2 (results/momentum_energy/assumptions_<tag>.json): per side, medians over modules.

Usage: python scripts/diag/kron_mu_momentum_summary.py [--part1 glob] [--part2 glob]
"""
import argparse
import glob
import json
import re
from collections import defaultdict

import numpy as np

QM = ["q:mu", "q:top1", "q:rk1", "q:rk4", "q:rk16", "q:rk64", "q:dense", "p:rk1", "p:rk64", "p:dense"]


def mtype(name):
    return re.search(r"(\w+_proj)\[", name).group(1)


def part1(path):
    d = json.load(open(path))
    by = defaultdict(list)
    for r in d["results"]:
        by[r["module"]].append(r)
    rows = defaultdict(lambda: defaultdict(list))
    for mod, rs in by.items():
        best = lambda k: min(r[f"{k}_eval"] for r in rs)
        g = best("diag_obs") - best("dense_full")
        t = mtype(mod)
        rows[t]["gap"].append(g)
        for k in QM:
            rows[t][k].append((best("diag_obs") - best(k)) / g)
        r0 = min(rs, key=lambda r: r["delta"])
        rows[t]["cos2"].append(r0["q:geo_cos2_mu_top"])
        rows[t]["cos2_df"].append(r0["cos2_mu_top_whitened_dense_full_Q"])
        rows[t]["lam1"].append(r0["q:geo_top_whitened_eig"])
    print(f"\n{path}  (fraction of diag_obs -> dense_full held-out gap closed; median over layers)")
    hdr = f"{'module':10s} {'gap':>6s} " + " ".join(f"{k:>7s}" for k in QM) + f" {'cos2':>5s} {'cos2df':>6s} {'λ1':>6s}"
    print(hdr)
    allr = defaultdict(list)
    for t in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]:
        if t not in rows:
            continue
        v = rows[t]
        for k, x in v.items():
            allr[k] += x
        print(f"{t:10s} {np.median(v['gap']):6.3f} " + " ".join(f"{np.median(v[k]):7.2f}" for k in QM)
              + f" {np.median(v['cos2']):5.2f} {np.median(v['cos2_df']):6.2f} {np.median(v['lam1']):6.1f}")
    print(f"{'all(mean)':10s} {np.mean(allr['gap']):6.3f} " + " ".join(f"{np.mean(allr[k]):7.2f}" for k in QM)
          + f" {np.mean(allr['cos2']):5.2f} {np.mean(allr['cos2_df']):6.2f} {np.mean(allr['lam1']):6.1f}")


P2 = [("c_median", "c_j med"), ("PR_Kbar_split", "PR(K̄)"), ("PRj_median", "PR_j"), ("trcov_vs_obs_R2", "R2 trcov~q"),
      ("kl_vs_Eg2.corr", "corr kl~Eg2"), ("kl_vs_Eg2_spearman", "sp kl~Eg2"), ("sf_median", "sf med"),
      ("sf_vs_obs_spearman", "sp sf~q"), ("mean_top1_share_obs", "top1 mean"), ("noise_top1_share_obs", "top1 noise"),
      ("e_vs_obs.corr", "corr e~q"), ("e_vs_obs.power", "power"), ("e_vs_trained.corr", "corr e~Qtr"),
      ("var_log_obs", "var log q"), ("var_log_e", "var log e"), ("e_vs_obs.resid_var", "resid var"),
      ("pred_var_log_e_median", "pred var"), ("pure_noise_2_over_PR", "2/PR"), ("momentum_signal_frac_median", "sf_m"),
      ("e_vs_Ee.corr", "corr e~Ee"), ("e_vs_Ee.resid_var", "resid e~Ee")]


def get(d, k):
    for p in k.split("."):
        if d is None or p not in d:
            return float("nan")
        d = d[p]
    return d


def part2(path):
    d = json.load(open(path))
    print(f"\n{path}  ({d['ckpt_cfg']['optimizer']}, r{d['ckpt_cfg']['lora_r']}; median over {len(d['results'])} modules)")
    for side in ("A_side", "B_side"):
        vals = {k: np.nanmedian([get(r[side], k) for r in d["results"]]) for k, _ in P2}
        print(f"  {side}: " + "  ".join(f"{lab}={vals[k]:.3g}" for k, lab in P2))


SC = [("{s}.q.corr", "corr q~s"), ("{s}.q.slope", "slope q~s"), ("{s}.trcov.slope", "slope trcov~s"),
      ("{s}.var_log_scale", "var log s"), ("{s}.q_over_scale_var_log", "var log q/s"),
      ("u_vs_q_binned.slope", "slope u~q[qbins]"), ("u_vs_q_binned.corr", "corr u~q[qbins]"),
      ("{s}.u_binned.slope", "slope u~s[sbins]"), ("{s}.u_binned.corr", "corr u~s[sbins]"),
      ("var_log_q_bins", "var log q[qbins]"), ("var_log_u_bins_q", "var log u[qbins]"),
      ("{s}.qbins_var_log_scale", "var log s[qbins]"), ("{s}.qbins_var_log_u_over_scale", "var log u/s[qbins]"),
      ("{s}.qbins_u_over_scale_vs_q.slope", "slope u/s~q[qbins]"),
      ("mean_dir_split_cos_median", "cos(a1,a2)"), ("u_neg_frac", "u<=0 frac"), ("u_over_Eg2_median", "u/Eg2"),
      ("PR_Kbar", "PR(Kbar)")]


def scales(path):
    d = json.load(open(path))
    print(f"\n{path}  ({d['ckpt_cfg']['optimizer']}, r{d['ckpt_cfg']['lora_r']}; median over {len(d['results'])} modules)")
    for side, sname in (("A_scale", "x2_loss"), ("B_scale", "d2")):
        rs = [r[side] for r in d["results"]]
        keys = [(k.format(s=sname), lab) for k, lab in SC]
        keys += [(k, k) for k in rs[0] if k.startswith("cos_Kbar") or (k.startswith("PR_") and k != "PR_Kbar")]
        vals = {k: np.nanmedian([get(r, k) if get(r, k) is not None else np.nan for r in rs]) for k, _ in keys}
        print(f"  {side} (s = {sname}): " + "  ".join(f"{lab}={vals[k]:.3g}" for k, lab in keys))


def rside(path):
    d = json.load(open(path))
    print(f"\n{path}  ({d['ckpt_cfg']['optimizer']}, r{d['ckpt_cfg']['lora_r']}; median over {len(d['results'])} modules)"
          "  corr/slope of log e_k (r-side momentum energy) on log ref")
    for side in ("A_rside", "B_rside"):
        rs = [r[side] for r in d["results"]]
        refs = [k for k in rs[0] if isinstance(rs[0][k], dict) and "corr" in rs[0][k]]
        med = lambda f: float(np.nanmedian([f(r) for r in rs]))
        line = "  ".join(f"{k}={med(lambda r: r[k]['corr']):.2f}/{med(lambda r: r[k]['slope']):.2f}" for k in refs)
        print(f"  {side}: {line}")
        print(f"     var log e={med(lambda r: r['var_log_e']):.3g}  noise var log e={med(lambda r: r['noise_var_log_e']):.3g}"
              f"  var log F={med(lambda r: r['F_KFAC']['var_log_ref']):.3g}  split corr F={med(lambda r: r['split_corr_F']):.3f}"
              f"  split corr Ksum={med(lambda r: r['split_corr_Ksum']):.3f}  cos(F,Kbar)={med(lambda r: r['cos_F_Kbar']):.3f}"
              f"  cos(F,Ksum)={med(lambda r: r['cos_F_Ksum']):.3f}  PR F={med(lambda r: r['PR_F']):.1f}  PR Kbar={med(lambda r: r['PR_Kbar']):.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part1", default="results/kron_headroom/mu_rank1_*.json")
    ap.add_argument("--part2", default="results/momentum_energy/assumptions_*.json")
    ap.add_argument("--scales", default="results/momentum_energy/scales_*.json")
    ap.add_argument("--rside", default="results/momentum_energy/rside_*.json")
    a = ap.parse_args()
    for p in sorted(glob.glob(a.part1)):
        part1(p)
    for p in sorted(glob.glob(a.part2)):
        part2(p)
    for p in sorted(glob.glob(a.scales)):
        scales(p)
    for p in sorted(glob.glob(a.rside)):
        rside(p)


if __name__ == "__main__":
    main()

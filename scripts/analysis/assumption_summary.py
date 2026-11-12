"""Summarise the assumption-probe JSONs (lora_playground/assumption_probe.py) into results/assumption_tests/summary.json.

Usage: python scripts/analysis/assumption_summary.py [results/assumption_tests]
Arms: iterate / ema (64 draws, lora_playground/assumption_probe.py) and ema2048 (2048 draws in 8 groups,
lora_playground/assumption_ema.py; its omega SEs include the error of xbar via a delete-one-group jackknife).
Per (rank, arm): T1 stable rank of the mean factor gradient and spike over noise, T2 omega, gammas, Stein N vs N,
T3 Shapiro-Wilk pass fraction, T4 step-norm CV, T5 S T m against the measured mean-path gain per unit ln S
(docs/notes/shared_step_size_central_flow.md section 6.1). Rank exponents: least-squares slope of log(value) on log r.
"""
import glob
import json
import math
import os
import sys

MEAN_PATH_GAIN = {16: 0.0053, 32: 0.0058, 64: 0.0060, 128: 0.0067, 256: 0.0075}
KEYS = ["stable_rank_mean_A_summed", "stable_rank_mean_B_summed", "stable_rank_mean_A_median",
        "stable_rank_mean_B_median", "spike_over_noise_A_summed", "spike_over_noise_B_summed",
        "spike_over_noise_A_median", "spike_over_noise_B_median", "snr_f", "omega", "omega_se", "omega_corrected",
        "omega_corrected_se", "gamma_xbar", "gamma_xbar_corrected", "gamma_zeta", "stein_N", "N", "stein_N_over_N",
        "eps0_rel_diff", "linearity_half_over_full", "shapiro_pass_frac_random", "shapiro_p_xbar_dir",
        "step_norm_cv_total", "step_norm_cv_median", "m", "m_over_N", "STm", "S", "n_draws",
        "omega_corrected_se_draws", "omega_corrected_se_groups", "snr_f_se", "m_over_N_se",
        "stable_rank_mean_A_summed_se", "stable_rank_mean_B_summed_se", "spike_over_noise_A_summed_se",
        "spike_over_noise_B_summed_se",
        # F1' (dense weight-gradient uptake) and Appendix C (normalised SGD), assumption_ema.py arms only
        "snr_f_formula", "snr_f_over_formula", "snr_weight", "uptake_mean_wmedian", "uptake_mean_wq25",
        "uptake_mean_wq75", "uptake_noise_wmedian", "uptake_noise_wq25", "uptake_noise_wq75",
        "omega_C_global", "omega_C_per_matrix", "omega_C_global_se", "omega_C_per_matrix_se", "Z_cv_global",
        "Z_cv_per_matrix_median", "check_x_vs_sBtG_rel_max", "check_identity_GJ_over_x2", "omega_se_draws",
        "omega_se_groups", "omega_corrected_se_draws", "omega_corrected_se_groups"]
EXP_KEYS = ["stable_rank_mean_A_summed", "stable_rank_mean_B_summed", "stable_rank_mean_A_median",
            "stable_rank_mean_B_median", "spike_over_noise_A_summed", "spike_over_noise_B_summed",
            "spike_over_noise_A_median", "spike_over_noise_B_median", "omega", "omega_corrected", "snr_f", "m_over_N",
            "snr_f_formula", "snr_f_over_formula", "uptake_mean_wmedian", "uptake_noise_wmedian", "omega_C_global",
            "omega_C_per_matrix", "Z_cv_global"]


SYN_KEYS = [f"{arm}_{k}{e}" for arm in ("syn", "frozen")
            for k in ("S", "N", "m_own", "m_split", "m_own_over_N", "m_split_over_N", "omega_own", "omega_split",
                      "STm_split", "STm_own") for e in ("", "_se")] + [
    "omega_gain", "omega_gain_se_draws", "n_draws", "n_t2", "c", "snr_f", "snr_f_se", "synbuf_noise_over_a2trC", "synbuf_noise_expected",
    "synbuf_mean_offset2_over_xbar2", "checkpointed_buffer", "ckpt_buffer_reset_rel", "z_invariance_rel",
    "synthetic_vs_frozen_step_rel", "groups_n_draws"]
SYN_EXP = ["syn_omega_split", "syn_omega_own", "omega_gain", "syn_m_split_over_N", "frozen_omega_split", "snr_f",
           "syn_N", "syn_m_split"]


def slope(rs, ys):
    pts = [(math.log(r), math.log(y)) for r, y in zip(rs, ys) if y is not None and y > 0]
    if len(pts) < 2:
        return None
    mx = sum(p[0] for p in pts) / len(pts); my = sum(p[1] for p in pts) / len(pts)
    return sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results/assumption_tests"
    rows = {}
    for f in sorted(glob.glob(os.path.join(d, "r*_*.json"))):
        tag = os.path.basename(f)[:-5]
        r, arm = tag.split("_", 1)
        s = json.load(open(f))["summary"]
        if arm.endswith("synbuf"):
            row = {k: s.get(k) for k in SYN_KEYS}
            row["mean_path_gain"] = MEAN_PATH_GAIN.get(int(r[1:]))
            if s.get("syn_STm_split") is not None and row["mean_path_gain"]:
                row["syn_STm_split_over_gain"] = s["syn_STm_split"] / row["mean_path_gain"]
            rows.setdefault(arm, {})[int(r[1:])] = row
            continue
        row = {k: s.get(k) for k in KEYS}
        row["mean_path_gain"] = MEAN_PATH_GAIN.get(int(r[1:]))
        row["STm_over_gain"] = s["STm"] / row["mean_path_gain"] if row["mean_path_gain"] else None
        row["step"] = s.get("step")
        rows.setdefault(arm, {})[int(r[1:])] = row
    exps = {}
    for arm, by_r in rows.items():
        for lo_hi in ((16, 128), (16, 256)):
            rs = sorted(r for r in by_r if lo_hi[0] <= r <= lo_hi[1])
            exps.setdefault(arm, {})[f"r{lo_hi[0]}-r{lo_hi[1]}"] = {
                "ranks": rs, **{k: slope(rs, [by_r[r].get(k) for r in rs])
                                for k in (SYN_EXP if arm.endswith("synbuf") else EXP_KEYS)}}
    n = sum(len(v) for v in rows.values())
    out = {"command": "python scripts/analysis/assumption_summary.py " + d, "n_json": n, "rows": rows,
           "rank_exponents": exps}
    json.dump(out, open(os.path.join(d, "summary.json"), "w"), indent=1)
    for arm, by_r in rows.items():
        if arm.endswith("synbuf"):
            print(f"== {arm}  (synthetic momentum buffer; frozen = checkpointed buffer on the same draws)")
            print("r    n    omega_split(se)  omega_own(se)    omega_gain(se)  m_split/N(se)       N      "
                  "frozen omega_split(se)  STm_split/gain  buf noise/a2trC  ckpt-buf dev2/a2trC  z-inv  reset")
            for r in sorted(by_r):
                x = {k: (float("nan") if v is None else v) for k, v in by_r[r].items()}
                cb = by_r[r].get("checkpointed_buffer") or {}
                print(f"{r:<4} {x['n_draws']:<4} {x['syn_omega_split']:.3f}({x['syn_omega_split_se']:.3f})  "
                      f"{x['syn_omega_own']:.3f}({x['syn_omega_own_se']:.3f})  {x['omega_gain']:.3f}({x['omega_gain_se_draws']:.3f})  "
                      f"{x['syn_m_split_over_N']:.5f}({x['syn_m_split_over_N_se']:.5f})  {x['syn_N']:.3f}  "
                      f"{x['frozen_omega_split']:.3f}({x['frozen_omega_split_se']:.3f})  "
                      f"{x.get('syn_STm_split_over_gain', float('nan')):.2f}  {x['synbuf_noise_over_a2trC']:.3f}/{x['synbuf_noise_expected']:.3f}  "
                      f"{cb.get('dev2_over_a2trC', float('nan')):.3f}  {x['z_invariance_rel']:.1e}  {x['ckpt_buffer_reset_rel']:.1e}")
            for rng, e in exps[arm].items():
                print(f"  exponents {rng}: " + ", ".join(f"{k}={v:+.3f}" for k, v in e.items()
                                                        if k != "ranks" and v is not None))
            continue
        print(f"== {arm}")
        print("r    srA_sum srB_sum srA_med srB_med spkA_sum spkB_sum  omega(se)        omega_c(se)      g_xbar    "
              "g_zeta    steinN/N  SWpass SWp_xbar cv_tot cv_med  STm/gain")
        for r in sorted(by_r):
            x = {k: (float("nan") if v is None else v) for k, v in by_r[r].items()}
            print(f"{r:<4} {x['stable_rank_mean_A_summed']:7.2f} {x['stable_rank_mean_B_summed']:7.2f} "
                  f"{x['stable_rank_mean_A_median']:7.2f} {x['stable_rank_mean_B_median']:7.2f} "
                  f"{x['spike_over_noise_A_summed']:8.3f} {x['spike_over_noise_B_summed']:8.3f} "
                  f"{x['omega']:.3f}({x['omega_se']:.3f})  {x['omega_corrected']:.3f}({x['omega_corrected_se']:.3f})  "
                  f"{x['gamma_xbar']:.3e} {x['gamma_zeta']:.3e} {x['stein_N_over_N']:7.3f}  "
                  f"{x['shapiro_pass_frac_random']:.2f}  {x['shapiro_p_xbar_dir']:.3f}  {x['step_norm_cv_total']:.3f} "
                  f"{x['step_norm_cv_median']:.3f}  {x['STm_over_gain']:.3f}")
        if any(by_r[r].get("snr_f_formula") is not None for r in by_r):
            print("  F1' / Appendix C:  r  n  SNR_f  SNR_f(formula)  ratio  uptake_mean wmed [q25,q75]  "
                  "uptake_noise wmed [q25,q75]  omega_C glob(se)  omega_C perm(se)  CV_Z glob/perm  x=sBtG  <G,J>/|x|^2")
            for r in sorted(by_r):
                x = {k: (float("nan") if v is None else v) for k, v in by_r[r].items()}
                idc = x["check_identity_GJ_over_x2"]
                idc = f"{min(idc):.5f}-{max(idc):.5f}" if isinstance(idc, list) else "nan"
                print(f"  {r:<4} {x['n_draws']:>5} {x['snr_f']:.4f} {x['snr_f_formula']:.4f} {x['snr_f_over_formula']:.3f}  "
                      f"{x['uptake_mean_wmedian']:.3f} [{x['uptake_mean_wq25']:.3f},{x['uptake_mean_wq75']:.3f}]  "
                      f"{x['uptake_noise_wmedian']:.3f} [{x['uptake_noise_wq25']:.3f},{x['uptake_noise_wq75']:.3f}]  "
                      f"{x['omega_C_global']:.3f}({x['omega_C_global_se']:.3f})  "
                      f"{x['omega_C_per_matrix']:.3f}({x['omega_C_per_matrix_se']:.3f})  "
                      f"{x['Z_cv_global']:.4f}/{x['Z_cv_per_matrix_median']:.4f}  {x['check_x_vs_sBtG_rel_max']:.1e}  {idc}")
        for rng, e in exps[arm].items():
            print(f"  exponents {rng}: " + ", ".join(f"{k}={v:+.3f}" for k, v in e.items()
                                                    if k != "ranks" and v is not None))
    print(f"n_json = {n}")


if __name__ == "__main__":
    main()

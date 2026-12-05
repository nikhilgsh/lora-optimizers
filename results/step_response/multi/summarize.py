"""Summarize the multi-checkpoint mean-cross probes: per rank and momentum mode, mean and standard error over the
8 checkpoints (steps 2020..2160) of m/N = cross_mean/cross_cov, and the means of N = -cross_cov/S and
m = -cross_mean/S (S = median_rms_step); then least-squares slopes in log r of the across-checkpoint means
over r16-r128 and r16-r256 (null when a mean is not positive).
Usage: python results/step_response/multi/summarize.py   (writes results/step_response/multi/summary.json)"""
import glob
import json
import os

import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
RANKS = [16, 32, 64, 128, 256]
STEPS = list(range(2020, 2161, 20))


def slope(rs, ys):
    rs, ys = np.asarray(rs, float), np.asarray(ys, float)
    if len(rs) < 2 or np.any(~np.isfinite(ys)) or np.any(ys <= 0):
        return None
    return float(np.polyfit(np.log(rs), np.log(ys), 1)[0])


out = {"steps": STEPS, "ranks": {}, "exponents": {}}
for r in RANKS:
    files = sorted(glob.glob(f"{D}/mean_r{r}_s*.json"))
    row = {"n_probes": len(files), "files": [os.path.basename(f) for f in files]}
    for mode in ("checkpointed", "off"):
        recs = [next(x for x in json.load(open(f)) if x["momentum"] == mode) for f in files]
        ratio = np.array([x["cross_mean"] / x["cross_cov"] for x in recs])
        N = np.array([-x["cross_cov"] / x["median_rms_step"] for x in recs])
        m = np.array([-x["cross_mean"] / x["median_rms_step"] for x in recs])
        se = lambda a: float(a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else None
        # SNR_f: factor-space mean-gradient energy (bias-corrected) over noise energy
        snr = np.array([(x["grad_mean2"] - x["grad_noise2"] / x["n_draws"]) / x["grad_noise2"] for x in recs])
        rho = ratio / snr
        row[mode] = {"m_over_N_mean": float(ratio.mean()), "m_over_N_se": se(ratio),
                     "N_mean": float(N.mean()), "N_se": se(N), "m_mean": float(m.mean()), "m_se": se(m),
                     "SNR_f_mean": float(snr.mean()), "SNR_f_se": se(snr),
                     "m_over_N_over_SNR_f_mean": float(rho.mean()), "m_over_N_over_SNR_f_se": se(rho),
                     "SNR_f_per_ckpt": snr.tolist(),
                     "m_over_N_per_ckpt": ratio.tolist(), "n_draws": [x["n_draws"] for x in recs]}
    out["ranks"][str(r)] = row
for mode in ("checkpointed", "off"):
    ex = {}
    for name, rmax in (("r16_r128", 128), ("r16_r256", 256)):
        rs = [r for r in RANKS if r <= rmax and out["ranks"][str(r)]["n_probes"] > 0]
        g = lambda k: [out["ranks"][str(r)][mode][k] for r in rs]
        ex[name] = {"ranks": rs, "m": slope(rs, g("m_mean")), "N": slope(rs, g("N_mean")),
                    "m_over_N": slope(rs, g("m_over_N_mean")), "SNR_f": slope(rs, g("SNR_f_mean")),
                    "m_over_N_over_SNR_f": slope(rs, g("m_over_N_over_SNR_f_mean"))}
    out["exponents"][mode] = ex
json.dump(out, open(f"{D}/summary.json", "w"), indent=1)
for r in RANKS:
    row = out["ranks"][str(r)]
    for mode in ("checkpointed", "off"):
        x = row[mode]
        print(f"r{r:<4d} n={row['n_probes']} {mode:12s} m/N={x['m_over_N_mean']:+.4e}±{x['m_over_N_se'] or 0:.1e}"
              f"  N={x['N_mean']:.4e}  m={x['m_mean']:+.4e}  SNR_f={x['SNR_f_mean']:.4e}±{x['SNR_f_se'] or 0:.1e}"
              f"  (m/N)/SNR_f={x['m_over_N_over_SNR_f_mean']:+.4e}±{x['m_over_N_over_SNR_f_se'] or 0:.1e}")
print(json.dumps(out["exponents"], indent=1))

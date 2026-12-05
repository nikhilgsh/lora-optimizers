"""Flip-flop read-out: lag-1 autocorrelation of the mode coordinates of the 40 saved steps (modes_wrap.py output)
against the toy curve (toy_rho1.json + toy_rho1_ext.json), plus the random-direction control and the replay check.
Columns:
  z/zc      Ritz value of s P_eff^1/2 G P_eff^1/2 (mean map, b_seq = 61.6) over z_c = 13.57
  res       Ritz residual |H v - z v| / z
  rho1      lag-1 autocorrelation of x_{i,t} (direct form), t = 1..40, mean removed
  se_bb     moving-block bootstrap SE (block 5, 4000 resamples); se_B = Bartlett SE sqrt((1 + 2 sum_{k<=5} rho_k^2)/N)
  rho1_G    the same for the G-weighted form
  agree     |x_direct - x_G| / |x_direct| over the 40 steps
  rms/sig   rms_t x_i over sigma_rand = rms over (w, t) of the random-direction coordinates (per-mode step scale)
  toy       toy rho1 interpolated at z/zc (linear in z/zc; below 0.3 linear to the toy's 0 point is NOT assumed: blank)"""
import json
import os
import re
import sys

import numpy as np
import torch

O = os.path.dirname(os.path.abspath(__file__))
R = "/mnt/home/nghosh/lora"


def rho(x, k=1):
    x = np.asarray(x, float) - np.mean(x)
    return float((x[k:] * x[:-k]).sum() / (x * x).sum())


def se_block(x, B=4000, L=5, seed=0):
    x = np.asarray(x, float); n = len(x); g = np.random.default_rng(seed)
    nb = int(np.ceil(n / L)); out = []
    for _ in range(B):
        st = g.integers(0, n - L + 1, nb)
        y = np.concatenate([x[s:s + L] for s in st])[:n]
        out.append(rho(y))
    return float(np.std(out))


def se_bartlett(x, K=5):
    n = len(x)
    return float(np.sqrt((1 + 2 * sum(rho(x, k) ** 2 for k in range(1, K + 1))) / n))


toy = []
for f in ("toy_rho1.json", "toy_rho1_ext.json"):
    p = os.path.join(O, f)
    if os.path.exists(p):
        toy += json.load(open(p))["rows"]
toy = sorted(toy, key=lambda r: r["ratio"])
tz = np.array([r["ratio"] for r in toy]); tr = np.array([r["rho1"] for r in toy])
ts = np.array([r["step_ratio"] for r in toy])


def toy_at(z):
    return float(np.interp(z, tz, tr)) if tz[0] <= z <= tz[-1] else float("nan")


def toy_step_at(z):
    return float(np.interp(z, tz, ts)) if tz[0] <= z <= tz[-1] else float("nan")


def parent_loss(arm, step):
    """train_loss at `step` in the parent run (results/long_pair/<arm>.out, the original long_pair run)."""
    import glob
    for f in [f"{R}/results/long_pair/{arm}.out"]:
        for line in open(f):
            if '"event": "train_step"' in line and f'"step": {step},' in line:
                return json.loads(line)["train_loss"], f
    return None, None


def cont_loss(arm, step):
    for line in open(f"{O}/logs/{arm}.cont.out"):
        if '"event": "train_step"' in line and f'"step": {step},' in line:
            return json.loads(line)["train_loss"]


summary = {}
for arm in ("lin_cand_lr0.12", "lin_cand_l1_lr0.12"):
    p = os.path.join(O, f"{arm}_modes.pt")
    if not os.path.exists(p):
        print(arm, "no modes"); continue
    d = torch.load(p, weights_only=False)
    xd, xg, yr = d["x_direct"].numpy(), d["x_gweighted"].numpy(), d["y_random"].numpy()
    sig = float(np.sqrt((yr ** 2).mean()))
    print(f"\n== {arm}: z_c {d['thr']:.2f}, n_noise {d['n_noise']}, b_seq {d.get('b_seq', 'n/a')}, dim {d['dim']}, "
          f"Lanczos {d['lanczos_iters']}; checks: K^-T relerr {d['kinvT_relerr']:.1e}, M^-1 relerr {d['Minv_relerr']:.1e}, "
          f"first step vs continuation relerr {d['first_step_vs_continuation_relerr']:.1e}, fit resid max {d['fit_resid_max']:.1e}")
    for s in (2001, 2010, 2040):
        pl, pf = parent_loss(arm, s); cl = cont_loss(arm, s)
        print(f"  train_loss step {s}: continuation {cl} parent {pl} ({os.path.basename(pf) if pf else '-'})")
    print("i  z/zc   res     rho1   se_bb  se_B   rho1_G  agree  rms/sig  toy_rho1  toy_step")
    rows = []
    for i in range(xd.shape[0]):
        z = d["z_over_zc"][i]; x = xd[i]
        r = dict(i=i, z_over_zc=z, resid=d["ritz_resid"][i] / d["z"][i], rho1=rho(x), se_bb=se_block(x),
                 se_B=se_bartlett(x), rho1_G=rho(xg[i]),
                 agree=float(np.linalg.norm(x - xg[i]) / np.linalg.norm(x)),
                 rms_over_sig=float(np.sqrt((x ** 2).mean()) / sig), toy=toy_at(z), toy_step=toy_step_at(z))
        rows.append(r)
        print(f"{i:2d} {z:5.2f}  {r['resid']:.1e}  {r['rho1']:+.3f}  {r['se_bb']:.3f}  {r['se_B']:.3f}  {r['rho1_G']:+.3f}"
              f"  {r['agree']:.1e}  {r['rms_over_sig']:6.2f}  {r['toy']:+.3f}  {r['toy_step']:.2f}")
    rr = [rho(y) for y in yr]
    rms_r = [float(np.sqrt((y ** 2).mean()) / sig) for y in yr]
    print(f"random directions (20): rho1 mean {np.mean(rr):+.3f} sd {np.std(rr, ddof=1):.3f} "
          f"[min {np.min(rr):+.3f}, max {np.max(rr):+.3f}]; rms/sig mean {np.mean(rms_r):.2f}")
    zr = np.array([r["z_over_zc"] for r in rows]); r1 = np.array([r["rho1"] for r in rows])
    slope = float(np.polyfit(zr, r1, 1)[0]); cc = float(np.corrcoef(zr, r1)[0, 1])
    print(f"rho1 vs z/zc over the 20 modes: slope {slope:+.3f}, Pearson r {cc:+.3f}; top-mode mean rho1 "
          f"(z/zc > 1: {np.mean(r1[zr > 1]) if (zr > 1).any() else float('nan'):+.3f}, n={(zr > 1).sum()})")
    summary[arm] = {"modes": rows, "random_rho1": rr, "random_rms_over_sig": rms_r, "sigma_rand": sig,
                    "slope_rho1_vs_z": slope, "pearson": cc,
                    "checks": {k: d[k] for k in ("kinvT_relerr", "Minv_relerr", "first_step_vs_continuation_relerr",
                                                 "fit_resid_max", "top_rayleigh_recheck", "top_resid_recheck",
                                                 "ritz_orth_err")}}
    dc = os.path.join(O, f"{arm}_dcheck.json")
    if os.path.exists(dc):
        print("D check:", json.load(open(dc)))
json.dump(summary, open(os.path.join(O, "summary.json"), "w"), indent=1)

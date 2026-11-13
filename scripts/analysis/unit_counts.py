"""Units occupied by the mean and by the noise of the factor gradient, per factor block, at one rank (Appendix D.2 of
docs/notes/sstar_rank_invariance.md), and the prediction of (14) for the selectivity omega.

From the saved omega-probe groups (lora_playground/assumption_ema.py accum) this calls assumption_ema._t1_and_cross,
which gives per block (A side and B side of every adapted matrix) the eigenvalues of the unbiased Gram of the mean
factor gradient (eig_mean) and of its noise (eig_noise). Per block:
  d_mu    = (sum m_j)^2 / sum m_j^2         over eig_mean clipped at 0     units occupied by the mean
  d_sigma = (sum n_j)^2 / sum n_j^2         over eig_noise                  units occupied by the noise
  SNR_z   = tr_mean / (s tr_noise),  s = c^2 + beta1^4 (1-beta1)/(1+beta1)  (noise of the Nesterov input z, D.1)
  q       = (d_sigma / d_mu) SNR_z                                          signal-to-noise per unit of the mean
Two-level profile of (14): on the mean's units the gain is (mu^2 + sigma^2)^-1/2 with mu^2 = tr_mean/d_mu and
sigma^2 = s tr_noise/d_sigma; on the remaining noise units it is sigma^-1. Blocks are pooled with the weights of (13):
gamma(xbar) weighted by tr_mean, tr(QK)/trQ by tr_noise. omega_14 = G / c with c = (1-beta1)(1+beta1).

Usage: python scripts/analysis/unit_counts.py --groups <dir with group*.pt> --out <json> [--beta1 0.9]
"""
import argparse
import glob
import json
import math
import os

import torch

from lora_playground.assumption_ema import _t1_and_cross


def pr(v):
    v = [max(x, 0.0) for x in v]
    s2 = sum(x * x for x in v)
    return (sum(v) ** 2 / s2) if s2 > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--beta1", type=float, default=0.9)
    a = ap.parse_args()
    b1 = a.beta1
    c = (1 - b1) * (1 + b1)
    s_noise = c * c + b1 ** 4 * (1 - b1) / (1 + b1)
    files = sorted(glob.glob(os.path.join(a.groups, "group*.pt")))
    gs = [torch.load(f, map_location="cpu", mmap=True, weights_only=False) for f in files]
    print(f"loaded {len(gs)} groups", flush=True)
    _, per = _t1_and_cross(gs, 2000)
    blocks = []
    num_mu = den_mu = num_sig = den_sig = 0.0
    for p in per:
        for t in ("A", "B"):
            b = p[t]
            trm, trn = max(b["tr_mean"], 0.0), b["tr_noise"]
            dmu, dsig = pr(b["eig_mean"]), pr(b["eig_noise"])
            snrz = trm / (s_noise * trn)
            q = (dsig / dmu) * snrz if dmu > 0 else float("nan")
            blocks.append({"name": p["name"], "side": t, "r": b["r"], "tr_mean": trm, "tr_noise": trn,
                           "d_mu": dmu, "d_sigma": dsig, "SNR_z": snrz, "q": q})
            if trm <= 0 or not math.isfinite(dmu):
                continue
            mu2, sig2 = trm / dmu, s_noise * trn / dsig
            k_mu, k_0 = (mu2 + sig2) ** -0.5, sig2 ** -0.5
            f = min(dmu / dsig, 1.0)
            num_mu += trm * k_mu; den_mu += trm
            num_sig += trn * (f * k_mu + (1 - f) * k_0); den_sig += trn
    G = (num_mu / den_mu) / (num_sig / den_sig)
    W = sum(x["tr_mean"] for x in blocks)
    pooled = {"d_mu_meanweighted": sum(x["tr_mean"] * x["d_mu"] for x in blocks if math.isfinite(x["d_mu"])) / W,
              "d_sigma_meanweighted": sum(x["tr_mean"] * x["d_sigma"] for x in blocks) / W,
              "q_meanweighted": sum(x["tr_mean"] * x["q"] for x in blocks if math.isfinite(x["q"])) / W,
              "SNR_z_pooled": W / (s_noise * sum(x["tr_noise"] for x in blocks)),
              "G_14": G, "omega_14": G / c}
    json.dump({"groups": a.groups, "s_noise": s_noise, "c": c, "pooled": pooled, "blocks": blocks},
              open(a.out, "w"), indent=1)
    print("pooled", {k: round(v, 4) for k, v in pooled.items()})
    print("UNIT_COUNTS_OK", a.out)


if __name__ == "__main__":
    main()

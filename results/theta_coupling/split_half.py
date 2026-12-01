"""Split-half χ_n = κξ_marg/κξ_own for coupling.py: batches 1..k1 (snapshot <prefix>_nb2.json) vs k1+1..k2 (<prefix>.json),
from the pooled per-direction sums Σm = κ·Σa (the JSON stores κ and Σa). Per-side median over band dirs, then median
[IQR] over sides, per module and ALL. usage: python split_half.py <prefix> [<prefix> ...]"""
import json
import sys

import numpy as np

MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "ALL"]


def sums(js, key):
    p = js["per_side"][key]
    m = p["n_band"]
    a = np.array(p["xi_energy"][:m])
    return np.array(p["kxi_marg"][:m]) * a, np.array(p["kxi_own"][:m]) * a, p["module"]


def q(xs):
    xs = np.asarray(xs)
    return f"{np.median(xs):.1f} [{np.quantile(xs, .25):.1f}, {np.quantile(xs, .75):.1f}] n={len(xs)}"


rows = {m: ([], [], []) for m in MODS}
for pre in sys.argv[1:]:
    j1, j2 = json.load(open(pre + "_nb2.json")), json.load(open(pre + ".json"))
    print(f"{pre}: halves = batches 1..{j1['n_batches']} vs {j1['n_batches'] + 1}..{j2['n_batches']}")
    for key in j2["per_side"]:
        m1, o1, mod = sums(j1, key)
        m2, o2, _ = sums(j2, key)
        h1, h2, al = np.median(m1 / o1), np.median((m2 - m1) / (o2 - o1)), np.median(m2 / o2)
        for g in (mod, "ALL"):
            rows[g][0].append(h1)
            rows[g][1].append(h2)
            rows[g][2].append(al)
for m in MODS:
    h1, h2, al = rows[m]
    if h1:
        print(f"  {m:9s} half1 {q(h1)} | half2 {q(h2)} | all {q(al)} | half2/half1 of medians "
              f"{np.median(h2) / np.median(h1):.2f}")

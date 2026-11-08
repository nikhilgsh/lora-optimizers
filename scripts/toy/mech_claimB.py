"""Claim-B decomposition at the loss-optimal grid rate, last half of the run (results/toy/mech/pq*.json):
p = P/S (first-order gain per unit step) = gnorm * cos (+ cubic corrections), q2 = 2Q/S^2 (cost per unit S^2) ~ kappa,
Svert = P S / (2Q) = p / q2 (per-step vertex, S units). Also Svert in the small-rate limit (mean over the 3 lowest rates).
Usage: python mech_claimB.py <pq.json> [<pq.json> ...]"""
import json, sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__file__))
from mech_pq_readout import window

for f in sys.argv[1:]:
    j = json.load(open(f)); T = j["args"]["steps"]; print(f"== {f}")
    print("   r    S*        eta*      | at grid-best rate: p=P/S   q2=2Q/S^2  Svert    gnorm  cos      kappa  | Svert(3 lowest rates)")
    for r, rr in j["res"].items():
        v = rr[str(T)]; m = window(rr, T, 5, 10); L = np.array(v["loss"]); i = int(np.nanargmin(L))
        p, q2 = m["P"] / m["S"], 2 * m["Q"] / m["S"] ** 2
        print(f"{r:>4} {v['S_star']:.3e} {v['eta_star']:.3e} | {p[i]:.3e} {q2[i]:.3e} {p[i] / q2[i]:.3e} {m['gnorm'][i]:.3f} {m['cos'][i]:.5f}"
              f" {m['kappa'][i]:.3f} | {np.mean(p[:3] / q2[:3]):.3e}")

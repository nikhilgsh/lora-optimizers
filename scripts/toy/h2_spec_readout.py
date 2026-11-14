"""Print `toy.py nonlinear_h2 --spec` curvatures around eta* per rank: kU (own step dir, own state), kU_base (own dir at
BA=0: direction varies, state fixed), kRr/kRf (fixed rank-r / full-rank random dir at own state: state varies), lmax
fields if present. Usage: h2_spec_readout.py <json> [...]"""
import json, sys
import numpy as np
for f in sys.argv[1:]:
    j = json.load(open(f)); lrs = np.array(j["lrs"])
    for r, v in j["res"].items():
        s = v.get("spec", {}); i = v["i_best"]; sl = slice(max(0, i - 6), i + 9, 2)
        print(f.split("/")[-1], "r" + r, "eta/eta*", " ".join(f"{y:.3g}" for y in lrs[sl] / v["eta_star"]))
        for k in s:
            if not k.endswith("h0.1"):
                print(f"  {k:12s}", " ".join(f"{y:.3g}" for y in np.array(s[k], float)[sl]))
        print(f"  {'kappa':12s}", " ".join(f"{y:.3g}" for y in np.array(v["kappa"])[sl]))

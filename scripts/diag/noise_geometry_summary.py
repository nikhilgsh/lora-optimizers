"""Tables from scripts/diag/noise_geometry.py output: python scripts/diag/noise_geometry_summary.py <json>"""
import json
import sys

import numpy as np


def main():
    d = json.load(open(sys.argv[1]))
    Bs = [int(x) for x in d["args"]["Bs"].split(",")]
    print(f"N_g = {d['N_g']}, eval draws per B = {d['args']['n_eval']}")
    print("\nEuclidean (raw) B_l2 = tr C / |∇L|²:", {B: round(d["euclid"][str(B)]["B_l2"], 1) for B in Bs})
    print("\nB. aggregate noise scale per geometry (sum over factors)")
    print("geom     | " + " | ".join(f"B_S1@{B}" for B in Bs) + " | " + " | ".join(f"B_dir@{B}" for B in Bs)
          + " | B_l2cond@16 | ḡ-noise/signal@16")
    for g, r in d["geoms"].items():
        ag = r["agg"]
        print(f"{g:8s} | " + " | ".join(f"{ag[str(B)]['B_S1']:.1f}" for B in Bs) + " | "
              + " | ".join(f"{ag[str(B)]['B_dir']:.1f}" for B in Bs)
              + f" | {ag[str(Bs[0])]['B_l2_conditioned']:.1f} | {ag[str(Bs[0])]['noise1024_over_signal']:.3f}")
    print("\nB_S1 per module type (median over layers, B = 16 estimate)")
    types = sorted(next(iter(d["geoms"].values()))["bytype"])
    print("type     " + " ".join(f"{g:>9s}" for g in d["geoms"]))
    for t in types:
        print(f"{t:8s} " + " ".join(f"{d['geoms'][g]['bytype'][t][str(Bs[0])]:9.1f}" for g in d["geoms"]))
    for g, r in d["geoms"].items():
        if "modes" not in r:
            continue
        print(f"\nC. {g}: top modes of H̃ (Lanczos m = {r['lanczos_m']}), kernel ratio {r['kernel_ratio_max']:.1e}")
        print("i  h̃        h̃(prefix)  c̃         CNR=h̃²/c̃   h̃/c̃      g̃=<ḡ,u>   " + " ".join(f"c̃@{B}" for B in Bs))
        for m in r["modes"][:16]:
            hp = m["h_prefix"]
            print(f"{m['i']:<2d} {m['h']:<9.4g} {hp if hp is None else round(hp, 4)!s:<10} {m['c']:<9.3g} "
                  f"{m['CNR']:<11.4g} {m['h_over_c']:<9.3g} {m['g_signal']:<9.3g} "
                  + " ".join(f"{m['c_B' + str(B)]:.3g}" for B in Bs))
        h = np.array([m["h"] for m in r["modes"]])
        c = np.array([m["c"] for m in r["modes"]])
        rk = lambda x: np.argsort(np.argsort(x))
        sp = np.corrcoef(rk(h), rk(h / c))[0, 1]
        print(f"   Spearman(h̃, h̃/c̃) over the top {len(h)} modes: {sp:.2f}")


if __name__ == "__main__":
    main()

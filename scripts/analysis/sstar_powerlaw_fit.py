"""Fit the power-law model of lora_playground/sstar_powerlaw.py and write the result
(docs/notes/sstar_rank_invariance.md, notebooks/sstar_collapse.ipynb).

Usage: python scripts/analysis/sstar_powerlaw_fit.py [--out results/real_river/sstar_powerlaw_fit.json]
"""
import argparse
import json

import numpy as np

from lora_playground import sstar_powerlaw as sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/real_river/sstar_powerlaw_fit.json")
    a = ap.parse_args()
    grid = sp.observed_grid()
    observed = {r: sp.parabola_sstar(S, L)[0] for r, (S, L) in grid.items()}
    out = dict(observed_sstar=observed, llama=sp.fit(sp.llama_parts()), qwen=sp.fit(sp.qwen_parts()))
    rr = np.log(list(observed)); out["observed_exponent"] = float(np.polyfit(rr, np.log(list(observed.values())), 1)[0])
    print("observed S*: " + "  ".join(f"r{r} {s:.4f}" for r, s in observed.items()) + f"   exponent {out['observed_exponent']:+.3f}")
    for k in ("llama", "qwen"):
        f = out[k]
        print(f"{k}: alpha {f['alpha']:+.3f} nu {f['nu']:.3f} beta {f['beta']:+.3f} kappa {f['kappa']:.3f}  "
              f"exponent {f['exponent']:+.3f}  rms lnF {f['rms_lnF']:.3f} rms Lbar {f['rms_Lbar']:.5f}")
        print("   model S*: " + "  ".join(f"r{r} {s:.4f}" for r, s in f["sstar"].items()))
        print("   per rank: " + "  ".join(f"r{r} nu {v['nu']:.2f} kappa {v['kappa']:.2f}" for r, v in f["per_rank"].items()))
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"SSTAR_POWERLAW_FIT_OK {a.out}")


if __name__ == "__main__":
    main()

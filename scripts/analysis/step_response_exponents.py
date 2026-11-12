"""Rank exponents of the step-response quantities in docs/notes/sstar_rank_invariance.md §3.4-3.6.

Reads the step-response probe (lora_playground/update_noise.py; results/step_response/resp_r*.json) and the
tangent-noise probe (scripts/analysis/tangent_noise_spectrum.py; results/tangent_noise/r*_hi.json), both on
Qwen2.5-0.5B. All step quantities are in units of the step size S (median per-matrix Frobenius norm of the
merged step), so they describe u = -dw/S:

  N     = E<xi, du>        -cross_cov / S       noise as seen through the step response
  Q     = E||du||^2        total_noise^2 / S^2  noise energy of the step
  M     = ||E u||^2        (E||u||^2 - Q)       mean (signal) energy of the step
  trC   = E||P_T xi||^2    sigma2               gradient noise in the adapter subspace
  G     = ||P_T gbar||^2   signal2              mean-gradient energy in the adapter subspace
  rho_xi^2 = N^2 / (Q trC)                      only its rank exponent is meaningful: the two probes use
                                                different checkpoints and batch sizes

Exponents are least-squares slopes in log r over r16-r128; r256 is excluded because Qwen2.5-0.5B's key and
value projections are 128 wide, so the subspace dimension stops growing with r there.

Usage: python scripts/analysis/step_response_exponents.py [--momentum checkpointed|off]
"""
import argparse
import json

import numpy as np

RANKS = (16, 32, 64, 128)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--momentum", default="checkpointed", choices=("checkpointed", "off"))
    a = ap.parse_args()
    q = {k: [] for k in ("N", "Q", "M", "trC", "G")}
    for r in RANKS:
        rec = next(x for x in json.load(open(f"results/step_response/resp_r{r}.json")) if x["momentum"] == a.momentum)
        S = rec["median_rms_step"]
        Q = rec["total_noise"] ** 2 / S ** 2
        q["N"].append(-rec["cross_cov"] / S)
        q["Q"].append(Q)
        q["M"].append(rec["total_rms_step"] ** 2 / S ** 2 - Q)
        t = json.load(open(f"results/tangent_noise/r{r}_hi.json"))
        q["trC"].append(t["sigma2"])
        q["G"].append(t["signal2"])
    q = {k: np.array(v) for k, v in q.items()}
    q["rho_xi2"] = q["N"] ** 2 / (q["Q"] * q["trC"])
    lr = np.log(RANKS)
    for k, v in q.items():
        print(f"{k:8s} " + "  ".join(f"r{r} {x:.4g}" for r, x in zip(RANKS, v)) + f"   exponent {np.polyfit(lr, np.log(v), 1)[0]:+.3f}")
    print("STEP_RESPONSE_EXPONENTS_OK")


if __name__ == "__main__":
    main()

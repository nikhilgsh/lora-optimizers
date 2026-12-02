"""results/polon_spectra/extract_polon.py with the theta-ladder rules added: "th<theta>" = polon's U, K (rank-k X) with
the d-side Dinv = rdinv(q, theta) (polon_d8 is th1e-08; polon / cand is th = the run's delta 1e-4).
usage: as extract_polon.py (PYTHONPATH = its worktree, LORA_SHARP_BSEQ set). Extra rule names are passed in --rules.
"""
# SPLIT: n/a, same pipeline and sample split as extract_polon.py (noise batches for side moments; selects no directions here)
import runpy
import sys

from lora_playground import applied_metric as am
from lora_playground import metric_score as ms

EP = "/mnt/home/nghosh/lora/results/polon_spectra/extract_polon.py"


def mk(th):
    def rule(state, idx, s):
        f = am.side(state.ck, idx, s, "cand", dev=state.dev, dtype=state.dtype)   # patched to polon_side at call time
        q = state.ck.ps[idx]["Q" if s == "A" else "P"].to(state.dev, state.dtype)
        return ms.Metric(am.rdinv(q, th), f["U"], f["lam"], info={"l": 1.0, "delta": th})
    return rule


for a in sys.argv:
    for R in a.split(","):
        if R.startswith("th"):
            ms.RULES[R] = mk(float(R[2:]))
sys.argv = [EP] + sys.argv[1:]
runpy.run_path(EP, run_name="__main__")

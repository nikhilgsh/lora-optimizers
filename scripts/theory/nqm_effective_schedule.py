"""NQM (scripts/theory/nqm_protocol.py, protocol A: fixed tokens, linear decay, lr tuned per (p, B)) driven by the
EFFECTIVE schedule each LoRA magnitude rule realizes in the LLM.

Hypothesis (docs/notes/lora_effective_schedule.md): a step rule sets the merged step ||U_t|| = eta_t * rho_t, where
rho_t = ||U_t|| / eta_t is logged by the trainer as merged_tangent_over_lr_median every 100 steps. The merged rule has
rho = 1. The standard polar rule's rho falls (faster-than-linear decay), DiMuon's rises (slower). Only the SHAPE
rho_t / rho_0 matters here (the level is absorbed by the lr tuning).

For each arm the per-step lr multiplier is m_k = (1 - k/T) * rho(k/T) / rho(0), with rho read from the LLM run at the
tuned lr for that (optimizer, batch) and linearly interpolated in k/T (held at its first logged value before it).

    python scripts/theory/nqm_effective_schedule.py --out results/nqm_protocol/effsched.json
"""
import argparse
import json
import re

import numpy as np
import torch

from ml_utils.rootdir import setup_root
from nqm_protocol import PS, Problem, spectrum, tune

ROOT = setup_root(__file__)

RUNS = {  # (optimizer, batch) -> task log at the tuned lr (results/alignment/llm_batch_penalty.json)
    ("nys", 16): ("logs/lowrank_linear_llama32_openmath_r256_k256/run_info/logs", 0.055),
    ("nys", 128): ("logs/bsz_lowrank_lin0_k256_llama32_openmath_r256_b128_ext/run_info/logs", 0.1),
    ("polora", 16): ("logs/rebuttal_lin0_polora_llama32_openmath_r256/run_info/logs", 0.055),
    ("polora", 128): ("logs/bsz_kldiag_lin0_llama32_openmath_r256_b128/run_info/logs", 0.1),
    ("dimuon", 16): ("logs/lin0_dimuon_llama32_openmath_r256/run_info/logs", 0.003),
    ("dimuon", 128): ("logs/bsz_dimuon_lin0_llama32_openmath_r256_b128/run_info/logs", 0.01),
}
T_LLM = {16: 9000, 128: 1125}


def rho_trace(d, lr, B):
    import glob
    for f in sorted(glob.glob(f"{ROOT}/{d}/log_*.out")):
        txt = open(f).read()
        m = re.search(r'"lr": ([0-9.e-]+)', txt)
        if m and abs(float(m.group(1)) - lr) < 1e-9:
            steps, vals = [], []
            for line in txt.splitlines():
                if '"merged_tangent_over_lr_median"' in line and "{" in line:
                    try:
                        e = json.loads(line[line.index("{"):])
                    except ValueError:
                        continue
                    steps.append(int(e["step"]))
                    vals.append(float(e["merged_tangent_over_lr_median"]))
            assert vals, f
            x = np.array(steps, float) / T_LLM[B]
            v = np.array(vals) / vals[0]
            return x, v
    raise FileNotFoundError(f"{d} lr={lr}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/nqm_protocol/effsched.json")
    ap.add_argument("--a", type=float, default=1.5)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--B0s", default="1024,16384")
    ap.add_argument("--T16", type=int, default=9000)
    ap.add_argument("--nlr", type=int, default=81)
    a_ = ap.parse_args()
    lrs = np.logspace(-5, np.log10(1.98), a_.nlr)
    sp = spectrum(a_.a, a_.beta, 10000, 100)
    traces = {k: rho_trace(d, lr, k[1]) for k, (d, lr) in RUNS.items()}
    out = dict(a=a_.a, beta=a_.beta, T16=a_.T16, traces={f"{k[0]}_B{k[1]}": [list(map(float, v)) for v in tr]
                                                       for k, tr in traces.items()}, res=[])
    for B0 in [float(x) for x in a_.B0s.split(",")]:
        s = B0 * 2 * sp["sum_hz"] / sp["sum_h"]
        for B in (16, 128):
            T = 16 * a_.T16 // B
            pr = Problem(sp, s, B, lrs)
            for arm in ("flat", "nys", "polora", "dimuon"):
                if arm == "flat":
                    rho = np.ones(T)
                else:
                    x, v = traces[(arm, B)]
                    rho = np.interp(np.arange(T) / T, x, v, left=v[0], right=v[-1])
                zb = pr.z0.expand_as(pr.lam).clone()
                zn = torch.zeros_like(zb)
                for k in range(T):
                    e = pr.lrs * (1 - k / T) * float(rho[k])
                    r = (1 - e * pr.lam) ** 2
                    zb = r * zb
                    zn = r * zn + e * e * pr.q
                L = (zb + zn).sum(-1)
                for pi, t in enumerate(tune(L, lrs)):
                    out["res"].append(dict(B0=B0, B=B, arm=arm, p=PS[pi], **t))
    json.dump(out, open(a_.out, "w"), indent=1)
    for B0 in sorted({r["B0"] for r in out["res"]}):
        print(f"B0={B0:g}")
        for p in PS:
            row = []
            for arm in ("flat", "nys", "polora", "dimuon"):
                L = {r["B"]: r for r in out["res"] if r["B0"] == B0 and r["p"] == p and r["arm"] == arm}
                pen = (L[128]["L"] - L[16]["L"]) / L[16]["L"]
                edge = "E" if (L[16]["edge"] or L[128]["edge"]) else ""
                row.append(f"{arm}: L16={L[16]['L']:.5f} L128={L[128]['L']:.5f} pen={100*pen:+.2f}%{edge}")
            print(f"  p={p}: " + " | ".join(row))


if __name__ == "__main__":
    main()

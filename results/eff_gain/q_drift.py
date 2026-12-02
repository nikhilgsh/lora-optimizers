"""Drift of polon's diagonal statistic in the polon_seed1 checkpoints (both arms).
pair_state[i]['Q'] (A side, d_in) and ['P'] (B side, d_out): the curvature-EMA diagonals; the step's
D = x/max x + δ (CurvatureWhitenLoRA._rdinv, variant A). Per pair and side: frac(x/max x < 1e-4), frac(< 1e-6),
median x/max x, max x. Pair names come from results/eff_gain/raw/*.json (pair index order of the optimizer).
Usage: python results/eff_gain/q_drift.py
"""
import glob
import json
import re
import statistics as st

import torch

from lora_playground.checkpoint import load_optimizer_payload

CKPT = "/mnt/ceph/users/nghosh/lora_ckpt/polon_seed1"
HERE = "/mnt/home/nghosh/lora/results/eff_gain"
TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def mtype(n):
    m = re.search("|".join(TYPES), n)
    return m.group(0) if m else "other"


def main():
    names = json.load(open(sorted(glob.glob(f"{HERE}/raw/*.json"))[0]))["names"]
    rows = []
    for arm in ("polon", "d8"):
        for step in (2000, 4500, 7000, 8500):
            ps = load_optimizer_payload(f"{CKPT}/{arm}/ckpt_step{step}")["pair_state"]
            assert len(ps) == len(names)
            for i in sorted(ps):
                assert int(ps[i]["step"]) == step
                for side, key in (("A", "Q"), ("B", "P")):
                    x = ps[i][key].double()
                    r = x / x.max()
                    rows.append({"arm": arm, "step": step, "pair": names[i], "type": mtype(names[i]), "side": side,
                                 "d": x.numel(), "frac_lt_1e-4": (r < 1e-4).double().mean().item(),
                                 "frac_lt_1e-6": (r < 1e-6).double().mean().item(),
                                 "median_rel": r.median().item(), "max": x.max().item()})
    json.dump(rows, open(f"{HERE}/q_drift.json", "w"), indent=0)
    lines = ["median over the 16 layers of each per-pair statistic; x = Q (side A) or P (side B), r = x / max x",
             f"{'arm':6}{'step':>6} {'side':4}{'type':>10}{'f(r<1e-4)':>11}{'f(r<1e-6)':>11}{'med r':>10}{'max x':>11}"]
    for arm in ("polon", "d8"):
        for side in "AB":
            for t in TYPES + ["ALL"]:
                for step in (2000, 4500, 7000, 8500):
                    sel = [r for r in rows if r["arm"] == arm and r["step"] == step and r["side"] == side
                           and (t == "ALL" or r["type"] == t)]
                    m = lambda k: st.median(r[k] for r in sel)
                    lines.append(f"{arm:6}{step:>6} {side:4}{t:>10}{m('frac_lt_1e-4'):>11.4f}{m('frac_lt_1e-6'):>11.4f}"
                                 f"{m('median_rel'):>10.3g}{m('max'):>11.3g}")
    open(f"{HERE}/q_drift.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

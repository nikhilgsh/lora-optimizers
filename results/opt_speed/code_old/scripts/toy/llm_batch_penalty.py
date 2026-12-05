"""LLM batch penalty targets for the toy D: pen(opt) = (L*_128 - L*_16) / L*_16, L*_B = seed-mean final eval loss
at the best lr of the linear-decay-to-0, warmup-0, full-horizon runs (B16: 9000 steps, B128: 1125 steps, same tokens)
of the groups behind the scorecard targets (scripts/toy/toy_llm_scorecard.py LLM_GROUPS), loaded with
lora_playground.loader.load_runs (filtered on cfg['log_group']).

    python scripts/toy/llm_batch_penalty.py      # writes results/alignment/llm_batch_penalty.json
"""
import collections
import json
import os
import sys
import warnings

from ml_utils.rootdir import setup_root

ROOT = str(setup_root(__file__))
sys.path.insert(0, os.path.join(ROOT, "scripts", "toy"))   # toy scripts import as siblings, not a package
import toy_llm_scorecard as sc  # noqa: E402
from lora_playground.loader import load_runs  # noqa: E402

OPTS = ("dimuon", "nys", "polora")


def main():
    warnings.filterwarnings("ignore")
    G = {g: k for k, v in sc.LLM_GROUPS.items() if k[0] in OPTS for g in v}
    runs = load_runs(where={"log_group": list(G), "lora_r": 256})
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for cfg, hist in runs:
        opt, B = G[cfg["log_group"]]
        T = cfg["max_steps"]
        if cfg["batch_size"] * cfg["grad_accum_steps"] != B or T != sc.T_LLM[B] or cfg["warmup_steps"] != 0 \
                or not sc.linear_to_zero(cfg):
            continue
        ev = {h["step"]: h["eval_loss"] for h in hist if h.get("event") == "eval" and "eval_loss" in h}
        if T in ev:
            by[(opt, B)][cfg["lr"]].append(dict(final=ev[T], group=cfg["log_group"], seed=cfg.get("seed")))
    out = dict(source="scripts/toy/llm_batch_penalty.py", tuned={}, pen={})
    for (opt, B), g in sorted(by.items()):
        lrs = sorted(g)
        ys = [sum(r["final"] for r in g[l]) / len(g[l]) for l in lrs]
        i = min(range(len(ys)), key=lambda j: ys[j])
        out["tuned"][f"{opt}_B{B}"] = dict(L=ys[i], lr=lrs[i], interior=0 < i < len(ys) - 1,
                                          grid={str(l): [round(y, 5), len(g[l])] for l, y in zip(lrs, ys)},
                                          groups=sorted({r["group"] for l in lrs for r in g[l]}))
    for opt in OPTS:
        a, b = out["tuned"].get(f"{opt}_B16"), out["tuned"].get(f"{opt}_B128")
        if a and b:
            out["pen"][opt] = dict(pen=(b["L"] - a["L"]) / a["L"], bracketed=a["interior"] and b["interior"])
    path = os.path.join(ROOT, "results", "alignment", "llm_batch_penalty.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

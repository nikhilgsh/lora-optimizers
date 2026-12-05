"""Read the offline metric scorer's shards (branch worktree-agent-a9ff541596e3e2169, results/metric_score/<tag>/) with
its own summarize(), without writing into that worktree; print pi (one-step model progress eps g^T P g per step) per
rule and state, and save results/gap_model/scores.json.
usage: PYTHONPATH=<worktree> python results/gap_model/read_scores.py
"""
import glob
import json
import os

import torch

from lora_playground.metric_score import summarize

W = "/mnt/home/nghosh/lora/.claude/worktrees/agent-a9ff541596e3e2169/results/metric_score"
out = {}
for d in sorted(glob.glob(f"{W}/s*_*")):
    tag = os.path.basename(d)
    if len(glob.glob(f"{d}/shard*.done")) < 4:
        print(tag, "incomplete"); continue
    shards = [torch.load(p, weights_only=False) for p in sorted(glob.glob(f"{d}/shard*.pt"))]
    meta = shards[0]["meta"]
    rows = summarize(shards, ref="cand")
    out[tag] = {"step": meta["step"], "eta": meta["eta"], "lr_eff": meta["lr_eff"], "rows": {}}
    for (R, k), v in rows.items():
        keep = {kk: v[kk] for kk in ("pi", "pi_se", "pi_ratio", "pi_ratio_se", "pi_split_half_ratio", "N", "F",
                                     "F_ratio", "chi", "N_ratio") if kk in v}
        out[tag]["rows"][f"{R}/{k}"] = keep
        if "pi" in v:
            print(f"{tag:12s} {R}/{k:6s} pi {v['pi']:.4e} ± {v.get('pi_se', float('nan')):.1e}  pi/cand "
                  f"{v.get('pi_ratio', float('nan')):.4f} (split-half {v.get('pi_split_half_ratio', float('nan')):.4f})"
                  f"  F {v.get('F')}")
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scores.json"), "w"), indent=1,
          default=str)
print("SCORES_OK")

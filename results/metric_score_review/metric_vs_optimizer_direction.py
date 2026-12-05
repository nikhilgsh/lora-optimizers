"""Metric (metric_score.rule_cand / rule_l1) applied as msign(m S) Sᵀ vs the optimizer's own direction on the stored
momentum (results/common/states._reference_direction, PolarExpress fp32). CPU."""
import sys
import torch
WT = "/mnt/home/nghosh/lora/.claude/worktrees/agent-a9ff541596e3e2169"
sys.path[:0] = [WT, WT + "/results/common"]   # review-only import of the branch under review
from states import _reference_direction
from lora_playground.applied_metric import Checkpoint
from lora_playground.metric_score import ScoreState, rule_cand, rule_l1

for path, rule_name in [("/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12/ckpt250", "cand"),
                        ("/mnt/ceph/users/nghosh/lora_ckpt/long_pair/lin_cand_l1_lr0.12/ckpt_step2000", "l1")]:
    ck = Checkpoint(path)
    print(path, "cmd has level_one:", "--lowrank_track_level_one" in ck.meta["cfg_snapshot"]["command"])
    st = ScoreState(ck, dev="cpu", dtype=torch.float64)
    for idx in (0, 21, 111):
        WA_ref, WB_ref = _reference_direction(ck, idx, "main")
        for fn in (rule_cand, rule_l1):
            out = []
            for s, m, Wref in (("A", ck.ps[idx]["m_A"].double(), WA_ref), ("B", ck.ps[idx]["m_B"].double().T, WB_ref)):
                M = fn(st, idx, s)
                y = M.S(m)
                U, _, Vh = torch.linalg.svd(y, full_matrices=False)
                W = M.St(U @ Vh)
                nrm = lambda t: t / t.norm()
                out.append(f"{s}: {(nrm(W) - nrm(Wref)).norm().item():.2e}")
            print(f"  pair {idx} metric {fn.__name__} vs step(main): rel err", " ".join(out))

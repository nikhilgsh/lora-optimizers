"""On the level_one arm, the optimizer deploys λ = K (optim.py ~10986). states._reference_direction hard-codes λ = K/ℓ, so
feed it a copy of the pair state with oil := 1 to get the level_one step, and compare metric_score.rule_l1. CPU."""
import sys
import torch
WT = "/mnt/home/nghosh/lora/.claude/worktrees/agent-a9ff541596e3e2169"
sys.path[:0] = [WT, WT + "/results/common"]   # review-only import of the branch under review
from states import _reference_direction
from lora_playground.applied_metric import Checkpoint
from lora_playground.metric_score import ScoreState, rule_l1, rule_cand

ck = Checkpoint("/mnt/ceph/users/nghosh/lora_ckpt/long_pair/lin_cand_l1_lr0.12/ckpt_step2000")
st = ScoreState(ck, dev="cpu", dtype=torch.float64)
for idx in (0, 21, 111):
    orig = ck.ps[idx]
    ck.ps[idx] = {**orig, "lroil_A": torch.ones(()), "lroil_B": torch.ones(())}
    WA_ref, WB_ref = _reference_direction(ck, idx, "main")
    ck.ps[idx] = orig
    for fn in (rule_l1, rule_cand):
        out = []
        for s, m, Wref in (("A", orig["m_A"].double(), WA_ref), ("B", orig["m_B"].double().T, WB_ref)):
            M = fn(st, idx, s)
            U, _, Vh = torch.linalg.svd(M.S(m), full_matrices=False)
            W = M.St(U @ Vh)
            nrm = lambda t: t / t.norm()
            out.append(f"{s}: {(nrm(W) - nrm(Wref)).norm().item():.2e}")
        print(f"pair {idx} {fn.__name__} vs level_one step: rel err", " ".join(out), "ℓ_A", float(orig["lroil_A"]))

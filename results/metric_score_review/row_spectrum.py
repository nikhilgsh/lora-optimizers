"""Spread of the row singular values of z = m S (stored momentum, cand metric) at step 250: if σ_min/σ_max is far below
the range PolarExpress (6 steps) maps to ~1, the scorer's exact R̄^-1/2 (floor 1e-14) whitens directions the deployed
msign does not. Also the fraction of ‖msign_PE(z)‖² vs the exact polar factor. CPU."""
import sys
import torch
WT = "/mnt/home/nghosh/lora/.claude/worktrees/agent-a9ff541596e3e2169"
sys.path.insert(0, WT)   # review-only import of the branch under review
from lora_playground.applied_metric import Checkpoint
from lora_playground.metric_score import ScoreState, rule_cand
from lora_playground.optim import msign_gram_shared

for path in ["/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12/ckpt250",
             "/mnt/ceph/users/nghosh/lora_ckpt/long_pair/lin_cand_lr0.12/ckpt_step2000"]:
    ck = Checkpoint(path)
    st = ScoreState(ck, dev="cpu", dtype=torch.float64)
    print(path)
    for idx in (0, 21, 60, 111):
        for s in "AB":
            m = ck.ps[idx]["m_A"].double() if s == "A" else ck.ps[idx]["m_B"].double().T
            z = rule_cand(st, idx, s).S(m)
            U, sv, Vh = torch.linalg.svd(z, full_matrices=False)
            (o,) = msign_gram_shared((z.float().unsqueeze(0),), 6, "fp32", 1e-8)
            o = o[0].double()
            # singular values of the PolarExpress output in the exact singular basis
            pe_sv = torch.diagonal(U.T @ o @ Vh.T)
            q = sv / sv.max()
            print(f"  pair {idx}{s}: σ/σmax quantiles 1%,10%,50%: {q.quantile(0.01):.1e} {q.quantile(0.1):.1e} "
                  f"{q.quantile(0.5):.1e}; PE output sv min/median {pe_sv.min():.2f}/{pe_sv.median():.2f}; "
                  f"rel diff PE vs exact polar {(o - U @ Vh).norm() / (U @ Vh).norm():.3f}")

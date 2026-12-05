"""FROZEN reference metric for kl-lowrank-polar-lora at a checkpoint.

Load the checkpoint (parameters + optimizer state), then run the optimizer's OWN
estimator for --steps fresh minibatches (the run's batch size, rows disjoint per
--rep) with the parameters held fixed: each step is the real optimizer.step (same
curvature EMA beta, same diagonal Q/P, same Nyström sketch, same refresh rule) and the
LoRA factors are restored right after it. A final forced refresh rebases U, K on the
sketch's EMA at the end (the refresh rule alone could leave U, K up to
lowrank_refresh_every - 1 steps behind). The result is the metric the optimizer would
carry if the parameters had not moved.

Saved (torch, per (pair, side)): USED = the checkpoint's own metric (D, U, K; the one
step T+1 applies) and FROZEN = the metric after the frozen steps, both as
D = _rdinv(.)^-2 (relative-damped diagonal), U (d x k fp16), K (k). Scoring is
scripts/diag/frozen_metric_score.py.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from metric_vs_truth import run_args, used_state  # noqa: E402


def pack(st):
    return {k: (D.float(), None if U is None else U.half(), None if K is None else K.float(), nref)
            for k, (D, U, K, nref, _) in st.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--rep", type=int, default=0, help="data replicate: disjoint row blocks")
    ap.add_argument("--data_offset", type=int, default=300_000)
    ap.add_argument("--no_final_refresh", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
    from lora_playground.data import PackingCollator
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer
    from lora_playground.training_kernel import run_one_train_step

    t0 = time.time()
    dev = torch.device("cuda")
    ra, cmd = run_args(a.ckpt)
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare, model = peft.bare_model, peft.train_model
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    assert type(opt).__name__ == "LowRankCurvatureWhitenLoRA", type(opt)
    apply_checkpoint(read_checkpoint(a.ckpt), bare_model=bare, optimizer=opt)
    idx = list(range(len(opt.pairs)))
    step_T = int(opt.pair_state[0]["step"])
    used = pack(used_state(opt, idx))

    rows_per = ra.batch_size * ra.grad_accum_steps
    ds = load_from_disk(os.path.join(ra.data_dir, "train"))
    start = a.data_offset + a.rep * a.steps * rows_per
    assert start + a.steps * rows_per <= len(ds), (start, len(ds))
    ds = ds.select(range(start, start + a.steps * rows_per))
    dl = DataLoader(ds, batch_size=ra.batch_size, shuffle=False, num_workers=2, drop_last=True,
                    collate_fn=PackingCollator(seq_length=ra.max_seq_length, mask_dtype=torch.bfloat16))
    it = iter(dl)
    model.train()
    lora = [p for A, B in opt.pairs for p in (A, B)]
    saved = [p.detach().clone() for p in lora]
    nref0 = int(sum(v[3] for v in used.values()))
    for s in range(a.steps):
        _, _, it, _ = run_one_train_step(model, opt, it, dl, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=ra.max_grad_norm, device=dev)
        with torch.no_grad():
            for p, q in zip(lora, saved):
                p.copy_(q)
        if s == 0 or (s + 1) % 50 == 0:
            print(json.dumps({"event": "frozen_step", "k": s + 1, "sec": round(time.time() - t0, 1)}), flush=True)
    drift = max((p - q).abs().max().item() for p, q in zip(lora, saved))
    if not a.no_final_refresh:
        opt._lowrank_refresh(force=True)
    frozen = pack(used_state(opt, idx))
    nref1 = int(sum(v[3] for v in frozen.values()))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(dict(args=vars(a), command=cmd, step=step_T, batch_rows=rows_per, rows=(start, start + a.steps * rows_per),
                    beta=opt.curvature_beta, refresh_every=opt.lowrank_refresh_every, used=used, frozen=frozen,
                    refreshes_during=nref1 - nref0, param_drift=drift, git_commit=commit,
                    seconds=time.time() - t0), a.out)
    print(json.dumps({"event": "done", "out": a.out, "step": step_T, "refreshes": nref1 - nref0,
                      "param_drift": drift, "sec": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()

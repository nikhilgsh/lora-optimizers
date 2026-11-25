"""Can a fp32-state polon checkpoint resume into a different state layout (compact U/Ny, bf16 momentum, a smaller
oversample, core-only)? Loads the checkpoint into the production optimizer (as recorded) and into the variant, takes
one step on the same held-out gradient, forces a refresh, and reports per pair the cosine of the applied step
(dA, dB) and the subspace overlap ‖U_refᵀ U_var‖_F² / k of the refreshed bases, plus finiteness.

  python scripts/diag/resume_compact_check.py --ckpt <ckpt_step dir> --out results/timing/resume_compact.json \
      --variant "--lowrank_state compact --lowrank_refresh_core eigh --cw_momentum_dtype bf16 --lowrank_oversample 16"
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

import lora_playground.optim as optim_mod
from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
from lora_playground.data import PackingCollator


def main(argv=None):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))  # sibling script
    from perf_fixes_equiv import run_args
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer, make_parser
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", required=True, help="train.py flags appended to the checkpoint's command")
    ap.add_argument("--n_micro", type=int, default=2)
    a = ap.parse_args(argv)
    dev = torch.device("cuda")
    ra, cmd = run_args(a.ckpt)
    va = make_parser().parse_args(shlex.split(cmd)[1:] + shlex.split(a.variant))
    va.compile = False
    va.checkpoint_dir = va.resume_from = None
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare = peft.bare_model
    for p in bare.parameters():
        p.requires_grad_(False)
    ck = read_checkpoint(a.ckpt, adapter_in_memory=True)
    ds = load_from_disk(os.path.join(ra.data_dir, "train"))
    rows = ds.select(range(300_000, 300_000 + a.n_micro * ra.batch_size))
    coll = PackingCollator(seq_length=ra.max_seq_length, mask_dtype=torch.bfloat16)

    captured = []
    orig_add = optim_mod._foreach_add_cast

    def rec_add(ps, d):
        captured.append(d.detach().float().clone())
        return orig_add(ps, d)
    optim_mod._foreach_add_cast = rec_add

    def run(args):
        eff, _ = resolve_effective_optimizer(args)
        opt, _ = build_optimizer_from_args(args, bare, eff, peft.dense_targets, svd_rank)
        apply_checkpoint(ck, bare_model=bare, optimizer=opt)
        params = [p for A, B in opt.pairs for p in (A, B)]
        for p in params:
            p.grad = None
            p.requires_grad_(True)
        bare.train()
        for b in DataLoader(rows, batch_size=ra.batch_size, shuffle=False, num_workers=0, collate_fn=coll):
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                (bare(**b).loss / a.n_micro).backward()
        captured.clear()
        opt.step()
        d = torch.cat([c.flatten() for c in captured])
        opt._lowrank_refresh(force=True)
        Us = {key: opt._U(s).float().clone() for key, s in opt._lr_store.items()}
        fin = all(bool(torch.isfinite(t).all()) for s in opt._lr_store.values() for t in s.values()
                  if isinstance(t, torch.Tensor) and t.is_floating_point())
        info = {"state": opt.lowrank_state, "momentum_dtype": opt.cw_momentum_dtype,
                "oversample": opt.lowrank_oversample, "core_only": getattr(opt, "lowrank_core_only", False),
                "finite": fin}
        for p in params:
            p.requires_grad_(False)
        return d, Us, info

    d0, U0, i0 = run(ra)
    d1, U1, i1 = run(va)
    cos = (d0 @ d1 / (d0.norm() * d1.norm())).item()
    ov = []
    for key in U0:
        A, B = U0[key], U1[key]
        ov += ((A.transpose(-2, -1) @ B).square().sum((-2, -1)) / A.shape[-1]).tolist()
    rec = {"ckpt": a.ckpt, "variant": a.variant, "ref": i0, "var": i1, "step_cos_all": cos,
           "refresh_overlap_min": min(ov), "refresh_overlap_median": sorted(ov)[len(ov) // 2]}
    json.dump(rec, open(a.out, "w"), indent=1)
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()

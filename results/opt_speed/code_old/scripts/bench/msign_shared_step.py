"""Step-level effect of the shared msign routine on the Nystrom recipe: from a recipe checkpoint, one production
optimizer.step() per msign variant, all from the same restored state and the same production-batch gradient, compared
per pair with today's step (msign fp32, 8 iterations).

State: the checkpoint loaded through the production optimizer (build_optimizer_from_args + apply_checkpoint), re-read
and re-applied before every variant so each step starts from identical parameters, momenta and metric. Gradient: one
production batch (batch_size x grad_accum rows of the train split at --data_offset, past the rows the run consumed),
computed once and reused. A variant sets the optimizer's msign_precision and ns_steps (read by _polar_pair at step
time) and takes one eager step. Per pair i: dA, dB the parameter changes; reported cos(dA_v, dA_ref), cos(dB_v, dB_ref),
cos of the merged update (alpha/r)(B dA + dB A) (to first order), and ‖d_v‖/‖d_ref‖ for the merged update.
"ref_repeat" re-runs the reference to show the restore is exact (cos = 1).

Usage: python scripts/bench/msign_shared_step.py --ckpt <ckpt_step562> --out results/msign_shared/step_s562.json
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

from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
from lora_playground.data import PackingCollator
from lora_playground.utils import collect_lora_pairs_named

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "diag"))   # bootstrap: sibling script
from rside_msign_vs_gram import run_args  # noqa: E402

VARIANTS = [("ref", "fp32", 8), ("ref_repeat", "fp32", 8), ("fp32_it5", "fp32", 5), ("fp16_it5", "fp16", 5),
            ("bf16_it5", "bf16", 5), ("fp16_it6", "fp16", 6), ("fp16_it8", "fp16", 8)]


def log(**d):
    print(json.dumps(d), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_offset", type=int, default=300_000)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--data_dir", default=None, help="override the run's (relative) data_dir, e.g. from a worktree")
    a = ap.parse_args()
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer
    dev = torch.device("cuda")
    ra, cmd = run_args(a.ckpt)
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare = peft.bare_model
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    assert opt.msign == "full" and opt.polar_method == "polar_express" and opt.ns_steps == 8, (opt.ns_steps,)
    trip = collect_lora_pairs_named(bare, "default")
    params = [p for A, B, _ in trip for p in (A, B)]
    n = len(trip)
    scale = ra.lora_alpha / ra.lora_r

    def restore():
        ck = read_checkpoint(a.ckpt, adapter_in_memory=True)
        apply_checkpoint(ck, bare_model=bare, optimizer=opt)
        del ck

    restore()
    step0 = int(opt.pair_state[0]["step"])
    # one production-batch gradient
    bs = ra.batch_size * ra.grad_accum_steps
    accum = bs // a.micro
    ds = load_from_disk(os.path.join(a.data_dir or ra.data_dir, "train"))
    rows = ds.select(range(a.data_offset, a.data_offset + bs))
    coll = PackingCollator(seq_length=ra.max_seq_length, mask_dtype=torch.bfloat16)
    it = iter(DataLoader(rows, batch_size=a.micro, shuffle=False, num_workers=0, collate_fn=coll))
    for p in bare.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
        p.grad = None
    bare.train()
    t0 = time.time()
    for _ in range(accum):
        b = {k: v.to(dev) for k, v in next(it).items()}
        (bare(**b).loss / accum).backward()
    G = [p.grad.detach().clone() for p in params]
    log(event="grad", rows=bs, sec=round(time.time() - t0, 1), step=step0)
    for p in params:
        p.grad = None
        p.requires_grad_(False)

    steps = {}
    for name, prec, ns in VARIANTS:
        restore()
        opt.msign_precision, opt.ns_steps = prec, ns
        P0 = [p.detach().clone() for p in params]
        for p, g in zip(params, G):
            p.grad = g.clone()
        with torch.no_grad():
            opt.step()
        steps[name] = [(params[k].detach().float() - P0[k].float()) for k in range(len(params))]
        W0 = [(P0[2 * i].float(), P0[2 * i + 1].float()) for i in range(n)]
        for p in params:
            p.grad = None
        log(event="stepped", variant=name, precision=prec, ns_steps=ns)

    def cos(x, y):
        return ((x * y).sum() / (x.norm() * y.norm()).clamp_min(1e-30)).item()

    rows_out = []
    ref = steps["ref"]
    for i in range(n):
        A0, B0 = W0[i]
        dAr, dBr = ref[2 * i], ref[2 * i + 1]
        Mr = scale * (B0 @ dAr + dBr @ A0)
        row = dict(pair=i, name=trip[i][2])
        for name in steps:
            if name == "ref":
                continue
            dA, dB = steps[name][2 * i], steps[name][2 * i + 1]
            Mv = scale * (B0 @ dA + dB @ A0)
            row[name] = dict(cos_A=cos(dA, dAr), cos_B=cos(dB, dBr), cos_merged=cos(Mv, Mr),
                             norm_ratio_merged=(Mv.norm() / Mr.norm().clamp_min(1e-30)).item())
        rows_out.append(row)
    summ = {}
    for name in steps:
        if name == "ref":
            continue
        for k in ("cos_A", "cos_B", "cos_merged", "norm_ratio_merged"):
            v = torch.tensor([r[name][k] for r in rows_out])
            summ.setdefault(name, {})[k] = dict(min=v.min().item(), median=v.median().item(), max=v.max().item())
        log(variant=name, **{k: {kk: round(vv, 6) for kk, vv in d.items()} for k, d in summ[name].items()})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(ckpt=a.ckpt, step=step0, data_offset=a.data_offset, rows=bs, gpu=torch.cuda.get_device_name(),
                   git=subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
                   variants=VARIANTS, summary=summ, pairs=rows_out), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

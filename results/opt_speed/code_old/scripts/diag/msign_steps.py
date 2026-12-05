"""How many Polar Express iterations polon's msign needs, measured on production checkpoints.

For each checkpoint: load it through the production optimizer (scripts/bench/perf_fixes_equiv.py's loader), take one
gradient of `--n_micro` held-out microbatches, and
  1. capture the msign inputs Z (the whitened momentum z_A, z_B of every shape group) at `msign_gram_shared`;
  2. msign level: for each iteration count n, the relative Frobenius error of msign_n(Z) against the exact polar
     factor (fp64 SVD), and the singular values of msign_n(Z) (min, fraction < 0.9, fraction < 0.5), with TF32 on
     (the compiled production step's arithmetic) for precision fp32 and fp16k;
  3. step level: re-apply the checkpoint, set opt.ns_steps = n, step on the same gradient, and compare the applied
     (dA, dB) of every pair against the step whose msign is the exact polar factor: min per-pair cosine, median and
     max relative error.
Prints one JSON line per (ckpt, level, precision, n). Prediction (written before the run): 5 iterations leave the
smallest singular values of msign(Z) below 0.9 on a visible fraction of directions (the d-side whitening spreads z's
spectrum), so the 5-step relative error exceeds 8's by > 3x; whether the step-level cosine stays > 0.999 is open.

  python scripts/diag/msign_steps.py --ckpts <ckpt_step112>,<ckpt_step562>,<ckpt_step1125> --out results/timing/msign_steps.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

import lora_playground.optim as optim_mod
from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
from lora_playground.data import PackingCollator

T0 = time.time()
OUT = None


def log(**d):
    d["sec"] = round(time.time() - T0, 1)
    line = json.dumps(d)
    print(line, flush=True)
    if OUT is not None:
        OUT.write(line + "\n"); OUT.flush()


def exact_polar(Z):
    """fp64 polar factor U Vᵀ of each (n, p, q) matrix."""
    U, _, Vh = torch.linalg.svd(Z.double(), full_matrices=False)
    return (U @ Vh).float()


def sv_stats(P):
    s = torch.linalg.svdvals(P.double())
    return {"sv_min": s.min().item(), "sv_max": s.max().item(),
            "frac_lt_0.9": (s < 0.9).double().mean().item(), "frac_lt_0.5": (s < 0.5).double().mean().item()}


def main(argv=None):
    global OUT
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench"))  # sibling script, not a package
    from perf_fixes_equiv import run_args, compare
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True, help="comma list of ckpt_step dirs of one run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_micro", type=int, default=8)
    ap.add_argument("--data_offset", type=int, default=300_000)
    ap.add_argument("--steps", default="3,4,5,6,8,10")
    ap.add_argument("--step_level_steps", default="4,5,6,8")
    a = ap.parse_args(argv)
    OUT = open(a.out, "a")
    ns_list = [int(x) for x in a.steps.split(",")]
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    ckpts = a.ckpts.split(",")
    ra, cmd = run_args(ckpts[0])
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare = peft.bare_model
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    assert type(opt).__name__ == "LowRankCurvatureWhitenLoRA", type(opt)
    log(event="config", ns_steps_prod=opt.ns_steps, msign_precision=opt.msign_precision, cmd=cmd)
    params = [p for A, B in opt.pairs for p in (A, B)]
    for p in bare.parameters():
        p.requires_grad_(False)
    ds = load_from_disk(os.path.join(ra.data_dir, "train"))
    rows = ds.select(range(a.data_offset, a.data_offset + a.n_micro * ra.batch_size))
    coll = PackingCollator(seq_length=ra.max_seq_length, mask_dtype=torch.bfloat16)

    captured_d = []
    orig_add = optim_mod._foreach_add_cast

    def rec_add(ps, d):
        captured_d.append(d.detach().float().clone())
        return orig_add(ps, d)
    optim_mod._foreach_add_cast = rec_add

    orig_msign = optim_mod.msign_gram_shared
    zcap = []
    mode = {"exact": False}

    def msign_hook(Zs, nsteps, *args, **kw):
        if kw.get("Ys") is not None or kw.get("gram_corr") is not None or kw.get("grams_in") is not None:
            raise RuntimeError("probe expects the plain msign path (no fold options in the checkpoint's command)")
        zcap.append([Z.detach().float().clone() for Z in Zs])
        if mode["exact"]:
            return tuple(exact_polar(Z / (Z.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-8)) for Z in Zs)
        return orig_msign(Zs, nsteps, *args, **kw)
    optim_mod.msign_gram_shared = msign_hook

    groups = {}
    for i, (A, B) in enumerate(opt.pairs):
        groups.setdefault((A.shape[1], B.shape[0]), []).append(i)

    for ck_path in ckpts:
        ck = read_checkpoint(ck_path, adapter_in_memory=True)
        apply_checkpoint(ck, bare_model=bare, optimizer=opt)
        step0 = int(opt.pair_state[0]["step"])
        for p in params:
            p.grad = None
            p.requires_grad_(True)
        bare.train()
        for b in DataLoader(rows, batch_size=ra.batch_size, shuffle=False, num_workers=0, collate_fn=coll):
            b = {k: v.to(dev) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                (bare(**b).loss / a.n_micro).backward()
        grads = [p.grad.detach().clone() for p in params]

        def one_step(ns, exact=False):
            apply_checkpoint(ck, bare_model=bare, optimizer=opt)
            captured_d.clear(); zcap.clear()
            opt.ns_steps = ns
            mode["exact"] = exact
            for p, g in zip(params, grads):
                p.grad = g.clone()
            opt.step()
            torch.cuda.synchronize()
            mode["exact"] = False
            assert len(captured_d) == 2 * len(groups), (len(captured_d), len(groups))
            out = [None] * len(opt.pairs)
            for gi, idxs in enumerate(groups.values()):
                for j, i in enumerate(idxs):
                    out[i] = (captured_d[2 * gi][j].cpu(), captured_d[2 * gi + 1][j].cpu())
            return out, [list(z) for z in zcap]

        ref_exact, Zcalls = one_step(8, exact=True)
        assert Zcalls, "msign_gram_shared was not called: the checkpoint's command takes another msign path"
        Zall = [Z for call in Zcalls for Z in call]       # per group: zA (n, r, d_in), zB (n, d_out, r)
        Pex = [exact_polar(Z / (Z.flatten(1).norm(dim=1).view(-1, 1, 1) + 1e-8)) for Z in Zall]
        zsv = torch.cat([torch.linalg.svdvals(Z.double()).flatten(1) / torch.linalg.svdvals(Z.double()).amax(-1, keepdim=True)
                         for Z in Zall], 0)
        log(event="z_spectrum", ckpt_step=step0, n_mats=zsv.shape[0],
            sv_rel_p01=torch.quantile(zsv.flatten().float(), 0.01).item(),
            sv_rel_p10=torch.quantile(zsv.flatten().float(), 0.10).item(),
            sv_rel_p50=torch.quantile(zsv.flatten().float(), 0.50).item(),
            frac_below_1em2=(zsv < 1e-2).double().mean().item(), frac_below_1em3=(zsv < 1e-3).double().mean().item())
        for prec in ("fp32", "fp16k"):
            for n in ns_list:
                outs = orig_msign(Zall, n, prec, 1e-8)
                errs = torch.cat([((o.float() - p).flatten(1).norm(dim=1) / p.flatten(1).norm(dim=1)) for o, p in zip(outs, Pex)])
                st = [sv_stats(o.float()) for o in outs]
                log(event="msign_level", ckpt_step=step0, precision=prec, nsteps=n,
                    rel_err_median=errs.median().item(), rel_err_max=errs.max().item(),
                    sv_min=min(s["sv_min"] for s in st), sv_max=max(s["sv_max"] for s in st),
                    frac_lt_0p9=max(s["frac_lt_0.9"] for s in st), frac_lt_0p5=max(s["frac_lt_0.5"] for s in st))
        for n in [int(x) for x in a.step_level_steps.split(",")]:
            d, _ = one_step(n)
            log(event="step_level", ckpt_step=step0, precision=opt.msign_precision, nsteps=n, vs="exact_polar",
                **compare(ref_exact, d))
    OUT.close()


if __name__ == "__main__":
    main()

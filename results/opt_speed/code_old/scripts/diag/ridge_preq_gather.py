"""Dense held-out observation moments for the prequential ridge (lowrank_floor_ref="prequential") offline checks.

Restores a one-sided kl-lowrank-polar-lora checkpoint with its parameters FROZEN, draws the next n B128 steps of the
resumed training stream (set_seed(seed + step), train.py's clip), and saves per (pair, side) of the selected layers
  H_h = Σ_{s in half h} X_sᵀ X_s,   X_s = g_A / √r (A side), g_Bᵀ / √r (B side)   (d x d, fp32, halves h = step parity: even / odd steps)
(the sample the d-side estimator observes under precond one-sided), plus the stored metric's (D, U, K). The online
selector's window moments are linear in H, so scripts/diag/ridge_preq_check.py reproduces them exactly from H.
Re-running with the same --out continues a partial file: the stream is advanced past the steps already in it
(each run is time-boxed on a workstation GPU, ~50 s per B128 step on an RTX A6000).
Usage:
  python scripts/diag/ridge_preq_gather.py --ckpt <ckpt_stepN> --n_steps 50 --out /mnt/ceph/users/$USER/ridge_preq/H_1125.pt
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import load_frozen  # noqa: E402
from metric_vs_truth import _NoStep  # noqa: E402

CKPT = ("/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/"
        "task_1/ckpt_step1125")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=CKPT)
    ap.add_argument("--n_steps", type=int, default=50)
    ap.add_argument("--layers", default="3,11,15")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save_every", type=int, default=5)
    a = ap.parse_args()
    from transformers import set_seed

    from lora_playground.train import build_loaders, load_datasets
    from lora_playground.training_kernel import run_one_train_step

    dev = torch.device("cuda")
    t0 = time.time()
    layers = [int(x) for x in a.layers.split(",")]
    fz = load_frozen(a.ckpt, layers, dev)
    ra, model, opt, idx, names = (fz[k] for k in ("ra", "model", "opt", "idx", "names"))
    del fz["ck"]
    step_T = int(opt.pair_state[0]["step"])
    r = opt.pairs[0][0].shape[0]
    stored = {}
    for i in idx:
        for s in "AB":
            D, U, K = opt.applied_dside_factors(i, s)
            stored[(i, s)] = (D, U, K)
    tok, tr_ds, ev_ds, _ = load_datasets(ra)
    set_seed(ra.seed + step_T)
    loader, _, _ = build_loaders(ra, tr_ds, ev_ds, tok, device=dev, use_bf16=True, world_size=1, rank=0)
    it = iter(loader)
    lora_all = [p for A, B in opt.pairs for p in (A, B)]
    pairs = {i: opt.pairs[i] for i in idx}
    del opt, fz["opt"]                      # the optimizer state is not needed past `stored` (frees ~GBs for H)
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    nostep = _NoStep(lora_all)
    H = {}
    for i in idx:
        A, B = pairs[i]
        for h in (0, 1):
            H[(i, "A", h)] = torch.zeros(A.shape[1], A.shape[1], device=dev)
            H[(i, "B", h)] = torch.zeros(B.shape[0], B.shape[0], device=dev)
    model.train()
    gnorms, n0 = [], 0
    if os.path.exists(a.out):                  # continue a partial file
        prev = torch.load(a.out, weights_only=False)
        assert prev["meta"]["ckpt"] == a.ckpt, (prev["meta"]["ckpt"], a.ckpt)
        n0, gnorms = prev["meta"]["n_steps"], list(prev["meta"]["gnorms"])
        for (i, s, h), t in H.items():
            t.copy_(prev["H"][f"{i}|{s}|{h}"].to(dev))
        del prev
        for _ in range(n0 * ra.grad_accum_steps):   # advance the stream past the steps already accumulated
            try:
                next(it)
            except StopIteration:
                it = iter(loader)
                next(it)
        print(json.dumps({"event": "continue", "n0": n0, "sec": round(time.time() - t0)}), flush=True)
    for n in range(n0, a.n_steps):
        _, _, it, _ = run_one_train_step(model, nostep, it, loader, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=None, device=dev)
        with torch.no_grad():
            gn = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.float()) for p in lora_all])).item()
            cl = min(1.0, ra.max_grad_norm / (gn + 1e-6)) if ra.max_grad_norm else 1.0
            for p in lora_all:
                p.grad.mul_(cl)
            gnorms.append(gn)
            h = n % 2
            for i in idx:
                XA = pairs[i][0].grad.float() / r ** 0.5
                XB = pairs[i][1].grad.float().T / r ** 0.5
                H[(i, "A", h)].addmm_(XA.T, XA)
                H[(i, "B", h)].addmm_(XB.T, XB)
        print(json.dumps({"event": "step", "n": n + 1, "gnorm": gn, "sec": round(time.time() - t0)}), flush=True)
        if (n + 1) % a.save_every == 0 or n + 1 == a.n_steps:      # partial saves: a killed run keeps a prefix
            save(a, H, stored, dict(ckpt=a.ckpt, step=step_T, n_steps=n + 1, gnorms=gnorms, r=r,
                                    delta=float(ra.precond_delta), names={i: names[i][:2] for i in idx}))
            print(json.dumps({"event": "saved", "n": n + 1, "sec": round(time.time() - t0)}), flush=True)


def save(a, H, stored, meta):
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out = dict(meta=meta, H={f"{i}|{s}|{h}": H[(i, s, h)].cpu() for (i, s, h) in H},
               stored={f"{i}|{s}": tuple(None if x is None else x.cpu() for x in v) for (i, s), v in stored.items()})
    torch.save(out, a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)


if __name__ == "__main__":
    main()

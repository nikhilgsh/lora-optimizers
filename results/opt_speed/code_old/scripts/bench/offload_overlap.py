"""Can per-tenant optimizer state live in pinned host memory, with its round trip hidden behind forward/backward?

Builds the production model from a checkpoint's recorded command (scripts/bench/perf_fixes_equiv.py's run_args, model
compile on as in production), then times, interleaved over `--reps` repetitions:
  fwdbwd   one B = batch_size x n_micro forward/backward (grad accumulation), no copies;
  copy     a state round trip alone on a side stream: `--state_gb` pinned host -> device and device -> pinned host,
           both directions issued together;
  overlap  the same forward/backward with the round trip issued on the side stream at its start.
Reports medians: fwd/bwd ms alone vs overlapped (the slowdown is the copy's cost to compute), copy ms alone vs
overlapped (whether it still fits inside the forward/backward), and the PCIe GB/s per direction.

  python scripts/bench/offload_overlap.py --ckpt <ckpt_step dir> --out results/timing/offload_overlap.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

from lora_playground.data import PackingCollator


def main(argv=None):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling script, not a package
    from perf_fixes_equiv import run_args
    from lora_playground.train import build_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="ckpt_step dir whose recorded command defines the model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_micro", type=int, default=4, help="micro-batches per step (B = batch_size x n_micro)")
    ap.add_argument("--state_gb", type=float, default=1.6, help="bytes moved per direction per step, GB")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--no_compile", action="store_true")
    a = ap.parse_args(argv)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    ra, cmd = run_args(a.ckpt)
    ra.compile = not a.no_compile
    peft, _, _ = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    model = peft.bare_model
    model.train()
    ds = load_from_disk(os.path.join(ra.data_dir, "train"))
    rows = ds.select(range(300_000, 300_000 + a.n_micro * ra.batch_size))
    coll = PackingCollator(seq_length=ra.max_seq_length, mask_dtype=torch.bfloat16)
    batches = [{k: v.to(dev) for k, v in b.items()}
               for b in DataLoader(rows, batch_size=ra.batch_size, shuffle=False, num_workers=0, collate_fn=coll)]

    n = int(a.state_gb * 1e9 / 4)
    h_src = torch.empty(n, dtype=torch.float32, pin_memory=True).fill_(1.0)
    h_dst = torch.empty(n, dtype=torch.float32, pin_memory=True)
    d_dst = torch.empty(n, dtype=torch.float32, device=dev)
    d_src = torch.ones(n, dtype=torch.float32, device=dev)
    side = torch.cuda.Stream()

    def fwdbwd():
        for b in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                (model(**b).loss / a.n_micro).backward()
        for p in model.parameters():
            p.grad = None

    def issue_copy():
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            e0.record(side)
            d_dst.copy_(h_src, non_blocking=True)
            h_dst.copy_(d_src, non_blocking=True)
            e1.record(side)
        return e0, e1

    def timed(arm):
        torch.cuda.synchronize()
        s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ce = None
        s0.record()
        if arm in ("copy", "overlap"):
            ce = issue_copy()
        if arm in ("fwdbwd", "overlap"):
            fwdbwd()
        s1.record()
        torch.cuda.synchronize()
        out = {"main_ms": s0.elapsed_time(s1)}
        if ce is not None:
            out["copy_ms"] = ce[0].elapsed_time(ce[1])
        return out

    t0 = time.time()
    for _ in range(a.warmup):
        timed("overlap")
    arms = ("fwdbwd", "copy", "overlap")
    res = {k: [] for k in arms}
    for _ in range(a.reps):
        for arm in arms:
            res[arm].append(timed(arm))
    med = lambda xs: statistics.median(xs)
    fb = med([r["main_ms"] for r in res["fwdbwd"]])
    ov = med([r["main_ms"] for r in res["overlap"]])
    ca = med([r["copy_ms"] for r in res["copy"]])
    co = med([r["copy_ms"] for r in res["overlap"]])
    rec = {"event": "offload_overlap", "gpu": torch.cuda.get_device_name(), "B": ra.batch_size * a.n_micro,
           "seq": ra.max_seq_length, "compile": ra.compile, "state_gb_per_dir": a.state_gb, "reps": a.reps,
           "fwdbwd_ms": fb, "overlap_fwdbwd_ms": ov, "slowdown_pct": 100 * (ov / fb - 1),
           "copy_alone_ms": ca, "copy_overlapped_ms": co,
           "pcie_gbps_per_dir_alone": a.state_gb / (ca / 1e3), "copy_fits": co < ov,
           "raw": res, "ckpt": a.ckpt, "cmd": cmd, "sec": round(time.time() - t0, 1)}
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps({k: v for k, v in rec.items() if k not in ("raw", "cmd")}), flush=True)


if __name__ == "__main__":
    main()

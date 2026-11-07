#!/usr/bin/env python
"""Peak extra host RSS of ``lora_playground.checkpoint.save_checkpoint``.

Builds a real PEFT LoRA model over a toy base of Llama-like projection shapes
(``q_proj`` 2048->2048, ``up_proj`` 2048->8192), the production
``kl-diag-polar-lora`` optimizer with the kwargs the e6 sweep wrapper passes,
takes a few CPU steps so every lazily-allocated buffer exists, then saves one
checkpoint while a thread samples this process's RSS every ``--sample_ms``.

Reported:
  state_bytes      bytes of every tensor the checkpoint persists (adapter
                   weights + optimizer pair_state/group_state), counted on
                   the LIVE objects before the save
  baseline_rss     RSS immediately before the save (after gc)
  peak_extra_rss   max(RSS during save) - baseline_rss
  ratio            peak_extra_rss / state_bytes

``--phase adapter`` measures only the adapter writer (PEFT's
``save_pretrained`` before the ml_utils port, ``_save_adapter`` after), so the
two halves can be attributed. Run each phase in a fresh
process: a freed arena that the allocator keeps would otherwise absorb a
later allocation without moving RSS.

CPU only. Example (state ~2.4 GB):
    python scripts/diag/ckpt_peak_rss.py --n_big 12 --n_small 12 --r 1024 \
        --out_dir /tmp/ckpt_rss
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import shutil
import threading
import time
from pathlib import Path

import psutil
import torch
import torch.nn as nn

from lora_playground.checkpoint import save_checkpoint
from lora_playground.optim import build_optimizer

# Flags passed by logs/e6_r1024_polora_ss/run_info/sweep.sh (the job that was
# OOM-killed while saving), translated to build_optimizer kwargs.
PRODUCTION_KWARGS = dict(
    precond_delta=1e-4,
    beta1=0.9,
    curvature_beta=0.99,
    precond_refresh_every=10,
    polar_method="polar_express",
    muon_ns_steps=8,
    cw_picard_iters=1,
    cw_nesterov=True,
    precond_method="gram_ns",
    higham_iters=8,
    log_basic_diagnostics=False,
    optim_diagnostics_every=100,
)


class ToyBase(nn.Module):
    def __init__(self, n_big, n_small, d=2048, d_big=8192):
        super().__init__()
        self.ups = nn.ModuleList(
            [nn.ModuleDict({"up_proj": nn.Linear(d, d_big, bias=False)}) for _ in range(n_big)])
        self.qs = nn.ModuleList(
            [nn.ModuleDict({"q_proj": nn.Linear(d, d, bias=False)}) for _ in range(n_small)])

    def forward(self, x):
        out = 0.0
        for m in self.ups:
            out = out + m["up_proj"](x).pow(2).mean()
        for m in self.qs:
            out = out + m["q_proj"](x).pow(2).mean()
        return out


def _tensor_bytes(obj, seen):
    if isinstance(obj, torch.Tensor):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        return obj.numel() * obj.element_size()
    if isinstance(obj, dict):
        return sum(_tensor_bytes(v, seen) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_bytes(v, seen) for v in obj)
    return 0


class RssSampler(threading.Thread):
    def __init__(self, interval_s):
        super().__init__(daemon=True)
        self.proc = psutil.Process()
        self.interval_s = interval_s
        self.peak = self.proc.memory_info().rss
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.interval_s)

    def stop(self):
        self._halt.set()
        self.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_big", type=int, default=12)
    ap.add_argument("--n_small", type=int, default=12)
    ap.add_argument("--r", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--phase", choices=["full", "adapter"], default="full")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--sample_ms", type=float, default=2.0)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    torch.set_num_threads(min(16, torch.get_num_threads()))
    base = ToyBase(args.n_big, args.n_small)
    for p in base.parameters():
        p.requires_grad_(False)
    model = get_peft_model(base, LoraConfig(
        r=args.r, lora_alpha=args.r, target_modules=["up_proj", "q_proj"],
        lora_dropout=0.0, bias="none"))
    for n, p in model.named_parameters():
        if "lora_B" in n:   # PEFT zero-inits B; give it signal so steps move state
            with torch.no_grad():
                p.normal_(std=1e-3)

    opt = build_optimizer(model, optimizer_type="kl-diag-polar-lora", lr=7e-3,
                          muon_alpha=args.r, muon_rank=args.r, **PRODUCTION_KWARGS)
    x = torch.randn(4, 2048)
    t0 = time.perf_counter()
    for _ in range(args.steps):
        loss = model(x)
        opt.zero_grad()
        loss.backward()
        opt.step()
    step_s = (time.perf_counter() - t0) / max(args.steps, 1)
    opt.zero_grad(set_to_none=True)

    adapter_bytes = sum(p.numel() * p.element_size()
                        for n, p in model.named_parameters() if "lora_" in n)
    from lora_playground.checkpoint import _GROUP_STATE_PERSIST, _keep_group_state_key
    seen = set()
    pair_bytes = _tensor_bytes(getattr(opt, "pair_state", {}) or {}, seen)
    group_bytes = sum(
        _tensor_bytes({k: v for k, v in g.items()
                       if _keep_group_state_key(k, _GROUP_STATE_PERSIST)}, seen)
        for g in (getattr(opt, "group_state", None) or []))
    state_bytes = (adapter_bytes if args.phase == "adapter"
                   else adapter_bytes + pair_bytes + group_bytes)

    out = Path(args.out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    ckpt = out / "ckpt_step1"

    gc.collect()
    # Return freed heap to the OS. On CPU the optimizer step's temporaries
    # leave free arena memory that a save's copies would silently reuse,
    # hiding them from RSS; on GPU those temporaries live in device memory,
    # so the save's host copies are fresh allocations. Trimming makes this
    # CPU proxy see what the GPU run's host sees.
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    time.sleep(0.5)
    sampler = RssSampler(args.sample_ms / 1000)
    baseline = sampler.proc.memory_info().rss
    sampler.start()
    t0 = time.perf_counter()
    if args.phase == "adapter":
        # The adapter writer save_checkpoint uses: the streamed `_save_adapter`
        # after the ml_utils port, PEFT's own save_pretrained before it.
        import lora_playground.checkpoint as ck
        if hasattr(ck, "_save_adapter"):
            ck._save_adapter(model, out / "adapter_only")
        else:
            model.save_pretrained(str(out / "adapter_only"))
    else:
        save_checkpoint(ckpt, bare_model=model, optimizer=opt, scheduler=None,
                        step=1, total_tokens=0, resume_segment=0, cfg_snapshot={})
    save_s = time.perf_counter() - t0
    sampler.stop()

    disk = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    rec = {
        "label": args.label, "phase": args.phase,
        "n_big": args.n_big, "n_small": args.n_small, "r": args.r,
        "adapter_bytes": adapter_bytes, "pair_state_bytes": pair_bytes,
        "group_state_bytes": group_bytes, "state_bytes": state_bytes,
        "baseline_rss": baseline, "peak_rss": sampler.peak,
        "peak_extra_rss": sampler.peak - baseline,
        "ratio": round((sampler.peak - baseline) / state_bytes, 3),
        "disk_bytes": disk, "save_s": round(save_s, 2), "step_s": round(step_s, 2),
    }
    print(json.dumps(rec))
    shutil.rmtree(out)


if __name__ == "__main__":
    main()

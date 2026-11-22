"""train_lora.py with a per-refresh time split of the Nystrom refresh (LowRankCurvatureWhitenLoRA).

Usage: REFRESH_SPLIT_OUT=<file.jsonl> python -u scripts/bench/refresh_split_entry.py <train_lora argv>

Only the refresh is instrumented (it runs eager, outside the step-compile graph). While a refresh
runs, `torch.Tensor.__matmul__`, `torch.linalg.{cholesky, cholesky_ex, solve_triangular, eigh}`,
and the optimizer's `_U/_G/_probe/_gen_columns/_set_U` are swapped for wrappers that synchronize
before and after the call and charge the synced wall to a bucket; everything between instrumented
calls (index_select/stack/cat/copies, the Python per-pair loop, the `bool(...)` syncs) goes to
`other`. The refresh's time outside `_refresh_members` (the due/nonzero checks, one `.item()` sync
per pair and side) is `due_check`. The patches are installed on entry to `_lowrank_refresh` and
removed on exit, so the compiled step never traces them. One JSON line per refresh that did work:
  {step, wall, buckets{...}, n_sync, per_call: [(gkey, side, n, ell, d, bucket, sec), ...], mem{...}}
The extra syncs cost ~n_sync x (sync latency); `n_sync` is reported so that cost can be bounded.
"""
from __future__ import annotations

import json
import os
import runpy
import sys
import time
from pathlib import Path

import torch

from ml_utils.rootdir import setup_root

from lora_playground import optim as _optim

ROOT = Path(setup_root(__file__))

OUT = os.environ.get("REFRESH_SPLIT_OUT")
# REFRESH_SPLIT_SKIP: comma-separated refresh steps left UNinstrumented (their refresh_sec, from the
# step timer, then measures the refresh without the added syncs: the instrumentation-cost control)
SKIP = {int(x) for x in os.environ.get("REFRESH_SPLIT_SKIP", "").split(",") if x}
ACTIVE = [False]
Cls = _optim.LowRankCurvatureWhitenLoRA


class _Clock:
    def __init__(self):
        self.reset()

    def reset(self):
        self.b = {}
        self.n_sync = 0
        self.calls = []
        self.ctx = None
        torch.cuda.synchronize()
        self.last = time.perf_counter()

    def mark(self, bucket):
        torch.cuda.synchronize()
        self.n_sync += 1
        t = time.perf_counter()
        self.b[bucket] = self.b.get(bucket, 0.0) + t - self.last
        dt = t - self.last
        self.last = t
        return dt


CLK = _Clock()


def _wrap(fn, bucket):
    def w(*a, **kw):
        CLK.mark("other")
        out = fn(*a, **kw)
        dt = CLK.mark(bucket)
        if bucket in ("eigh",) and CLK.ctx is not None:
            CLK.calls.append([*CLK.ctx, bucket, list(a[0].shape), round(dt, 5)])
        return out
    return w


_LINALG = ("cholesky", "cholesky_ex", "solve_triangular", "eigh")
_METHODS = ("_U", "_G", "_probe", "_gen_columns", "_set_U", "_probe_columns")
_orig_refresh = Cls._lowrank_refresh
_orig_members = Cls._refresh_members


def _install(opt):
    saved = {"matmul": torch.Tensor.__matmul__}
    torch.Tensor.__matmul__ = _wrap(saved["matmul"], "matmul")
    for n in _LINALG:
        saved[n] = getattr(torch.linalg, n)
        setattr(torch.linalg, n, _wrap(saved[n], "chol_trsm" if n != "eigh" else "eigh"))
    for n in _METHODS:
        if hasattr(opt, n):
            setattr(opt, n, _wrap(getattr(opt, n), "probe_rng"))
    return saved


def _uninstall(opt, saved):
    torch.Tensor.__matmul__ = saved["matmul"]
    for n in _LINALG:
        setattr(torch.linalg, n, saved[n])
    for n in _METHODS:
        opt.__dict__.pop(n, None)


def _members(self, idxs, js, side, dkey, s, step):
    if not ACTIVE[0]:
        return _orig_members(self, idxs, js, side, dkey, s, step)
    CLK.mark("due_check")
    CLK.ctx = [str(self._lr_groups[tuple(idxs)]), side, len(js), int(s["Ny"].shape[2])]
    out = _orig_members(self, idxs, js, side, dkey, s, step)
    CLK.mark("other")
    CLK.ctx = None
    return out


def _refresh(self, step=None, force=False):
    st = int(self.pair_state[0]["step"]) if step is None else int(step)
    if st in SKIP:
        return _orig_refresh(self, step, force)
    m0 = torch.cuda.memory_stats()
    CLK.reset()
    t0 = CLK.last
    saved = _install(self)
    ACTIVE[0] = True
    try:
        return _orig_refresh(self, step, force)
    finally:
        ACTIVE[0] = False
        _uninstall(self, saved)
        CLK.mark("due_check")
        wall = CLK.last - t0
        if CLK.b.get("chol_trsm", 0) + CLK.b.get("eigh", 0) > 0 and OUT:
            m1 = torch.cuda.memory_stats()
            mem = {k: m1.get(k, 0) - m0.get(k, 0) for k in
                   ("num_alloc_retries", "num_device_alloc", "num_device_free", "num_sync_all_streams")}
            mem["reserved_gb"] = round(m1.get("reserved_bytes.all.current", 0) / 2**30, 2)
            with open(OUT, "a") as f:
                f.write(json.dumps({"step": st, "wall": round(wall, 4),
                                    "buckets": {k: round(v, 4) for k, v in CLK.b.items()},
                                    "n_sync": CLK.n_sync, "per_call": CLK.calls, "mem": mem,
                                    "host": os.uname().nodename,
                                    "cvd": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\n")


Cls._lowrank_refresh = _refresh
Cls._refresh_members = _members

if __name__ == "__main__":
    sys.argv = [str(ROOT / "train_lora.py"), *sys.argv[1:]]
    os.chdir(ROOT)
    runpy.run_path(str(ROOT / "train_lora.py"), run_name="__main__")

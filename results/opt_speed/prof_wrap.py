"""Profiling wrapper around train_lora.py (no tracked file edited).

Adds, on top of the env-gated OptimStepTimer window profiler (lora_playground/optim_step_timing.py):
  * every CudaTimer section (op_gather, op_whiten, op_polar, ...) also opens a torch.profiler record_function
    "s:<name>", so the section boundaries appear in the trace;
  * SYNC_DEBUG_STEP=<n>: optimizer.step() of step n runs under torch.cuda.set_sync_debug_mode("warn"); every
    synchronizing op's innermost lora_playground frame is counted into $LORA_PROFILE_DIR/sync_debug.json.
usage: python prof_wrap.py <train_lora.py args>   (cwd = repo root)
"""
import collections
import json
import os
import runpy
import sys
import traceback
import warnings

import torch

from lora_playground import _step_timer
from lora_playground import optim_step_timing as ost

ROOT = os.environ["PROF_CODE"]

CT = _step_timer.CudaTimer
_orig_start, _orig_stop = CT.start, CT.stop


def _start(self, name):
    _orig_start(self, name)
    rf = None
    if not name.startswith(("m:", "f:")):
        rf = torch.profiler.record_function("s:" + name)
        rf.__enter__()
    self.__dict__.setdefault("_rfs", []).append(rf)


def _stop(self):
    rf = self._rfs.pop()
    if rf is not None:
        rf.__exit__(None, None, None)
    _orig_stop(self)


CT.start, CT.stop = _start, _stop

SD = int(os.environ.get("SYNC_DEBUG_STEP", "-1"))
_orig_step_fn = ost.OptimStepTimer.step_fn


def _step_fn(self, step):
    run = _orig_step_fn(self, step)
    if step != SD:
        return run

    def run_sd():
        opt = self.optimizer
        inner = opt.step
        sites = collections.Counter()
        stacks = {}

        def show(msg, cat, fn, ln, file=None, line=None):
            st = traceback.extract_stack()[:-1]
            fr = [f for f in st if "/lora_playground/" in f.filename and "optim_step_timing" not in f.filename]
            key = (f"{os.path.basename(fr[-1].filename)}:{fr[-1].lineno} {fr[-1].name}: {fr[-1].line}"
                   if fr else f"{fn}:{ln}")
            sites[key] += 1
            stacks.setdefault(key, " <- ".join(f"{os.path.basename(f.filename)}:{f.lineno}:{f.name}"
                                               for f in reversed(fr[-6:])))

        def step_sd(*a, **kw):
            with warnings.catch_warnings():
                warnings.simplefilter("always")
                warnings.showwarning = show
                torch.cuda.set_sync_debug_mode(1)
                try:
                    return inner(*a, **kw)
                finally:
                    torch.cuda.set_sync_debug_mode(0)

        opt.step = step_sd
        try:
            run()
        finally:
            del opt.step
        out = os.path.join(os.environ.get("LORA_PROFILE_DIR", "."), "sync_debug.json")
        with open(out, "w") as f:
            json.dump({"step": step, "total": sum(sites.values()),
                       "sites": [{"site": k, "n": v, "stack": stacks[k]} for k, v in sites.most_common()]}, f, indent=1)
    return run_sd


ost.OptimStepTimer.step_fn = _step_fn

sys.argv = [os.path.join(ROOT, "train_lora.py")] + sys.argv[1:]
runpy.run_path(os.path.join(ROOT, "train_lora.py"), run_name="__main__")

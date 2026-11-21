"""Opt-in per-step timing of `optimizer.step()` inside the production training loop.

Off by default (`--optim_step_timing` absent): train.py then never constructs a timer and
`run_one_train_step` calls `optimizer.step()` exactly as before, so a run without the flag is
bit-identical to one on a tree without this module.

When on, each step:
  * `optimizer.step()` is bracketed by `torch.cuda.synchronize()` and timed (`optim_sec`);
  * if the optimizer has a `_lowrank_refresh` method (the Nystrom low-rank metric family), that
    method is wrapped the same way, so the refresh's share of `optim_sec` is `refresh_sec`;
  * the wall time between consecutive step ends (synchronized) is `step_sec`;
  * steps listed in `profile_steps` run `optimizer.step()` under `torch.profiler`, and the
    top-k ops by CUDA time are written to `profile_out` (one table per profiled step).

The syncs add a small cost to `step_sec` (production already syncs per microbatch on
`float(loss)`), so report `step_sec` with that caveat or cross-check it against the
`train_elapsed_sec` of an eval event.
"""
from __future__ import annotations

import time
from typing import Iterable, Optional

import torch


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class OptimStepTimer:
    def __init__(self, optimizer, profile_steps: Iterable[int] = (), profile_out: Optional[str] = None,
                 profile_top_k: int = 30):
        self.optimizer = optimizer
        self.profile_steps = {int(s) for s in profile_steps}
        self.profile_out = profile_out
        self.profile_top_k = int(profile_top_k)
        self._refresh_sec = 0.0
        self._t_prev: Optional[float] = None
        self.last: dict = {}
        inner = getattr(optimizer, "_lowrank_refresh", None)
        self.has_refresh = callable(inner)
        if self.has_refresh:
            def timed_refresh(*a, **kw):
                _sync()
                t0 = time.perf_counter()
                try:
                    return inner(*a, **kw)
                finally:
                    _sync()
                    self._refresh_sec += time.perf_counter() - t0
            optimizer._lowrank_refresh = timed_refresh

    def mark_start(self) -> None:
        """Reference point for the first step's `step_sec` (call right before the loop)."""
        _sync()
        self._t_prev = time.perf_counter()

    def step_fn(self, step: int):
        """A zero-arg callable that `run_one_train_step` calls in place of `optimizer.step`."""
        def run():
            self._refresh_sec = 0.0
            _sync()
            t0 = time.perf_counter()
            if step in self.profile_steps:
                from torch.profiler import ProfilerActivity, profile
                acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
                with profile(activities=acts) as prof:
                    self.optimizer.step()
                    _sync()
                if self.profile_out:
                    sort = "cuda_time_total" if torch.cuda.is_available() else "cpu_time_total"
                    table = prof.key_averages().table(sort_by=sort, row_limit=self.profile_top_k)
                    with open(self.profile_out, "a") as f:
                        f.write(f"===== step {step} (profiled; optimizer.step only) =====\n{table}\n")
            else:
                self.optimizer.step()
            _sync()
            self.last = {"optim_sec": time.perf_counter() - t0, "refresh_sec": self._refresh_sec,
                         "profiled": step in self.profile_steps}
        return run

    def end_step(self, step: int) -> dict:
        """Call once at the end of a loop iteration; returns the event payload for this step."""
        _sync()
        t = time.perf_counter()
        step_sec = None if self._t_prev is None else t - self._t_prev
        self._t_prev = t
        return {"event": "optim_step_time", "step": int(step), "step_sec": step_sec, **self.last}

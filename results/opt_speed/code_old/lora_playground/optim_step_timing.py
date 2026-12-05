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

Window profile (env-gated, read only when the timer exists, i.e. with --optim_step_timing):
  LORA_PROFILE_WINDOW="a:b"   run steps a..b (inclusive) under one torch.profiler session
                              (CPU + CUDA, record_shapes) that starts after step a-1's end-sync
                              and stops after step b's; trace + tables written to
  LORA_PROFILE_DIR            (default results/timing/profile_window) as trace.json and
                              tables.txt. While the window is armed, `prof_range` ranges in the
                              training kernel (data / forward / backward / loss_sync / ...) and
                              the timer's own `pre_opt` / `post_step` ranges are recorded.
  LORA_PROFILE_METHODS        comma list of "obj:<optimizer method>" or "<module>:<function>"
                              wrapped in a record_function of the same name (eager step only;
                              a compiled step traces through them). With LORA_PROFILE_SECTIONS
                              also CUDA-event timed as sections "m:<name>" / "f:<name>".
  LORA_PROFILE_SECTIONS=1     eager step only: attach a _step_timer.CudaTimer as
                              optimizer._step_timer, so the optimizer's own timer.start/stop
                              sections (op_gather, op_polar, ...) are CUDA-event timed; each step's
                              per-section totals go into the optim_step_time event as `sections`.
None of these change any tensor computation.
"""
from __future__ import annotations

import contextlib
import importlib
import os
import time
from typing import Iterable, Optional

import torch

# Profiler ranges in the training kernel; False (the default) = a nullcontext, nothing recorded.
_RANGES_ON = False


def prof_range(name: str):
    """record_function(name) while a window profile is armed, else a no-op context."""
    if _RANGES_ON:
        return torch.profiler.record_function(name)
    return contextlib.nullcontext()


def _wrap_ranged(fn, name, timer=None):
    def wrapped(*a, **kw):
        with torch.profiler.record_function(name):
            if timer is None:
                return fn(*a, **kw)
            timer.start(name)
            try:
                return fn(*a, **kw)
            finally:
                timer.stop()
    return wrapped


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
        # LORA_OVERLAP_BENCH=1 (training_kernel): the step runs concurrently with backward; these syncs would
        # serialize it, so refresh_sec is not measured there.
        if self.has_refresh and os.environ.get("LORA_OVERLAP_BENCH") != "1":
            def timed_refresh(*a, **kw):
                _sync()
                t0 = time.perf_counter()
                try:
                    return inner(*a, **kw)
                finally:
                    _sync()
                    self._refresh_sec += time.perf_counter() - t0
            optimizer._lowrank_refresh = timed_refresh
        # Window profile (see module docstring).
        win = os.environ.get("LORA_PROFILE_WINDOW", "").strip()
        self.window = tuple(int(x) for x in win.split(":")) if win else None
        self.window_dir = os.environ.get("LORA_PROFILE_DIR", "results/timing/profile_window")
        self._wprof = None
        self._post_rf = None
        self._head_rf = None
        self.sec_timer = None
        if os.environ.get("LORA_PROFILE_SECTIONS", "") == "1" and torch.cuda.is_available():
            from lora_playground._step_timer import CudaTimer
            self.sec_timer = CudaTimer(torch.device("cuda"))
            optimizer._step_timer = self.sec_timer
        if self.window is not None:
            global _RANGES_ON
            _RANGES_ON = True
            for spec in [t.strip() for t in os.environ.get("LORA_PROFILE_METHODS", "").split(",") if t.strip()]:
                owner, attr = spec.split(":")
                tgt = optimizer if owner == "obj" else importlib.import_module(owner)
                if not hasattr(tgt, attr):      # one list serves several optimizers: skip what is absent
                    continue
                if owner == "obj":
                    setattr(optimizer, attr, _wrap_ranged(getattr(optimizer, attr), "m:" + attr, self.sec_timer))
                else:
                    mod = importlib.import_module(owner)
                    setattr(mod, attr, _wrap_ranged(getattr(mod, attr), "f:" + attr, self.sec_timer))

    def _range_open(self, name):
        if self._wprof is None:
            return None
        rf = torch.profiler.record_function(name)
        rf.__enter__()
        return rf

    @staticmethod
    def _range_close(rf):
        if rf is not None:
            rf.__exit__(None, None, None)

    def _forced_refreshes(self, n: int = 2):
        """LORA_PROFILE_FORCE_REFRESH=<step>: after that step, run the Nystrom refresh n times with
        force=True, each under its own profiler (call 1 = first refresh of the process, cuSOLVER /
        allocator first-use included; call 2 = steady). Mutates optimizer state: profile-only runs."""
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
        os.makedirs(self.window_dir, exist_ok=True)
        for c in range(1, n + 1):
            _sync()
            t0 = time.perf_counter()
            with profile(activities=acts, record_shapes=True) as prof:
                self.optimizer._lowrank_refresh(force=True)
                _sync()
            wall = time.perf_counter() - t0
            t1 = time.perf_counter()
            self.optimizer._lowrank_refresh(force=True)
            _sync()
            wall_np = time.perf_counter() - t1
            prof.export_chrome_trace(os.path.join(self.window_dir, f"refresh{c}_trace.json"))
            with open(os.path.join(self.window_dir, f"refresh{c}_tables.txt"), "w") as f:
                f.write(f"forced refresh call {c}: profiled wall {wall:.3f} s; next unprofiled call {wall_np:.3f} s\n")
                ka = prof.key_averages()
                for sort in ("self_cuda_time_total", "self_cpu_time_total", "cpu_time_total"):
                    f.write(f"===== sorted by {sort} =====\n")
                    f.write(ka.table(sort_by=sort, row_limit=50, max_name_column_width=90) + "\n")

    def _window_start(self):
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
        self._wprof = profile(activities=acts, record_shapes=True)
        self._wprof.__enter__()

    def _window_stop(self):
        prof, self._wprof = self._wprof, None
        prof.__exit__(None, None, None)
        os.makedirs(self.window_dir, exist_ok=True)
        prof.export_chrome_trace(os.path.join(self.window_dir, "trace.json"))
        ka = prof.key_averages()
        with open(os.path.join(self.window_dir, "tables.txt"), "w") as f:
            for sort in ("self_cuda_time_total", "self_cpu_time_total", "cuda_time_total", "cpu_time_total"):
                f.write(f"===== steps {self.window[0]}..{self.window[1]} sorted by {sort} =====\n")
                f.write(ka.table(sort_by=sort, row_limit=60, max_name_column_width=90) + "\n")

    def mark_start(self) -> None:
        """Reference point for the first step's `step_sec` (call right before the loop)."""
        _sync()
        self._t_prev = time.perf_counter()

    def step_fn(self, step: int):
        """A zero-arg callable that `run_one_train_step` calls in place of `optimizer.step`."""
        def run():
            self._range_close(self._head_rf)
            self._head_rf = None
            self._refresh_sec = 0.0
            if self.sec_timer is not None:
                self.sec_timer.reset()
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
            if self.sec_timer is not None:
                self.last["sections"] = {k: [int(v["n"]), round(v["total_ms"], 4)]
                                         for k, v in self.sec_timer.summary().items()}
            self._post_rf = self._range_open("post_step")
        return run

    def end_step(self, step: int) -> dict:
        """Call once at the end of a loop iteration; returns the event payload for this step."""
        self._range_close(self._post_rf)
        self._post_rf = None
        _sync()
        t = time.perf_counter()
        step_sec = None if self._t_prev is None else t - self._t_prev
        self._t_prev = t
        fr = os.environ.get("LORA_PROFILE_FORCE_REFRESH", "").strip()
        if fr and step == int(fr) and self.has_refresh:
            self._forced_refreshes()
        if self.window is not None:
            if self._wprof is not None and step >= self.window[1]:
                self._window_stop()
            elif self._wprof is None and step == self.window[0] - 1:
                self._window_start()
            # pre_opt: from this step's end to the next optimizer.step call; it encloses the
            # kernel's own ranges (data / forward / ...), the analysis subtracts children.
            self._head_rf = self._range_open("pre_opt")
        return {"event": "optim_step_time", "step": int(step), "step_sec": step_sec, **self.last}

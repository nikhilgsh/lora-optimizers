"""Per-step wall and optimizer-phase timing of one train_lora.py run (the dense_h2h smoke).

Usage: python results/dense_h2h/profile_run.py <out.json> -- <train_lora.py argv...>

Wraps LowRankCurvatureWhitenLoRA methods with torch.cuda.synchronize() + perf_counter timers (eager phases only; a
compiled step is timed as a whole) and runs train_lora.py's main with the given argv. Writes per-step records:
wall (end of one optimizer step to the end of the next = forward/backward + optimizer), opt (the optimizer.step call),
refresh (`_lowrank_refresh`: polon's refit + the dense eigh), dense_refresh (`_dense_refresh` only), refit
(`_refresh_members`, polon's unread refit under --lowrank_dense_ref), observe (`_lowrank_observe`, eager step only),
the realized δ_eff per side at each refresh (damping_ref="mean"), and the peak CUDA memory.
"""
import json
import os
import runpy
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)    # bootstrap: the wrapper imports the package before train_lora.py runs it as __main__
from lora_playground import optim as O  # noqa: E402

out_path, argv = sys.argv[1], sys.argv[sys.argv.index("--") + 1:]
REC = {"steps": [], "dde": [], "argv": argv}
_acc = {}
_last = [None]


def _timed(name, fn):
    def wrap(self, *a, **kw):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            return fn(self, *a, **kw)
        finally:
            torch.cuda.synchronize()
            _acc[name] = _acc.get(name, 0.0) + time.perf_counter() - t0
    return wrap


C = O.LowRankCurvatureWhitenLoRA
for nm in ("_lowrank_refresh", "_dense_refresh", "_refresh_members", "_lowrank_observe"):
    setattr(C, nm, _timed(nm.lstrip("_"), getattr(C, nm)))
_orig_dense_refresh = C._dense_refresh


def _dense_refresh_log(self, s, js, *a, **kw):
    r = _orig_dense_refresh(self, s, js, *a, **kw)
    if "dde" in s and js and kw.get("td", "Td") == "Td":
        d = int(s["Td"].shape[-1])
        for j in js:
            dg = s["Td"][j].diagonal()
            REC["dde"].append({"step": int(self.pair_state[0]["step"]), "d": d, "dde": s["dde"][j].item(),
                               "c_mean_over_max": (self._dense_delta() * dg.mean() / dg.amax()).item()})
    return r


C._dense_refresh = _dense_refresh_log
_orig_step = C.step


def _step(self, *a, **kw):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _acc.clear()
    r = _orig_step(self, *a, **kw)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    rec = {"step": int(self.pair_state[0]["step"]), "opt": t1 - t0, **{k: v for k, v in _acc.items()}}
    if _last[0] is not None:
        rec["wall"] = t1 - _last[0]
    _last[0] = t1
    rec["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    REC["steps"].append(rec)
    with open(out_path, "w") as f:
        json.dump(REC, f)
    return r


C.step = _step
sys.argv = [os.path.join(ROOT, "train_lora.py")] + argv
os.chdir(ROOT)
runpy.run_path(os.path.join(ROOT, "train_lora.py"), run_name="__main__")

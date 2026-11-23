"""torch.profiler attribution of the recipe-vs-DiMuon per-step gap (B16) and of one Nystrom refresh.

Runs each arm's PRODUCTION argv (recipe_vs_dimuon_timing.production_argv, + the final timing flags
--step_compile --step_compile_mode reduce-overhead --optim_diagnostics_every 1000 --merged_step_every 1000)
through train_lora.py with --optim_step_timing and the env-gated window profiler of
lora_playground/optim_step_timing.py (LORA_PROFILE_WINDOW / LORA_PROFILE_DIR / LORA_PROFILE_FORCE_REFRESH).

  python scripts/bench/profile_recipe_vs_dimuon.py run --out_dir results/timing/profile_b16 --only recipe_b16
  python scripts/bench/profile_recipe_vs_dimuon.py analyze --out_dir results/timing/profile_b16
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import shlex
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # bootstrap: sibling bench script, not a package
from recipe_vs_dimuon_timing import CELLS, ROOT, production_argv  # noqa: E402

FINAL_FLAGS = ["--optim_diagnostics_every", "1000", "--merged_step_every", "1000",
               "--step_compile", "--step_compile_mode", "reduce-overhead"]
TOP = ["zero_grad", "data", "forward", "backward", "loss_sync", "global_norms", "optimizer.step", "post_step"]


def run(out_dir: Path, only, window, halt, force_refresh, eager, extra=()):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, log, _, _ in CELLS:
        if name not in only:
            continue
        argv, _ = production_argv(log)
        argv += FINAL_FLAGS if not eager else FINAL_FLAGS[:4]
        argv += [*extra, "--halt_after_step", str(halt), "--optim_step_timing"]
        tag = name + ("_eager" if eager else "")
        env = dict(os.environ, LORA_PROFILE_WINDOW=window, LORA_PROFILE_DIR=str(out_dir / tag),
                   TORCHINDUCTOR_CACHE_DIR=f"/tmp/inductor_{os.environ.get('USER', 'u')}_{name}")
        if force_refresh and name.startswith("recipe"):
            env["LORA_PROFILE_FORCE_REFRESH"] = str(force_refresh)
        cmd = [sys.executable, "-u", "train_lora.py", *argv]
        print(f"[{tag}] {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
        with open(out_dir / f"{tag}.out", "w") as fo, open(out_dir / f"{tag}.err", "w") as fe:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=fo, stderr=fe, env=env)
        print(f"[{tag}] exit {rc}", flush=True)


CKPT_LOG = "logs/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/run_info/logs/log_1.out"
CKPT = "/mnt/ceph/users/nghosh/lora_ckpt/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1/ckpt_step1125"


def refresh_ckpt(out_dir: Path, log=CKPT_LOG, ckpt=CKPT):
    """Forced refresh on a late production optimizer state: resume the step-1125 checkpoint, take one step
    (max_steps 1125 -> 1126 so the loop runs; the lr schedule is irrelevant to the refresh cost), then
    LORA_PROFILE_FORCE_REFRESH runs two profiled + two unprofiled forced refreshes."""
    argv, _ = production_argv(log)
    for flag in ("--checkpoint_keep_fracs", "--persist_probe_modules"):    # need --checkpoint_dir (dropped)
        if flag in argv:
            i = argv.index(flag)
            del argv[i:i + 2]
    argv += ["--resume_from", ckpt, "--max_steps", "1126", "--halt_after_step", "1126", "--optim_step_timing"]
    out_dir.mkdir(parents=True, exist_ok=True)
    # The checkpoint's own lineage identity (its sweep task), so the resume is an ordinary continuation; no
    # --checkpoint_dir is passed, so nothing is written back.
    env = dict(os.environ, LORA_CHECKPOINT_IDENTITY="mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128/task_1",
               LORA_PROFILE_DIR=str(out_dir / "refresh_ckpt1125"), LORA_PROFILE_FORCE_REFRESH="1126",
               TORCHINDUCTOR_CACHE_DIR=f"/tmp/inductor_{os.environ.get('USER', 'u')}_refresh_ckpt")
    cmd = [sys.executable, "-u", "train_lora.py", *argv]
    print(f"[refresh_ckpt1125] {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    with open(out_dir / "refresh_ckpt1125.out", "w") as fo, open(out_dir / "refresh_ckpt1125.err", "w") as fe:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=fo, stderr=fe, env=env)
    print(f"[refresh_ckpt1125] exit {rc}", flush=True)


def _top_name(n):
    if n.startswith("Optimizer.step#"):
        return "optimizer.step"
    return n if n in TOP else None


def analyze_trace(path: Path, n_steps: int):
    """Per-step ms by top-level range: CPU wall of the range on the main thread, and GPU kernel busy time
    of the kernels LAUNCHED inside it (any thread: autograd launches backward from its own thread)."""
    ev = json.loads(path.read_text())["traceEvents"]
    ranges = [e for e in ev if e.get("ph") == "X" and e.get("cat") == "user_annotation"]
    main_tid = next(e["tid"] for e in ranges if e["name"] in ("pre_opt", "post_step"))
    top = sorted([(e["ts"], e["ts"] + e["dur"], _top_name(e["name"])) for e in ranges
                  if e["tid"] == main_tid and _top_name(e["name"])], key=lambda x: x[0])
    inner = sorted([(e["ts"], e["ts"] + e["dur"], e["name"]) for e in ranges
                    if e["name"].startswith(("m:", "f:"))], key=lambda x: x[0])
    starts = [t[0] for t in top]
    launch = {e["args"]["correlation"]: e["ts"] for e in ev
              if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in e.get("args", {})}
    gpu = [e for e in ev if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and e.get("ph") == "X"]
    cpu_ms, gpu_ms, kern = defaultdict(float), defaultdict(float), defaultdict(lambda: defaultdict(float))
    for a, b, n in top:
        cpu_ms[n] += (b - a) / 1e3
    for k in gpu:
        t = launch.get(k["args"].get("correlation"))
        cat = "unattributed(pre_opt)"
        if t is not None:
            i = bisect.bisect_right(starts, t) - 1
            if i >= 0 and top[i][0] <= t <= top[i][1]:
                cat = top[i][2]
        gpu_ms[cat] += k["dur"] / 1e3
        kern[cat][k["name"][:80]] += k["dur"] / 1e3
    # GPU busy / idle over the window
    iv = sorted((k["ts"], k["ts"] + k["dur"]) for k in gpu)
    busy, cur = 0.0, None
    for a, b in iv:
        if cur is None or a > cur[1]:
            if cur:
                busy += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur:
        busy += cur[1] - cur[0]
    pre = [e for e in ranges if e["name"] == "pre_opt" and e["tid"] == main_tid]
    post = [e for e in ranges if e["name"] == "post_step" and e["tid"] == main_tid]
    span = (max(e["ts"] + e["dur"] for e in post) - min(e["ts"] for e in pre)) / 1e3 if pre and post else float("nan")
    syncs = defaultdict(lambda: [0, 0.0])
    for e in ev:
        if e.get("cat") == "cuda_runtime" and e["name"] in ("cudaStreamSynchronize", "cudaDeviceSynchronize",
                                                             "cudaMemcpyAsync", "cudaEventSynchronize"):
            t = e["ts"]
            i = bisect.bisect_right(starts, t) - 1
            cat = top[i][2] if i >= 0 and top[i][0] <= t <= top[i][1] else "pre_opt(other)"
            syncs[(cat, e["name"])][0] += 1
            syncs[(cat, e["name"])][1] += e["dur"] / 1e3
    inner_ms = defaultdict(float)
    for a, b, n in inner:
        inner_ms[n] += (b - a) / 1e3
    f = 1.0 / n_steps
    return {"cpu": {k: v * f for k, v in cpu_ms.items()}, "gpu": {k: v * f for k, v in gpu_ms.items()},
            "kern": {c: sorted(((n, v * f) for n, v in d.items()), key=lambda x: -x[1])[:12] for c, d in kern.items()},
            "busy_ms": busy / 1e3 * f, "span_ms": span * f,
            "syncs": {f"{c} {n}": (cnt * f, ms * f) for (c, n), (cnt, ms) in syncs.items()},
            "inner": {k: v * f for k, v in inner_ms.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze", "refresh_ckpt"])
    ap.add_argument("--out_dir", default="results/timing/profile_b16")
    ap.add_argument("--only", default="recipe_b16,dimuon_b16")
    ap.add_argument("--window", default="8:14")
    ap.add_argument("--halt", type=int, default=15)
    ap.add_argument("--force_refresh", type=int, default=15)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--extra", default="", help="argv appended after the final flags (shell-quoted), e.g. a batch size")
    a = ap.parse_args()
    out = ROOT / a.out_dir
    if a.cmd == "refresh_ckpt":
        refresh_ckpt(out)
        return
    if a.cmd == "run":
        run(out, a.only.split(","), a.window, a.halt, a.force_refresh, a.eager, shlex.split(a.extra))
        return
    w0, w1 = (int(x) for x in a.window.split(":"))
    for tag in a.only.split(","):
        p = out / tag / "trace.json"
        if p.exists():
            print(f"===== {tag} =====")
            print(json.dumps(analyze_trace(p, w1 - w0 + 1), indent=1))


if __name__ == "__main__":
    main()

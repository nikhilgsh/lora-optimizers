"""analyze.py <unit dir>: timings (train.out optim_step_time, steps 40-60) + trace.json attribution inside
Optimizer.step: every GPU op is attributed to the range path (m:/f:/s: record_functions) open on the main thread
when it was LAUNCHED (correlation id). Writes <dir>/analysis.json and prints tables."""
import json
import statistics as stt
import sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1])
lo, hi = 40, 60

# ---- timings
ev = []
for line in open(d / "train.out"):
    line = line.strip()
    if line.startswith("{") and '"optim_step_time"' in line:
        try:
            ev.append(json.loads(line))
        except json.JSONDecodeError:
            pass
win = [e for e in ev if lo <= e["step"] <= hi]
med = lambda xs: stt.median(xs) if xs else float("nan")
step_ms = med([e["step_sec"] * 1e3 for e in win if e.get("step_sec")])
opt_ms = med([e["optim_sec"] * 1e3 for e in win])
ref_ms = med([e["refresh_sec"] * 1e3 for e in win])
secs = defaultdict(list)
for e in win:
    for k, (n, t) in (e.get("sections") or {}).items():
        secs[k].append((n, t))
sec_med = {k: (v[0][0], med([t for _, t in v])) for k, v in secs.items()}
print(f"steps {lo}-{hi}: n={len(win)} step_ms(med)={step_ms:.1f} optim_ms(med)={opt_ms:.1f} "
      f"({100 * opt_ms / step_ms:.1f}% of step) refresh_ms(med)={ref_ms:.2f}")
print("min/max optim_ms", min(e["optim_sec"] for e in win) * 1e3, max(e["optim_sec"] for e in win) * 1e3)

# ---- trace
tr = json.loads((d / "trace.json").read_text())["traceEvents"]
X = [e for e in tr if e.get("ph") == "X"]
opt = sorted([e for e in X if e.get("cat") == "user_annotation" and e["name"].startswith("Optimizer.step#")],
             key=lambda e: e["ts"])
main_tid = opt[0]["tid"]
nst = len(opt)
ann = [e for e in X if e.get("cat") == "user_annotation" and e["tid"] == main_tid
       and e["name"].startswith(("m:", "f:", "s:"))]
rt = [e for e in X if e.get("cat") in ("cuda_runtime", "cuda_driver") and e["tid"] == main_tid]
gpu = [e for e in X if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]

res = {"step_ms": step_ms, "optim_ms": opt_ms, "refresh_ms": ref_ms, "sections_med": sec_med, "steps": []}
cuda_by = defaultdict(float)
launch_by = defaultdict(int)
sync_by = defaultdict(lambda: [0, 0.0])
kern_by = defaultdict(lambda: defaultdict(float))
for o in opt:
    a, b = o["ts"], o["ts"] + o["dur"]
    # sweep: annotation boundaries + runtime events, nested on one thread
    pts = []
    for e in ann:
        if a <= e["ts"] and e["ts"] + e["dur"] <= b:
            pts.append((e["ts"], 0, e["name"]))
            pts.append((e["ts"] + e["dur"], -1, None))
    rts = [e for e in rt if a <= e["ts"] <= b]
    for i, e in enumerate(rts):
        pts.append((e["ts"], 1, i))
    pts.sort(key=lambda p: (p[0], p[1]))
    stack, path_of = [], {}
    for t, kind, x in pts:
        if kind == 0:
            stack.append(x)
        elif kind == -1:
            if stack:
                stack.pop()
        else:
            path_of[x] = "/".join(stack) or "(step body)"
    corr = {}
    n_launch = 0
    st = {"cpu_ms": o["dur"] / 1e3, "launches": 0, "syncs": defaultdict(lambda: [0, 0.0])}
    for i, e in enumerate(rts):
        p = path_of[i]
        c = e.get("args", {}).get("correlation")
        if c is not None:
            corr[c] = p
        nm = e["name"]
        if "LaunchKernel" in nm or nm in ("cudaGraphLaunch",):
            st["launches"] += 1
            launch_by[p] += 1
        if nm in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize") or \
                (nm == "cudaMemcpyAsync"):
            st["syncs"][nm][0] += 1
            st["syncs"][nm][1] += e["dur"] / 1e3
            sync_by[(p, nm)][0] += 1
            sync_by[(p, nm)][1] += e["dur"] / 1e3
    ks = [k for k in gpu if k.get("args", {}).get("correlation") in corr]
    st["gpu_ms"] = sum(k["dur"] for k in ks) / 1e3
    iv = sorted((k["ts"], k["ts"] + k["dur"]) for k in ks)
    if iv:
        st["gpu_span_ms"] = (max(x[1] for x in iv) - iv[0][0]) / 1e3
    for k in ks:
        p = corr[k["args"]["correlation"]]
        cuda_by[p] += k["dur"] / 1e3
        kern_by[p][k["name"][:70]] += k["dur"] / 1e3
    st["syncs"] = {k: v for k, v in st["syncs"].items()}
    res["steps"].append(st)

# whole-step GPU busy across the window (all kernels, any thread), per step
iv = sorted((k["ts"], k["ts"] + k["dur"]) for k in gpu)
busy, cur = 0.0, None
for x, y in iv:
    if cur is None or x > cur[1]:
        if cur:
            busy += cur[1] - cur[0]
        cur = [x, y]
    else:
        cur[1] = max(cur[1], y)
if cur:
    busy += cur[1] - cur[0]
res["window_gpu_busy_ms_per_step"] = busy / 1e3 / nst
res["window_kernel_sum_ms_per_step"] = sum(k["dur"] for k in gpu) / 1e3 / nst
f = 1.0 / nst
res["cuda_by_path"] = {k: v * f for k, v in sorted(cuda_by.items(), key=lambda x: -x[1])}
res["launch_by_path"] = {k: v * f for k, v in sorted(launch_by.items(), key=lambda x: -x[1])}
res["sync_by_path"] = {f"{p} | {n}": (c * f, t * f) for (p, n), (c, t) in sorted(sync_by.items(), key=lambda x: -x[1][1])}
res["kern_by_path"] = {p: sorted(((n, v * f) for n, v in dd.items()), key=lambda x: -x[1])[:6]
                       for p, dd in kern_by.items()}
(d / "analysis.json").write_text(json.dumps(res, indent=1))
tot = sum(res["cuda_by_path"].values())
print(f"profiled steps {nst}: per step cpu_ms {[round(s['cpu_ms'],1) for s in res['steps']]} "
      f"gpu_ms {[round(s['gpu_ms'],1) for s in res['steps']]} launches {[s['launches'] for s in res['steps']]}")
print(f"window GPU busy/step {res['window_gpu_busy_ms_per_step']:.1f} ms, kernel sum/step {res['window_kernel_sum_ms_per_step']:.1f}")
print(f"--- CUDA ms per step by launch path (total {tot:.2f})")
for k, v in res["cuda_by_path"].items():
    if v > 0.01:
        print(f"{v:8.3f} {100 * v / tot:5.1f}%  L={res['launch_by_path'].get(k, 0):6.0f}  {k}")
print("--- syncs per step (count, ms)")
for k, (c, t) in res["sync_by_path"].items():
    print(f"{c:6.1f} {t:8.3f}  {k}")
print("--- sections (CudaTimer, median ms over steps 40-60)")
for k, (n, t) in sorted(sec_med.items(), key=lambda x: -x[1][1]):
    print(f"{t:8.3f} n={n:.0f} {k}")

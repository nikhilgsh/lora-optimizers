"""Fast optimizer-only step timing, PRODUCTION argv: no model load, no model compile, no data. Each arm is the
production command line of a timing cell (scripts/bench/recipe_vs_dimuon_timing.CELLS) plus extra flags, parsed by
train.py's parser and built by train.py's build_optimizer_from_args on a stand-in module with Llama-3.2-1B's 112
all-linear LoRA pairs at r = 256 (scripts/bench/optim_step_time.Model); the step is compiled as train.py compiles it
(enable_step_compile, same arguments). Random gradients (scale 1e-3) are written into the existing .grad tensors in
place (stacked-state views stay attached). GPU time of optimizer.step() by CUDA events, median over --steps after
--warmup; no periodic refresh falls in the window (production refresh every 200 steps).

The step's GPU work does not depend on the batch size or the gradient values (refresh aside), so one number per arm
stands for B1 and B16; validate against a full-model profile (scripts/bench/profile_recipe_vs_dimuon.py) once per
harness change.

  python scripts/bench/optim_step_fast.py \\
      --arm "rc=recipe_b16:--cw_fold_apply --cw_stacked_state" --arm "dm=dimuon_b16:--dimuon_stacked_state"
"""
import argparse
import json
import os
import shlex
import sys
import time

import torch

from lora_playground import train as T
from scripts.bench.optim_step_time import Model
from scripts.bench.recipe_vs_dimuon_timing import CELLS, production_argv

FULLGRAPH = False
FINAL = ["--optim_diagnostics_every", "1000", "--merged_step_every", "1000", "--step_compile",
         "--step_compile_mode", "reduce-overhead"]


def build(cell, extra):
    log = next(l for n, l, _, _ in CELLS if n == cell)
    argv, _ = production_argv(log)
    args = T.make_parser().parse_args(argv + FINAL + shlex.split(extra))
    tf32 = not args.no_tf32                     # train.py's device setup
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    eff, _ = T.resolve_effective_optimizer(args)
    torch.manual_seed(0)
    m = Model(args.lora_r, 16).cuda()
    for mod in m.mods:
        torch.nn.init.normal_(mod.lora_A["default"].weight, std=0.02)
        torch.nn.init.normal_(mod.lora_B["default"].weight, std=0.02)
    opt, _ = T.build_optimizer_from_args(args, m, eff, None, None)
    from lora_playground.step_compile import enable_step_compile, fused_arg, is_dimuon_ref
    mode = None if args.step_compile_mode == "default" else args.step_compile_mode
    enable_step_compile(opt, mode=mode, whole_step=is_dimuon_ref(opt), fullgraph=FULLGRAPH,   # FULLGRAPH: a graph
                        stacked=bool(getattr(args, "dimuon_stacked_state", False)),         # break raises
                        fused=fused_arg(args),
                        cuda_graph=bool(getattr(args, "optim_cuda_graph", False)))
    return m, opt, eff


def time_arm(name, cell, extra, steps, warmup, refresh=0, refresh_profile=False, grad_model="iid", profile_steps=0,
             profile_top=15):
    t0 = time.perf_counter()
    torch._dynamo.reset()       # a warm worker builds many optimizers: without this the recompile limit is hit and
    #                             the step silently falls back to eager (2.4x slower medians)
    m, opt, eff = build(cell, extra)
    ps = list(m.parameters())
    g = torch.Generator(device="cuda").manual_seed(0)
    grads = [torch.randn(p.shape, device="cuda", generator=g) * 1e-3 for p in ps]
    # structured gradients (grad_model="lowrank"): per matrix a fixed rank-32 basis with power-law scales and fresh
    # coefficients each step, plus 5% isotropic noise -- distinct eigenvalues, so the Nystrom refresh sees a
    # realistic, non-degenerate sketch (isotropic noise alone makes eigh fail on repeated eigenvalues)
    basis = ([(torch.randn(p.shape[0], 32, device="cuda", generator=g), torch.randn(32, p.shape[1], device="cuda",
                                                                                 generator=g)) for p in ps]
             if grad_model == "lowrank" else None)
    scales = torch.arange(1, 33, device="cuda", dtype=torch.float32) ** -1.0

    def fill():
        for i, (p, gr) in enumerate(zip(ps, grads)):
            if basis is not None:
                L, R = basis[i]
                c = torch.randn(32, device="cuda", generator=g) * scales
                gr = (L * c) @ R * (1e-3 / 32 ** 0.5) + 0.05 * torch.randn_like(gr) * 1e-3
            if p.grad is None:
                p.grad = gr.clone()
            else:
                p.grad.copy_(gr)

    for _ in range(warmup):
        fill()
        opt.step()
    torch.cuda.synchronize()
    ms, phase = [], []
    for _ in range(steps):
        fill()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        opt.step()
        e1.record()
        torch.cuda.synchronize()
        ms.append(e0.elapsed_time(e1))
        phase.append("reuse" if getattr(opt, "_mfro_reuse", False) else "recompute")   # cw_mfro_s_every
    rms = []
    if refresh_profile:
        from torch.profiler import ProfilerActivity, profile
        opt._lowrank_refresh(force=True)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            opt._lowrank_refresh(force=True)
            torch.cuda.synchronize()
        print(f"## refresh profile {name}")
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=18))
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12))
    for _ in range(refresh):            # forced Nystrom refresh, timed alone (synchronized wall)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        opt._lowrank_refresh(force=True)
        torch.cuda.synchronize()
        rms.append((time.perf_counter() - t1) * 1e3)
    kern = None
    if profile_steps:
        from collections import defaultdict
        from torch.profiler import ProfilerActivity, profile

        def cls(n):
            if "gemm" in n or "Kernel2" in n or "cublas" in n.lower() or "xmma" in n or "sm90" in n or "sm100" in n:
                return "gemm_tf32/fp32" if ("s1688" in n or "sgemm" in n or "tf32" in n) else "gemm_other"
            if n.startswith("triton_"):
                return "triton_" + n.split("_")[1]
            return "other"
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(profile_steps):
                fill()
                opt.step()
            torch.cuda.synchronize()
        agg = defaultdict(lambda: [0, 0.0])
        for e in prof.events():
            if e.device_type.name == "CUDA" and e.device_time_total > 0:
                a = agg[cls(e.name)]
                a[0] += 1
                a[1] += e.device_time_total / 1e3
        kern = {k: [round(v[0] / profile_steps), round(v[1] / profile_steps, 3)] for k, v in agg.items()}
        per = defaultdict(lambda: [0, 0.0])
        for e in prof.events():
            if e.device_type.name == "CUDA" and e.device_time_total > 0:
                q = per[e.name[:70]]
                q[0] += 1
                q[1] += e.device_time_total / 1e3
        kern["_top"] = [[n, round(c / profile_steps), round(t / profile_steps, 3)]
                        for n, (c, t) in sorted(per.items(), key=lambda x: -x[1][1])[:profile_top]]
    finite = all(torch.isfinite(p).all().item() for p in ps)
    by_phase = {k: torch.tensor([x for x, ph in zip(ms, phase) if ph == k]) for k in set(phase)}
    ms = torch.tensor(ms)
    rec = {"arm": name, "cell": cell, "optimizer": eff, "extra": extra, "median_ms": round(ms.median().item(), 3),
           "mean_ms": round(ms.mean().item(), 3),
           "phase_median_ms": {k: [round(v.median().item(), 3), len(v)] for k, v in by_phase.items()},
           "min_ms": round(ms.min().item(), 3), "finite": finite, "wall_s": round(time.perf_counter() - t0, 1),
           "refresh_ms": [round(x, 1) for x in rms], "kernels_per_class_ms": kern, "torch": torch.__version__}
    del opt, m
    torch.cuda.empty_cache()
    return rec


def compare_arms(arms, steps):
    """Exactness check of arm B against arm A (both "name=cell:extra"): the same initial parameters and the same
    gradients for `steps` steps; max over matrices of ‖Δ_A - Δ_B‖_F / ‖Δ_A‖_F (Δ = parameter minus its start), after
    one step and after all of them, beside the floor: arm A against itself with every gradient scaled by (1 + 2^-23)."""
    torch._dynamo.reset()
    specs = [(a.split("=", 1)[0], *a.split("=", 1)[1].split(":", 1)) for a in arms]
    (na, ca, ea), (nb, cb, eb) = specs
    runs = [build(ca, ea), build(cb, eb), build(ca, ea)]
    ps = [list(m.parameters()) for m, _, _ in runs]
    p0 = [p.detach().clone() for p in ps[0]]

    def rel(x, y):
        return max(((a - b).norm() / (a - q).norm().clamp_min(1e-30)).item() for a, b, q in zip(x, y, p0))
    out = {}
    for t in range(steps):
        g = torch.Generator(device="cuda").manual_seed(100 + t)
        grads = [torch.randn(p.shape, device="cuda", generator=g) * 1e-3 for p in ps[0]]
        for k, (m, opt, _) in enumerate(runs):
            for p, gr in zip(ps[k], grads):
                gr = gr * (1 + 2.0 ** -23) if k == 2 else gr
                if p.grad is None:
                    p.grad = gr.clone()
                else:
                    p.grad.copy_(gr)
            opt.step()
        if t in (1, steps - 1):     # step 0 is the eager first step in every arm
            out[f"step{t + 1}"] = {"rel_B_vs_A": rel([p.detach() for p in ps[0]], [p.detach() for p in ps[1]]),
                                   "floor_A_1ulp": rel([p.detach() for p in ps[0]], [p.detach() for p in ps[2]])}
            fa, fb = (getattr(runs[k][1], "_fold_amax", None) for k in (0, 1))
            if fa and fb and fa.keys() == fb.keys():     # fold_fp16's stored max|a| (the next step's scales)
                for tag, ks in (("fold", [k for k in fa if not k[1].startswith("sk")]),
                                ("sketch", [k for k in fa if k[1].startswith("sk")])):
                    if ks:
                        out[f"step{t + 1}"][f"{tag}_amax_equal"] = all(torch.equal(fa[k], fb[k]) for k in ks)
    rec = {"compare": [na, nb], **out}
    del runs
    torch.cuda.empty_cache()
    return rec


def _snapshot(opt):
    """Every container reachable from the optimizer's attributes (and the stacked DiMuon buffers), with a clone of
    each tensor in it: `_restore` puts back the original entries (dropping anything added since, e.g. a refresh's new
    probe columns) and copies the saved values into the original tensors."""
    seen, saved = set(), []

    def walk(x):
        if id(x) in seen:
            return
        if isinstance(x, dict):
            seen.add(id(x))
            saved.append((x, dict(x)))
            for v in list(x.values()):
                walk(v)
        elif isinstance(x, list):
            seen.add(id(x))
            saved.append((x, list(x)))
            for v in x:
                walk(v)
        elif isinstance(x, tuple):
            seen.add(id(x))
            for v in x:
                walk(v)
        elif isinstance(x, torch.Tensor):
            seen.add(id(x))
            saved.append((x, x.detach().clone()))
        elif type(x).__name__ == "_DimuonStacks":
            seen.add(id(x))
            walk(x.groups)
    scalars = {k: v for k, v in vars(opt).items() if isinstance(v, (int, float, bool, str, type(None)))}
    for k, v in vars(opt).items():
        if k not in ("step",):
            walk(v)
    return scalars, saved


def _restore(opt, snap):
    scalars, saved = snap
    for k, v in scalars.items():
        setattr(opt, k, v)
    with torch.no_grad():
        for obj, val in saved:
            if isinstance(obj, torch.Tensor):
                obj.copy_(val)
            elif isinstance(obj, dict):
                obj.clear()
                obj.update(val)
            else:
                obj[:] = val


def graph_exact(spec, steps, warm):
    """Exactness of --optim_cuda_graph on ONE compiled instance: after `warm` steps, snapshot the optimizer; run
    `steps` steps replaying the captured graph, record every tensor; restore the snapshot and run the same steps with
    replay off (the same compiled callable, called directly); report max |Δ| over all optimizer tensors and the
    parameters, and how many differ. Two separately built optimizers are not a usable reference: Inductor compiles
    each instance separately and their steps already differ at float rounding."""
    torch._dynamo.reset()
    name, rest = spec.split("=", 1)
    cell, extra = rest.split(":", 1)
    m, opt, _ = build(cell, extra)
    ps = list(m.parameters())
    cg = getattr(opt, "_step_compile_cuda_graph", None)

    def set_graph(on):
        if cg is not None:
            cg["on"] = on
        else:
            opt._cuda_graph = on

    def run(t0, n, scale=1.0):
        for t in range(t0, t0 + n):
            g = torch.Generator(device="cuda").manual_seed(100 + t)
            for p in ps:
                gr = torch.randn(p.shape, device="cuda", generator=g) * 1e-3 * scale
                if p.grad is None:
                    p.grad = gr
                else:
                    p.grad.copy_(gr)
            opt.step()
        torch.cuda.synchronize()
    run(0, warm)
    snap = _snapshot(opt)
    p0 = [p.detach().clone() for p in ps]
    n_cap = [0]
    orig = torch.cuda.CUDAGraph.capture_end

    def counted(self):
        n_cap[0] += 1
        return orig(self)
    torch.cuda.CUDAGraph.capture_end = counted
    try:
        set_graph(True)
        # GRAPH_EXACT_PERTURB=1: the replayed run's gradients scaled by 1 + 2^-23 -- a known positive the check must flag
        run(warm, steps, 1.0 + 2.0 ** -23 if os.environ.get("GRAPH_EXACT_PERTURB") == "1" else 1.0)
    finally:
        torch.cuda.CUDAGraph.capture_end = orig
    after_graph = [x.detach().clone() for x, _ in snap[1] if isinstance(x, torch.Tensor)]
    p_graph = [p.detach().clone() for p in ps]
    _restore(opt, snap)
    set_graph(False)
    run(warm, steps)
    set_graph(True)
    after_plain = [x.detach().clone() for x, _ in snap[1] if isinstance(x, torch.Tensor)]
    p_plain = [p.detach().clone() for p in ps]
    pairs = list(zip(after_graph + p_graph, after_plain + p_plain))
    same = [torch.equal(a.reshape(-1).contiguous().view(torch.uint8), b.reshape(-1).contiguous().view(torch.uint8))
            for a, b in pairs]
    diffs = [(a.double() - b.double()).nan_to_num().abs().max().item() if a.numel() else 0.0 for a, b in pairs]
    rec = {"graph_exact": name, "extra": extra, "warm": warm, "steps": steps, "captures": n_cap[0],
           "tensors": len(pairs), "n_differ": len(same) - sum(same), "max_abs_diff": max(diffs, default=0.0),
           "param_moved": max((p - q).abs().max().item() for p, q in zip(p_plain, p0)), "bitwise": all(same)}
    del opt, m
    torch.cuda.empty_cache()
    return rec


def handle(argv):
    """ml_utils.worker target (mu-worker serve --target scripts.bench.optim_step_fast:handle): one request = one
    CLI invocation of this script, in a warm process (torch, CUDA, Inductor caches already up). Pass
    `--reload lora_playground.<mods>` on the request to pick up edited optimizer code without a restart.
    `--micro <module> <args...>`: instead run `<module>.main(<args>)` (a kernel microbench) in the same warm process;
    list the module in the request's --reload to pick up its edits."""
    if argv and argv[0] == "--micro":
        import importlib
        return {"records": importlib.import_module(argv[1]).main(argv[2:])}
    return {"records": main(argv)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help='"name=cell:extra flags"')
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=6)
    ap.add_argument("--out", default=None, help="append JSON lines here")
    ap.add_argument("--refresh", type=int, default=0, help="also time this many forced Nystrom refreshes")
    ap.add_argument("--refresh_profile", action="store_true", help="print a torch.profiler table of one refresh")
    ap.add_argument("--inductor", action="append", default=[],
                    help="key=value set on torch._inductor.config for this request (e.g. coordinate_descent_tuning=1); "
                         "for warm-worker requests, where env vars read at import time cannot change")
    ap.add_argument("--env", action="append", default=[], help="K=V set in os.environ for this request")
    ap.add_argument("--fullgraph", action="store_true", help="compile the recipe step with fullgraph=True")
    ap.add_argument("--reload_all", action="store_true",
                    help="warm worker: reload every loaded lora_playground module in dependency order "
                         "(ml_utils.reload_order) before the request, so edited code (and its importers) is used")
    ap.add_argument("--profile_steps", type=int, default=0,
                    help="profile this many steps after timing; report GPU kernel ms per step by kernel class")
    ap.add_argument("--profile_top", type=int, default=15, help="kernels listed in the profile's _top")
    ap.add_argument("--grad_model", choices=["iid", "lowrank"], default="iid",
                    help="iid: N(0, 1e-6) grads (step timing); lowrank: structured grads for refresh timing")
    ap.add_argument("--compare", type=int, default=0,
                    help="exactness instead of timing: two --arm (A, B), this many lockstep steps (compare_arms)")
    ap.add_argument("--graph_exact", type=int, default=0,
                    help="exactness of --optim_cuda_graph instead of timing: per --arm, this many steps replayed vs "
                         "the same steps ungraphed on the same compiled instance from one snapshot (graph_exact)")
    ap.add_argument("--graph_exact_warm", type=int, default=2,
                    help="steps before the snapshot (2: the eager first step and the ungraphed warm step, so the "
                         "replayed run starts with a capture)")
    a = ap.parse_args(argv)
    global FULLGRAPH
    FULLGRAPH = a.fullgraph
    import os
    if a.reload_all:
        from ml_utils.reload_order import reload_all
        reload_all("lora_playground")
        global T
        import lora_playground.train as T
    import torch._inductor.config as icfg
    saved_env, saved_cfg = {}, {}
    for kv in a.env:
        k, v = kv.split("=", 1)
        saved_env[k] = os.environ.get(k)
        os.environ[k] = v
    for kv in a.inductor:
        k, v = kv.split("=", 1)
        saved_cfg[k] = getattr(icfg, k)
        setattr(icfg, k, type(saved_cfg[k])(int(v)) if isinstance(saved_cfg[k], bool) else type(saved_cfg[k])(v))
    recs = []
    print(f"# {torch.cuda.get_device_name()}", flush=True)
    if a.compare:
        rec = compare_arms(a.arm, a.compare)
        print(json.dumps(rec), flush=True)
        recs.append(rec)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
    for spec in (a.arm if a.graph_exact else []):
        rec = graph_exact(spec, a.graph_exact, a.graph_exact_warm)
        print(json.dumps(rec), flush=True)
        recs.append(rec)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
    for spec in ([] if a.compare or a.graph_exact else a.arm):
        name, rest = spec.split("=", 1)
        cell, extra = rest.split(":", 1)
        rec = time_arm(name, cell, extra, a.steps, a.warmup, a.refresh, a.refresh_profile, a.grad_model,
                       a.profile_steps, a.profile_top)
        recs.append(rec)
        print(json.dumps(rec), flush=True)
        if a.out:
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
    for k, v in saved_env.items():        # a warm worker serves the next request with its original settings
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    for k, v in saved_cfg.items():
        setattr(icfg, k, v)
    return recs


if __name__ == "__main__":
    main()

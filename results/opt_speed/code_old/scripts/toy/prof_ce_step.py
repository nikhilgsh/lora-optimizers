"""Profile one single-cell CE-toy training step (polora / nys, B16, m=32, cal_a1) with torch.profiler.
Split of the per-step wall: GPU kernel time, CPU time in cudaLaunchKernel, host syncs (.item()/float() ->
aten::_local_scalar_dense -> cudaMemcpyAsync DtoH / cudaStreamSynchronize), rest = Python + dispatcher."""
import argparse, collections, json, sys, time
import torch, torch.nn as nn
from torch.profiler import profile, ProfilerActivity, record_function
sys.path.insert(0, "/mnt/ceph/users/nghosh/toysweep_src/scripts/toy")  # code snapshot of b1ecfed9 (git archive): bootstrap, not installable
import lora_teacher_ce as ce, lora_teacher_ce_batched as tb
from lora_playground.train import build_optimizer_from_args, build_scheduler, make_parser

opt = sys.argv[1]; lr = float(sys.argv[2]); out = sys.argv[3]
ap = argparse.ArgumentParser(); ce.add_args(ap); c = ap.parse_args([])
c.__dict__.update(dict(N=64000, base_scale=1.0, delta_scale=0.3, T_ref=0, opt=opt, B=16, m=32, lr=lr, seed=0, beta1=None))
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
pb = ce.make_problem(c, dev); net = ce.Net(c.d_in, c.d_h, c.V, c.r, c.seed).to(dev)
T = c.N // c.B
args = make_parser().parse_args(tb.cell_argv(c, lr, T))
optim, _ = build_optimizer_from_args(args, net, args.optimizer, None, None); sched = build_scheduler(args, optim)
g = torch.Generator(device=dev).manual_seed(1_000_000)
def step():
    with record_function("data"):
        x, p = ce.sample(pb, c, c.B * c.m, g, dev); y = torch.multinomial(p, 1, generator=g).squeeze(1)
    with record_function("fwd_bwd"):
        loss = nn.functional.cross_entropy(net.logits(x, pb), y); optim.zero_grad(set_to_none=True); loss.backward()
    with record_function("optim_step"):
        optim.step()
    sched.step()
for _ in range(200): step()          # past warm-up and at least one Nystrom refresh period (89 steps)
torch.cuda.synchronize()
n = 100; t0 = time.perf_counter()
for _ in range(n): step()
torch.cuda.synchronize(); wall_ms = (time.perf_counter() - t0) / n * 1e3
NP = 20
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True) as prof:
    for _ in range(NP): step()
    torch.cuda.synchronize()
ev = prof.events()
agg = collections.defaultdict(lambda: [0, 0.0])
gpu_kernel_us = 0.0; nk = 0
for e in ev:
    if e.device_type == torch.autograd.DeviceType.CUDA:
        gpu_kernel_us += e.device_time; nk += 1
    else:
        a = agg[e.name]; a[0] += 1; a[1] += e.cpu_time_total
def tot(names): return sum(agg[k][1] for k in names if k in agg) / NP / 1e3
def cnt(names): return sum(agg[k][0] for k in names if k in agg) / NP
launch = ["cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx"]
sync = ["cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpyAsync", "cudaMemcpy", "cudaEventSynchronize"]
rng = {k: agg[k][1] / NP / 1e3 for k in ("data", "fwd_bwd", "optim_step")}
# python call sites of the host syncs
sites = collections.Counter()
for e in ev:
    if e.name == "aten::_local_scalar_dense":
        st = [s for s in (e.stack or []) if ("lora_playground" in s or "toy/" in s)]
        sites[st[0] if st else "?"] += 1
res = dict(opt=opt, lr=lr, B=16, m=32, gpu=torch.cuda.get_device_name(0), wall_ms_per_step=round(wall_ms, 2),
           range_cpu_ms=rng, gpu_kernel_ms=round(gpu_kernel_us / NP / 1e3, 2), kernels_per_step=nk / NP,
           launch_cpu_ms=round(tot(launch), 2), launches_per_step=cnt(launch),
           sync_cpu_ms=round(tot(sync), 2), sync_calls_per_step=cnt(sync),
           local_scalar_dense_per_step=cnt(["aten::_local_scalar_dense"]),
           local_scalar_dense_ms=round(tot(["aten::_local_scalar_dense"]), 2),
           sync_sites={k: v / NP for k, v in sites.most_common(12)})
res["python_dispatch_rest_ms"] = round(wall_ms - res["launch_cpu_ms"] - res["sync_cpu_ms"], 2)
print(json.dumps(res, indent=1)); json.dump(res, open(out, "w"), indent=1)
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=25))

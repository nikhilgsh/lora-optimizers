"""Optimizer-step microbench for the CE LoRA toy: eager vs compiled ms per training step (both module-slot instances,
m1 + m2), B16 m32 cal_a1 shapes (d_in = d_h = 256, V = 512, r = 16), C cells per instance, fixed pre-made grads,
PerCellLR on a decaying schedule (so a recompile on lr would show). Out: one JSON line per (opt, C, mode)."""
import json, sys, time, torch
import harness
import lora_teacher_ce_batched as tb
from lora_playground.step_compile import enable_step_compile
from torch._dynamo.utils import counters
opt, C, mode, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
cmode = None if mode in ("eager", "default") else mode
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
cells, insts = harness.build(opt, C, dev)
params = [p for c in cells for p in c.net.parameters() if p.requires_grad]
g = torch.Generator().manual_seed(0)
grads = [[(torch.randn(p.shape, generator=g) * 1e-2).to(dev) for p in params] for _ in range(4)]
NW, NT = 30, 200
def one(t):
    for p, gr in zip(params, grads[t % 4]):
        p.grad = gr.clone()
    lrs = [0.3 * (1 - t / (NW + NT + 1)) for _ in range(C)]
    for o in insts:
        o.param_groups[0]["lr"] = tb.PerCellLR(lrs, dev)
        o.step()
# first step eager in both modes (Dimuon creates momentum on its first step)
one(0); torch.cuda.synchronize()
counters.clear()
t0 = time.time()
if mode != "eager":
    for o in insts:
        enable_step_compile(o, mode=cmode)
for t in range(1, 4):
    one(t)
torch.cuda.synchronize(); first3 = time.time() - t0
for t in range(4, NW):
    one(t)
torch.cuda.synchronize()
t0 = time.time()
for t in range(NW, NW + NT):
    one(t)
torch.cuda.synchronize()
ms = (time.time() - t0) / NT * 1e3
# grad clone cost alone, to subtract
t0 = time.time()
for t in range(NT):
    for p, gr in zip(params, grads[t % 4]):
        p.grad = gr.clone()
torch.cuda.synchronize()
ms_grad = (time.time() - t0) / NT * 1e3
rec = dict(opt=opt, C=C, mode=mode, ms_per_step=round(ms, 3), ms_grad_assign=round(ms_grad, 3),
           ms_optim_step=round(ms - ms_grad, 3), first3_steps_sec=round(first3, 1),
           unique_graphs=counters["stats"].get("unique_graphs"), graph_breaks=sum(counters["graph_break"].values()),
           gpu=torch.cuda.get_device_name(), torch=torch.__version__)
print(json.dumps(rec), flush=True)
with open(out, "a") as fh:
    fh.write(json.dumps(rec) + "\n")

import sys, time, torch, json
import harness, lora_teacher_ce_batched as tb
from lora_playground.step_compile import enable_step_compile
opt, C = sys.argv[1], int(sys.argv[2]); mode = None if sys.argv[3] == "default" else sys.argv[3]
torch.backends.cuda.matmul.allow_tf32 = False
cells, insts = harness.build(opt, C, "cuda")
params = [p for c in cells for p in c.net.parameters() if p.requires_grad]
g = torch.Generator().manual_seed(0)
grads = [[(torch.randn(p.shape, generator=g) * 1e-2).cuda() for p in params] for _ in range(4)]
def one(t):
    for p, gr in zip(params, grads[t % 4]): p.grad = gr.clone()
    for o in insts:
        o.param_groups[0]["lr"] = tb.PerCellLR([0.3] * C, "cuda"); o.step()
one(0)
for o in insts: enable_step_compile(o, mode=mode)
for t in range(1, 12): one(t)
torch.cuda.synchronize()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for t in range(12, 22): one(t)
    torch.cuda.synchronize()
ka = prof.key_averages()
nk = sum(e.count for e in ka if e.device_type == torch.autograd.DeviceType.CUDA) / 10
print(opt, C, sys.argv[3], "kernels/step", nk)
print(ka.table(sort_by="self_cpu_time_total", row_limit=25, max_name_column_width=70))

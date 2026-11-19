import sys, time, torch, json
import harness, lora_teacher_ce_batched as tb
from lora_playground.step_compile import enable_step_compile
mode = sys.argv[1]; C = int(sys.argv[2])
torch.backends.cuda.matmul.allow_tf32 = False
cells, insts = harness.build("nys", C, "cuda")
params = [p for c in cells for p in c.net.parameters() if p.requires_grad]
g = torch.Generator().manual_seed(0)
grads = [[(torch.randn(p.shape, generator=g) * 1e-2).cuda() for p in params] for _ in range(4)]
def one(t):
    for p, gr in zip(params, grads[t % 4]): p.grad = gr.clone()
    for o in insts:
        o.param_groups[0]["lr"] = tb.PerCellLR([0.3] * C, "cuda"); o.step()
one(0)
if mode != "eager":
    for o in insts: enable_step_compile(o)
for t in range(1, 10): one(t)
torch.cuda.synchronize()
ts = []
for t in range(10, 210):
    t0 = time.perf_counter(); one(t); torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) * 1e3)
s = sorted(ts)
print(mode, C, "median", round(s[100], 2), "p90", round(s[180], 2), "max", round(s[-1], 2), "mean", round(sum(ts) / len(ts), 2))
print("spikes", [(10 + i, round(x, 1)) for i, x in enumerate(ts) if x > 3 * s[100]][:10])

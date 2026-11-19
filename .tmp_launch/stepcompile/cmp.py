import harness, torch, sys, time
import torch._dynamo
from torch._dynamo.utils import counters
from lora_playground.step_compile import enable_step_compile
import lora_teacher_ce_batched as tb
opt, dev, backend, steps, C = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
mode = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] != "none" else None
fullgraph = "--fullgraph" in sys.argv
torch.backends.cuda.matmul.allow_tf32 = False
cellsE, instE = harness.build(opt, C, dev)
cellsC, instC = harness.build(opt, C, dev)
PERT = backend == "perturb"
if not PERT:
    for o in instC: enable_step_compile(o, backend=backend, mode=mode, fullgraph=fullgraph)
gen = torch.Generator().manual_seed(0)
counters.clear()
tcomp = None
for t in range(steps):
    g = torch.Generator().manual_seed(t)
    harness.fake_grads(cellsE, g, dev); g = torch.Generator().manual_seed(t); harness.fake_grads(cellsC, g, dev)
    if PERT and t == 0:
        for c in cellsC:
            for p in c.net.parameters():
                if p.grad is not None: p.grad.mul_(1 + 2e-7)
    lrs = [0.3 * (1 - t / (steps + 1)) * (1 + 0.1 * j) for j in range(C)]
    for oE, oC in zip(instE, instC):
        oE.param_groups[0]["lr"] = tb.PerCellLR(lrs, dev); oC.param_groups[0]["lr"] = tb.PerCellLR(lrs, dev)
        oE.step()
        t0 = time.time(); oC.step()
        if t == 1 and tcomp is None: tcomp = time.time() - t0
mx = 0.0
for cE, cC in zip(cellsE, cellsC):
    for pE, pC in zip(cE.net.parameters(), cC.net.parameters()):
        mx = max(mx, ((pE - pC).abs().max() / (pE.abs().max() + 1e-30)).item())
print(f"{opt} max_rel_param_diff={mx:.3e} unique_graphs={counters['stats'].get('unique_graphs')} "
      f"graph_breaks={sum(counters['graph_break'].values())} recompiles={dict(counters['recompiles']) if 'recompiles' in counters else None} "
      f"frames_ok={counters['frames'].get('ok')} first_compiled_step_s={tcomp:.1f}")
for k, v in counters["graph_break"].items(): print("  break:", k[:150], v)

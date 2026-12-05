"""DimuonGramMsign: compiled whole-step (reduce-overhead, the dimuon wrapper's default) vs eager, on GPU at r=256
LoRA shapes of 2 layers; prints max rel diff of params after 4 steps and a verdict line."""
import copy
import torch
from torch import nn
from lora_playground.dimuon_gram import DimuonGramMsign
from lora_playground.step_compile import enable_step_compile, is_dimuon_ref

dev = torch.device("cuda")
torch.manual_seed(0)
shapes = [(256, 2048), (512, 256), (256, 2048), (2048, 256), (256, 8192), (2048, 256)]
P0 = [torch.randn(s, device=dev) * 0.02 for s in shapes]
res = {}
for mode in ("eager", "compiled"):
    ps = [nn.Parameter(p.clone()) for p in P0]
    o = DimuonGramMsign(ps, lr=1e-2, ns_steps=5, msign_precision="fp16")
    assert is_dimuon_ref(o)
    if mode == "compiled":
        enable_step_compile(o, mode="reduce-overhead", whole_step=True)
    for t in range(4):
        g = torch.Generator(device=dev).manual_seed(t)
        for p in ps:
            p.grad = torch.randn(p.shape, device=dev, generator=g)
        o.step()
    torch.cuda.synchronize()
    res[mode] = [p.detach().clone() for p in ps]
d = max(((a - b).norm() / (a - P).norm()).item() for a, b, P in zip(res["eager"], res["compiled"], P0))
print(f"max |compiled - eager| / |eager step| = {d:.3e}")
print("VERDICT", "PASS" if d < 1e-2 else "FAIL")

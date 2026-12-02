"""Per-seed crossing steps: toy gap vs model gap (Fisher C, own state), at 50-step eval cadence; model also at 1-step.
# SPLIT: n/a, reads toy.py / compose_model.py outputs
usage: python cross_timing.py <toy.pt> <model_part.pt> [...]"""
import sys, glob
import numpy as np, torch
d = torch.load(sys.argv[1], weights_only=False); cells = d["meta"]["cells"]
steps = np.array([s for s, _ in d["loss"][0]])
L0 = np.array([v for _, v in d["loss"][0]]); L1 = np.array([v for _, v in d["loss"][1]])
mod = {}
for f in sys.argv[2:]: mod.update(torch.load(f, weights_only=False))
def cr(g, st):
    s = np.sign(g); return [(int(st[j]), "+→−" if s[j] < 0 else "−→+") for j in range(1, len(g)) if s[j] != s[j-1] and s[j] != 0]
print("cell | toy crossings (eval steps>=50) | model crossings at eval steps | model crossings, every step | model signal/noise at t=2000")
for ci, c in enumerate(cells):
    m = mod[ci]; mg = m[1]["fisher"] - m[0]["fisher"]; nz = m[1]["noise_only"] - m[0]["noise_only"]
    k = steps >= 50
    tg = (L1 - L0)[k, ci]; st = steps[k]
    print(f"{c} | {cr(tg, st)} | {cr(mg[st - 1], st)} | {cr(mg[49:], np.arange(50, len(mg) + 1))} | "
          f"{mg[-1] - nz[-1]:+.2e}/{nz[-1]:+.2e}")

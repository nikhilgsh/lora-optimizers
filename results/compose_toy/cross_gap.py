"""Toy gap L_d8(t) − L_polon(t) per init, mean ± SE over seeds, and per-seed sign-change steps.
# SPLIT: n/a, reads toy.py output (exact population losses)
usage: python cross_gap.py <toy.pt>"""
import sys, math
import numpy as np
import torch

d = torch.load(sys.argv[1], weights_only=False)
cells = d["meta"]["cells"]
steps = np.array([s for s, _ in d["loss"][0]])
L0 = np.array([v for _, v in d["loss"][0]]); L1 = np.array([v for _, v in d["loss"][1]])   # (n_eval, cells)
gap = L1 - L0
inits = sorted({c[1] for c in cells}, key=lambda s: (s != "opt", s))
show = [j for j, t in enumerate(steps) if t in (1, 50, 100, 150) or t % 200 == 0]


def crossings(g):
    s = np.sign(g); out = []
    for j in range(1, len(g)):
        if s[j] != s[j - 1] and s[j] != 0:
            out.append((int(steps[j]), "+→−" if s[j] < 0 else "−→+"))
    return out


print("gap = L_d8 − L_polon (exact excess loss; negative = removing δ helps). mean ± SE over seeds")
hdr = "step | " + " | ".join(f"{i:>22s}" for i in inits)
print(hdr)
for j in show:
    row = []
    for ini in inits:
        cis = [i for i, c in enumerate(cells) if c[1] == ini]
        x = gap[j, cis]
        row.append(f"{x.mean():+.2e} ± {x.std(ddof=1) / math.sqrt(len(x)):.1e}")
    print(f"{steps[j]:5d} | " + " | ".join(row))
print("\nrelative gap (gap / L_polon), mean over seeds:")
for j in show:
    print(f"{steps[j]:5d} | " + " | ".join(
        f"{np.mean(gap[j, [i for i, c in enumerate(cells) if c[1] == ini]] / L0[j, [i for i, c in enumerate(cells) if c[1] == ini]]):+.3f}"
        for ini in inits))
print("\nsign changes (eval cadence 50 steps): seed-mean curve, then each seed")
for ini in inits:
    cis = [i for i, c in enumerate(cells) if c[1] == ini]
    print(f"{ini:9s} mean: {crossings(gap[:, cis].mean(1))}")
    for i in cis:
        print(f"{'':9s} seed {cells[i][0]}: {crossings(gap[:, i])}")

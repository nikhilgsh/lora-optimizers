"""Seed-paired crossover table: toy gap vs composed-model gap (total, signal, noise terms), per init.
# SPLIT: n/a, reads toy.py / compose_model.py outputs
usage: python summarize.py <toy.pt> <model_part.pt> [...]"""
import sys, math
import numpy as np
import torch

d = torch.load(sys.argv[1], weights_only=False)
cells = d["meta"]["cells"]; T = d["meta"]["k"]["T"]
steps = np.array([s for s, _ in d["loss"][0]])
toy = {ai: np.array([v for _, v in d["loss"][ai]]) for ai in d["loss"]}      # (n_eval, cells)
mod = {}
for f in sys.argv[2:]:
    mod.update(torch.load(f, weights_only=False))
inits = sorted({c[1] for c in cells}, key=lambda s: (s != "opt", s))
show = [t for t in steps if t % 200 == 0 or t == 100]


def ms(x):
    x = np.asarray(x); return x.mean(), (x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan"))


for ini in inits:
    cis = [i for i, c in enumerate(cells) if c[1] == ini and i in mod]
    if not cis:
        continue
    print(f"\n=== init {ini}: {len(cis)} seeds (mean ± SE over paired seeds) ===")
    print("step | toy L_polon | toy gap d8−polon | model gap total | model gap signal term | model gap noise term | "
          "model gap cf total")
    for t in show:
        j = int(np.where(steps == t)[0][0]); ti = t - 1
        tg = [toy[1][j, i] - toy[0][j, i] for i in cis]
        r = [mod[i] for i in cis]
        tot = [x[1]["fisher"][ti] - x[0]["fisher"][ti] for x in r]
        noi = [x[1]["noise_only"][ti] - x[0]["noise_only"][ti] for x in r]
        sig = [a - b for a, b in zip(tot, noi)]
        cf = [x["cf"]["fisher"][ti] - x[0]["fisher"][ti] for x in r]
        f = lambda v: "%+.2e ± %.1e" % ms(v)
        print(f"{t:5d} | {np.mean([toy[0][j, i] for i in cis]):.3e} | {f(tg)} | {f(tot)} | {f(sig)} | {f(noi)} | {f(cf)}")

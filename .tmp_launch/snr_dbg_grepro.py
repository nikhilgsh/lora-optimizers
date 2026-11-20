"""Debug: rerun the sweep-G dimuon_mfro B128 batch (radius_runs_G.jsonl worker 34, 27 cells, file order, eager) with
whatever code is first on PYTHONPATH; print per-cell final - G final. argv: <tag> <n_repeats> [probe]"""
import argparse
import json
import sys
import time

import torch

import lora_teacher_ce as ce
import lora_teacher_ce_batched as tb

G = "/mnt/home/nghosh/lora/results/lora_teacher_ce/radius_runs_G.jsonl"
tag, reps = sys.argv[1], int(sys.argv[2])
probe = len(sys.argv) > 3
torch.backends.cuda.matmul.allow_tf32 = False
rows = [json.loads(l) for l in open(G)]
rows = [r for r in rows if r["opt"] == "dimuon_mfro" and r["B"] == 128 and r["worker"] == 34]
ap = argparse.ArgumentParser()
ce.add_args(ap)
base = ap.parse_args([])
base.__dict__.update(N=144000, m=128, a=1.5, beta=0.15, base_scale=1.0, delta_scale=0.3, T_ref=9000,
                     refresh_frac=200 / 9000)
print(tb.__file__, ce.__file__, flush=True)
for rep in range(reps):
    cells = []
    for r in rows:
        d = dict(opt=r["opt"], B=r["B"], m=r["m"], lr=r["lr"], seed=r["seed"], beta1=None, step_compile=False,
                 bn_fracs=None, d1_fracs=None, probe_window=4, n_gbar=65536, K=1024, b=16, groups=16)
        if probe and r["lr"] == 0.55:
            d.update(bn_fracs=[0.25])
        cells.append(tb.cell_namespace(base, **d))
    t0 = time.time()
    res = tb.run_batch(cells, "cuda")
    d = [(r["lr"], r["seed"], a["final"] - r["final"], a["final"] == r["final"]) for a, r in zip(res, rows)]
    print(json.dumps(dict(tag=tag, rep=rep, probe=probe, sec=round(time.time() - t0, 1),
                          n_bitwise=sum(x[3] for x in d), diffs_e4=[(l, s, round(v * 1e4, 4)) for l, s, v, _ in d],
                          finals=[a["final"] for a in res])), flush=True)

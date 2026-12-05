"""Equivalence and timing of the batched CE LoRA toy runner (lora_teacher_ce_batched.py) against the single-cell
paths it replaces.

equiv: per optimizer (dimuon, polora, nys), reference cells run alone through the existing single-cell code --
  R1 = (B 16, m 1, cal_a1 lr, seed 0) via lora_teacher_ce.run_cell, R2 = (B 128, m 32, cal_a1 B128 lr, seed 1) via
  lora_teacher_ce_abmap_cell.run -- and the same cells inside ONE batch of 27 cells (all three optimizers, each with
  R1, R2 and 7 companions at other lr, B, m, seed, one at lr 1e30 that must diverge), plus R1 alone in the batched
  runner (batch of 1). Eval steps = i/40 of T plus abmap_cell's grid, so every reference point is compared.
old: the 90-cell grid through lora_teacher_ce_abmap_cell.py, one process per cell, --slots concurrent processes
  (the abmap orchestrator's launch pattern; OMP_NUM_THREADS=1).
new: the same grid through lora_teacher_ce_batched.py (--procs workers).

    python scripts/toy/lora_teacher_ce_batched_bench.py equiv --out results/toy_batched/equivalence.json
    python scripts/toy/lora_teacher_ce_batched_bench.py old --m 1 --slots 16 --out results/toy_batched/old_m1.json
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import torch

import lora_teacher_ce as ce
import lora_teacher_ce_abmap_cell as abc
import lora_teacher_ce_batched as tb

HERE = os.path.dirname(os.path.abspath(__file__))
CAL_A1 = dict(N=64000, base_scale=1.0, delta_scale=0.3)
LR16 = {"dimuon": 0.03, "polora": 0.3, "nys": 0.3}               # cal_a1 optima (lora_teacher_ce_abmap.START)
LR128 = {"dimuon": 0.1, "polora": 1.0, "nys": 1.0}
GRID_LRS = "dimuon=0.003,0.01,0.03,0.1,0.3;polora=0.03,0.1,0.3,1,3;nys=0.03,0.1,0.3,1,3"


def base_ns(**over):
    ap = argparse.ArgumentParser()
    ce.add_args(ap)
    ap.add_argument("--rec_fracs", default="1")
    ap.add_argument("--probe_gbar", action="store_true")
    ap.add_argument("--probe_window", type=int, default=4)
    ap.add_argument("--n_gbar", type=int, default=65536)
    ap.add_argument("--bn_frac", type=float, default=None)
    ap.add_argument("--K", type=int, default=1024)
    ap.add_argument("--b", type=int, default=16)
    ap.add_argument("--groups", type=int, default=16)
    a_ = ap.parse_args([])
    a_.__dict__.update(CAL_A1)
    a_.T_ref = a_.N // 16                         # = ce default 4000 at N = 64000 (abmap_cell's rule)
    a_.__dict__.update(over)
    return a_


def equiv(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    fr = sorted({i / 40 for i in range(1, 41)} | set(abc.REC))
    out = dict(rec_fracs=fr, knobs=CAL_A1, refs={})
    batch, refs = [], []
    for opt in ("dimuon", "polora", "nys"):
        l16, l128 = LR16[opt], LR128[opt]
        r1 = base_ns(opt=opt, B=16, m=1, lr=l16, seed=0, beta1=None)
        r2 = base_ns(opt=opt, B=128, m=32, lr=l128, seed=1, beta1=None)
        comp = [dict(B=16, m=1, lr=l16 / 3, seed=1), dict(B=16, m=1, lr=l16 * 3, seed=2),
                dict(B=128, m=1, lr=l16, seed=0), dict(B=64, m=1, lr=l128, seed=2), dict(B=16, m=32, lr=l16, seed=1),
                dict(B=16, m=1, lr=l16, seed=3), dict(B=16, m=1, lr=1e30, seed=4)]
        refs += [(opt, "R1", len(batch)), (opt, "R2", len(batch) + 1)]
        batch += [r1, r2] + [base_ns(opt=opt, beta1=None, **k) for k in comp]
    t0 = time.time()
    res = tb.run_batch_robust(batch, "cuda", fr)
    out["batch"] = dict(cells=len(batch), sec=round(time.time() - t0, 1),
                        diverged=[(r["opt"], r["lr"], r.get("diverged_at")) for r in res if r["final"] is None])
    for opt, name, j in refs:
        c = batch[j]
        t0 = time.time()
        if name == "R1":
            a_ = base_ns(**{k: getattr(c, k) for k in ("opt", "B", "m", "lr", "seed")})
            a_.rec_fracs = fr
            r = ce.run_cell(c.opt, c.B, c.lr, c.seed, a_)
            ref = [(t, kl) for t, kl in r["curve"]]
        else:
            a_ = base_ns(**{k: getattr(c, k) for k in ("opt", "B", "m", "lr", "seed")})
            r = abc.run(a_)
            ref = [(t, kl) for t, kl, _ in r["curve"]]
        sec_ref = round(time.time() - t0, 1)
        got = {t: kl for t, kl, _ in res[j]["curve"]}
        common = [(t, kl) for t, kl in ref if t in got]
        diffs = [abs(kl - got[t]) for t, kl in common]
        rec = dict(opt=opt, B=c.B, m=c.m, lr=c.lr, seed=c.seed, path="lora_teacher_ce.run_cell" if name == "R1"
                   else "lora_teacher_ce_abmap_cell.run", points=len(common), ref_points=len(ref),
                   max_abs_diff=max(diffs), final_ref=r["final"], final_batch=res[j]["final"],
                   final_abs_diff=abs(r["final"] - res[j]["final"]), bitwise=all(d == 0 for d in diffs),
                   max_rel_diff=max(d / abs(kl) for d, (_, kl) in zip(diffs, common)), sec_ref_alone=sec_ref)
        if name == "R1":                            # R1 alone in the batched runner (batch of one)
            t0 = time.time()
            solo = tb.run_batch_robust([c], "cuda", fr)[0]
            gs = {t: kl for t, kl, _ in solo["curve"]}
            rec["solo_batched_vs_ref_max_abs_diff"] = max(abs(kl - gs[t]) for t, kl in common)
            rec["solo_batched_vs_batch_max_abs_diff"] = max(abs(gs[t] - got[t]) for t, _ in common)
            rec["sec_solo_batched"] = round(time.time() - t0, 1)
        out["refs"][f"{opt}_{name}"] = rec
        print(json.dumps(rec), flush=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)


def grid(m):
    return [(o, B, lr, s) for o, lrs in tb.parse_lrs(GRID_LRS, ["dimuon", "polora", "nys"]).items()
            for B in (16, 128) for lr in lrs for s in (0, 1, 2)]


def old(a):
    cells = grid(a.m)
    cells.sort(key=lambda c: -{"nys": 5, "polora": 3, "dimuon": 1}[c[0]] * (64000 // c[1]))   # longest first
    os.makedirs(a.logdir, exist_ok=True)
    runs = os.path.join(a.logdir, f"old_m{a.m}_runs.jsonl")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    pending, running, t0 = list(cells), {}, time.time()
    while pending or running:
        while pending and len(running) < a.slots:
            o, B, lr, s = pending.pop(0)
            cmd = [sys.executable, os.path.join(HERE, "lora_teacher_ce_abmap_cell.py"), "--out", runs, "--opt", o,
                   "--B", str(B), "--m", str(a.m), "--lr", repr(lr), "--seed", str(s), "--N", "64000",
                   "--base_scale", "1", "--delta_scale", "0.3"]
            log = open(os.path.join(a.logdir, f"old_m{a.m}_{o}_B{B}_lr{lr:g}_s{s}.log"), "w")
            running[subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)] = (o, B, lr, s)
        time.sleep(1)
        for p in [p for p in running if p.poll() is not None]:
            if p.returncode != 0:
                print("FAILED", running[p], flush=True)
            running.pop(p)
    wall = time.time() - t0
    recs = [json.loads(l) for l in open(runs)]
    res = dict(runner="lora_teacher_ce_abmap_cell.py, one process per cell", m=a.m, slots=a.slots, cells=len(cells),
               finished=len(recs), wall_sec=round(wall, 1), cells_per_sec=round(len(cells) / wall, 4),
               sum_cell_sec=round(sum(r["sec"] for r in recs), 1), runs=runs)
    print(json.dumps(res), flush=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)


def new(a):
    out_runs = os.path.join(a.logdir, f"new_m{a.m}_runs.jsonl")
    if os.path.exists(out_runs):
        os.remove(out_runs)
    cmd = [sys.executable, os.path.join(HERE, "lora_teacher_ce_batched.py"), "--out", out_runs, "--opts",
           "dimuon,polora,nys", "--Bs", "16,128", "--ms", str(a.m), "--seeds", "0,1,2", "--lrs", GRID_LRS,
           "--N", "64000", "--base_scale", "1", "--delta_scale", "0.3", "--procs", str(a.procs)]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    if p.returncode != 0:
        raise SystemExit(p.stderr[-3000:])
    summ = json.loads(p.stdout.strip().splitlines()[-1])
    recs = [json.loads(l) for l in open(out_runs)]
    res = dict(runner="lora_teacher_ce_batched.py", m=a.m, procs=a.procs, cells=len(grid(a.m)), finished=len(recs),
               diverged=sum(r["final"] is None for r in recs), wall_sec=round(wall, 1),
               cells_per_sec=round(len(recs) / wall, 4), runner_summary=summ, runs=out_runs,
               command=" ".join(cmd[1:]))
    print(json.dumps(res), flush=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)


def scale(a):
    """Per-step wall of one batch vs the number of cells C (B 16, T from N = 3200 and 6400, differenced so the
    setup cost cancels): the fixed per-step optimizer overhead vs the per-cell increment."""
    torch.backends.cuda.matmul.allow_tf32 = False
    out = {}
    for opt in ("dimuon", "polora", "nys"):
        for C in (1, 15, 45, 135):
            w = {}
            for N in (3200, 6400):
                cells = [base_ns(opt=opt, B=16, m=a.m, lr=LR16[opt] * (1 + j % 5) / 3, seed=j, beta1=None, N=N)
                         for j in range(C)]
                for c in cells:
                    c.T_ref = 4000
                torch.cuda.synchronize()
                t0 = time.time()
                tb.run_batch(cells, "cuda")
                torch.cuda.synchronize()
                w[N] = time.time() - t0
            ms = 1000 * (w[6400] - w[3200]) / 200
            out[f"{opt}_C{C}"] = dict(opt=opt, C=C, m=a.m, ms_per_step=round(ms, 2), ms_per_cell_step=round(ms / C, 3))
            print(json.dumps(out[f"{opt}_C{C}"]), flush=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)


def couple(a):
    """GPU coupling check: the target cell in two batches with the SAME layout (positions, B, m, opt) but different
    companions (lr x 1.7, seed + 11; the lr-1e30 companion swapped for a finite lr). Bitwise-equal curves = no
    quantity couples cells; any difference vs the single-cell path is then batch-layout rounding."""
    torch.backends.cuda.matmul.allow_tf32 = False
    out = {}
    for opt in ("dimuon", "polora", "nys"):
        l16, l128 = LR16[opt], LR128[opt]
        comp = [dict(B=16, m=1, lr=l16 / 3, seed=1), dict(B=16, m=1, lr=l16 * 3, seed=2),
                dict(B=128, m=1, lr=l16, seed=0), dict(B=64, m=1, lr=l128, seed=2), dict(B=16, m=32, lr=l16, seed=1),
                dict(B=16, m=1, lr=l16, seed=3), dict(B=16, m=1, lr=1e30, seed=4)]
        alt = [dict(k, lr=k["lr"] * 1.7 if k["lr"] < 1e3 else l16 / 7, seed=k["seed"] + 11) for k in comp]
        tgt = base_ns(opt=opt, B=16, m=1, lr=l16, seed=0, beta1=None, N=a.N)
        tgt.T_ref = 4000
        runs = []
        for cs in (comp, alt):
            cells = [tgt] + [base_ns(opt=opt, beta1=None, N=a.N, **k) for k in cs]
            for c in cells:
                c.T_ref = 4000
            runs.append(tb.run_batch_robust(cells, "cuda")[0]["curve"])
        d = max(abs(x[1] - y[1]) for x, y in zip(*runs))
        out[opt] = dict(N=a.N, cells=8, bitwise=runs[0] == runs[1], max_abs_diff=d, points=len(runs[0]))
        print(json.dumps({opt: out[opt]}), flush=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)


def collect(a):
    """Merge results/toy_batched/timing_*.json + coupling_gpu.json into one timing.json with the old/new table and
    the per-seed spread of final KL on the new grid (yardstick for the equivalence diffs)."""
    R = os.path.dirname(os.path.abspath(a.out))
    ld = lambda f: json.load(open(os.path.join(R, f))) if os.path.exists(os.path.join(R, f)) else None
    out = dict(hardware=torch.cuda.get_device_name(0) if torch.cuda.is_available() else a.hardware,
               grid="3 opts x B {16,128} x 5 lr x 3 seeds = 90 cells, cal_a1 (base_scale 1, delta_scale 0.3), N 64000",
               table=[], coupling_gpu=ld("coupling_gpu.json"), scale=ld("timing_scale.json"))
    for m in (1, 32):
        o, n = ld(f"timing_old_m{m}.json"), ld(f"timing_new_m{m}.json")
        row = dict(m=m, old=o, new=n)
        if o and n:
            row["speedup_wall"] = round(o["wall_sec"] / n["wall_sec"], 2)
        out["table"].append(row)
        if n:                                          # seed spread of final KL per (opt, B, lr), new grid
            recs = [json.loads(l) for l in open(n["runs"])]
            by = {}
            for r in recs:
                if r["final"] is not None:
                    by.setdefault((r["opt"], r["B"], r["lr"]), []).append(r["final"])
            sds = [float(torch.tensor(v).std()) for v in by.values() if len(v) >= 3]
            row["seed_sd_final_kl_median"] = float(torch.tensor(sds).median()) if sds else None
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out["table"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["equiv", "old", "new", "scale", "couple", "collect"])
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--m", type=int, default=1)
    ap.add_argument("--N", type=int, default=16000)
    ap.add_argument("--hardware", default="NVIDIA RTX PRO 6000 Blackwell Server Edition")
    ap.add_argument("--slots", type=int, default=16)
    ap.add_argument("--logdir", default="/mnt/ceph/users/nghosh/toy_batched_bench")
    a = ap.parse_args()
    {"equiv": equiv, "old": old, "new": new, "scale": scale, "couple": couple, "collect": collect}[a.mode](a)


if __name__ == "__main__":
    main()

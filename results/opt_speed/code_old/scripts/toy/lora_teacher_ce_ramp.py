"""Ramp-then-decay lr schedule vs linear decay from the tuned peak, at the sweep-G setting (m=128 a=1.5 beta=0.15
N=144000, T = 9000 / 1125 at B16 / B128, all eager, beta1 0.9, seeds 0-2, RTX PRO 6000 Blackwell).

Schedule (lora_teacher_ce_batched.lr_schedule 'ramp'): with n_w = round(w T),
    lr(t) = eta_0 + (eta_p - eta_0) t / n_w        for t < n_w,
    lr(t) = eta_p (T - t) / (T - n_w)              for t >= n_w (0 at T),
eta_0 = r0 eta_p. w = 0 is the linear decay from eta_p bit for bit (tests/test_toy_batched.py).
Grid per (arm, B): eta_p = c eta_lin with eta_lin = the arm's tuned linear-decay grid lr in
results/lora_teacher_ce/radius_runs_G.jsonl and c in C_GRID; (w, r0) in {0} u ({0.05, 0.1, 0.25} x {0.3, 1.0}).
r0 = 1 with w > 0 is a constant hold at eta_p, then linear decay: it separates "ramp up" from "hold the peak".
Every cell of one (arm, B) is in ONE batch (84 cells) with its w = 0 reference, so all comparisons inside an (arm, B)
are paired at identical batch composition. Probes: h1 at every eval step (ratio_t = ||U||_F / lr_t), balance probe at
frac 0.01 / 0.05 / 0.25 / 1.0 (fro_imb, tr_delta1_rel; lora_playground/balance_probe.py).

Motivation: the zeroth-order schedule search at T = 225, B128 (results/lora_teacher_ce/zo/es_T225_gb_c1x1.3.jsonl)
learned lr ~0.87x base peak at t = 0, ~1.3x at ~25% of T, then decay; unseen-seed gain -7.9e-4 +- 2.1e-4.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_ramp.py cells <dir>          # cells_<arm>_B<B>.jsonl
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_ramp.py cells_ext <dir> nys:128,...  # C_EXT layouts
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_ramp.py sanity <out.json>    # GPU checks (1) and (2)
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_ramp.py summary "<fingerprint>" \
        > results/lora_teacher_ce/ramp_summary.txt
"""
import collections
import glob
import json
import math
import os
import sys
import time

import numpy as np

import ce_momentum_summary as ms
import lora_teacher_ce_rebal as rb

RES = rb.RES
G_RUNS = rb.G_RUNS
RUN_GLOB = os.path.join(RES, "ramp_runs_*.jsonl")
EXT_GLOB = os.path.join(RES, "ramp_ext_runs_*.jsonl")
ARMS = ("dimuon_mfro", "nys", "nys_mfro")
BS = (16, 128)
SEEDS = (0, 1, 2)
C_GRID = (0.71, 1.0, 1.41, 2.0)            # eta_p / eta_lin
# Extended layout (added after the first read showed edge optima: nys B128 ramp r0 0.3 at c 2, nys_mfro B128 lin at
# c 0.71): the whole (arm, B) batch rerun with this grid, so the extension stays paired with its own w = 0 reference.
C_EXT = (0.35, 0.5, 0.71, 1.0, 1.41, 2.0, 2.83, 4.0)
WS = (0.05, 0.1, 0.25)
R0S = (0.3, 1.0)
BAL_FRACS = [0.01, 0.05, 0.25, 1.0]
REC_FRACS = sorted({0.01} | {i / 40 for i in range(1, 41)})
BASE = dict(m=128, a=1.5, beta=0.15, N=144000, h1_diag=True, step_compile=False, balance_fracs=BAL_FRACS)

PREREG = """# Pre-registered reading (written before any ramp run):
#   Per (arm, B), family F in {lin (w = 0), ramp (w > 0, any r0)}: each (w, r0) config is tuned over eta_p (3-seed mean
#   final at its best c in C_GRID); L*(F) = the best config of the family. diff(arm, B) = per-seed final of the best
#   ramp config at its c* minus per-seed final of lin at its c*, paired by seed (same batch); +- = SE over 3 seeds.
#   A tuned value whose c* sits at a grid edge is reported as a bound (EDGE), not as a result.
#   (ramp helps) diff(arm, B) < -2 SE.
#   (batch-specific) gain(B128) - gain(B16) > 2 SE, gain = -diff, paired by seed index (different batches).
#   (arm-specific) gain(nys or nys_mfro, B) - gain(dimuon_mfro, B) > 2 SE, paired by seed index (different batches).
#   Best-of-6 configs favours ramp (winner's curse, ~1 seed SE); each (w, r0) config's own tuned diff is also listed,
#   and the ZO-motivated config (w 0.25, r0 0.3) is read as the single pre-specified contrast.
#   Imbalance: fro_imb, tr_delta1_rel at frac 0.01 / 0.05, best ramp config vs lin at their c*, 3-seed mean.
#   Prediction: ramp helps at B128 for all three arms by 1e-4 to 4e-4 (ZO gave 7.9e-4 at T = 225; the gain should
#   shrink as T grows from 225 to 1125), credence 0.6; at B16 (T = 9000) |diff| < 1e-4, credence 0.6; batch-specific
#   holds for at least one arm, credence 0.5; nys gains more than dimuon_mfro at B128, credence 0.4 (the ZO arm was c1
#   on DiMuon-family directions, so the lever is not Nystrom-specific). Hold (r0 = 1) gains at least as much as the
#   r0 = 0.3 ramp, credence 0.55 (if the ZO gain is extra lr mass early, not the ramp shape)."""


def g_tuned():
    """(arm, B) -> tuned linear-decay grid lr in sweep G (ms.tune over beta1 0.9 G rows, seeds 0-2)."""
    t = ms.tune(rb.g_rows())
    return {(op, B): t[(op, 0.9, B)]["lr"] for op in ARMS for B in BS}


def configs():
    """(w, r0) pairs of the grid; w = 0 once (r0 unused)."""
    return [(0.0, 1.0)] + [(w, r0) for w in WS for r0 in R0S]


def cell(op, B, lin_lr, c, w, r0, seed, **over):
    d = dict(BASE, opt=op, B=B, lr=round(c * lin_lr, 10), seed=seed, schedule="ramp", ramp_w=w, ramp_r0=r0,
             c_mult=c)
    d.update(over)
    return d


def cells(out_dir, ext=None):
    """ext = None: the primary layout (C_GRID) for every (arm, B); ext = [(arm, B), ...]: the C_EXT layout for those."""
    tg = g_tuned()
    os.makedirs(out_dir, exist_ok=True)
    todo = [(op, B) for op in ARMS for B in BS] if ext is None else ext
    for op, B in todo:
        grid = C_GRID if ext is None else C_EXT
        out = [cell(op, B, tg[(op, B)], c, w, r0, s) for (w, r0) in configs() for c in grid for s in SEEDS]
        path = os.path.join(out_dir, f"cells_{'ext_' if ext else ''}{op}_B{B}.jsonl")
        with open(path, "w") as f:
            for d in out:
                d = {k: v for k, v in d.items() if k != "c_mult"}
                f.write(json.dumps(d) + "\n")
        print(f"{len(out)} cells ({op}, B{B}, eta_lin {tg[(op, B)]:g}) -> {path}")


def sanity(out_path):
    """(1) per arm, a short batch [ramp w0.25 r0 0.3, X s0, X s1] run twice, X = linear then X = ramp w0: the X cells'
    curves and finals agree bit for bit and the companion is unchanged. (2) the w0.25 cell's lr trace. (3) timing of
    one full 84-cell (arm, B) batch layout over a short horizon (probes off) for the wall estimate."""
    import torch
    import ce_mgd as mg
    import lora_teacher_ce_batched as tb
    torch.backends.cuda.matmul.allow_tf32 = False
    base = mg.g_namespace()                          # G problem knobs (base_scale 1, delta_scale 0.3, T_ref 9000)
    tg = g_tuned()
    rep = dict(gpu=torch.cuda.get_device_name(0), checks=[], timing=[])
    ok = True
    for op in ARMS:
        B, Ts = 16, 200
        lin_lr = tg[(op, B)]
        short = dict(N=Ts * B, h1_diag=False, balance_fracs=None)
        ramp = cell(op, B, lin_lr, 1.41, 0.25, 0.3, 2, **short)
        runs = {}
        for kind in ("linear", "ramp0"):
            xs = [dict(cell(op, B, lin_lr, 1.0, 0.0, 0.3, s, **short)) for s in (0, 1)]
            if kind == "linear":
                for x in xs:
                    x["schedule"] = "linear"
            spec = [tb.cell_namespace(base, **{k: v for k, v in d.items() if k != "c_mult"})
                    for d in [ramp] + xs]
            runs[kind] = tb.run_batch(spec, "cuda", [i / 10 for i in range(1, 11)])
        same = all(a["curve"] == b["curve"] and a["final"] == b["final"] for a, b in zip(runs["linear"],
                                                                                          runs["ramp0"]))
        T = runs["ramp0"][0]["T"]
        want = {t: ramp["lr"] * (0.3 + 0.7 * t / 50) if t < 50 else ramp["lr"] * (T - t) / (T - 50) for t in range(T)}
        trace = [(t, lr_t) for (t, _, lr_t) in runs["ramp0"][0]["curve"]]
        # curve row (t, KL, lr_{t-1}) for t >= 1: the lr of the step that produced the state at t
        trace_ok = all(abs(lr_t - want[max(t - 1, 0)]) <= 1e-12 * ramp["lr"] for t, lr_t in trace)
        rep["checks"].append(dict(opt=op, T=T, w0_equals_linear_bitwise=same, trace_ok=trace_ok,
                                  finals=[r["final"] for r in runs["ramp0"]],
                                  lr_trace=[(t, round(l, 6)) for t, l in trace], eta_p=ramp["lr"]))
        ok &= same and trace_ok
        print(json.dumps(rep["checks"][-1]), flush=True)
    for op in ARMS:
        for B in BS:
            lin_lr = tg[(op, B)]
            Ts = 60
            spec = [tb.cell_namespace(base, **{k: v for k, v in cell(op, B, lin_lr, c, w, r0, s, N=Ts * B,
                                                                      h1_diag=False, balance_fracs=None).items()
                                               if k != "c_mult"})
                    for (w, r0) in configs() for c in C_GRID for s in SEEDS]
            torch.cuda.synchronize()
            t0 = time.time()
            tb.run_batch(spec, "cuda", [1.0])
            torch.cuda.synchronize()
            sec = time.time() - t0
            T_full = 144000 // B
            rep["timing"].append(dict(opt=op, B=B, cells=len(spec), steps=Ts, sec=round(sec, 2),
                                      s_per_step=sec / Ts, proj_full_h=round(sec / Ts * T_full / 3600, 3)))
            print(json.dumps(rep["timing"][-1]), flush=True)
    rep["all_ok"] = bool(ok)
    with open(out_path, "w") as f:
        json.dump(rep, f, indent=1)
    print("SANITY", "PASS" if ok else "FAIL", flush=True)


def se(v):
    return float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")


def load():
    """Rows of ONE batch layout per (arm, B): the extended layout where it exists, else the primary."""
    ext = {os.path.basename(p)[len("ramp_ext_runs_"):-len(".jsonl")]: p for p in glob.glob(EXT_GLOB)}
    prim = {os.path.basename(p)[len("ramp_runs_"):-len(".jsonl")]: p for p in glob.glob(RUN_GLOB)}
    rows = []
    for k in sorted(set(ext) | set(prim)):
        p = ext.get(k, prim.get(k))
        for line in open(p):
            d = json.loads(line)
            if d.get("knobs", {}).get("schedule") == "ramp":
                d["_file"] = os.path.basename(p)
                rows.append(d)
    return rows


def summary(gpu):
    tg = g_tuned()
    rows = load()
    fin = {}                                                    # (op, B, w, r0, c) -> {seed: final}
    by = {}
    for r in rows:
        k = r["knobs"]
        w, r0 = k["ramp_w"], (k["ramp_r0"] if k["ramp_w"] > 0 else 1.0)
        c = round(r["lr"] / tg[(r["opt"], r["B"])], 2)
        key = (r["opt"], r["B"], w, r0, c)
        fin.setdefault(key, {})[r["seed"]] = r["final"] if r["final"] is not None else math.inf
        by[key + (r["seed"],)] = r
    files = sorted({r["_file"] for r in rows})

    def tuned(op, B, w, r0):
        """best c by 3-seed mean; (c*, mean, per-seed dict, bracketed, ladder)."""
        lad = {c: fin[(op, B, w, r0, c)] for c in C_EXT + C_GRID if (op, B, w, r0, c) in fin}
        if not lad:
            return None
        mean = {c: float(np.mean([lad[c][s] for s in SEEDS])) for c in lad if all(s in lad[c] for s in SEEDS)}
        cs = sorted(mean)
        cb = min(cs, key=lambda c: mean[c])
        return dict(c=cb, mean=mean[cb], seeds=lad[cb], bracketed=cs[0] < cb < cs[-1], ladder=mean)

    def fam_best(op, B, fam):
        cands = [(w, r0) for (w, r0) in configs() if (w == 0) == (fam == "lin")]
        ts = [(tuned(op, B, w, r0), (w, r0)) for w, r0 in cands]
        ts = [(t, wr) for t, wr in ts if t is not None]
        return min(ts, key=lambda x: x[0]["mean"]) if ts else (None, None)

    def diff(t1, t2):
        d = [t1["seeds"][s] - t2["seeds"][s] for s in SEEDS]
        return d, float(np.mean(d)), se(d)

    def tag(t):
        return "ok" if t["bracketed"] else "EDGE"

    print(f"# Sweep RAMP (ramp-then-decay vs linear decay from the tuned peak) at m=128 a=1.5 beta=0.15 N=144000 "
          f"(T = 9000 / 1125 at B16 / B128), all eager, beta1 0.9, seeds 0-2.")
    print(f"# GPU fingerprint (scripts/toy/ce_rng_device_check.py): {gpu}")
    print(f"# Runs: {', '.join(os.path.join(RES, f) for f in files)} ({len(rows)} rows). eta_lin from {G_RUNS} "
          f"(ms.tune): " + ", ".join(f"{op} B{B} {tg[(op, B)]:g}" for op in ARMS for B in BS))
    print("# Code: scripts/toy/lora_teacher_ce_ramp.py (cells / sanity / summary), scripts/toy/lora_teacher_ce_batched.py "
          "lr_schedule 'ramp', scripts/toy/lora_teacher_ce_batched_list.py; sanity record "
          "results/lora_teacher_ce/ramp_sanity.json.")
    lay = collections.defaultdict(set)
    for r in rows:
        lay[(r["opt"], r["B"])].add(r["_file"])
    print("# Batch layout read per (arm, B) (one batch each): " + "; ".join(
        f"{op} B{B}: {', '.join(sorted(lay[(op, B)]))}" for op in ARMS for B in BS if (op, B) in lay))
    print("# Regenerate: PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_ramp.py summary \"<fingerprint>\"")
    print(__doc__.split("\n\n")[1].replace("\n", "\n# ").join(["# ", ""]))
    print(PREREG)
    print("# Definitions. final = held-out KL(p*||p) after step T. L* = 3-seed mean final at the best c = eta_p/eta_lin "
          f"in {C_GRID} (extended layouts: {C_EXT}); +- = seed SE. ok = c* strictly inside the grid, EDGE = at an edge (the value is an upper "
          "bound on the tuned loss). diff = paired per-seed difference (same batch), +- = SE over the 3 seeds. "
          "gain = -diff.")

    print("\n## 1. Tuned finals per (arm, B, family): L* +- SE @ c* [bracket] (config)")
    res = {}
    for op in ARMS:
        for B in BS:
            tl, _ = fam_best(op, B, "lin")
            tr, wr = fam_best(op, B, "ramp")
            if tl is None or tr is None:
                print(f"{op:12s} B{B:<4d} missing rows")
                continue
            d, dm, ds = diff(tr, tl)
            res[(op, B)] = dict(d=d, dm=dm, ds=ds, tl=tl, tr=tr, wr=wr)
            vl, vr = list(tl["seeds"].values()), list(tr["seeds"].values())
            print(f"{op:12s} B{B:<4d} lin {tl['mean']:.5f}+-{se(vl):.5f} @c{tl['c']:g} [{tag(tl)}]   "
                  f"ramp {tr['mean']:.5f}+-{se(vr):.5f} @c{tr['c']:g} [{tag(tr)}] (w {wr[0]:g}, r0 {wr[1]:g})   "
                  f"diff {dm:+.6f}+-{ds:.6f} ({dm / max(ds, 1e-12):+.1f} SE) -> "
                  f"{'RAMP HELPS' if dm < -2 * ds else ('ramp hurts' if dm > 2 * ds else 'no resolved difference')}")

    print("\n## 2. Every config tuned over eta_p: L* @ c* [bracket], diff vs lin (paired, same batch)")
    for op in ARMS:
        for B in BS:
            tl, _ = fam_best(op, B, "lin")
            if tl is None:
                continue
            for (w, r0) in configs():
                t = tuned(op, B, w, r0)
                if t is None:
                    continue
                _, dm, ds = diff(t, tl)
                lad = "  ".join(f"{c:g}:{t['ladder'][c]:.5f}" for c in sorted(t["ladder"]))
                print(f"{op:12s} B{B:<4d} w {w:<4g} r0 {r0:<3g} L* {t['mean']:.5f} @c{t['c']:g} [{tag(t):4s}] "
                      f"diff {dm:+.6f}+-{ds:.6f} ({dm / max(ds, 1e-12):+.1f} SE)   ladder {lad}")

    print("\n## 3. Batch-specific and arm-specific contrasts (gain = -diff; paired by seed index across batches)")
    for op in ARMS:
        if (op, 16) in res and (op, 128) in res:
            g = [-(a - b) for a, b in zip(res[(op, 128)]["d"], res[(op, 16)]["d"])]
            m, s = float(np.mean(g)), se(g)
            print(f"{op:12s} gain(B128) - gain(B16) = {m:+.6f}+-{s:.6f} ({m / max(s, 1e-12):+.1f} SE) -> "
                  f"{'BATCH-SPECIFIC' if m > 2 * s else 'not batch-specific'}")
    for op in ("nys", "nys_mfro"):
        for B in BS:
            if (op, B) in res and ("dimuon_mfro", B) in res:
                g = [-(a - b) for a, b in zip(res[(op, B)]["d"], res[("dimuon_mfro", B)]["d"])]
                m, s = float(np.mean(g)), se(g)
                print(f"{op:12s} B{B:<4d} gain - gain(dimuon_mfro) = {m:+.6f}+-{s:.6f} ({m / max(s, 1e-12):+.1f} SE)"
                      f" -> {'ARM-SPECIFIC' if m > 2 * s else 'not arm-specific'}")
    print("# The batch-128 tie (preconditioner_batch_mystery.md): L*(nys arm) - L*(dimuon_mfro), each family's best, "
          "paired by seed index (different batches; composition differs by arm).")
    for op in ("nys", "nys_mfro"):
        for B in BS:
            if (op, B) in res and ("dimuon_mfro", B) in res:
                parts = []
                for fam, key in (("lin", "tl"), ("ramp", "tr")):
                    d = [res[(op, B)][key]["seeds"][s] - res[("dimuon_mfro", B)][key]["seeds"][s] for s in SEEDS]
                    parts.append(f"{fam} {np.mean(d):+.6f}+-{se(d):.6f}")
                print(f"{op:12s} B{B:<4d} " + "   ".join(parts))

    print("\n## 3b. Pre-specified ZO-like config (w 0.25, r0 0.3), tuned over eta_p, diff vs lin")
    for op in ARMS:
        for B in BS:
            if (op, B) not in res:
                continue
            t = tuned(op, B, 0.25, 0.3)
            _, dm, ds = diff(t, res[(op, B)]["tl"])
            print(f"{op:12s} B{B:<4d} diff {dm:+.6f}+-{ds:.6f} ({dm / max(ds, 1e-12):+.1f} SE) @c{t['c']:g} [{tag(t)}]")

    print("\n## 4. Early imbalance at each family's best config and c* (3-seed mean; m1 / m2). balance probe: "
          "fro_imb = (|A|_F^2-|B|_F^2)/(|A|_F^2+|B|_F^2), tr_delta1_rel = (|A|_*-|B|_*)/(|A|_*+|B|_*); h1: "
          "ratio_t = ||U||_F / lr_t, U = (alpha/r)(B dA + dB A). lr_t = the step's lr.")
    for op in ARMS:
        for B in BS:
            if (op, B) not in res:
                continue
            for fam, key, wr in (("lin", "tl", (0.0, 1.0)), ("ramp", "tr", res[(op, B)]["wr"])):
                t = res[(op, B)][key]
                rs = [by[(op, B, wr[0], wr[1], t["c"], s)] for s in SEEDS]
                parts = []
                for f in BAL_FRACS:
                    acc = collections.defaultdict(list)
                    for r in rs:
                        for p in r.get("probes", []):
                            if abs(p["frac"] - f) > 0.6 / r["T"] + 1e-9:
                                continue
                            if p["kind"] == "balance":
                                for s_ in ("m1", "m2"):
                                    acc["fro_" + s_].append(p[s_]["fro_imb"])
                                    acc["trd_" + s_].append(p[s_]["tr_delta1_rel"])
                                acc["lr"].append(p["lr_t"])
                            elif p["kind"] == "h1":
                                for s_ in ("m1", "m2"):
                                    acc["rat_" + s_].append(p[s_]["eff"])
                    mean = {k: float(np.mean(v)) for k, v in acc.items()}
                    if "fro_m1" not in mean:
                        parts.append(f"[{f:g}] n/a")
                        continue
                    rat = (f" ratio {mean['rat_m1']:.3f}/{mean['rat_m2']:.3f}" if "rat_m1" in mean else "")
                    parts.append(f"[{f:g}] fro_imb {mean['fro_m1']:+.3f}/{mean['fro_m2']:+.3f} tr_d1 "
                                 f"{mean['trd_m1']:+.3f}/{mean['trd_m2']:+.3f}{rat} lr_t {mean['lr']:.4g}")
                print(f"{op:12s} B{B:<4d} {fam:4s} (w {wr[0]:g} r0 {wr[1]:g} c {t['c']:g})  " + "  ".join(parts))
    matched_peak(by, res, fin)


def matched_peak(rows_by, res, fin):
    """At the ramp-family best's c*, the same peak under lin (w 0), hold (same w, r0 1) and the ramp (r0 0.3): 3-seed
    mean final and fro_imb (m1 / m2) at frac 0.01 and 1.0. Separates the start from the peak."""
    print("\n## 5. Same peak eta_p = c* eta_lin (c* of the ramp family's best), lin vs hold vs ramp start: final and "
          "fro_imb m1/m2 at frac 0.01 -> 1.0 (3-seed mean)")
    for (op, B), d in sorted(res.items()):
        w, _ = d["wr"]
        c = d["tr"]["c"]
        w = w if w > 0 else 0.05
        parts = []
        for lab, (ww, r0) in (("lin", (0.0, 1.0)), ("hold", (w, 1.0)), ("ramp", (w, 0.3))):
            rs = [rows_by.get((op, B, ww, r0, c, s)) for s in SEEDS]
            if any(r is None for r in rs):
                continue
            fi = float(np.mean([r["final"] for r in rs]))
            imb = {}
            for f in (0.01, 1.0):
                v = [[p[m]["fro_imb"] for m in ("m1", "m2")] for r in rs for p in r.get("probes", [])
                     if p["kind"] == "balance" and abs(p["frac"] - f) < 0.6 / r["T"] + 1e-9]
                imb[f] = np.mean(v, 0) if v else [float("nan")] * 2
            parts.append(f"{lab} {fi:.5f} imb {imb[0.01][0]:+.2f}/{imb[0.01][1]:+.2f}->{imb[1.0][0]:+.2f}/"
                         f"{imb[1.0][1]:+.2f}")
        print(f"{op:12s} B{B:<4d} c {c:g} w {w:g}: " + "   ".join(parts))


def main():
    if sys.argv[1] == "cells":
        cells(sys.argv[2])
    elif sys.argv[1] == "cells_ext":                 # cells_ext <dir> nys:128,nys_mfro:128
        cells(sys.argv[2], [(a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[3].split(",")])
    elif sys.argv[1] == "sanity":
        sanity(sys.argv[2])
    else:
        summary(sys.argv[2])


if __name__ == "__main__":
    main()

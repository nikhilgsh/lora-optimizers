"""Sweep R: does PoLoRA's adaptive radius rho = lr / (c_A sigma_max(B) + c_B sigma_max(A)) set the PoLoRA family's low lr
batch exponent and part of its large-batch penalty? Arms polora, polora_noradius (rho = lr flat, sigma_max(W) pin kept),
nys, nys_noradius, dimuon; beta1 0.9 (default); B in {16, 32, 64, 128}; seeds 0-2; N = 64000; settings cal_a1
(m=32, a=1, beta=0.15) and the three validation points (m=128 a=2 beta=0.5; m=128 a=1.5 beta=0.5; m=32 a=1.5 beta=0.15).

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius.py cells <cells.jsonl> [N] [m,a,beta ...]
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius.py edge <cells.jsonl>      # one more lr past each edge
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius.py summary "<gpu>" > results/lora_teacher_ce/radius_summary.txt
"""
import collections
import glob
import json
import math
import os
import sys

import numpy as np

import ce_momentum_summary as ms
import lora_teacher_ce_abmap_summary as base
import lora_teacher_ce_abmap_v2_summary as v2

RES = base.RES
RUNS = os.path.join(RES, "radius_runs.jsonl")
SETTINGS = ((32, 1.0, 0.15), (128, 2.0, 0.5), (128, 1.5, 0.5), (32, 1.5, 0.15))
ARMS = ("polora", "polora_noradius", "nys", "nys_noradius", "dimuon",
        "polora_fro", "nys_fro", "polora_mfro", "nys_mfro", "dimuon_mfro")
FRO_ARMS = ("polora_fro", "nys_fro", "polora_mfro", "nys_mfro", "dimuon_mfro")
STANDARD = dict(polora_fro="polora", nys_fro="nys", polora_mfro="polora", nys_mfro="nys", dimuon_mfro="dimuon")
# sweep F settings (N = 144000): cal_a1, the sweep-M MATCH setting, the validation setting where noradius helped least
F_SETTINGS = ((32, 1.0, 0.15), (256, 2.0, 0.15), (128, 2.0, 0.5))
# fro / mfro lr centres at cal_a1 (T/10 probes at B16 / B128, shifted down for the 10x longer run), scaled per setting
# by the polora tuned-lr ratio to cal_a1 at N = 144000 (radius / abmap_m512 tables)
F_CENTRE = {16: 0.2, 128: 0.8}
F_SETTING_RATIO = {(32, 1.0, 0.15): 1.0, (256, 2.0, 0.15): 1.0, (128, 2.0, 0.5): 1 / 3}
BS = (16, 32, 64, 128)
SEEDS = (0, 1, 2)
# noradius / polora tuned-lr ratio at cal_a1 m=32 beta1 0.9 (momentum_v2b_summary.txt: 0.055/0.3 at B16, 0.18/0.55
# at B128): only used to centre the noradius grids
NR_RATIO = {16: 0.055 / 0.3, 128: 0.18 / 0.55}
MANT = {0: 1.0, 1: 1.8, 2: 3.0, 3: 5.5}

PREREG = """# Pre-registered readings (written and committed before any radius run):
#   (R-a) noradius raises x of polora and of nys to dimuon's level (|x_noradius - x_dimuon| < 2 SE, and x_noradius -
#         x_arm > 2 SE) at EVERY setting  =>  the adaptive radius explains the PoLoRA family's low lr exponent.
#   (R-b) compare r_nr = |g_nr(128)| / |g_nr(16)| with r = |g(128)| / |g(16)|, g = L_nys - L_polora,
#         g_nr = L_nys_noradius - L_polora_noradius: if the Nystrom gain no longer vanishes with batch without the radius
#         (r_nr clearly above r, e.g. r_nr >= 2 r with g_nr(128) resolved by its paired SE), the radius is part of the
#         batch mystery; r_nr ~ r means it is not."""

PREREG_F = """# Pre-registered reading, sweep F (fro / mfro arms; written and committed before any fro / mfro run):
#   a Frobenius rule (polora_fro / nys_fro: per-factor ||dX||_F = c_X eta, no radius, no pin; polora_mfro / nys_mfro /
#   dimuon_mfro: one per-pair s with ||(alpha/r)(B dA + dB A)||_F = eta on unit-Frobenius directions) that gives
#   pen <= pen_dimuon while keeping L*(B16) <= L*(polora, B16) at a setting is a candidate fix to test in the LLM."""

G_SETTING = (128, 1.5, 0.15, 144000)
PREREG_G = """# Pre-registered readings, sweep G (m=128 a=1.5 beta=0.15 N=144000, all arms eager; written and committed before
#   any G run):
#   (G1) fro / mfro cut the whitening penalty to within 0.3 pp of dimuon's: |pen_X - pen_dimuon| <= 0.3 pp for
#        X in polora_fro, nys_fro, polora_mfro, nys_mfro.
#   (G2) under mfro, nys - dimuon < 0 at B128: L*(nys_mfro, 128) - L*(dimuon_mfro, 128) < 0 (paired; same magnitude
#        rule, only the direction differs; nys_mfro - dimuon also printed) -> the preconditioner's direction helps at
#        large batch.
#   (G3) the standard rule's B16 advantage over mfro is <= 0.0005: L*(X_mfro, 16) - L*(X, 16) <= 0.0005 for
#        X in polora, nys."""

DEFS = """# Definitions. L*(arm, B) = 3-seed-mean final held-out KL at the arm's best grid lr (diverged = +inf; tune() of
#   scripts/toy/ce_momentum_summary.py); ± = seed SE. eta* = parabola vertex in ln lr through lr* and its neighbours.
#   x = OLS slope of ln eta* on ln B over B in {16, 32, 64, 128}; ± = OLS SE (2 dof). * = some B's lr* at a grid edge.
#   g(B) = L*(nys) - L*(polora), g_nr(B) = L*(nys_noradius) - L*(polora_noradius), each arm at its own lr*, paired per
#   seed, ± = SE of the paired differences. S = gap(1.0) / gap(0.25), gap(f) = 3-seed-mean KL_nys - KL_polora at the
#   SAME lr (the polora arm's tuned lr) after a fraction f of the run (abmap_v2 O2 definition, 3 seeds here)."""


def snap(x):
    k = round(4 * math.log10(x))
    return float(f"{MANT[k % 4] * 10 ** (k // 4):.6g}")


def grid(center, half=3):
    k0 = round(4 * math.log10(center))
    return [snap(10 ** ((k0 + j) / 4)) for j in range(-half, half + 1)]


def interp(v16, v128, B):
    """Geometric interpolation in ln B between B = 16 and B = 128."""
    t = math.log(B / 16) / math.log(8)
    return math.exp((1 - t) * math.log(v16) + t * math.log(v128))


def cells(N=64000, settings=SETTINGS):
    """lr centres from the N = 64000 map, shifted by (N/64000)^-0.35 (cal_a1 m=32 lr* falls ~0.6-0.8x per doubling
    of N, horizon_m32_summary.txt)."""
    R, _, _ = v2.load()
    out = []
    shift = (N / base.N0) ** -0.35
    for m, a, b in settings:
        lr = {op: {B: base.tune(R[(m, a, b, base.N0, op, B)])["lr"] for B in (16, 128)} for op in ("polora", "dimuon")}
        for B in BS:
            cp = interp(lr["polora"][16], lr["polora"][128], B) * shift
            cnr = cp * interp(NR_RATIO[16], NR_RATIO[128], B)
            cd = interp(lr["dimuon"][16], lr["dimuon"][128], B) * shift
            centre = dict(polora=cp, nys=cp, polora_noradius=cnr, nys_noradius=cnr, dimuon=cd)
            for op in ARMS[:5]:                       # the five sweep-R arms (fro / mfro cells: f_cells)
                for l in grid(centre[op]):
                    for s in SEEDS:
                        out.append(dict(opt=op, B=B, m=m, a=a, beta=b, lr=l, seed=s, N=N))
    return out


def f_cells():
    """Sweep F cells at N = 144000: fro arms (7-point grid, scalar-lr) and mfro arms (9-point grid) x B x seeds at
    F_SETTINGS; the five standard R arms at the m = 256 setting (no R rows there); beta1 0.5 at B128 for polora_fro and
    polora (momentum reference) at cal_a1."""
    out = []
    N = 144000
    for st in F_SETTINGS:
        m, a, b = st
        for B in BS:
            c = interp(F_CENTRE[16], F_CENTRE[128], B) * F_SETTING_RATIO[st]
            for op in FRO_ARMS:
                for l in grid(c, half=3 if op.endswith("_fro") else 4):
                    for s in SEEDS:
                        out.append(dict(opt=op, B=B, m=m, a=a, beta=b, lr=l, seed=s, N=N))
    import lora_teacher_ce_abmap_v2_summary as v2m                    # m = 256 standard arms: centres from sweep M
    R, _, _ = v2m.load()
    m, a, b = F_SETTINGS[1]
    lr = {op: {B: base.tune(R[(m, a, b, N, op, B)])["lr"] for B in (16, 128)} for op in ("polora", "dimuon")}
    for B in BS:
        cp = interp(lr["polora"][16], lr["polora"][128], B)
        cnr = cp * interp(NR_RATIO[16], NR_RATIO[128], B)
        cd = interp(lr["dimuon"][16], lr["dimuon"][128], B)
        centre = dict(polora=cp, nys=cp, polora_noradius=cnr, nys_noradius=cnr, dimuon=cd)
        for op in ARMS[:5]:
            for l in grid(centre[op]):
                for s in SEEDS:
                    out.append(dict(opt=op, B=B, m=m, a=a, beta=b, lr=l, seed=s, N=N))
    m, a, b = F_SETTINGS[0]
    for op, c in (("polora_fro", F_CENTRE[128]), ("polora", 0.55)):
        for l in grid(c * 1.8):                                     # beta1 0.5 optima sit ~2x higher (momentum_v2)
            for s in SEEDS:
                out.append(dict(opt=op, B=128, m=m, a=a, beta=b, lr=l, seed=s, N=N, beta1=0.5))
    return out


def load():
    by = collections.defaultdict(list)
    for line in (l for p in sorted(glob.glob(os.path.join(RES, "radius_runs*.jsonl"))) for l in open(p)):
        r = json.loads(line)
        if "knobs" not in r:
            continue
        r.setdefault("beta1", 0.9)
        by[(r["m"], r["knobs"]["a"], r["knobs"]["beta"], r["knobs"]["N"])].append(r)
    return by


def edge_cells():
    """One more quarter-decade lr past the edge for each (setting, arm, B) whose 3-seed optimum is at a grid edge; for a
    pair arm the partner gets the same lr (S needs both arms at the polora arm's lr)."""
    out = []
    partner = dict(polora="nys", nys="polora", polora_noradius="nys_noradius", nys_noradius="polora_noradius")
    for (m, a, b, N), rs in load().items():
        tt = ms.tune(rs)
        have = {(r["opt"], r["B"], r["lr"], r["seed"]) for r in rs}
        for (op, _, B), t in tt.items():
            if t["bracketed"]:
                continue
            lrs = sorted(t["grid"])
            k = round(4 * math.log10(t["lr"])) + (-1 if t["lr"] == lrs[0] else 1)
            new = snap(10 ** (k / 4))
            for o in {op, partner.get(op, op)}:
                out += [dict(opt=o, B=B, m=m, a=a, beta=b, lr=new, seed=s, N=N) for s in SEEDS
                        if (o, B, new, s) not in have]
    return out


def ols(xs, ys):
    xs, ys = np.array(xs), np.array(ys)
    xm = xs - xs.mean()
    slope = float((xm * (ys - ys.mean())).sum() / (xm * xm).sum())
    resid = ys - (ys.mean() + slope * xm)
    se = math.sqrt((resid ** 2).sum() / (len(xs) - 2) / (xm * xm).sum()) if len(xs) > 2 else float("nan")
    return slope, se


def at(row, frac):
    return {r[0]: r[1] for r in row["curve"]}[int(round(row["T"] * frac))]


def summary(gpu):
    print(f"# CE LoRA toy sweep R (adaptive radius vs lr batch exponent), batched runner scripts/toy/lora_teacher_ce_batched.py "
          f"(code snapshot /mnt/ceph/users/nghosh/toysweep_src3 = c95b2406 without the uncommitted step_compile lines another session left in lora_teacher_ce_batched.py; the optimizer step is eager either way), GPU {gpu}.\n# Arms {', '.join(ARMS)}; beta1 0.9; B {BS}; "
          f"seeds {SEEDS}; N = 64000 and 144000 (= LLM step counts 9000 / 1125 at B16 / B128); 7+ quarter-decade lrs per (setting, arm, B), extended until interior; base_scale 1, "
          f"delta_scale 0.3, linear decay. Runs: {RES}/radius_runs*.jsonl.\n# Regenerate: PYTHONPATH=scripts/toy python "
          f"scripts/toy/lora_teacher_ce_radius.py summary \"<gpu>\"")
    print(PREREG)
    print(PREREG_F)
    print(PREREG_G)
    print(DEFS)
    order = lambda kv: (-kv[0][3], SETTINGS.index(kv[0][:3]) if kv[0][:3] in SETTINGS else 99)
    for (m, a, b, N), rs in sorted(load().items(), key=order):
        tt = ms.tune(rs)
        print(f"\n## setting m={m} a={a:g} beta={b:g} N={N} (T = {N // 16} / {N // 128} at B16 / B128)"
              + ("  (cal_a1)" if (m, a, b) == SETTINGS[0] else ""))
        print("# L*(B) ± seed SE @ lr* (eta*), * = lr* at a grid edge")
        for op in ARMS:
            parts = []
            for B in BS:
                t = tt.get((op, 0.9, B))
                if t is None:
                    parts.append(f"B{B} n/a")
                    continue
                v = list(t["per_seed"].values())
                se = ms.sd(v) / math.sqrt(len(v))
                parts.append(f"B{B} {t['best']:.4f}±{se:.4f}@{t['lr']:g}{'' if t['bracketed'] else '*'}"
                             f"({t['eta_star']:.3g})")
            print(f"{op:16s} " + "  ".join(parts))
        print("# pen = (L*(128) - L*(16)) / L*(16) per arm (same tokens N); * = an lr* at a grid edge")
        for op in ARMS:
            t16, t128 = tt.get((op, 0.9, 16)), tt.get((op, 0.9, 128))
            if t16 and t128:
                print(f"{op:16s} pen {100 * (t128['best'] - t16['best']) / t16['best']:+.2f}%"
                      f"{'' if t16['bracketed'] and t128['bracketed'] else ' *'}")
        print("# x = d ln eta* / d ln B (OLS over the 4 B) ± SE")
        xs = {}
        for op in ARMS:
            ts = [tt.get((op, 0.9, B)) for B in BS]
            if any(t is None for t in ts):
                print(f"{op:16s} n/a")
                continue
            x, se = ols([math.log(B) for B in BS], [math.log(t["eta_star"]) for t in ts])
            br = all(t["bracketed"] for t in ts)
            xs[op] = (x, se, br)
            print(f"{op:16s} x {x:+.3f} ± {se:.3f}{'' if br else '  * (an lr* at a grid edge: bound only)'}")
        fro_here = [op for op in FRO_ARMS if any((op, 0.9, B) in tt for B in BS)]
        if fro_here:
            print("# fro / mfro arms: tuned gap vs dimuon and vs the standard arm (polora / nys / dimuon) per B, paired"
                  " per seed: X - dimuon | X - standard; MATCH-F = pen_X <= pen_dimuon and L*(X, B16) <= L*(polora, B16)")
            for op in fro_here:
                parts = []
                for B in BS:
                    tx, td, ts = (tt.get((o, 0.9, B)) for o in (op, "dimuon", STANDARD[op]))
                    if not (tx and td and ts):
                        parts.append(f"B{B} n/a")
                        continue
                    def pg(t1, t2):
                        d = [t1["per_seed"][s] - t2["per_seed"][s] for s in SEEDS
                             if s in t1["per_seed"] and s in t2["per_seed"]]
                        return f"{np.mean(d):+.4f}±{ms.sd(d) / math.sqrt(len(d)):.4f}"
                    parts.append(f"B{B} {pg(tx, td)} | {pg(tx, ts)}")
                t16, t128 = tt.get((op, 0.9, 16)), tt.get((op, 0.9, 128))
                d16, d128, p16 = (tt.get(k) for k in (("dimuon", 0.9, 16), ("dimuon", 0.9, 128), ("polora", 0.9, 16)))
                flag = ""
                if all((t16, t128, d16, d128, p16)):
                    pen_x = (t128["best"] - t16["best"]) / t16["best"]
                    pen_d = (d128["best"] - d16["best"]) / d16["best"]
                    if pen_x <= pen_d and t16["best"] <= p16["best"]:
                        flag = "  MATCH-F"
                print(f"{op:12s} " + "  ".join(parts) + flag)
        def paired(o1, o2, B):
            t1, t2 = tt.get((o1, 0.9, B)), tt.get((o2, 0.9, B))
            if not (t1 and t2):
                return None
            d = [t1["per_seed"][s] - t2["per_seed"][s] for s in SEEDS if s in t1["per_seed"] and s in t2["per_seed"]]
            return float(np.mean(d)), ms.sd(d) / math.sqrt(len(d))
        rules = (("standard", "nys", "polora"), ("noradius", "nys_noradius", "polora_noradius"),
                 ("fro", "nys_fro", "polora_fro"), ("mfro", "nys_mfro", "polora_mfro"))
        if any(paired(n, p_, 16) for _, n, p_ in rules[2:]):
            print("# nys - polora within each magnitude rule (tuned, paired per seed), B16 | B128")
            for name, n, p_ in rules:
                a16, a128 = paired(n, p_, 16), paired(n, p_, 128)
                if a16 and a128:
                    print(f"{name:9s} B16 {a16[0]:+.4f}±{a16[1]:.4f}  B128 {a128[0]:+.4f}±{a128[1]:.4f}")
        for op in ("polora_fro", "polora", "nys", "nys_fro", "nys_mfro"):
            x, y = tt.get((op, 0.5, 128)), tt.get((op, 0.9, 128))
            if x and y:
                d = [x["per_seed"][s] - y["per_seed"][s] for s in SEEDS if s in x["per_seed"] and s in y["per_seed"]]
                print(f"# momentum Delta(0.5-0.9) {op} B128: {np.mean(d):+.4f} ± {ms.sd(d) / math.sqrt(len(d)):.4f} "
                      f"(lr* {x['lr']:g} vs {y['lr']:g}){'' if x['bracketed'] and y['bracketed'] else ' [UNBRACKETED]'}")
        if (m, a, b, N) == G_SETTING:
            def pen_of(op):
                t16, t128 = tt.get((op, 0.9, 16)), tt.get((op, 0.9, 128))
                return None if not (t16 and t128) else (t128["best"] - t16["best"]) / t16["best"]
            pd = pen_of("dimuon")
            print("# sweep G pre-registered checks")
            for op in ("polora_fro", "nys_fro", "polora_mfro", "nys_mfro"):
                px = pen_of(op)
                if px is not None and pd is not None:
                    print(f"G1 {op:12s} pen {100 * px:+.2f}% vs dimuon {100 * pd:+.2f}%: |diff| {100 * abs(px - pd):.2f} pp "
                          f"-> {'HOLDS' if abs(px - pd) <= 0.003 else 'FAILS'}")
            for ref in ("dimuon_mfro", "dimuon"):
                g = paired("nys_mfro", ref, 128)
                if g:
                    print(f"G2 nys_mfro - {ref} at B128: {g[0]:+.4f} ± {g[1]:.4f} -> "
                          f"{'HOLDS' if g[0] < 0 else 'FAILS'}{' (pre-registered comparison)' if ref == 'dimuon_mfro' else ''}")
            for op in ("polora", "nys"):
                g = paired(op + "_mfro", op, 16)
                if g:
                    print(f"G3 {op}_mfro - {op} at B16: {g[0]:+.4f} ± {g[1]:.4f} -> {'HOLDS' if g[0] <= 0.0005 else 'FAILS'}")
        print("# tuned Nystrom gain per B, paired per seed: g = L*(nys) - L*(polora), g_nr = L*(nys_noradius) - "
              "L*(polora_noradius)")
        gains = {}
        for tag, (n, p) in (("g", ("nys", "polora")), ("g_nr", ("nys_noradius", "polora_noradius"))):
            parts = []
            for B in BS:
                tn, tp = tt.get((n, 0.9, B)), tt.get((p, 0.9, B))
                if not (tn and tp):
                    parts.append(f"B{B} n/a")
                    continue
                d = [tn["per_seed"][s] - tp["per_seed"][s] for s in SEEDS if s in tn["per_seed"] and s in tp["per_seed"]]
                gm, gse = float(np.mean(d)), ms.sd(d) / math.sqrt(len(d))
                gains[(tag, B)] = (gm, gse)
                parts.append(f"B{B} {gm:+.4f}±{gse:.4f}{'' if tn['bracketed'] and tp['bracketed'] else '*'}")
            print(f"{tag:5s} " + "  ".join(parts))
        for tag in ("g", "g_nr"):
            if (tag, 16) in gains and (tag, 128) in gains and gains[(tag, 16)][0] != 0:
                print(f"# |{tag}(128)|/|{tag}(16)| = {abs(gains[(tag, 128)][0]) / abs(gains[(tag, 16)][0]):.3f}")
        print("# survival S = gap(1.0)/gap(0.25) at the polora arm's tuned lr (gap = nys arm - polora arm, 3-seed mean)")
        byk = collections.defaultdict(dict)
        for r in rs:
            if r.get("beta1", 0.9) == 0.9:            # survival is a beta1 0.9 (default) quantity
                byk[(r["opt"], r["B"], r["lr"])][r["seed"]] = r
        for n, p in (("nys", "polora"), ("nys_noradius", "polora_noradius")):
            parts = []
            for B in (16, 128):
                tp = tt.get((p, 0.9, B))
                if tp is None:
                    continue
                cn, cp = byk.get((n, B, tp["lr"]), {}), byk.get((p, B, tp["lr"]), {})
                S_ = [s for s in SEEDS if s in cn and s in cp and cn[s]["final"] is not None and cp[s]["final"] is not None]
                if len(S_) < len(SEEDS):
                    parts.append(f"B{B} n/a")
                    continue
                g = {f: float(np.mean([at(cn[s], f) - at(cp[s], f) for s in S_])) for f in (0.25, 1.0)}
                parts.append(f"B{B} lr {tp['lr']:g}: gap(0.25) {g[0.25]:+.4f} gap(1) {g[1.0]:+.4f} S={g[1.0] / g[0.25]:+.3f}")
            print(f"{n}-{p}: " + "   ".join(parts))


def main():
    mode = sys.argv[1]
    if mode == "fcells":
        cs = f_cells()
        with open(sys.argv[2], "w") as f:
            for c in cs:
                f.write(json.dumps(c) + "\n")
        print(f"fcells: {len(cs)} cells")
        return
    if mode in ("cells", "edge"):
        N = int(sys.argv[3]) if len(sys.argv) > 3 else base.N0
        sets = SETTINGS if len(sys.argv) <= 4 else [tuple(float(x) if i else int(x) for i, x in enumerate(p.split(",")))
                                                     for p in sys.argv[4:]]
        cs = cells(N, sets) if mode == "cells" else edge_cells()
        with open(sys.argv[2], "w") as f:
            for c in cs:
                f.write(json.dumps(c) + "\n")
        print(f"{mode}: {len(cs)} cells")
    else:
        summary(sys.argv[2])


if __name__ == "__main__":
    main()

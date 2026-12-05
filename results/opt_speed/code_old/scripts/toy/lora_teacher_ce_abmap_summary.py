"""Summary of the CE LoRA toy (a, beta, m) map (scripts/toy/lora_teacher_ce_abmap.py): observables O1-O6 per config,
the LLM targets, and the configs ranked by distance to those targets.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_abmap_summary.py > results/lora_teacher_ce/abmap_summary.txt
"""
import collections
import glob
import json
import math
import os

import numpy as np

from lora_teacher_summary import parabola_opt

RES = "results/lora_teacher_ce"
OPTS = ("dimuon", "polora", "nys")
GAPS = (("nys", "polora"), ("nys", "dimuon"), ("polora", "dimuon"))
N0, N1 = 64000, 128000
SEEDS = (0, 1)
# LLM targets (not re-measured here)
LLM = dict(S16=0.13, S128=0.015, g16_np=-0.0022, g16_pd=0.0002, g128_np=-0.0002, g128_pd=0.0015,
           x_dimuon=0.5, x_polora=0.30, x_nys=0.25, bn16=0.03, bn128=0.3)
TOL = dict(S=0.1, g=0.001, x=0.1, bn=math.log(2))
CAP = 10.0


def load():
    R = collections.defaultdict(lambda: collections.defaultdict(dict))   # (m, a, beta, N, opt, B) -> lr -> seed -> row
    BN = {}                                                              # (m, a, beta, opt, B) -> noise-probe row
    files = [(f, False) for f in sorted(glob.glob(f"{RES}/abmap_runs*.jsonl"))] + \
        [(f, True) for f in sorted(glob.glob(f"{RES}/abmap_crashes*.jsonl"))]
    for path, crash in files:
        for line in open(path):
            d = json.loads(line)
            kn = d["knobs"]
            d["crash"] = crash
            key = (kn.get("m", 1), kn["a"], kn["beta"], kn["N"], d["opt"], d["B"])
            if "bnoise" in d:
                BN[key[:3] + key[4:]] = d
            elif not d.get("bn"):
                R[key][d["lr"]][d["seed"]] = d
    init = {(d["a"], d["beta"]): d["init_kl"] for d in map(json.loads, open(f"{RES}/abmap_init.jsonl"))}
    return R, init, BN


def fin(row):
    return math.inf if row["crash"] or row["final"] is None else row["final"]


def tune(cell):
    """2-seed-mean optimum over lrs with both seeds; diverged/crashed = +inf. eta = parabola vertex in ln lr."""
    m = {lr: np.mean([fin(s[k]) for k in SEEDS]) for lr, s in cell.items() if all(k in s for k in SEEDS)}
    if not m or all(v == math.inf for v in m.values()):
        return None
    lrs = sorted(m)
    i = int(np.argmin([m[l] for l in lrs]))
    interior = 0 < i < len(lrs) - 1
    if interior and math.isfinite(m[lrs[i - 1]]) and math.isfinite(m[lrs[i + 1]]):
        eta, _ = parabola_opt([math.log(l) for l in lrs[i - 1:i + 2]], [m[l] for l in lrs[i - 1:i + 2]])
    else:
        eta = lrs[i]
    return dict(lr=lrs[i], loss=m[lrs[i]], eta=eta, interior=interior, grid=m,
                seeds=[fin(cell[lrs[i]][k]) for k in SEEDS])


def at(row, frac):
    """KL after round(frac*T) steps; linear interpolation in t between the neighbouring evals if that step was not
    recorded (runs launched before 0.25 / 0.75 were added to the eval grid)."""
    c = {r[0]: r[1] for r in row["curve"]}
    t = int(round(row["T"] * frac))
    if t in c:
        return c[t]
    lo, hi = max(s for s in c if s < t), min(s for s in c if s > t)
    return c[lo] + (c[hi] - c[lo]) * (t - lo) / (hi - lo)


def fmt(x, f="+.4f"):
    return "  n/a  " if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, f)


def observables(R, BN, cfg):
    m, a, b = cfg
    o = {}
    T = {(op, B, N): tune(R[(m, a, b, N, op, B)]) for op in OPTS for B in (16, 128) for N in (N0, N1)
         if R.get((m, a, b, N, op, B))}
    T = o["T"] = {k: v for k, v in T.items() if v}
    for B in (16, 128):
        sl = {}
        for op in ("nys", "polora"):                           # O3 slope d ln KL / d ln N at each N's tuned lr
            if (op, B, N0) in T and (op, B, N1) in T and math.isfinite(T[(op, B, N1)]["loss"]):
                sl[op] = math.log(T[(op, B, N1)]["loss"] / T[(op, B, N0)]["loss"]) / math.log(N1 / N0)
        o[f"slope{B}"] = sl
        s_avg = float(np.mean(list(sl.values()))) if sl else None
        for x, y in GAPS:                                      # O1 tuned gaps (paired per seed) and token speedups
            if (x, B, N0) in T and (y, B, N0) in T:
                d = np.array(T[(x, B, N0)]["seeds"]) - np.array(T[(y, B, N0)]["seeds"])
                sp = (T[(x, B, N0)]["loss"] / T[(y, B, N0)]["loss"]) ** (1 / s_avg) if s_avg else None
                o[f"g{B}_{x[0]}{y[0]}"] = dict(m=float(d.mean()), d=d, sp=sp,
                                               br=T[(x, B, N0)]["interior"] and T[(y, B, N0)]["interior"])
        for which in ("polora", "nys"):                        # O2 equal-lr nys - polora at each tuned lr
            if ("nys", B, N0) not in T or ("polora", B, N0) not in T:
                continue
            lr = T[(which, B, N0)]["lr"]
            cn, cp = R[(m, a, b, N0, "nys", B)].get(lr, {}), R[(m, a, b, N0, "polora", B)].get(lr, {})
            S = [s for s in SEEDS if s in cn and s in cp and math.isfinite(fin(cn[s])) and math.isfinite(fin(cp[s]))]
            if len(S) < len(SEEDS):
                continue
            g = {f: float(np.mean([at(cn[s], f) - at(cp[s], f) for s in S])) for f in (0.25, 1.0)}
            o[f"eq{B}_{which}"] = dict(lr=lr, g25=g[0.25], g1=g[1.0], S=g[1.0] / g[0.25])
        for op in ("nys", "polora"):                           # O6 B / B_noise at f = 0.25 (seed 0, tuned lr)
            r = BN.get((m, a, b, op, B))
            if r is not None and (op, B, N0) in T and r["lr"] == T[(op, B, N0)]["lr"]:
                o[f"bn{B}_{op}"] = r["bnoise"]
    for op in OPTS:                                            # O4 lr exponent
        if (op, 16, N0) in T and (op, 128, N0) in T:
            t16, t128 = T[(op, 16, N0)], T[(op, 128, N0)]
            o[f"x_{op}"] = (math.log(t128["eta"] / t16["eta"]) / math.log(8), t16["interior"] and t128["interior"])
    return o


def dist(o):
    """RMS over the available components of min(|toy - LLM| / tol, CAP); returns (D, n used, n total)."""
    terms = []
    for B in (16, 128):
        e = o.get(f"eq{B}_polora")
        terms.append(None if e is None else (e["S"] - LLM[f"S{B}"]) / TOL["S"])
    for key in ("g16_np", "g16_pd", "g128_np", "g128_pd"):
        g = o.get(key)
        terms.append(None if g is None else (g["m"] - LLM[key]) / TOL["g"])
    for op in OPTS:
        x = o.get(f"x_{op}")
        terms.append(None if x is None else (x[0] - LLM[f"x_{op}"]) / TOL["x"])
    for B in (16, 128):
        r = o.get(f"bn{B}_nys")
        ok = r is not None and r["B_over_Bnoise"] > 0      # ‖ḡ‖² estimate <= 0: noise-dominated, unresolved
        terms.append(math.log(r["B_over_Bnoise"] / LLM[f"bn{B}"]) / TOL["bn"] if ok else None)
    have = [min(abs(t), CAP) for t in terms if t is not None]
    return (math.sqrt(np.mean(np.square(have))) if have else math.inf), len(have), len(terms)


HEADER = """# CE LoRA toy (a, beta, m) map. Toy: scripts/toy/lora_teacher_ce.py, cells run by scripts/toy/lora_teacher_ce_abmap_cell.py
#   (identical trajectory to lora_teacher_ce.run_cell; checked: same final KL at m = 1), orchestrated by
#   scripts/toy/lora_teacher_ce_abmap.py. Knobs = cal_a1 except a, beta, m: base_scale 1, delta_scale 0.3, tau_max 2,
#   zipf 1, k 16, oversample 16, linear decay to 0, no warmup. m = labelled examples per "sequence": a step sees B
#   sequences = B*m examples; N counts sequences (N = 64000 -> T = 4000 / 500 steps at B16 / B128); Nystrom refresh =
#   refresh_frac x N/16 steps (89 at N = 64000). lr grid: half-decade G = {1e-3, 3e-3, ..., 10, 30}; seed 0 extended
#   until its optimum is interior, then seeds 0,1 at the optimum and both neighbours, extended until the 2-seed
#   optimum is interior. Runs: results/lora_teacher_ce/abmap_runs.jsonl (eval curve every 2% of T with the lr used by
#   that step), crashes: abmap_crashes.jsonl. Regenerate:
#   PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_abmap_summary.py > results/lora_teacher_ce/abmap_summary.txt
# Definitions. KL = held-out KL(p*||p) at the end of training (excess CE over the teacher entropy). L_X = tuned KL of
#   opt X: 2-seed mean at X's best grid lr (diverged/crashed = +inf). d = nys (Nystrom), p = polora, m = dimuon.
#   O1 g_B(X-Y) = L_X - L_Y at batch B, N = 64000, mean of the per-seed paired differences [seed0, seed1];
#      token speedup sp(X over Y) = (L_X/L_Y)^(1/s_B), s_B = mean O3 slope of nys and polora at B (>1: X reaches L_X
#      with fewer tokens than Y needs, extrapolated along L ∝ N^s).
#   O2 gap(f) = KL_nys - KL_polora at the same lr (polora's tuned lr; nys's tuned lr in brackets) after a fraction f
#      of the run, 2-seed mean; S = gap(1.0)/gap(0.25).
#   O3 s_B(X) = ln(L_X(N = 128000)/L_X(N = 64000))/ln 2, each N at its own tuned lr (2 seeds).
#   O4 x(X) = ln(eta*_128/eta*_16)/ln 8, eta* = parabola vertex in ln lr through the best grid point and its neighbours.
#   O5 KL0 = KL at initialization (ΔW = 0; independent of opt and m); final tuned KL per opt in the first table.
#   O6 B/B_noise at f = 0.25 of the seed-0 run at the opt's tuned lr: B_noise = tr Σ / ‖ḡ‖² per example (K = 1024
#      gradients of b = 16 fresh examples, McCandlish simple noise scale, estimator of lora_teacher_ce_scorecard.py),
#      B = examples per step (= sequences / per-sequence B_noise). ± = jackknife se of B_noise, relative.
#   * = optimum at the edge of its grid (unbracketed); ~ = the two per-seed differences disagree in sign.
# LLM targets (not re-measured): S16 0.13, S128 0.015 (nys - polora, equal lr); tuned g16(d-p) -0.0022, g16(p-m) +0.0002,
#   g128(d-p) -0.0002, g128(p-m) +0.0015; x dimuon ~0.5, polora ~0.30, nys ~0.25; Nystrom B/B_noise early 0.02-0.04
#   (B16), ~0.3 (B128).
# Distance D = RMS over 11 components of min(|toy - LLM| / tol, 10): S16, S128 (tol 0.1); the four tuned gaps in KL
#   units (tol 0.001; meaningful at m = 32, where toy gaps are on the LLM's scale); x per opt (tol 0.1);
#   ln(B/B_noise / target) for Nystrom at B16 (target 0.03) and B128 (0.3) (tol ln 2). Components missing because of
#   crashes are dropped; n = components used."""


def main():
    R, init, BN = load()
    cfgs = sorted({k[:3] for k in R})
    obs = {c: observables(R, BN, c) for c in cfgs}
    print(HEADER + "\n")
    lab = lambda c: f"m={c[0]:<2d} a={c[1]:<4g} b={c[2]:<5g}"

    print("## seed spread (cells with > 2 seeds): final KL per seed; paired nys - polora per seed")
    for (m, a, b, N, op, B), cell in sorted(R.items()):
        for lr, ss in sorted(cell.items()):
            if len(ss) > 2 and op == "nys":
                cp = R.get((m, a, b, N, "polora", B), {}).get(lr, {})
                sh = sorted(set(ss) & set(cp))
                fn = [fin(ss[s]) for s in sh]
                fp = [fin(cp[s]) for s in sh]
                d = np.array(fn) - np.array(fp)
                print(f"m={m} a={a:g} b={b:g} N={N} B{B} lr={lr:g} seeds {sh}: nys sd {np.std(fn, ddof=1):.4f}  "
                      f"polora sd {np.std(fp, ddof=1):.4f}  nys-polora {' '.join(f'{v:+.4f}' for v in d)}  "
                      f"mean {d.mean():+.4f} sd {d.std(ddof=1):.4f}")

    print("\n## O5 + tuned final KL per opt (lr*), N = 64000")
    for c, o in obs.items():
        parts = []
        for B in (16, 128):
            for op in OPTS:
                t = o["T"].get((op, B, N0))
                parts.append(f"{op[0]}{B} {t['loss']:.4f}@{t['lr']:g}{'' if t['interior'] else '*'}" if t
                             else f"{op[0]}{B} not run")
        print(f"{lab(c)} KL0={fmt(init.get(c[1:]), '.4f')}  " + "  ".join(parts))

    print("\n## O1 tuned gaps at N = 64000: mean [seed0, seed1], token speedup")
    for c, o in obs.items():
        parts = []
        for B in (16, 128):
            for x, y in GAPS:
                g = o.get(f"g{B}_{x[0]}{y[0]}")
                if g is None:
                    parts.append(f"g{B}({x[0]}-{y[0]}) n/a")
                    continue
                amb = "~" if np.sign(g["d"][0]) != np.sign(g["d"][1]) else ""
                parts.append(f"g{B}({x[0]}-{y[0]}) {g['m']:+.4f}{amb}{'' if g['br'] else '*'} "
                             f"[{g['d'][0]:+.4f},{g['d'][1]:+.4f}] sp {fmt(g['sp'], '.2f')}")
        print(f"{lab(c)} " + "  ".join(parts))

    print("\n## O2 equal-lr nys - polora: gap(0.25), gap(1.0), S at polora's tuned lr [S at nys's tuned lr]")
    for c, o in obs.items():
        parts = []
        for B in (16, 128):
            e, f = o.get(f"eq{B}_polora"), o.get(f"eq{B}_nys")
            t = f"B{B} lr {e['lr']:g}: {e['g25']:+.4f} {e['g1']:+.4f} S={e['S']:+.3f}" if e else f"B{B} n/a"
            t += f" [lr {f['lr']:g}: S={f['S']:+.3f}]" if f else " [n/a]"
            parts.append(t)
        print(f"{lab(c)} " + "   ".join(parts))

    print("\n## O3 loss-vs-budget slope s = d ln KL / d ln N (N 64000 -> 128000, tuned); O4 lr exponents")
    for c, o in obs.items():
        sl = "  ".join(f"s{B}({op[0]}) {fmt(o[f'slope{B}'].get(op), '+.3f')}" for B in (16, 128)
                       for op in ("nys", "polora"))
        xs = "  ".join(f"x({op}) {o[f'x_{op}'][0]:+.2f}{'' if o[f'x_{op}'][1] else '*'}" if f"x_{op}" in o
                       else f"x({op}) n/a" for op in OPTS)
        print(f"{lab(c)} {sl}   |  {xs}")

    print("\n## O6 B/B_noise at f = 0.25 (seed 0, tuned lr): nys, polora; ± relative jackknife se")
    for c, o in obs.items():
        parts = []
        for B in (16, 128):
            for op in ("nys", "polora"):
                r = o.get(f"bn{B}_{op}")
                parts.append(f"B{B} {op} {r['B_over_Bnoise']:.3f}±{r['B_noise_se'] / r['B_noise']:.0%}" if r
                             else f"B{B} {op} n/a")
        print(f"{lab(c)} " + "  ".join(parts))

    print("\n## crashes (processes that exited nonzero; abmap_crashes.jsonl)")
    nc = 0
    for (m, a, b, N, op, B), cell in sorted(R.items()):
        lrs = sorted(lr for lr, ss in cell.items() if any(r["crash"] for r in ss.values()))
        if lrs:
            nc += 1
            n = sum(r["crash"] for ss in cell.values() for r in ss.values())
            err = next(r for ss in cell.values() for r in ss.values() if r["crash"])["error"]
            print(f"m={m} a={a:g} b={b:g} N={N} {op} B{B}: {n} crashed runs at lr {lrs}; {err[:120]}")
    if not nc:
        print("none")

    print("\n## distance to the LLM targets (lower = closer)")
    for (D, n, nt), c in sorted(((dist(o), c) for c, o in obs.items()), key=lambda t: t[0][0]):
        print(f"{lab(c)} D={D:.2f} (n={n}/{nt})")


if __name__ == "__main__":
    main()

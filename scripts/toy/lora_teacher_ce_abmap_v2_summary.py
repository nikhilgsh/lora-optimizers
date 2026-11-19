"""Summary of the batched-runner (a, beta, m) map (abmap v2): the SAME observables O1-O6, LLM targets and distance D
as scripts/toy/lora_teacher_ce_abmap_summary.py (its tune / observables / dist / printing are reused unchanged; only
the loader, the KL0 source and the header differ), plus a cross-check against the old runner's complete chains, a
phase-change scan over adjacent grid points, and the configs nearest the LLM targets.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_abmap_v2_summary.py "<gpu name>" \
        > results/lora_teacher_ce/abmap_v2_summary.txt
    ABMAP_TAG=abmap_m512 ABMAP_N0=144000 PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_abmap_v2_summary.py \
        "<gpu name>" > results/lora_teacher_ce/abmap_m512_summary.txt
    ABMAP_TAG=abmap_m2 ABMAP_N0=144000 ABMAP_EXTRA=radius_runs_144k_cal.jsonl PYTHONPATH=scripts/toy \
        python scripts/toy/lora_teacher_ce_abmap_v2_summary.py "<gpu name>" > results/lora_teacher_ce/abmap_m2_summary.txt
"""
import collections
import glob
import json
import math
import os
import sys

import numpy as np

import lora_teacher_ce_abmap_summary as base

RES = base.RES
TAG = os.environ.get("ABMAP_TAG", "abmap_v2")      # run files {TAG}_runs*.jsonl, {TAG}_bn*.jsonl
if os.environ.get("ABMAP_N0"):                    # tuning horizon (N1 = 2 N0 for the O3 slope)
    base.N0 = int(os.environ["ABMAP_N0"])
    base.N1 = 2 * base.N0
PEN_TOL = 0.003                                   # D tolerance of the relative batch penalty components (and MATCH)
PEN_OPTS = ("dimuon", "polora", "nys")
LLM_PEN = {k: v["pen"] for k, v in json.load(open(os.path.join(os.path.dirname(RES), "alignment",
                                                               "llm_batch_penalty.json")))["pen"].items()}
GAP_FLOOR = 0.0005            # phase scan: a gap counts as an ordering only above this (paired seed sd 0.0002-0.0003)
OLD_LOAD = base.load          # the old runner's loader (abmap_runs*.jsonl); main() replaces base.load with load()


def load():
    """(m, a, beta, N, opt, B) -> lr -> seed -> row from abmap_v2_runs*.jsonl; B_noise probe rows (seed 0, tuned lr,
    N = 64000, --bn_fracs 0.25) from abmap_v2_bn*.jsonl; KL0 = the t = 0 point of any curve (ΔW = 0)."""
    R = collections.defaultdict(lambda: collections.defaultdict(dict))
    BN, init = {}, {}
    extra = [p_ for g_ in os.environ.get("ABMAP_EXTRA", "").split(",") if g_ for p_ in sorted(glob.glob(f"{RES}/{g_}"))]
    for path in sorted(glob.glob(f"{RES}/{TAG}_runs*.jsonl")) + extra:
        for line in open(path):
            d = json.loads(line)
            if path in extra and (d.get("opt") not in base.OPTS or d.get("beta1", 0.9) != 0.9):
                continue                              # extra sources (e.g. sweep R rows): standard arms, beta1 0.9
            d["error"], d["crash"] = d.get("crash"), bool(d.get("crash"))
            kn = d.get("knobs")
            if kn is None:                       # crashed rows carry no knobs: recover from the launch file name
                continue
            key = (d["m"], kn["a"], kn["beta"], kn["N"], d["opt"], d["B"])
            R[key][d["lr"]][d["seed"]] = d
            if d["curve"]:
                init[(kn["a"], kn["beta"])] = d["curve"][0][1]
    for path in sorted(glob.glob(f"{RES}/{TAG}_bn*.jsonl")):
        for line in open(path):
            d = json.loads(line)
            kn = d.get("knobs")
            pr = [p for p in d.get("probes", []) if p["kind"] == "bnoise"]
            if kn is None or not pr:
                continue
            d["bnoise"] = pr[0]
            BN[(d["m"], kn["a"], kn["beta"], d["opt"], d["B"])] = d
    return R, init, BN


def old_complete():
    """Tuned L per (a, beta, B, opt) from the old runner's m = 32 rows (abmap_runs*.jsonl), with base.load."""
    R, _, _ = OLD_LOAD()
    out = {}
    for (m, a, b, N, op, B), cell in R.items():
        if m == 32 and N == base.N0:
            t = base.tune(cell)
            if t:
                out[(a, b, B, op)] = t
    return out


def main():
    gpu = sys.argv[1] if len(sys.argv) > 1 else "unknown"
    base.load = load
    base.HEADER = HEADER.format(gpu=gpu)
    base.main()
    R, init, BN = load()
    cfgs = sorted({k[:3] for k in R})
    obs = {c: base.observables(R, BN, c) for c in cfgs}

    print("\n## cross-check vs the old runner (abmap_runs*.jsonl, m = 32): tuned L (lr*) old vs v2, N = 64000")
    old = old_complete()
    diffs = []
    for (a, b, B, op), t_old in sorted(old.items()):
        t_new = obs.get((32, a, b), {}).get("T", {}).get((op, B, base.N0))
        if t_new is None:
            continue
        both = t_old["interior"] and t_new["interior"]
        diffs.append((t_new["loss"] - t_old["loss"], both))
        print(f"a={a:<4g} b={b:<5g} B{B:<3d} {op:<6s} old {t_old['loss']:.4f}@{t_old['lr']:g}"
              f"{'' if t_old['interior'] else '*'}  v2 {t_new['loss']:.4f}@{t_new['lr']:g}"
              f"{'' if t_new['interior'] else '*'}  v2-old {t_new['loss'] - t_old['loss']:+.4f}")
    if diffs:
        d = np.array([x for x, ok in diffs if ok])
        print(f"# both interior: n={len(d)}, mean v2-old {d.mean():+.5f}, median |v2-old| {np.median(abs(d)):.5f}, "
              f"max |v2-old| {abs(d).max():.5f}")

    print("\n## phase-change scan: sign flips of an ordering between adjacent grid points (same m, one of a / beta"
          " one step apart). Orderings: g16(d-p), g128(d-p), g16(p-m), g128(p-m) (sign of the tuned gap), and [S128 < S16]."
          " A flip is listed only when the ordering is resolved at BOTH points: both seeds' paired gaps share a sign and"
          f" |gap| >= {GAP_FLOOR} (~2x the paired seed sd in the seed-spread rows);"
          " |S128 - S16| >= 0.05.")
    A = sorted({c[1] for c in cfgs})
    Bt = sorted({c[2] for c in cfgs})

    def sgn(o, key, resolved=False):
        """(ordering, text); with resolved=True None unless the ordering is resolved: both seeds' paired gaps share
        a sign (gaps), or |S128 - S16| >= 0.05 (survival)."""
        if key == "S":
            e16, e128 = o.get("eq16_polora"), o.get("eq128_polora")
            if not (e16 and e128) or (resolved and abs(e128["S"] - e16["S"]) < 0.05):
                return None
            return (e128["S"] < e16["S"], f"S16 {e16['S']:+.3f} S128 {e128['S']:+.3f}")
        g = o.get(key)
        if g is None or (resolved and (np.sign(g["d"][0]) != np.sign(g["d"][1]) or abs(g["m"]) < GAP_FLOOR)):
            return None
        return (g["m"] > 0, f"{g['m']:+.4f} [{g['d'][0]:+.4f},{g['d'][1]:+.4f}]")
    nflip = 0
    for c in cfgs:
        m, a, b = c
        nb = []
        if a in A and A.index(a) + 1 < len(A):
            nb.append((m, A[A.index(a) + 1], b))
        if b in Bt and Bt.index(b) + 1 < len(Bt):
            nb.append((m, a, Bt[Bt.index(b) + 1]))
        for c2 in nb:
            if c2 not in obs:
                continue
            for key in ("g16_np", "g128_np", "g16_pd", "g128_pd", "S"):
                s1, s2 = sgn(obs[c], key, True), sgn(obs[c2], key, True)
                if s1 and s2 and s1[0] != s2[0]:
                    nflip += 1
                    print(f"m={m} ({a:g},{b:g}) -> ({c2[1]:g},{c2[2]:g}) {key}: {s1[1]}  ->  {s2[1]}")
    if not nflip:
        print("none")

    def pen(o, op):
        t16, t128 = o["T"].get((op, 16, base.N0)), o["T"].get((op, 128, base.N0))
        if not (t16 and t128) or not (math.isfinite(t16["loss"]) and math.isfinite(t128["loss"])):
            return None
        return (t128["loss"] - t16["loss"]) / t16["loss"], t16["interior"] and t128["interior"]

    def d14(o):
        D, n, nt = base.dist(o)
        terms = []
        for op in PEN_OPTS:
            p_ = pen(o, op)
            if p_ is not None:
                terms.append(min(abs(p_[0] - LLM_PEN[op]) / PEN_TOL, base.CAP))
        if not math.isfinite(D):
            return math.inf, len(terms), nt + len(PEN_OPTS)
        tot = D * D * n + sum(t * t for t in terms)
        return math.sqrt(tot / (n + len(terms))), n + len(terms), nt + len(PEN_OPTS)

    print(f"\n## relative batch penalty pen = (L*_128 - L*_16) / L*_16 per arm (same tokens, N = {base.N0}); * = an lr* at"
          f" a grid edge. LLM (results/alignment/llm_batch_penalty.json, full eval CE): "
          + ", ".join(f"{k} {100 * v:+.2f}%" for k, v in LLM_PEN.items()))
    print(f"#   MATCH = each of pen_dimuon, pen_polora, pen_nys within {100 * PEN_TOL:.1f} percentage points of its LLM value"
          " AND pen_dimuon < pen_polora < pen_nys (the LLM ordering)")
    for c in cfgs:
        o = obs[c]
        ps = {op: pen(o, op) for op in ("dimuon", "polora", "nys")}
        g = o.get("g16_nd")
        ok = (all(ps[op] is not None for op in PEN_OPTS)
              and all(abs(ps[op][0] - LLM_PEN[op]) <= PEN_TOL for op in PEN_OPTS)
              and ps["dimuon"][0] < ps["polora"][0] < ps["nys"][0])
        print(f"m={c[0]:<3d} a={c[1]:<4g} b={c[2]:<5g} " + "  ".join(
            f"pen_{op} {'n/a' if v is None else format(100 * v[0], '+.2f') + '%' + ('' if v[1] else '*')}"
            for op, v in ps.items()) + f"  g16(n-d) {'n/a' if g is None else format(g['m'], '+.4f')}"
            + ("  MATCH" if ok else ""))

    print(f"\n## D14 = D with pen_dimuon, pen_polora, pen_nys added as components (|toy - LLM| / {PEN_TOL}, capped at"
          f" {base.CAP:g}; LLM targets above); the 11-component D (abmap_summary definition) in brackets; nearest first")
    for (D, n, nt), c in sorted(((d14(o), c) for c, o in obs.items()), key=lambda t: t[0][0]):
        print(f"m={c[0]:<3d} a={c[1]:<4g} b={c[2]:<5g} D14={D:.2f} (n={n}/{nt})  [D={base.dist(obs[c])[0]:.2f}]")

    print("\n## selection (sweep M2 rule): rel16 = g16(n-d) / L_d16, rel128 = g128(n-d) / L_d128 (tuned, paired 2-seed"
          " mean); PASS = rel16 <= -0.3% (nys ahead at B16) AND g128(n-d) >= 0 (reversal at B128); passing configs ranked"
          f" by Dpen = RMS over dimuon / polora / nys of (pen - pen_LLM) / {PEN_TOL} (LLM rel16 = -0.58%, g128(n-d) ="
          " +0.0013 on full CE)")
    rows = []
    for c in cfgs:
        o = obs[c]
        g16, g128 = o.get("g16_nd"), o.get("g128_nd")
        t16, t128 = o["T"].get(("dimuon", 16, base.N0)), o["T"].get(("dimuon", 128, base.N0))
        ps = {op: pen(o, op) for op in PEN_OPTS}
        if g16 is None or g128 is None or not (t16 and t128) or any(v is None for v in ps.values()):
            continue
        rel16, rel128 = g16["m"] / t16["loss"], g128["m"] / t128["loss"]
        ok = rel16 <= -0.003 and g128["m"] >= 0
        dpen = math.sqrt(np.mean([((ps[op][0] - LLM_PEN[op]) / PEN_TOL) ** 2 for op in PEN_OPTS]))
        rows.append((not ok, dpen, c, rel16, rel128, g128["m"], ps, d14(o)[0], ok))
    for _, dpen, c, rel16, rel128, g128m, ps, D, ok in sorted(rows, key=lambda r: (r[0], r[1])):
        print(f"m={c[0]:<3d} a={c[1]:<4g} b={c[2]:<5g} rel16 {100 * rel16:+.2f}%  rel128 {100 * rel128:+.2f}% "
              f"(g128 {g128m:+.4f})  " + "  ".join(f"pen_{op} {100 * ps[op][0]:+.2f}%" for op in PEN_OPTS)
              + f"  Dpen {dpen:.2f}  D14 {D:.2f}" + ("  PASS" if ok else ""))

    print("\n## LLM facts per config: [d128 S < d16 S] (Nystrom survival lower at B128), and D; nearest first")
    for (D, n, nt), c in sorted(((base.dist(o), c) for c, o in obs.items()), key=lambda t: t[0][0])[:8]:
        s = sgn(obs[c], "S")
        print(f"m={c[0]:<3d} a={c[1]:<4g} b={c[2]:<5g} D={D:.2f} (n={n}/{nt})  survival B128<B16: "
              f"{'n/a' if s is None else ('yes' if s[0] else 'NO')} ({'' if s is None else s[1]})")


HEADER = """# CE LoRA toy (a, beta, m) map, v2: batched runner (scripts/toy/lora_teacher_ce_batched.py, code snapshot of commit
#   b1ecfed9), GPU {gpu}. Full Cartesian grid instead of adaptive chains: a in {{0.5,1,1.5,2}} x beta in
#   {{0.05,0.15,0.5,1.0}} x m in {{32,128}} x B in {{16,128}} x opts {{dimuon,polora,nys}} x seeds {{0,1}} x half-decade lr grid
#   (dimuon 0.003-0.3, polora / nys 0.03-3, extended per (m, B, opt) until every 2-seed optimum is interior), N = 64000.
#   Slope pass: N = 128000 for nys and polora at each tuned lr and both neighbours, seeds 0,1. B_noise pass: seed 0 at
#   each tuned lr, --bn_fracs 0.25 (rerun of that cell with the probe; abmap_v2_bn*.jsonl). Knobs = cal_a1 except a,
#   beta, m: base_scale 1, delta_scale 0.3, tau_max 2, zipf 1, k 16, oversample 16, linear decay to 0, no warmup;
#   Nystrom refresh = refresh_frac x N/16 steps. Runs: results/lora_teacher_ce/abmap_v2_runs*.jsonl (eval curve
#   every 2.5% of T). KL0 = the t = 0 point of the curves. Regenerate:
#   PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_abmap_v2_summary.py "<gpu>" > results/lora_teacher_ce/abmap_v2_summary.txt
# Definitions O1-O6, the LLM targets and the distance D are IDENTICAL to results/lora_teacher_ce/abmap_summary.txt (the
#   observable / tuning / distance code is imported from scripts/toy/lora_teacher_ce_abmap_summary.py unchanged).
#   O2 gap(0.25) is read at the recorded eval round(0.25 T) (no interpolation needed: 0.25 is on the eval grid).
# Definitions. KL = held-out KL(p*||p) at the end of training (excess CE over the teacher entropy). L_X = tuned KL of
#   opt X: 2-seed mean at X's best grid lr (diverged/crashed = +inf). d = nys (Nystrom), p = polora, m = dimuon.
#   O1 g_B(X-Y) = L_X - L_Y at batch B, N = 64000, mean of the per-seed paired differences [seed0, seed1];
#      token speedup sp(X over Y) = (L_X/L_Y)^(1/s_B), s_B = mean O3 slope of nys and polora at B.
#   O2 gap(f) = KL_nys - KL_polora at the same lr (polora's tuned lr; nys's tuned lr in brackets) after a fraction f
#      of the run, 2-seed mean; S = gap(1.0)/gap(0.25) ("survival").
#   O3 s_B(X) = ln(L_X(N = 128000)/L_X(N = 64000))/ln 2, each N at its own tuned lr (2 seeds).
#   O4 x(X) = ln(eta*_128/eta*_16)/ln 8, eta* = parabola vertex in ln lr through the best grid point and its neighbours.
#   O5 KL0 = KL at initialization; final tuned KL per opt in the first table.
#   O6 B/B_noise at f = 0.25 of the seed-0 run at the opt's tuned lr: B_noise = tr Σ / ‖ḡ‖² per example (K = 1024
#      gradients of b = 16 fresh examples), B = examples per step = B·m. ± = jackknife se of B_noise, relative.
#   * = optimum at the edge of its grid (unbracketed); ~ = the two per-seed differences disagree in sign.
# LLM targets (not re-measured): S16 0.13, S128 0.015 (nys - polora, equal lr); tuned g16(d-p) -0.0022, g16(p-m) +0.0002,
#   g128(d-p) -0.0002, g128(p-m) +0.0015; x dimuon ~0.5, polora ~0.30, nys ~0.25; Nystrom B/B_noise early 0.02-0.04
#   (B16), ~0.3 (B128).
# Distance D = RMS over 11 components of min(|toy - LLM| / tol, 10): S16, S128 (tol 0.1); the four tuned gaps (tol
#   0.001); x per opt (tol 0.1); ln(B/B_noise / target) for Nystrom at B16 (0.03) and B128 (0.3) (tol ln 2). Missing
#   components are dropped; n = components used."""


if __name__ == "__main__":
    main()

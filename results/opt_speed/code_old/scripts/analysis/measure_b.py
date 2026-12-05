"""Measure b = d ln eps / d ln Phi on constant-S Llama runs (docs/notes/precond_schedule_decoupling.md, "Measured b").

eps_T(T) = -dLbar/d ln T at fixed merged step size S, from the 20000-step PoLoRA runs of
docs/notes/sstar_rank_invariance.md section 9 (results/assumption_tests/long_run/train_r<r>_S<S>.log, eval and
weight-EMA eval every 500 steps). Lbar is the EMA-0.99 eval loss (mean-path stand-in), with the EMA lag
beta/(1-beta) = 99 steps subtracted from T; the raw iterate eval loss is the secondary curve.
Also: S*T collapse check (eps_S = -dLbar/d ln S over the three S at fixed T, vs eps_T), and the decayed recipe B16
horizon pair (1125 vs 9000 steps) via load_runs.

Usage: python scripts/analysis/measure_b.py [--out results/b_measurement/summary.txt]
"""
import argparse
import json
import os

import numpy as np

LOG = "results/assumption_tests/long_run/train_r{r}_S{S}.log"
RUNS = [(16, "0.0255"), (16, "0.036"), (16, "0.051"), (64, "0.036"), (256, "0.0255"), (256, "0.036"), (256, "0.051")]
EMA_BETA = 0.99
LAG = EMA_BETA / (1 - EMA_BETA)
OCTAVES = [(1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000), (10000, 20000)]
PHI_RATIO_SF_WSD50 = 6.7  # precond_schedule_decoupling.md section 2: 1/(2 f_s (1-beta)), f_s=3/4, beta=0.9
# sstar_rank_invariance.md section 7: averaged-weight floor / drained floor and drained F, nu at S=0.036
FLOOR_RESID = {16: (1 - 0.745) * 0.64 * 0.0118, 256: (1 - 0.736) * 0.80 * 0.0168}  # (1-f) * nu * F
SEC7_EPS_S = {16: 0.0084, 256: 0.0107}


def load(r, S):
    ev, em = {}, {}
    for line in open(LOG.format(r=r, S=S)):
        if '"event": "eval"' in line:
            d = json.loads(line)
            ev[d["step"]] = d["eval_loss"]
        elif '"event": "ema_eval"' in line:
            d = json.loads(line)
            if d["beta"] == EMA_BETA:
                em[d["step"]] = d["eval_loss_ema"]
    steps = np.array(sorted(ev))
    assert len(steps) == 40 and steps[-1] == 20000, (r, S, len(steps))
    return steps, np.array([ev[s] for s in steps]), np.array([em[s] for s in steps])


def interp(T, steps, L):
    return np.interp(np.log(T), np.log(steps), L)


def smooth_eps(steps, L, Tq, deg=3, tmin=1000):
    m = steps >= tmin
    c = np.polyfit(np.log(steps[m]), L[m], deg)
    return -np.polyval(np.polyder(c), np.log(Tq))


def octave_eps(steps, L):
    """eps per interval; endpoints averaged over the 3 neighbouring 500-step evals to cut eval-to-eval noise."""
    out = []
    for a, b in OCTAVES:
        la = np.mean([interp(t, steps, L) for t in (a - 500, a, a + 500)]) if a > 1000 else interp(a, steps, L)
        lb = np.mean([interp(t, steps, L) for t in (b - 500, b, min(b + 500, 20000))])
        out.append((la - lb) / np.log(b / a))
    return np.array(out)


def b_fit(eps, Tmid):
    x, y = np.log(Tmid), np.log(eps)
    b = np.polyfit(x, y, 1)[0]
    loo = [np.polyfit(np.delete(x, i), np.delete(y, i), 1)[0] for i in range(len(x))]
    return b, min(loo), max(loo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/b_measurement/summary.txt")
    args = ap.parse_args()
    lines = []
    p = lines.append
    Tmid = np.array([np.sqrt(a * b) for a, b in OCTAVES])
    data = {k: load(*k) for k in RUNS}
    p("b = d ln eps_T / d ln T at fixed S; eps_T = -dLbar/d ln T. Llama-3.2-1B OpenMath, PoLoRA B16, constant S, 20000 steps.")
    p("Lbar = EMA-0.99 eval loss at T_eff = T - 99; 'iter' = raw iterate eval loss. Octave endpoints averaged over 3 evals.")
    p("")
    p("eps_T per interval (EMA | iter), and b_fit = slope of ln eps on ln T_mid, [leave-one-interval-out range]")
    p("run            " + "  ".join(f"{a//1000}k-{b//1000}k" for a, b in OCTAVES) + "   b_fit(EMA) [LOO]        b_fit(iter)")
    bs_ema, bs_it = [], []
    for (r, S), (steps, it, em) in data.items():
        e_ema = octave_eps(steps - LAG, em)
        e_it = octave_eps(steps, it)
        b1, lo1, hi1 = b_fit(e_ema, Tmid)
        b2, _, _ = b_fit(e_it, Tmid)
        bs_ema.append(b1)
        bs_it.append(b2)
        p(f"r{r:<3d} S{S:<7s}  " + "  ".join(f"{x:.4f}|{y:.4f}" for x, y in zip(e_ema, e_it))
          + f"   {b1:+.3f} [{lo1:+.3f},{hi1:+.3f}]   {b2:+.3f}")
    p(f"b (EMA) over the 7 runs: mean {np.mean(bs_ema):+.3f}, range [{min(bs_ema):+.3f}, {max(bs_ema):+.3f}]; "
      f"iterate: mean {np.mean(bs_it):+.3f}, range [{min(bs_it):+.3f}, {max(bs_it):+.3f}]")
    # smooth fit b(T) on the S=0.036 runs
    p("")
    p("Smooth fit (cubic in ln T over T>=1000, EMA): eps_T and local b at T")
    Tq = np.array([1500, 3000, 6000, 12000, 18000])
    for r in (16, 64, 256):
        steps, it, em = data[(r, "0.036")]
        e = smooth_eps(steps - LAG, em, Tq)
        bl = np.gradient(np.log(e), np.log(Tq))
        p(f"r{r:<3d} S0.036  " + "  ".join(f"T{t}: eps {x:.4f} b {y:+.2f}" for t, x, y in zip(Tq, e, bl)))
    # power law with offset: Lbar = Linf + A T^-a  ->  b = -a
    p("")
    p("Offset power law Lbar = Linf + A T^-a (T>=1000, EMA): b = -a")
    from scipy.optimize import curve_fit
    for (r, S), (steps, it, em) in data.items():
        m = steps >= 1000
        T = steps[m] - LAG
        f = lambda t, Linf, A, a: Linf + A * t ** (-a)
        try:
            (Linf, A, a), cov = curve_fit(f, T, em[m], p0=(0.3, 1.0, 0.3), maxfev=20000)
            p(f"r{r:<3d} S{S:<7s}  a = {a:.3f} +- {np.sqrt(cov[2, 2]):.3f}, Linf = {Linf:.3f}")
        except RuntimeError as exc:
            p(f"r{r:<3d} S{S:<7s}  fit failed: {exc}")
    # collapse check
    p("")
    p("S*T collapse: eps_S = -dLbar/d ln S (regression over S = 0.0255/0.036/0.051 at fixed T), raw EMA and")
    p("with the EMA's residual floor (1-f) nu F (sec. 7, S=0.036) added back; eps_T from the smooth fit at S=0.036.")
    p("Phi ~ S*T requires eps_S = eps_T; a = eps_S/eps_T is the S-elasticity of the effective distance.")
    for r in (16, 256):
        for T in (1000, 2000, 4000, 8000, 16000, 20000):
            Ls = [interp(T - LAG, data[(r, S)][0] - LAG, data[(r, S)][2]) for S in ("0.0255", "0.036", "0.051")]
            eS = -np.polyfit(np.log([0.0255, 0.036, 0.051]), Ls, 1)[0]
            eSc = eS + FLOOR_RESID[r]
            st, _, em = data[(r, "0.036")]
            eT = smooth_eps(st - LAG, em, np.array([T]))[0]
            extra = f"   (sec.7 parabola identity: {SEC7_EPS_S[r]})" if T == 2000 else ""
            p(f"r{r:<3d} T{T:<6d} eps_S {eS:.4f}  floor-corrected {eSc:.4f}  eps_T {eT:.4f}  a = {eSc / eT:.2f}{extra}")
    # decayed recipe B16 horizon pair
    p("")
    p("Decayed recipe B16 horizon pair (lowrank/Nystrom, r256, onesided): best final loss per horizon over lr")
    from lora_playground.loader import load_runs
    for sched in ("wsd50", "lin0"):
        best = {}
        for T, tag in ((1125, "_ms1125"), (9000, "")):
            grp = (f"mfro_lowrank_{sched}_onesided{tag}_k256_llama32_openmath_r256_b16",
                   f"mfro_lowrank_{sched}_onesided{tag}_lo_k256_llama32_openmath_r256_b16")
            rs = load_runs(where={"log_group": lambda g, grp=grp: g in grp}, warn_cross_commit=False)
            fin = sorted((e[-1]["eval_loss"], c["lr"]) for c, ev in rs
                         for e in [[x for x in ev if x.get("event") == "eval" and x["step"] == T]] if e)
            best[T] = fin[0]
            p(f"  {sched} T={T}: " + ", ".join(f"lr {lr}: {L:.4f}" for L, lr in sorted(fin, key=lambda z: z[1])))
        eps = (best[1125][0] - best[9000][0]) / np.log(9000 / 1125)
        p(f"  {sched}: eps over 1125->9000 = {eps:.4f} (one interval: gives eps, not b)")
    p("")
    b_c = np.mean(bs_ema)
    p(f"Implied SF/WSD50 gap ratio (6.7)^b: b={b_c:+.3f} -> {PHI_RATIO_SF_WSD50 ** b_c:.3f}; "
      f"b range [{min(bs_ema):+.3f},{max(bs_ema):+.3f}] -> [{PHI_RATIO_SF_WSD50 ** min(bs_ema):.3f}, "
      f"{PHI_RATIO_SF_WSD50 ** max(bs_ema):.3f}]; P1 b=-2.06 -> {PHI_RATIO_SF_WSD50 ** -2.06:.3f}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    open(args.out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

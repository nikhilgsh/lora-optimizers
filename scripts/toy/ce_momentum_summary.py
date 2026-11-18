"""Summary of the CE-toy momentum test (scripts/toy/ce_momentum.py cells in results/lora_teacher_ce/momentum_cells/).

Per (opt, β1, B): seed-mean final KL per lr; lr* = argmin of the seed mean (bracketed = a better-than-edge point on
both sides); η* = vertex of a parabola in ln lr through lr* and its two neighbours.
Δ(0.5−0.9) = L*(β1=0.5) − L*(β1=0.9), each at its own lr*; paired per seed (same init and data stream), SE = sd of
the per-seed differences / √n.  rel = Δ / (L0 − L*(0.9)) with L0 the init KL, the toy analogue of the LLM's
Δ / (L0 − L*).
Probes (cells *_probe.json at the tuned lr): mean over probe steps with t ≥ T/4 (and per window) of d1, sig_X, sig_M.

    python scripts/toy/ce_momentum_summary.py
"""
import collections
import glob
import json
import math
import os

R = os.path.join(os.path.dirname(__file__), "..", "..", "results", "lora_teacher_ce")
CELLS = os.path.join(R, "momentum_cells")
INIT_KL = None   # filled from the probe-free init evaluation if present in a cell's curve


def load():
    runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(CELLS, "*.json")))]
    return [r for r in runs if "probes" not in r], [r for r in runs if "probes" in r]


def tune(runs):
    by = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in runs:
        by[(r["opt"], r["beta1"], r["B"])][r["lr"]][r["seed"]] = r["final"] if r["final"] is not None else math.inf
    out = {}
    for key, d in by.items():
        lrs = sorted(d)
        mean = {lr: sum(d[lr].values()) / len(d[lr]) for lr in lrs}
        i = min(range(len(lrs)), key=lambda j: mean[lrs[j]])
        eta = lrs[i]
        if 0 < i < len(lrs) - 1 and all(math.isfinite(mean[lrs[j]]) for j in (i - 1, i, i + 1)):
            x = [math.log(lrs[j]) for j in (i - 1, i, i + 1)]
            y = [mean[lrs[j]] for j in (i - 1, i, i + 1)]
            den = (x[0] - x[1]) * (x[0] - x[2]) * (x[1] - x[2])
            A = (x[2] * (y[1] - y[0]) + x[1] * (y[0] - y[2]) + x[0] * (y[2] - y[1])) / den
            Bq = (x[2] ** 2 * (y[0] - y[1]) + x[1] ** 2 * (y[2] - y[0]) + x[0] ** 2 * (y[1] - y[2])) / den
            if A > 0:
                eta = math.exp(-Bq / (2 * A))
        out[key] = dict(lr=lrs[i], best=mean[lrs[i]], eta_star=eta, bracketed=0 < i < len(lrs) - 1,
                        n_seeds=len(d[lrs[i]]), per_seed=d[lrs[i]], grid={lr: (round(mean[lr], 5), len(d[lr]))
                                                                         for lr in lrs})
    return out


def sd(v):
    m = sum(v) / len(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else float("nan")


def main():
    runs, probes = load()
    init_kl = None
    tt = tune(runs)
    lines, js = [], dict(tuned={}, delta={}, probes={})
    lines.append("# tuned final KL (seed mean) per (opt, beta1, B); * = lr* at grid edge")
    for key in sorted(tt):
        t = tt[key]
        js["tuned"]["%s_b%s_B%d" % key] = t | {"per_seed": {str(k): v for k, v in t["per_seed"].items()},
                                                "grid": {str(k): v for k, v in t["grid"].items()}}
        grid = "  ".join(f"{lr:g}:{m:.4f}(n{n})" for lr, (m, n) in t["grid"].items())
        lines.append(f"{key[0]:10s} b1={key[1]:.1f} B={key[2]:4d}  best {t['best']:.4f} @ {t['lr']:g}"
                     f"{'' if t['bracketed'] else '*'}  eta*~{t['eta_star']:.3g}  seed sd {sd(list(t['per_seed'].values())):.4f}  | {grid}")
    lines.append("")
    lines.append("# Delta(0.5-0.9) = L*(b1=0.5) - L*(b1=0.9), each arm at its own lr*; paired over seeds")
    for opt, B in sorted({(k[0], k[2]) for k in tt}):
        if (opt, 0.5, B) not in tt or (opt, 0.9, B) not in tt:
            continue
        a, b = tt[(opt, 0.5, B)], tt[(opt, 0.9, B)]
        common = sorted(set(a["per_seed"]) & set(b["per_seed"]))
        diffs = [a["per_seed"][s] - b["per_seed"][s] for s in common]
        d = a["best"] - b["best"]
        se = sd(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else float("nan")
        js["delta"][f"{opt}_B{B}"] = dict(delta=d, paired_mean=sum(diffs) / len(diffs), paired_se=se,
                                          paired_sd=sd(diffs), n=len(diffs), per_seed=diffs,
                                          lr_ratio=a["eta_star"] / b["eta_star"], lr05=a["lr"], lr09=b["lr"],
                                          bracketed=a["bracketed"] and b["bracketed"],
                                          rel_to_L09=d / b["best"])
        lines.append(f"{opt:10s} B={B:4d}  Delta {d:+.4f}  paired {sum(diffs) / len(diffs):+.4f} +- {se:.4f} (SE, n={len(diffs)}, "
                     f"sd {sd(diffs):.4f})  Delta/L*(0.9) {100 * d / b['best']:+.2f}%  eta*(0.5)/eta*(0.9) "
                     f"{a['eta_star'] / b['eta_star']:.2f}  lr* {a['lr']:g} vs {b['lr']:g}"
                     f"{'' if a['bracketed'] and b['bracketed'] else '  [UNBRACKETED]'}")
    if probes:
        lines.append("")
        lines.append("# probes at the tuned lr: mean over probe steps t >= T/4 (d1 = -<gbar, Delta>/|Delta|; "
                     "sig_X = cos^2(polar input, conditioned gbar); sig_M = cos^2(momentum, gbar)); final = probed run")
        pb = collections.defaultdict(list)
        for r in probes:
            pb[(r["opt"], r["B"], r["beta1"])].append(r)
        agg = {}
        for key in sorted(pb):
            rows = [p for r in pb[key] for p in r["probes"] if p["step"] >= r["T"] / 4]
            m = {k: sum(p[k] for p in rows) / len(rows) for k in ("d1", "sig_X", "sig_M", "cos", "cos_mb", "dnorm")}
            win = collections.defaultdict(list)
            for r in pb[key]:
                for p in r["probes"]:
                    win[round(p["step"] / r["T"] * 8) / 8].append(p)
            m["windows"] = {str(f): {k: sum(p[k] for p in ps) / len(ps) for k in ("d1", "sig_X", "sig_M")}
                            for f, ps in sorted(win.items())}
            m.update(lr=pb[key][0]["lr"], seeds=[r["seed"] for r in pb[key]],
                     final=[r["final"] for r in pb[key]], n_probes=len(rows))
            agg[key] = m
            js["probes"]["%s_B%d_b%s" % key] = m
            lines.append(f"{key[0]:10s} B={key[1]:4d} b1={key[2]:.1f} lr={m['lr']:g}  d1 {m['d1']:.5f}  sig_X "
                         f"{m['sig_X']:.4f}  sig_M {m['sig_M']:.4f}  cos {m['cos']:.4f}  seeds {m['seeds']}")
        lines.append("")
        lines.append("# probe ratios 0.5 / 0.9 (H1: d1 ratio lower for nys/polora/dimuon_p2 than for dimuon)")
        for opt, B in sorted({(k[0], k[1]) for k in agg}):
            if (opt, B, 0.5) in agg and (opt, B, 0.9) in agg:
                a, b = agg[(opt, B, 0.5)], agg[(opt, B, 0.9)]
                r_ = {k: a[k] / b[k] for k in ("d1", "sig_X", "sig_M")}
                js["probes"][f"ratio_{opt}_B{B}"] = r_
                lines.append(f"{opt:10s} B={B:4d}  d1 {r_['d1']:.3f}  sig_X {r_['sig_X']:.3f}  sig_M {r_['sig_M']:.3f}")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(R, "momentum_summary.txt"), "w").write(txt + "\n")
    json.dump(js, open(os.path.join(R, "momentum_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

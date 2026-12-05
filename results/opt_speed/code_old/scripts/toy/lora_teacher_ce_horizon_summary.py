"""Horizon summary for the CE LoRA toy: tuned final loss per (opt, B, N), tuned gaps per (B, N), lr exponents per N,
and the equal-lr nys - polora gap survival ratio gap(1.0)/gap(0.25) at the tuned lrs.

Each runs file is one source; N is read from the rows' knobs, so a file may hold several N. A label prefix
`label=path` names the source (e.g. the hardware), default = the file stem.

    python scripts/toy/lora_teacher_ce_horizon_summary.py l40s=results/lora_teacher_ce/cal_a1.jsonl \
        bw=results/lora_teacher_ce/horizon_N64000.jsonl bw=results/lora_teacher_ce/horizon_N128000.jsonl ...
"""
import collections
import json
import math
import os
import sys

import numpy as np

from lora_teacher_summary import parabola_opt

OPTS = ("dimuon", "polora", "nys", "nys_fr")
GAPS = (("nys", "polora"), ("nys", "dimuon"), ("polora", "dimuon"), ("nys_fr", "polora"), ("nys_fr", "nys"))


def load(specs):
    R = collections.defaultdict(lambda: collections.defaultdict(dict))   # (src, N, opt, B) -> lr -> seed -> row
    for spec in specs:
        src, path = spec.split("=", 1) if "=" in spec else (os.path.splitext(os.path.basename(spec))[0], spec)
        fr = os.path.basename(path).startswith("horizon_fr_")   # nys with refresh = refresh_frac x B128 T
        for line in open(path):
            d = json.loads(line)
            if fr and d["opt"] == "nys":
                d["opt"] = "nys_fr"
            if d["opt"] in OPTS:
                R[(src, d["knobs"]["N"], d["opt"], d["B"])][d["lr"]][d["seed"]] = d
    return R


def tune(cell, seeds=(0, 1, 2)):
    """Best lr by seed-mean final over lrs with all seeds finite (a diverged seed makes the lr ineligible)."""
    m = {lr: np.mean([s[k]["final"] for k in seeds]) for lr, s in cell.items()
         if all(k in s and s[k]["final"] is not None for k in seeds)}
    lrs = sorted(m)
    ys = [m[l] for l in lrs]
    i = int(np.argmin(ys))
    eta, interior = parabola_opt([math.log(l) for l in lrs], ys)
    return dict(lr=lrs[i], loss=ys[i], eta=eta, interior=interior, grid=m)


def at(row, frac):
    st = int(round(row["T"] * frac))
    return dict(map(tuple, row["curve"]))[st]


def main():
    R = load(sys.argv[1:])
    keys = sorted({(src, N) for src, N, _, _ in R}, key=lambda k: (k[1], k[0]))
    best = {}
    print("# tuned final excess loss (seed mean, 3 seeds) per (opt, B, N); * = optimum at grid edge (unbracketed)")
    for src, N in keys:
        for B in (16, 128):
            for o in OPTS:
                c = R.get((src, N, o, B))
                if not c:
                    continue
                t = best[(src, N, o, B)] = tune(c)
                grid = "  ".join(f"{l:g}:{v:.4f}" for l, v in sorted(t["grid"].items()))
                print(f"{src:5s} N={N:6d} B={B:3d} {o:6s} best {t['loss']:.4f} @ {t['lr']:g}{'' if t['interior'] else '*'}"
                      f"  eta*~{t['eta']:.3g}  | {grid}")
    print("\n# tuned gaps (loss_a - loss_b at each arm's own tuned lr); ± = sd over seeds of the per-seed difference")
    for B in (16, 128):
        for src, N in keys:
            parts = []
            for a, b in GAPS:
                if (src, N, a, B) in best and (src, N, b, B) in best:
                    ta, tb = best[(src, N, a, B)], best[(src, N, b, B)]
                    ca, cb = R[(src, N, a, B)][ta["lr"]], R[(src, N, b, B)][tb["lr"]]
                    d = np.array([ca[s]["final"] - cb[s]["final"] for s in (0, 1, 2)])
                    flag = "" if ta["interior"] and tb["interior"] else "(unbracketed)"
                    parts.append(f"{a}-{b} {d.mean():+.4f}±{d.std(ddof=1):.4f}{flag}")
            print(f"B={B:3d} {src:5s} N={N:6d}  " + "  ".join(parts))
    print("\n# lr exponent between B=16 and B=128 per N: ln(eta*_128/eta*_16)/ln 8 (parabola vertex)")
    for src, N in keys:
        parts = []
        for o in OPTS:
            if (src, N, o, 16) in best and (src, N, o, 128) in best:
                b16, b128 = best[(src, N, o, 16)], best[(src, N, o, 128)]
                flag = "" if b16["interior"] and b128["interior"] else "(unbr)"
                parts.append(f"{o} {math.log(b128['eta'] / b16['eta']) / math.log(8):.2f}{flag}")
        print(f"{src:5s} N={N:6d}  " + "  ".join(parts))
    print("\n# equal-lr X - polora along training at each tuned lr (X's and polora's), seed mean ± sd;"
          " ratio = gap(1.0)/gap(0.25)")
    for X in ("nys", "nys_fr"):
      for B in (16, 128):
        for src, N in keys:
            if (src, N, X, B) not in best or (src, N, "polora", B) not in best:
                continue
            for lr in sorted({best[(src, N, X, B)]["lr"], best[(src, N, "polora", B)]["lr"]}):
                cn, cp = R[(src, N, X, B)].get(lr, {}), R[(src, N, "polora", B)].get(lr, {})
                S = sorted(set(cn) & set(cp))
                if not S or any(cn[s]["final"] is None or cp[s]["final"] is None for s in S):
                    continue
                g = {f: np.array([at(cn[s], f) - at(cp[s], f) for s in S]) for f in (0.25, 0.5, 1.0)}
                cells = "  ".join(f"{f}:{v.mean():+.4f}±{v.std(ddof=1):.4f}" for f, v in g.items())
                print(f"{X}-polora B={B:3d} {src:5s} N={N:6d} lr={lr:g} n={len(S)}  {cells}  "
                      f"ratio={g[1.0].mean() / g[0.25].mean():.2f}")


if __name__ == "__main__":
    main()

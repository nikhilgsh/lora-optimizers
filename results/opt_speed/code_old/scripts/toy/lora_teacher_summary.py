"""Summarize lora_teacher.py runs: tuned loss/lr per (opt, B), lr exponents, arm gaps, and lr-proportional leads.

    python scripts/toy/lora_teacher_summary.py results/lora_teacher/<runs>.jsonl
"""
import collections
import json
import math
import sys


def parabola_opt(xs, ys):
    """Vertex of the parabola through the best grid point and its two neighbours (x = ln lr)."""
    i = min(range(len(ys)), key=lambda k: ys[k])
    if i == 0 or i == len(ys) - 1:
        return math.exp(xs[i]), False
    (x1, x2, x3), (y1, y2, y3) = xs[i - 1:i + 2], ys[i - 1:i + 2]
    num = (x2 - x1) ** 2 * (y2 - y3) - (x2 - x3) ** 2 * (y2 - y1)
    den = (x2 - x1) * (y2 - y3) - (x2 - x3) * (y2 - y1)
    return math.exp(x2 - 0.5 * num / den) if den != 0 else math.exp(x2), True


def main():
    rows = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["opt"], r["B"], r["lr"])].append(r)
    cells = collections.defaultdict(dict)
    for (o, B, lr), rs in by.items():
        fin = [r["final"] for r in rs if r["final"] is not None]
        if len(fin) == len(rs):
            cells[(o, B)][lr] = (sum(fin) / len(fin), len(fin), rs)
    print("# tuned final excess loss (seed mean) per (opt, B); * = optimum at grid edge")
    best = {}
    for (o, B) in sorted(cells):
        g = cells[(o, B)]
        lrs = sorted(g)
        ys = [g[l][0] for l in lrs]
        eta, br = parabola_opt([math.log(l) for l in lrs], ys)
        i = min(range(len(ys)), key=lambda k: ys[k])
        best[(o, B)] = (ys[i], lrs[i], eta, br)
        grid = "  ".join(f"{l:g}:{g[l][0]:.4f}(n{g[l][1]})" for l in lrs)
        print(f"{o:7s} B={B:4d}  best {ys[i]:.4f} @ {lrs[i]:g}{'' if br else '*'}  eta*~{eta:.3g}  | {grid}")
    print("\n# lr exponent between B=16 and B=128: ln(eta*_128/eta*_16)/ln 8")
    for o in sorted({o for o, _ in best}):
        if (o, 16) in best and (o, 128) in best:
            e16, e128 = best[(o, 16)][2], best[(o, 128)][2]
            flag = "" if best[(o, 16)][3] and best[(o, 128)][3] else " (unbracketed)"
            print(f"{o:7s} {math.log(e128 / e16) / math.log(8):.2f}{flag}")
    print("\n# tuned gaps (loss_arm - loss_ref)")
    for B in (16, 128):
        def L(o):
            return best.get((o, B), (float("nan"),))[0]
        print(f"B={B}: dimuon-muon {L('dimuon') - L('muon'):+.4f}  nys-dimuon {L('nys') - L('dimuon'):+.4f}  "
              f"nys-polora {L('nys') - L('polora'):+.4f}  polora-dimuon {L('polora') - L('dimuon'):+.4f}")
    print("\n# matched-lr lead nys - polora along training (seed mean); intercept = 2*lead(0.75) - lead(0.5)")
    for B in (16, 128):
        for lr in sorted(set(cells.get(("nys", B), {})) & set(cells.get(("polora", B), {}))):
            cn = cells[("nys", B)][lr][2]
            cp = cells[("polora", B)][lr][2]
            steps = [t for t, _ in cn[0]["curve"]]

            def mean_at(rs, k):
                return sum(r["curve"][k][1] for r in rs) / len(rs)
            leads = [mean_at(cn, k) - mean_at(cp, k) for k in range(len(steps))]
            T = cn[0]["T"]
            k50 = min(range(len(steps)), key=lambda k: abs(steps[k] - 0.5 * T))
            k75 = min(range(len(steps)), key=lambda k: abs(steps[k] - 0.75 * T))
            inter = 2 * leads[k75] - leads[k50]
            print(f"B={B} lr={lr:g}: " + " ".join(f"{s / T:.2f}:{l:+.4f}" for s, l in zip(steps, leads)) +
                  f"  | intercept {inter:+.4f} final {leads[-1]:+.4f}")


if __name__ == "__main__":
    main()

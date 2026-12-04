"""Gate (U2) and decomposition (U3) tables from the per-side JSON rows of estimator_fa.py.

U2: arm score = mean over sides of the per-dimension divergence. The trained order (final eval loss, B128 WSD50,
lr-tuned) is dense_0.1125 < dense_0.45 < pow½_0.45 < polon < dense_1.8; polon = polon_stored (the trained arm's own
metric), polon_rule as a variant. Kendall τ between the score order and the trained order over the 5 arms
(10 pairs); a divergence PASSES at a step if τ = 1 (no flipped pair). Per-side τ is reported as median [min, max].
U3: per side, gap = D(polon_rule) − D(FA minimiser); Shapley share of each of the 4 binary components
(theta, tail, sel, scale) over the 16 combos, normalised by the gap; median [q25, q75] over sides.
usage: python summarize.py <rows_dir> [<rows_dir> ...]
"""
import glob
import itertools
import json
import math
import os
import sys

import numpy as np

ORDER = ["dense_0.1125", "dense_0.45", "pow½_0.45", "polon_stored", "dense_1.8"]
LOSS = [0.34310, 0.34362, 0.34502, 0.34578, 0.34684]
DIVS = ["s", "KLf", "KLr", "J", "Q"]
COMP = ["theta", "tail", "sel", "scale"]


def kendall(a, b):
    n, c = len(a), 0
    for i, j in itertools.combinations(range(n), 2):
        c += np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
    return c / (n * (n - 1) / 2)


def flips(score, arms):
    out = []
    for i, j in itertools.combinations(range(len(arms)), 2):     # i better than j in training
        if not score[i] < score[j]:
            out.append(f"{arms[i]}≥{arms[j]}")
    return out


def gate(rows, polon="polon_stored"):
    arms = [a if a != "polon_stored" else polon for a in ORDER]
    res = {}
    for D in DIVS:
        if not all(D in r["arms"][a] for r in rows for a in arms):
            continue
        m = [float(np.mean([r["arms"][a][D] for r in rows])) for a in arms]
        per = [kendall([r["arms"][a][D] for a in arms], LOSS) for r in rows]
        res[D] = {"mean": m, "tau": kendall(m, LOSS), "flips": flips(m, arms),
                  "tau_side_med": float(np.median(per)), "tau_side_min": float(min(per)),
                  "tau_side_max": float(max(per))}
    return res


def shapley(combos, D):
    def v(S):
        key = ",".join(f"{c}={'fa' if c in S else 'polon'}" for c in COMP)
        return combos[key][D]
    full = v(set(COMP))
    base = v(set())
    gap = base - full
    sh = {}
    n = len(COMP)
    for c in COMP:
        others = [o for o in COMP if o != c]
        tot = 0.0
        for r in range(n):
            for S in itertools.combinations(others, r):
                w = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
                tot += w * (v(set(S)) - v(set(S) | {c}))
        sh[c] = tot
    one_in = {c: base - v({c}) for c in COMP}               # swap only c into polon
    one_out = {c: v(set(COMP) - {c}) - full for c in COMP}  # swap only c back out of the minimiser
    return gap, base, full, sh, one_in, one_out


def quad_summary(d_, rows):
    """quad_theta.py rows: gate for Quad / QuadM / QuadM2 and the θ-argmin (c = θ/τ̄_1) of each criterion."""
    print(f"\n## {d_}: {len(rows)} sides (quad_theta)")
    print("| D | " + " | ".join(ORDER) + " | τ (mean) | flipped pairs | per-side τ median [min, max] |")
    print("|---|" + "---|" * (len(ORDER) + 3))
    for D in ("Quad", "QuadM", "QuadM2"):
        m = [float(np.mean([r["arms"][a][D] for r in rows])) for a in ORDER]
        per = [kendall([r["arms"][a][D] for a in ORDER], LOSS) for r in rows]
        print(f"| {D} | " + " | ".join(f"{v:.4g}" for v in m) + f" | {kendall(m, LOSS):.2f} | "
              + (", ".join(flips(m, ORDER)) or "none") + f" | {np.median(per):.2f} [{min(per):.2f}, {max(per):.2f}] |")
    print("\n| criterion | argmin c = θ/τ̄_1, median [q25, q75] | sides at grid edge |\n|---|---|---|")
    for c in rows[0]["argmin"]:
        v = [r["argmin"][c]["c"] for r in rows]
        print(f"| {c} | {np.median(v):.3g} [{np.quantile(v, .25):.3g}, {np.quantile(v, .75):.3g}] | "
              f"{sum(r['argmin'][c]['edge'] for r in rows)}/{len(rows)} |")


def main():
    for d_ in sys.argv[1:]:
        rows = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d_, "model.*.json")))]
        if "argmin" in rows[0]:
            quad_summary(d_, rows)
            continue
        print(f"\n## {d_}: {len(rows)} sides, c_ref {rows[0]['c_ref']}")
        for pol in ("polon_stored", "polon_rule"):
            g = gate(rows, pol)
            print(f"\n### U2 gate, polon arm = {pol}")
            print("| D | " + " | ".join(a if a != 'polon_stored' else pol for a in ORDER) + " | τ (mean) | flipped pairs | per-side τ median [min, max] |")
            print("|---|" + "---|" * (len(ORDER) + 3))
            for D, x in g.items():
                print(f"| {D} | " + " | ".join(f"{v:.4g}" for v in x["mean"]) + f" | {x['tau']:.2f} | "
                      + (", ".join(x["flips"]) or "none") + f" | {x['tau_side_med']:.2f} [{x['tau_side_min']:.2f}, {x['tau_side_max']:.2f}] |")
        if rows[0].get("u3", {}).get("combos"):
            for D in [D for D in DIVS if D in rows[0]["u3"]["combos"][next(iter(rows[0]["u3"]["combos"]))]]:
                shares = {c: [] for c in COMP}
                gaps, inter = [], []
                for r in rows:
                    gap, base, full, sh, one_in, one_out = shapley(r["u3"]["combos"], D)
                    gaps.append(gap)
                    for c in COMP:
                        shares[c].append(sh[c] / gap if gap != 0 else float("nan"))
                print(f"\n### U3 Shapley shares of polon_rule − FA-minimiser gap under {D} (median [q25, q75] over sides)")
                print(f"gap median {np.median(gaps):.4g} [{np.quantile(gaps, .25):.4g}, {np.quantile(gaps, .75):.4g}]; sides with gap > 0: {sum(g > 0 for g in gaps)}/{len(gaps)}")
                print("| component | " + " | ".join(COMP) + " |\n|---|" + "---|" * len(COMP))
                print("| share | " + " | ".join(f"{np.nanmedian(shares[c]):.2f} [{np.nanquantile(shares[c], .25):.2f}, {np.nanquantile(shares[c], .75):.2f}]" for c in COMP) + " |")
            print("\n### FA fixed-point checks: iters, in-sample KL(A‖C) FA vs polon_rule, one-EM-step KL, Ψ residual, kept")
            for th in ("0", "star"):
                f = [r["u3"][f"fa_{th}"] for r in rows]
                print(f"θ={th}: iters med {np.median([x['iters'] for x in f]):.0f} max {max(x['iters'] for x in f)}; "
                      f"KL_FA med {np.median([x['kl'] for x in f]):.4g} vs polon_rule {np.median([x['kl_polon_rule_in'] for x in f]):.4g}; "
                      f"max (KL_after_EM − KL_FA) {max(x['kl_after_em'] - x['kl'] for x in f):.2e}; "
                      f"max res_psi {max(x['res_psi'] for x in f):.1e}; kept med {np.median([x['n_kept'] for x in f]):.0f}")


if __name__ == "__main__":
    main()

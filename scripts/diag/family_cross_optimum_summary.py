"""Tables from results/family_cross_optimum/<side>*.json (scripts/diag/family_cross_optimum.py).

    python scripts/diag/family_cross_optimum_summary.py results/family_cross_optimum
"""
import glob
import json
import os
import sys

SIDES = ["3.up_proj.B", "3.gate_proj.B", "3.down_proj.A", "3.q_proj.A", "3.q_proj.B", "3.v_proj.B"]


def f(v, w=5):
    return "-".rjust(w) if v is None else f"{v:.3f}".rjust(w)


def main():
    root = sys.argv[1]
    rows, trans = {}, {}
    for s in SIDES:
        for p in sorted(glob.glob(os.path.join(root, s + "*.json"))):
            r = json.load(open(p))
            for row in r["rows"]:
                rows[(s, row["step"])] = row
            trans.setdefault(s, []).extend(r["transfer"])
    keys = sorted(rows, key=lambda x: (SIDES.index(x[0]), x[1]))
    honest = lambda r: min(("opt_a", r["opt_a"]["score"]), ("opt_b", r["opt_b"]["score"]), ("cv_a", r["cv_a"]["score"]),
                           ("cv_c", r["cv_c"]["score"]), ("cv_ac", r["cv_ac"]["score"]), ("opt_c", r["opt_c"]), key=lambda x: x[1])
    print("### Item 1: J× on streams 4, 5 (undamped target)")
    print("side          step |  diag | polon p3    p4 | top-256 lvl1   own  best-lvl |  MM6   fp | dense4 (floor 1e-4) | opt_c (fit, path best) | cv_ac | best fitted member | biased (own fit) | heavy steps in the last 100")
    for s, t in keys:
        r = rows[(s, t)]
        h = honest(r)
        print(f"{s:13s} {t:4d} | {f(r['diag'])} | {f(r['polon3'])} {f(r['polon4'])} | {f(r['top1'], 12)} {f(r['topz'])} {f(r['top_best'], 9)} | "
              f"{f(r['mm'])} {f(r['fp'])} | {f(r['dense4'])} ({f(r['dense4_floor1e-4'])}) | {f(r['opt_c'])} ({f(r['opt_c_fit'])}, {f(r['opt_c_path_best'])}) | "
              f"{f(r['cv_ac']['score'])} | {h[0]:6s} {f(h[1])} | {f(r['biased']['score'])} ({f(r['biased']['fit'])}) | {[x[0] for x in r['heavy']]}")
    print("\n### Item 2: decomposition (score; fit objective in brackets) and distance of polon to the family's best fitted member")
    print("side          step | top-256 own | (a) rank part  | (b) diag+weights | (c) all, converged | cv_a (n*) | cv_c (n*) | cv_ac (n*) | split16 | polon p4 - best | top-256 own - best")
    for s, t in keys:
        r = rows[(s, t)]
        h = honest(r)[1]
        print(f"{s:13s} {t:4d} | {f(r['topz'], 11)} | {f(r['opt_a']['score'])} [{f(r['opt_a']['fit'], 6)}] | {f(r['opt_b']['score'])} [{f(r['opt_b']['fit'], 6)}]   | "
              f"{f(r['opt_c'])} [{f(r['opt_c_fit'], 6)}]     | {f(r['cv_a']['score'])} ({r['cv_a']['nstar']:2d}) | {f(r['cv_c']['score'])} ({r['cv_c']['nstar']:2d}) | "
              f"{f(r['cv_ac']['score'])} ({r['cv_ac']['nstar']:2d})  | {f(r['opt_split16']['score'])} | {r['polon4'] - h:+.3f}          | {r['topz'] - h:+.3f}")
    for tag, nm in (("structure", "opt_c (converged unbiased fit)"), ("structure_cv_ac", "cv_ac (cross-validated stop)")):
        print(f"\n### Structure of {nm} vs exact top-256 at polon's diagonal, own level")
        print("side          step | diag ratio gm  logstd  q01   q50   q99 | R²: power of D (slope)  FA uniq (slope)   MM      fp   leverage | overlap own top-k  polon top-k | "
              "captured share by own eigen-index band 0-64 64-128 128-256 256-512 512-1024 bottom-k | top-k at its diag (score) | K/ρ median by third | w in-sample  w cross")
        for s, t in keys:
            st = rows[(s, t)][tag]
            cb = st["captured_by_band"]
            kr = [v[1] for v in st["K_over_rho_q"].values()]
            print(f"{s:13s} {t:4d} | {st['diag_ratio_gm']:8.3f} {st['diag_ratio_logstd']:7.3f} {st['diag_ratio_q'][0]:5.2f} {st['diag_ratio_q'][2]:5.2f} {st['diag_ratio_q'][4]:5.2f} | "
                  f"{st['rule_power_of_D']['r2']:5.2f} ({st['rule_power_of_D']['slope']:+.2f})   {st['rule_fa_uniqueness']['r2']:5.2f} ({st['rule_fa_uniqueness']['slope']:+.2f})  "
                  f"{st['rule_mm']['r2']:5.2f}  {st['rule_fp']['r2']:5.2f}  {st['rule_leverage']['r2']:5.2f} | {st['overlap_own_topk']:.3f}  {st['overlap_polon_topk']:.3f} | "
                  + " ".join(f"{v:.2f}" for v in cb.values()) + f" {st['captured_bottom_k']:.3f} | {f(st['topk_at_opt_diag'])} | "
                  + " ".join(f"{v:.2f}" for v in kr) + f" | {st['w_in_sample']:.3f} {st['w_cross_fit_topk']:.3f}"
                  + f" | log K vs log ρ slope {st['K_vs_rho_loglog']['slope']:.2f} R² {st['K_vs_rho_loglog']['r2']:.2f}"
                  + f" | overlap with top-k of streams 4,5 at its diagonal: its subspace {st['overlap_heldout_topk']:.3f}, pooled top-k {st['overlap_heldout_topk_of_pooled_topk']:.3f}")
    print("\n### Item 3: relative stationarity residuals with the cross-form residual (fit pair a|b / scoring pair 4|5)")
    print("    level = tr(PR)/tr(PC̄); weights = |diag(UᵀRU)|/|diag(UᵀC̄U)|; diagonal = |a-b|/|a|, a = diag(YC̄), b = diag(sym(Y C1 Y C2)); basis = |PRU(K⁻¹-w)|/|C̄U(K⁻¹-w)|")
    print("side          step member | level fit / score | weights fit / score | diagonal fit / score | basis fit / score")
    for s, t in keys:
        for nm, c in rows[(s, t)]["conditions"].items():
            print(f"{s:13s} {t:4d} {nm:6s} | {c['fit']['level']:+.3f} / {c['score']['level']:+.3f}   | {c['fit']['weights']:.3f} / {c['score']['weights']:.3f}     | "
                  f"{c['fit']['diagonal']:.3f} / {c['score']['diagonal']:.3f}      | {c['fit']['basis']:.3f} / {c['score']['basis']:.3f}")
    print("\n### Item 4: fitted at step 200, scored later (frozen matrix; J× on streams 4, 5 of the later step)")
    print("side          score | polon p3  p4 | top-256 own |  fp   | opt_b | cv_a | cv_ac | opt_c | biased | heavy steps in the last 100")
    for s in SIDES:
        tr = {(x["score"], x["name"]): x for x in trans.get(s, []) if x["fit"] == 200}
        for sc in sorted({k_[0] for k_ in tr}):
            g = lambda n: f(tr[(sc, n)]["frozen"]) if (sc, n) in tr else "    -"
            print(f"{s:13s} {sc:5d} | {g('polon3')} {g('polon4')} | {g('topz'):>11s} | {g('fp')} | {g('opt_b')} | {g('cv_a')} | {g('cv_ac')} | {g('opt_c')} | {g('biased')} | "
                  f"{[x[0] for x in tr[(sc, 'topz')]['heavy']]}")


if __name__ == "__main__":
    main()

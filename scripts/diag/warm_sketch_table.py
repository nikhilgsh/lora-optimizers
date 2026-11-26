"""Tables for docs/notes/warm_sketch.md from results/warm_sketch/*.json and results/oracle_window/geomT_step8000_L*.json.
    python scripts/diag/warm_sketch_table.py > results/warm_sketch/tables.md"""
import glob
import json
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../results")


def f3(x):
    return f"{x:.3f}"


def main():
    geo = {}
    for L in (3, 11):
        for r in json.load(open(f"{R}/oracle_window/geomT_step8000_L{L}.json"))["rows"]:
            geo[f"{r['layer']}.{r['module']}.{r['side']}"] = r
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{R}/warm_sketch/L*.json"))]
    print("| side | d | n_full/d | one-shot | noisy KL-k | noisy top-k | warm sim | warm theory | pop top-k | pop KL-k "
          "| polon (merged truth) | polon geomT | oracle_q |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for o in rows:
        p, s, g = o["prod"], o["scores"], geo[o["side"]]
        print(f"| {o['side']} | {o['d']} | {o['n_full'] / o['d']:.2f} | {f3(p['oneshot'])} | {f3(p['noisy_kl'])} | "
              f"{f3(p['noisy_top'])} | {f3(p['err'])} | {f3(o['theory']['err_mc'])} | {f3(s['pop_top'])} | "
              f"{f3(s['pop_kl'])} | {f3(s['polon_real'])} | {f3(g['polon'])} | {f3(g['oracle_q'])} |")
    print()
    print("| side | n_eff / step at n = 25/50/100/200 | real EMA top / KL (model noisy top / KL) | ov(pop top-k): sim / polon "
          "(p1 vs p2) | ov(polon, KL-k) | refresh-to-refresh ov: sim / theory / polon | commutator: sim / theory | "
          "c median, frac c > 0.5 |")
    print("|---|---|---|---|---|---|---|---|")
    for o in rows:
        p, s, ov, t, ne = o["prod"], o["scores"], o["overlaps"], o["theory"], o["neff"]
        per = "/".join(f"{ne[f'mean{n}'] / n:.0f}" for n in (25, 50, 100, 200))
        print(f"| {o['side']} | {per} | {f3(s['realema_top'])} / {f3(s['realema_kl'])} ({f3(p['noisy_top'])} / "
              f"{f3(p['noisy_kl'])}) | {f3(p['ov_top'])} / {f3(ov['polon_vs_merged_top'])} ({f3(ov['p1_vs_p2_top'])}) | "
              f"{f3(ov['polon_vs_merged_kl'])} | {f3(p['ov_prev'])} / {f3(t['ov_prev_pred'])} / "
              f"{f3(ov.get('polon_refresh_to_refresh', float('nan')))} | {f3(p['gw'])} / {f3(t['gw_warm'])} | "
              f"{t['c_median']:.2f}, {t['frac_pairs_c_above_0p5']:.2f} |")
    print()
    print("Warm sim error per refresh from a random start (production setting):")
    print()
    for o in rows:
        print(f"- {o['side']}: " + " ".join(f3(x["err"]) for x in o["prod"]["traj"][:8]))
    print()
    print("| side | prod (k 256, p 16, KL, 200 steps) | p = 0 | p = 64 | p = 256 | top select | every 100 | every 400 "
          "| k = 128 (pop) | k = 384 (pop) | k = 512 (pop) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for o in rows:
        lv = {}
        for r in o["levers"]:
            key = {"p": f"p={r['p']}", "select": "top", "cadence": f"n{r['n_upd']}", "k": f"k={r['k']}"}[r["lever"]]
            lv[key] = r

        def cell(kk, pop=False):
            if kk not in lv:
                return "—"
            return f3(lv[kk]["err"]) + (f" ({f3(lv[kk]['pop_top'])})" if pop else "")
        print(f"| {o['side']} | {f3(o['prod']['err'])} | {cell('p=0')} | {cell('p=64')} | {cell('p=256')} | "
              f"{cell('top')} | {cell('n50')} | {cell('n200')} | {cell('k=128', 1)} | {cell('k=384', 1)} | "
              f"{cell('k=512', 1)} |")


if __name__ == "__main__":
    main()

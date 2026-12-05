"""Tables from results/consistent_alt/<side>.json (scripts/diag/consistent_alt.py).

    python scripts/diag/consistent_alt_summary.py results/consistent_alt
"""
import glob
import json
import os
import sys


def main():
    for p in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
        r = json.load(open(p))
        rows = {x["step"]: x for x in r["rows"]}
        steps = sorted(rows)
        print(f"\n### {r['side']} (d = {r['d']}): J× on streams 4, 5 after the refresh at each step; 'gap' = share of polon -> joint optimum closed")
        print(f"{'scheme':40s} | " + " | ".join(f"{t:>5d}  gap" for t in steps) + " | worst vs polon | directions step (t, moved share) and diagonal τ at 200")
        ref = lambda t, key: rows[t]["ref"].get(key)
        names = ["polon", "polon+level"] + r["schemes"]
        for nm in names:
            cells, worst = [], -1.0
            for t in steps:
                j, pol, opt = rows[t]["J"].get(nm), rows[t]["J"]["polon"], ref(t, "opt_c")
                if j is None:
                    cells.append("    -     ")
                    continue
                worst = max(worst, j - pol)
                gap = "" if opt is None else f"{(pol - j) / (pol - opt):+.2f}"
                cells.append(f"{j:.3f} {gap:>5s}")
            lg = rows[steps[0]]["log"].get(nm, {})
            dd = lg.get("dir", [{}])[0]
            extra = "" if not lg else f"t {dd.get('t')}, moved {dd.get('move', 0) or 0:.3f}; τ {[x['tau'] for x in lg.get('diag', [])][:1]}; wl {[x['sel'] for x in lg.get('wl', [])][:2]}"
            print(f"{nm:40s} | " + " | ".join(cells) + f" | {worst:+.3f}         | {extra}")
        print(f"{'joint optimum (family_cross_optimum)':40s} | " + " | ".join("    -     " if ref(t, "opt_c") is None else f"{ref(t, 'opt_c'):.3f}  1.00" for t in steps))
        print(f"{'top-256 at D* (level by the fit pair)':40s} | " + " | ".join("    -     " if ref(t, "topk_at_Dstar") is None else f"{ref(t, 'topk_at_Dstar'):.3f}      " for t in steps))
        print(f"{'exact top-256 at polon D, own level':40s} | " + " | ".join("    -     " if ref(t, "topz") is None else f"{ref(t, 'topz'):.3f}      " for t in steps))
        print("updates / disjoint consecutive pairs per interval: " + ", ".join(f"{rows[t]['n_updates']} / {rows[t]['n_pairs']}" for t in steps))


if __name__ == "__main__":
    main()

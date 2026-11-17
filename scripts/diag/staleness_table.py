"""Tabulate refresh_samples.py stale{s} / fresh{s} rows of several recordings against
staleness in SAMPLES (s x batch).

    python scripts/diag/staleness_table.py results/kron_headroom/staleness_b16.json \
        results/kron_headroom/staleness_b128.json
"""
import json
import sys


def main():
    runs = []
    for p in sys.argv[1:]:
        d = json.load(open(p))
        rows = d["rows"]
        B = d["args"].get("batch") or rows[0].get("batch")
        stales = sorted(int(k[5:-7]) for k in rows[0] if k.startswith("stale") and k.endswith("_closed")
                        and k[5:-7].isdigit())
        fresh = sorted(int(k[5:-7]) for k in rows[0] if k.startswith("fresh") and k.endswith("_closed"))
        runs.append((p, B, rows, stales, fresh))
    for kind in ("stale", "fresh"):
        print(f"\n## closed = 1 - KL/KL_diag of {kind}{{s}} vs the current EMA; header = s steps (s x B samples)")
        for p, B, rows, stales, fresh in runs:
            ss = stales if kind == "stale" else fresh
            print(f"\nB={B}  ({p})")
            print("module side " + " ".join(f"{s:>4d}({s * B:>6d})" for s in ss))
            for r in rows:
                print(f"{r['module']:>6s} {r['side']:>4s} " + " ".join(f"{r[f'{kind}{s}_closed']:>12.3f}" for s in ss))
            if kind == "stale":
                print("miss " + " ".join(f"{rows[0][f'miss{s}']:>12.3f}" for s in ss) + "   (pre-recording EMA weight left out)")


if __name__ == "__main__":
    main()

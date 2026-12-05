"""Table of scripts/diag/metric_vs_truth.py results: per JSON, medians over (layer, module,
side) of split-half closed, closed(USED), closed(diag-only), closed(identity), and the
preconditioned-momentum cosines; steps also in sequences seen (step * batch_rows).
usage: metric_vs_truth_table.py a.json [b.json ...]   (or a glob)"""
import glob
import json
import statistics as st
import sys


def med(rows, k):
    v = [r[k] for r in rows if k in r]
    return st.median(v) if v else float("nan")


def main():
    files = sorted({f for a in sys.argv[1:] for f in glob.glob(a)})
    cols = ["split_closed", "closed_used", "closed_diag", "closed_identity", "cos_used", "cos_diag"]
    print(f"{'file':44s} {'step':>5s} {'seqs':>7s} {'N':>4s} {'nref':>4s} " + " ".join(f"{c:>15s}" for c in cols))
    for f in files:
        d = json.load(open(f))
        rows = d["rows"]
        b = rows[0]["batch_rows"]
        nref = st.median([r["nref"] for r in rows])
        print(f"{f.split('/')[-1][:44]:44s} {d['step']:5d} {d['step'] * b:7d} {d['N']:4d} {nref:4.0f} "
              + " ".join(f"{med(rows, c):15.4f}" for c in cols))
        extra = sorted({k for r in rows for k in r if "@" in k})
        for k in extra:
            print(f"{'':44s}   {k}: {med(rows, k):.4f}")
        if "rot" in rows[0]:
            angs = list(rows[0]["rot"])
            vals = {a: st.median([r["rot"][a] for r in rows]) for a in angs}
            mono = sum(all(r["rot"][x] > r["rot"][y] for x, y in zip(angs, angs[1:])) for r in rows)
            print(f"{'':44s}   rot (deg: median closed) " + ", ".join(f"{a}: {v:.3f}" for a, v in vals.items())
                  + f"   strictly monotone in {mono}/{len(rows)}")


if __name__ == "__main__":
    main()

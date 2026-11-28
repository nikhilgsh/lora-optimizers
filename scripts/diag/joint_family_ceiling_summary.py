"""Tables from results/joint_family_ceiling/<side>.json (scripts/diag/joint_family_ceiling.py).

    python scripts/diag/joint_family_ceiling_summary.py results/joint_family_ceiling
"""
import glob
import json
import os
import sys


def f(v):
    return "   - " if v is None else f"{v:.3f}".lstrip("0").rjust(5)


def main():
    root = sys.argv[1]
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(root, "*.json")))
            if not os.path.basename(p).startswith(("smoke_", "polish_"))]
    runs.sort(key=lambda r: (-r["d"], r["side"]))
    for d in sorted({r["d"] for r in runs}, reverse=True):
        print(f"\n### d = {d}: in-sample J_T (k = 256 unless marked)")
        print("side            step | diag* | pol-1  pol-z |  MM6  | joint  start  spread | MM512 jnt512 | MM1024 jnt1024")
        for r in (x for x in runs if x["d"] == d):
            for row in r["rows"]:
                k = row["k"]
                a = k["256"]
                hi = "".join(f" | {f(k[q].get('mm'))}  {f(k[q]['joint'])} " if q in k else "" for q in ("512", "1024"))
                print(f"{r['side']:15s} {row['step']:4d} | {f(row['J_diag_opt'])} | {f(a['polon1'])}  {f(a['polonz'])} | {f(a['mm'])} |"
                      f" {f(a['joint'])}  {a['joint_start']:5s}  {f(a['start_spread'])} {hi}")
        print(f"\n### d = {d}: fitted at step 200, scored later (frozen matrix; k = 256; 'dense' = the step-200 dense reference)")
        print("side            score | diag* | pol-1  pol-z |  MM6  | joint | jnt512 jnt1024 | dense")
        for r in (x for x in runs if x["d"] == d):
            tr = {(t["score"], t["k"], t["name"]): t["frozen"] for t in r["transfer"] if t["fit"] == 200}
            for s in sorted({t["score"] for t in r["transfer"] if t["fit"] == 200}):
                g = lambda k, n: f(tr.get((s, k, n)))
                print(f"{r['side']:15s} {s:5d} | {g(0, 'diag_opt')} | {g(256, 'polon1')}  {g(256, 'polonz')} | {g(256, 'mm')} |"
                      f" {g(256, 'joint')} | {g(512, 'joint')}  {g(1024, 'joint')}  | {g(d, 'dense')}")
        print(f"\n### d = {d}: structure of the joint optimum (k = 256) vs polon exact top-k (best level)")
        print("side            step | gain vs MM | diag ratio: gm  logstd  (MM: gm  logstd)  corr(joint, MM) | overlap polon  MM | "
              "top-k@joint diag | own top-k overlap")
        for r in (x for x in runs if x["d"] == d):
            for row in r["rows"]:
                a = row["k"]["256"]
                import math
                print(f"{r['side']:15s} {row['step']:4d} |   {a['mm'] - a['joint']:+.4f}  |   {math.exp(a['diag_ratio_logmean']):6.3f}  "
                      f"{a['diag_ratio_logstd']:.3f}   ({math.exp(a['mm_ratio_logmean']):6.3f}  {a['mm_ratio_logstd']:.3f})   "
                      f"{a['joint_mm_corr']:.3f} |  {a['overlap_polon']:.3f}  {a['overlap_mm']:.3f} |  {f(a['topk_at_joint_diag'])} | "
                      f"{a['overlap_own_topk']:.3f}")


if __name__ == "__main__":
    main()

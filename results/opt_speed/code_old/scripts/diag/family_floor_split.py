"""Split of "derived algorithm - feasible floor" from results/family_floor (directions from pooled streams 0-3) and
results/family_floor/p3 (directions from pooled streams 0-2, the data the dmm_dirs algorithm has).

Which matrix each column's directions come from:
  polon        polon's streamed sketch of streams 0-2 (its U, K at the last refresh), polon's diagonal D0
  d1_nm        results/dmm_dirs: one-direction diagonal, directions re-fitted from the dense 0-2 running average by a warm
               Nyström pass (as that script does), level / shrink family
  keep         polon's actual sketch state U (kept in whitened coordinates) under the one-direction diagonal, weights refit
  alg'         EXACT top-256 of the dense 0-2 average at the one-direction diagonal, weights refit
  F1'          EXACT top-256 of the dense 0-2 average at the member's own (free) diagonal
  F1           the same from the dense 0-3 average;  F0: directions free
D, K, w of alg', F1', F1 are fitted on streams {0,1}|{2,3} (hindsight statistics); everything is scored on streams 4, 5.

    python scripts/diag/family_floor_split.py results/family_floor
"""
import glob
import json
import os
import sys

SIDES = ["3.up_proj.B", "3.gate_proj.B", "3.down_proj.A", "3.q_proj.A", "3.q_proj.B", "3.v_proj.B"]


def load(root):
    rows = {}
    for p in glob.glob(os.path.join(root, "*.json")):
        r = json.load(open(p))
        for row in r["rows"]:
            rows[(r["side"], row["step"])] = row
    return rows


def main():
    r4, r3 = load(sys.argv[1]), load(os.path.join(sys.argv[1], "p3"))
    keys = sorted(set(r4) & set(r3), key=lambda x: (SIDES.index(x[0]), x[1]))
    f = lambda v: "   - " if v is None else f"{v:.3f}"
    print("side          step | polon polon+lvl | d1_nm  keep  alg' |  F1'    F1    F0  | sketch vs exact: d1_nm-alg'  keep-alg' | one direction vs free D: alg'-F1' | 3 vs 4 streams: F1'-F1 | directions: F1-F0")
    for s, t in keys:
        a, b = r4[(s, t)], r3[(s, t)]
        dj = b["dirs"]
        ks = b.get("polon_sketch_state", {})
        d1 = dj["d1_nm"]
        print(f"{s:13s} {t:4d} | {f(dj['polon3'])}  {f(dj['polon_level'])}   | {f(d1)} {f(ks.get('at_Dalg_fit_weights'))} {f(b['alg_member'])} | {f(b['F1'])} {f(a['F1'])} {f(a['F0'])} |"
              f"          {('%+.3f' % (d1 - b['alg_member'])) if d1 is not None else '  -   '}      {('%+.3f' % (ks['at_Dalg_fit_weights'] - b['alg_exact_solved_weights'])) if ks and 'alg_exact_solved_weights' in b else '  -   '}  |"
              f"            {b['alg_member'] - b['F1']:+.3f}          |        {b['F1'] - a['F1']:+.3f}        |   {a['F1'] - a['F0']:+.3f}")
    print("\n### Directions under the one-direction diagonal (dense 0-2 average): overlap with the exact top-256 / score with refit weights")
    print("side          step | polon's sketch state (overlap at D0, at D_alg; score own K, refit) | Nyström from [polon's U, p probes], passes 1 2 3:  p=16 | p=64 | p=256 | exact")
    for s, t in keys:
        b = r3[(s, t)]
        ks = b.get("polon_sketch_state", {})
        sk = {(x["p"], x["passes"]): x for x in b.get("sketch", [])}
        cell = lambda p: " ".join(f"{sk[(p, q)]['overlap_exact']:.2f}/{sk[(p, q)]['score_fit_weights']:.3f}" if (p, q) in sk else "    -     " for q in (1, 2, 3))
        print(f"{s:13s} {t:4d} | {ks.get('overlap_exact_at_D0', float('nan')):.2f} {ks.get('overlap_exact_at_Dalg', float('nan')):.2f}; {f(ks.get('at_Dalg_own_K'))} {f(ks.get('at_Dalg_fit_weights'))} | "
              f"{cell(16)} | {cell(64)} | {cell(256)} | {f(b.get('alg_exact_solved_weights'))} (cv weights {f(b['alg_member'])})")


if __name__ == "__main__":
    main()

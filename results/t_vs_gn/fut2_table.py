"""Summary of fut2.py: per side group, median cand/Φ ratio of the cross-checkpoint ρ for each checkpoint pair, of the
within-checkpoint (contaminated) ρ, and of the displacement gain; sign counts.  usage: python fut2_table.py <fut2 json>"""
import json
import statistics as S
import sys

R = json.load(open(sys.argv[1]))
groups = {"q_proj A (16)": [r for r in R if r["name"].endswith("q_proj") and r["side"] == "A"],
          "q_proj B (16)": [r for r in R if r["name"].endswith("q_proj") and r["side"] == "B"],
          "v_proj B (2)": [r for r in R if r["name"].endswith("v_proj")],
          "down_proj A (2)": [r for r in R if r["name"].endswith("down_proj")],
          "up_proj B (2)": [r for r in R if r["name"].endswith("up_proj")]}
k0 = R[0]["rules"]["phi"]
print("| group | quantity | median cand/Φ | sides cand>Φ | median Φ | median cand | median I |")
print("|---|---|---|---|---|---|---|")
for g, sel in groups.items():
    for kind, keys in (("within", list(k0["within"])), ("cross", list(k0["cross"])), ("disp_gain", list(k0["disp_gain"]))):
        for k in keys:
            v = lambda rule: [r["rules"][rule][kind][k] for r in sel]
            rat = [c / p for c, p in zip(v("cand"), v("phi"))]
            print(f"| {g} | {kind} {k} | {S.median(rat):.3f} | {sum(x > 1 for x in rat)}/{len(sel)} | "
                  f"{S.median(v('phi')):.4f} | {S.median(v('cand')):.4f} | {S.median(v('I')):.4f} |")

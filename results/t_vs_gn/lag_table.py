"""Φ vs cand from lag_an_{phi,cand}.json: per group and in total, the drift energy at w̄ (Frobenius, split-half),
its share in the rule's own tracked span, and the lag energy Σ (ḡ·u_i)²/(2 h_i) over all / the top-curvature tracked
modes.  usage: python lag_table.py <lag_an_phi.json> <lag_an_cand.json>"""
import json
import statistics as S
import sys

P = {(r["name"], r["side"]): r for r in json.load(open(sys.argv[1]))}
C = {(r["name"], r["side"]): r for r in json.load(open(sys.argv[2]))}
keys = sorted(set(P) & set(C))
groups = {"q_proj A (16)": lambda k: k[0].endswith("q_proj") and k[1] == "A",
          "q_proj B (16)": lambda k: k[0].endswith("q_proj") and k[1] == "B",
          "v_proj B (2)": lambda k: k[0].endswith("v_proj"), "down_proj A (2)": lambda k: k[0].endswith("down_proj"),
          "up_proj B (2)": lambda k: k[0].endswith("up_proj"), "all 38": lambda k: True}
cols = ["E_total", "E_span", "E_lag", "E_lag_top50", "E_lag_top10", "E_lag_top5"]
print("| group | " + " | ".join(f"{c} Φ / cand" for c in cols) + " | median span share Φ / cand |")
print("|---" * (len(cols) + 2) + "|")
for g, f in groups.items():
    sel = [k for k in keys if f(k)]
    cells = [f"{sum(P[k][c] for k in sel):.3e} / {sum(C[k][c] for k in sel):.3e}" for c in cols]
    cells.append(f"{S.median(P[k]['span_share'] for k in sel):.3f} / {S.median(C[k]['span_share'] for k in sel):.3f}")
    print(f"| {g} | " + " | ".join(cells) + " |")

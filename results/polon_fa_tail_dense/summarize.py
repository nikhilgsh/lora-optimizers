"""Table of dense_alt.py outputs: per d, arm, alternation: m (median, min over members), floored fraction f (median,
max), the P1 bound slack min_i (r_i − Ψ_o,i Σ_K U_ij²)/θ (min), and at each member's worst coordinate the full
diag(S − I), the kept g and the dropped part (medians over members).

usage: python summarize.py d512.json d2048.json d8192.json"""
import json
import statistics as st
import sys

print("| d | arm | alt | m med | m min | f med | f max | bound slack min | worst: diag(S−I) | g kept | dropped | max g/S_ii | min dropped |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for p in sys.argv[1:]:
    z = json.load(open(p))
    for arm, rows in z["arms"].items():
        for t, r in enumerate(rows):
            print(f"| {z['d']} | {arm} | {t + 1} | {st.median(r['m']):+.3f} | {min(r['m']):+.3f} | "
                  f"{st.median(r['f']):.4f} | {max(r['f']):.4f} | {min(r['bound_min']):+.2f} | "
                  f"{st.median(r['worst_diag_S_minus_1']):+.3f} | {st.median(r['worst_g_kept']):+.3f} | "
                  f"{st.median(r['worst_dropped']):+.3f} | {max(r.get('max_g_over_Sii', [float('nan')])):.3f} | "
                  f"{min(r.get('min_dropped', [float('nan')])):+.3f} |")

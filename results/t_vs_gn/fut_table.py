"""Summary of fut.py output: per side group, median over sides of ρ_cand/ρ_Φ (all, span, comp) at each drift time, and
of the displacement cosines; counts of sides with cand > Φ.  usage: python fut_table.py <fut json>"""
import json
import statistics as S
import sys

R = json.load(open(sys.argv[1]))
ts = list(R[0]["rules"]["phi"].keys())
groups = {"q_proj A (16 layers)": [r for r in R if r["name"].endswith("q_proj") and r["side"] == "A"],
          "q_proj B (16 layers)": [r for r in R if r["name"].endswith("q_proj") and r["side"] == "B"],
          "v_proj B (L3, L11)": [r for r in R if r["name"].endswith("v_proj")],
          "down_proj A (L3, L11)": [r for r in R if r["name"].endswith("down_proj")],
          "up_proj B (L3, L11)": [r for r in R if r["name"].endswith("up_proj")]}
print("| group | drift t | median ρ_cand/ρ_Φ all | span | comp | sides cand>Φ | median cos Φ / cand |")
print("|---|---|---|---|---|---|---|")
for g, sel in groups.items():
    for t in ts:
        rat = lambda k: S.median(r["rules"]["cand"][t][k] / r["rules"]["phi"][t][k] for r in sel)
        n_c = sum(r["rules"]["cand"][t]["rho_all"] > r["rules"]["phi"][t]["rho_all"] for r in sel)
        cs = ("—" if "cos_disp_vs_t0step" not in sel[0]["rules"]["phi"][t] else
              f"{S.median(r['rules']['phi'][t]['cos_disp_vs_t0step'] for r in sel):.3f} / "
              f"{S.median(r['rules']['cand'][t]['cos_disp_vs_t0step'] for r in sel):.3f}")
        print(f"| {g} | {t} | {rat('rho_all'):.3f} | {rat('rho_span'):.3f} | {rat('rho_comp'):.3f} | {n_c}/{len(sel)} | {cs} |")

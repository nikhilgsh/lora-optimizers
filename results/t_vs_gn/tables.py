"""Markdown tables from analyze.py's json. usage: python tables.py <analysis json>"""
import json
import sys

R = json.load(open(sys.argv[1]))


def lab(r):
    n = r["name"].split("layers.")[1].replace("self_attn.", "").replace("mlp.", "")
    return f"L{n} {r['side']} (d={r['d']})"


def tab(title, cols, fn):
    print(f"\n{title}\n")
    print("| side | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for r in R:
        print(f"| {lab(r)} | " + " | ".join(fn(r)) + " |")


E, Fe, Ff = "emp_vs_fish", "floor_emp_h0_vs_h1", "floor_fish_h0_vs_h1"
f3 = lambda x: f"{x:.3f}"
C = "centred_emp_vs_fish"
tab("Table 1. Trace ratio (centred: T_emp minus its mean-gradient part, the noise covariance)",
    ["tr T_emp / tr T_fish", "floor emp h0/h1", "floor fish h0/h1", "mean-gradient share of tr T_emp",
     "tr T_emp,centred / tr T_fish"],
    lambda r: [f3(r[E]["tr_ratio"]), f3(r[Fe]["tr_ratio"]), f3(r[Ff]["tr_ratio"]), f3(r["mean_share_emp"]),
               f3(r[C]["tr_ratio"])])
tab("Table 2. Principal-angle cosines between top-k eigenspaces (mean c², min c)",
    ["emp-fish k16", "centred-fish k16", "floor emp k16", "floor fish k16", "emp-fish k256", "centred-fish k256", "floor emp k256", "floor fish k256", "random k256 (k/d)"],
    lambda r: [f"{r[E]['cos2_mean_k16']:.3f}, {r[E]['cos_min_k16']:.2f}",
               f"{r[C]['cos2_mean_k16']:.3f}, {r[C]['cos_min_k16']:.2f}",
               f"{r[Fe]['cos2_mean_k16']:.3f}, {r[Fe]['cos_min_k16']:.2f}",
               f"{r[Ff]['cos2_mean_k16']:.3f}, {r[Ff]['cos_min_k16']:.2f}",
               f"{r[E]['cos2_mean_k256']:.3f}, {r[E]['cos_min_k256']:.2f}",
               f"{r[C]['cos2_mean_k256']:.3f}, {r[C]['cos_min_k256']:.2f}",
               f"{r[Fe]['cos2_mean_k256']:.3f}, {r[Fe]['cos_min_k256']:.2f}",
               f"{r[Ff]['cos2_mean_k256']:.3f}, {r[Ff]['cos_min_k256']:.2f}",
               f"{256 / r['d']:.3f}"])
tab("Table 3. Top-50 eigenvalue ratio λ_i(T_emp)/λ_i(T_fish) (median [min, max]) and Rayleigh ratio "
    "ρ_i = u_iᵀT_emp u_i / λ_i(T_fish) on T_fish's top-256 eigenvectors (median [q10, q90])",
    ["λ ratio emp/fish", "λ ratio centred/fish", "floor emp h0/h1", "ρ emp/fish", "ρ centred/fish", "ρ floor emp h0/h1"],
    lambda r: [f"{r[E]['top50_ratio_median']:.3f} [{r[E]['top50_ratio_min']:.2f}, {r[E]['top50_ratio_max']:.2f}]",
               f"{r[C]['top50_ratio_median']:.3f} [{r[C]['top50_ratio_min']:.2f}, {r[C]['top50_ratio_max']:.2f}]",
               f"{r[Fe]['top50_ratio_median']:.3f} [{r[Fe]['top50_ratio_min']:.2f}, {r[Fe]['top50_ratio_max']:.2f}]",
               f"{r[E]['rayleigh_median']:.3f} [{r[E]['rayleigh_q10']:.2f}, {r[E]['rayleigh_q90']:.2f}]",
               f"{r[C]['rayleigh_median']:.3f} [{r[C]['rayleigh_q10']:.2f}, {r[C]['rayleigh_q90']:.2f}]",
               f"{r[Fe]['rayleigh_median']:.3f} [{r[Fe]['rayleigh_q10']:.2f}, {r[Fe]['rayleigh_q90']:.2f}]"])
tab("Table 4. Non-isotropy V = Var(a)/E[a²] of one matrix whitened by the other (0 = proportional)",
    ["T_emp in T_fish", "T_emp,centred in T_fish", "T_fish in T_emp", "floor emp h0 in h1", "floor fish h0 in h1", "emp h0 in fish h1"],
    lambda r: [f3(r[E]["V_emp_in_fish"]), f3(r[C]["V_emp_in_fish"]), f3(r[E]["V_fish_in_emp"]), f3(r[Fe]["V_emp_in_fish"]),
               f3(r[Ff]["V_emp_in_fish"]), f3(r["cross_emp_h0_vs_fish_h1"]["V_emp_in_fish"])])
if all("flat" in r for r in R):
    def f5(r):
        F = r["flat"]
        o = []
        for t in ("emp", "fish", "emp_centred", "emp_h0", "emp_h1"):
            p, c = F["phi"][t]["F"], F["cand"][t]["F"]
            o.append(f"{p:.4f} / {c:.4f} ({'Φ' if p < c else 'cand'})")
        return o
    tab("Table 5. Flatness F = Var(a)/E[a²] of Y^1/2 T Y^1/2, Y_Φ / Y_cand (flatter rule in parentheses)",
        ["T_emp", "T_fish", "T_emp centred", "T_emp h0", "T_emp h1"], f5)

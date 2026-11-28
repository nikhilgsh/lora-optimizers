"""Tables from results/family_floor/<side>_<step>.json (scripts/diag/family_floor.py).

    python scripts/diag/family_floor_summary.py results/family_floor
"""
import glob
import json
import os
import sys

SIDES = ["3.up_proj.B", "3.gate_proj.B", "3.down_proj.A", "3.q_proj.A", "3.q_proj.B", "3.v_proj.B"]


def f(v):
    return "   - " if v is None else f"{v:.3f}"


def main():
    rows = {}
    for p in glob.glob(os.path.join(sys.argv[1], "*.json")):
        r = json.load(open(p))
        for row in r["rows"]:
            rows[(r["side"], row["step"])] = row
    keys = sorted(rows, key=lambda x: (SIDES.index(x[0]), x[1]))
    print("### J× on streams 4, 5 (undamped target). alg = derived algorithm (dmm_dirs d1_nm: polon's sketch on streams 0-2, level + one diagonal direction);")
    print("    alg* = the same one-direction diagonal with F1's kind of directions (exact top-256 of pooled streams 0-3 at that D, weights refit)")
    print("side          step | polon(0-2) polon(0-3) | polon+level |  alg   alg* |   F1 (start, round; spread) |   F0  | alg-F1  alg*-F1 | F1-F0 | top-256 own level at polon D")
    for s, t in keys:
        r = rows[(s, t)]
        dj = r["dirs"]
        d1 = "   -  " if dj["d1_nm"] is None else f"{dj['d1_nm'] - r['F1']:+.3f}"
        print(f"{s:13s} {t:4d} |   {f(dj['polon3'])}      {f(r['polon4'])}  |    {f(dj['polon_level'])}    | {f(dj['d1_nm'])} {f(r['alg_member'])} | {f(r['F1'])} ({r['F1_start']:6s} r{r['F1_round']}; "
              f"{r['F1_start_spread']:.3f})   | {f(r['F0'])} | {d1}  {r['alg_member'] - r['F1']:+.3f}  | {r['F1'] - r['F0']:+.3f} | {f(r['topz'])}")
    print("\n### F1 per start: score (validation) by round")
    for s, t in keys:
        r = rows[(s, t)]
        print(f"{s:13s} {t:4d} | " + " | ".join(f"{nm}: " + " ".join(f"{x['score']:.3f}({x['val']:.3f})" for x in st["traj"]) for nm, st in r["starts"].items()))
    print("\n### F1's diagonal against the one-direction diagonal D_alg = D0 exp(θ log h): log-std, and R² of log(D_F1 / D_alg) on each linear direction")
    print("side          step |   θ   | log-std: F1/polon  alg/polon  F1/alg | R² on log h   loading   raw diag   all three | F1/polon: R² on log h (slope)  R² on all three | "
          "overlap of F1's basis with polon's top-256 / with F0's subspace")
    for s, t in keys:
        r = rows[(s, t)]
        g = r["diag"]
        th = r["dirs"]["theta_nm"]
        print(f"{s:13s} {t:4d} | {('%+.2f' % th) if th is not None else '  -  '} |          {g['logstd_F1_vs_polon']:.3f}      {g['logstd_alg_vs_polon']:.3f}   {g['logstd_F1_vs_alg']:.3f} |"
              f"     {g['r2_logh'][0]:.2f}        {g['r2_loading'][0]:.2f}      {g['r2_rawdiag'][0]:.2f}       {g['r2_all3'][0]:.2f}    |"
              f"        {g['r2_F1_vs_polon_on_logh']:.2f} ({g['F1_vs_polon_slope_logh']:+.2f})             {g['F1_vs_polon_r2_all3']:.2f}       |"
              f"   {g['overlap_F1_basis_with_polon_topk']:.3f} / {g['overlap_F1_basis_with_F0']:.3f}")
    print("\n### Estimability of the per-coordinate fixed-point multiplier v_j = log(b_j / a_j) at the algorithm's member (24 disjoint consecutive pairs)")
    print("side          step | S² = var_j v (leftover after the 3 linear directions) | per-pair noise N (mean, median) | pairs for R² = 1/2: whole v, leftover part | "
          "corr(24-pair estimate, exact): whole, leftover | corr(exact v, log D_F1/D_alg)")
    for s, t in keys:
        n = rows[(s, t)]["noise"]
        print(f"{s:13s} {t:4d} |   {n['S2']:.4f} ({n['S2_leftover']:.4f})   | {n['N_mean']:9.2f} {n['N_median']:9.2f} | {n['pairs_for_R2_half']:9.0f} {n['pairs_for_R2_half_leftover']:9.0f} |"
              f"   {n['corr_est_exact']:+.2f}  {n['corr_est_exact_leftover']:+.2f} |   {n['corr_exact_with_F1_minus_alg']:+.2f}")


if __name__ == "__main__":
    main()

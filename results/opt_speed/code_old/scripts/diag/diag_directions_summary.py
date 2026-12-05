"""Tables from results/diag_directions/<side>.json (scripts/diag/diag_directions.py), with F1' of results/family_floor/p3.

    python scripts/diag/diag_directions_summary.py results/diag_directions results/family_floor/p3
"""
import glob
import json
import os
import sys

SIDES = ["3.up_proj.B", "3.gate_proj.B", "3.down_proj.A", "3.q_proj.A", "3.q_proj.B", "3.v_proj.B"]
SETS = ["h", "h+l", "h+l+raw", "vq", "vq_est", "h+vq", "h+vq_est", "vtot", "pred", "pred_est"]


def main():
    rows, fl = {}, {}
    for p in glob.glob(os.path.join(sys.argv[1], "3.*.json")):
        r = json.load(open(p))
        for row in r["rows"]:
            rows[(r["side"], row["step"])] = row
    if len(sys.argv) > 2:
        for p in glob.glob(os.path.join(sys.argv[2], "*.json")):
            r = json.load(open(p))
            for row in r["rows"]:
                fl[(r["side"], row["step"])] = row
    keys = sorted(rows, key=lambda x: (SIDES.index(x[0]), x[1]))
    f = lambda v: "   - " if v is None else f"{v:.3f}"
    print("### Gradient of the objective with respect to log D at polon's D0 (fit pair), refit inside: slope on log h of the descent direction")
    print("side          step | partial   refit (top block)   total | fitted θ | γ (R²) | R² of total on log h / 3 directions | cos(partial,total) cos(total, vq) | "
          "|refit|/|partial| | scoring pair: partial refit total slope | FD / analytic")
    for s, t in keys:
        r = rows[(s, t)]
        g, gs, i = r["grad"]["fit"], r["grad"]["score"], r["info"]
        print(f"{s:13s} {t:4d} | {g['part']['slope_logh']:+.3f}   {g['refit']['slope_logh']:+.3f} ({g['refit_top_block']['slope_logh']:+.3f})   {g['total']['slope_logh']:+.3f} | "
              f"{r['sets']['h']['theta'][0]:+.2f}   | {i['gamma_q_vs_h']:.2f} ({i['gamma_r2']:.2f}) |     {g['total']['r2_logh']:.2f} / {g['total']['r2_3']:.2f}     |"
              f"   {g['cos_part_total']:+.2f}   {g['cos_total_vq']:+.2f}  |   {g['refit']['norm'] / max(g['part']['norm'], 1e-30):.2f}   |"
              f" {gs['part']['slope_logh']:+.3f} {gs['refit']['slope_logh']:+.3f} {gs['total']['slope_logh']:+.3f} | {r['fd_check']['fd']:+.2f} / {r['fd_check']['analytic']:+.2f}")
    print("\n### Fitted steps (θ by the fit pair, refit inside; score = J× on streams 4, 5). One level rule for every column (cone fit on the fit pair)")
    print("side          step |  D0   | " + " ".join(f"{x:>8s}" for x in SETS) + " |  F1'  | fwd: h   h+l  pred_est | θ of h, h+l (exact) ; h (fwd)")
    for s, t in keys:
        r = rows[(s, t)]
        fw = r.get("fwd", {})
        f1 = fl.get((s, t), {}).get("F1")
        print(f"{s:13s} {t:4d} | {f(r['polon_D0']['score'])} | " + " ".join(f"{f(r['sets'][x]['score']):>8s}" for x in SETS) + f" | {f(f1)} | "
              + " ".join(f(fw[x]["score"]) if x in fw else "   - " for x in ("h", "h+l", "pred_est"))
              + f" | {r['sets']['h']['theta'][0]:+.2f}; " + ",".join(f"{x:+.2f}" for x in r["sets"]["h+l"]["theta"]) + "; "
              + (f"{fw['h']['theta'][0]:+.2f}" if "h" in fw else "-"))
    print("\n### The quadratic multiplier log(b/a) at D0: its log-linear predictor and its cross-step estimate")
    print("side          step | R² of vq on (log h, loading, raw): exact, estimate | coefficients (exact) | corr(estimate, exact): vq, predictor | share of coordinates with a non-positive estimate | updates used")
    for s, t in keys:
        i = rows[(s, t)]["info"]
        print(f"{s:13s} {t:4d} |   {i['vq_pred_r2']:.2f}  {i['vq_est_pred_r2']:.2f} | " + " ".join(f"{x:+.2f}" for x in i["vq_pred_coef"])
              + f" |   {i['corr_vq_est_vq']:+.2f}  {i['corr_pred_est_pred']:+.2f} |  {i['vq_est_nonpositive']:.3f} | {i['n_updates_est']}")


if __name__ == "__main__":
    main()

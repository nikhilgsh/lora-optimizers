"""Tables of results/online_linear/*.json (scripts/diag/online_linear.py): python scripts/diag/online_linear_summary.py"""
import json
import os
import sys

from ml_utils.rootdir import setup_root

ROOT = str(setup_root(__file__))
R = os.path.join(ROOT, "results", "online_linear")
SIDES = ["3.up_proj.B", "3.gate_proj.B", "3.down_proj.A", "3.q_proj.A", "3.q_proj.B", "3.v_proj.B"]
SE2 = {"3.up_proj.B": .005, "3.gate_proj.B": .008, "3.down_proj.A": .007, "3.q_proj.A": .007, "3.q_proj.B": .011, "3.v_proj.B": .030}
ONLINE = ["polon", "polon_kl_level_rq", "batch_top_D0", "batch_top_Dfix", "batch_kl_D0", "batch_kl_Dfix", "adf", "adf_noD", "adf_noU", "adf_Kl",
          "adf_gs", "adf_fD", "adf_newton", "adfd", "adfd_noD", "adfd_noU", "adfd_Kl", "adfd_gs", "F1", "F1_p3", "F0", "polon|hw", "polon|hwd", "adf|hw", "adf|hwd",
          "adfd|hwd"]
FRESH = ["polon", "insample_kl", "fresh_level_polonK", "fresh_a", "fresh_b1", "fresh_b8", "ins_b8"]


def fm(v, key):
    if v is None:
        return "   -  "
    return f"{v[key]:6.3f}" if isinstance(v, dict) else f"{v:6.3f}"


def table(rows_of, names, key, title, ref_cols=()):
    print(f"\n### {title}")
    print(f"{'side':14s} step | " + " ".join(f"{c[:9]:>9s}" for c in list(ref_cols) + names))
    for side in SIDES:
        for row in rows_of(side):
            refs = [fm(row["ref"].get(c), None) if key == "J" else "   -  " for c in ref_cols]
            print(f"{side:14s} {row['step']:4d} | " + " ".join(f"{x:>9s}" for x in refs + [fm(row["m"].get(c), key) for c in names]))


def load(suffix):
    def rows_of(side):
        p = os.path.join(R, f"{side}{suffix}.json")
        return json.load(open(p))["rows"] if os.path.exists(p) else []
    return rows_of


def main():
    on, fr = load(""), load("_fresh")
    table(on, ONLINE, "J", "online replay: J× on streams 4, 5 (lower is better); ref columns from results/dmm_dirs", ("polon", "polon_level", "d1_nm"))
    table(on, ONLINE, "Kt", "online replay: held-out linear criterion at the member's best scale, per coordinate (lower is better)")
    table(on, ONLINE, "c", "online replay: held-out scale tr(X T) / d (1 = calibrated)")
    table(fr, FRESH, "J", "fresh statistics on polon's basis: J×", ("polon", "polon_level", "d1_nm", "d1_nm_dep"))
    table(fr, FRESH, "Kt", "fresh statistics on polon's basis: held-out linear criterion")
    table(fr, FRESH, "c", "fresh statistics on polon's basis: held-out scale tr(X T) / d")
    print("\n### fresh statistics: updates since the refresh, fresh level, K below the level, slope of the fitted diagonal on log h")
    for side in SIDES:
        for row in fr(side):
            fa, b8 = row["info"].get("fresh_a"), row["info"].get("fresh_b8")
            if fa is None:
                continue
            print(f"{side:14s} {row['step']:4d} | n_fresh {row['n_fresh']:3d} | in-sample ℓ {row['info']['insample_kl']['ell']:.3f} fresh ℓ {fa['ell']:.3f} | K<ℓ {fa['n_K_below_ell']:3d} of k | "
                  f"fresh/in-sample K median {fa['fresh_over_insample_K_median']:.3f} | fresh_b8: log D std {b8['logD_std']:.3f} slope on log h {b8['slope_on_logh']:+.2f}")
    print("\n### selection at the refresh's eigenvectors (in-sample eigenvalues against fresh Rayleigh quotients)")
    for side in SIDES:
        for row in fr(side):
            if "selection" in row and row["step"] in (188, 300):
                print(f"{side:14s} {row['step']:4d} | " + "  ".join(f"{k_} {v:.3g}" for k_, v in row["selection"].items()))
    print("\n### the diagonal each criterion picks at the fixed top-k basis of pooled streams 0-3")
    for side in SIDES:
        for row in fr(side):
            dc = row.get("diag_conflict")
            if dc:
                print(f"{side:14s} {row['step']:4d} | slope on log h: D_K {dc['slope_logh']['D_K']:+.2f} D_J {dc['slope_logh']['D_J']:+.2f} | log-std D_K {dc['logstd']['D_K']:.3f} D_J {dc['logstd']['D_J']:.3f} | "
                      f"corr {dc['corr_DK_DJ']:+.2f} | J×: " + " ".join(f"{k_} {v['J']:.3f}" for k_, v in dc["scores"].items()) + " | Kt: " + " ".join(f"{k_} {v['Kt']:+.3f}" for k_, v in dc["scores"].items()))
    print("\n### online rule against polon, J× difference (negative = better) with the paired 2 s.e. of the side")
    for side in SIDES:
        for row in on(side):
            p = row["m"]["polon"]["J"]
            print(f"{side:14s} {row['step']:4d} | 2se {SE2[side]:.3f} | " + "  ".join(f"{nm} {row['m'][nm]['J'] - p:+.3f}" for nm in ("adf", "adf_noD", "adfd", "adfd_noD", "adf_gs") if row["m"].get(nm)))
    n_on = sum(len(on(s)) for s in SIDES)
    n_fr = sum(len(fr(s)) for s in SIDES)
    print(f"\nONLINE_LINEAR_SUMMARY rows online {n_on} of 24, fresh {n_fr} of 78")
    sys.exit(0 if n_on == 24 else 3)


if __name__ == "__main__":
    main()

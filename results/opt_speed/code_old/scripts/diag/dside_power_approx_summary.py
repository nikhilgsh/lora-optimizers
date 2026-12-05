"""Summary tables for scripts/diag/dside_power_approx.py outputs (results/dside_power_approx/s<N>.json).

Usage: python scripts/diag/dside_power_approx_summary.py results/dside_power_approx/s562.json ... > summary.txt
"""
import json
import sys
from collections import defaultdict

import torch

MODS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def q(xs, p):
    return torch.tensor(xs, dtype=torch.float64).quantile(p).item()


def spearman(x, y):
    rx = torch.tensor(x).argsort().argsort().double()
    ry = torch.tensor(y).argsort().argsort().double()
    return torch.corrcoef(torch.stack([rx, ry]))[0, 1].item()


def depth(layer):
    return f"L{4 * (layer // 4)}-{4 * (layer // 4) + 3}"


def main():
    out = {}
    for path in sys.argv[1:]:
        r = json.load(open(path))
        s, P = r["sides"], r["pairs"]
        print(f"\n===== step {r['step']}  ({path})  check (prod vs optimizer step, PolarExpress): {r['check']}")
        print("KL reference per dim, eigenvalues off by (1+eps)^±1 on half the directions:",
              {k: f"{v:.2e}" for k, v in r["kl_ref"].items()})
        print("dense Q̂ vs opt.realized_dside_metric rel diff (int8 U vs orthonormal applied form):",
              [f"{x['side']}{x['d']}:{x['chk_Qh_vs_realized']:.1e}" for x in s if "chk_Qh_vs_realized" in x])
        print("\n-- metric level, per module/side: median [max] over layers")
        print(f"{'mod':10s}{'sd':>3s}{'d':>6s} {'κ_μ':>14s} {'KL(Q½‖N)':>20s} {'KL(Q½‖diag)':>12s} {'ν_U':>7s} "
              f"{'colspr':>7s} {'std ½lnD':>8s}")
        met = {}
        for m in MODS:
            for sd in ("A", "B"):
                xs = [x for x in s if x["module"] == m and x["side"] == sd]
                if not xs:
                    continue
                f = lambda k: [x[k] for x in xs]  # noqa: E731
                row = dict(d=xs[0]["d"], kappa_med=q(f("kappa_mu"), .5), kappa_max=max(f("kappa_mu")),
                           klN_med=q(f("kl_N"), .5), klN_max=max(f("kl_N")), kldiag_med=q(f("kl_diag"), .5),
                           nu_med=q(f("nu_U"), .5), colspread_med=q(f("colspread"), .5),
                           lnD_std_med=q([v / 2 for v in f("lnD_std")], .5) * 2)
                met[f"{m}_{sd}"] = row
                print(f"{m:10s}{sd:>3s}{row['d']:6d} {row['kappa_med']:6.2f} [{row['kappa_max']:5.2f}] "
                      f"{row['klN_med']:9.2e} [{row['klN_max']:8.2e}] {row['kldiag_med']:12.2e} {row['nu_med']:7.3f} "
                      f"{row['colspread_med']:7.3f} {row['lnD_std_med']:8.3f}")
        byd = defaultdict(list)
        for x in s:
            byd[depth(x["layer"])].append(x)
        print("\n-- metric level by depth: median κ_μ, median KL(Q½‖N), median ν_U")
        for k in sorted(byd, key=lambda t: int(t[1:].split("-")[0])):
            xs = byd[k]
            print(f"{k:7s} κ_μ {q([x['kappa_mu'] for x in xs], .5):6.2f}  KL {q([x['kl_N'] for x in xs], .5):8.2e}  "
                  f"ν_U {q([x['nu_U'] for x in xs], .5):.3f}")
        allk = [x["kl_N"] for x in s]
        ratio = [x["kl_N"] / x["kl_diag"] for x in s]
        print(f"all sides: KL(Q½‖N) median {q(allk, .5):.2e} p90 {q(allk, .9):.2e} max {max(allk):.2e};  "
              f"KL(Q½‖N)/KL(Q½‖diag) median {q(ratio, .5):.3f} max {max(ratio):.3f};  "
              f"κ_μ median {q([x['kappa_mu'] for x in s], .5):.2f} max {max(x['kappa_mu'] for x in s):.2f}")

        print("\n-- step level (approx = idealized S½; prod = int8-U operator), per module: merged cos "
              "median / p10 / min; per-factor rel diff median / max")
        st = {}
        for v in ("approx", "prod"):
            for m in MODS + ("all",):
                xs = [p for p in P if m == "all" or p["module"] == m]
                mc = [p[f"{v}_merged_cos"] for p in xs]
                fc = [min(p[f"{v}_cos_A"], p[f"{v}_cos_B"]) for p in xs]
                rel = [max(p[f"{v}_rel_A"], p[f"{v}_rel_B"]) for p in xs]
                row = dict(n=len(xs), merged_med=q(mc, .5), merged_p10=q(mc, .1), merged_min=min(mc),
                           factor_min_cos_med=q(fc, .5), factor_min_cos_p10=q(fc, .1), factor_min_cos_min=min(fc),
                           rel_med=q(rel, .5), rel_p90=q(rel, .9), rel_max=max(rel),
                           frac_merged_ge_099=sum(c >= 0.99 for c in mc) / len(mc),
                           frac_factor_ge_099=sum(c >= 0.99 for c in fc) / len(fc))
                st[f"{v}_{m}"] = row
                if v == "approx" or m == "all":
                    print(f"{v:6s} {m:10s} merged {row['merged_med']:.4f}/{row['merged_p10']:.4f}/{row['merged_min']:.4f}"
                          f"  factor-min cos {row['factor_min_cos_med']:.4f}/{row['factor_min_cos_p10']:.4f}/"
                          f"{row['factor_min_cos_min']:.4f}  rel {row['rel_med']:.3f}/{row['rel_p90']:.3f}/"
                          f"{row['rel_max']:.3f}  ≥0.99: merged {row['frac_merged_ge_099']:.2f}, "
                          f"both factors {row['frac_factor_ge_099']:.2f}")
        byd = defaultdict(list)
        for p in P:
            byd[depth(p["layer"])].append(p)
        print("approx by depth: merged cos median / min")
        for k in sorted(byd, key=lambda t: int(t[1:].split("-")[0])):
            mc = [p["approx_merged_cos"] for p in byd[k]]
            print(f"  {k:7s} {q(mc, .5):.4f} / {min(mc):.4f}")
        worst = sorted(P, key=lambda p: p["approx_merged_cos"])[:6]
        print("worst pairs (approx merged cos; cos_A, cos_B; ν_U A, B; κ_μ A, B):")
        sidx = {(x["pair"], x["side"]): x for x in s}
        for p in worst:
            a, b = sidx[(p["pair"], "A")], sidx[(p["pair"], "B")]
            print(f"  L{p['layer']:2d} {p['module']:9s} {p['approx_merged_cos']:.4f}  {p['approx_cos_A']:.4f}, "
                  f"{p['approx_cos_B']:.4f}  ν {a['nu_U']:.3f}, {b['nu_U']:.3f}  κ {a['kappa_mu']:.2f}, {b['kappa_mu']:.2f}")
        # why: per side, 1 - cos of that factor vs ν_U and κ_μ
        x_nu, x_kap, y = [], [], []
        for p in P:
            for sd in ("A", "B"):
                x_nu.append(sidx[(p["pair"], sd)]["nu_U"])
                x_kap.append(sidx[(p["pair"], sd)]["kappa_mu"])
                y.append(1 - p[f"approx_cos_{sd}"])
        why = dict(spearman_1mcos_vs_nuU=spearman(x_nu, y), spearman_1mcos_vs_kappa=spearman(x_kap, y),
                   spearman_kappa_vs_nuU=spearman(x_nu, x_kap))
        print("Spearman(1 − factor cos, ν_U) = {spearman_1mcos_vs_nuU:.2f};  (1 − cos, κ_μ) = "
              "{spearman_1mcos_vs_kappa:.2f};  (κ_μ, ν_U) = {spearman_kappa_vs_nuU:.2f}".format(**why))
        nul = {}
        for c in ("1e-06", "1e-05", "0.0001", "0.001"):
            for sd in ("A", "B"):
                for v in ("exact", "approx"):
                    xs = [p[f"null_{sd}_{v}_{c}"] for p in P]
                    nul[f"{sd}_{v}_{c}"] = dict(median=q(xs, .5), max=max(xs))
        print("near-null share (energy outside {λ ≥ c λ_max(Q̂)}), median / max:")
        for c in ("1e-06", "1e-05", "0.0001", "0.001"):
            print(f"  c={c:7s} " + "  ".join(f"{sd} {v}: {nul[f'{sd}_{v}_{c}']['median']:.2e}/{nul[f'{sd}_{v}_{c}']['max']:.2e}"
                                         for sd in ("A", "B") for v in ("exact", "approx")))
        out[r["step"]] = dict(check=r["check"], kl_ref=r["kl_ref"], metric=met, step=st, why=why, null=nul)
    json.dump(out, open("results/dside_power_approx/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()

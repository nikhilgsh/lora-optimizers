"""Print the self-check tables of docs/notes/msign_det_equiv.md from results/msign_de/selfcheck_*.jsonl.

Run: python results/msign_de/summarize.py
"""
import glob
import json
import os

D = os.path.dirname(os.path.abspath(__file__))


def excess(err, noise):
    """Error in excess of the Monte Carlo floor: sqrt(max(err^2 - noise^2, 0))."""
    return max(err**2 - noise**2, 0.0) ** 0.5


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(D, "selfcheck_*.jsonl"))):
        rows += [json.loads(l) for l in open(f)]
    first = [r for r in rows if r["part"] == "first"]
    full = [r for r in rows if r["part"] == "full"]
    first.sort(key=lambda r: (r["r"], r["r_over_deff"] * -1, r["kappa_C"], r["kappa_Psi"]))
    print("| r | d | κ_C | κ_Ψ | r/d_eff | M | draws | e_MC | e_DE | e_lin | g_MC | g_DE | g_lin |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in first:
        print(f"| {r['r']} | {r['d']} | {r['kappa_C']} | {r['kappa_Psi']} | {r['r_over_deff']:.2f} | {r['M']} | {r['draws']} "
              f"| {r['mc_noise']:.3f} | {r['err_DE']:.3f} | {r['err_lin']:.3f} "
              f"| {r['gain_MC']:.3f} | {r['gain_DE']:.3f} | {r['gain_lin']:.3f} |")
    print()
    print("| r | d | r/d_eff | κ | e_MC | e_DE | e_lin | share_MC | share_DE | share_lin |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    full.sort(key=lambda r: (-r["r_over_deff"], r["kappa"]))
    for r in full:
        print(f"| {r['r']} | {r['d']} | {r['r_over_deff']:.2f} | {r['kappa']} | {r['mc_noise']:.4f} | {r['err_DE']:.4f} "
              f"| {r['err_lin']:.4f} | {r['share_MC']:.4f} | {r['share_DE']:.4f} | {r['share_lin']:.4f} |")
    print()
    ex = [excess(r["err_DE"], r["mc_noise"]) for r in first]
    print(f"first-order: max e_DE = {max(r['err_DE'] for r in first):.4f}, "
          f"max excess over MC floor = {max(ex):.4f}, n = {len(first)}")


if __name__ == "__main__":
    main()

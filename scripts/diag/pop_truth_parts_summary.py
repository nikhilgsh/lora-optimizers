"""Tables for the population split (results/pop_truth_early/split.json) and the three-target scores (T*_full, its mean
part T*_msq, its covariance part T*_var; results/pop_truth_early/<side>{,_msq,_var}.json), and the zero-lag twins.

    python scripts/diag/pop_truth_parts_summary.py --dir results/pop_truth_early
"""
import argparse
import json
import os

SIDES = ["3.up_proj.B", "3.gate_proj.B", "3.q_proj.A", "3.q_proj.B", "3.v_proj.B"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/pop_truth_early")
    a = ap.parse_args()
    W = a.dir
    d = json.load(open(os.path.join(W, "split.json")))["detail"]
    print("SPLIT (at polon's diagonal, damping excluded). trace = tr M / tr T*; fro = sqrt(tr(M_1 M_2) / tr(T_1 T_2)) "
          "(cross form); erank = exp entropy of the eigenvalues (cov and T* inflated by truth noise); in_Mrow = share of "
          "T*'s top-256 subspace inside M's row space; M_in_top = share of M's trace inside T*'s top-256 span; "
          "top_from_M = share of T*'s top-256 eigenvalue sum carried by M")
    print(f"{'t':>4} {'side':>14} | {'trace':>6} {'fro':>6} {'er_M':>6} {'er_cov':>7} {'er_T':>7} | {'in_Mrow':>7} "
          f"{'M_in_top':>8} {'top_from_M':>10}")
    for x in sorted(d, key=lambda x: (SIDES.index(x["side"]), x["step"])):
        print(f"{x['step']:4d} {x['side']:>14} | {x['trace_share_w']:6.3f} {x['fro_share_cross']:6.3f} "
              f"{x['erank_M']:6.1f} {x['erank_cov']:7.0f} {x['erank_T']:7.0f} | {x['top256_in_Mrow']:7.3f} "
              f"{x['M_energy_in_top256']:8.3f} {x['top256_energy_from_M']:10.3f}")
    print()
    cands = [("diag", "diag"), ("pol_fresh", "polon_fresh"), ("pol_dep", "polon_dep"), ("ex256_l1", "ex0.99_l1"),
             ("ex256_ls", "ex0.99_ls"), ("dense", "dense0.99"), ("dense_dep", "dense_dep")]
    print("THREE TARGETS. Jx of the same candidates against T*_full / T*_msq / T*_var (same τ*, δ)")
    print(f"{'side':>14} {'t':>4} | " + " | ".join(f"{n:>17}" for n, _ in cands))
    for s in SIDES:
        try:
            R = {p: json.load(open(os.path.join(W, s + t + ".json"))) for p, t in (("full", ""), ("msq", "_msq"),
                                                                                   ("var", "_var"))}
        except FileNotFoundError:
            continue
        for step in (200, 400):
            st = {}
            for p in R:
                m = [x for x in R[p]["steps"] if x["step"] == step]
                st[p] = m[0]["cand"] if m else {}
            print(f"{s:>14} {step:>4} | " + " | ".join(
                "/".join(f"{st[p].get(c, {}).get('Jx', float('nan')):5.3f}" for p in ("full", "msq", "var"))
                for _, c in cands))
    print()
    for step in (200, 400):
        f = os.path.join(W, f"twin{step}.json")
        if not os.path.exists(f):
            continue
        tw = json.load(open(f))["sides"]
        print(f"ZERO-LAG TWIN of the training EMA at step {step} (same weights, all batches at θ_t) vs the training EMA: "
              f"dense Jx by decay; exact top-256 (level 1)")
        for s in SIDES:
            if s not in tw:
                continue
            full = [x for x in json.load(open(os.path.join(W, s + ".json")))["steps"] if x["step"] == step][0]["cand"]
            cells = []
            for b in ("0.98", "0.99", "0.995", "0.998"):
                x = [r for r in tw[s]["rows"] if r["est"] == f"twin{b}"][0]
                cells.append(f"β {b}: dense twin {x['dense']:.3f} train {full['dense' + b]['Jx']:.3f}, top256 twin "
                             f"{x['top_l1']:.3f} train {full['ex' + b + '_l1']['Jx']:.3f}")
            print(f"  {s:>14} n={tw[s]['rows'][0]['n']} | " + " | ".join(cells))
        print()


if __name__ == "__main__":
    main()

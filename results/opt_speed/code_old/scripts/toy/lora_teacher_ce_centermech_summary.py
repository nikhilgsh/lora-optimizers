"""Summary of results/lora_teacher_ce/centermech_{b128,b16,swap}.json (scripts/toy/lora_teacher_ce_centermech.py).

    python scripts/toy/lora_teacher_ce_centermech_summary.py > results/lora_teacher_ce/centermech_summary.txt
"""
import json
import os

import numpy as np

D = "results/lora_teacher_ce"
BLK = ("m1A", "m1B", "m2A", "m2B")


def load(part):
    p = os.path.join(D, f"centermech_{part}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def ratio_rows(rows, key):
    reps = sorted({k.split("_")[0] for k in rows if k[0] == "a" and k[1:].split("_")[0].isdigit()
                   and "_b16" not in k})
    ra = [rows[f"{r}_c"][key] / rows[f"{r}_u"][key] for r in reps]
    out = {"a": (np.mean(ra), min(ra), max(ra)),
           "c": rows["c_c"][key] / rows["c_u"][key], "d": rows["d_c"][key] / rows["d_u"][key]}
    if "b_unc" in rows:
        for n in ("b_cs", "b_cr", "b_co"):
            out[n] = rows[n][key] / rows["b_unc"][key]
        out["bopt_cr"] = rows["bopt_cr"][key] / rows["bopt_unc"][key]
    return out


def fmt(v):
    return f"{v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]" if isinstance(v, tuple) else f"{v:.3f}"


def main():
    trajs = [r for part in ("b128", "b16") if (d := load(part)) for r in d["traj"]]
    print("# T1. centered / uncentered one-step metric, same state, same apply draws (swap definitions)")
    print("#   g1 = mean over apply draws of <gbar, d> (d unit-norm conditioned minibatch direction); dL = g1²/(2(h_sig+h_noise))")
    print("#   a = 8 fresh draws (mean [min,max] over reps); c = 100 frozen draws EMA-weighted; d = 100 frozen, equal;")
    print("#   b_cs = shadow lagged-mean centered / b_unc; b_cr = nys_c run's statistic / b_unc; b_co = oracle per-step ḡ_t centered / b_unc;")
    print("#   bopt_cr = nys_c run's actual metric (rdinv diag + sketched U,K) / nys run's; all b evaluated at the nys run's state")
    for key in ("g1", "dL"):
        print(f"[{key}]")
        for r in trajs:
            rr = ratio_rows(r["rows"], key)
            print(f"  B={r['B']:3d} lr={r['lr']} step {r['step']:4d}/{r['T']}: " +
                  "  ".join(f"{k} {fmt(v)}" for k, v in rr.items()))
    print("\n# T1b. absolute g1 (uncentered | centered)")
    for r in trajs:
        R = r["rows"]
        print(f"  B={r['B']:3d} step {r['step']:4d}: a0 {R['a0_u']['g1']:.5f}|{R['a0_c']['g1']:.5f}  "
              f"c {R['c_u']['g1']:.5f}|{R['c_c']['g1']:.5f}  d {R['d_u']['g1']:.5f}|{R['d_c']['g1']:.5f}  "
              f"b {R['b_unc']['g1']:.5f}|cs {R['b_cs']['g1']:.5f}|cr {R['b_cr']['g1']:.5f}|co {R['b_co']['g1']:.5f}  "
              f"bopt {R['bopt_unc']['g1']:.5f}|{R['bopt_cr']['g1']:.5f}")
    print("\n# T2. share of the UNCENTERED statistic's top-k (k=16) energy, unit-diagonal coordinates, carried by a mean term")
    print("#   a/c/d: own (weighted) mean term n·μᵀC⁻¹μ; b_lag: lagged EMA mean m̂ᵀC⁻¹m̂; b_gbar: EMA_t[ḡ_tᵀC_t⁻¹ḡ_t]; mean over 4 blocks")
    for r in trajs:
        R = r["rows"]
        a_ = np.mean([R[k]["mean_frac"]["mean"] for k in R if k.startswith("a") and k.endswith("_u")])
        print(f"  B={r['B']:3d} step {r['step']:4d}: a {a_:.3f}  c {R['c_u']['mean_frac']['mean']:.3f}  "
              f"d {R['d_u']['mean_frac']['mean']:.3f}  b_lag {R['b_unc']['mean_frac']['mean']:.3f}  "
              f"b_gbar {R['b_unc']['gbar_ema_frac']['mean']:.3f}")
    print("\n# T3. rotation of the population term M_t = ḡ_tᵀC_t⁻¹ḡ_t/r: E = EMA_t[M_t] (the optimizer's weights), M_s = current")
    print("#   erank = exp(entropy of normalized eigenvalues); top1 = |<v1(E), v1(M_s)>|²; inR = tr(P E P)/tr E, P onto range(M_s);")
    print("#   lag = tr(m̂ᵀC⁻¹m̂)/tr E (what the lagged mean can remove; >1 when m̂'s own noise dominates); E/M = tr E / tr M_s; per block m1A m1B m2A m2B")
    for r in trajs:
        rot = r["rotation"]
        short = dict(erank_ema="erank(E)", erank_cur="erank(M_s)", top1_overlap="top1", ema_in_cur_range="inR",
                     lagged_mean_share="lag", ema_over_cur_trace="E/M")
        cols = ("erank_ema", "erank_cur", "top1_overlap", "ema_in_cur_range", "lagged_mean_share", "ema_over_cur_trace")
        print(f"  B={r['B']:3d} step {r['step']:4d}: " + "  ".join(
            f"{short[c]}=" + "/".join(f"{rot[b][c]:.2f}" for b in BLK)
            for c in cols))
    sw = load("swap")
    if sw and sw.get("swap"):
        R = sw["swap"]["rows"]
        print(f"\n# T4. swap state ({sw['swap']['state']}, step {sw['swap']['step']}, lr {sw['args']['swap_lr']}), B128 build + apply")
        for key in ("g1", "dL"):
            rr = ratio_rows(R, key)
            print(f"  [{key}] centered/uncentered: " + "  ".join(f"{k} {fmt(v)}" for k, v in rr.items()))
            reps = sorted({k.split("_")[0] for k in R if k.endswith("_b16_u")})
            for cen in ("u", "c"):
                v = [R[f"{p}_{cen}"][key] / R[f"{p}_b16_{cen}"][key] for p in reps]
                print(f"  [{key}] B128/B16 (a, {'centered' if cen == 'c' else 'uncentered'}): "
                      f"{np.mean(v):.3f} [{min(v):.3f},{max(v):.3f}]")
        a_ = np.mean([R[k]["mean_frac"]["mean"] for k in R if k[0] == "a" and k.endswith("_u") and "b16" not in k])
        print(f"  mean-term share: a {a_:.3f}  c {R['c_u']['mean_frac']['mean']:.3f}  d {R['d_u']['mean_frac']['mean']:.3f}")
        ref = json.load(open(os.path.join(D, "swap.json")))["ratios_128_over_16"]
        print("  swap.json nys B128/B16 g1: unc {:.3f} cen {:.3f}; dL: unc {:.3f} cen {:.3f}".format(
            ref["nys_uncentered"]["g1"][0], ref["nys_centered"]["g1"][0],
            ref["nys_uncentered"]["dL"][0], ref["nys_centered"]["dL"][0]))


def hybrid():
    """centermech_hybrid_b128.json: whitening C⁻¹ / diagonal swapped between frozen draws and the optimizer history."""
    d = load("hybrid_b128")
    print("# H1. g1 uncentered | centered (ratio c/u); same state and apply draws within a row")
    print("#   d_frozenKL = 100 frozen draws, frozen-state KL fit C⁻¹ + diag (swap); d_optCinv = same draws, optimizer's current C⁻¹,")
    print("#   diag(H); d_optC = optimizer's C⁻¹ + its damped Q/P diag; b = optimizer EMA statistic (dense, own C_t⁻¹, diag(H));")
    print("#   b_win = the same from the stored per-step history (control, centered on its weighted mean); b_optdiag = b_win + damped Q/P;")
    print("#   b_frozenKL = history whitened by the d draws' frozen KL fit (C⁻¹ + diag); b_selfKL = history with its own frozen-state KL fit")
    names = [("d_frozenKL", "d_u", "d_c"), ("d_optCinv", "d_optCinv_u", "d_optCinv_c"), ("d_optC", "d_optC_u", "d_optC_c"),
             ("b", "b_unc", "b_cs"), ("b_win", "b_win_u", "b_win_c"), ("b_optdiag", "b_optdiag_u", "b_optdiag_c"),
             ("b_frozenKL", "b_frozenKL_u", "b_frozenKL_c"), ("b_selfKL", "b_selfKL_u", "b_selfKL_c")]
    for r in d["traj"]:
        R = r["rows"]
        print(f"  B={r['B']} lr={r['lr']} step {r['step']}/{r['T']}  (b centered = b_cs, shadow lagged mean)")
        for n, u, c in names:
            print(f"    {n:11s} g1 {R[u]['g1']:.5f} | {R[c]['g1']:.5f}  ratio {R[c]['g1'] / R[u]['g1']:.3f}   "
                  f"dL ratio {R[c]['dL'] / R[u]['dL']:.3f}")


if __name__ == "__main__":
    import sys
    hybrid() if "--hybrid" in sys.argv else main()

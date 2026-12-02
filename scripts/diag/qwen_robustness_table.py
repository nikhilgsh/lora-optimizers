"""Llama-3.2-1B vs Qwen2.5-1.5B side-by-side for the d-side structure headlines, at the same recipe checkpoint step.

Inputs (all produced by the existing scripts; this file only reads JSON):
  dside closed fraction   dside_kl_fit.py score rows: closed(M) = 1 - KL(T̃‖M)/KL(T̃‖diag T̃), median over the 7 modules x
                          2 layers of a side (A = input, B = output); nys = the checkpoint's Nystrom metric, orc256 = diag +
                          rank-256 oracle.
  rank curve              mlp_wide_structure.py rank rows: closed(k) = 1 - KL(diag+rank-k oracle)/KL(diag), median per side.
  Nystrom form            every nys column uses the metric the step realizes, metric_vs_truth.applied_form (X^-2,
                          X = I + U(K^-1/2 - 1)Uᵀ), on both models (scripts/diag/used_applied_form.py); the canonical
                          Llama results/ tables used I + U(K-1)Uᵀ with the int8 U (differs by up to ~2% in the rank-k part).
  heads                   cross_block_fit.py --heads rows: closed_head = 1 - KL(head-block-diag T̃)/KL(diag) per module
                          (q_B, k_B, v_B, o_A), mean of the two layers; orc256 and nys likewise.
  up_B structure          mlp_wide_structure.py score --part ho rows: held-out KL(T̃_score‖M) / KL(T̃_score‖nys), mean of two
                          folds, for c = K ⊙ E[φφᵀ] (K = W_dᵀ S_δ W_d), c_m1 (rank-1 Φ + diag), c_m1_reuse (S_δ from the
                          stored down_B metric); Tfit = the fit-half truth itself (held-out noise floor).
  cross-layer C           two_layer_likelihood.py rows: frac_P = (c-b)/(kron-dP), the cross-layer rank-side block's
                          log-lik gain as a fraction of the within-layer P-structure gain; null c0-b0.

Usage: python scripts/diag/qwen_robustness_table.py --step 562 --out results/qwen_robustness/summary.txt
"""
import argparse
import json
import os
import statistics as st

Q = "results/qwen_robustness"


def load(p):
    return json.load(open(p))["rows"] if os.path.exists(p) else None


def dside_med(rows, side, key):
    return st.median(r[key] for r in rows if r["side"] == side)


def rank_med(rows, side, k):
    v = []
    for r in rows:
        if r["side"] != side:
            continue
        kr = r["kl_rank"]
        kk = str(k) if str(k) in kr else str(r["d"])          # k >= d: exact (KL 0)
        v.append(1 - kr[kk] / kr["0"])
    return st.median(v)


def heads_mean(rows, mod, key):
    xs = [r for r in rows if r["module"] == mod]
    f = {"head": lambda r: r["closed_head"], "orc": lambda r: 1 - r["kl_orc256"] / r["kl_diag"],
         "nys": lambda r: 1 - r["kl_nys"] / r["kl_diag"]}[key]
    return sum(f(r) for r in xs) / len(xs), [r["layer"] for r in xs], xs[0]["head_dim"], xs[0]["heads"]


def upb(rows, L, key):
    r = next(x for x in rows if x["layer"] == L)
    return r["kl_ho"][key] / r["kl_ho"]["nys"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=562)
    ap.add_argument("--out", default=f"{Q}/summary.txt")
    a = ap.parse_args()
    S = a.step
    src = {
        "dside": (f"{Q}/llama_dside_step{S}.json", f"{Q}/dside_step{S}.json"),
        "rank": (f"{Q}/llama_rank_step{S}.json", f"{Q}/rank_step{S}.json"),
        "heads": (f"{Q}/llama_heads_step{S}.json", f"{Q}/heads_step{S}.json"),
        "upb": (f"{Q}/llama_mlp_up_ho_step{S}.json", f"{Q}/mlp_up_ho_step{S}.json"),
        "tl": ("results/two_layer_likelihood/b1_step%d.json" % S, f"{Q}/two_layer_step{S}.json"),
    }
    R = {k: tuple(load(p) for p in v) for k, v in src.items()}
    out = []
    w = out.append
    w(f"Llama-3.2-1B (layers 3, 11 of 16) vs Qwen2.5-1.5B (layers 3, 23 of 28), Nystrom k256 WSD50 one-sided merged-fro "
      f"recipe, B128, r256, lr 0.20, checkpoint step {S} (Qwen run halted at 562 of a 1125-step schedule; Llama task_1 of "
      "mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128). Truth T, damping and KL exactly as dside_kl_fit.py.")
    w("Sources: " + "; ".join(f"{k}: {v[0]} | {v[1]}" for k, v in src.items()))
    w("")
    if all(R["dside"]):
        w("TABLE A. Nystrom and diag+rank-256 oracle closed fractions, median over the 14 matrices of a side "
          "(closed = 1 - KL(T̃‖M)/KL(T̃‖diag T̃)); split/KLdT = noise floor.")
        w("nysδ = the Nystrom metric damped exactly as the truth (M/λ_max + δI): removes the penalty from metric "
          "eigenvalues below δ (K at the refresh's 1e-8 clamp).")
        w(f"{'side':>5} | {'Llama nys':>9} {'nysδ':>6} {'orc256':>7} {'nys/orc':>7} {'floor':>6} | {'Qwen nys':>9} {'nysδ':>6} "
          f"{'orc256':>7} {'nys/orc':>7} {'floor':>6}")
        for s in "AB":
            cells = []
            for rows in R["dside"]:
                n, o = dside_med(rows, s, "closed_nys"), dside_med(rows, s, "closed_orc256")
                nd = dside_med(rows, s, "closed_nys_damped") if "closed_nys_damped" in rows[0] else float("nan")
                fl = st.median(r["split_kl"] / r["kl_diagT"] for r in rows if r["side"] == s)
                cells.append(f"{n:9.3f} {nd:6.3f} {o:7.3f} {n / o:7.3f} {fl:6.3f}")
            w(f"{s:>5} | {cells[0]} | {cells[1]}")
        w("")
        w("TABLE A2. Per module and side, mean of the two layers: closed(nys), closed(nysδ), closed(orc256).")
        mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        w(f"{'mod':>9} {'s':>2} | {'Llama d':>7} {'nys':>8} {'nysδ':>6} {'orc':>6} | {'Qwen d':>7} {'nys':>8} {'nysδ':>6} {'orc':>6}")
        for m in mods:
            for s in "AB":
                cells = []
                for rows in R["dside"]:
                    xs = [r for r in rows if r["module"] == m and r["side"] == s]
                    nd = sum(r.get("closed_nys_damped", float("nan")) for r in xs) / len(xs)
                    cells.append(f"{xs[0]['d']:7d} {sum(r['closed_nys'] for r in xs) / len(xs):8.3f} {nd:6.3f} "
                                 f"{sum(r['closed_orc256'] for r in xs) / len(xs):6.3f}")
                w(f"{m:>9} {s:>2} | {cells[0]} | {cells[1]}")
        w("")
    if all(R["rank"]):
        w("TABLE B. Rank curve: closed(k) = 1 - KL(diag + rank-k oracle)/KL(diag), median over a side's 14 matrices "
          "(k >= d counts as exact).")
        w(f"{'side':>5} | " + " ".join(f"{'L k' + str(k):>8}" for k in (128, 256, 512)) + " | "
          + " ".join(f"{'Q k' + str(k):>8}" for k in (128, 256, 512)))
        for s in "AB":
            w(f"{s:>5} | " + " | ".join(" ".join(f"{rank_med(rows, s, k):8.3f}" for k in (128, 256, 512))
                                     for rows in R["rank"]))
        w("")
    if all(R["heads"]):
        w("TABLE C. Head structure, mean of the two layers: closed fraction of KL(T̃‖diag) by the head-block-diagonal "
          "truth (head = head_dim numbers per row), the diag + rank-256 oracle (257 per row) and Nystrom.")
        w(f"{'mod':>6} | {'Llama head':>10} {'orc256':>7} {'nys':>6} {'hd x n':>7} | {'Qwen head':>10} {'orc256':>7} "
          f"{'nys':>6} {'hd x n':>7}")
        for m, s in (("q_proj", "B"), ("k_proj", "B"), ("v_proj", "B"), ("o_proj", "A")):
            cells = []
            for rows in R["heads"]:
                h, _, hd, nh = heads_mean(rows, m, "head")
                o = heads_mean(rows, m, "orc")[0]
                n = heads_mean(rows, m, "nys")[0]
                cells.append(f"{h:10.3f} {o:7.3f} {n:6.3f} {str(hd) + 'x' + str(nh):>7}")
            w(f"{m[0] + '_' + s:>6} | {cells[0]} | {cells[1]}")
        w("")
    if all(R["upb"]):
        w("TABLE D. up_B held-out structure: KL(T̃_score‖M)/KL(T̃_score‖nys), mean of the two folds (< 1 beats Nystrom; "
          "'promising' rule of mlp_wide_structure: <= 0.5). Tfit = fit-half truth as the metric (noise floor).")
        keys = ("c", "c_m1", "c_m1_reuse", "orc1024", "self_fit_half")
        w(f"{'model':>13} | " + " ".join(f"{'L' + str(L):>7}" for L in sorted({r['layer'] for r in R['upb'][0]}))
          + " | " + " ".join(f"{'Q' + str(L):>7}" for L in sorted({r['layer'] for r in R['upb'][1]})))
        for k in keys:
            w(f"{k:>13} | " + " | ".join(" ".join(f"{upb(rows, L, k):7.3f}" for L in sorted({r['layer'] for r in rows}))
                                       for rows in R["upb"]))
        w(f"{'KL nys (nats)':>13} | " + " | ".join(" ".join(f"{next(x for x in rows if x['layer'] == L)['kl_ho']['nys']:7.0f}"
                                                         for L in sorted({r['layer'] for r in rows})) for rows in R["upb"]))
        w("")
    if all(R["tl"]):
        w("TABLE E. Cross-layer rank-side block C (two_layer_likelihood): frac_P = (c-b)/(kron-dP), nats per microbatch; "
          "c0-b0 = i+32 null.")
        w(f"{'model':>6} {'pair':>6} {'mod':>5} | {'c-b':>9} {'c0-b0':>7} {'kron-dP':>10} {'frac_P':>7}")
        for name, rows in zip(("Llama", "Qwen"), R["tl"]):
            for r in rows:
                g = r["gains"]
                w(f"{name:>6} {r['pair']:>6} {r['module'][:4]:>5} | {g['c-b']['mean']:9.1f} {g['c0-b0']['mean']:7.1f} "
                  f"{g['kron-dP']['mean']:10.1f} {g['frac_P']:7.4f}")
        w("")
    txt = "\n".join(out)
    print(txt)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, "w").write(txt + "\n")


if __name__ == "__main__":
    main()

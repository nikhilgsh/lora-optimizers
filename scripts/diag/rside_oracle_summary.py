"""Summarise results/rside_oracle/per_matrix.json (from scripts/diag/rside_oracle.py) into summary.txt / summary.json.

gain_r = (dec_b - dec_a)/dec_a, gain_d = (dec_c - dec_a)/dec_a, gain_dk = (dec_ck - dec_a)/dec_a per matrix;
held-out ('ho') = per-matrix mean of the two cross-fits (fit even/score odd, fit odd/score even) of each dec.
rho = (dec_b - dec_a)/(dec_c - dec_a) per matrix (no dec_a denominator).
Rule (results/rside_oracle/predictions.txt): r-side ruled out if median gain_r < 0.1 median gain_d (held-out, d-diag)
at every checkpoint.

Usage: python scripts/diag/rside_oracle_summary.py results/rside_oracle
"""
import json
import os
import sys

import numpy as np

TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def q3(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"median": float("nan"), "q25": float("nan"), "q75": float("nan"), "n": 0}
    return {"median": float(np.median(x)), "q25": float(np.quantile(x, .25)), "q75": float(np.quantile(x, .75)),
            "n": int(x.size)}


def fmt(q):
    return f"{q['median']:.4g} [{q['q25']:.4g}, {q['q75']:.4g}]"


def main(out_dir):
    res = json.load(open(os.path.join(out_dir, "per_matrix.json")))
    L = [f"contexts: {res['n_ctx']} x 2048-token packed slots of the eval split (all but the last), {res['positions']} positions, "
         f"{res['target_tokens']} target tokens; halves = even / odd contexts", ""]
    summ = {"n_ctx": res["n_ctx"], "ckpts": {}}
    verdict = []
    for lb, ck in res["ckpts"].items():
        rows = ck["rows"]
        types = np.array([rw["type"] for rw in rows])
        cs = {"step": ck["step"], "optimizer": ck["optimizer"]}
        L.append(f"=== {lb}: {ck['optimizer']} step {ck['step']}  ({ck['path']})")
        if ck.get("check"):
            L.append(f"  step-direction check: {json.dumps(ck['check'])}")
        L.append(f"  fp32 rounding bound on D: max {max(max(rw['prec_A'], rw['prec_B']) for rw in rows):.2e}")
        # 1. cosine vs context count
        L.append("  -- cos(G, D) vs held-out contexts (G = true-label gradient on the first n contexts; D = the "
                 "optimizer's step direction, step = -c D; > 0 = descent)")
        cs["cos"] = {}
        for n in res["cos_counts"]:
            d = {}
            for k in ("cos_A", "cos_B", "cos_AB"):
                v = np.array([rw["cos"][str(n)][k] for rw in rows])
                d[k] = q3(v)
                d[k]["frac_pos"] = float((v > 0).mean())
            cs["cos"][n] = d
            L.append(f"    n={n:4d}: cos_A {fmt(d['cos_A'])} (>0: {d['cos_A']['frac_pos']:.2f})   cos_B "
                     f"{fmt(d['cos_B'])} (>0: {d['cos_B']['frac_pos']:.2f})   cos_AB {fmt(d['cos_AB'])} "
                     f"(>0: {d['cos_AB']['frac_pos']:.2f})")
        for k in ("cos_halves_A", "cos_halves_B"):
            cs[k] = q3([rw[k] for rw in rows])
            L.append(f"    {k} (cos of the two half-gradients): {fmt(cs[k])}")
        # 2. oracle decreases
        def dec(rw, fam, mode):
            if mode == "in":
                return rw["in"][fam]
            if mode == "reg":
                fam = fam + "_reg"
            return 0.5 * (rw["ho01"][fam] + rw["ho10"][fam])
        has_k = "dec_ck" in rows[0]["in"]
        cs["oracle"] = {}
        for mode in ("ho", "reg", "in"):
            da = np.array([dec(rw, "dec_a", mode) for rw in rows])
            db = np.array([dec(rw, "dec_b", mode) for rw in rows])
            dc = np.array([dec(rw, "dec_c", mode) for rw in rows])
            dk = np.array([dec(rw, "dec_ck", mode) for rw in rows]) if has_k else None
            pos = da > 0
            gr = np.where(pos, (db - da) / np.where(pos, da, 1), np.nan)
            gd = np.where(pos, (dc - da) / np.where(pos, da, 1), np.nan)
            rho = (db - da) / np.where(dc - da != 0, dc - da, np.nan)
            d = {"dec_a": q3(da), "dec_b": q3(db), "dec_c": q3(dc), "frac_dec_a_pos": float(pos.mean()),
                 "gain_r": q3(gr), "gain_d": q3(gd), "rho": q3(rho),
                 "frac_dec_b_gt_dec_c": float((db > dc).mean()), "frac_dec_b_pos": float((db > 0).mean()),
                 "frac_dec_c_pos": float((dc > 0).mean())}
            if has_k:
                gk = np.where(pos, (dk - da) / np.where(pos, da, 1), np.nan)
                d.update(dec_ck=q3(dk), gain_dk=q3(gk), frac_dec_ck_pos=float((dk > 0).mean()))
            d["ratio_of_medians_r_over_d"] = d["gain_r"]["median"] / d["gain_d"]["median"]
            bt = {}
            for t in TYPES:
                m = types == t
                bt[t] = {"gain_r": q3(gr[m]), "gain_d": q3(gd[m]), "rho": q3(rho[m]), "dec_a": q3(da[m])}
                if has_k:
                    bt[t]["gain_dk"] = q3(gk[m])
            d["by_type"] = bt
            cs["oracle"][mode] = d
            name = {"ho": "HELD-OUT, unregularised (fit one half, score the other; mean of both directions) [PRIMARY]",
                    "reg": "HELD-OUT, regularised (ridge rho on the fit half and step length t >= 0 on the scored half, "
                           "best rho; added after the smoke showed the unregularised fits overfit)",
                    "in": "IN-SAMPLE (fit = score = all contexts; optimistic)"}[mode]
            L.append(f"  -- {name}")
            L.append(f"    dec_a (scalar) {fmt(d['dec_a'])}  (> 0 in {d['frac_dec_a_pos']:.2f} of matrices; gains use "
                     f"only those)")
            L.append(f"    dec_b (r-side X,Y) {fmt(d['dec_b'])} (> 0: {d['frac_dec_b_pos']:.2f})   dec_c (d-diag) "
                     f"{fmt(d['dec_c'])} (> 0: {d['frac_dec_c_pos']:.2f})"
                     + (f"   dec_ck (d-diag+rank{32}) {fmt(d['dec_ck'])} (> 0: {d['frac_dec_ck_pos']:.2f})" if has_k
                        else ""))
            L.append(f"    gain_r {fmt(d['gain_r'])}   gain_d {fmt(d['gain_d'])}"
                     + (f"   gain_dk {fmt(d['gain_dk'])}" if has_k else "")
                     + f"   median gain_r / median gain_d = {d['ratio_of_medians_r_over_d']:.4g}")
            L.append(f"    rho = (dec_b - dec_a)/(dec_c - dec_a) {fmt(d['rho'])};  dec_b > dec_c in "
                     f"{d['frac_dec_b_gt_dec_c']:.2f} of matrices")
            L.append("    by type (median gain_r / gain_d" + (" / gain_dk" if has_k else "") + " / rho):  " + " | ".join(
                f"{t.split('_')[0]} {bt[t]['gain_r']['median']:.3g} / {bt[t]['gain_d']['median']:.3g}"
                + (f" / {bt[t]['gain_dk']['median']:.3g}" if has_k else "") + f" / {bt[t]['rho']['median']:.3g}"
                for t in TYPES))
        L.append(f"  CG: max iters {max(rw[m]['cg_iters'] for rw in rows for m in ('in', 'ho01', 'ho10'))}, max rel "
                 f"residual {max(rw[m]['cg_relres'] for rw in rows for m in ('in', 'ho01', 'ho10')):.1e}; in-sample "
                 f"dec_b >= dec_a in {np.mean([rw['in']['dec_b_ge_a'] for rw in rows]):.2f}, dec_c >= dec_a in "
                 f"{np.mean([rw['in']['dec_c_ge_a'] for rw in rows]):.2f}; X, Y off-identity share (in-sample) "
                 f"{fmt(q3([rw['in']['X_dev'] for rw in rows]))} / {fmt(q3([rw['in']['Y_dev'] for rw in rows]))}")
        L.append("")
        ho, rg = cs["oracle"]["ho"], cs["oracle"]["reg"]
        verdict.append((lb, ho["gain_r"]["median"], ho["gain_d"]["median"],
                        ho["gain_r"]["median"] < 0.1 * ho["gain_d"]["median"],
                        rg["gain_r"]["median"], rg["gain_d"]["median"],
                        rg["gain_r"]["median"] < 0.1 * rg["gain_d"]["median"]))
        summ["ckpts"][lb] = cs
    L.append("RULE (pre-registered, predictions.txt): ruled out iff median gain_r < 0.1 median gain_d (held-out, d-diag) "
             "at every checkpoint")
    for lb, gr, gd, ok, rr, rd, rok in verdict:
        L.append(f"  {lb}: unregularised median gain_r {gr:.4g}, gain_d {gd:.4g}, fires: {ok}  |  regularised "
                 f"gain_r {rr:.4g}, gain_d {rd:.4g}, fires: {rok}")
    allok = all(v[3] for v in verdict)
    allrok = all(v[6] for v in verdict)
    L.append(f"  VERDICT (pre-registered, unregularised held-out): r-side {'RULED OUT' if allok else 'NOT ruled out'}")
    L.append(f"  VERDICT (same rule on the regularised held-out variant): r-side {'RULED OUT' if allrok else 'NOT ruled out'}")
    summ["rule_fires"] = allok
    summ["rule_fires_regularised"] = allrok
    json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    txt = "\n".join(L) + "\n"
    open(os.path.join(out_dir, "summary.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/rside_oracle")

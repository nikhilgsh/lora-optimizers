"""Before/after tables for the Nystrom damping rescore (scripts/diag/damping_rescore.py outputs + the existing result
JSONs). Ratio = KL(T̃_score‖M) / KL(T̃_score‖nys_X), mean KL over folds, X = as stored ('asis') or matched
(better of D/R on the fit half, the rule every structured model had; 'match').
Usage: python scripts/diag/damping_rescore_summary.py > results/damping_rescore/summary_tables.txt
"""
import glob
import json
import os
from collections import defaultdict

R = "results/damping_rescore"


def jl(p):
    return json.load(open(p))


def rows_of(path_glob):
    out = []
    for f in sorted(glob.glob(path_glob)):
        if f.endswith(".json"):
            out += jl(f)["rows"]
        else:     # jsonl log (a run killed by its timeout still printed its finished rows)
            out += [json.loads(x) for x in open(f) if x.startswith("{\"kl\"")]
    return out


def matched_by(rows, key=("layer", "fold")):
    return {tuple(r[k] for k in key if k in r): r for r in rows}


def mean(xs):
    return sum(xs) / len(xs)


def fmt(x):
    return f"{x:7.3f}" if x == x and abs(x) != float("inf") else "    inf"


def table_df():
    out = ["TABLE D/F (up_B, step 562, two folds). nys as stored vs matched; ratio = KL(model)/KL(nys_*)."]
    for tag, mdl, Ls in (("llama", "llama_", (3, 11)), ("qwen", "", (3, 23))):
        nm = matched_by(rows_of(f"{R}/tabDF_{tag}.json") or rows_of(f"{R}/logs/tabDF_{tag}.log"))
        upho = {r["layer"]: r for r in jl(f"results/qwen_robustness/{mdl}mlp_up_ho_step562.json")["rows"]}
        dw = jl(f"results/qwen_robustness/{mdl}mlp_dweight_step562.json")["layers"]
        for L in Ls:
            if (L, 0) not in nm or (L, 1) not in nm:
                out.append(f"  {tag} L{L}: matched nys missing"); continue
            m_as = mean([nm[(L, f)]["kl_as_is"] for f in (0, 1)])
            m_mt = mean([nm[(L, f)]["kl_DR"] for f in (0, 1)])
            picks = "/".join(nm[(L, f)]["pick_DR"] for f in (0, 1))
            old = upho[L]["kl_ho"]["nys"]
            out.append(f"  {tag} L{L}: KL nys as stored {m_as:.1f} (table {old:.1f}), matched {m_mt:.1f} [{picks}] "
                       f"= {m_mt / m_as:.3f} x as stored")
            for k in ("c", "c_m1", "c_m1_reuse", "orc1024", "self_fit_half"):
                v = upho[L]["kl_ho"][k]
                out.append(f"     D {k:>14s} {fmt(v / m_as)} -> {fmt(v / m_mt)}")
            for k in ("c_u", "dw", "sk_dw", "sk_dw_reuse", "u_dw", "u_sk_dw", "u_sk_dw_reuse", "u_dw_mu_reuse", "d2",
                      "Tfit"):
                v = dw[str(L)]["kl"][k]
                out.append(f"     F {k:>14s} {fmt(v / m_as)} -> {fmt(v / m_mt)}")
    return out


def table_depth():
    nm = {r["layer"]: r for r in rows_of(f"{R}/depth_upB_*.json") + rows_of(f"{R}/logs/depth_*.log")}
    old = {}
    for f in glob.glob("results/mlp_dweight/score_*.json"):
        for r in jl(f)["rows"]:
            old[r["layer"]] = r["kl"]
    cols = ("u_sk_dw", "u_sk_dw_reuse", "u_dw", "u_dw_mu_reuse", "sk_dw", "dw")
    out = ["TABLE U/B (up_B depth, step 1125, one fold: fit d0-d2, score d3-d5). per layer: KL nys as stored, matched "
           "[pick], then ratio as-stored -> matched for " + ", ".join(cols),
           "   L |  nys_as  nys_mt pk | " + " | ".join(f"{c:>15s}" for c in cols)]
    worst = defaultdict(lambda: [0, 0]); fails = defaultdict(lambda: [0, 0])
    for L in range(16):
        if L not in nm:
            out.append(f"  {L:2d} | missing"); continue
        a, m = nm[L]["kl_as_is"], nm[L]["kl_DR"]
        assert abs(a - old[L]["nys"]) < 1e-3 * a, (L, a, old[L]["nys"])
        cells = []
        for c in cols:
            ra, rm = old[L][c] / a, old[L][c] / m
            worst[c] = [max(worst[c][0], ra), max(worst[c][1], rm)]
            fails[c][0] += ra > 1.05; fails[c][1] += rm > 1.05
            cells.append(f"{ra:6.3f} -> {rm:5.3f}")
        out.append(f"  {L:2d} | {a:7.1f} {m:7.1f} {nm[L]['pick_DR']:>2s} | " + " | ".join(cells))
    out.append("  worst | " + " | ".join(f"{c}: {worst[c][0]:.3f} -> {worst[c][1]:.3f}" for c in cols))
    out.append("  layers > 1.05 | " + " | ".join(f"{c}: {fails[c][0]} -> {fails[c][1]}" for c in cols))
    return out


def downa_nys():
    nm = {}
    for r in rows_of(f"{R}/downA_ho.json") or rows_of(f"{R}/logs/downA_ho.log"):
        nm[(r["layer"], r["fold"])] = r
    for r in rows_of(f"{R}/downA_L15.json") or rows_of(f"{R}/logs/downA_L15.log"):
        nm[(r["layer"], r["fold"])] = r
    return nm


def downa_files():
    """(table name, layer, {fit_fold: kl dict}) from every downA_structure result JSON."""
    D = "results/downA_structure"
    out = defaultdict(lambda: defaultdict(dict))
    for f in sorted(glob.glob(f"{D}/*.json")):
        b = os.path.basename(f)[:-5]
        j = jl(f)
        if b.startswith("q2_nys_damp") or b == "q3_merged" or b.startswith("q2_check"):
            continue
        if b.startswith("q2_score"):
            tbl = "q2_" + b.split("_", 4)[4]
            out[(tbl, j["layer"])][j["fold"]].update(j["kl"])
        elif b.startswith("q3_L"):
            tbl = "q3_blocks_" + b.split("_")[-1]
            out[(tbl, j["layer"])][j["fold"][0]].update(j["kl"])
        else:
            tbl = b.rsplit("_L", 1)[0] if "_L" in b else b
            for fo in j["folds"]:
                out[(tbl, j["layer"])][fo["fit"]].update(fo["kl"])
    return out


def table_downa():
    nm = downa_nys()
    out = ["DOWN_A (step 1125; L3/L11 dside blocks, L15 q2 own truth). Per layer: nys as stored / matched [picks]."]
    for L in (3, 11, 15):
        if (L, 0) in nm and (L, 1) in nm:
            a = mean([nm[(L, f)]["kl_as_is"] for f in (0, 1)]); m = mean([nm[(L, f)]["kl_DR"] for f in (0, 1)])
            r3 = mean([nm[(L, f)]["kl"]["R"]["score"] for f in (0, 1)])
            out.append(f"  L{L}: as stored {a:.1f}, matched {m:.1f} [{nm[(L, 0)]['pick_DR']}/{nm[(L, 1)]['pick_DR']}]"
                       f" = {m / a:.3f}x; R-only {r3:.1f}")
    out.append("Per table and layer: models (excluding Tfit/diag/oracle refs) with mean-over-folds ratio < 1, as-stored "
               "-> matched; best model and its ratio before -> after. Ratios use the fold-matched nys of the same fit fold.")
    tabs = downa_files()
    best_all = {}
    for (tbl, L), folds in sorted(tabs.items(), key=lambda x: (x[0][0], x[0][1])):
        fs = sorted(folds)
        if not all((L, f) in nm for f in fs):
            out.append(f"  {tbl:22s} L{L:<2d}: matched nys missing"); continue
        a = mean([nm[(L, f)]["kl_as_is"] for f in fs]); m = mean([nm[(L, f)]["kl_DR"] for f in fs])
        own = mean([folds[f]["nys"] for f in fs])
        models = [k for k in folds[fs[0]] if k not in ("nys", "Tfit", "diagT", "d_dk0")
                  and not k.startswith("orc") and all(k in folds[f] for f in fs)]
        rat = {k: mean([folds[f][k] for f in fs]) for k in models}
        nb = sum(v / own < 1 for v in rat.values()); na = sum(v / m < 1 for v in rat.values())
        kb = min(rat, key=rat.get)
        best_all.setdefault(L, []).append((rat[kb] / m, rat[kb] / own, tbl, kb))
        out.append(f"  {tbl:22s} L{L:<2d} (nys {own:7.1f}; folds {fs}): <1x nys {nb:3d} -> {na:3d} of {len(rat):3d}; best "
                   f"{kb} {rat[kb] / own:.3f} -> {rat[kb] / m:.3f}")
    out.append("Best model per layer over all down_A tables (ratio vs matched nys; as-stored in brackets):")
    for L, xs in sorted(best_all.items()):
        for rm, ra, tbl, k in sorted(xs)[:5]:
            out.append(f"  L{L}: {tbl}:{k} {rm:.3f} ({ra:.3f})")
    for L, k in ((3, "u_lr512_x16_m1k32"), (11, "u_lr512_x16_m1k32"), (15, "u_lr512_x16_m1k32"),
                 (3, "u_jk_w_m512"), (11, "u_jk_w_m512")):
        for (tbl, LL), folds in tabs.items():
            if LL == L and all(k in folds[f] and (L, f) in nm for f in folds):
                fs = sorted(folds)
                m = mean([nm[(L, f)]["kl_DR"] for f in fs]); own = mean([folds[f]["nys"] for f in fs])
                v = mean([folds[f][k] for f in fs])
                out.append(f"  headline {k} L{L} ({tbl}): {v / own:.3f} -> {v / m:.3f}")
    return out


def table_orc():
    """Rank-k oracles orc{k} = lowrank(T̃_fit, k) (scored as is in downA_q4 / q3_lowrank) vs nys as stored -> matched."""
    nm = downa_nys()
    out = ["ORC k (down_A, diag + rank-k of the fit-half truth) as ratio to nys: as stored -> matched"]
    for t in ("q1q4_q4", "q3_lowrank"):
        for L in (3, 11):
            fs = jl(f"results/downA_structure/{t}_L{L}.json")["folds"]
            ks = sorted({k for k in fs[0]["kl"] if k.startswith("orc")}, key=lambda k: int(k[3:]))
            a = mean([f["kl"]["nys"] for f in fs]); m = mean([nm[(L, f["fit"])]["kl_DR"] for f in fs])
            out.append(f"  {t:10s} L{L:<2d}: " + "  ".join(
                f"{k} {mean([f['kl'][k] for f in fs]) / a:.3f}->{mean([f['kl'][k] for f in fs]) / m:.3f}" for k in ks))
    p = f"{R}/downA_L15_orc.json"
    if os.path.exists(p):
        rs = jl(p)["rows"]
        a = mean([r["kl_as_is"] for r in rs]); m = mean([r["kl_DR"] for r in rs])
        ks = sorted(rs[0]["orc"], key=int)
        out.append("  q2own      L15: " + "  ".join(
            f"orc{k} {mean([r['orc'][k]['kl_as_is'] for r in rs]) / a:.3f}->{mean([r['orc'][k]['kl_as_is'] for r in rs]) / m:.3f}"
            f" (D/R-matched orc {mean([r['orc'][k]['kl_DR'] for r in rs]) / m:.3f})" for k in ks))
    return out


def table_sens():
    out = ["SENSITIVITY to the score's truth damping δ_score (T̃ = T/λ_max + δ_score I; nys R option keeps δ = 1e-4, R_s "
           "uses δ_score). KL nats, mean over folds: as_is | D | R | R_s | matched(D/R) | Tfit | diag(T̃_fit); "
           "matched/as_is; diag/matched"]
    for case in ("downA_L3", "downA_L15", "upB_L15"):
        for ds in ("1e-5", "1e-4", "1e-3"):
            p = f"{R}/sens/{case}_ds{ds}.json"
            if not os.path.exists(p):
                out.append(f"  {case:9s} δs={ds}: missing"); continue
            rs = jl(p)["rows"]
            g = lambda h: mean([r["kl"][h]["score"] for r in rs if h in r["kl"]]) if any(h in r["kl"] for r in rs) else float("nan")
            m = mean([r["kl_DR"] for r in rs])
            picks = "/".join(r["pick_DR"] for r in rs)
            out.append(f"  {case:9s} δs={ds}: {g('as_is'):8.1f} {g('D'):8.1f} {g('R'):8.1f} {g('R_s'):8.1f} "
                       f"{m:8.1f}[{picks}] {g('Tfit'):8.1f} {g('diagTfit'):8.1f} | {m / g('as_is'):.3f} | "
                       f"{g('diagTfit') / m:.3f}")
    return out


if __name__ == "__main__":
    for part in (table_depth, table_df, table_downa, table_orc, table_sens):
        try:
            print("\n".join(part()))
        except Exception as e:      # partial outputs while runs are in flight
            print(f"[{part.__name__}: {type(e).__name__}: {e}]")
        print()

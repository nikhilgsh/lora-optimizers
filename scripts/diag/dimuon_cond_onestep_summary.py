"""Tables from a dimuon_cond_onestep.py result JSON (joint step per direction x pair weighting; per-pair medians).
Usage: python scripts/diag/dimuon_cond_onestep_summary.py <result.json> [more.json ...] [--merge_out merged.json]
Several JSONs (direction shards of one configuration) are merged: joint rows by (direction, norm), first file wins;
per-pair rows by direction, preferring rows that carry the per-pair GN form h. The shards must share ckpt and data
arguments (asserted).
"""
import json
import statistics
import sys


SAME = ("ckpt", "n_g", "n_loss", "n_ctx", "micro_batch", "data_offset", "grid", "outlier_frac", "precision")


def merge(paths):
    ds = [json.load(open(p)) for p in paths]
    out = dict(ds[0])
    for d in ds[1:]:
        for k in SAME:
            assert d["args"][k] == out["args"][k], (k, d["args"][k], out["args"][k])
    seen = {(r["direction"], r["norm"]) for r in out["joint"]}
    out["joint"] = list(out["joint"])
    out["per_pair"] = dict(out["per_pair"])
    out["sources"] = list(paths)
    for d in ds[1:]:
        out["joint"] += [r for r in d["joint"] if (r["direction"], r["norm"]) not in seen]
        seen |= {(r["direction"], r["norm"]) for r in d["joint"]}
        for k, rows in d["per_pair"].items():
            if k not in out["per_pair"] or ("h" in rows[0] and "h" not in out["per_pair"][k][0]):
                out["per_pair"][k] = rows
        if out.get("fresh") is None:
            out["fresh"] = d.get("fresh")
    return out


def main(*argv):
    argv = list(argv)
    mo = None
    if "--merge_out" in argv:
        i = argv.index("--merge_out")
        mo = argv[i + 1]
        del argv[i:i + 2]
    d = merge(argv)
    if mo:
        json.dump(d, open(mo, "w"), indent=1)
    print(f"L0={d['L0']:.6f} repeat={d['L0_repeat']:.6f} end={d['L0_end']:.6f} fresh={d.get('fresh')} sec={d['sec']}")
    hdr = ("dir", "norm", "a=g1", "g1_h1", "g1_h2", "c=h", "h_h1", "h_h2", "b", "g1²/2h", "g1²/2heff", "LS best", "LS fit",
           "g1out%", "hoo%", "hbb%", "2hob%", "n2out")
    print(" | ".join(hdr))
    for r in d["joint"]:
        q = r["ls_quadfit"]
        print(" | ".join([r["direction"], r["norm"]] + [f"{x:.3e}" if isinstance(x, float) else str(x) for x in (
            r["g1"], r["g1_h1"], r["g1_h2"], r["c"], r["h_ctx_half1"], r["h_ctx_half2"], r["b"], r["pred_gn"],
            r["pred_eff"], -r["ls_best_dL"], (-q["dL_star"] if q["dL_star"] is not None else None))]
            + [f"{100 * r[k]:.1f}" for k in ("share_g1_out", "share_h_oo", "share_h_bb", "share_h_2ob")]
            + [f"{r['n2_out']:.4f}"]))
    print("\nline search (t, measured dL, quadratic prediction from the line-search batches' gradient):")
    for r in d["joint"]:
        print(r["direction"], r["norm"], " ".join(f"({float(t):.3f},{v:.2e},{r['ls_pred_curve'][t]:.2e})"
                                                  for t, v in r["ls_curve"].items()))
    print("\nper pair (medians over pairs; pair-weighting invariant): a, c, g1²/2h, frac g1>0, frac_g1_out, n2_out/n2")
    for k, rows in d["per_pair"].items():
        med = lambda f: statistics.median([f(r) for r in rows if "h" in r] or [float("nan")])
        print(k, f"a={statistics.median(r['a'] for r in rows):.3e}",
              f"c={med(lambda r: r['c']):.3e}", f"pred={med(lambda r: r['pred_gn'] or 0):.3e}",
              f"sum_pred={sum((r.get('pred_gn') or 0) for r in rows):.3e}",
              f"frac_g1>0={sum(r['g1'] > 0 for r in rows) / len(rows):.2f}",
              f"g1out/g1={statistics.median(r['g1_out'] / r['g1'] for r in rows):.3f}",
              f"n2out/n2={statistics.median(r['n2_out'] / r['n2'] for r in rows):.4f}")


if __name__ == "__main__":
    main(*sys.argv[1:])

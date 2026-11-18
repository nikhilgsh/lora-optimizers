"""Tables from scripts/diag/spectral_floor.py: python scripts/diag/spectral_floor_summary.py <json>"""
import json
import math
import sys

import numpy as np


def med(x):
    x = [v for v in x if v is not None]
    return float(np.median(x)) if x else float("nan")


def main():
    d = json.load(open(sys.argv[1]))
    Bs = [int(x) for x in d["args"]["Bs"].split(",")]
    print(f"layers {d['layers']}, N_g {d['N_g']}, GN tokens {d['ntok_gn']}, a_crit {d['acrit']}")
    for g, G in d["geoms"].items():
        print(f"\n=== {g} ===")
        if "swap" in G:
            r = G["swap"]["ratio_K128_over_K16"]
            print("swap K128/K16 on the same B=128 draws: " + ", ".join(f"{k} {v:.3f}" for k, v in r.items()))
        for tag in ("ref", "ruleD"):
            if tag not in G or not G[tag]:
                continue
            print(f"-- {tag}: medians over {len(next(iter(G[tag].values())))} factors")
            print("B    n_pred  n_pred>ḡbulk  n_emp  share  edge_emp/pred  iso_r  rho_g | max e (buried+compl) [impl]  max e (detected) [impl]  argmax type")
            for B in Bs:
                rows = G[tag].get(str(B))
                if rows is None:
                    continue
                line = (f"{B:<4d} {med([r['n_pred'] for r in rows]):6.1f}  {med([r['n_pred_above_gbar_bulk'] for r in rows]):12.1f}  "
                        f"{med([r['n_emp'] for r in rows]):5.1f}  {med([r['share'] for r in rows]):.3f}  "
                        f"{med([r['edge_emp'] / r['edge_pred'] for r in rows]):13.2f}  {med([r['iso_r'] for r in rows]):5.1f}  "
                        f"{med([r['rho_g'] for r in rows]):5.2f}")
                ed = [(e, r["type"]) for r in rows for e in r.get("edges", [])]
                if ed:
                    bur = [x for x in ed if x[0]["kind"] != "detected"]
                    det = [x for x in ed if x[0]["kind"] == "detected"]
                    mb = max(bur, key=lambda x: x[0]["e_ideal"]) if bur else None
                    mbi = max(bur, key=lambda x: x[0]["e_impl"]) if bur else None
                    md = max(det, key=lambda x: x[0]["e_ideal"]) if det else None
                    mdi = max(det, key=lambda x: x[0]["e_impl"]) if det else None
                    line += (f" | {mb[0]['e_ideal']:.3g} ({mb[0]['kind'][:4]}) [{mbi[0]['e_impl']:.3g}]" if mb else " | -")
                    line += (f"   {md[0]['e_ideal']:.3g} [{mdi[0]['e_impl']:.3g}]" if md else "   -")
                    line += f"   {mb[1] if mb else '-'} / impl {mbi[1] if mbi else '-'}"
                print(line)
            # per-direction exponents from step components
            if tag == "ref":
                for b0, b1 in zip(Bs[:-1], Bs[1:]):
                    ks_top, ks_weak = [], []
                    for r0, r1 in zip(G[tag][str(b0)], G[tag][str(b1)]):
                        ne = int(round(r0["n_emp"]))
                        for k, c0 in r0["comp"].items():
                            c1 = r1["comp"].get(k)
                            if c0 > 1e-6 and c1 is not None and c1 > 1e-6 and int(k) < 64:
                                kap = 1 - math.log(c1 / c0) / math.log(b1 / b0)
                                (ks_top if int(k) < ne else ks_weak).append(kap)
                    print(f"   κ_k {b0}->{b1}: median detected {med(ks_top):.2f} (n={len(ks_top)}), "
                          f"median buried (k<64) {med(ks_weak):.2f} (n={len(ks_weak)})")
        if "psi" in G:
            for iv, P in G["psi"].items():
                top = [v for f in P.values() for v in f[:8]]
                weak = [v for f in P.values() for v in f[32:64]]
                print(f"   ψ {iv}: median top-8 {med(top):+.3f}, median k=32-63 {med(weak):+.3f}, "
                      f"weak-minus-top {med(weak) - med(top):+.3f}")


if __name__ == "__main__":
    main()

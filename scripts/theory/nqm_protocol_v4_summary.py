"""Summarize results/nqm_protocol/results_v4.json (scripts/theory/nqm_protocol_v4.py) into summary_v4.txt.

Pairs (strong, weak): oracle (H5, H25), realistic (g5 whitening, m25 DiMuon). Per noise model and momentum:
  rel(B) = (L*(strong,B) - L*(weak,B)) / L*(weak,B);  shrink = rel(128) > rel(16) + 0.01;
  erased = rel(16) < -0.01 and rel(128) > rel(16)/4;  Bc(x) = smallest B with L*(x,B) >= 1.1 L*(x,16);
  smallerBc = Bc(strong) < Bc(weak).
  D(x,B) = (L*(x, nag0.5) - L*(x, nag0.9)) / L*(x, nag0.9);  LLM pattern at B128: D(strong) > +0.005, D(weak) <= +0.005.
  Bn = B_noise(T)/B_noise(0), B_noise = tr C / E|grad L|^2, at the tuned lr (LLM: ~9 -> 400-700, i.e. ~50-80x).

    python scripts/theory/nqm_protocol_v4_summary.py results/nqm_protocol
"""
import json
import os
import sys

import numpy as np

PAIRS = [("oracle", "H5", "H25"), ("realistic", "g5", "m25")]


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results/nqm_protocol"
    R = json.load(open(os.path.join(d, "results_v4.json")))
    arms, moms, Bs = R["arms"], R["moms"], R["BS"]
    models = list(dict.fromkeys(r["model"] for r in R["runs"]))
    lines = [__doc__.split("    python")[0].strip(), f"sig0^2 = {R['sig0']}, q = {R['q']}", ""]
    P = lines.append

    def L(r, B, arm, mo):
        return r["L"][str(B)][arms.index(arm)][moms.index(mo)]

    def bc(r, arm, mo):
        for B in Bs:
            if L(r, B, arm, mo) >= 1.1 * L(r, 16, arm, mo):
                return B
        return 2048

    counts = {}
    P("== 1. Gain vs batch, counts over the 16 cells ==")
    for mn in models:
        rs = [r for r in R["runs"] if r["model"] == mn]
        for pn, s, w in PAIRS:
            for mo in moms:
                c = dict(cells=len(rs), ahead16=0, shrink=0, erased=0, smallerBc=0)
                for r in rs:
                    r16 = (L(r, 16, s, mo) - L(r, 16, w, mo)) / L(r, 16, w, mo)
                    r128 = (L(r, 128, s, mo) - L(r, 128, w, mo)) / L(r, 128, w, mo)
                    c["ahead16"] += r16 < -0.01
                    c["shrink"] += r128 > r16 + 0.01
                    c["erased"] += r16 < -0.01 and r128 > r16 / 4
                    c["smallerBc"] += bc(r, s, mo) < bc(r, w, mo)
                counts[f"{mn} {pn} {mo}"] = c
                P(f"{mn:7s} {pn:9s} {mo:7s} " + "  ".join(f"{k}={v}" for k, v in c.items()))
    P("\n== 2. beta1 pattern at B128 (count of cells with D(strong) > +0.005 and D(weak) <= +0.005) ==")
    for mn in models:
        rs = [r for r in R["runs"] if r["model"] == mn]
        row = []
        for pn, s, w in PAIRS:
            k = 0
            for r in rs:
                Ds = (L(r, 128, s, "nag0.5") - L(r, 128, s, "nag0.9")) / L(r, 128, s, "nag0.9")
                Dw = (L(r, 128, w, "nag0.5") - L(r, 128, w, "nag0.9")) / L(r, 128, w, "nag0.9")
                k += Ds > 0.005 and Dw <= 0.005
            counts[f"{mn} {pn} llm_beta1_pattern"] = k
            row.append(f"{pn} {k}/{len(rs)}")
        P(f"{mn:7s} " + "  ".join(row))
    P("\n== 3. Per cell, nag0.9: rel16 rel128 per pair | D(g5) D(m25) at B16/B128 | Bn(g5, m25) at B16 ==")
    for r in R["runs"]:
        cell = f"{r['model']:7s} a={r['a']:g} beta={r['beta']:g} B0={r['B0']:g} T16={r['T16']}"
        parts = []
        for pn, s, w in PAIRS:
            rel = [(L(r, B, s, "nag0.9") - L(r, B, w, "nag0.9")) / L(r, B, w, "nag0.9") for B in (16, 128)]
            parts.append(f"{pn} {rel[0]:+.3f} {rel[1]:+.3f}")
        Dp = []
        for arm in ("g5", "m25"):
            Dv = [(L(r, B, arm, "nag0.5") - L(r, B, arm, "nag0.9")) / L(r, B, arm, "nag0.9") for B in (16, 128)]
            Dp.append(f"{arm} {Dv[0]:+.3f}/{Dv[1]:+.3f}")
        bn = r["bn_ratio"]["16"]
        mi = moms.index("nag0.9")
        P(f"{cell:46s} " + " | ".join(parts) + " | " + "  ".join(Dp) +
          f" | Bn {bn[arms.index('g5')][mi]:.1f} {bn[arms.index('m25')][mi]:.1f}")
    P("\n== 4. Bias / variance split of L*(g5) - L*(m25) (realistic, nag0.9), T16 = 3000: total and h < 1e-3 band ==")
    for r in R["runs"]:
        if r["T16"] != 3000:
            continue
        h = np.array(R["bins_h"][f"{r['a']}:{r['beta']}"])
        mi = moms.index("nag0.9")
        out = []
        for B in ("16", "128"):
            sp = r["split"][B]
            db = np.array(sp["bias"][arms.index("g5")][mi]) - np.array(sp["bias"][arms.index("m25")][mi])
            dv = np.array(sp["var"][arms.index("g5")][mi]) - np.array(sp["var"][arms.index("m25")][mi])
            fl = h < 1e-3
            out.append(f"B{B}: bias {db.sum():+.2e} var {dv.sum():+.2e} (flat: bias {db[fl].sum():+.2e} var {dv[fl].sum():+.2e})")
        P(f"{r['model']:7s} a={r['a']:g} beta={r['beta']:g} B0={r['B0']:g}  " + "  ".join(out))
    P("\n== 5. MC check (realized state-dependent noise, 128 seeds) vs MF, L* per arm (nag0.5 | nag0.9) ==")
    for r in R["mc"]:
        for B in ("16", "128"):
            mc = r["L"][B]
            mf = r["L_mf"][B]
            se = r["se"][B]
            P(f"{r['model']:7s} a={r['a']:g} beta={r['beta']:g} B0={r['B0']:g} T16={r['T16']} B={B:>3s} " +
              "  ".join(f"{a}: MC {mc[i][1]:.4f}+-{se[i][1]:.4f} MF {mf[i][1]:.4f}" for i, a in enumerate(arms)))
            rel_mc = (mc[arms.index("g5")][1] - mc[arms.index("m25")][1]) / mc[arms.index("m25")][1]
            rel_mf = (mf[arms.index("g5")][1] - mf[arms.index("m25")][1]) / mf[arms.index("m25")][1]
            P(f"        realistic rel (nag0.9): MC {rel_mc:+.3f}  MF {rel_mf:+.3f}")
    txt = "\n".join(lines)
    open(os.path.join(d, "summary_v4.txt"), "w").write(txt + "\n")
    json.dump(counts, open(os.path.join(d, "summary_counts_v4.json"), "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()

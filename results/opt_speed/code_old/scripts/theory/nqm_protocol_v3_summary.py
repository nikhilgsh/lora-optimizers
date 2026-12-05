"""Summarize results/nqm_protocol/results_v3.json (scripts/theory/nqm_protocol_v3.py) into summary_v3.txt.

Pairs (strong, weak): oracle (H5, H25), realistic (g5 whitening, m25 DiMuon). For each momentum variant:
  rel(B) = (L*(strong,B) - L*(weak,B)) / L*(weak,B);  shrink = rel(128) > rel(16) + 0.01;
  erased = rel(16) < -0.01 and rel(128) > rel(16)/4;  Bc(x) = smallest B with L*(x,B) >= 1.1 L*(x,16);
  smallerBc = Bc(strong) < Bc(weak).
Momentum sensitivity (LLM/toy section 5 fact): D(x,B) = (L*(x, beta1=0.5) - L*(x, beta1=0.9)) / L*(x, beta1=0.9),
same momentum type (hb or nag). LLM pattern at B128 = D(strong,128) > +0.005 and D(weak,128) <= +0.005.

    python scripts/theory/nqm_protocol_v3_summary.py results/nqm_protocol
"""
import json
import os
import sys

import numpy as np

PAIRS = [("oracle", "H5", "H25"), ("realistic", "g5", "m25")]


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results/nqm_protocol"
    R = json.load(open(os.path.join(d, "results_v3.json")))
    arms, moms, Bs = R["arms"], R["moms"], R["BS"]
    lines = [__doc__.split("    python")[0].strip(), ""]
    P = lines.append

    def L(r, B, arm, mom):
        return r["L"][str(B)][arms.index(arm)][moms.index(mom)]

    def bc(r, arm, mom):
        for B in Bs:
            if L(r, B, arm, mom) >= 1.1 * L(r, 16, arm, mom):
                return B
        return 2048

    counts = {}
    P("== 1. Gain vs batch: counts over cells ==")
    groups = sorted({(r["q"], r["norm"]) for r in R["runs"]})
    for q, nm in groups:
        rs = [r for r in R["runs"] if r["q"] == q and r["norm"] == nm]
        for pn, s, w in PAIRS:
            for mo in moms:
                c = dict(cells=len(rs), ahead16=0, shrink=0, erased=0, smallerBc=0)
                for r in rs:
                    rel16 = (L(r, 16, s, mo) - L(r, 16, w, mo)) / L(r, 16, w, mo)
                    rel128 = (L(r, 128, s, mo) - L(r, 128, w, mo)) / L(r, 128, w, mo)
                    c["ahead16"] += rel16 < -0.01
                    c["shrink"] += rel128 > rel16 + 0.01
                    c["erased"] += rel16 < -0.01 and rel128 > rel16 / 4
                    c["smallerBc"] += bc(r, s, mo) < bc(r, w, mo)
                counts[f"q={q:g} norm={nm} {pn} {mo}"] = c
                P(f"q={q:<4g} norm={str(nm):5s} {pn:9s} {mo:7s} " + "  ".join(f"{k}={v}" for k, v in c.items()))
    P("\n== 2. Momentum sensitivity D = (L*(b1=0.5) - L*(b1=0.9)) / L*(b1=0.9), at B16 / B128 ==")
    P("counts of the LLM pattern at B128 (D(strong) > +0.005 and D(weak) <= +0.005):")
    for q, nm in groups:
        rs = [r for r in R["runs"] if r["q"] == q and r["norm"] == nm]
        for pn, s, w in PAIRS:
            for ty in ("hb", "nag"):
                n_pat = 0
                for r in rs:
                    Ds = (L(r, 128, s, f"{ty}0.5") - L(r, 128, s, f"{ty}0.9")) / L(r, 128, s, f"{ty}0.9")
                    Dw = (L(r, 128, w, f"{ty}0.5") - L(r, 128, w, f"{ty}0.9")) / L(r, 128, w, f"{ty}0.9")
                    n_pat += Ds > 0.005 and Dw <= 0.005
                counts[f"q={q:g} norm={nm} {pn} {ty} llm_pattern"] = n_pat
                P(f"   q={q:<4g} norm={str(nm):5s} {pn:9s} {ty:3s}: {n_pat}/{len(rs)}")
    P("\nper cell (nag): D(arm) at B16 / B128 for H25 H5 g5 m25")
    for r in R["runs"]:
        cell = f"a={r['a']:g} beta={r['beta']:g} B0={r['B0']:g} q={r['q']:g} T16={r['T16']} norm={r['norm']}"
        parts = []
        for arm in arms:
            D = [(L(r, B, arm, "nag0.5") - L(r, B, arm, "nag0.9")) / L(r, B, arm, "nag0.9") for B in (16, 128)]
            parts.append(f"{arm} {D[0]:+.3f}/{D[1]:+.3f}")
        P(f"{cell:58s} " + "  ".join(parts))
    P("\n== 3. Realistic and oracle pair per cell, nag0.9 (production momentum): rel16 rel128 | L* at B16, B128 ==")
    for r in R["runs"]:
        cell = f"a={r['a']:g} beta={r['beta']:g} B0={r['B0']:g} q={r['q']:g} T16={r['T16']} norm={r['norm']}"
        out = []
        for pn, s, w in PAIRS:
            rel = [(L(r, B, s, "nag0.9") - L(r, B, w, "nag0.9")) / L(r, B, w, "nag0.9") for B in (16, 128)]
            out.append(f"{pn} {rel[0]:+.3f} {rel[1]:+.3f} ({s} {L(r, 16, s, 'nag0.9'):.4f}->{L(r, 128, s, 'nag0.9'):.4f}, "
                       f"{w} {L(r, 16, w, 'nag0.9'):.4f}->{L(r, 128, w, 'nag0.9'):.4f})")
        P(f"{cell:58s} " + " | ".join(out))
    P("\n== 4. Bias / variance split of L*(strong) - L*(weak), nag0.9, by curvature band, q=1, T16=3000, unnormalized ==")
    for r in R["runs"]:
        if r["q"] != 1 or r["T16"] != 3000 or r["norm"]:
            continue
        h = np.array(R["bins_h"][f"{r['a']}:{r['beta']}"])
        mi = moms.index("nag0.9")
        for pn, s, w in PAIRS:
            for B in ("16", "128"):
                sp = r["split"][B]
                rows = []
                for hi, lo in ((1, 1e-1), (1e-1, 1e-2), (1e-2, 1e-3), (1e-3, 0)):
                    sel = (h <= hi) & (h > lo)
                    db = np.sum(np.array(sp["bias"][arms.index(s)][mi])[sel] - np.array(sp["bias"][arms.index(w)][mi])[sel])
                    dv = np.sum(np.array(sp["var"][arms.index(s)][mi])[sel] - np.array(sp["var"][arms.index(w)][mi])[sel])
                    rows.append(f"h({lo:g},{hi:g}]: bias {db:+.2e} var {dv:+.2e}")
                P(f"a={r['a']:g} beta={r['beta']:g} B0={r['B0']:g} {pn:9s} B={B:>3s} " + "  ".join(rows))
    txt = "\n".join(lines)
    open(os.path.join(d, "summary_v3.txt"), "w").write(txt + "\n")
    json.dump(counts, open(os.path.join(d, "summary_counts_v3.json"), "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()

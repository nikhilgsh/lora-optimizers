"""Summarize results/nqm_protocol/results_v2.json (scripts/theory/nqm_protocol_v2.py) into summary_v2.txt.

Per pair (strong, weak) of arms, protocol A (fixed tokens, linear decay, lr tuned per arm and batch):
  rel(B)  = (L*(strong,B) - L*(weak,B)) / L*(weak,B)       (< 0: strong ahead)
  shrink  = rel(128) > rel(16) + 0.01                      (strong's advantage smaller at B=128)
  erased  = rel(16) < -0.01 and rel(128) > rel(16) / 4      (at least 3/4 of the B=16 advantage gone at B=128)
  pen(x)  = (L*(x,128) - L*(x,16)) / L*(x,16)
  Bc(x)   = smallest B in 16..1024 with L*(x,B) >= 1.1 L*(x,16) ('>1024' if none)   (protocol-A critical batch)
  smallerBc = Bc(strong) < Bc(weak)

    python scripts/theory/nqm_protocol_v2_summary.py results/nqm_protocol
"""
import json
import os
import sys

import numpy as np

PAIRS = [("oracle", "H5", "H25"), ("realistic", "g5", "m25"), ("g_only", "g5", "g25"), ("m_only", "m5", "m25")]


def bc(L, i, Bs):
    for B in Bs:
        if L[str(B)][i] >= 1.1 * L["16"][i]:
            return B
    return 2048


def pair_stats(rec, names, Bs):
    L = rec["L"]
    out = {}
    for pn, s, w in PAIRS:
        i, j = names.index(s), names.index(w)
        rel = {B: (L[B][i] - L[B][j]) / L[B][j] for B in L}
        pen = [(L["128"][k] - L["16"][k]) / L["16"][k] for k in (i, j)]
        bci, bcj = bc(L, i, Bs), bc(L, j, Bs)
        out[pn] = dict(rel=rel, pen=pen, bc=(bci, bcj), shrink=rel["128"] > rel["16"] + 0.01,
                       erased=rel["16"] < -0.01 and rel["128"] > rel["16"] / 4, smallerBc=bci < bcj)
    return out


def band_rows(h, split, s, w):
    h = np.array(h)
    rows = []
    for hi, lo in ((1, 1e-1), (1e-1, 1e-2), (1e-2, 1e-3), (1e-3, 0)):
        sel = (h <= hi) & (h > lo)
        db = np.sum(np.array(split[s]["bias"])[sel]) - np.sum(np.array(split[w]["bias"])[sel])
        dv = np.sum(np.array(split[s]["var"])[sel]) - np.sum(np.array(split[w]["var"])[sel])
        rows.append(f"h({lo:g},{hi:g}]: bias {db:+.2e} var {dv:+.2e}")
    return "  ".join(rows)


def fmt_bc(b):
    return ">1024" if b > 1024 else str(b)


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results/nqm_protocol"
    R = json.load(open(os.path.join(d, "results_v2.json")))
    names, Bs = R["arms"], R["BS"]
    lines = [__doc__.split("    python")[0].strip(), ""]
    P = lines.append
    counts = {}
    P("== 1. MF (exact for oracle arms, mean-field conditioner for estimated arms): counts over cells ==")
    for q in sorted({r["q"] for r in R["mf"]}):
        rs = [r for r in R["mf"] if r["q"] == q]
        for pn, s, w in PAIRS:
            st = [pair_stats(r, names, Bs)[pn] for r in rs]
            c = dict(cells=len(st), strong_ahead_B16=sum(x["rel"]["16"] < -0.01 for x in st),
                     shrink=sum(x["shrink"] for x in st), erased=sum(x["erased"] for x in st),
                     smallerBc=sum(x["smallerBc"] for x in st),
                     pen_strong_gt_weak=sum(x["pen"][0] > x["pen"][1] + 0.01 for x in st))
            counts[f"q={q:g} {pn}"] = c
            P(f"q={q:<4g} {pn:9s} ({s} vs {w}): " + "  ".join(f"{k}={v}" for k, v in c.items()))
    P("\n== 2. MF per cell: rel(16) rel(128) rel(1024) | pen(strong) pen(weak) | Bc(strong) Bc(weak) [flags] ==")
    for r in R["mf"]:
        ps = pair_stats(r, names, Bs)
        cell = f"a={r['a']:g} beta={r['beta']:g} B0={r['B0']:g} q={r['q']:g} T16={r['T16']}"
        for pn, s, w in PAIRS:
            x = ps[pn]
            flags = ",".join(k for k in ("shrink", "erased", "smallerBc") if x[k])
            P(f"{cell:44s} {pn:9s} {x['rel']['16']:+7.3f} {x['rel']['128']:+7.3f} {x['rel']['1024']:+7.3f} | "
              f"{x['pen'][0]:+7.3f} {x['pen'][1]:+7.3f} | {fmt_bc(x['bc'][0]):>5s} {fmt_bc(x['bc'][1]):>5s} {flags}")
    P("\n== 3. Monte Carlo (seeds per mode = see script; lr ladder around the MF optimum), T16 = 3000 ==")
    for r in R["mc"]:
        cell = f"a={r['a']:g} beta={r['beta']:g} B0={r['B0']:g} q={r['q']:g}"
        P(cell)
        for B in r["L"]:
            P(f"   B={B:>4s} " + " ".join(f"{n}={L:.4f}±{se:.4f}{'(' + e + ')' if e else ''}"
                                         for n, L, se, e in zip(names, r["L"][B], r["se"][B], r["edge"][B])))
        mcB = [int(b) for b in r["L"]]
        for pn, s, w in PAIRS:
            i, j = names.index(s), names.index(w)
            rel = {B: (r["L"][B][i] - r["L"][B][j]) / r["L"][B][j] for B in r["L"]}
            pse = {B: r["pair_se"][B][pn] / r["L"][B][j] for B in r["L"]}
            pen = [(r["L"]["128"][k] - r["L"]["16"][k]) / r["L"]["16"][k] for k in (i, j)]
            P(f"   {pn:9s} rel " + " ".join(f"B{B}:{rel[B]:+.3f}±{pse[B]:.3f}" for B in r["L"]) +
              f" | pen {s} {pen[0]:+.3f} {w} {pen[1]:+.3f} | MC-vs-MF L*({s},128) {r['L']['128'][i]:.4f} vs "
              f"{r['L_mf']['128'][i]:.4f}")
    P("\n== 4. Mode split of L*(strong) - L*(weak) by curvature band (bias = h(E theta)^2/2, var = h Var theta/2) ==")
    for r in R["mc"]:
        h = R["bins_h"][f"{r['a']}:{r['beta']}"]
        cell = f"MC a={r['a']:g} beta={r['beta']:g} B0={r['B0']:g} q={r['q']:g}"
        for pn, s, w in PAIRS[:2]:
            for B in ("16", "128"):
                P(f"{cell} {pn:9s} B={B:>3s} " + band_rows(h, r["split"][B], s, w))
    txt = "\n".join(lines)
    open(os.path.join(d, "summary_v2.txt"), "w").write(txt + "\n")
    json.dump(counts, open(os.path.join(d, "summary_counts_v2.json"), "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()

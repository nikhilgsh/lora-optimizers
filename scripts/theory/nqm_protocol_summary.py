"""Summarize results/nqm_protocol/results.json (written by scripts/theory/nqm_protocol.py) into summary.txt.

Quantities (L* = tuned final expected excess loss, sum_i z0_i = 1 at init):
  gain(B)  = L*(p=0.5, B) - L*(p=0.25, B)        (< 0: whitening ahead)
  rel(B)   = gain(B) / L*(p=0.25, B)
  pen(p)   = (L*(p, 128) - L*(p, 16)) / L*(p, 16)
  x(p)     = ln(eta*(128) / eta*(16)) / ln 8       (lr exponent; 'c' = an optimum at the stability cap)
  shrink   = rel(128) > rel(16) + 0.01, i.e. whitening's relative advantage is smaller at B=128 (our LLM fact)
Protocol B: S(B, p) = min steps to reach target (target = protocol-C L* of p=0.25 at B=16, same N);
  B_crit(p) = smallest B with S(B) * B >= 2 * S(1) (token efficiency halved).

    python scripts/theory/nqm_protocol_summary.py results/nqm_protocol
"""
import json
import math
import os
import sys

import numpy as np

PROTS = [("A", "fixed tokens, linear decay (ours)"), ("C", "fixed tokens, constant lr"),
         ("D", "fixed steps T=N/16, linear decay"), ("E", "fixed steps T=N/16, constant lr"),
         ("An", "A with step norm fixed (mean-field)"), ("Ae", "A with gradient-energy conditioner (extension)"),
         ("Ce", "C with gradient-energy conditioner (extension)")]


def cellname(r):
    return f"a={r['a']:g} beta={r['beta']:g} B0={r['B0']:g} T16={r['T16']}"


def stats(prot, lrs_top):
    out = {}
    for B in ("16", "128", "1024"):
        if B not in prot:
            return None
    L = {B: [x["L"] for x in v] for B, v in prot.items()}
    g = {B: L[B][2] - L[B][1] for B in L}
    rel = {B: g[B] / L[B][1] for B in L}
    pen = [(L["128"][i] - L["16"][i]) / L["16"][i] for i in range(3)]
    x = []
    for i in range(3):
        a, b = prot["16"][i], prot["128"][i]
        lo_edge = (a["edge"] and a["j"] == 0) or (b["edge"] and b["j"] == 0)
        cap = b["edge"] and b["j"] > 0
        x.append((math.log(b["lr"] / a["lr"]) / math.log(8), "c" if cap else ("LOW" if lo_edge else "")))
    out.update(L=L, gain=g, rel=rel, pen=pen, x=x, shrink=rel["128"] > rel["16"] + 0.01)
    out["low_edge"] = any(x["edge"] and x["j"] == 0 for v in prot.values() for x in v)
    return out


def bcrit(steps, i):
    s1 = steps["1"][i]
    for B in sorted(steps, key=int):
        if steps[B][i] * int(B) >= 2 * s1:
            return int(B)
    return None


def band_split(r, key, B):
    """Per curvature band (bins grouped by h): L*(0.5) - L*(0.25), split into bias and noise."""
    h = np.array(r["bins_h"])
    m = r[key][B]
    edges = [1, 1e-1, 1e-2, 1e-3, 0]
    rows = []
    for hi, lo in zip(edges[:-1], edges[1:]):
        sel = (h <= hi) & (h > lo)
        d_b = np.sum(np.array(m["0.5"]["bias"])[sel]) - np.sum(np.array(m["0.25"]["bias"])[sel])
        d_n = np.sum(np.array(m["0.5"]["noise"])[sel]) - np.sum(np.array(m["0.25"]["noise"])[sel])
        rows.append((f"h in ({lo:g},{hi:g}]", d_b, d_n))
    return rows


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else "results/nqm_protocol"
    tag = sys.argv[2] if len(sys.argv) > 2 else "results"
    R = json.load(open(os.path.join(d, tag + ".json")))
    res = R["results"]
    lines = []
    P = lines.append
    P(f"NQM under several protocols. d={R['d']} modes, {R['bins']} bins, {len(R['lrs'])}-point lr grid. "
      f"p=0 SGD, 0.25 ~DiMuon, 0.5 whitening.")
    P(__doc__.split("Quantities")[1].split("    python")[0].rstrip())
    summ = {}
    # ---------------- shrink counts per protocol
    P("\n== 1. Does whitening's advantage over p=0.25 shrink from B=16 to B=128? (count of cells) ==")
    for key, desc in PROTS:
        cells = [(r, stats(r[key], None)) for r in res if r.get(key)]
        cells = [(r, s) for r, s in cells if s]
        if not cells:
            continue
        n_shr = sum(s["shrink"] for _, s in cells)
        n_win16 = sum(s["gain"]["16"] < 0 for _, s in cells)
        n_lo = sum(s["low_edge"] for _, s in cells)
        pen_order = sum(s["pen"][2] > s["pen"][1] for _, s in cells)
        x_order = sum(s["x"][2][0] < s["x"][1][0] for _, s in cells)
        P(f"{key:3s} {desc:48s} cells={len(cells):3d}  whitening ahead at B16: {n_win16:3d}  "
          f"advantage shrinks: {n_shr:3d}  pen(0.5)>pen(0.25): {pen_order:3d}  x(0.5)<x(0.25): {x_order:3d}  "
          f"low-edge optima: {n_lo}")
        summ[key] = dict(cells=len(cells), whitening_ahead_B16=n_win16, shrink=n_shr, pen_order=pen_order,
                         x_order=x_order, low_edge=n_lo,
                         shrink_cells=[cellname(r) for r, s in cells if s["shrink"]])
        for r, s in cells:
            if s["shrink"]:
                P(f"     shrink: {cellname(r)}  rel16={s['rel']['16']:+.3f} rel128={s['rel']['128']:+.3f}")
    # ---------------- per-cell tables for A, C, An, Ae
    for key in ("A", "C", "D", "An", "Ae"):
        P(f"\n== 2.{key}: per cell ==")
        P(f"{'cell':40s} {'L*(.25,16)':>10s} {'gain16':>9s} {'rel16':>7s} {'gain128':>9s} {'rel128':>7s} "
          f"{'rel1024':>7s} | pen(0) pen(.25) pen(.5) | x(0) x(.25) x(.5)")
        for r in res:
            if not r.get(key):
                continue
            s = stats(r[key], None)
            if not s:
                continue
            xs = " ".join(f"{v:5.2f}{f:1s}" for v, f in s["x"])
            P(f"{cellname(r):40s} {s['L']['16'][1]:10.4g} {s['gain']['16']:+9.2e} {s['rel']['16']:+7.3f} "
              f"{s['gain']['128']:+9.2e} {s['rel']['128']:+7.3f} {s['rel']['1024']:+7.3f} | "
              f"{s['pen'][0]:+6.2f} {s['pen'][1]:+7.3f} {s['pen'][2]:+7.3f} | {xs}")
    # ---------------- protocol B
    P("\n== 3.B: NQM protocol, constant lr, steps to target; S(0.5)/S(0.25) by batch and B_crit ==")
    P(f"{'cell':40s} {'target':>9s} | S5/S25 at B=1,16,128,1024,65536 | B_crit(0,.25,.5)")
    for r in res:
        st = r["B"]["steps"]
        ratio = [st[str(B)][2] / st[str(B)][1] if math.isfinite(st[str(B)][1]) else float("nan")
                 for B in (1, 16, 128, 1024, 65536)]
        bc = [bcrit(st, i) for i in range(3)]
        P(f"{cellname(r):40s} {r['B']['target']:9.3g} | " + " ".join(f"{x:5.2f}" for x in ratio) + f" | {bc}")
    # ---------------- mechanism: band split for A and Ae at one representative cell per (a, beta, B0), T16=9000
    P("\n== 4. Mechanism: L*(0.5)-L*(0.25) by curvature band, split into bias (signal left) and noise, at each "
      "arm's tuned lr; T16 = 9000 ==")
    for r in res:
        if r["T16"] != max(x["T16"] for x in res):
            continue
        for key in ("modes", "modes_e"):
            P(f"{cellname(r)}  [{'A' if key == 'modes' else 'Ae'}]")
            for B in ("16", "128"):
                rows = band_split(r, key, B)
                P(f"   B={B:4s} " + "  ".join(f"{n}: bias {b:+.2e} noise {nz:+.2e}" for n, b, nz in rows))
    txt = "\n".join(lines)
    open(os.path.join(d, "summary.txt" if tag == "results" else f"summary_{tag}.txt"), "w").write(txt + "\n")
    json.dump(summ, open(os.path.join(d, "summary_counts.json" if tag == "results" else f"summary_counts_{tag}.json"), "w"), indent=1)
    print(txt)


if __name__ == "__main__":
    main()

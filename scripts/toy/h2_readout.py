"""Gate readout for `toy.py nonlinear_h2` runs against the Qwen2.5-0.5B PoLoRA targets.
Per rank: eta*, S* (vertex of final loss in log Sbar), Lmin, learned fraction 1 - Lmin/L0;
t*(eta) = t*_slope = -(slope - b)/(2b) (as e4d_probe_variance.txt), interpolated in log eta at eta*/4, eta*, 4 eta*, 16 eta*;
mono = t* non-increasing (tol 0.03) over grid rates in [eta*/2, 8 eta*]; |f1|/b at eta* (f1 = a + b, mean per-step loss change);
p = slope of log b vs log Sbar over grid rates in [eta*/2, 8 eta*] (as valid_gate.py) with b > 0 (real: 1.23 r16, 1.35 r256).
Cross-rank (last/first rank): S* ratio (real 0.78), g = (S*/eta*) ratio (real ~1.8), Lmin ratio (real ~0.98).
Usage: python h2_readout.py <file.json> [...]"""
import json, sys
import numpy as np


def row(lrs, v):
    L = np.array(v["loss"], float); ok = np.isfinite(L)
    es, Ss = v["eta_star"], v["S_star"]; le = np.log(lrs)
    ts = np.array(v["tstar_slope"], float); tp = np.array(v["tstar_probe"], float)
    b = np.array(v["b"], float); Sb = np.array(v["Sbar"], float); f1 = np.array(v["f1"], float)
    I = lambda y, e: float(np.interp(np.log(e), le[ok], y[ok]))
    w = ok & (lrs >= es / 2 * 0.999) & (lrs <= 8 * es * 1.001)
    wb = w & (b > 0)
    p = np.polyfit(np.log(Sb[wb]), np.log(b[wb]), 1)[0] if wb.sum() >= 3 else np.nan
    tw = ts[w]; mono = bool(np.all(np.diff(tw) <= 0.03))
    ib = v["i_best"]
    return dict(eta=es, S=Ss, L=v["Lmin"], frac=1 - v["Lmin"] / v["L0"], t4=I(ts, es / 4), t1=I(ts, es), t1p=I(tp, es),
                tx4=I(ts, 4 * es), tx16=I(ts, 16 * es), mono=mono, f1b=abs(f1[ib]) / b[ib], p=p, edge=v["edge"],
                nw=int(wb.sum()), g=Ss / es)


def main():
    for f in sys.argv[1:]:
        j = json.load(open(f)); lrs = np.array(j["lrs"]); rs = sorted(j["res"], key=int); R = {}
        a = j["args"]
        print(f"== {f.split('/')[-1]}  arch={a['arch']} act={a.get('act')} loss={a['loss']} opt={a['opt']} w0={a['w0']} "
              f"vscale={a['vscale']} dnorm={a['dnorm']} batch={a['batch']} seed={a['seed']}")
        print("   r   eta*      S*        Lmin     learned | t*(eta*/4) t*(eta*) [probe] t*(4eta*) t*(16eta*) mono | |f1|/b  p(b~S^p) n")
        for r in rs:
            R[r] = x = row(lrs, j["res"][r])
            print(f"  {r:>3} {x['eta']:.3g} {x['S']:.4g} {x['L']:.5g} {x['frac']:.3f} | {x['t4']:.2f} {x['t1']:.2f} [{x['t1p']:.2f}] "
                  f"{x['tx4']:.2f} {x['tx16']:.2f} {'Y' if x['mono'] else 'N'} | {x['f1b']:.3f} {x['p']:.2f} {x['nw']}{' EDGE' if x['edge'] else ''}")
        if len(rs) >= 2:
            lo, hi = R[rs[0]], R[rs[-1]]
            r1 = all(0.5 < R[r]["t1"] <= 0.75 and R[r]["mono"] for r in rs)
            r2 = all(1.0 <= R[r]["p"] <= 1.6 for r in rs)
            print(f"  ratios r{rs[-1]}/r{rs[0]}: S* {hi['S'] / lo['S']:.2f} (real 0.78)  g {hi['g'] / lo['g']:.2f} (real ~1.8)  "
                  f"Lmin {hi['L'] / lo['L']:.3f} (real ~0.98)   R1 {'PASS' if r1 else 'FAIL'}  R2 {'PASS' if r2 else 'FAIL'}")


if __name__ == "__main__":
    main()

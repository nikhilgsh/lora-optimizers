"""FD rule table: c_FD = 0.1 + ρ_k/τ̄ (raw, whitened) vs the step-error sweep's c_e* (c_t = 0.1, same side, k, est).
usage: python fd_summary.py <fd_dir> <ksweep_dir>"""
import glob
import json
import os
import sys

import numpy as np

sys.argv, _argv = sys.argv[:2], sys.argv     # foam_summary reads argv[1] as its dense dir; give it an empty listing
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling script, not a package (results/ dir)
fd_dir, ks_dir = _argv[1], _argv[2]


def sweep_cstar(ks_dir, ct="0.1"):
    out = {}
    for f in glob.glob(os.path.join(ks_dir, "model.*.json")):
        r = json.load(open(f))
        for est in ("emu", "fa20"):
            for k in {x["k"] for x in r["rows"]}:
                X = sorted([x for x in r["rows"] if x["est"] == est and x["k"] == k], key=lambda x: x["c_e"])
                ce = np.array([x["c_e"] for x in X])
                e = np.array([x["scores"][ct]["err"] if x["pd"] else np.nan for x in X])
                if np.all(np.isnan(e)):
                    continue
                i = int(np.nanargmin(e))
                c = ce[i]
                if 0 < i < len(ce) - 1 and not np.isnan(e[i - 1]) and not np.isnan(e[i + 1]):
                    xs = np.log(ce[i - 1:i + 2])
                    a, b, _ = np.polyfit(xs, e[i - 1:i + 2], 2)
                    if a > 0:
                        c = float(np.exp(np.clip(-b / (2 * a), xs[0], xs[-1])))
                out[(r["side"], est, k)] = c
    return out


F = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(fd_dir, "model.*.json")))]
cs = sweep_cstar(ks_dir)
print("| d | k | ρ_k/τ̄ raw | ρ_k/τ̄ whitened | c_FD raw | c_FD white | est | c_e* | c_FD,raw/c_e* [q25,q75] | c_FD,white/c_e* [q25,q75] | n |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for w in sorted({r["d"] for r in F}):
    for k in (64, 128, 256, 512, 1024):
        R = [r for r in F if r["d"] == w and str(k) in r["raw"]]
        if not R:
            continue
        raw = np.array([r["raw"][str(k)] for r in R])
        wh = np.array([r["white"][str(k)] for r in R])
        for est in ("emu", "fa20"):
            ref = np.array([cs.get((r["side"], est, k), np.nan) for r in R])
            ok = ~np.isnan(ref)
            if not ok.any():
                continue
            q = lambda v: f"{np.median(v):.2f} [{np.quantile(v, .25):.2f}, {np.quantile(v, .75):.2f}]"
            print(f"| {w} | {k} | {np.median(raw):.3f} | {np.median(wh):.3f} | {0.1 + np.median(raw):.3f} | "
                  f"{0.1 + np.median(wh):.3f} | {est} | {np.median(ref[ok]):.3f} | {q((0.1 + raw[ok]) / ref[ok])} | "
                  f"{q((0.1 + wh[ok]) / ref[ok])} | {ok.sum()} |")

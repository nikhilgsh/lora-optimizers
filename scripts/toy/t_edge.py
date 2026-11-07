"""T_edge(eta): first eval T at which window-mean t* = -a/(2b) <= 0.6, per rank and lr, from cenorm2 result JSONs.
Prints, per file group, T_edge vs eta and vs x = eta * lam_max(A Sigma_x A^T) at that eval, plus eta*_T per horizon,
and a cross-rank collapse statistic: for each T level, the spread (max/min across ranks) of the median eta and median x."""
import json, sys, numpy as np
from collections import defaultdict
TH = 0.6
def load(files):
    rows = []                      # (rank, lr, T_edge, x_at_edge, {T: loss})
    best = defaultdict(dict)       # rank -> T -> grid-best lr
    for f in files:
        d = json.load(open(f)); lrs = np.array(d["lrs"])
        for r, res in d["res"].items():
            Ts = sorted(res, key=int)
            for T in Ts:
                L = np.array(res[T]["loss"], float); best[int(r)][int(T)] = lrs[int(np.nanargmin(L))]
            for i, lr in enumerate(lrs):
                te = xe = None
                for T in Ts:
                    ts = res[T]["t_star"][i]
                    if ts is not None and np.isfinite(ts) and ts <= TH:
                        te = int(T); lm = res[T].get("lam_max_ASA", [None] * len(lrs))[i]
                        xe = lr * lm if lm is not None and np.isfinite(lm) else None; break
                rows.append((int(r), lr, te, xe))
    return rows, best
for name in sys.argv[1:]:
    group, files = name.split("=", 1); files = files.split(",")
    rows, best = load(files)
    print(f"== {group}")
    ranks = sorted({r for r, *_ in rows})
    for r in ranks:
        s = " ".join(f"{lr:.2g}:{te if te else '-'}" + (f"(x={xe:.3g})" if xe else "") for rr, lr, te, xe in rows if rr == r)
        print(f"  r{r} eta:T_edge  {s}")
        print(f"  r{r} eta*_T: " + " ".join(f"T{T}:{lr:.3g}" for T, lr in sorted(best[r].items())))
        # (a) T_edge at eta*_T
        lr2te = {lr: te for rr, lr, te, xe in rows if rr == r}
        print(f"  r{r} (a) T_edge(eta*_T): " + " ".join(f"T{T}->{lr2te.get(lr)}" for T, lr in sorted(best[r].items())))
    Tlev = sorted({te for _, _, te, _ in rows if te})
    for T in Tlev:
        me = {r: np.median([lr for rr, lr, te, _ in rows if rr == r and te == T]) for r in ranks if any(rr == r and te == T for rr, _, te, _ in rows)}
        mx = {r: np.median([xe for rr, _, te, xe in rows if rr == r and te == T and xe]) for r in ranks if any(rr == r and te == T and xe for rr, _, te, xe in rows)}
        if len(me) >= 2:
            sp = lambda m: max(m.values()) / min(m.values()) if m else float("nan")
            print(f"  T_edge={T}: ranks {sorted(me)}  spread eta x{sp(me):.2f}   spread eta*lam_max x{sp(mx):.2f}  (median x per rank: " + ", ".join(f"r{r}:{v:.3g}" for r, v in sorted(mx.items())) + ")")

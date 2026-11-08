"""Predicted (--meanflow, spectra-only, no loss data) vs measured (stochastic toy ladder) eta*, S*, L_min, t*(eta*) per rank.
Prediction and measurement use the same instance (seed, d, alpha, xalpha, noise, batch, beta1). Ladders split into chunks
(--lr_min/--lr_max/--n_lr subsets) are merged by rate before the vertex is taken (same vertex rule as mse_lora_toy.py).
Usage: python valid_mpl.py --pred mf1.json [mf2.json ...] --meas toy1.json [toy2.json ...] [--T 2000]"""
import argparse, json
import numpy as np


def vertex(x, y, i):
    if not 0 < i < len(x) - 1 or not np.all(np.isfinite(y[i - 1:i + 2])):
        return float(x[i]), True
    c = np.polyfit(np.log(x[i - 1:i + 2]), y[i - 1:i + 2], 2)
    return (float(np.exp(-c[1] / (2 * c[0]))) if c[0] > 0 else float(x[i])), False


def merge(files, T):
    """rank -> dict of arrays over the merged, sorted rate ladder"""
    out = {}
    for f in files:
        j = json.load(open(f))
        for r, rr in j["res"].items():
            v = rr[str(T)]; o = out.setdefault(int(r), {"lr": [], "loss": [], "Sbar": [], "tstar": [], "L_mean": [], "N_B": [], "N_A": []})
            o["lr"] += j["lrs"]; o["loss"] += v["loss"]; o["Sbar"] += v["Sbar"]
            if "tstar_pred" in v:
                o["tstar"] += v["tstar_pred"]
            elif "pq" in v:
                pq = v["pq"]; K = pq["keys"]; s = np.array(pq["sum"])[:, 5:10].sum(1)
                o["tstar"] += list(s[:, K.index("P")] / (2 * s[:, K.index("Q")]))
            else:
                o["tstar"] += [np.nan] * len(j["lrs"])
            for k in ("L_mean", "N_B", "N_A"):
                o[k] += v.get(k, [np.nan] * len(j["lrs"]))
    for o in out.values():
        idx = np.argsort(o["lr"])
        for k in o:
            o[k] = np.array(o[k], dtype=float)[idx]
    return out


def summary(o):
    L = o["loss"]; ok = np.isfinite(L); i = int(np.nanargmin(np.where(ok, L, np.inf)))
    S, e1 = vertex(o["Sbar"], L, i); eta, e2 = vertex(o["lr"], L, i)
    t = float(np.interp(np.log(eta), np.log(o["lr"][ok]), o["tstar"][ok])) if np.isfinite(o["tstar"]).any() else np.nan
    return dict(eta=eta, S=S, L=float(L[i]), t=t, edge=e1 or e2, i=i)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--pred", nargs="+"); p.add_argument("--meas", nargs="+"); p.add_argument("--T", type=int, default=2000)
    a = p.parse_args(); P, M = merge(a.pred, a.T), merge(a.meas, a.T); res = {}
    print("  rank | eta*_pred eta*_meas | S*_pred  S*_meas  ratio | Lmin_pred Lmin_meas | t*_pred t*_meas | at eta*_pred: L_mean N_B N_A")
    for r in sorted(set(P) & set(M)):
        sp, sm = summary(P[r]), summary(M[r]); i = sp["i"]
        res[r] = dict(pred=sp, meas=sm)
        print(f"  {r:>4} | {sp['eta']:.3g}   {sm['eta']:.3g}   | {sp['S']:.3e} {sm['S']:.3e} {sp['S'] / sm['S']:.2f} | {sp['L']:.4f}    {sm['L']:.4f}"
              f"    | {sp['t']:.2f}    {sm['t']:.2f}   | {P[r]['L_mean'][i]:.4f} {P[r]['N_B'][i]:.4f} {P[r]['N_A'][i]:.4f}"
              f"{' EDGE' if sp['edge'] or sm['edge'] else ''}")
    rk = sorted(res)
    if len(rk) >= 2:
        a0, a1 = res[rk[0]], res[rk[-1]]
        print(f"  S* ratio r{rk[-1]}/r{rk[0]}: pred {a1['pred']['S'] / a0['pred']['S']:.2f}  meas {a1['meas']['S'] / a0['meas']['S']:.2f}"
              f" | eta* ratio: pred {a1['pred']['eta'] / a0['pred']['eta']:.2f}  meas {a1['meas']['eta'] / a0['meas']['eta']:.2f}")
    return res


if __name__ == "__main__":
    main()

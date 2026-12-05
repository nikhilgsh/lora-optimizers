"""FSL with a power clock for progress (auto-lr docs/notes/cf_mpl.md §4): does it fix the PoLoRA fit?

Same data as schedule_fsl_gap.py (Adam rate = nominal lr, PoLoRA rate = realized merged step S).
Model, per optimizer; a = 1 recovers lora_playground.fsl_fit:
    progress clock  P_k = sum_{j<=k} r_j^a          (a < 1: progress per unit rate falls at high rate)
    noise clock     t_k = sum_{j<=k} r_j
    L_k = L_inf + C1 (B1 + P_k)^(-a1) + C2 sum_j (B2 + t_k - t_j)^(-a2) r_j^2
Fit: Huber (delta 1e-3) on log loss, eval points >= 500, multistart. Reports per-run error, the held-out
PoLoRA 6000/7000/8000-step cosine finals, and the best warmup-stable-decay schedule per optimizer.

    python scripts/analysis/schedule_fsl_powerclock.py      # from the repo root
"""
import importlib.util
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

_spec = importlib.util.spec_from_file_location("schedule_fsl_gap", Path(__file__).with_name("schedule_fsl_gap.py"))
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)

BLOCK = 50


def geom(r, ks):
    ks = np.asarray(ks)
    t = np.cumsum(r)
    nb = len(r) // BLOCK
    rb2 = (r[: nb * BLOCK] ** 2).reshape(nb, BLOCK).sum(1)
    ends = (np.arange(nb) + 1) * BLOCK
    tmid = t[ends - BLOCK // 2 - 1]
    mask = ends[None, :] <= ks[:, None]
    lag = np.where(mask, t[ks - 1][:, None] - tmid[None, :], 0.0)
    return r, ks, rb2, mask, lag


def pred(p, g):
    L_inf, lC1, lB1, a1, lC2, lB2, a2, a = p
    r, ks, rb2, mask, lag = g
    P = np.cumsum(r ** a)[ks - 1]
    noise = (mask * (np.exp(lB2) + lag) ** (-a2) * rb2[None, :]).sum(1)
    return L_inf + np.exp(lC1) * (np.exp(lB1) + P) ** (-a1) + np.exp(lC2) * noise


_D = None


def _one(x0):
    def res(p):
        return np.concatenate([np.log(np.maximum(pred(p, g), 1e-6)) - np.log(y) for g, y in _D])
    try:
        out = least_squares(res, x0, loss="huber", f_scale=1e-3, method="trf", max_nfev=600,
                            bounds=([0, -12, -15, 0.01, -15, -15, 0.05, 0.2], [0.6, 4, 12, 3, 30, 12, 4, 1.2]))
        return out.x, float(out.cost)
    except Exception:
        return None


def fit(runs, rate, n_starts=96, jobs=24):
    global _D
    _D = []
    for r in runs:
        ks = sorted(k for k in r["eval"] if k >= 500)
        _D.append((geom(r[rate], ks), np.array([r["eval"][k] for k in ks])))
    scale = np.median([np.mean(r[rate]) for r in runs])
    rng = np.random.default_rng(0)
    lo = np.array([0.0, -6, np.log(scale) - 2, 0.05, -4 - 2 * np.log(scale), np.log(scale) - 2, 0.2, 0.4])
    hi = np.array([0.5, 2, np.log(scale) + 10, 2.0, 4 - 2 * np.log(scale), np.log(scale) + 10, 3.0, 1.1])
    x0s = [np.clip(lo + rng.random(8) * (hi - lo), -14, 29) for _ in range(n_starts)]
    with ProcessPoolExecutor(jobs) as ex:
        outs = [o for o in ex.map(_one, x0s) if o is not None]
    return min(outs, key=lambda o: o[1])[0]


def final(p, r):
    return float(pred(p, geom(r, [len(r)]))[0])


def best_sched(p, n, peaks):
    best = (np.inf, None)
    for pk in peaks:
        cands = [("constant", 0.0, np.full(n, pk))] + [
            (s, f, G.wsd_eta(pk, n, f, s)) for f in np.linspace(0.05, 1, 20) for s in ("linear", "cosine")]
        for s, f, e in cands:
            L = final(p, e)
            if L < best[0]:
                best = (L, (s, float(pk), float(f)))
    return best


def main():
    runs, held = G.load()
    out, fits = {}, {}
    for opt, rs in runs.items():
        rate = G.RATE[opt]
        p = fit(rs, rate)
        fits[opt] = p
        print(f"\n== {opt} ({rate}): clock exponent a = {p[7]:.3f}")
        errs = {}
        for r in rs:
            ks = sorted(k for k in r["eval"] if k >= 500)
            pr = pred(p, geom(r[rate], ks))
            act = np.array([r["eval"][k] for k in ks])
            errs[r["tag"]] = (float(np.sqrt(np.mean((pr - act) ** 2))), float(act[-1]), float(pr[-1]))
            print(f"  {r['tag']:<22} rmse {errs[r['tag']][0]:.4f}  final {act[-1]:.4f} pred {pr[-1]:.4f}")
        out[opt] = dict(params=p.tolist(), runs=errs)
    print("\n== held-out PoLoRA cosine runs (not fitted)")
    out["heldout"] = {}
    for r in held:
        pr, act = final(fits["PoLoRA"], r["S"]), r["eval"][max(r["eval"])]
        out["heldout"][r["tag"]] = (pr, act)
        print(f"  {r['tag']:<28} final {act:.4f} pred {pr:.4f} err {pr - act:+.4f}")
    print("\n== predicted best final loss at 9000 steps (peak inside the visited range)")
    best = {}
    for opt, rs in runs.items():
        peaks = G.peak_grid(rs, G.RATE[opt])
        Lc = min(final(fits[opt], np.full(G.T, pk)) for pk in peaks)
        Lcos = min(final(fits[opt], G.cosine_eta(pk, G.T)) for pk in peaks)
        best[opt] = best_sched(fits[opt], G.T, peaks)
        print(f"  {opt:<7} constant {Lc:.4f} cosine {Lcos:.4f} best WSD {best[opt][0]:.4f} via {best[opt][1]}")
        out[opt]["pred"] = dict(constant=Lc, cosine=Lcos, best=best[opt][0], sched=best[opt][1])
    tgt = best["Adam"][0]
    peaks = G.peak_grid(runs["PoLoRA"], "S")
    cross = next((n for n in range(3000, G.T + 1, 250) if best_sched(fits["PoLoRA"], n, peaks)[0] <= tgt), None)
    print(f"\n== speedup, each at its predicted best schedule: PoLoRA reaches Adam's {tgt:.4f} at N={cross} "
          f"-> {G.T / cross if cross else float('nan'):.2f}x")
    out["speedup"] = dict(target=tgt, steps=cross)
    G.OUT.mkdir(parents=True, exist_ok=True)
    (G.OUT / "fit_powerclock.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()

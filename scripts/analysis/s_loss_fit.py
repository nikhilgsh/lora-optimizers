"""Baseline fits of L[S(.)] on results/s_loss_model/dataset.json (built by s_loss_dataset.py).

Rate = S(t) (realized median merged step), expanded to every step by s_loss_dataset.s_per_step.
Laws: FSL (lora_playground.fsl_fit, Liu et al. 2026 eq. E.1), MPL (autolr.fsl law="mpl", Luo et al. 2025), and
M2 = FSL with progress clock phi = sum v(S_t), v(S) = S(1 - S/(2 S_m)), S_m shared across ranks (joint only).
Variants:
  per-rank : one fit per rank -- FSL via fsl_fit.fit_multistart, MPL via autolr.fsl.fit (library drivers);
  joint    : all ranks at once, shared shape, rank-specific L_inf and progress scale kappa_r
             (lora_playground.s_loss_model.fit_joint).
Objective (all): Huber delta 1e-3 on log loss, eval points >= step 500.
Train: horizon 9000, families constant / cosine / lin0 / wsd50 / warmup_linear / S_replay.
Held out: every horizon < 9000 (cosine ms6000-8000, lin0 ms6000/7500, constant-S, 2000-step replays and
constant runs) and the prescribed-S cosine runs.

Outputs: results/s_loss_model/fits.json (params, per-run predictions) and printed tables:
  1. train RMSE (loss units, eval points >= 500) per variant and rank;
  2. held-out final-loss error (pred - actual) per run and variant;
  3. final-loss residual of every complete run against peak S, family and rank, and whether a function
     of log peak S alone explains it (pooled quadratic in log peak S vs. adding family and rank offsets).

    python scripts/analysis/s_loss_fit.py [--n_starts 64] [--n_jobs 24]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time

import numpy as np

from lora_playground import fsl_fit as F
from lora_playground import s_loss_model as M
from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
OUT = os.path.join(ROOT, "results/s_loss_model")
_spec = importlib.util.spec_from_file_location("s_loss_dataset", os.path.join(os.path.dirname(__file__), "s_loss_dataset.py"))
DS = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(DS)
MIN_STEP = 500


def load():
    rows = json.load(open(os.path.join(OUT, "dataset.json")))
    for r in rows:
        r["S_full"] = DS.s_per_step(r)
        r["ev"] = dict(zip(r["eval_steps"], r["eval_loss"]))
        r["train"] = r["horizon"] == 9000 and r["family"] not in ("constS", "prescribedS_cosine")
    return rows


def as_run(r):
    return {"S": r["S_full"], "eval": r["ev"]}


EXTRA_NAMES = {"log_sm": "S_m", "p": "p", "f": "f", "log_s0": "s0", "log_slo": "S_lo", "a": "a", "log_sc": "S_c",
               "a1": "a1"}


def extras_report(th, law, bl, bh):
    """{name: value, bounds, interior} for the law's shared extra parameters (log-parametrized ones exponentiated)."""
    nx, extra = len(M.EXTRAS[law]), {}
    for i, x in enumerate(M.EXTRAS[law]):
        j = len(th) - nx + i
        tr = np.exp if x.startswith("log_") else (lambda v: v)
        extra[EXTRA_NAMES[x]] = dict(value=float(tr(th[j])), bounds=[float(tr(bl[j])), float(tr(bh[j]))],
                                     interior=bool(bl[j] + 1e-3 < th[j] < bh[j] - 1e-3))
    return extra


def fit_all(rows, n_starts, n_jobs):
    """{variant: predictor(row, steps) -> array} and {variant: params}."""
    ranks = sorted({r["rank"] for r in rows if r["train"]})
    by_rank = {k: [r for r in rows if r["train"] and r["rank"] == k] for k in ranks}
    preds, params = {}, {}
    from autolr import fsl as AF

    # FSL per rank (library: fsl_fit.fit_multistart)
    fp = {}
    for k in ranks:
        t0 = time.time()
        ms = F.fit_multistart([as_run(r) for r in by_rank[k]], rate="S", min_step=MIN_STEP, n_starts=n_starts,
                              n_jobs=n_jobs)
        fp[k] = ms[0][0]
        print(f"  FSL r{k}: {len(by_rank[k])} runs, {time.time() - t0:.1f}s")
    preds["FSL per-rank"] = lambda r, ks: F.predict(fp[r["rank"]], r["S_full"], ks)
    params["FSL per-rank"] = {k: v.tolist() for k, v in fp.items()}

    # MPL per rank (library: autolr.fsl.fit, law="mpl")
    mp = {}
    for k in ranks:
        t0 = time.time()
        curves = []
        for i, r in enumerate(by_rank[k]):
            ks = np.array(r["eval_steps"])
            curves.append(AF.Curve(name=f"{k}_{i}", eta=r["S_full"], step=ks, loss=np.array(r["eval_loss"]),
                                   bin_width=50))
        par, info = AF.fit(curves, law="mpl", fit_from={c.name: MIN_STEP for c in curves}, workers=n_jobs)
        mp[k] = par
        print(f"  MPL r{k}: {time.time() - t0:.1f}s rms_log {info['rms_log']:.4f}")

    def mpl_pred(r, ks):
        c = AF.Curve(name="x", eta=r["S_full"], step=np.asarray(ks), loss=np.ones(len(ks)), bin_width=1)
        return AF.predict(mp[r["rank"]], c)
    preds["MPL per-rank"] = mpl_pred
    params["MPL per-rank"] = {k: {a: float(b) if not isinstance(b, str) else b for a, b in v.items()} for k, v in mp.items()}

    # joint across ranks: shared shape, rank-specific L_inf and progress scale
    gidx = {k: i for i, k in enumerate(ranks)}
    G = [[as_run(r) for r in by_rank[k]] for k in ranks]
    floor = np.log(0.01)  # drag laws: S_m may go below max S / 2 (v(S) < 0 there) so it can bracket
    specs = [("FSL joint", "fsl", {}), ("MPL joint", "mpl", {}),
             ("MPL joint (S-unit starts)", "mpl", dict(mpl_starts="s_units", n_starts=4 * n_starts, max_nfev=1500)),
             ("M2 joint", "fsl_drag", dict(log_sm_floor=floor)), ("M3p joint", "fsl_pow", {}),
             ("M2+M3p joint", "fsl_drag_pow", dict(log_sm_floor=floor)),
             ("M5a joint (persistent)", "m5a", dict(log_sm_floor=floor)),
             ("M5b joint (step clock)", "m5b", dict(log_sm_floor=floor)),
             ("M6a joint (small-S clock)", "m6a", dict(log_sm_floor=floor)),
             ("M6b joint (crossover clock)", "m6b", dict(log_sm_floor=floor))]
    for name, law, kw in specs:
        t0 = time.time()
        kw = {"n_starts": n_starts, **kw}
        th, cost, _, (bl, bh) = M.fit_joint(G, law=law, min_step=MIN_STEP, n_jobs=n_jobs, **kw)
        extra = extras_report(th, law, bl, bh)
        print(f"  {name}: {time.time() - t0:.1f}s cost {cost:.5f}; log kappa_r (r{ranks[0]}=0): "
              + ", ".join(f"r{k} {v:+.2f}" for k, v in zip(ranks, M.split_theta(th, len(ranks))[2]))
              + "".join(f"; {k} = {v['value']:.4f} ({'interior' if v['interior'] else 'AT BOUND'} of "
                        f"[{v['bounds'][0]:.3g}, {v['bounds'][1]:.3g}])" for k, v in extra.items()))
        preds[name] = (lambda th_, law_: lambda r, ks: M.predict_group(th_, len(ranks), gidx[r["rank"]], law_,
                                                                         r["S_full"], ks))(th, law)
        params[name] = dict(law=law, theta=th.tolist(), ranks=ranks, cost=cost, extras=extra,
                            fit_kwargs={k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in kw.items()})
    return preds, params


def elr_compare(rows, n_starts, n_jobs, out):
    """M2+M3p refit on the runs that log per-pair merged steps, with rate S and with the ELR-normalized rate
    S_elr = lr * median_i ||Delta W_i||_F / ||W0_i||_F, on the same runs (train and held-out split unchanged)."""
    sub = [r for r in rows if r.get("S_elr")]
    for r in sub:
        r["S_elr_full"] = DS.s_per_step(r, "S_elr")
    ranks = sorted({r["rank"] for r in sub if r["train"]})
    gidx = {k: i for i, k in enumerate(ranks)}
    res = {}
    print(f"\n5. ELR rate: M2+M3p on the {len(sub)} runs with per-pair merged-step logs "
          f"({sum(r['train'] for r in sub)} train; train ranks {ranks})")
    for key in ("S", "S_elr"):
        col = "S_full" if key == "S" else "S_elr_full"
        G = [[{"S": r[col], "eval": r["ev"]} for r in sub if r["train"] and r["rank"] == k] for k in ranks]
        floor = np.log(max(np.max(r["S"]) for g in G for r in g) / 40)
        th, cost, _, (bl, bh) = M.fit_joint(G, law="fsl_drag_pow", min_step=MIN_STEP, n_starts=n_starts,
                                            n_jobs=n_jobs, log_sm_floor=floor)
        ex = extras_report(th, "fsl_drag_pow", bl, bh)
        tr, ho, rec = [], [], {}
        for r in sub:
            if r["rank"] not in gidx:
                continue
            ks = [k for k in r["eval_steps"] if k >= MIN_STEP]
            e = M.predict_group(th, len(ranks), gidx[r["rank"]], "fsl_drag_pow", r[col], ks) - np.array([r["ev"][k] for k in ks])
            if r["train"]:
                tr.append(e)
            elif r["complete"]:
                ho.append(e[-1])
            rec[r["run_id"]] = float(e[-1])
        tr = np.concatenate(tr); ho = np.array(ho)
        res[key] = dict(theta=th.tolist(), ranks=ranks, extras=ex, final_err=rec,
                        train_rmse=float(np.sqrt(np.mean(tr ** 2))), ho_rms=float(np.sqrt(np.mean(ho ** 2))),
                        ho_mean=float(ho.mean()), n_ho=len(ho))
        print(f"  rate {key:<6} train RMSE {res[key]['train_rmse']:.4f}  held-out n={len(ho)} mean {ho.mean():+.4f} "
              f"RMS {res[key]['ho_rms']:.4f}; " + "; ".join(
                  f"{k} = {v['value']:.4g} ({'interior' if v['interior'] else 'AT BOUND'})" for k, v in ex.items()))
    keyrows = [r for r in sub if r["rank"] == 256 and r["complete"] and (
        (r["family"] == "constant" and r["lr"] in (0.03, 0.1) and r["horizon"] == 9000)
        or (r["family"] == "cosine" and r["lr"] in (0.055, 0.1, 0.17)))]
    for r in sorted(keyrows, key=lambda r: (r["family"], r["lr"], r["horizon"])):
        print(f"   r256 {r['family']} lr {r['lr']:g} N={r['horizon']}: S {res['S']['final_err'][r['run_id']]:+.4f}  "
              f"S_elr {res['S_elr']['final_err'][r['run_id']]:+.4f}")
    out["params"]["ELR M2+M3p"] = res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_starts", type=int, default=64)
    ap.add_argument("--n_jobs", type=int, default=24)
    args = ap.parse_args()
    rows = load()
    preds, params = fit_all(rows, args.n_starts, args.n_jobs)
    V = list(preds)
    out = {"params": params, "runs": []}
    for r in rows:
        ks = [k for k in r["eval_steps"] if k >= MIN_STEP]
        rec = {k_: r[k_] for k_ in ("run_id", "rank", "family", "horizon", "lr", "peak_S", "complete", "train",
                                     "final_loss", "final_step")}
        act = np.array([r["ev"][k] for k in ks])
        for v in V:
            p = np.asarray(preds[v](r, ks)) if ks else np.array([])
            rec[v] = dict(eval_steps=ks, pred=p.tolist(),
                          rmse=float(np.sqrt(np.mean((p - act) ** 2))) if ks else None,
                          final_err=float(p[-1] - act[-1]) if ks else None)
        out["runs"].append(rec)
    with open(os.path.join(OUT, "fits.json"), "w") as fh:
        json.dump(out, fh)
    R = out["runs"]

    W = 26
    print("\n1. train RMSE over eval points >= 500 (pooled per rank); held-out final error (complete runs)")
    ranks = sorted({r["rank"] for r in R})
    print(f"{'variant':<{W}}" + "".join(f"{'r' + str(k):>8}" for k in ranks) + f"{'all':>8}{'HO mean':>9}{'HO RMS':>8}")
    ho_rms = {}
    for v in V:
        cells = []
        for k in ranks + [None]:
            res = np.concatenate([np.array(x[v]["pred"]) - np.array([dict(zip(rr["eval_steps"], rr["eval_loss"]))[s]
                                  for s in x[v]["eval_steps"]])
                                  for x, rr in zip(R, rows) if x["train"] and (k is None or x["rank"] == k)])
            cells.append(np.sqrt(np.mean(res ** 2)))
        e = np.array([x[v]["final_err"] for x in R if not x["train"] and x["complete"]])
        ho_rms[v] = float(np.sqrt(np.mean(e ** 2)))
        print(f"{v:<{W}}" + "".join(f"{c:>8.4f}" for c in cells) + f"{e.mean():>+9.4f}{ho_rms[v]:>8.4f}")
    best = min(V, key=ho_rms.get)
    print("\n1b. held-out final-error RMS by group, and r256 T=6000 lin0-vs-cosine pair difference errors (e_lin0 - e_cos)")
    def grp(x):
        if x["family"] == "constS":
            return "constS2000"
        if x["horizon"] in (6000, 7000, 7500, 8000):
            return "T<9000decay"
        return f"{x['family']}{x['horizon']}"
    H = [x for x in R if not x["train"] and x["complete"]]
    gnames = sorted({grp(x) for x in H})
    prs = [(a, b) for a in H for b in H if a["family"] == "lin0" and b["family"] == "cosine" and a["rank"] == b["rank"]
           and a["horizon"] == b["horizon"] and a["lr"] == b["lr"]]
    prs.sort(key=lambda ab: ab[0]["lr"])
    print(f"{'variant':<{W}}" + "".join(f"{g:>20}" for g in gnames) + "".join(f"{'pair lr ' + format(a['lr'], 'g'):>13}" for a, _ in prs))
    for v in V:
        cells = [np.sqrt(np.mean([x[v]["final_err"] ** 2 for x in H if grp(x) == g])) for g in gnames]
        print(f"{v:<{W}}" + "".join(f"{c:>20.4f}" for c in cells)
              + "".join(f"{a[v]['final_err'] - b[v]['final_err']:>+13.4f}" for a, b in prs))
    ref = "FSL joint"
    print(f"best by held-out RMS: {best}")

    print("\n2. final-loss residual vs peak S (all complete runs): quadratic in log peak S alone vs + family x rank")
    C = [x for x in R if x["complete"]]
    for v in V:
        y = np.array([x[v]["final_err"] for x in C])
        ls = np.log([x["peak_S"] for x in C])
        X0 = np.stack([np.ones_like(ls), ls, ls ** 2], 1)
        cats = sorted({(x["family"], x["rank"]) for x in C})
        D = np.stack([[1.0 * ((x["family"], x["rank"]) == c) for x in C] for c in cats[1:]], 1)
        def r2(X):
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            return 1 - np.sum((y - X @ b) ** 2) / np.sum((y - y.mean()) ** 2), np.sqrt(np.mean((y - X @ b) ** 2))
        a, sa = r2(X0); b, sb = r2(np.hstack([X0, D]))
        print(f"  {v:<{W}} resid std {y.std():.4f}; quad R2 {a:.2f} (resid {sa:.4f}); + offsets R2 {b:.2f} (resid {sb:.4f})")

    print("\n3. key test, r256 N=9000 final pred - actual")
    key = [x for x in C if x["rank"] == 256 and x["horizon"] == 9000 and (
        (x["family"] == "constant" and x["lr"] in (0.03, 0.1)) or (x["family"] == "cosine" and x["lr"] in (0.055, 0.1, 0.17)))]
    key.sort(key=lambda x: (x["family"], x["lr"]))
    print(f"{'variant':<{W}}" + "".join(f"{x['family'][:3] + ' ' + format(x['lr'], 'g'):>11}" for x in key))
    for v in V:
        print(f"{v:<{W}}" + "".join(f"{x[v]['final_err']:>+11.4f}" for x in key))

    print("\n3b. horizon trend at fixed peak, r256 cosine lr 0.1, final pred - actual at N = 6000/7000/9000")
    hz = sorted([x for x in C if x["rank"] == 256 and x["family"] == "cosine" and x["lr"] == 0.1], key=lambda x: x["horizon"])
    for v in V:
        print(f"  {v:<{W}}" + "  ".join(f"N={x['horizon']} {x[v]['final_err']:+.4f}" for x in hz))

    elr_compare(rows, args.n_starts, args.n_jobs, out)
    with open(os.path.join(OUT, "fits.json"), "w") as fh:
        json.dump(out, fh)

    print(f"\n4. per-run final residual, {best} (vs {ref}); complete runs sorted by rank, peak S; T=train H=held-out")
    for x in sorted(C, key=lambda x: (x["rank"], x["family"], x["peak_S"])):
        print(f"   {x['peak_S']:>7.4f} r{x['rank']:<4}{x['family']:<19}N={x['horizon']:<5} lr={x['lr']:<7g}"
              f"{'T' if x['train'] else 'H'} {x[best]['final_err']:+.4f} ({x[ref]['final_err']:+.4f})")
    print(f"wrote {os.path.join(OUT, 'fits.json')}")


if __name__ == "__main__":
    main()

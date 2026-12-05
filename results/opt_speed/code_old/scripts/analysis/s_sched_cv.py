"""Shape gate for the S-loss models under leave-one-shape-out CV over the round-1 S-schedule runs.

Gate (s_sched_readout.py): per rank, d = L_T(run) - L_T(Ref) over the 14 round-1 runs (Ref = ref_r16 on A100 for
r16, ref_r256_l40s on L40S for r256, the GPU class the round-1 runs used); predicted d = model(run's imposed S) -
model(Ref's realized S) at T = 4000. PASS: RMS(pred d - actual d) <= sigma = 0.0017 and the sign of pred d right
for every run with |actual d| > sigma.

LOSO: for each round-1 shape tag (opt_a, opt_b, d1a ... d6b), refit with that tag's runs removed at BOTH ranks and
predict its two runs. Training data per fit: the 9000-step training runs (s_loss_fit.py split) + every s_sched run
(ref, A, B, round 1) except the held-out tag. Each fit is warm-started from the matching law in fits.json (fitted
without any s_sched run), plus --n_random random starts; folds run in parallel, one BLAS thread each.

Variants:
  law refits     M2+M3p and M6b with shared exponents; M6b with rank-specific (p, a1, S_c); M2+M3p with rank-specific p.
  correction     base law fitted WITHOUT round 1 (fits.json) + per-rank linear correction of the d residual on
                 differences of shape features (shape - Ref; s_loss_model.shape_covariates), fitted on the other
                 13 shapes' round-1 differences (intercept + 1-2 features).
For the variant(s) that pass at both ranks: refit on all data, then the predicted family optimum
(s_sched_design.family: S0, c, p, b; peak S <= S0_MAX) per rank and its predicted gain against linear S (arm A).

    python scripts/analysis/s_sched_cv.py [--n_random 4] [--n_jobs 15]
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import multiprocessing
import os
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from lora_playground import s_loss_model as M
from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
OUT = os.path.join(ROOT, "results/s_loss_model")
HERE = os.path.dirname(__file__)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


SF = _load("s_loss_fit", "s_loss_fit.py")
DS = SF.DS
SD = _load("s_sched_design", "s_sched_design.py")
SIGMA, T = SD.SIGMA, SD.T
REF = {16: "ref_r16", 256: "ref_r256_l40s"}
RANKS = [16, 32, 64, 128, 256]
VARIANTS = {  # name: (law, group_extras, warm-start params key)
    "M2+M3p": ("fsl_drag_pow", (), "M2+M3p joint"),
    "M2+M3p rank-p": ("fsl_drag_pow", ("p",), "M2+M3p joint"),
    "M6b": ("m6b", (), "M6b joint (crossover clock)"),
    "M6b rank-exp": ("m6b", ("p", "a1", "log_sc"), "M6b joint (crossover clock)"),
}
FEATURES = ("drop_x_N", "tau_lost", "frac_decay", "decay_pow")
FEATURE_SETS = [(), *[(f,) for f in FEATURES], ("tau_lost", "decay_pow"), ("drop_x_N", "frac_decay"),
                ("tau_lost", "frac_decay"), ("frac_decay", "decay_pow")]
_W = {}
GRID = [(float(c), p, b) for c in np.round(np.arange(0.1, 1.01, 0.1), 2) for p in (0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
        for b in (0.0, 0.25, 0.5, 1.0)]


def data():
    rows = SF.load()
    sched = [r for r in rows if r["source"] == "s_sched"]
    base = [r for r in rows if r["train"]]
    r1 = [r for r in sched if r["family"] == "s_sched_r1"]
    shapes = sorted({r["shape"] for r in r1})
    return rows, base, sched, r1, shapes


def _fit(job):
    """One fit: (variant, held-out shape or None) -> theta."""
    _init()
    vname, hold = job
    law, gx, key = VARIANTS[vname]
    base, sched = _W["base"], _W["sched"]
    train = base + [r for r in sched if r.get("shape") != hold]
    G = [[SF.as_run(r) for r in train if r["rank"] == k] for k in RANKS]
    th0 = M.expand_theta(np.array(_W["fits"][key]["theta"]), law, len(RANKS), gx)
    t0 = time.time()
    th, cost, _, (bl, bh) = M.fit_joint(G, law=law, min_step=SF.MIN_STEP, n_starts=_W["n_random"], n_jobs=1,
                                        log_sm_floor=np.log(0.01), starts=[th0], group_extras=gx, seed=zlib.crc32(str(hold).encode()) % 1000)
    return vname, hold, th, cost, time.time() - t0


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass


def pred_final(th, law, gx, row):
    return float(M.predict_group(th, len(RANKS), RANKS.index(row["rank"]), law, row["S_full"], [T], gx)[0])


def gate(pred_d, act_d):
    """pred_d, act_d: {name: diff}. -> (rms, n_sign_wrong, n_significant, pass)."""
    names = sorted(act_d)
    e = np.array([pred_d[n] - act_d[n] for n in names])
    sig = [n for n in names if abs(act_d[n]) > SIGMA]
    wrong = [n for n in sig if np.sign(pred_d[n]) != np.sign(act_d[n])]
    rms = float(np.sqrt(np.mean(e ** 2)))
    return rms, len(wrong), len(sig), rms <= SIGMA and not wrong


def correction(fits, sched, r1, byname, act, out):
    """Base law fitted without round 1 + per-rank linear correction of d on shape-feature differences (LOSO).
    For the variants passing at both ranks: coefficients on all 14 shapes, and the predicted family optimum."""
    print("\ncorrection on round-1 differences (base law = fits.json, no round-1 data), LOSO over shapes:")
    S_m = fits["M2+M3p joint"]["extras"]["S_m"]["value"]
    feat = {r["name"]: M.shape_covariates(r["S_full"], S_m) for r in sched}
    best_corr = None
    for key, law in (("M2+M3p joint", "fsl_drag_pow"), ("M6b joint (crossover clock)", "m6b")):
        th = np.array(fits[key]["theta"])
        for fs in FEATURE_SETS:
            line, res_ = f"  {key.split(' ')[0]:<7} g={list(fs)!s:<30}", {}
            for rk in REF:
                ref = byname[REF[rk]]
                runs = [x for x in r1 if x["rank"] == rk]
                base_d = {x["name"]: pred_final(th, law, (), x) - pred_final(th, law, (), ref) for x in runs}
                X = {x["name"]: np.r_[1.0, [feat[x["name"]][f] - feat[ref["name"]][f] for f in fs]] for x in runs}
                pd = {}
                for x in runs:
                    tr = [y for y in runs if y["shape"] != x["shape"]]
                    A = np.array([X[y["name"]] for y in tr]); sd = A.std(0); sd[0] = 1; sd[sd == 0] = 1
                    b = np.array([act[rk][y["name"]] - base_d[y["name"]] for y in tr])
                    coef, *_ = np.linalg.lstsq(A / sd, b, rcond=None)
                    pd[x["name"]] = base_d[x["name"]] + (X[x["name"]] / sd) @ coef
                g = gate(pd, act[rk]); res_[rk] = g
                line += f"  r{rk}: {g[0]:.4f} [{g[1]}/{g[2]}] {'PASS' if g[3] else 'fail'}"
            print(line)
            out["gate"][f"corr {key}|{fs}"] = {f"r{rk}": res_[rk] for rk in REF}
            score = max(res_[16][0], res_[256][0])
            if all(res_[rk][3] for rk in REF):
                out.setdefault("_corr_pass", []).append((key, law, fs))
                if best_corr is None or score < best_corr[0]:
                    best_corr = (score, key, law, fs)

    passing = list(out.get("_corr_pass", []))
    for key, law, fs in passing:
        th = np.array(fits[key]["theta"])
        print(f"\n  optimum under {key.split(' ')[0]} + g{list(fs)} (coefficients fitted on all 14 shapes):")
        for rk in REF:
            ref = byname[REF[rk]]
            runs = [x for x in r1 if x["rank"] == rk]
            Lb = lambda S: float(M.predict_group(th, len(RANKS), RANKS.index(rk), law, S, [T])[0])
            Lref = Lb(ref["S_full"])
            fr = feat[ref["name"]]
            dfeat = lambda f: np.r_[1.0, [f[k] - fr[k] for k in fs]]
            A = np.array([dfeat(feat[x["name"]]) for x in runs])
            b = np.array([act[rk][x["name"]] - (Lb(x["S_full"]) - Lref) for x in runs])
            coef, *_ = np.linalg.lstsq(A, b, rcond=None)
            rng = {k: (min(feat[x["name"]][k] for x in runs), max(feat[x["name"]][k] for x in runs)) for k in fs}
            pred_d = lambda S, f: Lb(S) - Lref + dfeat(f) @ coef
            best = (np.inf, None, None)
            for c, p, bb in GRID:
                for S0 in np.exp(np.linspace(np.log(0.02), np.log(SD.S0_MAX), 12)):
                    if SD.s_peak(S0, bb) > SD.S0_MAX:
                        continue
                    S = SD.imposed(SD.family(S0, c, p, bb))
                    f = M.shape_covariates(S, S_m)
                    d = pred_d(S, f)
                    if d < best[0]:
                        best = (d, (round(float(S0), 4), float(c), p, bb), f)
            A_row = byname[f"A_r{rk}"]
            dA = pred_d(A_row["S_full"], feat[A_row["name"]])
            inr = all(rng[k][0] <= best[2][k] <= rng[k][1] for k in fs)
            print(f"    r{rk}: coef (intercept, " + ", ".join(fs) + ") = " + ", ".join(f"{c_:+.3g}" for c_ in coef)
                  + f"; optimum S0,c,p,b = {best[1]}, pred d {best[0]:+.4f} (L {ref['final_loss'] + best[0]:.4f});"
                  f" A pred d {dA:+.4f} (actual {A_row['final_loss'] - ref['final_loss']:+.4f}); gain vs A {dA - best[0]:+.4f};"
                  f" optimum features inside round-1 range: {inr} " + str({k: round(best[2][k], 3) for k in fs})
                  + " range " + str({k: tuple(round(v, 3) for v in r_) for k, r_ in rng.items()}))
            out[f"corr_optimum|{key}|{fs}|r{rk}"] = dict(coef=coef.tolist(), shape=best[1], pred_d=best[0], A_pred_d=dA,
                                                       gain=dA - best[0], inside_range=inr)
    with open(os.path.join(OUT, "s_sched_cv_correction.json"), "w") as fh:
        json.dump(out, fh, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return best_corr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_random", type=int, default=4)
    ap.add_argument("--n_jobs", type=int, default=15)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--skip_refits", action="store_true", help="only the correction approach and its optimum")
    args = ap.parse_args()
    rows, base, sched, r1, shapes = data()
    byname = {r["name"]: r for r in sched}
    fits = json.load(open(os.path.join(OUT, "fits.json")))["params"]
    _W.update(base=base, sched=sched, fits=fits, n_random=args.n_random)
    act = {rk: {r["name"]: r["final_loss"] - byname[REF[rk]]["final_loss"] for r in r1 if r["rank"] == rk} for rk in REF}
    print(f"{len(base)} 9000-step train runs + {len(sched)} s_sched runs; {len(shapes)} round-1 shapes: {shapes}")

    out = {"gate": {}}
    if args.skip_refits:
        correction(fits, sched, r1, byname, act, out)
        return
    # ---- law refits under LOSO (plus the full fit), folds in parallel
    vnames = args.variants.split(",")
    jobs = [(v, h) for v in vnames for h in [None] + shapes]
    t0 = time.time()
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(args.n_jobs, mp_context=ctx, initializer=_init) as ex:
        res = list(ex.map(_fit, jobs))
    print(f"{len(jobs)} fits in {time.time() - t0:.0f}s (per fit {np.median([x[4] for x in res]):.0f}s median)")
    full = {v: th for v, h, th, c, _ in res if h is None}
    loso = {(v, h): th for v, h, th, c, _ in res if h is not None}
    out["full_theta"] = {v: full[v].tolist() for v in full}
    print("\nLOSO gate per rank: RMS(pred d - actual d) [sign wrong / |actual|>sigma] PASS?; in-sample RMS in ()")
    for v in vnames:
        law, gx, _ = VARIANTS[v]
        line = f"  {v:<26}"
        for rk in REF:
            ref = byname[REF[rk]]
            pd_cv, pd_in = {}, {}
            for r in (x for x in r1 if x["rank"] == rk):
                th = loso[(v, r["shape"])]
                pd_cv[r["name"]] = pred_final(th, law, gx, r) - pred_final(th, law, gx, ref)
                pd_in[r["name"]] = pred_final(full[v], law, gx, r) - pred_final(full[v], law, gx, ref)
            g = gate(pd_cv, act[rk]); gi = gate(pd_in, act[rk])
            out["gate"][f"{v}|r{rk}"] = dict(rms=g[0], wrong=g[1], n_sig=g[2], pass_=g[3], rms_in=gi[0], pred_cv=pd_cv)
            line += f"  r{rk}: {g[0]:.4f} [{g[1]}/{g[2]}] {'PASS' if g[3] else 'fail'} ({gi[0]:.4f})"
        print(line)
        ex_ = M.extra_layout(law, len(RANKS), gx)
        print(f"     extras (full fit): " + ", ".join(
            f"{x}=" + "/".join(f"{full[v][len(full[v]) - ex_[1] + j]:.3g}" for j in sorted(set(ex_[0][i])))
            for i, x in enumerate(M.EXTRAS[law])))

    best_corr = correction(fits, sched, r1, byname, act, out)

    # ---- predicted family optimum for passing law refits (full fit), per rank, vs linear S (arm A)
    passing = [v for v in vnames if all(out["gate"][f"{v}|r{rk}"]["pass_"] for rk in REF)]
    print(f"\nlaw refits passing at both ranks: {passing or 'none'}; best passing correction: "
          f"{best_corr[1:] if best_corr else 'none'}")
    cands = passing or ([max(vnames, key=lambda v: -max(out['gate'][f'{v}|r{rk}']['rms'] for rk in REF))])
    grid = GRID
    for v in cands:
        law, gx, _ = VARIANTS[v]
        print(f"  {v}{'' if v in passing else ' (no variant passes; best-RMS law shown)'}:")
        for rk in REF:
            A_row = byname[f"A_r{rk}"]
            LA = pred_final(full[v], law, gx, A_row)
            best = (np.inf, None)
            for c, p, b in grid:
                for S0 in np.exp(np.linspace(np.log(0.02), np.log(SD.S0_MAX), 12)):
                    if SD.s_peak(S0, b) > SD.S0_MAX:
                        continue
                    S = SD.imposed(SD.family(S0, c, p, b))
                    L = float(M.predict_group(full[v], len(RANKS), RANKS.index(rk), law, S, [T], gx)[0])
                    if L < best[0]:
                        best = (L, (round(float(S0), 4), c, p, b))
            print(f"    r{rk}: optimum S0,c,p,b = {best[1]} pred L {best[0]:.4f}; linear S (A) pred {LA:.4f} "
                  f"(actual {A_row['final_loss']:.4f}); predicted gain vs A {LA - best[0]:+.4f}")
            out[f"optimum|{v}|r{rk}"] = dict(shape=best[1], L=best[0], L_A=LA, gain=LA - best[0])
    with open(os.path.join(OUT, "s_sched_cv.json"), "w") as fh:
        json.dump(out, fh, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(f"wrote {os.path.join(OUT, 's_sched_cv.json')}")


if __name__ == "__main__":
    main()

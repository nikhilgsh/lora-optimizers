"""Schedule tests in merged-step units S for PoLoRA (kl-diag-polar-lora), Llama-3.2-1B / OpenMathInstruct-2, T=4000.

S(t) = median over the 112 LoRA pairs of ||B dA + dB A||_F (s_loss_dataset: lr(t) * product_tangent_over_lr_median
for lr-scheduled runs; the --cw_step_schedule target for S-scheduled runs). Loss models: s_loss_model.fit_joint
fits in results/s_loss_model/fits.json: primary "M6b joint (crossover clock)"; also "M2+M3p joint", "M3p joint",
"M5b joint (step clock)" (all four pre-registered; disagreement = spread over all four).

Subcommands (all write under results/s_sched/):
  wave1   Arm A schedule json (linear S from S0=0.10 at step 1, S(t) = S0 (T+1-t)/T, the shape of the HF `linear`
          lr) and predictions.json for Ref (lr linear-decay-to-0, peak 0.055) and A at r16/r256. Ref's S(t) is
          predicted as lr_T4000(t) * g(t), g = product_tangent_over_lr_median of a 9000-step source run
          (r256: lin0 lr 0.055; r16: cosine lr 0.055 -- no r16 lin0 run exists), steps 1..4000.
  replay  B schedules: Ref's own logged S(t) (after Ref finishes).
  round1  model-guided shape search, family S(t) = S0 (1 + b e^(-t/tau_b)) phi(t/T), phi = 1 for u < 1-c else
          ((1-u)/c)^p; grid predictions under four models, a free-form optimum under M6b, design picks.

    python scripts/analysis/s_sched_design.py wave1|replay|round1
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os

import numpy as np

from lora_playground import s_loss_model as M
from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
OUT = os.path.join(ROOT, "results/s_sched")
SCHED = os.path.join(OUT, "schedules")
T = 4000
SIGMA = 0.0017  # packed_v1 AdamW multiseed sigma, conservative rounding (paper/paper_plots.ipynb SIGMA)
PEAK_LR = 0.055
PRIMARY = "M6b joint (crossover clock)"
MODELS = (PRIMARY, "M2+M3p joint", "M3p joint", "M5b joint (step clock)")
SOURCES = {256: "logs/rebuttal_lin0_polora_llama32_openmath_r256/run_info/logs/log_1.out",
           16: "logs/e3_cosine_kldiag_llama32_openmath/run_info/logs/log_08.out"}
_spec = importlib.util.spec_from_file_location("s_loss_dataset", os.path.join(os.path.dirname(__file__), "s_loss_dataset.py"))
DS = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(DS)
_FITS = None


def fits():
    global _FITS
    if _FITS is None:
        _FITS = json.load(open(os.path.join(ROOT, "results/s_loss_model/fits.json")))["params"]
    return _FITS


def predict(S_full, rank, model=PRIMARY, steps=(T,)):
    """Predicted eval loss at `steps` for per-step S (S_full[k-1] = S at step k) under a fitted joint model."""
    P = fits()[model]
    th = np.asarray(P["theta"])
    return np.asarray(M.predict_group(th, len(P["ranks"]), P["ranks"].index(rank), P["law"], np.asarray(S_full, float),
                                      np.asarray(steps)))


def lr_linear(peak=PEAK_LR, n=T):
    """HF `linear` scheduler, warmup 0: the lr applied at step k = 1..n is peak (n + 1 - k) / n."""
    k = np.arange(1, n + 1)
    return peak * (n + 1 - k) / n


def g_of_t(path, n=T):
    """product_tangent_over_lr_median vs step, linearly interpolated to steps 1..n (clamped at the ends)."""
    _, _, med, _, _ = DS.read_events(os.path.join(ROOT, path))
    st = np.array(sorted(med)); g = np.array([med[s] for s in st])
    return np.interp(np.arange(1, n + 1), st, g)


def knots_json(S_full, path, note, every=100):
    """Piecewise-linear --cw_step_schedule json through steps 1, every, 2*every, ..., T."""
    st = sorted({1, *range(every, T + 1, every)})
    S = [float(S_full[s - 1]) for s in st]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump({"stat": "median", "steps": st, "S": S, "note": note}, open(path, "w"), indent=0)
    return np.interp(np.arange(1, T + 1), st, S)  # what the optimizer will impose


def dL_dtau(S_full, rank, model=PRIMARY, eps=1e-3):
    """d L_T / d tau along a uniform rescaling S -> (1+eps) S (tau = sum S), central difference."""
    tau = S_full.sum()
    lp, lm = predict(S_full * (1 + eps), rank, model)[0], predict(S_full * (1 - eps), rank, model)[0]
    return (lp - lm) / (2 * eps * tau)


def wave1():
    pred = {"T": T, "sigma": SIGMA, "model": f"{PRIMARY} primary; all of {MODELS} (results/s_loss_model/fits.json)",
            "model_params": {m: fits()[m] for m in MODELS},
            "S_definition": "median over 112 pairs of ||B dA + dB A||_F; tau = sum_{t=1..T} S_t", "arms": {}}
    A_full = knots_json(0.10 * (T + 1 - np.arange(1, T + 1)) / T, os.path.join(SCHED, "A_linS0.10_T4000.json"),
                        "Arm A: S(t) = 0.10 (4001 - t)/4000, the HF linear lr shape in S units")
    for r in (16, 256):
        g = g_of_t(SOURCES[r])
        ref = lr_linear() * g
        rows = {}
        for name, S in (("Ref", ref), ("A", A_full)):
            rows[name] = dict(tau=float(S.sum()), S_at=[float(S[k - 1]) for k in (1, 1000, 2000, 3000, 4000)],
                              **{f"L_{m}": float(predict(S, r, m)[0]) for m in MODELS})
        dl = dL_dtau(ref, r)
        dtau = rows["A"]["tau"] - rows["Ref"]["tau"]
        rows["H2_mechanism"] = dict(
            dL_dtau_at_Ref=float(dl), delta_tau_A_minus_Ref=float(dtau), linear_pred_A_minus_Ref=float(dl * dtau),
            model_pred_A_minus_Ref={m: rows["A"]["L_" + m] - rows["Ref"]["L_" + m] for m in MODELS},
            statement="A - Ref = (dL/dtau) * delta_tau (linearised) ; full-model difference given alongside")
        rows["Ref"]["S_prediction_source"] = (f"lr_linear(peak 0.055, T=4000) x g(t) from {SOURCES[r]}"
                                              + ("" if r == 256 else " (cosine lr 0.055, T=9000: no r16 lin0 run exists)"))
        pred["arms"][f"r{r}"] = rows
    os.makedirs(OUT, exist_ok=True)
    json.dump(pred, open(os.path.join(OUT, "predictions.json"), "w"), indent=1)
    for r, rows in pred["arms"].items():
        for a in ("Ref", "A"):
            x = rows[a]
            print(f"{r} {a:<3} tau {x['tau']:7.2f}  S(1,1k,2k,3k,4k) " + " ".join(f"{v:.4f}" for v in x["S_at"])
                  + "  L " + "  ".join(f"{m.split()[0]} {x['L_' + m]:.4f}" for m in MODELS))
        h = rows["H2_mechanism"]
        print(f"{r} dL/dtau {h['dL_dtau_at_Ref']:+.3e}  dtau {h['delta_tau_A_minus_Ref']:+.2f}  "
              f"linear A-Ref {h['linear_pred_A_minus_Ref']:+.4f}  model A-Ref " + " ".join(f"{v:+.4f}" for v in h['model_pred_A_minus_Ref'].values()))


TAU_B = 700.0
S0_MAX = 0.15  # models are miscalibrated above this peak
C_GRID = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
P_GRID = (0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
B_GRID = (0.0, 0.25, 0.5, 1.0)
S0_GRID = tuple(np.round(np.geomspace(0.02, S0_MAX, 25), 5))
RELEVANT = 0.005  # disagreement candidates: every model predicts the shape within +0.005 of Ref at its optimal S0


def s_peak(S0, b):
    """max_t S(t) of the family (attained at t = 1 for b > 0); the S0_MAX restriction applies to this peak."""
    return S0 * (1 + b * np.exp(-1 / TAU_B))


def family(S0, c, p, b, n=T):
    """S(t) = S0 (1 + b e^(-t/tau_b)) phi(u), u = (t-1)/T, phi = 1 for u < 1-c else ((1-u)/c)^p; t = 1..T.
    u = (t-1)/T keeps the last step positive and makes (c, p, b) = (1, 1, 0) the HF-linear shape (arm A)."""
    t = np.arange(1, n + 1)
    u = (t - 1) / n
    phi = np.where(u < 1 - c, 1.0, np.clip((1 - u) / c, 0.0, None) ** p)
    return S0 * (1 + b * np.exp(-t / TAU_B)) * phi


def imposed(S_full, every=50):
    """S as --cw_step_schedule imposes it from knots at steps 1, every, 2*every, ..., T (linear interpolation)."""
    st = np.array(sorted({1, *range(every, T + 1, every)}))
    return np.interp(np.arange(1, T + 1), st, S_full[st - 1])


def ref_S(rank, realized=None):
    """Ref's S(t): realized from its log (path) when given, else the wave-1 prediction lr_linear x g(t)."""
    if realized:
        _, lr, med, _, _ = DS.read_events(os.path.join(ROOT, realized))
        st = np.array(sorted(s for s in med if s in lr))
        return np.interp(np.arange(1, T + 1), st, [lr[s] * med[s] for s in st])
    return lr_linear() * g_of_t(SOURCES[rank])


def _freeform(rank, model, n_knots=41):
    """min over piecewise-linear S (knots at steps 1, 100, ..., T; log-parametrized, S in [1e-5, S0_MAX]) of the
    model's predicted L_T; L-BFGS-B with finite-difference gradients, started from the family optimum."""
    from scipy.optimize import minimize
    st = np.array(sorted({1, *range(100, T + 1, 100)}))
    k = np.arange(1, T + 1)

    def S_of(x):
        return np.interp(k, st, np.exp(x))

    def f(x):
        return float(predict(S_of(x), rank, model)[0])
    return st, S_of, f


def round1(ref_log16=None, ref_log256=None):
    from itertools import product
    real = {16: ref_log16, 256: ref_log256}
    out = {"T": T, "tau_b": TAU_B, "S0_max": S0_MAX, "S0_max_applies_to": "peak S0(1+b e^(-1/tau_b))",
           "relevance_filter": f"disagreement shapes only where every model predicts L - L_ref <= {RELEVANT} at the "
                               "primary-model-optimal S0", "sigma": SIGMA, "models": MODELS,
           "model_params": {m: fits()[m] for m in MODELS},
           "family": "S(t)=S0(1+b exp(-t/tau_b)) phi((t-1)/T), phi=1 for u<1-c else ((1-u)/c)^p",
           "gate": "RMS(pred diff - actual diff) <= sigma over shape-vs-Ref differences; sign correct whenever "
                   "|actual diff| > sigma", "ranks": {}}
    for r in (16, 256):
        ref = ref_S(r, real[r])
        Lref = {m: float(predict(ref, r, m)[0]) for m in MODELS}
        # grid: every shape x S0, all models
        shapes = list(product(C_GRID, P_GRID, B_GRID))
        G = np.zeros((len(shapes), len(S0_GRID), len(MODELS)))
        for i, (c, p, b) in enumerate(shapes):
            for j, s0 in enumerate(S0_GRID):
                if s_peak(s0, b) > S0_MAX + 1e-12:
                    G[i, j] = np.inf
                    continue
                S = family(s0, c, p, b)
                G[i, j] = [predict(S, r, m)[0] for m in MODELS]
        m0 = G[:, :, 0]
        jbest = m0.argmin(1)                             # model-optimal S0 per shape (primary), on the grid
        ibest = int(np.argmin(m0[np.arange(len(shapes)), jbest]))
        # refine S0 for the family optimum on a fine 1-D grid
        c, p, b = shapes[ibest]
        fine = np.linspace(0.02, S0_MAX / (1 + b * np.exp(-1 / TAU_B)), 261)
        lf = [predict(family(s, c, p, b), r, MODELS[0])[0] for s in fine]
        s_opt = float(fine[int(np.argmin(lf))])
        S_fam = family(s_opt, c, p, b)
        # free-form optimum under the primary model
        from scipy.optimize import minimize
        st, S_of, f = _freeform(r, MODELS[0])
        x0 = np.log(np.clip(S_fam[st - 1], 1e-5, S0_MAX))
        res = minimize(f, x0, method="L-BFGS-B", bounds=[(np.log(1e-5), np.log(S0_MAX))] * len(st),
                       options=dict(maxiter=300, eps=1e-4))
        S_free = S_of(res.x)
        # disagreement: for each shape at its primary-optimal grid S0 and at x sqrt2 / x 1/sqrt2, the spread of the three
        # models' predicted (L - L_ref)
        def diffs(S):
            return np.array([predict(S, r, m)[0] - Lref[m] for m in MODELS])
        cand = []
        for i, (c_, p_, b_) in enumerate(shapes):
            s_star = float(S0_GRID[jbest[i]])
            d_star = diffs(family(s_star, c_, p_, b_))
            alt = []
            for fac in (np.sqrt(2), 1 / np.sqrt(2)):
                s2 = s_star * fac
                if s_peak(s2, b_) <= S0_MAX + 1e-12 and s2 >= 0.01:
                    alt.append((float(np.ptp(diffs(family(s2, c_, p_, b_)))), s2))
            spread2, s_alt = max(alt)
            if d_star.max() > RELEVANT:
                continue
            cand.append(dict(c=c_, p=p_, b=b_, S0_star=s_star, S0_alt=s_alt,
                             spread=float(np.ptp(d_star)) + spread2))
        # pick 6 shapes: greedy max spread x distance (normalized c, log p, b) to already-picked shapes (incl. optimum)
        def coord(x):
            return np.array([x["c"], np.log(x["p"]) / np.log(10), x["b"]])
        opt = dict(c=c, p=p, b=b)
        picked = [opt]
        pool = [x for x in cand if (x["c"], x["p"], x["b"]) != (c, p, b)]
        for _ in range(6):
            sc = [x["spread"] * min(np.linalg.norm(coord(x) - coord(y)) for y in picked) for x in pool]
            x = pool.pop(int(np.argmax(sc)))
            picked.append(x)
        runs = []

        def add(tag, S0, c_, p_, b_, role):
            S = imposed(family(S0, c_, p_, b_))  # what the optimizer imposes from the 50-step knots
            L = {m: float(predict(S, r, m)[0]) for m in MODELS}
            runs.append(dict(name=f"r1_{tag}_r{r}", rank=r, role=role, S0=round(float(S0), 5), c=c_, p=p_, b=b_,
                             tau=float(S.sum()), L=L, diff_vs_ref={m: L[m] - Lref[m] for m in MODELS},
                             model_spread_of_diff=float(np.ptp([L[m] - Lref[m] for m in MODELS]))))
        # family optimum at s_opt and x sqrt2 on the side where the models disagree more (within S0_MAX)
        sides = [s for s in (s_opt * np.sqrt(2), s_opt / np.sqrt(2)) if s_peak(s, b) <= S0_MAX + 1e-12]
        s_side = max(sides, key=lambda s: np.ptp(diffs(family(s, c, p, b))))
        add("opt_a", s_opt, c, p, b, "family optimum (primary model M6b)")
        add("opt_b", s_side, c, p, b, "family optimum shape, S0 x sqrt2^(+-1)")
        for k_, x in enumerate(picked[1:], 1):
            add(f"d{k_}a", x["S0_star"], x["c"], x["p"], x["b"], "disagreement shape, model-optimal S0")
            add(f"d{k_}b", x["S0_alt"], x["c"], x["p"], x["b"], "disagreement shape, S0 x sqrt2^(+-1)")
        out["ranks"][f"r{r}"] = dict(
            ref=dict(S_source=real[r] or f"predicted: lr_linear x g(t) from {SOURCES[r]}", tau=float(ref.sum()), L=Lref),
            family_optimum=dict(c=c, p=p, b=b, S0=s_opt, L=float(min(lf)), tau=float(S_fam.sum())),
            freeform=dict(L=float(res.fun), tau=float(S_free.sum()), converged=bool(res.success), knots=st.tolist(),
                          S=[float(v) for v in S_free[st - 1]],
                          l2_to_family_opt=float(np.sqrt(np.mean((S_free - S_fam) ** 2))),
                          rel_l2=float(np.linalg.norm(S_free - S_fam) / np.linalg.norm(S_fam)),
                          L_gap_family_minus_free=float(min(lf) - res.fun)),
            grid_best_per_model={m: dict(zip(("c", "p", "b"), shapes[int(np.argmin(G[:, :, q].min(1)))]),
                                         L=float(G[:, :, q].min())) for q, m in enumerate(MODELS)},
            runs=runs)
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, "round1_predictions.json")
    json.dump(out, open(fn, "w"), indent=1)
    for rk, R in out["ranks"].items():
        fo, ff = R["family_optimum"], R["freeform"]
        print(f"\n{rk}: Ref tau {R['ref']['tau']:.1f} L " + " ".join(f"{v:.4f}" for v in R["ref"]["L"].values()))
        print(f"  family opt c={fo['c']} p={fo['p']} b={fo['b']} S0={fo['S0']:.4f} L={fo['L']:.4f} tau={fo['tau']:.1f}")
        print(f"  freeform L={ff['L']:.4f} tau={ff['tau']:.1f} gap(fam-free)={ff['L_gap_family_minus_free']:+.5f} "
              f"rmsS={ff['l2_to_family_opt']:.4f} rel={ff['rel_l2']:.3f}")
        print("  freeform S at 1,500,..,4000: " + " ".join(f"{ff['S'][i]:.3f}" for i in range(0, 41, 5)))
        print(f"  {'name':<14}{'S0':>7}{'c':>5}{'p':>5}{'b':>5}{'tau':>7}" + "".join(f"{m.split()[0]:>9}" for m in MODELS)
              + "  diff vs Ref (3 models)")
        for x in R["runs"]:
            print(f"  {x['name']:<14}{x['S0']:>7.4f}{x['c']:>5}{x['p']:>5}{x['b']:>5}{x['tau']:>7.1f}"
                  + "".join(f"{v:>9.4f}" for v in x["L"].values()) + "  "
                  + " ".join(f"{v:+.4f}" for v in x["diff_vs_ref"].values()))
    print(f"wrote {fn}")


def replay(ref16, ref256):
    """B: Ref's own realized S(t) (lr x product_tangent_over_lr_median at its 100-step optim_step grid) as a
    --cw_step_schedule; prediction H1: B - Ref within +-0.002. Appended to predictions.json under arms.r<k>.B."""
    pred = json.load(open(os.path.join(OUT, "predictions.json")))
    for r, path in ((16, ref16), (256, ref256)):
        _, lr, med, _, _ = DS.read_events(os.path.join(ROOT, path))
        # lr applied at step s under Ref's HF linear schedule (train_step logs the lr for the NEXT step, which is 0
        # at s = T and would make the last knot non-positive)
        st = sorted(s for s in med if s <= T)
        S = [lr_linear()[s - 1] * med[s] for s in st]
        fn = os.path.join(SCHED, f"B_replay_r{r}.json")
        json.dump({"stat": "median", "steps": st, "S": S, "source": path,
                   "definition": "S(t)=lr(t)*product_tangent_over_lr_median from Ref's optim_step events; steps before "
                                 "the first knot are left unscaled; B runs with Ref's linear lr so those steps are Ref's exactly"},
                  open(fn, "w"), indent=0)
        S_full = np.interp(np.arange(1, T + 1), st, S)
        Lref = {m: float(predict(ref_S(r, path), r, m)[0]) for m in MODELS}
        LB = {m: float(predict(S_full, r, m)[0]) for m in MODELS}
        pred["arms"][f"r{r}"]["Ref"]["realized"] = dict(log=path, tau=float(ref_S(r, path).sum()),
                                                        **{f"L_{m}": v for m, v in Lref.items()})
        pred["arms"][f"r{r}"]["B"] = dict(schedule=os.path.relpath(fn, ROOT), tau=float(S_full.sum()),
                                          **{f"L_{m}": v for m, v in LB.items()},
                                          H1="B - Ref within +-0.002 (S-sufficiency through the decay)")
        print(f"r{r} B tau {S_full.sum():.2f}  L " + " ".join(f"{v:.4f}" for v in LB.values())
              + "  Ref(realized S) L " + " ".join(f"{v:.4f}" for v in Lref.values()))
    json.dump(pred, open(os.path.join(OUT, "predictions.json"), "w"), indent=1)


def schedules_round1():
    R = json.load(open(os.path.join(OUT, "round1_predictions.json")))
    for rk in R["ranks"].values():
        for x in rk["runs"]:
            knots_json(family(x["S0"], x["c"], x["p"], x["b"]), os.path.join(SCHED, f"{x['name']}.json"),
                       f"round1 {x['role']}: S0={x['S0']} c={x['c']} p={x['p']} b={x['b']} tau_b={TAU_B}", every=50)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["wave1", "round1", "round1_schedules", "replay"])
    ap.add_argument("--ref16"); ap.add_argument("--ref256")
    a = ap.parse_args()
    if a.cmd == "wave1":
        wave1()
    elif a.cmd == "round1":
        round1(a.ref16, a.ref256)
    elif a.cmd == "replay":
        replay(a.ref16, a.ref256)
    else:
        schedules_round1()


if __name__ == "__main__":
    main()

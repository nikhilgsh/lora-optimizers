"""FSL (Liu et al. 2026 eq. E.1) for the merged-rule Nystrom lr-schedule ranking: LLM B128 vs the CE toy.

Rate: the realized merged step S_k. Under --cw_merged_fro, ||(alpha/r)(B dA + dB A)||_F = lr by construction;
the logs confirm it (merged_tangent_over_lr_median and tangent_step_norm_median / lr, printed per run), so
S_k = lr_k, taken from the exact scheduler formula (update k uses scheduler step k-1) instead of interpolating the
100-step logs (which would round the WSD knee). The toy's merged rule has the same identity (optim.merged_fro_step).

Fits: lora_playground.s_loss_model.fit_joint (law "fsl", Huber 1e-3 on log loss), groups = r-side arms
(identity = one-sided, whitened), shared shape, arm-specific L_inf and progress scale kappa. Eval points >= MIN_STEP.

Stages:
  llm  : joint fit, per-arm fits, leave-one-schedule-out, B16 prediction under two batch laws, partial-B16 check.
  toy  : joint fit on sweep-G cells (knobmap/G onesided lin/wsd50/cos; snr_schedule/scan_G whitened lin/cos/quad),
         LLM-vs-toy dimensionless parameters, one-at-a-time parameter transplant -> tuned schedule ranking,
         onesided-arm fit per knob-map setting.

    python scripts/analysis/schedule_fsl_mfro.py llm|toy [--n_starts 128] [--n_jobs 30]
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os

import numpy as np

from lora_playground import fsl_fit as F
from lora_playground import s_loss_model as M
from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
OUT = os.path.join(ROOT, "results/schedule_fsl")
MIN_STEP = 250
B0 = 128
PFX = "logs/mfro_lowrank_{}_k256_llama32_openmath_r256_{}"
LLM_GROUPS = {"id": ["lin0_onesided", "lin0_onesided_lrbr", "wsd50_onesided"],
              "wh": ["lin0", "lin0", "cos", "cos_lrbr", "hold0sq_lr051", "hold0sq_lrbr"]}
B16_GROUPS = ["lin0_onesided", "wsd50_onesided"]
SCHEDS = ("lin", "wsd50", "cos", "quad")


# ------------------------------------------------------------------ schedules (per-step lr multiplier, k = 1..T)
def lam_llm(kind, T, hold_frac=None, p=None):
    s = np.arange(T, dtype=float)  # scheduler step used by update s+1
    if kind == "linear":
        return np.maximum(0.0, (T - s) / T)
    if kind == "cosine":
        return 0.5 * (1 + np.cos(np.pi * s / T))
    if kind == "hold_power":
        H = hold_frac * T
        u = np.clip((s - H) / max(T - H, 1e-12), 0, None)
        return np.where(s < H, 1.0, np.maximum(0.0, 1 - u) ** p)
    raise ValueError(kind)


def sched_name(kind, hold_frac, p):
    if kind == "linear":
        return "lin"
    if kind == "cosine":
        return "cos"
    if kind == "hold_power" and p == 1.0 and hold_frac == 0.5:
        return "wsd50"
    if kind == "hold_power" and p == 2.0 and hold_frac == 0.0:
        return "quad"
    return f"{kind}{hold_frac}_{p}"


def llm_run(path):
    cfg, ev, ms, tsn = None, {}, [], []
    for line in open(path):
        if '"event": "config"' in line:
            cfg = json.loads(line)
        elif '"event": "eval"' in line:
            e = json.loads(line)
            if e.get("eval_loss") is not None and math.isfinite(e["eval_loss"]):
                ev[e["step"]] = e["eval_loss"]
        elif '"event": "merged_step"' in line:
            e = json.loads(line)
            ms.append((e["step"], e["lr"], e["merged_tangent_over_lr_median"]))
        elif '"event": "optim_step"' in line:
            e = json.loads(line)
            if e.get("tangent_step_norm_median") is not None:
                tsn.append((e["step"], e["tangent_step_norm_median"]))
    a = cfg["_cli_args"]
    T, lr = cfg["max_steps"], cfg["lr"]
    lam = lam_llm(a["lr_scheduler_type"], T, a.get("hold_frac"), a.get("decay_power"))
    S = lr * lam
    # verification: logged lr at merged_step k vs exact schedule; realized merged step / lr
    lr_err = max((abs(l - S[k - 1]) / lr for k, l, _ in ms), default=float("nan"))
    ratio_m = [m for _, _, m in ms]
    ratio_t = [t / S[k - 1] for k, t in tsn if S[k - 1] > 1e-3 * lr]
    return dict(S=S, eval=ev, lr=lr, T=T, B=cfg["global_batch_size"],
                sched=sched_name(a["lr_scheduler_type"], a.get("hold_frac"), a.get("decay_power")),
                path=path, lr_err=lr_err, ratio_merged=(min(ratio_m), max(ratio_m)) if ratio_m else None,
                ratio_tsn=(min(ratio_t), max(ratio_t)) if ratio_t else None)


def load_llm(bs="b128"):
    out, seen = {}, set()
    for arm, gs in LLM_GROUPS.items():
        runs = []
        for g in gs:
            for suf in ("", "_hi"):
                d = PFX.format(g, bs) + suf
                for f in sorted(glob.glob(f"{d}/run_info/logs/log_*.out")):
                    if f in seen:
                        continue
                    seen.add(f)
                    r = llm_run(f)
                    if r["T"] in r["eval"]:
                        runs.append(dict(r, arm=arm))
        out[arm] = runs
    return out


def load_b16():
    runs = []
    for g in B16_GROUPS:
        for f in sorted(glob.glob(f"{PFX.format(g, 'b16')}/run_info/logs/log_*.out")):
            runs.append(dict(llm_run(f), arm="id"))
    return runs


# ------------------------------------------------------------------ toy
TOY_DIR = os.path.join(ROOT, "results/lora_teacher_ce")


def lam_toy(knobs, T):
    t = np.arange(T, dtype=float)
    s = knobs["schedule"]
    if s == "linear":
        return np.maximum(0.0, (T - t) / T)
    if s == "cos":
        return 0.5 * (1 + np.cos(np.pi * t / T))
    if s == "wsd":
        n = max(1, int(round(knobs.get("wsd_frac", 0.1) * T)))
        return np.minimum(1.0, (T - t) / n)
    if s == "poly":
        return ((T - t) / T) ** knobs.get("poly_p", 2.0)
    if s == "constant":
        return np.ones(T)
    raise ValueError(s)


def toy_sched(knobs):
    s = knobs["schedule"]
    if s == "wsd":
        return f"wsd{int(round(100 * knobs.get('wsd_frac', 0.1)))}"
    return {"linear": "lin", "cos": "cos", "poly": "quad"}.get(s, s)


def toy_run(r):
    T = r["T"]
    S = r["lr"] * lam_toy(r["knobs"], T)
    # curve: [step, loss, lr used at that step]; check against the reconstructed schedule
    chk = max((abs(lr - S[min(k, T - 1)]) / r["lr"] for k, _, lr in r["curve"] if k < T), default=0.0)
    ev = {int(k): float(l) for k, l, _ in r["curve"] if k > 0}
    ev[T] = float(r["final"])
    return dict(S=S, eval=ev, lr=r["lr"], T=T, sched=toy_sched(r["knobs"]), seed=r["seed"], opt=r["opt"],
                lr_err=chk)


def load_toy_file(path, opts):
    op = gzip.open if path.endswith(".gz") else open
    runs = []
    with op(path, "rt") as fh:
        for line in fh:
            d = json.loads(line)
            if d.get("cmd") not in ("km_rows", "scan"):
                continue
            for r in d["runs"]:
                if r["opt"] in opts and r["knobs"]["schedule"] != "constant":
                    runs.append(toy_run(r))
    return runs


def load_toy():
    one = load_toy_file(os.path.join(TOY_DIR, "knobmap/G.jsonl.gz"), {"nys_onesided_mfro"})
    wh = load_toy_file(os.path.join(TOY_DIR, "snr_schedule/scan_G.jsonl"), {"nys_mfro"})
    return {"id": one, "wh": wh}


# ------------------------------------------------------------------ fit helpers
def fit(groups, n_starts, n_jobs, seed=0):
    th, cost, _, _ = M.fit_joint(groups, law="fsl", rate="S", min_step=MIN_STEP, n_starts=n_starts, seed=seed,
                                 n_jobs=n_jobs)
    return th, cost


def gparams(th, G):
    return [p for p, _ in M.group_params(th, G, "fsl")]


def pred_final(p, S):
    return float(F.predict(p, S, [len(S)])[0])


def run_rmse(p, r):
    ks = sorted(k for k in r["eval"] if k >= MIN_STEP)
    pr = F.predict(p, r["S"], ks)
    act = np.array([r["eval"][k] for k in ks])
    return float(np.sqrt(np.mean((pr - act) ** 2))), float(pr[-1]), float(act[-1])


def terms_end(p, S):
    """(L_inf, progress term T1, noise term T2) at the last step."""
    L_inf, lC1, lB1, a1 = p[:4]
    t = S.sum()
    T1 = math.exp(lC1) * (math.exp(lB1) + t) ** (-a1)
    return L_inf, T1, pred_final(p, S) - L_inf - T1


def tuned(rows):
    """{sched: (best final, lr)} over the tried lrs. rows: [(sched, lr, final)]."""
    best = {}
    for s, lr, L in rows:
        if s not in best or L < best[s][0]:
            best[s] = (L, lr)
    return best


def batch_transfer(p, law, B):
    """FSL params and rate factor at batch B from a fit at B0, same lr schedule.
    sgd  (Li et al. 2025): t = sum eta (B-free); noise intensity eta/B -> C2 * B0/B.
    sign (Li et al. 2026, arXiv:2611.16560 Sec. 3): t = sqrt(B) sum eta; intensity eta/sqrt(B) per unit t, so the
         noise weight per step is eta^2 (B-free): rate r' = sqrt(B/B0) eta, and C2 * B0/B keeps C2 r'^2 = C2 eta^2.
    none: no batch dependence (control)."""
    q = np.array(p, dtype=float)
    if law == "none":
        return q, 1.0
    q[4] += math.log(B0 / B)
    return q, (math.sqrt(B / B0) if law == "sign" else 1.0)


def sched_rate(sched, peak, T):
    kind = {"lin": ("linear", None, None), "cos": ("cosine", None, None), "wsd50": ("hold_power", 0.5, 1.0),
            "quad": ("hold_power", 0.0, 2.0)}[sched]
    return peak * lam_llm(kind[0], T, kind[1], kind[2])


def tuned_continuous(p, T, peaks, scheds=SCHEDS):
    out = {}
    for s in scheds:
        Ls = [pred_final(p, sched_rate(s, pk, T)) for pk in peaks]
        i = int(np.argmin(Ls))
        out[s] = (Ls[i], float(peaks[i]), i in (0, len(peaks) - 1))
    return out


# ------------------------------------------------------------------ stage: LLM
def stage_llm(args):
    data = load_llm()
    lines = []
    P = lines.append
    P("# rate verification (S = realized merged step): per run, max |logged lr - exact schedule|/peak, "
      "range of merged_tangent_over_lr_median, range of tangent_step_norm_median / lr_k")
    for arm, rs in data.items():
        for r in rs:
            P(f"  {arm} {r['sched']:<6} lr {r['lr']:<5g} final {r['eval'][r['T']]:.5f}  lr_err {r['lr_err']:.1e}  "
              f"merged/lr {r['ratio_merged']}  tsn/lr {tuple(round(x, 5) for x in r['ratio_tsn']) if r['ratio_tsn'] else None}")
    groups = [data["id"], data["wh"]]
    th, cost = fit(groups, args.n_starts, args.n_jobs)
    ps = gparams(th, 2)
    names = ["L_inf", "logC1", "logB1", "a1", "logC2", "logB2", "a2"]
    P(f"\n# joint FSL fit (shared shape; arm-specific L_inf, kappa), eval >= {MIN_STEP}, cost {cost:.3e}")
    for arm, p in zip(("id", "wh"), ps):
        P(f"  {arm}: " + " ".join(f"{n} {v:+.4g}" for n, v in zip(names, p)))
    P("  per-run RMSE (loss units) and final pred vs actual")
    fitq = {}
    for arm, p, rs in zip(("id", "wh"), ps, groups):
        for r in rs:
            e, pf, af = run_rmse(p, r)
            fitq[f"{arm}/{r['sched']}/{r['lr']:g}"] = (e, pf, af)
            P(f"    {arm} {r['sched']:<6} lr {r['lr']:<5g} rmse {e:.5f}  final pred {pf:.5f} act {af:.5f} err {pf - af:+.5f}")
    allrmse = float(np.sqrt(np.mean([v[0] ** 2 for v in fitq.values()])))
    P(f"  pooled RMSE {allrmse:.5f}")

    # leave-one-schedule-out
    P("\n# leave-one-schedule-out (joint fit without that schedule in either arm; tuned = best over the tried lrs)")
    P(f"  {'arm':<3} {'sched':<6} {'meas tuned':>10} {'(lr)':>6} {'LOO pred':>9} {'(lr)':>6} {'err':>8}   all-in pred")
    loo = {}
    for s in SCHEDS:
        tr = [[r for r in g if r["sched"] != s] for g in groups]
        if not any(r["sched"] == s for g in groups for r in g):
            continue
        thl, _ = fit(tr, args.n_starts, args.n_jobs, seed=1)
        pl = gparams(thl, 2)
        for gi, arm in enumerate(("id", "wh")):
            ho = [r for r in groups[gi] if r["sched"] == s]
            if not ho:
                continue
            meas = tuned([(s, r["lr"], r["eval"][r["T"]]) for r in ho])[s]
            pred = tuned([(s, r["lr"], pred_final(pl[gi], r["S"])) for r in ho])[s]
            allin = tuned([(s, r["lr"], pred_final(ps[gi], r["S"])) for r in ho])[s]
            loo[(arm, s)] = dict(meas=meas, pred=pred, allin=allin)
            P(f"  {arm:<3} {s:<6} {meas[0]:>10.5f} {meas[1]:>6g} {pred[0]:>9.5f} {pred[1]:>6g} {pred[0] - meas[0]:>+8.5f}   {allin[0]:.5f}")
    for arm in ("id", "wh"):
        ks = [s for s in SCHEDS if (arm, s) in loo]
        rm = sorted(ks, key=lambda s: loo[(arm, s)]["meas"][0])
        rp = sorted(ks, key=lambda s: loo[(arm, s)]["pred"][0])
        P(f"  {arm}: measured ranking {' < '.join(rm)} ; LOO-predicted ranking {' < '.join(rp)} ; "
          f"{'match' if rm == rp else 'MISMATCH'}")
    allk = sorted(loo, key=lambda k: loo[k]["meas"][0])
    allp = sorted(loo, key=lambda k: loo[k]["pred"][0])
    P(f"  pooled (both arms): measured {' < '.join('/'.join(k) for k in allk)}")
    P(f"                      LOO pred {' < '.join('/'.join(k) for k in allp)}")
    loo_mae = float(np.mean([abs(v["pred"][0] - v["meas"][0]) for v in loo.values()]))
    P(f"  LOO mean |err| on tuned finals {loo_mae:.5f}")

    # B16 prediction, identity arm
    b16 = load_b16()
    P("\n# B16 identity arm, 9000 steps, same tokens. Tried lrs from the running jobs' configs.")
    for r in b16:
        P(f"  b16 {r['sched']:<6} lr {r['lr']:<5g} last eval {max(r['eval'])} -> {r['eval'][max(r['eval'])]:.5f}  "
          f"merged/lr {r['ratio_merged']}")
    # per-arm near-optimal envelope for the identity arm (fit_multistart on the identity runs only)
    ms = F.fit_multistart(data["id"], rate="S", min_step=MIN_STEP, n_starts=args.n_starts, n_jobs=args.n_jobs)
    env = F.near_optimal(ms, eps=0.05)[:20]
    cands = [("joint", ps[0])] + [(f"id-only#{i}", p) for i, p in enumerate(env)]
    res = {}
    P(f"  identity-only multistart: {len(F.near_optimal(ms, 0.05))} fits within 5% of best loss (using <= 20)")
    for law in ("sgd", "sign", "none"):
        for nm, p in cands:
            q, f = batch_transfer(p, law, 16)
            # partial-data check: B16 evals seen so far (>= 500)
            errs = []
            for r in b16:
                ks = sorted(k for k in r["eval"] if k >= 500)
                pr = F.predict(q, f * r["S"], ks)
                errs.extend(pr - np.array([r["eval"][k] for k in ks]))
            fin = tuned([(r["sched"], r["lr"], pred_final(q, f * r["S"])) for r in b16])
            gap = fin["wsd50"][0] - fin["lin"][0]
            res[(law, nm)] = dict(rmse=float(np.sqrt(np.mean(np.square(errs)))), bias=float(np.mean(errs)),
                                  gap=gap, lin=fin["lin"], wsd=fin["wsd50"])
    P(f"  {'law':<5} {'fit':<10} {'partial rmse':>12} {'bias':>8} {'tuned lin (lr)':>18} {'tuned wsd50 (lr)':>18} {'wsd50-lin':>10}")
    for (law, nm), v in res.items():
        if nm in ("joint", "id-only#0"):
            P(f"  {law:<5} {nm:<10} {v['rmse']:>12.5f} {v['bias']:>+8.5f} {v['lin'][0]:>11.5f} ({v['lin'][1]:g}) "
              f"{v['wsd'][0]:>11.5f} ({v['wsd'][1]:g}) {v['gap']:>+10.5f}")
    best_law = min(("sgd", "sign"), key=lambda l: res[(l, "joint")]["rmse"])
    gaps_best = [v["gap"] for (law, _), v in res.items() if law == best_law]
    gaps_both = [v["gap"] for (law, _), v in res.items() if law in ("sgd", "sign")]
    point = res[(best_law, "joint")]["gap"]
    lo = min(gaps_both) - loo_mae
    hi = max(gaps_both) + loo_mae
    # (B) FSL fitted to the B16 trajectories seen so far (identity arm, eval >= 500), extrapolated to 9000
    msb = F.fit_multistart(b16, rate="S", min_step=500, n_starts=args.n_starts, n_jobs=args.n_jobs)
    envb = F.near_optimal(msb, eps=0.05)[:20]
    gb = []
    for i, p in enumerate(envb):
        fin = tuned([(r["sched"], r["lr"], pred_final(p, r["S"])) for r in b16])
        gb.append(fin["wsd50"][0] - fin["lin"][0])
        if i == 0:
            rm = np.sqrt(np.mean(np.concatenate([F.predict(p, r["S"], sorted(k for k in r["eval"] if k >= 500))
                                                 - np.array([r["eval"][k] for k in sorted(r["eval"]) if k >= 500])
                                                 for r in b16]) ** 2))
            P(f"  (B) B16-partial FSL fit: in-sample rmse {rm:.5f}; params " + " ".join(f"{v:+.4g}" for v in p))
            for r in b16:
                P(f"      {r['sched']:<6} lr {r['lr']:<5g} pred final(9000) {pred_final(p, r['S']):.5f}")
            P(f"      tuned lin {fin['lin'][0]:.5f} ({fin['lin'][1]:g}), tuned wsd50 {fin['wsd50'][0]:.5f} ({fin['wsd50'][1]:g}), "
              f"wsd50-lin {gb[0]:+.5f}")
    P(f"  (B) envelope over {len(envb)} near-optimal fits: [{min(gb):+.5f}, {max(gb):+.5f}]")
    res[("partialfit", "best")] = dict(gap=gb[0], envelope=[min(gb), max(gb)])
    P(f"  batch law with lower partial-B16 RMSE: {best_law}")
    P(f"  envelope over fits, {best_law}: [{min(gaps_best):+.5f}, {max(gaps_best):+.5f}]; over sgd+sign: "
      f"[{min(gaps_both):+.5f}, {max(gaps_both):+.5f}]")
    P(f"  PREDICTION tuned WSD50 - tuned linear (B16, identity, best of tried lrs) = {point:+.5f}, "
      f"interval [{lo:+.5f}, {hi:+.5f}] (fit/law envelope widened by the LOO mean |err| {loo_mae:.5f})")

    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(theta=list(map(float, th)), params={"id": list(map(float, ps[0])), "wh": list(map(float, ps[1]))},
                   fitq=fitq, loo={"/".join(k): v for k, v in loo.items()},
                   b16={f"{k[0]}/{k[1]}": v for k, v in res.items()}, point=point, interval=[lo, hi],
                   best_law=best_law, min_step=MIN_STEP),
              open(os.path.join(OUT, f"mfro_llm_fit_ms{MIN_STEP}.json"), "w"), indent=1, default=str)
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(OUT, f"mfro_llm_section_ms{MIN_STEP}.txt"), "w").write(txt + "\n")


# ------------------------------------------------------------------ stage: toy
def dimless(p, S_ref):
    """Dimensionless FSL description at the end of reference run S_ref (tuned identity-arm linear)."""
    t = S_ref.sum()
    L_inf, T1, T2 = terms_end(p, S_ref)
    return dict(a1=p[3], a2=p[6], b1=math.exp(p[2]) / t, b2=math.exp(p[5]) / t, rho=T2 / T1,
                excess=(T1 + T2) / pred_final(p, S_ref), L_inf=L_inf, T1=T1, T2=T2)


def transplant(p, S_ref, key, val):
    """p with one dimensionless parameter set to `val`, the other end-of-run quantities held:
    a1/b1 -> C1 rescaled to keep T1; a2/b2 -> C2 rescaled to keep T2; rho -> C2 rescaled to T2 = rho T1."""
    q = np.array(p, dtype=float)
    t = S_ref.sum()
    _, T1, T2 = terms_end(q, S_ref)
    if key == "a1":
        q[3] = val
    elif key == "b1":
        q[2] = math.log(val * t)
    elif key == "a2":
        q[6] = val
    elif key == "b2":
        q[5] = math.log(val * t)
    if key in ("a1", "b1"):
        _, T1n, _ = terms_end(q, S_ref)
        q[1] += math.log(T1 / T1n)
    elif key in ("a2", "b2"):
        _, _, T2n = terms_end(q, S_ref)
        q[4] += math.log(T2 / T2n)
    elif key == "rho":
        q[4] += math.log(val * T1 / T2)
    return q


def ranking(p, T, lr_ref):
    peaks = lr_ref * np.exp(np.linspace(np.log(0.25), np.log(4.0), 25))
    tc = tuned_continuous(p, T, peaks)
    order = sorted(tc, key=lambda s: tc[s][0])
    return tc, order


def stage_toy(args):
    llm = json.load(open(os.path.join(OUT, f"mfro_llm_fit_ms{MIN_STEP}.json")))
    data_l = load_llm()
    toy = load_toy()
    lines = []
    P = lines.append
    P(f"# toy runs: id {len(toy['id'])}, wh {len(toy['wh'])}; max schedule reconstruction err "
      f"{max(r['lr_err'] for g in toy.values() for r in g):.1e}")
    th, cost = fit([toy["id"], toy["wh"]], args.n_starts, args.n_jobs)
    pt = gparams(th, 2)
    names = ["L_inf", "logC1", "logB1", "a1", "logC2", "logB2", "a2"]
    P(f"# toy joint FSL fit (loss = KL to teacher), eval >= {MIN_STEP}, cost {cost:.3e}")
    for arm, p in zip(("id", "wh"), pt):
        P(f"  {arm}: " + " ".join(f"{n} {v:+.4g}" for n, v in zip(names, p)))
    rm = {}
    for arm, p in zip(("id", "wh"), pt):
        for r in toy[arm]:
            rm.setdefault((arm, r["sched"]), []).append(run_rmse(p, r))
    for k, v in sorted(rm.items()):
        e = np.array(v)
        P(f"  {k[0]} {k[1]:<6} n {len(v):>2}  rmse {np.sqrt(np.mean(e[:, 0] ** 2)):.2e}  "
          f"mean final err {np.mean(e[:, 1] - e[:, 2]):+.2e} (finals ~{np.mean(e[:, 2]):.4f})")
    # tuned per (arm, sched): measured (mean over seeds at each lr) vs fit
    P("  tuned finals, measured (seed-mean) vs fit at the tried lrs:")
    for arm, p in zip(("id", "wh"), pt):
        rows_m, rows_p = {}, []
        for r in toy[arm]:
            rows_m.setdefault((r["sched"], r["lr"]), []).append(r["eval"][r["T"]])
        mt = tuned([(s, lr, float(np.mean(v))) for (s, lr), v in rows_m.items()])
        ptd = tuned([(r["sched"], r["lr"], pred_final(p, r["S"])) for r in toy[arm]])
        for s in sorted(mt, key=lambda s: mt[s][0]):
            P(f"    {arm} {s:<6} meas {mt[s][0]:.6f} (lr {mt[s][1]:g})  fit {ptd[s][0]:.6f} (lr {ptd[s][1]:g})")

    # dimensionless comparison at each system's tuned identity-arm linear run
    pl = [np.array(llm["params"]["id"]), np.array(llm["params"]["wh"])]
    lin_l = min((r for r in data_l["id"] if r["sched"] == "lin"), key=lambda r: r["eval"][r["T"]])
    lin_t = min((r for r in toy["id"] if r["sched"] == "lin" and r["seed"] == 0), key=lambda r: r["eval"][r["T"]])
    dl, dt = dimless(pl[0], lin_l["S"]), dimless(pt[0], lin_t["S"])
    P(f"\n# LLM vs toy, identity arm, at the end of the tuned linear run (LLM lr {lin_l['lr']:g}, toy lr {lin_t['lr']:g})")
    P("  a1 = progress exponent; a2 = noise-forgetting exponent; b1 = B1/t_T, b2 = B2/t_T (offsets in units of the run's")
    P("  intrinsic time t_T = sum S); rho = T2/T1 = noise term / progress term at T; excess = (T1+T2)/L_T")
    P(f"  {'param':<7} {'LLM':>10} {'toy':>10}")
    for k in ("a1", "a2", "b1", "b2", "rho", "excess"):
        P(f"  {k:<7} {dl[k]:>10.4g} {dt[k]:>10.4g}")
    tcl, ol = ranking(pl[0], lin_l["T"], lin_l["lr"])
    tct, ot = ranking(pt[0], lin_t["T"], lin_t["lr"])
    P(f"  fit-implied tuned ranking (continuous peak, identity-arm params): LLM {' < '.join(ol)} ; toy {' < '.join(ot)}")
    P("    LLM: " + ", ".join(f"{s} {tcl[s][0]:.5f}@{tcl[s][1]:.3g}{'(EDGE)' if tcl[s][2] else ''}" for s in SCHEDS))
    P("    toy: " + ", ".join(f"{s} {tct[s][0]:.6f}@{tct[s][1]:.3g}{'(EDGE)' if tct[s][2] else ''}" for s in SCHEDS))

    P("\n# transplant: one LLM parameter into the toy fit (and toy into LLM), others' end-of-run terms held; tuned ranking")
    P(f"  {'param':<6} {'toy <- LLM value':<44} {'LLM <- toy value':<44}")
    flips = {}
    for k in ("a1", "a2", "b1", "b2", "rho"):
        qt = transplant(pt[0], lin_t["S"], k, dl[k])
        ql = transplant(pl[0], lin_l["S"], k, dt[k])
        a, oa = ranking(qt, lin_t["T"], lin_t["lr"])
        b, ob = ranking(ql, lin_l["T"], lin_l["lr"])
        flips[k] = (oa, ob)
        P(f"  {k:<6} {' < '.join(oa):<44} {' < '.join(ob):<44}")
        P(f"         toy wsd50-lin {a['wsd50'][0] - a['lin'][0]:+.2e} cos-lin {a['cos'][0] - a['lin'][0]:+.2e}"
          f"   LLM wsd50-lin {b['wsd50'][0] - b['lin'][0]:+.2e} cos-lin {b['cos'][0] - b['lin'][0]:+.2e}")

    # knob map: identity-arm-only fits per setting
    P("\n# knob map: identity-arm (nys_onesided_mfro lin/wsd50/cos) FSL per knob setting; measured tuned gaps (seed 0)")
    P(f"  {'knob':<8} {'a1':>6} {'a2':>6} {'b2':>8} {'rho':>8} {'meas wsd-lin':>13} {'meas cos-lin':>13} {'fit wsd-lin':>12} {'fit cos-lin':>12}")
    knob_rows = {}
    for f in sorted(glob.glob(os.path.join(TOY_DIR, "knobmap/*.jsonl.gz"))):
        name = os.path.basename(f).replace(".jsonl.gz", "")
        rs = [r for r in load_toy_file(f, {"nys_onesided_mfro"}) if any(k >= MIN_STEP for k in r["eval"])]
        if len({r["sched"] for r in rs}) < 3:
            continue
        ms = F.fit_multistart(rs, rate="S", min_step=MIN_STEP, n_starts=max(32, args.n_starts // 2), n_jobs=args.n_jobs)
        p = ms[0][0]
        lin = min((r for r in rs if r["sched"] == "lin"), key=lambda r: r["eval"][r["T"]])
        d = dimless(p, lin["S"])
        mt = tuned([(r["sched"], r["lr"], r["eval"][r["T"]]) for r in rs])
        ft = tuned([(r["sched"], r["lr"], pred_final(p, r["S"])) for r in rs])
        knob_rows[name] = dict(d, meas_wsd=mt["wsd50"][0] - mt["lin"][0], meas_cos=mt["cos"][0] - mt["lin"][0],
                               fit_wsd=ft["wsd50"][0] - ft["lin"][0], fit_cos=ft["cos"][0] - ft["lin"][0])
        v = knob_rows[name]
        P(f"  {name:<8} {v['a1']:>6.3f} {v['a2']:>6.3f} {v['b2']:>8.3g} {v['rho']:>8.3g} {v['meas_wsd']:>+13.2e} "
          f"{v['meas_cos']:>+13.2e} {v['fit_wsd']:>+12.2e} {v['fit_cos']:>+12.2e}")
    json.dump(dict(params={"id": list(map(float, pt[0])), "wh": list(map(float, pt[1]))}, dimless_llm=dl, dimless_toy=dt,
                   flips=flips, knobs=knob_rows), open(os.path.join(OUT, f"mfro_toy_fit_ms{MIN_STEP}.json"), "w"), indent=1, default=str)
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(OUT, f"mfro_toy_section_ms{MIN_STEP}.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("llm", "toy"))
    ap.add_argument("--n_starts", type=int, default=128)
    ap.add_argument("--n_jobs", type=int, default=30)
    ap.add_argument("--min_step", type=int, default=MIN_STEP)
    a = ap.parse_args()
    MIN_STEP = a.min_step
    {"llm": stage_llm, "toy": stage_toy}[a.stage](a)

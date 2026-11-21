"""Two-stage test of the shared-step loss model in the deep residual toy (F20 setting, PoLoRA per pair).

Stage 1 (`fit`): fit eq (1) of ~/scikb/docs/proofs/sstar.md,
    L(S) = L0 + Abar (S/S0)^-kappa + F (S/S0)^nu,       S0 = S* (ladder vertex of the seed-mean curve),
by nonlinear least squares in ln S to the seed-mean ladder of existing deep-toy runs (one JSON per seed), with
bootstrap-over-seeds CIs, and a 3-parameter quadratic in ln S as reference. The noise scale is the seed sd of L at
each rate (and its standard error sd/sqrt(n_seeds), the noise of the mean curve that is fitted).

Stage 2 (`sweep`, `readout`): layer j's step is m*S, the other layers' S (per-layer multiplier on the polar step, so
the merged step of layer j scales by exactly m); optional extra weight-space gradient noise xi ~ N(0, sigma^2) on
layer j, entering the factor gradients as B^T xi and xi A^T. Per-layer floor F_i = L_T - L_T[layer i's BA replaced by
its drained BA] (drain: 500 steps at eta/10); progress share q_i = (L_init - L_drained[only layer i trains]) normalized
over i. Predictions of ΔL(m) = L(m) - L(1):
    (sep) Δ = q_j Abar s^-kappa (m^-kappa - 1) + p_j F s^nu (m^nu - 1)
    (agg) Δ = Abar s^-kappa [(1 + q_j (m - 1))^-kappa - 1] + p_j F s^nu (m^nu - 1)      (S_hat = sum_i q_i S_i, c = 1)
with s = S/S*, (Abar, F, kappa, nu) from stage 1, p_j = F_j / sum_i F_i. Under noise the floor term F s^nu is scaled by the
measured drained-floor ratio F_meas(noise on) / F_meas(noise off) of the m = 1 cells at the same S.

Usage:
  python scripts/toy/toy.py layer_step fit --glob 'results/toy/fan/fine_D4_s*_r{r}.json' --ranks 16,256 --out results/toy/layer_step/stage1.json
  python scripts/toy/toy.py layer_step sweep --rank 16 --seed 1 --stage1 results/toy/layer_step/stage1.json --out ...
  python scripts/toy/toy.py layer_step readout --runs 'results/toy/layer_step/sweep_r16_s*.json' --stage1 ... --out ...
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np

from lora_playground.toy.analysis import ladder_optimum


# ---------------------------------------------------------------- stage 1: fit eq (1)

def eq1(y, L0, A, F, k, n):
    """eq (1) in y = ln(S/S0)."""
    return L0 + A * np.exp(-k * y) + F * np.exp(n * y)


def fit_eq1(y, L, x_init=None):
    """Multistart (12 starts) least squares of eq (1); x_init: single warm start instead (bootstrap)."""
    from scipy.optimize import least_squares
    best = None
    starts = [x_init] if x_init is not None else [[L.min() - 0.05, 0.05, 0.02, k0, n0] for k0 in (0.3, 1.0, 2.0) for n0 in (0.5, 1.0, 2.0, 4.0)]
    for x0 in starts:
        if True:
            r = least_squares(lambda p: eq1(y, *p) - L, x0, bounds=([-np.inf, 0, 0, 1e-4, 1e-4], [np.inf, np.inf, np.inf, 20, 20]),
                              max_nfev=20000)
            if best is None or r.cost < best.cost:
                best = r
    return best.x


def load_ladders(pattern, rank):
    files = sorted(glob.glob(pattern.format(r=rank)))
    Ls, lnS, lrs = [], [], None
    for f in files:
        d = json.load(open(f)); v = d["res"][str(rank)]
        Ls.append(v["loss"]); lnS.append(np.log(v["Sbar"])); lrs = d["lrs"]
    return files, np.array(Ls), np.array(lnS), np.array(lrs)


def stage1_rank(Ls, lnS, n_boot=1000, window=None, seed=0):
    """Ls, lnS: seeds x rates. Fit the seed-mean curve; window = max |ln(S/S*)| kept (None = full ladder)."""
    ns = Ls.shape[0]
    def one(idx, x_init=None):
        L, x = Ls[idx].mean(0), lnS[idx].mean(0)
        x0 = math.log(ladder_optimum(np.exp(x), L)["x_star"]); y = x - x0
        keep = np.ones_like(y, bool) if window is None else np.abs(y) <= window
        p = fit_eq1(y[keep], L[keep], x_init)
        return p, x0, y, L, keep
    p, x0, y, L, keep = one(np.arange(ns))
    res = eq1(y[keep], *p) - L[keep]
    qc = np.polyfit(y[keep], L[keep], 2); resq = np.polyval(qc, y[keep]) - L[keep]
    sd = Ls.std(0, ddof=1)[keep]; sem = sd / math.sqrt(ns)
    rng = np.random.default_rng(seed); boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, ns, ns)
        if len(set(idx.tolist())) < 2:
            continue
        boot.append(one(idx, p)[0])
    boot = np.array(boot)
    ci = lambda c: [float(np.percentile(boot[:, c], 2.5)), float(np.percentile(boot[:, c], 97.5))]
    Lfit = lambda yy: eq1(yy, *p)
    ys = np.linspace(y[keep].min(), y[keep].max(), 2001); S_fit = math.exp(x0 + ys[np.argmin(Lfit(ys))])
    rms = lambda r: float(np.sqrt(np.mean(r ** 2)))
    return {"S0": math.exp(x0), "S_star_fit": S_fit, "n_seeds": ns, "n_points": int(keep.sum()), "window": window,
            "params": dict(zip(["L0", "Abar", "F", "kappa", "nu"], map(float, p))),
            "ci95": {"kappa": ci(3), "nu": ci(4), "Abar": ci(1), "F": ci(2)},
            "boot_median": {"kappa": float(np.median(boot[:, 3])), "nu": float(np.median(boot[:, 4]))},
            "rms_eq1": rms(res), "rms_quad": rms(resq), "sd_median": float(np.median(sd)), "sem_median": float(np.median(sem)),
            "max_abs_res_over_sd": float(np.max(np.abs(res) / sd)), "max_abs_res_over_sem": float(np.max(np.abs(res) / sem)),
            "frac_within_sem": float(np.mean(np.abs(res) <= sem)),
            "per_point": {"y": y[keep].tolist(), "L": L[keep].tolist(), "res_eq1": res.tolist(), "res_quad": resq.tolist(),
                          "sd": sd.tolist(), "sem": sem.tolist()}}


def cmd_fit(argv):
    p = argparse.ArgumentParser(); p.add_argument("--glob", required=True); p.add_argument("--ranks", default="16,256")
    p.add_argument("--n_boot", type=int, default=1000); p.add_argument("--out", required=True)
    a = p.parse_args(argv); out = {"glob": a.glob, "ranks": {}}
    for r in [int(x) for x in a.ranks.split(",")]:
        files, Ls, lnS, lrs = load_ladders(a.glob, r)
        out["ranks"][str(r)] = {"files": files, "lrs": lrs.tolist(), "lnS_mean": lnS.mean(0).tolist(),
                                "full": stage1_rank(Ls, lnS, a.n_boot), "win4": stage1_rank(Ls, lnS, a.n_boot, window=math.log(4))}
        for k in ("full", "win4"):
            f = out["ranks"][str(r)][k]; pp = f["params"]
            print(f"r{r} {k:4s} n={f['n_points']} S*={f['S0']:.4g} kappa={pp['kappa']:.3f} {np.round(f['ci95']['kappa'], 3)} "
                  f"nu={pp['nu']:.3f} {np.round(f['ci95']['nu'], 3)} Abar={pp['Abar']:.4f} F={pp['F']:.4f} | rms eq1 {f['rms_eq1']:.4f} "
                  f"quad {f['rms_quad']:.4f} | seed sd {f['sd_median']:.4f} sem {f['sem_median']:.4f} max|res|/sem {f['max_abs_res_over_sem']:.2f}")
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)


# ---------------------------------------------------------------- stage 2: per-layer step multiplier

M_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)


def layer_floors(v, a, chunk=1024):
    """Per-layer floor by swap: F_i = L(BA_T) - L(BA_T with layer i's BA set to its drained BA), per rate; and the total
    F = L(BA_T) - L(BA_D). Float64 merged forward."""
    import torch
    from lora_playground.toy._nonlinear import set_mean
    st = v["state"]; M = st["M"]; BA_T, BA_D = st["BA_T"], st["BA_D"]; W0 = M["W0"].double().unsqueeze(1)
    Lm = lambda Wd: set_mean(lambda X, sl: deep_loss(X, sl, W0 + Wd, M, a), M["Xe"], chunk)
    with torch.no_grad():
        LT, LD = Lm(BA_T), Lm(BA_D); Fi = []
        for l in range(BA_T.shape[0]):
            W = BA_T.clone(); W[l] = BA_D[l]; Fi.append((LT - Lm(W)).tolist())
    return {"F_total": (LT - LD).tolist(), "F_layer": Fi}


def deep_loss(X, sl, Wm, M, a):
    from lora_playground.toy import deep
    return deep.loss(deep.forward_merged(X, Wm, M, a), M["Zt"][:, sl].double(), a)


def build_slots(i_star, i_2star, lrs, D, j, sigma, q_slots=True):
    """List of slot dicts: rate index, per-layer multiplier, noise flag, role."""
    slots = []
    for si, i in (("S*", i_star), ("2S*", i_2star)):
        for noise in ((False, True) if sigma > 0 else (False,)):
            for m in M_GRID:
                mult = [1.0] * D; mult[j] = m
                slots.append({"role": "sweep", "S": si, "i_lr": i, "m": m, "noise": noise, "mult": mult})
    if q_slots:
        for l in range(D):
            mult = [0.0] * D; mult[l] = 1.0
            slots.append({"role": "only", "S": "S*", "i_lr": i_star, "layer": l, "noise": False, "mult": mult})
    return slots


def cmd_sweep(argv):
    import torch
    from lora_playground.toy import deep
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, default=16); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--stage1", required=True); p.add_argument("--fit", default="full")
    p.add_argument("--ref_glob", default="results/toy/fan/fine_D4_s{s}_r{r}.json")
    p.add_argument("--layer", type=int, default=0); p.add_argument("--sigma", type=float, default=0.0)
    p.add_argument("--sigma_ladder", default="", help="calibration mode: base slot + one noise-on m=1 slot per sigma, + only-layer slots")
    p.add_argument("--steps", type=int, default=None, help="override T (timing pass only)")
    p.add_argument("--drain_steps", type=int, default=500); p.add_argument("--out", required=True)
    a2 = p.parse_args(argv)
    ref = json.load(open(a2.ref_glob.format(s=a2.seed, r=a2.rank)))
    a = deep.parse([]); [setattr(a, k, v) for k, v in ref["args"].items() if k not in ("out", "evals")]
    a.n_lora = a.depth; a.round_robin = False; a.xprobe_steps = []; a.evals = []
    a.drain_steps = a2.drain_steps; a.drain_factor = 0.1; a.seed = a2.seed
    if a2.steps:
        a.steps = a2.steps
    lrs = ref["lrs"]; s1 = json.load(open(a2.stage1))["ranks"][str(a2.rank)]
    lnS = np.array(s1["lnS_mean"]); S0 = s1[a2.fit]["S0"]
    i_star = int(np.argmin(np.abs(lnS - math.log(S0)))); i_2star = int(np.argmin(np.abs(lnS - math.log(2 * S0))))
    D = a.depth
    if a2.sigma_ladder:
        sig = [float(x) for x in a2.sigma_ladder.split(",")]
        slots = [{"role": "sweep", "S": "S*", "i_lr": i_star, "m": 1.0, "noise": False, "mult": [1.0] * D, "sigma": 0.0}]
        slots += [{"role": "calib", "S": "S*", "i_lr": i_star, "m": 1.0, "noise": True, "mult": [1.0] * D, "sigma": s} for s in sig]
        slots += [s for s in build_slots(i_star, i_2star, lrs, D, a2.layer, 0.0) if s["role"] == "only"]
    else:
        slots = build_slots(i_star, i_2star, lrs, D, a2.layer, a2.sigma)
        for s in slots:
            s["sigma"] = a2.sigma if s["noise"] else 0.0
    for s in slots:
        s.setdefault("sigma", 0.0)
    L = len(slots)
    lmult = torch.tensor([s["mult"] for s in slots], device="cuda").T.contiguous()
    lnoise = torch.zeros(D, L, device="cuda"); lnoise[a2.layer] = torch.tensor([s["sigma"] for s in slots], device="cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.perf_counter()
    v = deep.run(a2.rank, [lrs[s["i_lr"]] for s in slots], a, "cuda", lmult=lmult,
                 lnoise=lnoise if bool((lnoise > 0).any()) else None, geometry=False, return_state=True)
    torch.cuda.synchronize(); wall = time.perf_counter() - t0
    fl = layer_floors(v, a)
    out = {"args": vars(a2), "toy_args": {k: getattr(a, k) for k in ("depth", "d", "K", "steps", "batch", "seed", "beta1", "alpha", "xalpha")},
           "wall_s": wall, "lrs": lrs, "i_star": i_star, "i_2star": i_2star, "S0": S0, "slots": slots, "L_T": v["loss"],
           "L_drained": v["drained"], "L_init": v["L0"], "Sbar": v["Sbar"], "Sbar_layer": v["Sbar_layer"], **fl}
    # m = 1 reproduces stage 1. (i) code path, asserted: on this device, the unit multiplier with zero noise is bitwise the
    # unmodified trainer (short run, same rates). (ii) reported: the full-T m = 1 slots against the reference ladder at the
    # same rate (exact on the reference's hardware; a different GPU differs by fp32 rounding grown over T).
    a_s = argparse.Namespace(**vars(a)); a_s.steps, a_s.drain_steps = 50, 0
    rl = [lrs[i_star], lrs[i_2star]]
    w0 = deep.run(a2.rank, rl, a_s, "cuda")
    w1 = deep.run(a2.rank, rl, a_s, "cuda", lmult=torch.ones(D, 2, device="cuda"), lnoise=torch.zeros(D, 2, device="cuda"))
    assert w0["loss"] == w1["loss"] and w0["Sbar"] == w1["Sbar"], (w0["loss"], w1["loss"])
    out["m1_bitwise"] = True
    if a.steps == ref["args"]["steps"]:
        chk = [(v["loss"][k], ref["res"][str(a2.rank)]["loss"][s["i_lr"]]) for k, s in enumerate(slots)
               if s.get("m") == 1.0 and not s["noise"] and s["role"] == "sweep"]
        out["m1_vs_reference"] = chk; print("m=1 bitwise OK; full-T m=1 vs stage-1 ladder:", chk)
    print(f"wall {wall:.0f}s for {L} slots x {a.steps}+{a.drain_steps} steps")
    os.makedirs(os.path.dirname(a2.out), exist_ok=True); json.dump(out, open(a2.out, "w"))


def shares(r):
    """p_i (floor share, per slot) and q_i (progress share) of one sweep JSON."""
    sl = r["slots"]; Fl = np.array(r["F_layer"])                     # D x slots
    q_drop = {s["layer"]: r["L_init"] - r["L_drained"][k] for k, s in enumerate(sl) if s["role"] == "only"}
    D = Fl.shape[0]; drop = np.array([q_drop[l] for l in range(D)])
    return Fl, drop / drop.sum(), drop


def cmd_readout(argv):
    p = argparse.ArgumentParser(); p.add_argument("--runs", required=True); p.add_argument("--stage1", required=True)
    p.add_argument("--fit", default="full"); p.add_argument("--rank", type=int, default=16); p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    f1 = json.load(open(a.stage1))["ranks"][str(a.rank)][a.fit]; pp = f1["params"]
    Ab, F, k, nu = pp["Abar"], pp["F"], pp["kappa"], pp["nu"]
    runs = [json.load(open(f)) for f in sorted(glob.glob(a.runs))]
    j = runs[0]["args"]["layer"]; D = len(runs[0]["slots"][0]["mult"])
    # per-seed shares, then seed means
    q = np.mean([shares(r)[1] for r in runs], 0); drop_sum_ratio = []
    rows = {}
    for r in runs:
        Fl, qs, drop = shares(r)
        for kk, s in enumerate(r["slots"]):
            if s["role"] != "sweep":
                continue
            key = (s["S"], s["noise"], s["m"]); rows.setdefault(key, []).append(r["L_T"][kk])
        base = [kk for kk, s in enumerate(r["slots"]) if s["role"] == "sweep" and s["m"] == 1.0 and not s["noise"] and s["S"] == "S*"][0]
        drop_sum_ratio.append(float(drop.sum() / (r["L_init"] - r["L_drained"][base])))
    def pshare(Sname, noise):
        ps, Ft, Fs = [], [], []
        for r in runs:
            Fl = np.array(r["F_layer"])
            kk = [i for i, s in enumerate(r["slots"]) if s["role"] == "sweep" and s["m"] == 1.0 and s["noise"] == noise and s["S"] == Sname][0]
            col = np.clip(Fl[:, kk], 0, None); ps.append(col / col.sum()); Ft.append(r["F_total"][kk]); Fs.append(col.sum())
        return np.mean(ps, 0), float(np.mean(Ft)), float(np.mean(Fs))
    S0 = f1["S0"]; lnSm = np.mean([np.log(np.maximum(r["Sbar"], 1e-30)) for r in runs], 0)   # "only" slots have median S 0; unused
    out = {"layer": j, "q": q.tolist(), "sum_single_drops_over_joint": drop_sum_ratio, "stage1": pp, "table": []}
    print(f"layer j={j}  q={np.round(q, 3)}  sum(single-layer drops)/joint drop={np.round(drop_sum_ratio, 3)}")
    for Sname in ("S*", "2S*"):
        for noise in (False, True):
            if (Sname, noise, 1.0) not in rows:
                continue
            pj, Ftot, Fsum = pshare(Sname, noise); pj_ = pj[j]
            r0 = runs[0]; kk = [i for i, s in enumerate(r0["slots"]) if s["role"] == "sweep" and s["m"] == 1.0 and s["noise"] == noise and s["S"] == Sname][0]
            s_ratio = math.exp(lnSm[kk]) / S0
            prog = Ab * s_ratio ** -k
            # noise-on: fitted floor scaled by the measured drained-floor ratio noise-on / noise-off at the same S
            floor = F * s_ratio ** nu * (Ftot / pshare(Sname, False)[1] if noise else 1.0)
            L1 = np.array(rows[(Sname, noise, 1.0)])
            rec = {"S": Sname, "noise": noise, "s_over_Sstar": s_ratio, "p_j": float(pj_), "p": pj.tolist(), "F_total_measured": Ftot,
                   "F_layer_sum": Fsum, "F_fit": F * s_ratio ** nu, "rows": []}
            for m in M_GRID:
                Lm_ = np.array(rows[(Sname, noise, m)]); dL = Lm_ - L1
                sep = q[j] * prog * (m ** -k - 1) + pj_ * floor * (m ** nu - 1)
                agg = prog * ((1 + q[j] * (m - 1)) ** -k - 1) + pj_ * floor * (m ** nu - 1)
                rec["rows"].append({"m": m, "dL_mean": float(dL.mean()), "dL_sd": float(dL.std(ddof=1)), "L_mean": float(Lm_.mean()),
                                    "sep": float(sep), "agg": float(agg)})
            res = lambda key: np.array([x["dL_mean"] - x[key] for x in rec["rows"]])
            sd = np.array([x["dL_sd"] for x in rec["rows"] if x["m"] != 1.0])
            rec["rms_sep"] = float(np.sqrt(np.mean(res("sep") ** 2))); rec["rms_agg"] = float(np.sqrt(np.mean(res("agg") ** 2)))
            rec["paired_sd_median"] = float(np.median(sd))
            best = min(rec["rows"], key=lambda x: x["dL_mean"])
            rec["best_m"] = best["m"]; rec["gain_measured"] = -best["dL_mean"]
            rec["best_m_sep"] = min(rec["rows"], key=lambda x: x["sep"])["m"]; rec["gain_sep"] = -min(x["sep"] for x in rec["rows"])
            rec["best_m_agg"] = min(rec["rows"], key=lambda x: x["agg"])["m"]; rec["gain_agg"] = -min(x["agg"] for x in rec["rows"])
            out["table"].append(rec)
            print(f"\n{Sname} noise={'on' if noise else 'off'}  S/S*={s_ratio:.2f}  p_j={pj_:.3f}  F meas={Ftot:.4f} (layer sum {Fsum:.4f}) fit={F * s_ratio ** nu:.4f}")
            print("   m     dL meas (sd)        sep       agg")
            for x in rec["rows"]:
                print(f"  {x['m']:4.2f}  {x['dL_mean']:+.4f} ({x['dL_sd']:.4f})  {x['sep']:+.4f}  {x['agg']:+.4f}")
            print(f"  rms sep {rec['rms_sep']:.4f}  agg {rec['rms_agg']:.4f}  paired sd {rec['paired_sd_median']:.4f} | best m meas {rec['best_m']} "
                  f"gain {rec['gain_measured']:.4f}; sep {rec['best_m_sep']} {rec['gain_sep']:.4f}; agg {rec['best_m_agg']} {rec['gain_agg']:.4f}")
    json.dump(out, open(a.out, "w"), indent=1)


def cmd_calib(argv):
    """Readout of a --sigma_ladder run: per-layer floor shares at each sigma, and q."""
    p = argparse.ArgumentParser(); p.add_argument("run"); a = p.parse_args(argv)
    r = json.load(open(a.run)); Fl, q, drop = shares(r)
    print("q =", np.round(q, 3), " drops", np.round(drop, 4))
    for k, s in enumerate(r["slots"]):
        if s["role"] in ("sweep", "calib"):
            col = np.clip(Fl[:, k], 0, None)
            print(f"sigma {s['sigma']:.1e}: L_T {r['L_T'][k]:.4f} F_total {r['F_total'][k]:.4f} layer sum {col.sum():.4f} p {np.round(col / col.sum(), 3)}")


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    cmd, rest = argv[0], argv[1:]
    {"fit": cmd_fit, "sweep": cmd_sweep, "readout": cmd_readout, "calib": cmd_calib}[cmd](rest)

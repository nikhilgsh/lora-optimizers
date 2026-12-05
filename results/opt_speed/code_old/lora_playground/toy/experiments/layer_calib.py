"""Calibration of the deep residual toy (F20/F23) to the Llama regime of eq (1), and the per-layer step test on it.

Eq (1) of docs/notes/sstar_rank_invariance.md §2 is fitted the way it is fitted on Llama (§7): to the MEASURED parts
    drained loss  Lbar(S) = L0 + Abar (S/S*)^-kappa,      floor  F(S) = L(T) - Lbar(S) = F* (S/S*)^nu,
with Lbar the eval loss after a drain (drain_steps at eta * drain_factor) and S the run-mean merged step. The sum
Lbar + F is then compared with the measured L(T) (residual vs seed sd). The 5-parameter fit of eq (1) to L(T) alone
(layer_step.fit_eq1) is reported next to it.

Commands
  ladder  --set depth=4,batch=256 --ranks 16,256 --seeds 1,2,3 --out X.json   one setting: drained ladders, all seeds
  fit     X.json [--window 1.386]                                             decomposed eq (1) fit, bootstrap over seeds
  stageb  --ladder X.json --rank 16 --seed 1 --out Y.json                     layer-0 step multiplier m at S*, 2S*
  readb   --runs 'Y_s*.json' --ladder X.json --rank 16 --out Z.json           per-m table, (sep)/(agg) predictions

stageb runs, in one batched pass per seed, for each S in {S*, 2S*} and each m: an all-layer drain twin and a
layer-0-only drain twin (identical trajectories up to T; the second drains layer 0 with the other layers frozen), so
    F_0(m)   = L(T) - L(T + drain of layer 0 only)          (layer 0's own floor, others held at their T state)
    Lbar(m)  = L after draining all layers                  (progress)
plus "only layer i trains" slots at S* and 2S* for the substitution ratio  sum_i drop_i / drop_joint, with
drop = L_init - Lbar.
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np

from lora_playground.toy.analysis import ladder_optimum
from lora_playground.toy.experiments.layer_step import fit_eq1, eq1


def _toy_args(sets, seed, steps=None, drain_steps=500):
    from lora_playground.toy import deep
    a = deep.parse(["--depth", "4", "--evals", ""])
    for kv in [x for x in sets.split(",") if x]:
        k, v = kv.split("="); cur = getattr(a, k)
        setattr(a, k, type(cur)(v) if cur is not None and not isinstance(cur, bool) else (v.lower() in ("1", "true") if isinstance(cur, bool) else int(v)))
    a.n_lora = a.depth; a.round_robin = False; a.xprobe_steps = []; a.evals = []; a.seed = seed
    a.drain_steps = drain_steps; a.drain_factor = 0.1
    if steps:
        a.steps = steps
    return a


def cmd_ladder(argv):
    import torch
    from lora_playground.toy import deep
    p = argparse.ArgumentParser()
    p.add_argument("--set", default=""); p.add_argument("--ranks", default="16,256"); p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--lr_min", type=float, default=0.003); p.add_argument("--lr_max", type=float, default=0.15)
    p.add_argument("--n_lr", type=int, default=22); p.add_argument("--lr_scale", default="", help="per-rank lr multiplier r:x,r:x")
    p.add_argument("--steps", type=int, default=None); p.add_argument("--drain_steps", type=int, default=500)
    p.add_argument("--out", required=True)
    o = p.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    base = list(np.exp(np.linspace(np.log(o.lr_min), np.log(o.lr_max), o.n_lr)))
    scale = {int(k): float(v) for k, v in (x.split(":") for x in o.lr_scale.split(",") if x)}
    out = {"set": o.set, "argv": argv, "ranks": {}}; t0 = time.perf_counter()
    for r in [int(x) for x in o.ranks.split(",")]:
        lrs = [x * scale.get(r, 1.0) for x in base]; rec = {"lrs": lrs, "seeds": {}}
        for s in [int(x) for x in o.seeds.split(",")]:
            a = _toy_args(o.set, s, o.steps, o.drain_steps)
            v = deep.run(r, lrs, a, "cuda", geometry=False)
            rec["seeds"][str(s)] = {"L_T": v["loss"], "L_D": v["drained"], "Sbar": v["Sbar"], "L0": v["L0"], "tstar_probe": v["tstar_probe"]}
            out["toy_args"] = {k: (v_ if not isinstance(v_, list) else list(v_)) for k, v_ in vars(a).items() if k not in ("out",)}
        out["ranks"][str(r)] = rec
    out["wall_s"] = time.perf_counter() - t0
    os.makedirs(os.path.dirname(o.out) or ".", exist_ok=True); json.dump(out, open(o.out, "w"))
    print(f"{o.out}: {out['wall_s']:.0f}s")


# ---------------------------------------------------------------- decomposed fit

def _arrays(rec):
    ss = sorted(rec["seeds"]); g = lambda k: np.array([rec["seeds"][s][k] for s in ss], float)
    return g("L_T"), g("L_D"), g("Sbar")


def fit_parts(y, LT, LD, keep):
    """Seed-mean curves at y (log S/S*): F = LT - LD fitted as ln F = ln F* + nu y (least squares on F > 0); Lbar = LD
    fitted as L0 + Abar e^(-kappa y). Returns dict of params."""
    from scipy.optimize import least_squares
    F = LT - LD; ok = keep & (F > 0)
    nu, lnF = np.polyfit(y[ok], np.log(F[ok]), 1)
    yk, Lk = y[keep], LD[keep]; best = None
    for k0 in (0.3, 1.0, 2.0, 4.0):
        x0 = [Lk.min() - 0.02, max(Lk.max() - Lk.min(), 1e-3), k0]
        r = least_squares(lambda q: q[0] + q[1] * np.exp(-q[2] * yk) - Lk, x0, bounds=([-np.inf, 0, 1e-4], [np.inf, np.inf, 30]), max_nfev=20000)
        best = r if best is None or r.cost < best.cost else best
    L0, Ab, kap = best.x
    return {"kappa": float(kap), "nu": float(nu), "L0": float(L0), "Abar": float(Ab), "Fstar": float(math.exp(lnF))}


def fit_rank(rec, window=math.log(4), n_boot=500, seed=0):
    LT, LD, S = _arrays(rec); ns = LT.shape[0]; lnS = np.log(S).mean(0)
    def one(idx):
        lt, ld = LT[idx].mean(0), LD[idx].mean(0)
        opt = ladder_optimum(np.exp(lnS), lt); y = lnS - math.log(opt["x_star"])
        keep = np.abs(y) <= window if window else np.ones_like(y, bool)
        keep &= np.isfinite(lt) & np.isfinite(ld)
        keep &= np.arange(len(y)) <= int(np.nanargmin(ld))       # eq (1) needs Lbar falling in S: cut the drained-loss blow-up
        return fit_parts(y, lt, ld, keep), y, keep, opt
    p, y, keep, opt = one(np.arange(ns))
    lt, ld = LT.mean(0), LD.mean(0)
    pred = p["L0"] + p["Abar"] * np.exp(-p["kappa"] * y) + p["Fstar"] * np.exp(p["nu"] * y)
    res = (pred - lt)[keep]; sd = LT.std(0, ddof=1)[keep] if ns > 1 else np.full(int(keep.sum()), np.nan)
    F = lt - ld; Fres = (np.log(np.clip(F, 1e-12, None)) - (math.log(p["Fstar"]) + p["nu"] * y))[keep & (F > 0)]
    # local slopes of ln F and of drained loss
    nu_loc = np.diff(np.log(np.clip(F, 1e-12, None))) / np.diff(y)
    rng = np.random.default_rng(seed); boot = []
    for _ in range(n_boot):
        idx = rng.integers(0, ns, ns)
        if len(set(idx.tolist())) < 2:
            continue
        try:
            boot.append([one(idx)[0][k] for k in ("kappa", "nu")])
        except Exception:
            pass
    boot = np.array(boot) if boot else np.full((1, 2), np.nan)
    ci = lambda c: [float(np.percentile(boot[:, c], 2.5)), float(np.percentile(boot[:, c], 97.5))]
    tot = fit_eq1(y[keep], lt[keep]); rtot = eq1(y[keep], *tot) - lt[keep]
    rms = lambda r: float(np.sqrt(np.mean(r ** 2)))
    i = opt["i"]
    return {"S_star": opt["x_star"], "edge": bool(opt["edge"] or i < 2 or i > len(y) - 3), "i_best": i, "n_lr": len(y),
            "n_keep": int(keep.sum()), "n_below": int((keep & (y < 0)).sum()), "n_above": int((keep & (y > 0)).sum()),
            "params": p, "ci95": {"kappa": ci(0), "nu": ci(1)}, "rms_eq1": rms(res), "rms_lnF": rms(Fres),
            "sd_median": float(np.median(sd)), "sem_median": float(np.median(sd) / math.sqrt(ns)), "n_seeds": ns,
            "floor_share_at_Sstar": float(np.interp(0.0, y, F / lt)),
            "total_fit": dict(zip(["L0", "Abar", "F", "kappa", "nu"], map(float, tot))), "rms_total_fit": rms(rtot),
            "curve": {"y": y.tolist(), "L_T": lt.tolist(), "L_D": ld.tolist(), "F": F.tolist(), "nu_local": nu_loc.tolist(),
                      "keep": keep.tolist()}}


def cmd_fit(argv):
    p = argparse.ArgumentParser(); p.add_argument("files", nargs="+"); p.add_argument("--window", type=float, default=math.log(4))
    p.add_argument("--n_boot", type=int, default=500); p.add_argument("--verbose", action="store_true"); p.add_argument("--save", action="store_true")
    o = p.parse_args(argv)
    for f in o.files:
        d = json.load(open(f)); d["fit"] = {}
        for r, rec in d["ranks"].items():
            fr = fit_rank(rec, o.window, o.n_boot); d["fit"][r] = fr; pp = fr["params"]
            print(f"{os.path.basename(f)} r{r}: S*={fr['S_star']:.4g}{' EDGE' if fr['edge'] else ''} n={fr['n_keep']} ({fr['n_below']}<,{fr['n_above']}>) "
                  f"kappa={pp['kappa']:.2f} {np.round(fr['ci95']['kappa'], 2)} nu={pp['nu']:.2f} {np.round(fr['ci95']['nu'], 2)} "
                  f"F*/L={fr['floor_share_at_Sstar']:.3f} rms eq1 {fr['rms_eq1']:.4f} lnF {fr['rms_lnF']:.3f} | seed sd {fr['sd_median']:.4f} "
                  f"| total-fit kappa {fr['total_fit']['kappa']:.2f} nu {fr['total_fit']['nu']:.2f} rms {fr['rms_total_fit']:.4f}")
            if o.verbose:
                c = fr["curve"]
                for k in range(len(c["y"])):
                    print(f"   y={c['y'][k]:+.2f} LT={c['L_T'][k]:.4f} LD={c['L_D'][k]:.4f} F={c['F'][k]:.4f} "
                          f"nu_loc={c['nu_local'][k] if k < len(c['nu_local']) else float('nan'):+.2f} {'*' if c['keep'][k] else ''}")
        if o.save:
            json.dump(d, open(f, "w"))


# ---------------------------------------------------------------- stage B

def cmd_stageb(argv):
    import torch
    from lora_playground.toy import deep
    p = argparse.ArgumentParser()
    p.add_argument("--ladder", required=True); p.add_argument("--rank", type=int, default=16); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--layer", type=int, default=0); p.add_argument("--m", default="0.125,0.25,0.5,1,2,4")
    p.add_argument("--S", default="1,2", help="multiples of S* (rates interpolated in ln S on the seed-mean ladder)")
    p.add_argument("--out", required=True)
    o = p.parse_args(argv)
    lad = json.load(open(o.ladder)); rec = lad["ranks"][str(o.rank)]; fr = lad["fit"][str(o.rank)]
    _, _, S = _arrays(rec); lnS = np.log(S).mean(0); lnlr = np.log(rec["lrs"])
    a = _toy_args(lad["set"], o.seed, lad["toy_args"]["steps"], lad["toy_args"]["drain_steps"]); D = a.depth; j = o.layer
    ms = [float(x) for x in o.m.split(",")]; slots = []
    for sm in [float(x) for x in o.S.split(",")]:
        lr = float(np.exp(np.interp(math.log(sm * fr["S_star"]), lnS, lnlr)))
        for m in ms:
            for drain in ("all", "own"):
                mult = [1.0] * D; mult[j] = m
                dm = [1.0] * D if drain == "all" else [1.0 if l == j else 0.0 for l in range(D)]
                slots.append({"role": "sweep", "S": sm, "lr": lr, "m": m, "drain": drain, "mult": mult, "dmult": dm})
        for l in range(D):
            mult = [0.0] * D; mult[l] = 1.0
            slots.append({"role": "only", "S": sm, "lr": lr, "layer": l, "drain": "all", "mult": mult, "dmult": [1.0] * D})
    torch.backends.cuda.matmul.allow_tf32 = False
    lm = torch.tensor([s["mult"] for s in slots], device="cuda").T.contiguous()
    dm = torch.tensor([s["dmult"] for s in slots], device="cuda").T.contiguous()
    t0 = time.perf_counter()
    v = deep.run(o.rank, [s["lr"] for s in slots], a, "cuda", lmult=lm, drain_lmult=dm, geometry=False)
    wall = time.perf_counter() - t0
    out = {"args": vars(o), "set": lad["set"], "slots": slots, "L_T": v["loss"], "L_D": v["drained"], "L_init": v["L0"],
           "Sbar": v["Sbar"], "Sbar_layer": v["Sbar_layer"], "wall_s": wall}
    os.makedirs(os.path.dirname(o.out) or ".", exist_ok=True); json.dump(out, open(o.out, "w"))
    print(f"{o.out}: {len(slots)} slots, {wall:.0f}s")


def predict(fr, s_ratio, m, qj, pj):
    pp = fr["params"]; k, nu = pp["kappa"], pp["nu"]
    prog = pp["Abar"] * s_ratio ** -k; floor = pp["Fstar"] * s_ratio ** nu
    sep = qj * prog * (m ** -k - 1) + pj * floor * (m ** nu - 1) if m > 0 else float("inf")
    agg = prog * ((1 + qj * (m - 1)) ** -k - 1) + pj * floor * (m ** nu - 1)
    return float(sep), float(agg)


def cmd_readb(argv):
    p = argparse.ArgumentParser(); p.add_argument("--runs", required=True); p.add_argument("--ladder", required=True)
    p.add_argument("--rank", type=int, default=16); p.add_argument("--out", required=True)
    o = p.parse_args(argv)
    fr = json.load(open(o.ladder))["fit"][str(o.rank)]; runs = [json.load(open(f)) for f in sorted(glob.glob(o.runs))]
    j = runs[0]["args"]["layer"]; D = len(runs[0]["slots"][0]["mult"]); out = {"files": sorted(glob.glob(o.runs)), "table": []}
    Ss = sorted({s["S"] for s in runs[0]["slots"]}); ms = sorted({s["m"] for s in runs[0]["slots"] if s["role"] == "sweep"})
    def get(r, **kw):
        ks = [k for k, s in enumerate(r["slots"]) if all(s.get(a) == b for a, b in kw.items())]; assert len(ks) == 1, kw; return ks[0]
    for Sm in Ss:
        # shares at m = 1: q_j from single-layer progress drops, p_j = own-drain floor of layer j / all-drain floor
        q, ratio, pj = [], [], []
        for r in runs:
            drop = np.array([r["L_init"] - r["L_D"][get(r, role="only", S=Sm, layer=l)] for l in range(D)])
            k1 = get(r, role="sweep", S=Sm, m=1.0, drain="all"); ko = get(r, role="sweep", S=Sm, m=1.0, drain="own")
            q.append(drop[j] / drop.sum()); ratio.append(drop.sum() / (r["L_init"] - r["L_D"][k1]))
            pj.append((r["L_T"][ko] - r["L_D"][ko]) / (r["L_T"][k1] - r["L_D"][k1]))
        qj, pjm = float(np.mean(q)), float(np.mean(pj))
        k1 = get(runs[0], role="sweep", S=Sm, m=1.0, drain="all")
        s_ratio = float(np.exp(np.mean([math.log(r["Sbar"][get(r, role="sweep", S=Sm, m=1.0, drain="all")]) for r in runs])) / fr["S_star"])
        rec = {"S_mult": Sm, "s_ratio": s_ratio, "q_j": qj, "p_j_own": pjm, "subst_ratio": [float(x) for x in ratio], "rows": []}
        base = {r_i: r for r_i, r in enumerate(runs)}
        for m in ms:
            dL, F0, LD, Fall = [], [], [], []
            for r in runs:
                ka, ko, k1 = get(r, role="sweep", S=Sm, m=m, drain="all"), get(r, role="sweep", S=Sm, m=m, drain="own"), get(r, role="sweep", S=Sm, m=1.0, drain="all")
                dL.append(r["L_T"][ka] - r["L_T"][k1]); F0.append(r["L_T"][ko] - r["L_D"][ko]); LD.append(r["L_D"][ka] - r["L_D"][k1])
                Fall.append(r["L_T"][ka] - r["L_D"][ka])
            sep, agg = predict(fr, s_ratio, m, qj, pjm)
            rec["rows"].append({"m": m, "dL": float(np.mean(dL)), "dL_sd": float(np.std(dL, ddof=1)), "F0": float(np.mean(F0)),
                                "F0_seeds": F0, "dLbar": float(np.mean(LD)), "dLbar_sd": float(np.std(LD, ddof=1)),
                                "F_all": float(np.mean(Fall)), "sep": sep, "agg": agg})
        rows = rec["rows"]; mm = np.array([x["m"] for x in rows]); F0 = np.array([x["F0"] for x in rows])
        okf = (F0 > 0) & (mm > 0); rec["F0_exponent"] = float(np.polyfit(np.log(mm[okf]), np.log(F0[okf]), 1)[0]) if okf.sum() >= 2 else float("nan")
        # exponent in m from per-seed fits (spread)
        per = []
        for si in range(len(runs)):
            f = np.array([x["F0_seeds"][si] for x in rows]); ok = (f > 0) & (mm > 0)
            if ok.sum() >= 3:
                per.append(float(np.polyfit(np.log(mm[ok]), np.log(f[ok]), 1)[0]))
        rec["F0_exponent_seeds"] = per
        b = min(rows, key=lambda x: x["dL"]); rec["best_m"] = b["m"]; rec["gain"] = -b["dL"]
        rec["interior"] = bool(mm.min() < b["m"] < mm.max())
        rec["rms_sep"] = float(np.sqrt(np.mean([(x["dL"] - x["sep"]) ** 2 for x in rows])))
        rec["rms_agg"] = float(np.sqrt(np.mean([(x["dL"] - x["agg"]) ** 2 for x in rows])))
        rec["paired_sd_median"] = float(np.median([x["dL_sd"] for x in rows if x["m"] != 1.0]))
        out["table"].append(rec)
        print(f"\nS={Sm}S* (s/S*={s_ratio:.2f})  q_j={qj:.3f}  p_j(own/all)={pjm:.3f}  subst ratio={np.round(ratio, 2)}  "
              f"F0 exponent in m={rec['F0_exponent']:.2f} seeds {np.round(per, 2)}")
        print("    m     dL (sd)          dLbar (sd)        F0       F_all     sep      agg")
        for x in rows:
            print(f"  {x['m']:5.3f}  {x['dL']:+.4f} ({x['dL_sd']:.4f})  {x['dLbar']:+.4f} ({x['dLbar_sd']:.4f})  {x['F0']:.4f}  {x['F_all']:.4f}  {x['sep']:+.4f}  {x['agg']:+.4f}")
        print(f"  best m {rec['best_m']} ({'interior' if rec['interior'] else 'EDGE'}) gain {rec['gain']:.4f}; rms sep {rec['rms_sep']:.4f} agg {rec['rms_agg']:.4f} paired sd {rec['paired_sd_median']:.4f}")
    json.dump(out, open(o.out, "w"), indent=1)


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    {"ladder": cmd_ladder, "fit": cmd_fit, "stageb": cmd_stageb, "readb": cmd_readb}[argv[0]](argv[1:])

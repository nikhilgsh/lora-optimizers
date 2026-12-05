"""Read the eos_probe continuations' precond_sharpness and dsharp events into results/eos_probe/eos_probe.json and a
per-unit table (stdout).

Per unit (arm, checkpoint step t0; three precond_sharpness reads at t0+10, +20, +30, six dsharp reads at t0+5..+30):
  a_max      = lambda_top[0]: top eigenvalue of the step-scaled preconditioned GN, s P^1/2 G P^1/2 (frozen map, fitted
               per-factor scales), max over the three reads (also the median)
  thr        = the module's momentum threshold ("a_max" field in the event): 2(1+mu)/(1+mu-2 omega mu)
  ratio      = a_max / thr
  c_crit     = smallest multiplier of the applied step that raises the held-out loss (median of three)
  R          = pooled directional sharpness over the six dsharp reads, sum q / sum (q - e), with
               q = f(th + D) - f(th) - g.D  (= 1/2 D^T H D), e = f(th + D) - f(th), so q - e = -g.D;
               R = 1 is the deterministic edge along the applied step (the step stops decreasing f)
  eta_frac   = lr / 0.12 at the reads
usage: python results/eos_probe/analyze.py"""
import glob
import json
import os
import re

import numpy as np

O = os.path.dirname(os.path.abspath(__file__))
LR0 = 0.12


def events(path, kind):
    out = []
    for line in open(path):
        if f'"event": "{kind}"' in line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


rows = []
for f in sorted(glob.glob(os.path.join(O, "*_s*.out"))):
    m = re.match(r"(.+?)_s(\d+)(_[a-z0-9.e+-]+(?:_d[0-9.e+-]+)?)?\.out$", os.path.basename(f))
    if m is None:
        continue
    arm, st, tag = m.group(1), int(m.group(2)), m.group(3) or ""
    ps = events(f, "precond_sharpness")
    ds = [d for d in events(f, "dsharp") if not d.get("skipped")]
    if not ps:
        continue
    lam = [e["lambda_top"][0] for e in ps if "lambda_top" in e]
    thr = ps[0]["a_max"]
    q = [d["loss_eps"] - d["loss"] - d["eta_eff"] * d["gdot"] for d in ds]
    e = [d["loss_eps"] - d["loss"] for d in ds]
    R = sum(q) / sum(qi - ei for qi, ei in zip(q, e)) if ds else float("nan")
    rows.append({
        "arm": arm, "step": st, "tag": tag, "damping": ps[0]["damping_rel"], "n_sharp": len(ps), "n_dsharp": len(ds),
        "a_max": max(lam) if lam else float("nan"), "a_med": float(np.median(lam)) if lam else float("nan"), "a_all": lam, "thr": thr, "mu": ps[0]["mu"],
        "omega": ps[0]["omega"], "ratio": max(lam) / thr if lam else float("nan"),
        "ratio_med": float(np.median(lam)) / thr if lam else float("nan"),
        "ratio_spread": [min(lam) / thr, max(lam) / thr] if lam else None,
        "c_crit": float(np.median([p.get("c_crit", float("nan")) for p in ps])),
        "c_crit_all": [p.get("c_crit") for p in ps], "c_dir_all": [p.get("c_dir") for p in ps],
        "q": q, "e": e, "R": R, "R_per": [qi / (qi - ei) for qi, ei in zip(q, e)],
        "eta_lam_dir": [d["eta_lam_dir"] for d in ds], "lin_rel": [d["lin_rel"] for d in ds],
        "lam_floor_over_lam": [abs(d["lam_floor"]) / max(abs(d["lam_dir"]), 1e-30) for d in ds],
        "eta_frac": float(np.mean([p["lr"] for p in ps])) / LR0,
        "fit_resid_max": max(p["fit_resid_max"] for p in ps), "jvp_relerr_max": max(p["jvp_relerr_max"] for p in ps),
        "rayleigh_path_relerr": max(p["rayleigh_path_relerr"] for p in ps),
        "rayleigh_over_lambda1": max(p["rayleigh_over_lambda1"] for p in ps),
        "adjoint_err_max": max(p["adjoint_err_max"] for p in ps), "lanczos_kind": ps[0]["lanczos_kind"],
        "seconds": float(np.mean([p["seconds"] for p in ps])),
        "heldout_loss0": [p["heldout_loss0"] for p in ps],
        "n_ctx_curvature": ps[0].get("n_ctx_curvature", 4),
        "eta_lam_dir_med": float(np.median([d["eta_lam_dir"] for d in ds])) if ds else float("nan"),
        "c_crit_min": float(np.min([p.get("c_crit", np.nan) for p in ps])),
        "c_crit_max": float(np.max([p.get("c_crit", np.nan) for p in ps])),
    })
    for n in (64, 128):
        k = f"lambda_top_mean_n{n}"
        if k in ps[0]:
            lm = [p[k][0] for p in ps]
            rows[-1][f"mean_lam_n{n}"] = lm
            rows[-1][f"mean_ratio_n{n}"] = float(np.median(lm)) / thr
            rows[-1][f"mean_ratio_n{n}_all"] = [x / thr for x in lm]
            rows[-1][f"mean_top_n{n}"] = [p[k] for p in ps]
            rows[-1][f"ritz_n{n}"] = [p.get(f"ritz_mean_n{n}") for p in ps]
            rows[-1][f"ritz_w_n{n}"] = [p.get(f"ritz_w_mean_n{n}") for p in ps]
            rows[-1][f"rayleigh_mean_n{n}"] = [p.get(f"rayleigh_mean_n{n}") for p in ps]
            rows[-1][f"c_n{n}"] = [p.get(f"c_mean_n{n}", float("nan")) for p in ps]
            rows[-1][f"tr_n{n}"] = [p.get(f"trHP_mean_n{n}", float("nan")) for p in ps]
            rows[-1][f"tr_se_n{n}"] = [p.get(f"trHP_mean_se_n{n}", float("nan")) for p in ps]
rows.sort(key=lambda r: (r["arm"], r["step"], r["damping"]))
json.dump(rows, open(os.path.join(O, "eos_probe.json"), "w"), indent=1)
print(f"{'arm':22s} {'damp':>6s} {'step':>5s} {'a_max':>8s} {'thr':>6s} {'ratio':>7s} {'c_crit':>7s} {'R':>7s} {'eta':>5s} "
      f"{'fitres':>8s} {'jvp':>6s} {'n':>4s}")
for r in rows:
    print(f"{r['arm']:22s} {r['damping']:6.0e} {r['step']:5d} {r['a_max']:8.3f} {r['thr']:6.2f} {r['ratio']:7.4f} {r['c_crit']:7.3f} "
          f"{r['R']:7.4f} {r['eta_frac']:5.3f} {r['fit_resid_max']:8.1e} {r['jvp_relerr_max']:6.3f} "
          f"{r['n_sharp']}/{r['n_dsharp']}")

print()
print("mean-map units: ratio = median over reads of lambda_1(s P_eff^1/2 G P_eff^1/2) / thr")
print(f"{'arm':22s} {'tag':8s} {'step':>5s} {'mean_n128':>9s} {'mean_n64':>8s} {'sample_med':>10s} {'c_crit[min,med,max]':>22s} "
      f"{'eta*lam_dir':>11s} {'eta':>5s}")
for r in rows:
    if "mean_ratio_n128" not in r:
        continue
    print(f"{r['arm']:22s} {r['tag']:8s} {r['step']:5d} {r['mean_ratio_n128']:9.3f} {r.get('mean_ratio_n64', float('nan')):8.3f} "
          f"{r['ratio_med']:10.3f}  [{r['c_crit_min']:.2f},{r['c_crit']:.2f},{r['c_crit_max']:.2f}]      "
          f"{r['eta_lam_dir_med']:11.1e} {r['eta_frac']:5.3f}")


# ── noise kernel norm (Agarwala & Pennington 2024, Eqs. 8-11), momentum version ──────────────────────────────────────
# Per mode z = eps*lambda_i of the step-scaled mean map, the GD factor z/(2 - z) of K_HD is z^2 * sum_k h_k^2, h the
# impulse response of the mode coordinate to a unit gradient kick. For the run's Nesterov recursion (state (x_t, m_t-1),
# m = b m + (1-b) g, n = b m + (1-b) g, x' = x - n, g = z x + kick) phi(z) = z^2 [Lyapunov solution]_xx: phi -> z/2 as
# z -> 0 and diverges at the momentum edge 13.57 (b = 0 gives z/(2 - z) exactly). 1/B -> c, the P-weighted per-step
# noise scale (Cov of one B16 gradient ~ c G); for CE the per-token Fisher = GN identity makes 1/c an effective number
# of independent tokens per step. K_HD = c [sum_top phi(z_i) + (tr - sum_top z_i)/2], K_tr = c tr / 2.
from scipy.linalg import solve_discrete_lyapunov as _sdl


def phi_mom(z, b=0.9):
    c1 = 1 - b
    kx, km = b * c1 + c1, b * b
    M = np.array([[1 - kx * z, -km], [c1 * z, b]])
    bv = np.array([-kx, c1])
    return float(z * z * _sdl(M, np.outer(bv, bv))[0, 0])


FLOOR = {"lin_cand_lr0.12": (5.3219365628897025e-05, 7742.236930616841),     # floor_summary.json, step 2000, "mom"
         "lin_cand_l1_lr0.12": (5.322835939289061e-05, 8308.238259585456)}
print()
print("noise kernel norm: c = per-step noise scale, tr = tr(G P_eff); K_top from the top-20 z, K_HD adds the tail at z/2")
print(f"{'arm':22s} {'step':>5s} {'c':>9s} {'c_src':>6s} {'tr':>9s} {'tr_src':>7s} {'sum_top':>8s} {'K_top':>7s} {'K_HD':>7s} {'K_tr':>7s}")
for r in rows:
    if r.get("tag") not in ("_r", "_h"):
        continue
    f = r["_ps"] if "_ps" in r else None
    tops = r.get("mean_top_n128") or []
    if not tops:
        continue
    Ks = []
    for j, top in enumerate(tops):
        z = [x for x in top if x > 0]
        cj, trj = r.get("c_n128", [None] * len(tops))[j], r.get("tr_n128", [None] * len(tops))[j]
        csrc = trsrc = "run"
        if cj is None or not np.isfinite(cj):
            cj, csrc = FLOOR[r["arm"]][0], "floor"
        if trj is None or not np.isfinite(trj):
            trj, trsrc = FLOOR[r["arm"]][1] * r["eta_frac"] / (1 - 2000 / 9000), "floor*eta"
        kt = cj * sum(phi_mom(x) for x in z)
        Ks.append((cj, csrc, trj, trsrc, sum(z), kt, kt + cj * max(trj - sum(z), 0) / 2, cj * trj / 2))
    r["K"] = [dict(zip(("c", "c_src", "tr", "tr_src", "sum_top", "K_top", "K_HD", "K_tr"), k)) for k in Ks]
    k = Ks[-1]
    print(f"{r['arm']:22s}{r['tag']:3s} {r['step']:5d} {k[0]:9.2e} {k[1]:>6s} {k[2]:9.1f} {k[3]:>7s} {k[4]:8.2f} {k[5]:7.3f} {k[6]:7.3f} {k[7]:7.3f}")
json.dump(rows, open(os.path.join(O, "eos_probe.json"), "w"), indent=1)


# ── pooled per (arm, step): every read of every continuation at that state ────────────────────────────────────────
HW = {"_m": "Blackwell", "_r": "Blackwell", "_h": "H200", "": "Blackwell"}
HW_STEP = {7500: "H200", 8500: "H200"}
pooled = {}
for r in rows:
    key = (r["arm"], r["step"])
    p = pooled.setdefault(key, {"mean": [], "mean64": [], "sample32": [], "sample4": [], "ccrit": [], "etalam": [],
                                "q": [], "qe": [], "eta": r["eta_frac"], "K": [], "top": [], "hw": set()})
    p["q"] += r["q"]; p["qe"] += [a - b for a, b in zip(r["q"], r["e"])]      # every dsharp event at the state
    if r["tag"] in ("", ) and r["damping"] == 1e-3:
        p["sample4"] += r["a_all"] and [a / r["thr"] for a in r["a_all"]]
    if "mean_ratio_n128_all" in r:
        p["mean"] += r["mean_ratio_n128_all"]
        p["mean64"] += r.get("mean_ratio_n64_all", [])
        p["sample32"] += [a / r["thr"] for a in r["a_all"]]
        p["ccrit"] += r["c_crit_all"]
        p["etalam"] += r["eta_lam_dir"]
        p["top"] += [t for t in r.get("mean_top_n128", []) if len(t) >= 20]
        p["hw"].add(HW_STEP.get(r["step"], HW.get(r["tag"], "?")))
    if r.get("K") and r["K"][-1]["c_src"] == "run":
        p["K"] += r["K"]
summary = []
for (arm, st), p in sorted(pooled.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    if not p["mean"]:
        continue
    md = lambda x: float(np.median(x)) if len(x) else float("nan")
    rng = lambda x: [float(np.min(x)), float(np.max(x))] if len(x) else [float("nan")] * 2
    K = p["K"]
    summary.append({"arm": arm, "step": st, "eta_frac": p["eta"], "hw": sorted(p["hw"]),
                    "mean_ratio_med": md(p["mean"]), "mean_ratio_rng": rng(p["mean"]), "n_reads": len(p["mean"]),
                    "mean_ratio_n64_med": md(p["mean64"]),
                    "sample_ratio_med": md(p["sample32"]), "sample_ratio_rng": rng(p["sample32"]),
                    "sample4_ratio_med": md(p["sample4"]),
                    "c_crit_med": md(p["ccrit"]), "c_crit_rng": rng(p["ccrit"]),
                    "R_pooled": float(np.sum(p["q"]) / np.sum(p["qe"])) if p["qe"] else float("nan"),
                    "n_dsharp": len(p["q"]),
                    "eta_lam_dir_med": md(p["etalam"]), "eta_lam_dir_rng": rng(p["etalam"]),
                    "c_run": md([k["c"] for k in K]), "tr_run": md([k["tr"] for k in K]),
                    "K_HD_run": md([k["K_HD"] for k in K]), "K_tr_run": md([k["K_tr"] for k in K]),
                    "K_top_run": md([k["K_top"] for k in K]),
                    "K_tr_floorc": md([5.32e-5 * k["tr"] / 2 for k in K]),
                    "top20_z_median_over_reads": (np.median(np.array([t[:20] for t in p["top"]]), axis=0).tolist()
                                                  if p["top"] else None)})
json.dump(summary, open(os.path.join(O, "eos_probe_summary.json"), "w"), indent=1)
print()
print("POOLED per (arm, step); ratios over all n=128 reads")
print(f"{'arm':20s} {'step':>5s} {'eta':>5s} {'hw':>10s} {'n':>2s} {'mean[min,max]':>20s} {'n64':>5s} {'sample32':>8s} {'sample4':>7s} "
      f"{'c_crit med[min,max]':>20s} {'R':>6s} {'eta*lam_dir':>11s} {'K_HD':>6s} {'K_tr':>6s} {'K_tr(c_fl)':>10s}")
for s_ in summary:
    print(f"{s_['arm']:20s} {s_['step']:5d} {s_['eta_frac']:5.3f} {','.join(s_['hw']):>10s} {s_['n_reads']:2d} "
          f"{s_['mean_ratio_med']:6.2f}[{s_['mean_ratio_rng'][0]:.2f},{s_['mean_ratio_rng'][1]:.2f}] "
          f"{s_['mean_ratio_n64_med']:5.2f} {s_['sample_ratio_med']:8.2f} {s_['sample4_ratio_med']:7.2f} "
          f"{s_['c_crit_med']:6.2f}[{s_['c_crit_rng'][0]:.2f},{s_['c_crit_rng'][1]:.2f}] {s_['R_pooled']:6.2f} {s_['eta_lam_dir_med']:11.1e} "
          f"{s_['K_HD_run']:6.3f} {s_['K_tr_run']:6.3f} {s_['K_tr_floorc']:10.3f}")

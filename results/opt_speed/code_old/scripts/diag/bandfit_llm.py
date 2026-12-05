"""Band-cell fits (autolr.curve_cells via scripts/diag/bandfit_lib.py) to the Llama-3.2-1B / OpenMath r256 eval curves.

Step A  AdamW: fit on a subset of schedules/horizons, predict the held-out ones; L_inf profile; B16 -> B128.
Step B  optimizer arms (Nystrom = kl-lowrank-polar-lora, PoLoRA = kl-diag-polar-lora, DiMuon = dimuon-lora):
        per-optimizer cells from their lr ladders, leave-one-lr-out, equal-lr PoLoRA - Nystrom gap and its survival
        S = gap(T)/gap(0.22 T) at B16 / B128, energy-vs-noise split per band, item-6 branch predictions.

Rate map. The cell's eta is the scalar lr with the optimizer's preconditioner / normalisation frozen (update =
eta * fixed linear map of the gradient). The frozen map (p = 1) does not transfer across PEAK lrs for the polar arms,
so every fit also carries one empirical exponent p: the peak lr enters as ref (lr/ref)^p, schedule shape unchanged
(bandfit_lib.peak_power). p is chosen per (optimizer, batch) by leave-one-lr-out error, never on the held-out curve.
B128 from a B16 cell: noise c/B with B = 128, plus a scalar lr gain g (fitted; a normalised update's step in gradient
units changes with the gradient noise level, so g = 1 is not expected).

    python scripts/diag/bandfit_llm.py --out results/bandfit
"""
import argparse
import glob
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))  # bootstrap: sibling module in scripts/diag (not a package)
import bandfit_lib as bl  # noqa: E402
from autolr import curve_cells as cc  # noqa: E402

LOGS = "logs"
REF_KEYS = ("model_name", "data_dir", "data_pipeline_version", "lora_r", "lora_alpha", "batch_size", "seed",
            "beta1", "beta2", "weight_decay", "max_seq_length", "max_eval_samples", "target_modules", "max_grad_norm",
            "lora_dropout", "lora_init_b", "bf16", "compile", "grad_accum_steps", "warmup_steps")
P_GRID = np.round(np.arange(0.25, 1.2501, 0.0625), 4)
GAINS = np.geomspace(0.25, 16, 97)
LAM_LO_FRAC = 0.03       # lam_lo = LAM_LO_FRAC / (max sum eta over the fitted curves)


def runs_of(group):
    out = []
    for p in sorted(glob.glob(f"{LOGS}/{group}/run_info/logs/log_*.out")):
        cfg, ev = bl.read_log(p)
        if cfg is None or not ev:
            continue
        out.append(dict(path=p, cfg=cfg, ev=ev))
    return out


def curve_from(run, tag=None):
    cfg, ev = run["cfg"], run["ev"]
    steps = np.array(sorted(ev))
    y = np.array([ev[s]["eval_loss"] for s in steps])
    sched = cfg["lr_scheduler_type"]
    if sched == "warmup_stable_decay":
        sched = f"wsd_{cfg['lr_decay_type']}_{cfg['lr_decay_frac']}"
    return dict(eta=bl.schedule(cfg), B=int(cfg["batch_size"])*int(cfg["grad_accum_steps"]), idx=steps.astype(float),
                y=y, lr=float(cfg["lr"]), N=int(cfg["max_steps"]), sched=sched, opt=cfg["optimizer"], path=run["path"],
                tag=tag or "", lr_err=bl.check_logged_lr(cfg, ev), cfg=cfg)


def unstable(y, tol=0.01, cap=0.45):
    """Excluded runs: a loss rise of more than tol above the running minimum, or a final loss above cap."""
    y = np.asarray(y)
    return bool(np.any(y - np.minimum.accumulate(y) > tol) or y[-1] > cap)


def key(c):
    return f"{c['tag']} lr{c['lr']:g} N{c['N']}"


def grid_for(curves):
    em = max(c["eta"].max() for c in curves)
    Tm = max(c["eta"].sum() for c in curves)
    return cc.lam_grid(LAM_LO_FRAC/Tm, 1/em, 6)


def ref_lr(curves):
    return float(np.exp(np.mean(np.log(sorted(set(c["lr"] for c in curves))))))


def scaled(curves, p, ref):
    return [bl.peak_power(c, p, ref) for c in curves]


def loo(curves, p, ref, L_inf, lrs=None):
    """Leave-one-peak-lr-out: {key: (rmse, final error)} for each held-out curve."""
    s = scaled(curves, p, ref)
    lam, _ = grid_for(s)
    out = {}
    for lr in (lrs or sorted(set(c["lr"] for c in curves))):
        tr = [x for x in s if x["lr"] != lr]
        if not tr:
            continue
        f = bl.fit(lam, tr, L_inf=L_inf)
        for h in (x for x in s if x["lr"] == lr):
            pr = bl.predict(lam, f, h)
            out[key(h)] = (bl.rmse(pr, h["y"]), float(pr[-1] - h["y"][-1]) if np.isfinite(pr[-1]) else float("inf"))
    return out


def choose_p(curves, L_inf):
    """p minimising the RMS of leave-one-lr-out RMSEs over the interior lrs (all lrs when there are < 4)."""
    lrs = sorted(set(c["lr"] for c in curves))
    held = lrs[1:-1] if len(lrs) >= 4 else lrs
    ref = ref_lr(curves)
    scan = []
    for p in P_GRID:
        r = np.array([v[0] for v in loo(curves, p, ref, L_inf, held).values()])
        r[~np.isfinite(r)] = 1.
        s = scaled(curves, p, ref)
        lam, _ = grid_for(s)
        f = bl.fit(lam, s, L_inf=L_inf)
        scan.append(dict(p=float(p), loo_rms=float(np.sqrt(np.mean(r**2))), in_rmse=float(np.sqrt(f["rss"]/f["n"]))))
    best = min(scan, key=lambda d: d["loo_rms"])
    return best["p"], ref, scan


def gain_scan(lam, cell, curves16_ref, p, ref, c128):
    """RMSE of B16-cell predictions of the B128 curves vs a scalar lr gain g (B = 128 in the noise term)."""
    s128 = scaled(c128, p, ref)
    tot, per = [], {}
    for g in GAINS:
        preds = []
        for c in s128:
            d = dict(c)
            d["eta"] = c["eta"]*g
            pr = bl.predict(lam, cell, d) if np.max(d["eta"])*lam[-1] < 2 else np.full(len(c["y"]), np.inf)
            preds.append(pr)
            per.setdefault(key(c), []).append(bl.rmse(pr, c["y"]))
        tot.append(bl.rmse(np.concatenate(preds), np.concatenate([c["y"] for c in s128])))
    tot = np.array(tot)
    gi = int(np.argmin(tot))
    i1 = int(np.argmin(np.abs(GAINS - 1)))
    return dict(rmse_gain1=float(tot[i1]), best_gain=float(GAINS[gi]), rmse_best_gain=float(tot[gi]),
                per_run_best_gain={k: float(GAINS[int(np.argmin(v))]) for k, v in per.items()},
                per_run_rmse_at_best_gain={k: float(v[gi]) for k, v in per.items()},
                gain_max_stable=float(2/(max(np.max(c["eta"]) for c in s128)*lam[-1])))


# ================================================================== Step A
A_GROUPS = dict(lin9k="rebuttal_lin0_adamw_llama32_openmath_r256",
                lin13k="rebuttal_lin0_ms13500_adamw_llama32_openmath_r256",
                lin18k="rebuttal_lin0_ms18000_adamw_llama32_openmath_r256",
                const="e3_adamw_llama32_openmath_r256",
                cos="e3_cosine_adamw_llama32_openmath_r256",
                wsd50="rebuttal_wsd50_adamw_llama32_openmath_r256",
                b128="bsz_adamw_lin0_llama32_openmath_r256_b128_b2scaled",
                b128lo="bsz_adamw_lin0_llama32_openmath_r256_b128_b2scaled_lo",
                b128_b2_0999="bsz_adamw_lin0_llama32_openmath_r256_b128")


def step_a(out):
    ref_cfg = runs_of(A_GROUPS["lin9k"])[0]["cfg"]
    cur, inventory = {}, []
    for tag, g in A_GROUPS.items():
        for r in runs_of(g):
            c = curve_from(r, tag=tag)
            assert c["lr_err"] < 1e-6, (r["path"], c["lr_err"])
            short = len(c["y"]) < 3
            bad = unstable(c["y"], cap=0.6) or short
            d = {k: [r["cfg"].get(k), ref_cfg.get(k)] for k in REF_KEYS if r["cfg"].get(k) != ref_cfg.get(k)}
            inventory.append(dict(tag=tag, path=r["path"], lr=c["lr"], sched=c["sched"], N=c["N"], B=c["B"],
                                  n_eval=len(c["y"]), final=float(c["y"][-1]), lr_reconstruction_relerr=c["lr_err"],
                                  excluded=("killed early (<3 evals)" if short else "unstable/diverged") if bad else "",
                                  cfg_diff_vs_lin9k=d))
            if not bad:
                cur.setdefault(tag, []).append(c)
    seeds = [curve_from(r) for r in runs_of("e2_adamw_seeds_llama32_openmath_r256_gpuxl")]
    seeds += [c for c in cur["const"] if abs(c["lr"] - 1e-4) < 1e-12]
    Y = np.array([c["y"] for c in seeds])
    sig = float(np.std(Y[:, -1], ddof=1))
    res = dict(inventory=inventory,
               seed_sigma=dict(final_sd=sig, curve_rms_sd=float(np.sqrt(np.mean(np.var(Y, axis=0, ddof=1)))),
                               n_seeds=len(seeds), finals=Y[:, -1].tolist(),
                               note="constant lr 1e-4, 9000 steps, B16: seeds 1-4 (e2_..._gpuxl) + seed 0 (e3 log_2)"))
    b16_tags = ("lin9k", "lin13k", "lin18k", "const", "cos", "wsd50")
    b16 = [c for t in b16_tags for c in cur.get(t, [])]
    p, ref, scan = choose_p(b16, None)
    res["rate_map"] = dict(p=p, ref=ref, scan=scan)
    s16 = {t: scaled(cur[t], p, ref) for t in b16_tags}
    all16 = [c for t in b16_tags for c in s16[t]]
    lam, edges = grid_for(all16)
    res["grid"] = dict(lam_lo=float(lam[0]), lam_hi=float(lam[-1]), n_bands=len(lam), per_decade=6)
    splits = {
        "fit lin9k+lin13k+const -> lin18k,cos,wsd50": (["lin9k", "lin13k", "const"], ["lin18k", "cos", "wsd50"]),
        "fit lin9k+const -> lin13k,lin18k,cos,wsd50": (["lin9k", "const"], ["lin13k", "lin18k", "cos", "wsd50"]),
        "fit lin9k+lin13k+lin18k -> const,cos,wsd50": (["lin9k", "lin13k", "lin18k"], ["const", "cos", "wsd50"]),
    }
    res["splits"] = {}
    for pp, tagp in ((p, "p_chosen"), (1.0, "p=1 frozen")):
        sx = {t: scaled(cur[t], pp, ref) for t in b16_tags}
        lx, _ = grid_for([c for t in b16_tags for c in sx[t]])
        for sname, (ft, ht) in splits.items():
            fc = [c for t in ft for c in sx[t]]
            hc = [c for t in ht for c in sx[t]]
            f = bl.fit(lx, fc)
            preds = [bl.predict(lx, f, h) for h in hc]
            res["splits"][f"{tagp} | {sname}"] = dict(
                L_inf=f["L_inf"], in_rmse_all=float(np.sqrt(f["rss"]/f["n"])),
                held_rmse_all=bl.rmse(np.concatenate(preds), np.concatenate([h["y"] for h in hc])),
                held_rmse={key(h): bl.rmse(pr, h["y"]) for h, pr in zip(hc, preds)},
                held_final_err={key(h): float(pr[-1] - h["y"][-1]) for h, pr in zip(hc, preds)})
    # fixed peak lr: schedule / horizon transfer only (no rate map involved)
    res["fixed_lr_schedule_transfer"] = {}
    for lr in (1.7e-4, 3e-4):
        fc = [c for t in ("lin9k", "lin13k", "const") for c in cur[t] if abs(c["lr"] - lr) < 1e-12]
        hc = [c for t in ("lin18k", "cos", "wsd50") for c in cur[t] if abs(c["lr"] - lr) < 1e-12]
        lx, _ = grid_for(fc + hc)
        f = bl.fit(lx, fc)
        preds = [bl.predict(lx, f, h) for h in hc]
        res["fixed_lr_schedule_transfer"][f"lr{lr:g}"] = dict(
            fit=[key(c) for c in fc], in_rmse=f["rmse"], L_inf=f["L_inf"],
            held_rmse={key(h): bl.rmse(pr, h["y"]) for h, pr in zip(hc, preds)},
            held_final_err={key(h): float(pr[-1] - h["y"][-1]) for h, pr in zip(hc, preds)})
    # all-B16 cell, L_inf profile
    fall = bl.fit(lam, all16)
    ft, ht = splits["fit lin9k+lin13k+const -> lin18k,cos,wsd50"]
    ymin = float(min(c["y"].min() for c in b16))
    grid = np.linspace(ymin - 0.25, ymin - 2e-4, 300)
    prof_all = bl.profile_L_inf(lam, all16, grid)
    prof_main = bl.profile_L_inf(lam, [c for t in ft for c in s16[t]], grid, held=[c for t in ht for c in s16[t]])
    resid = np.concatenate([bl.predict(lam, fall, c) - c["y"] for c in all16])
    rho = bl.lag1_autocorr(resid)
    neff = (1 - rho)/(1 + rho)
    held_rms = np.array([float(np.sqrt(np.mean(np.square(r["held_rmse"])))) for r in prof_main])
    ok = held_rms <= held_rms.min() + sig
    res["L_inf"] = dict(free_fit_all=fall["L_inf"], ymin_observed=ymin, lag1_autocorr=rho, n_eff_frac=neff,
                        profile_ci_iid=bl.profile_ci(prof_all), profile_ci_autocorr=bl.profile_ci(prof_all, neff),
                        held_out_best=float(grid[np.argmin(held_rms)]),
                        held_out_within_sigma=[float(grid[ok].min()), float(grid[ok].max())],
                        profile=[dict(L_inf=float(a["L_inf"]), rss_all=a["rss"], held_rms_main=float(h))
                                 for a, h in zip(prof_all[::6], held_rms[::6])])
    # lam_lo sensitivity of the free L_inf
    res["L_inf"]["lam_lo_sensitivity"] = {}
    for fr in (0.003, 0.03, 0.3):
        Tm = max(c["eta"].sum() for c in all16)
        lx, _ = cc.lam_grid(fr/Tm, 1/max(c["eta"].max() for c in all16), 6)
        res["L_inf"]["lam_lo_sensitivity"][f"lam_lo={fr}/Tmax"] = bl.fit(lx, all16)["L_inf"]
    res["bands_all_b16"] = dict(lam=lam.tolist(), edges=edges.tolist(), z0=fall["z0"].tolist(), c=fall["c"].tolist(),
                                L_inf=fall["L_inf"], rmse={key(c): r for c, r in zip(all16, fall["rmse"])},
                                rmse_all=float(np.sqrt(fall["rss"]/fall["n"])))
    # B16 -> B128
    c128 = cur.get("b128", []) + cur.get("b128lo", [])
    tr = gain_scan(lam, fall, all16, p, ref, c128)
    s128 = scaled(c128, p, ref)
    for g, lab in ((1., "gain1"), (tr["best_gain"], "best_gain")):
        for c in s128:
            d = dict(c)
            d["eta"] = c["eta"]*g
            pr, e, n = bl.predict(lam, fall, d, split=True)
            tr.setdefault("curves", {}).setdefault(key(c), {})[lab] = dict(
                predicted=pr.tolist(), noise_part=n.tolist(), energy_part=e.tolist())
            tr["curves"][key(c)]["measured"] = c["y"].tolist()
            tr["curves"][key(c)]["steps"] = c["idx"].tolist()
    fj = bl.fit(lam, all16 + s128)
    tr["joint_fit"] = dict(L_inf=fj["L_inf"], rmse={key(c): r for c, r in zip(all16 + s128, fj["rmse"])})
    tr["sqrt_batch_ratio"] = float(np.sqrt(128/16))
    tr["note"] = ("B128 AdamW runs: beta2 0.992028 (b2scaled; the beta2=0.999 B128 group was killed at step ~150) "
                  "and a 56-step linear warmup, vs beta2 0.999 and no warmup at B16. lr 1e-3, 1.7e-3 diverged (excluded).")
    res["b16_to_b128"] = tr
    json.dump(res, open(f"{out}/stepA_adamw.json", "w"), indent=1, default=float)
    np.savez(f"{out}/stepA_adamw_cell.npz", lam=lam, edges=edges, z0=fall["z0"], c=fall["c"], L_inf=fall["L_inf"],
             p=p, ref=ref)
    return res


# ================================================================== Step B
ARMS = {
    "nys": {16: ["lowrank_linear_llama32_openmath_r256_k256", "lowrank_linear_llama32_openmath_r256_k256_lrbracket"],
            128: ["bsz_lowrank_lin0_k256_llama32_openmath_r256_b128", "bsz_lowrank_lin0_k256_llama32_openmath_r256_b128_ext",
                  "bsz_lowrank_lin0_k256_llama32_openmath_r256_b128_ext2"]},
    "nys_tok": {128: ["bsz_lowrank_lin0_k256_llama32_openmath_r256_b128_tok"]},
    "polora": {16: ["rebuttal_lin0_polora_llama32_openmath_r256"],
               128: ["bsz_kldiag_lin0_llama32_openmath_r256_b128", "bsz_kldiag_lin0_llama32_openmath_r256_b128_hi"]},
    "dimuon": {16: ["lin0_dimuon_llama32_openmath_r256"], 128: ["bsz_dimuon_lin0_llama32_openmath_r256_b128"]},
}
EQ_LR = {16: [0.03, 0.055, 0.1], 128: [0.055, 0.1, 0.17]}


def arm_curves(arm, B):
    out, dropped = [], []
    for g in ARMS[arm].get(B, []):
        for r in runs_of(g):
            c = curve_from(r, tag=g)
            assert c["lr_err"] < 1e-6, (r["path"], c["lr_err"])
            (dropped if unstable(c["y"]) else out).append(c)
    return out, dropped


def band_bins(lam, Tint):
    x = lam*Tint
    return (("slow lam*T<1", x < 1), ("mid 1<=lam*T<30", (x >= 1) & (x < 30)), ("fast lam*T>=30", x >= 30))


def gap_entry(cells, eta_by_arm, B, steps, i22, N, Tint):
    """Predicted PoLoRA - Nystrom gap from two cells on their (rate-mapped) schedules, split by band group."""
    parts = {}
    for arm in ("nys", "polora"):
        lam, f = cells[arm]
        phi, psi = cc.bases(lam, eta_by_arm[arm], B)
        parts[arm] = (lam, f, phi[steps]*f["z0"], psi[steps]*f["c"])
    Ls = {a: parts[a][1]["L_inf"] + parts[a][2].sum(1) + parts[a][3].sum(1) for a in parts}
    gap = Ls["polora"] - Ls["nys"]
    dE = parts["polora"][2].sum(1) - parts["nys"][2].sum(1)
    dN = parts["polora"][3].sum(1) - parts["nys"][3].sum(1)
    bins = {}
    for arm, sgn in (("nys", -1), ("polora", 1)):
        lam = parts[arm][0]
        for name, m in band_bins(lam, Tint):
            for t, ti in (("t22", i22), ("T", N)):
                for kind, M in (("energy", parts[arm][2]), ("noise", parts[arm][3])):
                    k = f"{name} {kind} {t}"
                    bins[k] = bins.get(k, 0.) + sgn*float(M[ti][m].sum())
    return dict(gap_t22=float(gap[i22]), gap_T=float(gap[N]), S=float(gap[N]/gap[i22]),
                dL_inf=float(parts["polora"][1]["L_inf"] - parts["nys"][1]["L_inf"]),
                d_energy_t22=float(dE[i22]), d_noise_t22=float(dN[i22]), d_energy_T=float(dE[N]), d_noise_T=float(dN[N]),
                band_bins=bins, gap=gap, L_nys=Ls["nys"], L_polora=Ls["polora"])


def step_b(out, L_inf_shared):
    res = dict(L_inf_shared=L_inf_shared, arms={}, gaps={}, item6={})
    cells, maps = {}, {}
    for arm in ("nys", "polora", "dimuon", "nys_tok"):
        ra = res["arms"][arm] = {}
        for B in (16, 128):
            cs, dr = arm_curves(arm, B)
            if not cs:
                continue
            e = ra[f"B{B}"] = dict(used=[key(c) for c in cs], dropped=[[key(c), float(c["y"][-1])] for c in dr])
            if arm == "nys_tok":
                continue
            p, ref, scan = choose_p(cs, L_inf_shared)
            maps[(arm, B)] = (p, ref)
            e["rate_map"] = dict(p=p, ref=ref, scan=scan)
            s = scaled(cs, p, ref)
            lam, _ = grid_for(s)
            for mode, Lfix in (("shared_Linf", L_inf_shared), ("free_Linf", None)):
                f = bl.fit(lam, s, L_inf=Lfix)
                cells[(arm, B, mode)] = (lam, f)
                e[mode] = dict(L_inf=f["L_inf"], rmse={key(c): r for c, r in zip(s, f["rmse"])},
                               rmse_all=float(np.sqrt(f["rss"]/f["n"])), sum_z0=float(f["z0"].sum()),
                               leave_one_lr_out={k: dict(rmse=v[0], final_err=v[1])
                                                 for k, v in loo(cs, p, ref, Lfix).items()},
                               leave_one_lr_out_p1={k: dict(rmse=v[0], final_err=v[1])
                                                    for k, v in loo(cs, 1.0, ref, Lfix).items()})
            f = cells[(arm, B, "shared_Linf")][1]
            e["bands_shared"] = dict(lam=lam.tolist(), z0=f["z0"].tolist(), c=f["c"].tolist())
        if (arm, 16) in maps and (arm, 128) in maps:
            p, ref = maps[(arm, 16)]
            lam, f16 = cells[(arm, 16, "shared_Linf")]
            c128, _ = arm_curves(arm, 128)
            ra["b16_to_b128"] = gain_scan(lam, f16, None, p, ref, c128)
    # ---- equal-lr gaps, measured vs predicted
    ny128tok, _ = arm_curves("nys_tok", 128)
    for B in (16, 128):
        ny, _ = arm_curves("nys", B)
        po, _ = arm_curves("polora", B)
        Nref = 9000 if B == 16 else 1125
        for lr in EQ_LR[B]:
            for nys_src, nyl in (("nys", ny),) + ((("nys_tok", ny128tok),) if B == 128 else ()):
                cn = [c for c in nyl if abs(c["lr"] - lr) < 1e-12 and c["N"] == Nref]
                cp = [c for c in po if abs(c["lr"] - lr) < 1e-12]
                if not cn or not cp:
                    continue
                cn, cp = cn[0], cp[0]
                mg = dict(zip(cn["idx"].astype(int), cn["y"]))
                pg = dict(zip(cp["idx"].astype(int), cp["y"]))
                i22 = int(round(2000/9000*Nref))
                ent = dict(measured=dict(gap_t22=float(pg[i22] - mg[i22]), gap_T=float(pg[Nref] - mg[Nref]),
                                         S=float((pg[Nref] - mg[Nref])/(pg[i22] - mg[i22])),
                                         gap_at_evals={int(s): float(pg[s] - mg[s]) for s in mg if s in pg}))
                if nys_src == "nys":
                    steps = np.arange(Nref + 1)
                    Tint = {}
                    for mode in ("shared_Linf", "free_Linf"):
                        for src in ("in_sample", "lr_held_out"):
                            cl, etas = {}, {}
                            for arm, cobs in (("nys", ny), ("polora", po)):
                                p, ref = maps[(arm, B)]
                                lam, f = cells[(arm, B, mode)]
                                if src == "lr_held_out":
                                    tr = scaled([c for c in cobs if abs(c["lr"] - lr) > 1e-12], p, ref)
                                    f = bl.fit(lam, tr, L_inf=L_inf_shared if mode == "shared_Linf" else None)
                                cl[arm] = (lam, f)
                                etas[arm] = bl.peak_power(cn if arm == "nys" else cp, p, ref)["eta"]
                            Tint = float(np.mean([etas[a].sum() for a in etas]))
                            g = gap_entry(cl, etas, B, steps, i22, Nref, Tint)
                            g["gap_at_evals"] = {int(s): float(g["gap"][int(s)]) for s in cn["idx"]}
                            for k in ("gap", "L_nys", "L_polora"):
                                g.pop(k)
                            ent[f"{mode} {src}"] = g
                res["gaps"][f"B{B} lr{lr:g} PoLoRA-{nys_src}"] = ent
    # ---- B128 gap from B16 cells (c/128 and each arm's fitted gain)
    for lr in EQ_LR[128]:
        etas, cl = {}, {}
        for arm in ("nys", "polora"):
            p, ref = maps[(arm, 16)]
            g = res["arms"][arm]["b16_to_b128"]["best_gain"]
            eta = lr*(1 - np.arange(1125)/1125)
            etas[arm] = ref*(lr/ref)**p*(eta/lr)*g
            cl[arm] = cells[(arm, 16, "shared_Linf")]
        ge = gap_entry(cl, etas, 128, np.arange(1126), 250, 1125, float(np.mean([etas[a].sum() for a in etas])))
        for k in ("gap", "L_nys", "L_polora"):
            ge.pop(k)
        res["gaps"][f"B128 lr{lr:g} PoLoRA-nys"]["from_B16_cells_gainfit"] = ge
    # ---- item 6: trunk lr 0.055 linear over 9000 at B16, halt at 4500, 562-step linear decay at B16 / B128
    HALT, Lb, lr = 4500, 562, 0.055
    eval_js = sorted(set(list(range(0, Lb + 1, 50)) + [Lb]))
    for mode in ("shared_Linf", "free_Linf"):
        pr = res["item6"][mode] = {}
        for arm in ("nys", "polora"):
            p, ref = maps[(arm, 16)]
            m = ref*(lr/ref)**p/lr        # peak-power map on this arm's B16 cell
            lam, f = cells[(arm, 16, mode)]
            gfit = res["arms"][arm]["b16_to_b128"]["best_gain"]
            trunk = m*lr*(1 - np.arange(HALT)/9000)
            lr0 = lr*(1 - HALT/9000)
            dec = m*lr0*(Lb - np.arange(Lb))/Lb
            phi, psi = cc.bases(lam, trunk, 16)
            z = phi[-1]*f["z0"] + psi[-1]*f["c"]
            for br, Bb, g in (("b16", 16, 1.), ("b128_gain1", 128, 1.), ("b128_gainfit", 128, gfit)):
                phi2, psi2 = cc.bases(lam, dec*g, Bb)
                L = f["L_inf"] + (phi2*z[None, :]).sum(1) + (psi2*f["c"]).sum(1)
                ce = (phi2*z[None, :]).sum(1)
                cn_ = (psi2*f["c"]).sum(1)
                # carried = trunk state at HALT (its energy AND its accumulated noise) propagated by the branch;
                # new_noise = noise injected during the branch
                pr.setdefault(br, {})[arm] = dict(gain=g, L_at_evals={HALT + j: float(L[j]) for j in eval_js},
                                                  carried_end=float(ce[-1]), new_noise_end=float(cn_[-1]),
                                                  trunk_energy_halt=float((phi[-1]*f["z0"]).sum()),
                                                  trunk_noise_halt=float((psi[-1]*f["c"]).sum()))
            full = m*lr*(1 - np.arange(9000)/9000)
            Lr = cc.trajectory(lam, f["z0"], f["c"], f["L_inf"], full, 16)
            pr.setdefault("trunk_ref", {})[arm] = {f"L{s}": float(Lr[s]) for s in (2000, 4500, 5062, 9000)}
        g22 = pr["trunk_ref"]["polora"]["L2000"] - pr["trunk_ref"]["nys"]["L2000"]
        ref_ev = {a: bl.read_log(f"{LOGS}/{g}/run_info/logs/log_1.out")[1] for a, g in
                  (("nys", "lowrank_linear_llama32_openmath_r256_k256"), ("polora", "rebuttal_lin0_polora_llama32_openmath_r256"))}
        pr["measured_reference_gap"] = {s: ref_ev["polora"][s]["eval_loss"] - ref_ev["nys"][s]["eval_loss"]
                                        for s in (2000, 4250, 4500, 4750, 9000) if s in ref_ev["nys"] and s in ref_ev["polora"]}
        for br in ("b16", "b128_gain1", "b128_gainfit"):
            gp = {s: pr[br]["polora"]["L_at_evals"][s] - pr[br]["nys"]["L_at_evals"][s] for s in pr[br]["nys"]["L_at_evals"]}
            pr[br]["gap"] = dict(halt=gp[HALT], end=gp[HALT + Lb], S_vs_halt=gp[HALT + Lb]/gp[HALT],
                                 S_vs_t22=gp[HALT + Lb]/g22, at_evals=gp)
    json.dump(res, open(f"{out}/stepB_arms.json", "w"), indent=1, default=float)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/bandfit")
    ap.add_argument("--steps", default="AB")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    if "A" in a.steps:
        r = step_a(a.out)
        print("seed sigma", r["seed_sigma"]["final_sd"], "p", r["rate_map"]["p"], "grid", r["grid"])
        for k, v in r["splits"].items():
            print(f"  {k}: L_inf {v['L_inf']:.4f} in {v['in_rmse_all']:.4f} held {v['held_rmse_all']:.4f}")
        for k, v in r["fixed_lr_schedule_transfer"].items():
            print("  fixed", k, np.round(v["in_rmse"], 4), {a_: round(b_, 4) for a_, b_ in v["held_rmse"].items()})
        print("  L_inf", {k: v for k, v in r["L_inf"].items() if k != "profile"})
        t = r["b16_to_b128"]
        print("  B128", {k: t[k] for k in ("rmse_gain1", "best_gain", "rmse_best_gain", "per_run_best_gain",
                                            "gain_max_stable")}, "joint", t["joint_fit"]["rmse"])
    if "B" in a.steps:
        LA = json.load(open(f"{a.out}/stepA_adamw.json"))["bands_all_b16"]["L_inf"]
        r = step_b(a.out, LA)
        for arm, v in r["arms"].items():
            for B, e in v.items():
                if B == "b16_to_b128":
                    print(arm, "B16->B128", {k: e[k] for k in ("rmse_gain1", "best_gain", "rmse_best_gain",
                                                                "per_run_best_gain")})
                    continue
                print(arm, B, "dropped", e["dropped"], "p", e.get("rate_map", {}).get("p"))
                for mode in ("shared_Linf", "free_Linf"):
                    if mode in e:
                        print("  ", mode, "Linf %.4f in %.4f" % (e[mode]["L_inf"], e[mode]["rmse_all"]),
                              "LOO", {k.split(" ", 1)[1]: round(x["rmse"], 4) for k, x in e[mode]["leave_one_lr_out"].items()},
                              "LOO p=1", {k.split(" ", 1)[1]: round(x["rmse"], 4) for k, x in e[mode]["leave_one_lr_out_p1"].items()})
        for k, v in r["gaps"].items():
            line = f"{k}: measured S {v['measured']['S']:.3f} ({v['measured']['gap_t22']:.4f} -> {v['measured']['gap_T']:.4f})"
            for src in ("shared_Linf in_sample", "shared_Linf lr_held_out", "from_B16_cells_gainfit"):
                if src in v:
                    line += f" | {src} S {v[src]['S']:.3f} ({v[src]['gap_t22']:.4f} -> {v[src]['gap_T']:.4f})"
            print(line)
        for mode, pr in r["item6"].items():
            for br in ("b16", "b128_gain1", "b128_gainfit"):
                print("item6", mode, br, {k: round(x, 4) for k, x in pr[br]["gap"].items() if k != "at_evals"})


if __name__ == "__main__":
    main()

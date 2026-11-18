"""Band-cell fits of the cross-entropy LoRA toy's eval curves (results/lora_teacher_ce/), the same machinery as the LLM
(scripts/diag/bandfit_llm.py, scripts/diag/bandfit_lib.py over autolr.curve_cells), and a toy-vs-LLM comparison of
the fitted band spectra in dimensionless units.

Data: schedules_runs.jsonl (linear / const_avg iterate = constant lr / inv_t eta0/(1+t/(0.1T))) + cal_a1.jsonl
(linear), knobs N=64000 a=1 beta=0.15; seed-mean curve per (opt, B, schedule, lr); 8 evals per run (every T/8).
The init KL (results/lora_teacher_ce/abmap_init.jsonl, a=1 beta=0.15) is added as the step-0 point.

Dimensionless comparison, per (optimizer, batch), on the cell's linear-decay run at the tuned lr:
  x_b = lam_b * sum_t eta_eff(t)       (how many e-folds band b's energy can decay over the whole run)
  energy profile  z0_b / sum z0        binned by decade of x
  noise share     (noise part) / (L - L_inf) at 0.22 T and at T
  gap split       PoLoRA - Nystrom at equal lr: energy vs noise at 0.22 T and T, and S = gap(T)/gap(0.22 T)

    python scripts/toy/bandfit_toy.py --out results/bandfit
"""
import argparse
import json
import os
import sys
import warnings
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "diag"))  # bootstrap: scripts/diag is not a package
import bandfit_lib as bl  # noqa: E402
import bandfit_llm as bll  # noqa: E402
from autolr import curve_cells as cc  # noqa: E402

TOY = "results/lora_teacher_ce"


def toy_eta(sched, lr, T, t0_frac=0.1):
    k = np.arange(T, dtype=float)
    if sched == "linear":
        return lr*(1 - k/T)
    if sched == "const_avg":
        return np.full(T, lr)
    if sched == "inv_t":
        return lr/(1 + k/(t0_frac*T))
    raise ValueError(sched)


def toy_curves(init_kl, files=("schedules_runs", "cal_a1")):
    groups = defaultdict(list)
    for f in files:
        for line in open(f"{TOY}/{f}.jsonl"):
            d = json.loads(line)
            kn = d["knobs"]
            if (kn["N"], kn["a"], kn["beta"]) != (64000, 1.0, 0.15) or not d.get("curve"):
                continue
            sch = d.get("schedule", "linear")
            if sch == "inv_t":
                assert abs(kn.get("t0_frac", 0.1) - 0.1) < 1e-12
            groups[(d["opt"], d["B"], d["T"], sch, d["lr"])].append((d["seed"], d["curve"]))
    out = defaultdict(list)
    for (opt, B, T, sch, lr), runs in groups.items():
        seen = {}
        for s, c in runs:
            seen.setdefault(s, c)          # one curve per seed (cal_a1 and schedules_runs may repeat linear cells)
        C = np.array([[v for _, v in c] for c in seen.values()], float)
        if not np.all(np.isfinite(C)):
            continue
        steps = np.array([t for t, _ in next(iter(seen.values()))], float)
        y = C.mean(0)
        sem = C.std(0, ddof=1)/np.sqrt(len(C)) if len(C) > 1 else np.full(len(y), np.nan)
        out[(opt, B)].append(dict(eta=toy_eta(sch, lr, T), B=B, idx=np.r_[0., steps], y=np.r_[init_kl, y], lr=lr, N=T,
                                  sched=sch, tag=sch, n_seeds=len(C), sem_final=float(sem[-1]),
                                  seed_sd_final=float(C[:, -1].std(ddof=1)) if len(C) > 1 else float("nan")))
    return out


def unstable_toy(c):
    """Excluded: any rise of more than 0.02 above the running minimum INCLUDING the init KL (high-lr runs whose first
    eval sits above the init loss: an early spike a fixed-spectrum quadratic cannot produce from a shared start)."""
    y = c["y"]
    return bool(np.any(y - np.minimum.accumulate(y) > 0.02))


def spectrum_summary(lam, f, eta_lin, B, N, i22):
    x = lam*eta_lin.sum()
    z = f["z0"]
    dec = np.floor(np.log10(np.maximum(x, 1e-12)))
    prof = {}
    for d in np.unique(dec):
        prof[f"1e{int(d)}<=x<1e{int(d) + 1}"] = float(z[dec == d].sum()/max(z.sum(), 1e-30))
    phi, psi = cc.bases(lam, eta_lin, B)
    E, Nn = phi@z, psi@f["c"]
    w = z/max(z.sum(), 1e-30)
    return dict(energy_profile_by_decade_of_x=prof,
                energy_weighted_median_x=float(x[np.searchsorted(np.cumsum(w), 0.5)]) if z.sum() > 0 else None,
                noise_share_t22=float(Nn[i22]/(E[i22] + Nn[i22])), noise_share_T=float(Nn[N]/(E[N] + Nn[N])),
                excess_t22=float(E[i22] + Nn[i22]), excess_T=float(E[N] + Nn[N]))


def fit_set(cs, Linf=None):
    p, ref, scan = bll.choose_p(cs, Linf)
    s = bll.scaled(cs, p, ref)
    lam, _ = bll.grid_for(s)
    f = bl.fit(lam, s, L_inf=Linf)
    return p, ref, lam, f, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/bandfit")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    init = [json.loads(l) for l in open(f"{TOY}/abmap_init.jsonl")]
    init_kl = [d["init_kl"] for d in init if d["a"] == 1.0 and d["beta"] == 0.15][0]
    data = toy_curves(init_kl)
    res = dict(init_kl=init_kl, toy={}, llm={}, gaps={})
    cells = {}
    for (opt, B), cs in sorted(data.items()):
        if opt not in ("nys", "polora", "dimuon"):
            continue
        keep = [c for c in cs if not unstable_toy(c)]
        e = res["toy"][f"{opt} B{B}"] = dict(n_curves=len(keep), dropped=[bll.key(c) for c in cs if unstable_toy(c)],
                                              seed_sd_final_median=float(np.nanmedian([c["seed_sd_final"] for c in keep])))
        p, ref, lam, f, s = fit_set(keep)
        cells[(opt, B)] = (p, ref, lam, f)
        e.update(p=p, ref=ref, L_inf=f["L_inf"], in_rmse=float(np.sqrt(f["rss"]/f["n"])),
                 rmse_by_sched={sch: float(np.sqrt(np.mean([r**2 for c, r in zip(s, f["rmse"]) if c["sched"] == sch])))
                                for sch in sorted(set(c["sched"] for c in s))})
        # schedule transfer: fit linear + const_avg, predict inv_t (all lrs)
        tr = [c for c in s if c["sched"] != "inv_t"]
        he = [c for c in s if c["sched"] == "inv_t"]
        if tr and he:
            ft = bl.fit(lam, tr)
            e["inv_t_held_out_rmse"] = bl.rmse(np.concatenate([bl.predict(lam, ft, h)[1:] for h in he]),
                                               np.concatenate([h["y"][1:] for h in he]))
            e["inv_t_held_out_final_err"] = {f"lr{h['lr']:g}": float(bl.predict(lam, ft, h)[-1] - h["y"][-1]) for h in he}
        lin = [c for c in keep if c["sched"] == "linear"]
        best = min(lin, key=lambda c: c["y"][-1])
        eta = bl.peak_power(best, p, ref)["eta"]
        e["tuned_linear_lr"] = best["lr"]
        e["spectrum"] = spectrum_summary(lam, f, eta, B, best["N"], int(round(0.2222*best["N"])))
        e["bands"] = dict(lam=lam.tolist(), z0=f["z0"].tolist(), c=f["c"].tolist())
    # equal-lr toy gaps (PoLoRA - Nystrom), linear schedule, measured vs cell
    for B in (16, 128):
        if ("nys", B) not in cells or ("polora", B) not in cells:
            continue
        ny = {c["lr"]: c for c in data[("nys", B)] if c["sched"] == "linear"}
        po = {c["lr"]: c for c in data[("polora", B)] if c["sched"] == "linear"}
        for lr in sorted(set(ny) & set(po)):
            cn, cp = ny[lr], po[lr]
            N = cn["N"]
            j22 = int(np.argmin(np.abs(cn["idx"] - 0.2222*N)))   # nearest eval (evals every N/8)
            i22 = int(cn["idx"][j22])
            mg = cp["y"] - cn["y"]
            cl, etas = {}, {}
            for arm, c in (("nys", cn), ("polora", cp)):
                p, ref, lam, f = cells[(arm, B)]
                cl[arm] = (lam, f)
                etas[arm] = bl.peak_power(c, p, ref)["eta"]
            g = bll.gap_entry(cl, etas, B, np.arange(N + 1), i22, N, float(np.mean([etas[x].sum() for x in etas])))
            for k in ("gap", "L_nys", "L_polora"):
                g.pop(k)
            res["gaps"][f"B{B} lr{lr:g}"] = dict(
                measured=dict(step_t22=i22, gap_t22=float(mg[j22]), gap_T=float(mg[-1]), S=float(mg[-1]/mg[j22]),
                              seed_sem_final=float(np.hypot(cn["sem_final"], cp["sem_final"]))),
                cell=g)
    # LLM counterparts in the same units (cells refitted exactly as scripts/diag/bandfit_llm.py step B, free L_inf)
    for arm in ("nys", "polora", "dimuon"):
        for B in (16, 128):
            cs, _ = bll.arm_curves(arm, B)
            p, ref, lam, f, s = fit_set(cs)
            lin = [c for c in cs if c["N"] in (9000, 1125)]
            best = min(lin, key=lambda c: c["y"][-1])
            eta = bl.peak_power(best, p, ref)["eta"]
            res["llm"][f"{arm} B{B}"] = dict(p=p, L_inf=f["L_inf"], tuned_linear_lr=best["lr"],
                                             spectrum=spectrum_summary(lam, f, eta, B, best["N"],
                                                                       int(round(0.2222*best["N"]))))
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(f"{a.out}/stepC_toy.json", "w"), indent=1, default=float)
    for side in ("toy", "llm"):
        for k, v in res[side].items():
            sp = v["spectrum"]
            print(side, k, "p", v["p"], "Linf %.4f" % v["L_inf"], "rmse", round(v.get("in_rmse", float("nan")), 4),
                  "invt_held", round(v.get("inv_t_held_out_rmse", float("nan")), 4),
                  "noise share t22/T %.2f/%.2f" % (sp["noise_share_t22"], sp["noise_share_T"]),
                  "med x %.3g" % (sp["energy_weighted_median_x"] or float("nan")),
                  {kk: round(vv, 2) for kk, vv in sp["energy_profile_by_decade_of_x"].items() if vv > 0.01})
    for k, v in res["gaps"].items():
        m, c = v["measured"], v["cell"]
        print("toy gap", k, "measured S %.3f (%.4f -> %.4f, sem %.4f)" % (m["S"], m["gap_t22"], m["gap_T"], m["seed_sem_final"]),
              "| cell S %.3f (%.4f -> %.4f) dE22 %.4f dN22 %.4f dE_T %.4f dN_T %.4f" % (
                  c["S"], c["gap_t22"], c["gap_T"], c["d_energy_t22"], c["d_noise_t22"], c["d_energy_T"], c["d_noise_T"]))


if __name__ == "__main__":
    main()

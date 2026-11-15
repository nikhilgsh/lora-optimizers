"""Readouts for results/ab_split (see scripts/analysis/ab_split_launch.py).

    python scripts/analysis/ab_split_readout.py wstar <noise.json> <probe_train.out> <w_star.json>
    python scripts/analysis/ab_split_readout.py smoke <smoke_dir>
    python scripts/analysis/ab_split_readout.py final [<results/ab_split>]

Definitions. Per pair, U_A = B dA and U_B = dB A (pre-step factors). From K independent draws of one step at the
probe checkpoint (lora_playground/update_noise.py): omega_i = ||E U_i||_F / sqrt(E ||U_i||_F^2) (bias-corrected),
w* = omega_B^2 / (omega_A^2 + omega_B^2), median over pairs. Primary variant: momentum off, grad_accum 2 (half the
production batch of 4 microbatches).
Tracking: at every merged_step event, S_real(t) = lr x merged_tangent_over_lr_median (median over pairs of the
realized ||B dA + dB A||_F) must equal the schedule's S(t) within 1%.
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics
import sys

from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
from lora_playground.dimuon_split import load_step_schedule, schedule_target  # noqa: E402

PRIMARY = ("off", 2)


def events(path, kind):
    out = []
    for line in open(path):
        if f'"event": "{kind}"' in line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def config(path):
    c = events(path, "config")
    return c[0] if c else None


def tracking(path):
    """Per merged_step event: (step, S_target, S_real median, mean, rss); and the max relative median error."""
    cfg = config(path)
    sch = cfg.get("cw_step_schedule") or next(t for t in cfg["command"].split("--cw_step_schedule ")[1:2]).split()[0]
    _, st_, S_ = load_step_schedule(os.path.join(ROOT, sch))
    rows = []
    for e in events(path, "merged_step"):
        tgt = schedule_target(st_, S_, e["step"])
        n = [x * e["lr"] for x in e["merged_tangent_over_lr"]]
        rows.append({"step": e["step"], "target": tgt, "median": e["lr"] * e["merged_tangent_over_lr_median"],
                     "mean": sum(n) / len(n), "rss": e["merged_tangent_rss"], "w": e["dBA_share_median"]})
    errs = [abs(r["median"] - r["target"]) / r["target"] for r in rows if r["target"]]
    return rows, (max(errs) if errs else float("nan"))


def wstar(noise_json, train_out, out_json):
    recs = json.load(open(noise_json))
    pick = {(r["momentum"], r["grad_accum"]): r for r in recs}
    prim = pick[PRIMARY]
    ss = [e for e in events(train_out, "step_schedule")]
    w_pf = ss[-1]["w_median"] if ss else None
    ms = events(train_out, "merged_step")
    w_pf_ms = ms[-1]["dBA_share_median"] if ms else None
    w = prim["median_w_star"]
    near = [x for x in (0.5, w_pf) if x is not None and abs(w - x) < 0.05]
    res = {"w_star": round(w, 4), "skip_fixed_w": bool(near), "skip_reason": near,
           "primary": {"momentum": PRIMARY[0], "grad_accum": PRIMARY[1]},
           "per_factor_w_at_ckpt_step_schedule": w_pf, "per_factor_w_at_ckpt_merged_step": w_pf_ms,
           "variants": {f"{m}_k{k}": {kk: r[kk] for kk in ("median_omega_A", "median_omega_B", "median_w_star",
                                                            "median_w_realized", "n_draws", "median_signal",
                                                            "median_rms_step")}
                        for (m, k), r in pick.items()}}
    json.dump(res, open(out_json, "w"), indent=1)
    print(json.dumps(res, indent=1))


def smoke(d):
    ok = True
    for name, w_exp in (("smoke_pf", None), ("smoke_bal", 0.5), ("smoke_fw", 0.3)):
        p = f"{d}/{name}.out"
        rows, err = tracking(p)
        ev = events(p, "eval")
        spec = events(p, "merged_spectrum")
        fin = all(math.isfinite(e["eval_loss"]) for e in ev) and len(ev) >= 1
        wok = w_exp is None or all(abs(r["w"] - w_exp) < 0.01 for r in rows if r["step"] > 1)
        good = fin and err < 0.01 and wok and len(spec) > 0 and len(rows) > 0
        ok &= good
        print(f"{name}: evals {[round(e['eval_loss'], 4) for e in ev]} tracking_max_err {err:.2e} "
              f"w {[round(r['w'], 3) for r in rows]} spectra {len(spec)} srank_med "
              f"{statistics.median(spec[-1]['srank']) if spec else None} -> {'PASS' if good else 'FAIL'}")
    ws = json.load(open(f"{d}/w_star.json")) if os.path.exists(f"{d}/w_star.json") else None
    pok = ws is not None and all(math.isfinite(v["median_omega_A"]) and math.isfinite(v["median_omega_B"])
                                 for v in ws["variants"].values())
    ok &= pok
    print(f"probe: {ws and ws['variants']} -> {'PASS' if pok else 'FAIL'}")
    print("SMOKE_VERDICT", "PASS" if ok else "FAIL")


def final(d):
    out = {}
    for p in sorted(glob.glob(f"{d}/*_*.out")):
        name = os.path.basename(p)[:-4]
        if name.split("_")[0] not in ("pf", "bal", "fw") or name.endswith("_task"):
            continue
        ev = events(p, "eval")
        if not ev:
            continue
        ema = events(p, "ema_eval")
        rows, err = tracking(p)
        spec = events(p, "merged_spectrum")
        last = ev[-1]
        rec = {"step": last["step"], "eval_loss": last["eval_loss"],
               "ema": {str(e.get("beta")): e["eval_loss_ema"] for e in ema if e["step"] == last["step"]},
               "tracking_max_rel_err": err, "tracking_ok": err < 0.01,
               "w_mean": statistics.mean(r["w"] for r in rows) if rows else None,
               "spread_mean_over_median": statistics.mean(r["mean"] / r["median"] for r in rows if r["median"]),
               "spread_rss_over_median": statistics.mean(r["rss"] / r["median"] for r in rows if r["median"]),
               "srank_median_runmean": statistics.mean(statistics.median(s["srank"]) for s in spec) if spec else None}
        out[name] = rec
        print(name, json.dumps(rec))
    json.dump(out, open(f"{d}/final.json", "w"), indent=1)
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "wstar":
        wstar(*sys.argv[2:5])
    elif mode == "smoke":
        smoke(sys.argv[2])
    elif mode == "final":
        final(sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/results/ab_split")

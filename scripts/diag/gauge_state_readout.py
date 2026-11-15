"""Readout of the gauge-state real run (results/gauge_state/real_dimuon_r256.npz) with the toy calibration.

    python scripts/diag/gauge_state_readout.py results/gauge_state/real_dimuon_r256.npz [toy_frozen_rot.json ...]

Prints medians / max over pairs per phase (early: steps 101-300, late: last 300 steps) of ||X||_F/sqrt r, the gauge
share, the EMA-weighted drifts delta_0.9 / delta_0.99 (||D_b||_F/sqrt r, D_b <- b (D_b + X)), and the windowed drifts
win10 / win100 (Frobenius RMS and spectral); predicted damage from the toy frozen-state calibration
D_m/||m||^2 = c_m delta_0.9^2, D_V/entry = c_V delta_0.99^2; and the fresh-gradient scores if present.
Writes <npz stem>_summary.json."""
import json
import sys

import numpy as np


def phase_stats(a, sl):
    x = a[sl]
    pair_med = np.nanmedian(x, axis=0)            # per-pair median over steps
    return {"median": float(np.nanmedian(x)), "p90_pair": float(np.nanpercentile(pair_med, 90)),
            "max_pair_median": float(np.nanmax(pair_med)), "max": float(np.nanmax(x))}


def main():
    path = sys.argv[1]
    d = np.load(path)
    steps = d["steps"]
    n = len(steps)
    phases = {"early": slice(100, 300), "late": slice(max(n - 300, 0), n)}
    keys = ["xF", "share", "ema_0.9", "ema_0.99", "win10", "win100", "ema_0.9_spec", "ema_0.99_spec",
            "win10_spec", "win100_spec", "cg_rel"]
    out = {"n_steps": int(n), "n_pairs": int(d["xF"].shape[1]),
           "phases": {ph: {k: phase_stats(d[k], sl) for k in keys} for ph, sl in phases.items()}}
    # calibration from the frozen-state toy (state moved by gauge only): coefficient at slope 2
    cal = {}
    for f in sys.argv[2:]:
        t = json.load(open(f))
        kind = t["args"]["kind"]
        s = t["summary"]
        ok = [i for i, e in enumerate(t["eps"]) if 0 < e and s["delta_b1"][i] <= 0.1]
        okm = [i for i in ok if s["delta_b1"][i] >= 0.009]   # below this D_m is within its sem
        cal[kind] = {"c_m": float(np.median([s["D_m_rel_msq"][i] / s["delta_b1"][i] ** 2 for i in okm])),
                     "c_V": float(np.median([s["D_V_per_entry"][i] / s["delta_b2"][i] ** 2 for i in ok
                                             if s["delta_b2"][i] <= 0.3])),
                     "c_C": float(np.median([s["D_C_per_entry"][i] / s["delta_b2"][i] ** 2 for i in ok
                                             if s["delta_b2"][i] <= 0.3]))}
    out["calibration"] = cal
    pred = {}
    for ph in phases:
        p = out["phases"][ph]
        for kind, c in cal.items():
            pred[f"{ph}_{kind}"] = {
                "momentum_Dm_rel_msq_median": c["c_m"] * p["ema_0.9"]["median"] ** 2,
                "momentum_Dm_rel_msq_maxpair": c["c_m"] * p["ema_0.9"]["max_pair_median"] ** 2,
                "diag_v_DV_per_entry_median": c["c_V"] * p["ema_0.99"]["median"] ** 2,
                "gram_DC_per_entry_median": c["c_C"] * p["ema_0.99"]["median"] ** 2,
                "diag_v_DV_per_entry_maxpair": c["c_V"] * p["ema_0.99"]["max_pair_median"] ** 2}
    out["predicted"] = pred
    if "score_D_m" in d.files:
        K = int(d["score_K"])
        dm, et, msq, dc = d["score_D_m"], d["score_err_tr"], d["score_msq"], d["score_D_C"]
        nent = d["score_n_ent"].astype(float)
        pdm = d["score_D_m_per_draw"]; pdc = d["score_D_C_per_draw"]; pet = d["score_err_tr_per_draw"]
        out["scores"] = {
            "K": K,
            "D_m_total_over_err_total": float(dm.sum() / et.sum()),
            "D_m_total_over_msq_total": float(dm.sum() / msq.sum()),
            "D_m_total_sem_over_msq": float(pdm.std(ddof=1) / np.sqrt(K) / msq.sum()),
            "D_m_rel_msq_pair_median": float(np.median(dm / msq)),
            "D_C_per_entry_total": float(dc.sum() / nent.sum()),
            "D_C_per_entry_sem": float(pdc.std(ddof=1) / np.sqrt(K) / nent.sum()),
            "D_C_per_entry_pair_median": float(np.median(dc / nent)),
            "err_over_msq_total": float(et.sum() / msq.sum()),
            "fe_m_median": float(np.median(d["score_fe_m"])), "fe_m_max": float(np.max(d["score_fe_m"])),
            "fe_GA_median": float(np.median(d["score_fe_GA"])), "fe_GB_median": float(np.median(d["score_fe_GB"]))}
    js = path.rsplit(".", 1)[0] + "_summary.json"
    with open(js, "w") as f:
        json.dump(out, f, indent=1)
    for ph in phases:
        p = out["phases"][ph]
        print(f"[{ph}] " + "  ".join(f"{k}: med {p[k]['median']:.2e} max-pair-med {p[k]['max_pair_median']:.2e}"
                                     for k in ("xF", "share", "ema_0.9", "ema_0.99", "win10", "win100")))
    print(json.dumps({"calibration": cal, "predicted": pred, "scores": out.get("scores")}, indent=1))


if __name__ == "__main__":
    main()

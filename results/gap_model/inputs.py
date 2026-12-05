"""Collect the per-state inputs of the gap model (docs/notes/gap_model.md) into results/gap_model/inputs.json.

Per arm (cand = lin_cand_lr0.12, l1 = lin_cand_l1_lr0.12; B16, lr 0.12, eta(t) = 1 - t/9000) and state:
  z_top     top Ritz values of the noise-averaged mean map, eps P_eff^1/2 G P_eff^1/2 (results/eos_probe/*.out,
            precond_sharpness events, lambda_top_mean_n128), sorted per read and averaged over the reads of one unit.
            The unit with the most values wins (_r / _h: top 20; _m: top 4).
  trace     Hutchinson tr(G P_eff) of the same operator (trHP_mean_n128) where a unit ran it (_h; _r at 7500/8500).
  c         P-weighted noise scale of the same operator, tr(P_eff Cov_step) / tr(G P_eff) (c_mean_n128), Kronecker noise
            model from 128 held-out sequences (lora_playground/precond_sharpness.py:_measure_mean).
  floor_test (step 2000 only): tr(H P) and c of the linear "mom" map on 48 training B16 gradients
            (results/floor_test/noise_floor/floor_summary.json); a different estimator of the same quantities.
usage: python results/gap_model/inputs.py
"""
import glob
import json
import os
import re

import numpy as np

R = "/mnt/home/nghosh/lora/results"
O = os.path.join(R, "gap_model")
ARMS = {"cand": "lin_cand_lr0.12", "l1": "lin_cand_l1_lr0.12"}
PREF = ("_h", "_r", "_m")
TKEYS = ("trace", "trace_reads", "trace_se", "c", "trPCov")
# Document-count correction (results/trace_reconcile/doc_count_check.json; library fix 857adf11): every mean-map unit read
# here ran with LORA_SHARP_BSEQ=16 slots, but a B16 step averages D = 3.85 x 16 = 61.6 documents. The deterministic-
# equivalent gain is homogeneous of degree -1/2 in the noise, so the logged z, traces and trPCov read low by sqrt(D)
# (trPCov: c x trace, net 1/sqrt(D) high) and c reads high by D. Applied to every eos value below.
D_DOCS = json.load(open("/mnt/home/nghosh/lora/results/trace_reconcile/doc_count_check.json"))["D_docs"]
SQ = float(np.sqrt(D_DOCS))


def events(path):
    out = []
    for line in open(path):
        if '"event": "precond_sharpness"' in line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def unit(path):
    ps = [p for p in events(path) if "lambda_top_mean_n128" in p]
    if not ps:
        return None
    k = min(len(p["lambda_top_mean_n128"]) for p in ps)
    Zs = -np.sort(-np.array([p["lambda_top_mean_n128"][:k] for p in ps]), axis=1) * SQ
    rec = {"n_reads": len(ps), "read_steps": [p["step"] for p in ps], "eta_reads": [p["lr"] / 0.12 for p in ps],
           "z_top": Zs.mean(0).tolist(), "z_top_reads": Zs.tolist(),
           "z1_spread": [float(Zs[:, 0].min()), float(Zs[:, 0].max())]}
    tr = [p["trHP_mean_n128"] for p in ps if "trHP_mean_n128" in p]
    if tr:
        rec["trace"] = float(np.mean(tr)) * SQ
        rec["trace_reads"] = [x * SQ for x in tr]
        rec["trace_se"] = float(np.mean([p["trHP_mean_se_n128"] for p in ps if "trHP_mean_se_n128" in p])) * SQ
        rec["c"] = float(np.mean([p["c_mean_n128"] for p in ps if "c_mean_n128" in p])) / D_DOCS
        rec["trPCov"] = float(np.mean([p["trPCov_mean_n128"] for p in ps if "trPCov_mean_n128" in p])) / SQ
    return rec


def collect():
    res = {}
    for arm, run in ARMS.items():
        states = {}
        for f in sorted(glob.glob(f"{R}/eos_probe/{run}_s*.out") + glob.glob(f"{O}/eos_h/{run}_s*_h.out")):
            m = re.match(rf"{re.escape(run)}_s(\d+)(_[a-z])?\.out$", os.path.basename(f))
            if m is None or (m.group(2) or "") not in PREF:
                continue
            rec = unit(f)
            if rec is not None:
                rec["tag"] = m.group(2)
                states.setdefault(int(m.group(1)), []).append(rec)
        merged = {}
        for st in sorted(states):
            recs = states[st]
            zrec = max(recs, key=lambda r: (len(r["z_top"]), -PREF.index(r["tag"])))
            out = {k: v for k, v in zrec.items() if k not in TKEYS}
            pool = [r for r in recs if len(r["z_top"]) == len(zrec["z_top"])]      # pool reads of equal-length units
            Zp = np.array(sum((r["z_top_reads"] for r in pool), []))
            out.update(z_top=Zp.mean(0).tolist(), z_top_reads=Zp.tolist(), n_reads=len(Zp),
                       eta_reads=sum((r["eta_reads"] for r in pool), []),
                       z1_spread=[float(Zp[:, 0].min()), float(Zp[:, 0].max())], tag="+".join(r["tag"] for r in pool))
            trecs = sorted([r for r in recs if "trace" in r], key=lambda r: PREF.index(r["tag"]))
            if trecs:
                out.update({k: trecs[0][k] for k in TKEYS})
                out["trace_tag"] = trecs[0]["tag"]
                out["trace_unit_sum_top"] = float(sum(trecs[0]["z_top"]))
            out["units"] = {r["tag"]: len(r["z_top"]) for r in recs}
            merged[str(st)] = out
        res[arm] = merged
    fs = json.load(open(f"{R}/floor_test/noise_floor/floor_summary.json"))
    for arm in ARMS:
        a = fs["arms"][arm]["mom"]
        res[arm + "_floor_test_2000"] = {"trace": a["trHP"][0], "c": a["c"], "F_stationary": a["F"],
                                         "trPCov": a["trPCov"]}
    res["jitter_2000"] = fs["targets"]["jitter"]
    return res


if __name__ == "__main__":
    res = collect()
    json.dump(res, open(f"{O}/inputs.json", "w"), indent=1)
    for arm in ARMS:
        print(arm)
        for st, r in res[arm].items():
            z = r["z_top"]
            print(f"  {st:>5} {r['tag']} reads {r['n_reads']} n_top {len(z):2d} z1 {z[0]:6.2f} zK {z[-1]:6.2f} "
                  f"sum_top {sum(z):7.1f} trace {r.get('trace', float('nan')):8.1f} "
                  f"trace/sum_top(same unit) {r.get('trace', np.nan) / r.get('trace_unit_sum_top', np.nan):5.1f} "
                  f"c {r.get('c', float('nan')):.3e} units {r['units']}")
    print("INPUTS_OK")

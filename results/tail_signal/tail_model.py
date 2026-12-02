"""Add a far-tail signal reservoir to v5_head_xf.py's signal term and to delta_traj/traj.py's trajectory.

Tail term (same saturating form as the head): per fx direction j with 0 < tau_j < theta0/9 (fx in-sample tau and theta0
exactly as v5_head_xf.py's head mask), R0_j = b_tail c_T / (2 m_tail); loss contribution R0_j exp(-Z_j,R(t)), Z from the
rule's own gains y_R (polon delta 1e-4, polon_d8 delta 1e-8), the same normalisation and block sum as v5 / traj.py.
Inputs b_tail (cross-fit, batches [96,192)) and m_tail (GN on disjoint eval contexts, pooled) from tail_xf.py's json.
Endpoint: dL(d8 - polon) = head signal (v5 rows) + tail signal + NOISE (-6.3e-3).
Trajectory: traj.json rows (noise + head signal, per case) + tail signal at each eval step, c multiplying Z as in traj.py.
# SPLIT: n/a, combines cross-fit inputs already built on disjoint sets; selects nothing
usage: python tail_model.py attn.json mlp.json"""
import json
import math
import sys

import numpy as np
import torch

NT, T, BL, OMEGA, NU_RUN, NU, NOISE, GAM, STEP = 32768, 9000, 30, 0.79, 0.0526, 0.0706, -6.3e-3, 0.5772156649, 4500
S_T = np.array([0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 4500, 6000, 7500, 8500, 9000])
S_LN = np.array([0, 0, .196, .280, .342, .390, .432, .451, .477, .580, .593, .604, .586, .586])
EVAL = np.arange(250, T + 1, 250)
per = {}
for f in sys.argv[1:]:
    per.update({k: v for k, v in json.load(open(f))["per_side"].items() if v["n_tail"] >= 10})   # sides with a tail
FL = json.load(open("/mnt/home/nghosh/lora/results/tail_signal/floor_read_attn_mlp.json"))
B_FLOOR = FL["pooled_floor_measured_m"]   # NQM floor at each side's measured m_tail, n-weighted over the tail
mods = sorted({v["module"] for v in per.values()})


def pool(vs):
    return {"b_xf": sum(v["s2_xf"] for v in vs) / sum(v["n_xf"] for v in vs),
            "m_pooled": float(np.mean([v["m_tail_pooled"] for v in vs])),   # per-side pooled m, averaged over sides
            "m_med": float(np.median([v["m_tail_med"] for v in vs]))}


P = {md: pool([v for v in per.values() if v["module"] == md]) for md in mods}
P["ALL"] = pool(list(per.values()))
print(f"sides with a tail (n_tail >= 10): {len(per)}; modules {mods}; other modules (no tail) use ALL; NQM floor at measured m {B_FLOOR:.3e}")
for k, v in P.items():
    print(f"{k:9s} b_tail xf {v['b_xf']:.3e} m_tail pooled {v['m_pooled']:.3g} median {v['m_med']:.3g}")

fx = torch.load("/mnt/home/nghosh/lora/results/polon_spectra/fx_s4500_polon.pt", map_location="cpu", weights_only=False)
names = fx["names"]; eta_s = 1 - STEP / T
tb = np.arange(0, T, BL) + BL / 2; etab = 1 - tb / T
s_rel = np.exp(np.interp(tb, S_T, S_LN) - np.interp(STEP, S_T, S_LN))
nb = np.array([np.searchsorted(tb, t) for t in EVAL])


def tail_traj(bm, c=1.0, rules=("polon", "polon_d8")):
    """Remaining tail reservoir per rule at each eval step, at T, and the reservoir R0 at s4500's spectrum."""
    out = {R: np.zeros(len(EVAL)) for R in rules}; endT = {R: 0.0 for R in rules}; res = 0.0
    for key, s in fx["side_stats"]["raw"].items():
        b, m = bm(names[key[0]].split(".")[-1])
        tau = s["tau"].double().numpy(); ok = tau > 0; tau = tau[ok]
        cT = s["r"] / NT; sp_peak = s["s_p"] / eta_s; S = s["s_p"] * T / (2 * eta_s)
        th0 = cT / S * math.sqrt(NU * s["trace"] / (math.log(s["d"]) + GAM))
        tl = tau < th0 / 9
        if not tl.any():
            continue
        R0 = np.full(tl.sum(), b * cT / (2 * m)); res += R0.sum()
        for R in rules:
            y = np.abs(np.asarray(s["y"][R], dtype=np.float64)[:-1][ok]); y /= math.sqrt(NU_RUN * float((tau * y ** 2).sum()))
            dZ = c * 2 * BL * OMEGA * sp_peak * (etab * s_rel)[:, None] * (y * tau / cT)[tl][None, :]
            Zc = np.vstack([np.zeros(tl.sum()), np.cumsum(dZ, 0)])
            out[R] += (R0[None, :] * np.exp(-Zc[nb])).sum(1)
            endT[R] += float((R0 * np.exp(-Zc[-1])).sum())
    return out, endT, res


HEAD = {"permod_b_m_pooled": 1.362e-03, "permod_b_m_median": 1.422e-03}   # v5_head_xf.log rows, dL(d8 - polon)
ROWS = {"global b_xf, m pooled": lambda md: (P["ALL"]["b_xf"], P["ALL"]["m_pooled"]),
        "global b_xf, m median": lambda md: (P["ALL"]["b_xf"], P["ALL"]["m_med"]),
        "per-module b_xf, m pooled": lambda md: (P.get(md, P["ALL"])["b_xf"], P.get(md, P["ALL"])["m_pooled"]),
        "per-module b_xf, m median": lambda md: (P.get(md, P["ALL"])["b_xf"], P.get(md, P["ALL"])["m_med"]),
        "global excess b_xf - floor, m pooled": lambda md: (P["ALL"]["b_xf"] - B_FLOOR, P["ALL"]["m_pooled"])}
print("\n== endpoint (T = 9000), c = 1: dL(d8 - polon) = head + tail + noise")
endres = {}
for lab, f in ROWS.items():
    _, eT, res = tail_traj(f)
    tsig = eT["polon_d8"] - eT["polon"]
    endres[lab] = tsig
    print(f"{lab:28s} tail reservoir {res:.4g} nats, remaining at T polon {eT['polon']:.4g} d8 {eT['polon_d8']:.4g} | "
          f"tail dL {tsig:+.3e} | + head {HEAD['permod_b_m_pooled']:+.3e} + noise {NOISE:+.1e} = "
          f"{tsig + HEAD['permod_b_m_pooled'] + NOISE:+.3e}")

tj = json.load(open("/mnt/home/nghosh/lora/results/delta_traj/traj.json"))
out = {"endpoint_tail": endres, "P": P, "cases": {}}
for cname, cs in tj["cases"].items():
    c = cs["c"]
    print(f"\n== trajectory, case {cname} (c = {c:.4f}); columns: step | measured | traj.py gap (noise + head, pooled) | "
          "tail dL per row: global-pooled / global-median / permod-pooled / permod-median / global-excess | gap + tail (permod pooled)")
    T_ = {lab: tail_traj(f, c)[0] for lab, f in ROWS.items()}
    rows = []
    for i, r in enumerate(cs["rows"]):
        tl = {lab: float(v["polon_d8"][i] - v["polon"][i]) for lab, v in T_.items()}
        g = r["gap_pooled"] + tl["per-module b_xf, m pooled"]
        rows.append(dict(step=r["step"], meas=r["meas"], gap_traj=r["gap_pooled"], tail=tl, gap_with_tail=g))
        if r["step"] % 500 == 0 or r["step"] in (250, 3500):
            print(f"{r['step']:5d} {r['meas'] if r['meas'] is not None else float('nan'):+.2e} | {r['gap_pooled']:+.3e} | "
                  + " / ".join(f"{x:+.2e}" for x in tl.values()) + f" | {g:+.3e}")
    out["cases"][cname] = rows
json.dump(out, open("/mnt/home/nghosh/lora/results/tail_signal/tail_model.json", "w"), indent=1)
print("TAIL_MODEL_OK")

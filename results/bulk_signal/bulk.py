"""Add a residual low-tau bulk SIGNAL term to the delta-trajectory model of results/delta_traj/traj.py.

Residual per tau/theta0 band (A: [0,1/9), B: [1/9,1/3)) and state s in {2000,4500,7500,8500}:
  b_res(s) = max(0, measured pooled SNR - NQM floor SNR at m = 56 (drift))   (results/theta_pers_attrib/nqm_read.log)
Per direction j of band X on the fixed polon s4500 spectrum (fx_s4500_polon.pt, the traj.py harness):
  R_j(t) = b_res,X(t) c_T / (2 m),  m = 56 (the floor's m) or the per-module pooled head m (variant 'mhead')
  per 30-step block k: dZ_jk = c 2 BL omega s_peak eta_k s_rel_k y_j tau_j / c_T   (traj.py own-side z, omega = 0.79)
  captured P_jk = R_j(t_k) (1 - exp(-dZ_jk)); bulk loss L_bulk(t) = - sum_{blocks before t} P_jk
Refill variants: 'block' = reservoir refilled every 30-step block, b_res interpolated linearly in t (flat outside
[2000,8500]); 'window' = refilled at window starts [0,3250,6000,8000] with b_res of state 2000/4500/7500/8500,
depleting within the window (captured so far = R (1 - exp(-Z_window-so-far))).
Gap model = traj.json noise + traj.json head signal (pooled-m row) + bulk(d8) - bulk(polon).
Cand: signal-only (head + bulk) vs polon; no cand noise rules exist in results/m_spectrum/.
# SPLIT: in-sample: band SNR and floor are measured on the CAND arm's cache (link_L2/cache.npz) at 4 states and applied
#   to the polon s4500 spectrum; band membership uses the fx file's in-sample tau; head inputs are traj.py's cross-fit
#   rows (results/head_xf/). Nothing is fitted or selected here; the measured gaps are read only for comparison.
usage: OMP_NUM_THREADS=4 python bulk.py"""
import json, math, os, re
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..")
T, BL, OMEGA, NU_RUN, NU, NT, GAM = 9000, 30, 0.79, 0.0526, 0.0706, 32768, 0.5772156649
EVAL = np.arange(250, T + 1, 250)
STATES = np.array([2000, 4500, 7500, 8500])
S_T = np.array([0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 4500, 6000, 7500, 8500, 9000])
S_LN = np.array([0, 0, .196, .280, .342, .390, .432, .451, .477, .580, .593, .604, .586, .586])

# ---- residual SNR from the nqm_read log (tau/theta0 section) ----
txt = open(os.path.join(R, "theta_pers_attrib", "nqm_read.log")).read().split("=== tau/theta0 bands")[1]
bres = {}
for lab, lo in (("A", "0"), ("B", "0.11")):
    blk = txt.split(f" u[{lo},")[1].split(" u[")[0]
    meas = np.array([float(x) for x in re.search(r"measured SNR ([^|]+)\|", blk).group(1).split()])
    pred = np.array([float(x) for x in re.search(r"m56\s+drift pred ([\d.e+\- ]+?)  pred/meas", blk).group(1).split()])
    bres[lab] = dict(meas=meas, floor=pred, res=np.maximum(meas - pred, 0), res_signed=meas - pred)
    print(f"band {lab}: meas {meas} floor(m56) {pred} residual {meas - pred}")
EDGE = {"A": (0, 1 / 9), "B": (1 / 9, 1 / 3)}

traj = json.load(open(os.path.join(R, "delta_traj", "traj.json")))
per = {}
for f in ("attn.json", "mlp.json"):
    per.update(json.load(open(os.path.join(R, "head_xf", f)))["per_side"])
mhead, bhead = {}, {}
for md in {v["module"] for v in per.values()}:
    vs = [v for v in per.values() if v["module"] == md]
    m = np.concatenate([np.asarray(v["m_head"]) for v in vs]); t = np.concatenate([np.asarray(v["tau_head"]) for v in vs])
    e = np.concatenate([np.asarray(v["step_energy_head"]) for v in vs]); mhead[md] = float((e * m * t).sum() / (e * t).sum())
    bhead[md] = sum(v["s2_xf"] for v in vs) / sum(v["n_xf"] for v in vs)

fx = torch.load(os.path.join(R, "polon_spectra", "fx_s4500_polon.pt"), map_location="cpu", weights_only=False)
names = fx["names"]; step = 4500; eta_s = 1 - step / T
tb = np.arange(0, T, BL) + BL / 2; etab = 1 - tb / T
s_rel = np.exp(np.interp(tb, S_T, S_LN) - np.interp(step, S_T, S_LN))
nb = np.array([np.searchsorted(tb, t) for t in EVAL])
WIN = np.array([0, 3250, 6000, 8000])
ARMS = ("polon", "polon_d8", "cand", "I")


def bulk(c, mode, mrule, bands=("A", "B")):
    out = {a: np.zeros(len(EVAL)) for a in ARMS}; ndir = {b: 0 for b in bands}; Zt = {}
    wi = np.searchsorted(WIN, tb, side="right") - 1
    for key, s in fx["side_stats"]["raw"].items():
        md = names[key[0]].split(".")[-1]; m = 56.0 if mrule == "m56" else mhead[md]
        tau = s["tau"].double().numpy(); ok = tau > 0; tau = tau[ok]
        cT = s["r"] / NT; sp_peak = s["s_p"] / eta_s; S = s["s_p"] * T / (2 * eta_s)
        th0 = cT / S * math.sqrt(NU * s["trace"] / (math.log(s["d"]) + GAM)); u = tau / th0
        ys = {}
        for a in ARMS:
            y = np.abs(np.asarray(s["y"][a], dtype=np.float64)[:-1][ok]); ys[a] = y / math.sqrt(NU_RUN * float((tau * y ** 2).sum()))
        for bd in bands:
            msk = (u >= EDGE[bd][0]) & (u < EDGE[bd][1]); ndir[bd] += int(msk.sum())
            if not msk.any():
                continue
            if mode == "block":
                Rb = np.interp(tb, STATES, bres[bd]["res"]) * cT / (2 * m)
            else:
                Rb = bres[bd]["res"][wi] * cT / (2 * m)
            for a in ARMS:
                dZ = c * 2 * BL * OMEGA * sp_peak * (etab * s_rel)[:, None] * (ys[a][msk] * tau[msk] / cT)[None, :]
                Zt.setdefault((a, bd), []).append(dZ.sum(0))
                if mode == "block":
                    P = Rb[:, None] * (1 - np.exp(-dZ))
                else:
                    P = np.zeros_like(dZ)
                    for w in range(len(WIN)):
                        sel = wi == w
                        cap = Rb[sel][:, None] * (1 - np.exp(-np.cumsum(dZ[sel], 0)))
                        P[sel] = np.diff(np.vstack([np.zeros(dZ.shape[1]), cap]), axis=0)
                cum = np.concatenate([[0.0], np.cumsum(P.sum(1))])
                out[a] -= cum[nb]
    zs = {k: float(np.median(np.concatenate(v))) for k, v in Zt.items()}
    return out, ndir, zs


def head_cand(c):
    """traj.py signal_traj (per-module b_xf, pooled m) for cand and polon; remaining reservoir at each EVAL."""
    out = {a: np.zeros(len(EVAL)) for a in ("polon", "cand", "polon_d8")}
    for key, s in fx["side_stats"]["raw"].items():
        md = names[key[0]].split(".")[-1]; b, m = bhead[md], mhead[md]
        tau = s["tau"].double().numpy(); ok = tau > 0; tau = tau[ok]
        cT = s["r"] / NT; sp_peak = s["s_p"] / eta_s; S = s["s_p"] * T / (2 * eta_s)
        th0 = cT / S * math.sqrt(NU * s["trace"] / (math.log(s["d"]) + GAM))
        R0 = np.where(tau >= 9 * th0, b * cT / (2 * m), 0.0)
        for a in out:
            y = np.abs(np.asarray(s["y"][a], dtype=np.float64)[:-1][ok]); y /= math.sqrt(NU_RUN * float((tau * y ** 2).sum()))
            dZ = c * 2 * BL * OMEGA * sp_peak * (etab * s_rel)[:, None] * (y * tau / cT)[None, :]
            Zc = np.vstack([np.zeros(len(tau)), np.cumsum(dZ, 0)])
            out[a] += (R0[None, :] * np.exp(-Zc[nb])).sum(1)
    return out


def gap_meas(path_ref, path_alt):
    ev = {}
    for p, k in ((path_ref, "ref"), (path_alt, "alt")):
        for ln in open(p):
            if '"event": "eval"' in ln:
                d = json.loads(ln); ev.setdefault(d["step"], {})[k] = d["eval_loss"]
    return {s: v["alt"] - v["ref"] for s, v in ev.items() if len(v) == 2}


m_seed1 = gap_meas(os.path.join(R, "polon_seed1", "ref.out"), os.path.join(R, "polon_seed1", "d8.out"))
res = {"bres": {k: {kk: list(vv) for kk, vv in v.items()} for k, v in bres.items()}, "cases": {}}
for cname, cc in traj["cases"].items():
    c = cc["c"]; rows = cc["rows"]
    H = head_cand(c)
    chk = H["polon_d8"][-1] - H["polon"][-1]
    print(f"\n[check {cname}] head d8-polon at T recomputed {chk:+.4e} vs traj.json {rows[-1]['sig_pooled']:+.4e}; "
          f"head cand-polon at T {H['cand'][-1] - H['polon'][-1]:+.4e}")
    for mode in ("block", "window"):
        for mrule in ("m56", "mhead"):
            B, ndir, zs = bulk(c, mode, mrule)
            tag = f"{cname}|{mode}|{mrule}"
            print(f"\n=== {tag}: bulk dirs A {ndir['A']} B {ndir['B']}; median total Z per dir "
                  + " ".join(f"{a}/{bd} {zs[(a, bd)]:.3g}" for a in ("polon", "polon_d8", "cand") for bd in "AB"))
            print("step | meas orig | meas seed1 | noise+head (traj) | bulk dL(d8-polon) | model gap new | "
                  "bulk L polon | cand-polon signal: head, bulk, sum")
            out = []
            for i, t in enumerate(EVAL):
                r = rows[i]; bd = B["polon_d8"][i] - B["polon"][i]; base = r["gap_pooled"]
                bc = B["cand"][i] - B["polon"][i]; hc = H["cand"][i] - H["polon"][i]
                out.append(dict(step=int(t), meas=r["meas"], meas_seed1=m_seed1.get(int(t)), base=base, bulk=bd,
                                gap=base + bd, bulk_polon=B["polon"][i], cand_head=hc, cand_bulk=bc))
                if t % 1000 == 0 or t in (250, 500, 6000, 7500, 8500):
                    mo = r["meas"] if r["meas"] is not None else float("nan")
                    print(f"{t:5d} {mo:+.2e} {m_seed1.get(int(t), float('nan')):+.2e} | {base:+.3e} | {bd:+.3e} | "
                          f"{base + bd:+.3e} | {B['polon'][i]:+.3e} | {hc:+.3e} {bc:+.3e} {hc + bc:+.3e}")
            res["cases"][tag] = out
json.dump(res, open(os.path.join(HERE, "bulk.json"), "w"), indent=1, default=float)
print("BULK_OK")

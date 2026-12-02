"""Fixed-spectrum (polon s4500) model of the delta-ablation eval-loss gap TRAJECTORY, gap(t) = L_d8(t) - L_polon(t).

Noise term, per cross-fit SLQ node (lambda, w) of results/m_spectrum/k64_{metric}_s{seed}.json (20 Lanczos steps):
  z = c * zfac * lambda (end-of-run relaxation exponent; c = 1 as run, c = 0.545 for lr 0.12 + Nesterov nu 0.0706, the
  slq_rescale.py factor), per-step relaxation k_t = z * eta_t / (2 sum_s eta_s), eta_t = 1 - t/9000 (spectrum M fixed,
  only the lr follows the schedule). Exact EMA-Nesterov recursion (nm.loss_mom_exact with h = 1, q = k_t, n = 1, x0 = 0):
  e(t) = 1/2 Cxx(t); L_noise(t) = sum_nodes D w e(t) / N_tok. At t = 9000 with no momentum this is slq_rescale.py's
  (c1/S^2)/(8 N_tok) D w z^2 phi(z) (checked below). Injection windows: the same recursion with noise switched on only
  for t < 6000 or only for t >= 6000 (linear, so the two add up to the total).
Signal term: v5_head_xf.py's saturating head reservoir, P_R(t) = sum_j R0_j (1 - exp(-Z_j,R(t))), Z accumulated only
  over 30-step blocks before t; the loss contribution is the remaining reservoir R0 exp(-Z(t)). Rows: per-module b_xf with
  m pooled / median (the +1.4e-3 rows of v5_head_xf.log). Rescale c multiplies Z (step size scales with the same c).
# SPLIT: n/a, re-evaluates cross-fit quadratures (Lanczos on GN A=[0,64), rule on B=[64,128)) and cross-fit head inputs already built on disjoint sets; selects nothing
usage: OMP_NUM_THREADS=1 python traj.py
"""
import glob, importlib.util, json, math, os, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..")
_spec = importlib.util.spec_from_file_location("nm", os.path.join(R, "nonmyopic", "nm.py"))
nm = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(nm)

T, BETA, M_STEPS, T_SPLIT = 9000, 0.9, 20, 6000
EVAL = np.arange(250, T + 1, 250)
CASES = {"as_run": 1.0, "lr0.12_nest": None}   # None -> slq_rescale factor
eta = 1 - np.arange(T) / T

# ---------- measured gap ----------
meas = {}
for ln in open(os.path.join(R, "delta_checks", "gap_traj.txt")):
    if ln.startswith("### run2"):
        break
    p = ln.split()
    if len(p) >= 5 and p[0].isdigit():
        meas[int(p[0])] = float(p[3])

# ---------- rules ----------
rules, meta = {}, None
for f in sorted(glob.glob(os.path.join(R, "m_spectrum", "k64_*.json"))):
    r = json.load(open(f))
    if r.get("k") != 64 or "probes" not in r:
        continue
    meta = meta or r
    for p in r["probes"]:
        e, U = np.linalg.eigh(np.array(p["TB"])[:M_STEPS, :M_STEPS])
        rules[(r["metric"], p["seed"])] = (np.clip(e, 0, None), U[0] ** 2)
lr_run = meta["lr_now"] / meta["eta_now"]
cS, cN = 0.12 / lr_run, (meta["nu"] / 0.0706) ** 0.5
CASES["lr0.12_nest"] = cS * cN
D, NTOK, ZF = meta["D"], meta["ntok_step"], meta["zfac"]
keys = sorted(rules)
lam = np.concatenate([rules[k][0] for k in keys]); wts = np.concatenate([rules[k][1] for k in keys])
owner = np.concatenate([[i] * len(rules[k][0]) for i, k in enumerate(keys)])


def noise_traj(c, on=lambda t: True, momentum=True):
    """L per rule (len(keys)) at each EVAL step; recursion vectorized over all nodes."""
    z = c * ZF * lam; S1 = eta.sum()
    Cxx = np.zeros_like(z); Cxm = np.zeros_like(z); Cmm = np.zeros_like(z)
    b = BETA if momentum else 0.0; b2 = b * b
    out = {}
    for t in range(T):
        q = z * eta[t] / (2 * S1); n = 1.0 if on(t) else 0.0
        a, bm, bx, c_ = 1 - q * (1 - b2), -q * b2, -q * (1 - b2), (1 - b)
        nCxx = a * a * Cxx + 2 * a * bm * Cxm + bm * bm * Cmm + bx * bx * n
        nCxm = a * c_ * Cxx + (a * b + bm * c_) * Cxm + bm * b * Cmm + bx * (1 - b) * n
        nCmm = c_ * c_ * Cxx + 2 * c_ * b * Cxm + b * b * Cmm + (1 - b) ** 2 * n
        Cxx, Cxm, Cmm = nCxx, nCxm, nCmm
        if (t + 1) in EVAL:
            per_node = D * wts * 0.5 * Cxx / NTOK
            out[t + 1] = np.bincount(owner, per_node, minlength=len(keys))
    return out


def paired(Lt, R):
    seeds = sorted(s for (m, s) in keys if m == R)
    iR = [keys.index((R, s)) for s in seeds]; iP = [keys.index(("polon", s)) for s in seeds]
    d = Lt[iR] - Lt[iP]
    return d.mean(), d.std(ddof=1) / math.sqrt(len(d))


t0 = time.time()
# check: continuum closed form at T for c = 1 (no momentum, and with)
chk = {}
for mom in (False, True):
    L = noise_traj(1.0, momentum=mom)[T]
    chk[mom] = paired(L, "polon_d8")[0]
cf = []
for k in keys:
    l, w = rules[k]; z = ZF * l
    cf.append(meta["c1_over_S2"] / (8 * NTOK) * float((D * w * nm.phi(z) * z ** 2).sum()))
cf = np.array(cf); cf_d = paired(cf, "polon_d8")[0]
print(f"[check] dL_noise(d8-polon) at T, c=1: closed form {cf_d:+.4e} | discrete SGD {chk[False]:+.4e} | "
      f"discrete EMA-Nesterov {chk[True]:+.4e}  ({time.time() - t0:.1f}s for 2 recursions over {len(lam)} nodes)")

# ---------- signal ----------
NT, BL, OMEGA, NU_RUN, NU = 32768, 30, 0.79, 0.0526, 0.0706
S_T = np.array([0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 4500, 6000, 7500, 8500, 9000])
S_LN = np.array([0, 0, .196, .280, .342, .390, .432, .451, .477, .580, .593, .604, .586, .586])
per = {}
for f in ("attn.json", "mlp.json"):
    per.update(json.load(open(os.path.join(R, "head_xf", f)))["per_side"])
mods = sorted({v["module"] for v in per.values()})


def pool(vs):
    m = np.concatenate([np.asarray(v["m_head"]) for v in vs]); t = np.concatenate([np.asarray(v["tau_head"]) for v in vs])
    e = np.concatenate([np.asarray(v["step_energy_head"]) for v in vs])
    return {"m_harm": float((e * m * t).sum() / (e * t).sum()), "m_med": float(np.median(m)),
            "b_xf": sum(v["s2_xf"] for v in vs) / sum(v["n_xf"] for v in vs)}


P = {md: pool([v for v in per.values() if v["module"] == md]) for md in mods}
fx = torch.load(os.path.join(R, "polon_spectra", "fx_s4500_polon.pt"), map_location="cpu", weights_only=False)
names = fx["names"]; step = 4500; eta_s = 1 - step / T
tb = np.arange(0, T, BL) + BL / 2; etab = 1 - tb / T
s_rel = np.exp(np.interp(tb, S_T, S_LN) - np.interp(step, S_T, S_LN))


def signal_traj(bm, c, metrics=("polon", "polon_d8", "I")):
    """Remaining head reservoir sum R0 exp(-Z(t)) per metric at each EVAL step (and t = 0)."""
    out = {R_: np.zeros(len(EVAL)) for R_ in metrics}; res = 0.0
    nb = np.array([np.searchsorted(tb, t) for t in EVAL])        # blocks with centre < t
    for key, s in fx["side_stats"]["raw"].items():
        b, m = bm(names[key[0]].split(".")[-1])
        tau = s["tau"].double().numpy(); ok = tau > 0; tau = tau[ok]
        cT = s["r"] / NT; sp_peak = s["s_p"] / eta_s; S = s["s_p"] * T / (2 * eta_s)
        th0 = cT / S * math.sqrt(NU * s["trace"] / (math.log(s["d"]) + 0.5772156649))
        R0 = np.where(tau >= 9 * th0, b * cT / (2 * m), 0.0); res += R0.sum()
        for R_ in metrics:
            y = np.abs(np.asarray(s["y"][R_], dtype=np.float64)[:-1][ok]); y /= math.sqrt(NU_RUN * float((tau * y ** 2).sum()))
            dZ = c * 2 * BL * OMEGA * sp_peak * (etab * s_rel)[:, None] * (y * tau / cT)[None, :]   # (blocks, dirs)
            Zc = np.vstack([np.zeros(len(tau)), np.cumsum(dZ, 0)])
            out[R_] += (R0[None, :] * np.exp(-Zc[nb])).sum(1)
    return out, res


SIG_ROWS = {"permod_b_m_pooled": lambda md: (P[md]["b_xf"], P[md]["m_harm"]),
            "permod_b_m_median": lambda md: (P[md]["b_xf"], P[md]["m_med"])}

res = {"meas": meas, "cases": {}}
for cname, c in CASES.items():
    t1 = time.time()
    Lt = noise_traj(c)
    Lpre = noise_traj(c, on=lambda t: t < T_SPLIT)[T]; Lpost = noise_traj(c, on=lambda t: t >= T_SPLIT)[T]
    sig = {rn: signal_traj(f, c)[0] for rn, f in SIG_ROWS.items()}
    print(f"\n=== case {cname}: z factor c = {c:.4f}  ({time.time() - t1:.1f}s) ===")
    print("columns: step | measured gap (d8 - polon eval) | model noise dL(d8 - polon) +- SE over 5 paired seeds | "
          "signal dL(d8 - polon) [m pooled / m median] | predicted gap = noise + signal [pooled / median] | "
          "identity: noise dL(I - polon), signal dL(I - polon) pooled, total")
    rows = []
    for i, t in enumerate(EVAL):
        nd, ns = paired(Lt[t], "polon_d8"); ni, _ = paired(Lt[t], "I")
        sp = sig["permod_b_m_pooled"]; sm = sig["permod_b_m_median"]
        s_p = sp["polon_d8"][i] - sp["polon"][i]; s_m = sm["polon_d8"][i] - sm["polon"][i]
        s_I = sp["I"][i] - sp["polon"][i]
        rows.append(dict(step=int(t), meas=meas.get(int(t)), noise=nd, noise_se=ns, sig_pooled=s_p, sig_median=s_m,
                         gap_pooled=nd + s_p, gap_median=nd + s_m, noise_I=ni, sig_I=s_I, gap_I=ni + s_I))
        print(f"{t:5d} {meas.get(int(t), float('nan')):+.2e} | {nd:+.3e} +- {ns:.1e} | {s_p:+.3e} / {s_m:+.3e} | "
              f"{nd + s_p:+.3e} / {nd + s_m:+.3e} | I: {ni:+.3e} {s_I:+.3e} {ni + s_I:+.3e}")
    cross = [r["step"] for r in rows if r["gap_pooled"] > 0]
    print(f"first eval step with predicted gap > 0 (pooled): {cross[0] if cross else 'none'}; "
          f"(median): {[r['step'] for r in rows if r['gap_median'] > 0][:1] or 'none'}")
    sp_ = {}
    for R_ in ("polon_d8", "I"):
        a, ase = paired(Lpre, R_); b_, bse = paired(Lpost, R_)
        sp_[R_] = dict(pre=a, pre_se=ase, post=b_, post_se=bse)
        print(f"final dL_noise({R_} - polon) split by injection window: injected t<{T_SPLIT}: {a:+.3e} +- {ase:.1e}, "
              f"t>={T_SPLIT}: {b_:+.3e} +- {bse:.1e}, sum {a + b_:+.3e} (total {paired(Lt[T], R_)[0]:+.3e})")
    for R_ in ("polon", "polon_d8", "I"):
        idx = [i for i, k in enumerate(keys) if k[0] == R_]
        print(f"  {R_:8s} L_noise(T) {Lt[T][idx].mean():.4e}: injected t<{T_SPLIT} {Lpre[idx].mean():.4e}, "
              f"t>={T_SPLIT} {Lpost[idx].mean():.4e}")
    res["cases"][cname] = dict(c=c, rows=rows, split=sp_)
json.dump(res, open(os.path.join(HERE, "traj.json"), "w"), indent=1, default=float)
print("TRAJ_OK")

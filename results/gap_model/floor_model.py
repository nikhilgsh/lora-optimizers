"""Part A of docs/notes/gap_model.md: the finite-time fluctuation energy F(t) of each arm under the Nesterov recursion,
per mode of eps P^1/2 H P^1/2, integrated from step 0 over the linear schedule eta(t) = 1 - t/9000.

Per mode (y its coordinate in a fixed preconditioned basis, lambda_t = z_t / eta_t its curvature, eps_t = eta_t):
    g = lambda y + xi,  Var xi = c lambda
    m' = beta m + (1 - beta) g,   y' = y - eps (beta m' + (1 - beta) g)                  (cw_nesterov, beta = 0.9)
    state s = (y, m):  A = [[1 - eps (1-beta^2) lambda, -eps beta^2], [(1-beta) lambda, beta]],  b = (-eps (1-beta^2), 1-beta)
    Sigma' = A Sigma A^T + c lambda b b^T,   energy E = 1/2 lambda_t Sigma_yy,   F(t) = sum over modes of E.
At constant z this reaches (c/4) z f(z), f of optimal_metric.md (8) (checked below against near_edge.f_closed).

Spectrum per state: the measured top values plus a bulk family (spectrum.py) constrained by the trace; lambda of every
rank (top modes and bulk bins) is interpolated linearly in t between states and held constant outside them.

Pipelines (how c and the trace are set):
  eos         c and tr(G P_eff) of the mean map where measured (results/eos_probe); elsewhere trace = kappa * sum(top 20),
              kappa = pooled measured trace / sum(top 20) of the same unit; c = mean measured c of the arm.
  floor_test  c = 5.32e-5 and tr(H P) at step 2000 from results/floor_test/noise_floor (the linear "mom" map on training
              gradients); the eos trace path rescaled to that value at 2000.
Outputs: results/gap_model/floor_model.json (+ table on stdout).
usage: python results/gap_model/floor_model.py
"""
import json
import os
import sys

import numpy as np

O = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, O)                                   # bootstrap: results dirs are not packages
sys.path.insert(0, os.path.join(O, "..", "optimal_metric"))
from spectrum import FAMILIES, bulk, rank_grid  # noqa: E402
from inputs import D_DOCS, SQ  # noqa: E402

BETA = 0.9
T_END = 9000
K = 20
WINDOW = 40
B_GAP, A_GAP = 5.66e-3, -0.98e-3                        # results/t_vs_gn/m0_fit.py, l1 - cand, steps 4000-9000
EVAL_STEPS = np.arange(4000, 9001, 250)
NU = 0.07063157894736836                                  # Nesterov noise factor sum_k a_k^2 at beta = 0.9


def measured_injection():
    """Realized per-step noise curvature 1/2 E[xi^T H xi] = T3 / 40 of the 40-step three-term splits, per arm and
    window start (results/step_decomp at 250, results/decay_split at 4500 and later; gap_model.load_unit/terms)."""
    from gap_model import UNITS, load_unit, terms
    out = {"cand": {}, "l1": {}}
    for (arm, s), paths in UNITS.items():
        r = load_unit(paths)
        if r is not None:
            out[arm][s] = terms(r)["T3"] / 40
    return out


INJ = None


def mode_noise(arm):
    """results/gap_model/modenoise/<run>_s<step>.pt -> {step: c_top (20,), c_mid, c_rand} (per optimizer step)."""
    run = {"cand": "lin_cand_lr0.12", "l1": "lin_cand_l1_lr0.12"}[arm]
    out = {}
    for st in (2000, 4500):
        f = os.path.join(O, "modenoise", f"{run}_s{st}.pt")
        if not os.path.exists(f):
            continue
        import torch
        r = torch.load(f, weights_only=False)
        # document-count correction (inputs.D_DOCS): theta x sqrt(D); n x sqrt(D) / D (P^1/2 g x D^1/4, Cov / (16 D))
        th, n = np.array(r["theta"]) * SQ, np.array(r["n_ritz"]) * SQ / D_DOCS
        r = dict(r, lam_rand=[x * SQ for x in r["lam_rand"]], n_rand=[x * SQ / D_DOCS for x in r["n_rand"]])
        ok = (th > 0) & (n > 0)
        x = np.concatenate([np.log(th[ok]), [np.log(np.mean(r["lam_rand"]))]])
        y = np.concatenate([np.log(n[ok]), [np.log(np.mean(r["n_rand"]))]])
        gam, la = np.polyfit(x, y, 1)                      # n = A theta^gamma through the Ritz pairs and the random mean
        out[st] = dict(c_top=n[:K] / th[:K], c_mid=float(np.median(n[K:] / th[K:])),
                       c_rand=float(np.mean(r["n_rand"]) / np.mean(r["lam_rand"])), A=float(np.exp(la)), gamma=float(gam))
    return out if len(out) == 2 else {}


def eta(t):
    return 1.0 - np.asarray(t, float) / T_END


def load_states(inp, arm):
    """[(step, eta, z_top20, trace or None, c or None)] with top-4 states extended by the nearest top-20 state's profile."""
    st = inp[arm]
    steps = sorted(int(s) for s in st)
    full = [s for s in steps if len(st[str(s)]["z_top"]) >= K]
    out, notes = [], {}
    for s in steps:
        r = st[str(s)]
        z = np.array(r["z_top"], float)
        if len(z) < K:
            ref = min(full, key=lambda f: abs(f - s))
            zr = np.array(st[str(ref)]["z_top"][:K], float)
            prof = zr / zr[len(z) - 1]                      # profile normalised at the last measured rank
            z = np.concatenate([z, z[-1] * prof[len(z):]])
            notes[s] = f"top {len(r['z_top'])} measured; ranks {len(r['z_top']) + 1}-{K} from step {ref}'s profile"
        out.append(dict(step=s, eta=float(np.mean(r["eta_reads"])), z=z[:K], trace=r.get("trace"), c=r.get("c"),
                        sum_unit=r.get("trace_unit_sum_top")))
    return out, notes


def kappa_pooled(inp):
    rs = [r["trace"] / r["trace_unit_sum_top"] for arm in ("cand", "l1") for r in inp[arm].values() if "trace" in r]
    return float(np.mean(rs)), rs


def spectra(states, family, kappa, trace_override=None):
    """Per state: (eta, z vector over [top 20, bulk bins]) and the trace used."""
    lo, hi, cnt = rank_grid(K)
    counts = np.concatenate([np.ones(K), cnt])
    Z, used = [], []
    for s in states:
        T = s["trace"] if s["trace"] is not None else kappa * s["z"].sum()
        if trace_override is not None:
            T = T * trace_override
        zb, info = bulk(s["z"], T, family)
        Z.append(np.concatenate([s["z"], zb]))
        used.append(dict(step=s["step"], trace=T, measured=s["trace"] is not None, **{k: v for k, v in info.items()
                                                                                     if k in ("alpha", "N", "note")}))
    return np.array([s["step"] for s in states]), np.array([s["eta"] for s in states]), np.array(Z), counts, used


Z_C = 2 * (1 + BETA) / ((1 - BETA) * (1 + 2 * BETA))   # momentum edge, 13.57 at beta = 0.9
RHO = 0.95                                               # clip z at RHO * Z_C (assumed; see --rho)


def lam_path(steps_s, eta_s, Z, rho=None):
    """lambda(t) per mode, t = 0..T_END-1, linear in t between states, constant outside; z = eta lambda clipped at
    rho * Z_C (the linear recursion diverges above the edge; the normalized polar step keeps the oscillation bounded)."""
    rho = RHO if rho is None else rho
    L = Z / eta_s[:, None]
    t = np.arange(T_END)
    out = np.empty((T_END, Z.shape[1]))
    for j in range(Z.shape[1]):
        out[:, j] = np.interp(t, steps_s, L[:, j])
    cap = rho * Z_C / eta(t)
    return np.minimum(out, cap[:, None])


def run_recursion(lam_t, c_t, keep_every=50, window_at=(2000,)):
    """F(t) = sum_modes counts * 1/2 lambda Var y, and the window excess L(w_last) - L(w_bar) at the listed steps."""
    n = lam_t.shape[1]
    Syy, Sym, Smm = np.zeros(n), np.zeros(n), np.zeros(n)
    F, Fmode, win = {}, {}, {}
    b2 = BETA * BETA
    for t in range(T_END):
        lam, e, c = lam_t[t], eta(t), c_t[t]
        if t % keep_every == 0 or t in window_at:
            F[t] = 0.5 * lam * Syy
            if t in window_at:
                win[t] = window_excess(Syy, Sym, Smm, lam, e, c)
                Fmode[t] = 0.5 * lam * Syy
        a11, a12, a21, a22 = 1 - e * (1 - b2) * lam, -e * b2, (1 - BETA) * lam, BETA
        b1, bb2 = -e * (1 - b2), 1 - BETA
        q = c * lam
        nyy = a11 * a11 * Syy + 2 * a11 * a12 * Sym + a12 * a12 * Smm + q * b1 * b1
        nym = a11 * a21 * Syy + (a11 * a22 + a12 * a21) * Sym + a12 * a22 * Smm + q * b1 * bb2
        nmm = a21 * a21 * Syy + 2 * a21 * a22 * Sym + a22 * a22 * Smm + q * bb2 * bb2
        Syy, Sym, Smm = nyy, nym, nmm
    return F, Fmode, win


def window_excess(Syy, Sym, Smm, lam, e, c, W=WINDOW):
    """Per mode 1/2 lambda Var(y_W - mean(y_1..y_W)) for W steps from the state (Syy, Sym, Smm), A frozen."""
    n = len(lam)
    b2 = BETA * BETA
    A = np.zeros((n, 3, 3))
    A[:, 0, 0], A[:, 0, 1] = 1 - e * (1 - b2) * lam, -e * b2
    A[:, 1, 0], A[:, 1, 1] = (1 - BETA) * lam, BETA
    A[:, 2, :] = A[:, 0, :]
    A[:, 2, 2] = 1.0                                     # acc' = acc + y'
    bv = np.zeros((n, 3))
    bv[:, 0], bv[:, 1], bv[:, 2] = -e * (1 - b2), 1 - BETA, -e * (1 - b2)
    S = np.zeros((n, 3, 3))
    S[:, 0, 0], S[:, 0, 1], S[:, 1, 0], S[:, 1, 1] = Syy, Sym, Sym, Smm
    q = (c * lam)[:, None, None]
    for _ in range(W):
        S = np.einsum("nij,njk,nlk->nil", A, S, A) + q * np.einsum("ni,nj->nij", bv, bv)
    var_d = S[:, 0, 0] - 2 * S[:, 0, 2] / W + S[:, 2, 2] / W ** 2
    return 0.5 * lam * var_d


def self_check():
    """Constant z: the recursion's energy reaches (c/4) z f(z) (optimal_metric.md (8))."""
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        from near_edge import f_closed
    z = np.array([0.1, 1.0, 5.0, 10.7, 12.0])
    lam = z.copy()                                        # eps = 1
    Syy = Sym = Smm = np.zeros_like(z)
    for _ in range(20000):
        a11, a12, a21, a22 = 1 - (1 - BETA ** 2) * lam, -BETA ** 2, (1 - BETA) * lam, BETA
        b1, bb2 = -(1 - BETA ** 2), 1 - BETA
        q = lam
        Syy, Sym, Smm = (a11 * a11 * Syy + 2 * a11 * a12 * Sym + a12 * a12 * Smm + q * b1 * b1,
                         a11 * a21 * Syy + (a11 * a22 + a12 * a21) * Sym + a12 * a22 * Smm + q * b1 * bb2,
                         a21 * a21 * Syy + 2 * a21 * a22 * Sym + a22 * a22 * Smm + q * bb2 * bb2)
    got = 0.5 * lam * Syy / (z / 4)
    ok = np.allclose(got, f_closed(z), rtol=1e-6)
    return ok, got.tolist()


def fit_ab(t, d):
    X = np.stack([np.ones_like(t, dtype=float), eta(t)], 1)
    (a, b), *_ = np.linalg.lstsq(X, d, rcond=None)
    return float(a), float(b)


def main():
    global RHO
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho", type=float, default=RHO)
    RHO = ap.parse_args().rho
    suffix = "" if RHO == 0.95 else f"_rho{RHO:g}"
    ok, got = self_check()
    print(f"self-check: stationary energy / ((c/4) z) = {np.round(got, 4)} matches f(z): {ok}")
    assert ok
    global INJ
    INJ = measured_injection()
    print("measured injection T3/40 per step:", {a: {k: f"{v:.2e}" for k, v in d.items()} for a, d in INJ.items()})
    inp = json.load(open(os.path.join(O, "inputs.json")))
    kappa, ks = kappa_pooled(inp)
    print(f"kappa = trace / sum(top 20), pooled over {len(ks)} traced units: {kappa:.2f} (range {min(ks):.2f}-{max(ks):.2f})")
    res = {"kappa": kappa, "kappa_units": ks, "arms": {}}
    for arm in ("cand", "l1"):
        states, notes = load_states(inp, arm)
        c_eos = float(np.mean([s["c"] for s in states if s["c"] is not None]))
        ft = inp[f"{arm}_floor_test_2000"]
        res["arms"][arm] = {"notes": {str(k): v for k, v in notes.items()}, "c_eos": c_eos, "pipelines": {}}
        MN = mode_noise(arm)
        pipes = ("eos", "floor_test", "calib_u", "calib_top") + (("mn_rand", "mn_mid") if MN else ())   # mn_fit dropped: one power law n(theta) misses the random-vector mean ~100x
        for pipe in pipes:
            for fam in FAMILIES:
                ov = None
                if pipe == "floor_test":
                    s2000 = next(s for s in states if s["step"] == 2000)
                    T2000 = s2000["trace"] if s2000["trace"] is not None else kappa * s2000["z"].sum()
                    ov = ft["trace"] / T2000
                steps_s, eta_s, Z, counts, used = spectra(states, fam, kappa, ov)
                lam_t = lam_path(steps_s, eta_s, Z)
                c = c_eos if pipe == "eos" else ft["c"]
                c_t = np.full(T_END, c)
                inj = {}
                for s_m, I in INJ[arm].items():          # model per-step injection 1/2 nu c sum z^2 at measured states
                    zt = eta(s_m) * lam_t[s_m]
                    inj[s_m] = dict(meas=I, z2_top=float((zt[:K] ** 2).sum()), z2_bulk=float((zt[K:] ** 2 * counts[K:]).sum()))
                    inj[s_m]["model_eos"] = 0.5 * NU * c_eos * (inj[s_m]["z2_top"] + inj[s_m]["z2_bulk"])
                    inj[s_m]["model_floor_test"] = 0.5 * NU * ft["c"] * (inj[s_m]["z2_top"] + inj[s_m]["z2_bulk"])
                if pipe.startswith("calib"):
                    ms = sorted(inj)
                    if pipe == "calib_u":
                        cs = [inj[m]["meas"] / (0.5 * NU * (inj[m]["z2_top"] + inj[m]["z2_bulk"])) for m in ms]
                        c = np.exp(np.interp(np.arange(T_END), ms, np.log(cs)))
                        c_t = np.repeat(c[:, None], len(counts), 1)
                    else:
                        ct = [max(0.0, inj[m]["meas"] / (0.5 * NU) - c_eos * inj[m]["z2_bulk"]) / inj[m]["z2_top"] for m in ms]
                        cs = ct
                        ctop = np.interp(np.arange(T_END), ms, ct)
                        c_t = np.full((T_END, len(counts)), c_eos)
                        c_t[:, :K] = ctop[:, None]
                    for m, cv in zip(ms, cs):
                        inj[m]["c_calib"] = cv
                if pipe.startswith("mn_"):
                    # per-mode c = n / theta measured at 2000 and 4500: top 20 by rank, bulk from random vectors (mn_rand)
                    # or from the unconverged Ritz pairs 21-40 (mn_mid); linear in t between, constant outside
                    ms = sorted(MN)
                    ctop = np.stack([MN[m]["c_top"] for m in ms])                  # (states, 20)
                    tt_ = np.arange(T_END)
                    c_t = np.empty((T_END, len(counts)))
                    for k in range(K):
                        c_t[:, k] = np.interp(tt_, ms, ctop[:, k])
                    if pipe == "mn_fit":                          # bulk c(z) = A z^(gamma - 1), the fitted n(theta)
                        Aa = np.interp(tt_, ms, [MN[m]["A"] for m in ms])
                        gg = np.interp(tt_, ms, [MN[m]["gamma"] for m in ms])
                        zb = np.maximum(eta(tt_)[:, None] * lam_t[:, K:], 1e-12)
                        c_t[:, K:] = Aa[:, None] * zb ** (gg[:, None] - 1)
                    else:
                        cb = np.array([MN[m]["c_rand" if pipe == "mn_rand" else "c_mid"] for m in ms])
                        c_t[:, K:] = np.interp(tt_, ms, cb)[:, None]
                F, Fmode, win = run_recursion(lam_t, c_t)
                tt = np.array(sorted(F))
                Ft = np.array([(F[t] * counts).sum() for t in tt])
                # stationary floor of the same spectrum at the same t, for reference
                Fst = np.array([(np.broadcast_to(c_t[t], counts.shape) / 4 * eta(t) * lam_t[t] * counts).sum()
                                for t in tt])
                top = Fmode[2000][:K].sum()
                key = f"{pipe}/{fam}"
                res["arms"][arm]["pipelines"][key] = dict(
                    c=float(np.mean(c_t[2000])), injection={str(k): v for k, v in inj.items()}, t=tt.tolist(), F=Ft.tolist(), F_stationary=Fst.tolist(), spectra=used,
                    F2000=float(Ft[tt == 2000][0]), F2000_top20=float(top),
                    F2000_stationary=float(Fst[tt == 2000][0]),
                    window_excess_2000=float((win[2000] * counts).sum()),
                    window_excess_2000_top20=float(win[2000][:K].sum()))
    # differences l1 - cand
    res["delta"] = {}
    for key in res["arms"]["cand"]["pipelines"]:
        A, B = res["arms"]["l1"]["pipelines"][key], res["arms"]["cand"]["pipelines"][key]
        t = np.array(A["t"])
        d = np.array(A["F"]) - np.array(B["F"])
        sel = np.isin(t, EVAL_STEPS)
        a, b = fit_ab(t[sel], d[sel])
        res["delta"][key] = dict(t=t.tolist(), dF=d.tolist(), a=a, b=b, dF2000=float(d[t == 2000][0]),
                                 dwin2000=A["window_excess_2000"] - B["window_excess_2000"])
    res["rho"] = RHO
    json.dump(res, open(os.path.join(O, f"floor_model{suffix}.json"), "w"), indent=1)

    print("\nTable A1. F(2000) per arm, pipeline and bulk family (nats). F = finite-time energy of the recursion; "
          "F_st = stationary (c/4) tr; top20 = share of F in the measured top 20; win = model L(w_last) - L(w_bar) over "
          "40 steps from 2000 (measured: cand 3.36e-3, l1 4.57e-3)")
    print(f"{'pipeline/family':22s} {'arm':4s} {'F':>9s} {'F_st':>9s} {'top20':>9s} {'win':>9s}  bulk at 2000")
    for key in res["arms"]["cand"]["pipelines"]:
        for arm in ("cand", "l1"):
            p = res["arms"][arm]["pipelines"][key]
            sp = next(u for u in p["spectra"] if u["step"] == 2000)
            print(f"{key:22s} {arm:4s} {p['F2000']:9.3e} {p['F2000_stationary']:9.3e} {p['F2000_top20']:9.3e} "
                  f"{p['window_excess_2000']:9.3e}  trace {sp['trace']:7.0f} alpha {sp.get('alpha', float('nan')):.3f} "
                  f"N {sp.get('N', float('nan')):.3g}")
    print("\nTable A2. Delta F = F(l1) - F(cand): fitted a_F + b_F eta over eval steps 4000-9000 (x1e-3), against the "
          f"measured gap fit a = {A_GAP * 1e3:+.2f}, b = {B_GAP * 1e3:+.2f}; dF2000 and the window-excess difference "
          "at 2000 (measured +1.21e-3)")
    for key, d in res["delta"].items():
        print(f"{key:22s} a_F {d['a'] * 1e3:+7.3f}  b_F {d['b'] * 1e3:+7.3f}  dF2000 {d['dF2000'] * 1e3:+7.3f}  "
              f"dwin2000 {d['dwin2000'] * 1e3:+7.3f}")
    print("\nTable A0. Per-step noise injection 1/2 E[xi^T H xi] (x1e-5): measured = T3/40 of the 40-step split; model = "
          "1/2 nu c sum z^2 over top 20 + bulk with c_eos and with c_floor_test; c_u = uniform c reproducing the "
          "measured value; c_top = top-20 c with the bulk at c_eos (0 = the bulk alone exceeds the measurement)")
    for fam in FAMILIES:
        for arm in ("cand", "l1"):
            pu = res["arms"][arm]["pipelines"][f"calib_u/{fam}"]["injection"]
            pt = res["arms"][arm]["pipelines"][f"calib_top/{fam}"]["injection"]
            for s_m, v in pu.items():
                print(f"  {fam:8s} {arm:4s} step {s_m:>5}: meas {v['meas'] * 1e5:7.2f} | model eos {v['model_eos'] * 1e5:8.2f}"
                      f" floor_test {v['model_floor_test'] * 1e5:8.2f} | top20 share of sum z^2 "
                      f"{v['z2_top'] / (v['z2_top'] + v['z2_bulk']):.2f} | c_u {v['c_calib']:.2e} c_top "
                      f"{pt[s_m]['c_calib']:.2e}")
    print("FLOOR_MODEL_OK")


if __name__ == "__main__":
    main()

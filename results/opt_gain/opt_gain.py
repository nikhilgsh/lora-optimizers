"""Provisional per-column-mode gain profile and Corollary 12 shortfall (docs/notes/polar_step_flow.md 5b, 5f),
step-400 state, the 10 sides of results/t_vs_gn, from data already on disk (no new runs).

Per side (factor X with rows k = 1..r, columns = d-side coordinates):
  Fisher F_d = N_TOK * r * mean fbar (fbar = mean ZᵀZ, Z = g/sqrt(r); the gradient shares are in units of g) (CF_share0..3, sampled targets at w̄, row-summed d x d) = Σ_j h_j q_j q_jᵀ.
  H_r is not saved, so work per COLUMN mode j with the row sum (S2: the row gain α_k is replaced by one scalar α_X).
  From the w̄ gradient shares (J_bar_share1..4, B16 batches): Ḡ1 = mean of shares {1,2}, Ḡ2 = mean of {3,4};
    g2_j  = Σ_k (Ḡ1 q_j)_k (Ḡ2 q_j)_k     split-half signal (PLACEHOLDER: w̄ averages 40 iterates, so it carries
                                          residual restoring force; fast-mode g is moving-valley, not consumable)
    n_j   = q_jᵀ Cd_raw q_j               per-B16-batch gradient noise along q_j, row-summed (= c h_j under A6)
    A6 ratio n_j / h_j; SNR_j = g2_j / n_j.
  Gains: y_j = q_jᵀ Y q_j (Rayleigh quotient) for Y in {phi, cand, I, qinv} (results/t_vs_gn/jfun.metric).
  Gain profile: OLS slope of log(y_j h_j) on log h_j (modes with h_j > 1e-8 h_max; T^-1 gives 0), and over the
    log-spaced h bins of snr_modes.bins_of (bin geometric means).
Model-level loss (Proposition 7 per column mode, absolute loss units, measured noise):
  L_j(e) = ω_j (-g2_j/(2 h_j) + e y_j n_j / 4),  ω_j = 1 - exp(-2 e y_j h_j t_h)
  e_X = lr * α_X / ‖f_X‖_F,  α_X = tr(A C_r)/tr(C_r), A = (τ C_r)^-1/2, τ = ν tr(Y C_d),
  ‖f_X‖_F² = r tr(Y² C_d) / (ν tr(Y C_d))  (noise-dominated polar-step norm; e_X y_j is invariant to Y -> aY).
  L*(rule) = min_lr Σ_X Σ_j L_j(e_X(lr)); also per-factor min_e (lstar.py's object, per column).
  Reference (Proposition 11): Σ_j min_x of (n_j/(8 h_j t_h))(1-e^-x)(x - a_j), a_j = 4 SNR_j t_h, x* root of
    e^x + x = 1 + a_j (x* = 0 for a_j <= 0); per-mode a_j and bin-pooled a_j (SNR of the bin). ΔL = L* - reference.
  Settings: t_h in {600, 9000}; B16 (as measured) and B128 (n_j / 8).
  SNR<=0 share: part of [L_rule(lr*) - reference] carried by modes with g2_j <= 0 (their reference term is 0).
  Effective exponent of the optimum: slope of log x*(a_bin) on log h_bin over bins with pooled SNR > 0
    (μ* h ∝ x*; T^-1 gives 0).
usage: python opt_gain.py <out json>"""
import json
import math
import os
import re
import sys

import torch

TVG = "/mnt/home/nghosh/lora/results/t_vs_gn"
sys.path.insert(0, TVG)  # sibling results dir, not a package: its estimators and readers
from jfun import NU, ORDER, dev, metric, moments  # noqa: E402
from jfun_bar import load  # noqa: E402
from snr_modes import N_TOK, bins_of, tfish  # noqa: E402

from lora_playground.checkpoint import read_checkpoint  # noqa: E402

C = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn"
JBAR = [f"{C}/J_bar_share{i}" for i in (1, 2, 3, 4)]
CF = [f"{C}/CF_share{i}" for i in (0, 1, 2, 3)]
CKPT = f"{C}/ckpt_step400"
KINDS = ("phi", "cand", "I", "qinv")
THS = (600, 9000)
BATCH = {"B16": 1.0, "B128": 8.0}
C_APPROX = 1.3 / 23401


def ols(x, y):
    X = torch.stack([x, torch.ones_like(x)], 1)
    return torch.linalg.lstsq(X, y[:, None]).solution[0, 0].item()


def xstar(a):
    """Root of e^x + x = 1 + a (a > 0), Newton from log1p(a); 0 for a <= 0."""
    a = a.clamp_min(0)
    x = torch.log1p(a)
    for _ in range(60):
        x = x - (x.exp() + x - 1 - a) / (x.exp() + 1)
    return x.clamp_min(0)


def L_modes(e, s, th, nscale):
    om = -torch.expm1(-2 * e * s["y"] * s["h"] * th)
    return om * (-s["g2"] / (2 * s["h"]) + e * s["y"] * s["n"] / nscale / 4)


def golden(f, lo, hi, it=60):
    for _ in range(it):
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if f(m1) < f(m2):
            hi = m2
        else:
            lo = m1
    return 0.5 * (lo + hi)


def minimise(f, e0):
    grid = [e0 * 10 ** (x / 10) for x in range(-80, 81)]
    vals = [f(e) for e in grid]
    i = min(range(len(vals)), key=vals.__getitem__)
    le = golden(lambda z: f(math.exp(z)), math.log(grid[max(i - 1, 0)]), math.log(grid[min(i + 1, len(grid) - 1)]))
    return math.exp(le), i in (0, len(grid) - 1)


def side_data(stem, ps_all):
    P, (name, side, r) = load(JBAR, stem)
    d = P[0]["sG"].shape[1]
    G1, G2 = moments(P[:2], r)[0], moments(P[2:], r)[0]
    G, Cr, Cd, n = moments(P, r)
    Cd_raw = Cd * Cr.trace()
    F = tfish(CF, stem, "fbar") * N_TOK * r                          # fbar is mean ZᵀZ with Z = g/sqrt(r); G = g
    h, Q = torch.linalg.eigh(0.5 * (F + F.T))
    keep = h > h.max() * 1e-8
    h, Q = h[keep], Q[:, keep]
    nj = torch.einsum("dj,de,ej->j", Q, Cd_raw, Q)
    g2 = ((G1 @ Q) * (G2 @ Q)).sum(0)
    L = int(re.search(r"layers\.(\d+)", name).group(1)); st = ps_all[7 * L + ORDER.index(name.split(".")[-1])]
    ce = torch.linalg.eigvalsh(0.5 * (Cr + Cr.T)).clamp_min(0)
    rules = {}
    for kind in KINDS:
        Y = metric(st, side, kind, d)
        y = (Q * (Y @ Q)).sum(0)
        YC = Y @ Cd
        tau = NU * YC.trace()
        alpha = (ce.sqrt().sum() / (tau.sqrt() * ce.sum())).item()          # tr((τC_r)^-1/2 C_r) / tr C_r
        fnorm = math.sqrt(r * (YC @ Y).trace().item() / tau.item())          # r tr(Y²C_d)/(ν tr(YC_d))
        rules[kind] = {"y": y, "alpha_over_f": alpha / fnorm}
        del Y, YC
    return {"name": name, "side": side, "d": d, "r": r, "h": h, "n": nj, "g2": g2, "rules": rules}


def profile(S):
    h, out = S["h"], {}
    lh = h.log()
    B = bins_of(h.cpu())
    out["bins_h"] = [h[b.to(h.device)].log().mean().exp().item() for b in B]
    out["bins_n"] = [len(b) for b in B]
    ratio = S["n"] / h
    out["A6_ratio_median"] = ratio.median().item()
    out["A6_ratio_over_c"] = ratio.median().item() / C_APPROX
    out["A6_ratio_bins"] = [(S["n"][b.to(h.device)].sum() / h[b.to(h.device)].sum()).item() for b in B]
    out["A6_slope_log_n_vs_log_h"] = ols(lh, S["n"].clamp_min(1e-300).log())
    snr_b = [(S["g2"][b.to(h.device)].sum() / S["n"][b.to(h.device)].sum()).item() for b in B]
    out["bins_snr"] = snr_b
    out["frac_modes_g2_le0"] = (S["g2"] <= 0).double().mean().item()
    out["rules"] = {}
    for kind, R in S["rules"].items():
        yh = R["y"] * h
        yb = [yh[b.to(h.device)].log().mean().item() for b in B]
        out["rules"][kind] = {"slope_modes": ols(lh, yh.log()),
                              "slope_bins": ols(torch.tensor(out["bins_h"], dtype=torch.float64).log(), torch.tensor(yb, dtype=torch.float64)),
                              "bins_log_yh_rel": [v - yb[0] for v in yb]}
    return out, B, snr_b


def reference(S, B, snr_b, th, nscale):
    """Σ_j ℓ_j(x*(a_j)) in loss units: per-mode a_j, and bin-pooled a."""
    a = 4 * S["g2"] / (S["n"] / nscale) * th
    pre = S["n"] / nscale / (8 * S["h"] * th)
    x = xstar(a)
    per_mode = (pre * (-torch.expm1(-x)) * (x - a)).sum().item()
    ab = torch.empty_like(a)
    for b, s in zip(B, snr_b):
        ab[b.to(a.device)] = 4 * s * nscale * th
    xb = xstar(ab)
    pooled = (pre * (-torch.expm1(-xb)) * (x * 0 + xb - a)).sum().item()   # loss uses the measured per-mode a
    hb = torch.tensor([S["h"][b.to(a.device)].log().mean().item() for b in B], dtype=torch.float64)
    xbin = torch.tensor([xstar(torch.tensor(4 * s * nscale * th, dtype=torch.float64)).item() for s in snr_b], dtype=torch.float64)
    pos = xbin > 0
    expo = ols(hb[pos], xbin[pos].log()) if pos.sum() >= 3 else float("nan")
    return per_mode, pooled, expo


def main():
    outp = sys.argv[1]
    ps_all = read_checkpoint(CKPT)["payload"]["pair_state"]
    stems = sorted(s[:-3] for s in os.listdir(JBAR[0]) if s.startswith("L"))
    stems.sort(key=lambda t: ("down_proj" in t or "up_proj" in t, t))
    sides, res = [], {"sides": [], "model": {}}
    for stem in stems:
        S = side_data(stem, ps_all)
        prof, B, snr_b = profile(S)
        S["B"], S["snr_b"] = B, snr_b
        row = {"stem": stem, "name": S["name"], "side": S["side"], "d": S["d"], "n_modes": len(S["h"]), **prof, "settings": {}}
        for bn, ns in BATCH.items():
            for th in THS:
                key = f"{bn}_t{th}"
                ref_m, ref_p, expo = reference(S, B, snr_b, th, ns)
                cell = {"ref_per_mode": ref_m, "ref_pooled": ref_p, "opt_exponent_slope": expo, "rules": {}}
                for kind, R in S["rules"].items():
                    s = {"y": R["y"], "h": S["h"], "g2": S["g2"], "n": S["n"]}
                    f = lambda e: L_modes(e, s, th, ns).sum().item()
                    e0 = 1.0 / (2 * (R["y"] * S["h"]).max().item() * th)
                    e, edge = minimise(f, e0)
                    cell["rules"][kind] = {"L_factor_min": f(e), "edge": edge}
                row["settings"][key] = cell
        sides.append(S)
        res["sides"].append(row)
        print(f"== {stem} slope(y h) " + " ".join(f"{k} {prof['rules'][k]['slope_modes']:+.3f}/{prof['rules'][k]['slope_bins']:+.3f}"
                                                  for k in KINDS)
              + f" | A6 n/h med/c {prof['A6_ratio_over_c']:.3g} slope {prof['A6_slope_log_n_vs_log_h']:.3f} | g2<=0 {prof['frac_modes_g2_le0']:.2f}",
              flush=True)
        torch.cuda.empty_cache()
    # model level: one shared lr, e_X = lr * α_X / ‖f_X‖
    for bn, ns in BATCH.items():
        for th in THS:
            key = f"{bn}_t{th}"
            refs = sum(r["settings"][key]["ref_per_mode"] for r in res["sides"])
            refp = sum(r["settings"][key]["ref_pooled"] for r in res["sides"])
            M = {"ref_per_mode": refs, "ref_pooled": refp, "rules": {}}
            for kind in KINDS:
                def per_side(lr):
                    return [L_modes(lr * S["rules"][kind]["alpha_over_f"],
                                    {"y": S["rules"][kind]["y"], "h": S["h"], "g2": S["g2"], "n": S["n"]}, th, ns) for S in sides]
                f = lambda lr: sum(v.sum().item() for v in per_side(lr))
                lr0 = 1.0 / (2 * th * max((S["rules"][kind]["alpha_over_f"] * S["rules"][kind]["y"] * S["h"]).max().item() for S in sides))
                lr, edge = minimise(f, lr0)
                vs = per_side(lr)
                Lst = sum(v.sum().item() for v in vs)
                neg = sum(v[S["g2"] <= 0].sum().item() for v, S in zip(vs, sides))
                M["rules"][kind] = {"L_star": Lst, "lr": lr, "edge": edge, "dL_vs_ref_per_mode": Lst - refs,
                                    "dL_vs_ref_pooled": Lst - refp, "L_from_g2_le0": neg,
                                    "frac_dL_from_g2_le0": neg / (Lst - refs),
                                    "per_side": {S["name"] + "." + S["side"]: v.sum().item() for v, S in zip(vs, sides)},
                                    "per_side_g2_le0": {S["name"] + "." + S["side"]: v[S["g2"] <= 0].sum().item() for v, S in zip(vs, sides)}}
            M["phi_minus_cand"] = M["rules"]["phi"]["L_star"] - M["rules"]["cand"]["L_star"]
            M["phi_minus_cand_from_g2_le0"] = M["rules"]["phi"]["L_from_g2_le0"] - M["rules"]["cand"]["L_from_g2_le0"]
            res["model"][key] = M
            R = M["rules"]
            print(f"MODEL {key} L* phi {R['phi']['L_star']:.4g} cand {R['cand']['L_star']:.4g} I {R['I']['L_star']:.4g} "
                  f"qinv {R['qinv']['L_star']:.4g} | ref {refs:.4g}/{refp:.4g} | phi-cand {M['phi_minus_cand']:.3g} "
                  f"(g2<=0 part {M['phi_minus_cand_from_g2_le0']:.3g}) | edge {[R[k]['edge'] for k in KINDS]}", flush=True)
    res["meta"] = {"N_TOK": N_TOK, "nu": NU, "c_approx": C_APPROX, "jbar": JBAR, "cf": CF, "ckpt": CKPT,
                   "provisional": "g2 is the split-half mean gradient at w̄ (40-iterate average): contaminated by residual "
                                  "restoring force and, on fast modes, moving-valley (non-consumable) gradient; "
                                  "placeholder for the lagged-autocovariance plateau."}
    json.dump(res, open(outp, "w"), indent=1)
    print("OPT_GAIN_OK", len(res["sides"]))


if __name__ == "__main__":
    main()

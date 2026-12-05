"""Does the extra motion of Φ's applied metric predict the Φ − cand loss gap through Proposition 10
(docs/notes/polar_step_flow.md 5c–5e)? Offline, saved data only.

Per side (the 6 dumped sides: L3/L11 q_proj A, v_proj B, down_proj A):
 1. Gain motion, from the precond_noise dumps (steps 100..150, both rules on the same rows; cand is the applied rule):
    directions q_j = eigenvectors of the dumped T̂ at step 120 (the window's middle; T̂ ∝ C_d under A6), sorted by
    eigenvalue and cut into the step-400 curvature bins by rank (same bin sizes as snr_modes.bins_of on h at w̄).
    Effective gain of the polar step along q_j at step t: μ_jt = y_jt · ε_t, y_jt = q_jᵀ Y_t q_j, and the merged
    Frobenius scale ε_t ∝ (tr(Y_t C)/tr(Y_t C Y_t))^1/2 (‖f‖² = r tr(Y²C)/(ν tr(YC)), noise-dominated), C = T̂_120.
    x_jt = log μ_jt. Per bin: Var(Δx) (Δ over consecutive steps, pooled over modes and steps), lag-1 autocorrelation
    of Δx, and the window autocorrelation of x_jt - mean_t x_jt.
 2. τ_η (OU correlation time, τ_int = 2 τ_η):
    (a) theory: K-mode τ_η = 1/ρ = 100; edge U-mode τ_η = 1/(ρ(1 - ℓ/K_min)) from each rule's dumped spectrum
        (median over the window);
    (b) direct lower bound: τ_η,dir = Σ_{lag>=1} r_x(lag) up to the first r_x < 0 (window of 51 steps).
 3. σ_η² = Var(Δx) τ_η / 2 (OU/AR(1) with small 1/τ_η); lag factor exact lognormal E(μ̄/μ)² - 1 = e^{3σ²} - 1.
 4. Cost scale per bin from the step-400 data (opt_gain.side_data; results/t_vs_gn): h_j, n_j (per-B16 gradient noise
    along q_j, row-summed), g2_j (split-half persistent gradient), y_j = q_jᵀ Y_Φ q_j; applied step scale ε_Φ from
    edge.json (‖Δ_t‖ / ‖ḡ Y_Φ‖); εμh_j = ε_Φ y_j h_j (common to both rules: the question is the motion, not the
    mean gain); τ_rel = 1 / (bin geometric mean of εμh); χ = τ_η / (τ_η + τ_rel).
 5. F_bin = Σ_j ε_Φ y_j n_j / 4 (Lemma 4 per column mode, linear-step form); L_lag: (i) F/2 (Corollary 9 optimum),
    (ii) max(0, Σ_j g2_j / (2 h_j)) (measured persistent gradient, PLACEHOLDER of results/opt_gain).
    Excess per rule = (e^{3σ²χ} - 1) L_lag + F σ² τ_rel / (τ_rel + 2 τ_η)   (OU intermediate form of Prop. 10).
 6. Sum over sides; model scale = sum × 224 / 6 (224 adapter factors = 16 layers × 7 modules × 2; assumes the 6 sides
    are representative). F_model = Σ_6 F × 224/6 is compared with the measured total fluctuation 0.009.
usage: python gain_motion_cost.py <out json>"""
import json, math, os, re, sys
import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/results/opt_gain")   # bootstrap: sibling results scripts, not a package
import opt_gain as OG                                             # noqa: E402  (also puts results/t_vs_gn on the path)
from snr_modes import bins_of                                     # noqa: E402

from lora_playground.checkpoint import read_checkpoint           # noqa: E402

dev = OG.dev
DUMP = "/mnt/ceph/users/nghosh/precond_noise/main"
EDGE = "/mnt/home/nghosh/lora/results/t_vs_gn/edge.json"
RHO = 0.01
STEPS = list(range(100, 151))
TAGS = {"L3.q_proj.A": "L3_q_proj_A", "L11.q_proj.A": "L11_q_proj_A", "L3.v_proj.B": "L3_v_proj_B",
        "L11.v_proj.B": "L11_v_proj_B", "L3.down_proj.A": "L3_down_proj_A", "L11.down_proj.A": "L11_down_proj_A"}
F_MEASURED = 0.009


def gains(rec, Q, lam):
    """x_j = log of the effective gain (y_j times the merged-Frobenius scale), one rule's dumped state."""
    Dinv, U, kp = (rec[x].to(dev, torch.float64) for x in ("Dinv", "U", "kp"))
    def St(M):                        # Sᵀ M = X (Dinv M), X = I + U(kp-1)Uᵀ
        Z = Dinv[:, None] * M
        return Z + U @ ((kp - 1)[:, None] * (U.T @ Z))
    def S(M):                         # S M = Dinv (X M)
        return Dinv[:, None] * (M + U @ ((kp - 1)[:, None] * (U.T @ M)))
    W = St(Q)
    y = W.square().sum(0)
    YQ = S(W)
    trYC = (lam * y).sum()
    trYCY = (lam * YQ.square().sum(0)).sum()
    kl = rec["K"].double() / rec["l"].double()
    kl = kl[kl > 1.01]                # floored weights (K = ℓ): rotation among them leaves Y unchanged
    return (y.log() + 0.5 * trYC.log() - 0.5 * trYCY.log()), (kl.min().item() if kl.numel() else float("inf"))


def motion(tag, sizes):
    T = torch.load(os.path.join(DUMP, "T_step120.pt"))[tag].to(dev, torch.float64)
    lam, Q = torch.linalg.eigh(0.5 * (T + T.T))
    lam = lam.clamp_min(0)
    del T
    X = {"main": [], "sh": []}
    kmin = {"main": [], "sh": []}
    for s in STEPS:
        rec = torch.load(os.path.join(DUMP, f"step{s}_{tag}.pt"))
        for rn in X:
            x, km = gains(rec[rn], Q, lam)
            X[rn].append(x.cpu()); kmin[rn].append(km)
    edges = [lam.numel() - sum(sizes)]        # step-400 modes below 1e-8 h_max were dropped: align bins at the top
    for n in sizes:
        edges.append(edges[-1] + n)
    out = {}
    for rn, nm in (("sh", "phi"), ("main", "cand")):
        x = torch.stack(X[rn])                       # (T, d), modes ascending in eigenvalue
        dx = x[1:] - x[:-1]
        xc = x - x.mean(0)
        bins = []
        for b in range(len(sizes)):
            sl = slice(edges[b], edges[b + 1])
            d_, xc_ = dx[:, sl], xc[:, sl]
            var_inc = d_.square().mean().item()
            ac1 = ((d_[1:] * d_[:-1]).mean() / d_.square().mean()).item()
            v0 = xc_.square().mean()
            r = [((xc_[L:] * xc_[:-L]).mean() / v0).item() for L in range(1, 26)]
            tdir = 0.0
            for v in r:
                if v < 0:
                    break
                tdir += v
            bins.append({"var_inc": var_inc, "inc_ac1": ac1, "var_window": v0.item(), "r_x": r[:10],
                         "tau_dir": max(tdir, 0.5)})
        km = sorted(kmin[rn])[len(kmin[rn]) // 2]
        out[nm] = {"bins": bins, "Kmin_over_l_median": km, "tau_U_edge": 1.0 / (RHO * (1.0 - 1.0 / km))}
    return out


def main():
    outp = sys.argv[1]
    edge = {(e["name"], e["side"]): e for e in json.load(open(EDGE))}
    ps_all = read_checkpoint(OG.CKPT)["payload"]["pair_state"]
    res = {"sides": {}}
    tot = {}
    for tag, stem in TAGS.items():
        S = OG.side_data(stem, ps_all)
        h, n, g2, y = S["h"], S["n"], S["g2"], S["rules"]["phi"]["y"]
        B = bins_of(h.cpu())
        order = torch.argsort(h)                   # eigh output is ascending already; bins index into it
        assert bool((order.cpu() == torch.arange(len(h))).all())
        sizes = [len(b) for b in B]
        assert all(bool((b == torch.arange(b[0], b[0] + len(b))).all()) for b in B)   # contiguous rank blocks
        eps = edge[(S["name"], S["side"])]["rules"]["phi"]["eps"]
        emh = eps * y * h
        # edge.json's ε belongs to its own normalization of Y_Φ (tracker_Y), not jfun.metric's: put ε on this y by
        # matching the top preconditioned curvature, max_j ε y_j h_j := edge's ε λ_1 (Rayleigh quotients along the
        # Fisher eigenvectors under-estimate λ_1, so this over-estimates ε by at most that ratio)
        s_eps = edge[(S["name"], S["side"])]["rules"]["phi"]["eps_lam_top10"][0] / emh.max().item()
        eps, emh = eps * s_eps, emh * s_eps
        cost = []
        for b in B:
            b = b.to(h.device)
            F = (eps * y[b] * n[b] / 4).sum().item()
            Lg = max(0.0, (g2[b] / (2 * h[b])).sum().item())
            trel = 1.0 / emh[b].log().mean().exp().item()
            cost.append({"h_geo": h[b].log().mean().exp().item(), "n_modes": len(b), "F": F, "L_lag_F2": F / 2,
                         "L_lag_g2": Lg, "tau_rel": trel})
        mot = motion(tag, sizes)
        side = {"d": S["d"], "eps_phi": eps, "eps_rescale": s_eps, "bins": cost, "motion": mot,
                "F_side": sum(c["F"] for c in cost), "excess": {}}
        for tch in ("K100", "Uedge", "direct"):
            for Lk in ("L_lag_F2", "L_lag_g2"):
                ex = {}
                for nm in ("phi", "cand"):
                    m = mot[nm]
                    e_tot, rows = 0.0, []
                    for c, mb in zip(cost, m["bins"]):
                        tau = {"K100": 1.0 / RHO, "Uedge": m["tau_U_edge"], "direct": mb["tau_dir"]}[tch]
                        sig2 = mb["var_inc"] * tau / 2
                        chi = tau / (tau + c["tau_rel"])
                        lag = math.expm1(3 * sig2 * chi) * c[Lk]
                        fl = c["F"] * sig2 * c["tau_rel"] / (c["tau_rel"] + 2 * tau)
                        rows.append({"tau": tau, "sigma2": sig2, "chi": chi, "lag_excess": lag, "fluct_excess": fl,
                                     "strained": sig2 > 0.1})
                        e_tot += lag + fl
                    ex[nm] = {"total": e_tot, "bins": rows}
                key = f"{tch}|{Lk}"
                side["excess"][key] = ex
                tot.setdefault(key, {"phi": 0.0, "cand": 0.0})
                tot[key]["phi"] += ex["phi"]["total"]; tot[key]["cand"] += ex["cand"]["total"]
        res["sides"][tag] = side
        print(tag, json.dumps({"F_side": side["F_side"], "tau_rel": [round(c["tau_rel"]) for c in cost],
                               "var_inc_phi": [round(b["var_inc"], 7) for b in mot["phi"]["bins"]],
                               "var_inc_cand": [round(b["var_inc"], 7) for b in mot["cand"]["bins"]],
                               "tau_dir_phi": [round(b["tau_dir"], 1) for b in mot["phi"]["bins"]],
                               "tau_dir_cand": [round(b["tau_dir"], 1) for b in mot["cand"]["bins"]],
                               "tauU": [round(mot[k]["tau_U_edge"]) for k in ("phi", "cand")]}), flush=True)
        json.dump(res, open(outp, "w"), indent=1)
        torch.cuda.empty_cache()
    scale = 224 / 6
    F6 = sum(s["F_side"] for s in res["sides"].values())
    res["model"] = {"scale": scale, "F_model": F6 * scale, "F_measured": F_MEASURED, "calib": F_MEASURED / (F6 * scale),
                    "pred_phi_minus_cand": {k: (v["phi"] - v["cand"]) * scale for k, v in tot.items()},
                    "pred_phi_minus_cand_calibrated": {k: (v["phi"] - v["cand"]) * scale * F_MEASURED / (F6 * scale)
                                                       for k, v in tot.items()},
                    "excess_model": {k: {r: v[r] * scale for r in v} for k, v in tot.items()}}
    json.dump(res, open(outp, "w"), indent=1)
    print(json.dumps(res["model"], indent=1))


if __name__ == "__main__":
    main()

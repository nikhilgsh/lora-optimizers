"""Reruns with REAL rule states (results/common/states.py) on the long_cand trajectory, cross-checkpoint drift.

Data: long_cand checkpoints t in {250, 500, 750, 1000} (main = candidate, shadow = Φ) and their gradient share sums
(/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/fut/step{t}_s{1,2}: 2 x 50 B16 batches, true targets; format as jfun.py).
Per side, per t in {250, 500, 750} (tn = t + 250):
  Ḡ(t) = 100-batch mean factor gradient (rows), Cd_raw(t) = E ξᵀξ (bias-corrected), C_r, C_d = Cd_raw / tr C_r.
  DRIFT  cross  = Ḡ(t) · Ḡ(tn)   (independent batches, different iterates: restoring force decorrelates)
         within = Ḡ_s1(t) · Ḡ_s2(t)   (the OLD estimator: carries the raw iterate's restoring force)
  CURVATURE  q_j, h_j = eig(Cd_raw(t))  (A6 proxy: no sampled-target Fisher exists at these checkpoints; it needs GPU
         forward passes). Under A6 n_j = q_jᵀ Cd_raw q_j = h_j (c = 1 units, all losses below are c-free).
  RULES  phi (shadow, real), cand (main, real), hybrid_cand (Φ's U,K,ℓ + cand's Dinv: the OLD construction), I, qinv.
Unit 1 gain profile: y_j = q_jᵀ Y q_j; slope of log(y_j h_j) on log h_j (modes) and over bins (snr_modes.bins_of);
  off-diagonal mass of M = QᵀYQ: off = Σ_{i≠j} M_ij² / Σ M_ij², and per bin (rows in the bin);
  full-matrix rate profile: rates μ_k = eig(H^1/2 Y H^1/2) = eig(Sᵀ H S) (H = Cd_raw), each placed at curvature
  h̄_k = exp(Σ_j w_kj log h_j), w_kj = h_j (q_jᵀ S v_k)² / μ_k (its mode's weights on q_j); slope log μ on log h̄.
Unit 2 L* (Prop 7): (diag) opt_gain's per-column form in c-free units: L_j(e) = ω_j(-g2_j/(2h_j) + e y_j h_j/4),
  ω_j = 1 - exp(-2 e y_j h_j t_h), e_X = lr α_X / ‖f_X‖; (full) lstar.py's Kronecker modes κ = a ⊗ b of
  A^1/2 C_r A^1/2 and Sᵀ C_d S with γ² = Γ(t) ∘ Γ(tn), e_X = lr / ‖f_X‖. Model level: one lr over sides (aggregate.py).
  Rests on (A9) (the step's map is linear in the gradient), false for the polar step.
Unit 3 J (Prop 5): jfun.J_of with S² = sym(Ḡ(t) Y Ḡ(tn)ᵀ) (PSD part), noise C_r, C_d at t.
Unit 4 per-mode SNR slope (snr_modes.analyse, Cd basis) with cross drift; flatness F = Var(a)/E[a²],
  a = eig(Sᵀ T S), T = Cd_raw (centred) and T_raw (uncentred, d <= 4096 only).
usage: python rerun.py <out dir> <stem> [<stem> ...]"""
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/results/t_vs_gn")   # sibling results dir (not a package): its estimators
sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")
from jfun import NU, moments, psd_sqrt_inv  # noqa: E402
from jfun_bar import load  # noqa: E402
from snr_modes import analyse, bins_of  # noqa: E402
import states  # noqa: E402

F = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/fut"
TS = (250, 500, 750)
RULES = ("phi", "cand", "hybrid_cand", "I", "qinv")
THS = (600, 9000)
dt = torch.float64


def ols(x, y):
    X = torch.stack([x, torch.ones_like(x)], 1)
    return torch.linalg.lstsq(X, y[:, None]).solution[0, 0].item()


def nonisotropy(a):
    return (a.var(unbiased=False) / a.square().mean()).item()


def sym_pow(M, p):
    e, V = torch.linalg.eigh(0.5 * (M + M.T))
    return (V * e.clamp_min(e.max() * 1e-14).pow(p)) @ V.T


def J_cross(Ga, Gb, Y, Cr, Cd):
    S2 = 0.5 * (Ga @ Y @ Gb.T + Gb @ Y @ Ga.T)
    e, V = torch.linalg.eigh(S2)
    S2p = (V * e.clamp_min(0)) @ V.T
    tau = NU * (Y * Cd).sum()
    A = psd_sqrt_inv(S2p + tau * Cr)
    return {"J": (NU * (A @ S2p).trace() / (tau * (A @ Cr).trace())).item(),
            "S2_neg_mass": (-e[e < 0].sum() / e.abs().sum()).item(), "S2p": S2p, "tau": tau}


def logbin(kap, w, nper=200):
    """Σ w over log10 κ bins of width 1/nper; returns (bin centre κ, Σ w) for non-empty bins."""
    lk = kap.log10()
    idx = torch.floor(lk * nper).long()
    u, inv = torch.unique(idx, return_inverse=True)
    out = torch.zeros(len(u), dtype=dt).index_add_(0, inv, w)
    return (10 ** ((u.double() + 0.5) / nper)), out


def main():
    outd = sys.argv[1]
    os.makedirs(outd, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    cks = {t: states.Checkpoint(f"{F}/ckpt_step{t}.copy") for t in TS}
    for stem in sys.argv[2:]:
        t0 = time.time()
        P = {t: load([f"{F}/step{t}_s1", f"{F}/step{t}_s2"], stem)[0] for t in TS + (1000,)}
        _, (name, s, r) = load([f"{F}/step250_s1"], stem)
        idx = states.pair_index(name)
        G = {t: moments(P[t], r)[0] for t in P}
        Gs = {t: (moments(P[t][:1], r)[0], moments(P[t][1:], r)[0]) for t in P}
        row = {"stem": stem, "name": name, "side": s, "r": r, "t": {}}
        store = {}
        for t in TS:
            tn = t + 250
            ck = cks[t]
            assert ck.name_of("main") == "cand" and ck.name_of("shadow") == "phi", "expected long_cand layout"
            _, Cr, Cd, n = moments(P[t], r)
            trCr = Cr.trace()
            Cd_raw = Cd * trCr
            Traw = sum(p["sGtG"] for p in P[t]) / n
            d = Cd.shape[0]
            h, Q = torch.linalg.eigh(0.5 * (Cd_raw + Cd_raw.T))
            keep = h > h.max() * 1e-8
            hk, Qk = h[keep], Q[:, keep]
            lh = hk.log()
            B = bins_of(hk.cpu())
            drifts = {"cross": (G[t], G[tn]), "within": Gs[t]}
            halves = {"cross": ((Gs[t][0], Gs[tn][0]), (Gs[t][1], Gs[tn][1])),
                      "within": ((Gs[t][0], Gs[t][1]), (Gs[t][0], Gs[t][1]))}
            g2 = {k: ((a @ Qk) * (b @ Qk)).sum(0) for k, (a, b) in drifts.items()}
            cell = {"d": d, "n_modes": int(keep.sum()), "bins_h": [hk[b].log().mean().exp().item() for b in B],
                    "snr": {}, "rules": {}}
            # Unit 4a: SNR slope, rule-free (Cd basis, noise Cd_raw)
            for k in drifts:
                a = analyse(Q, h.clamp_min(0), drifts[k], halves[k][0], halves[k][1], Cd_raw)
                cell["snr"][k] = {kk: a[kk] for kk in ("slope", "slope_ci90", "slope_drop_top", "slope_h1", "slope_h2",
                                                       "n_bins_nonpos", "monotone", "resid_rms_log")}
                cell["snr"][k]["bins_snr"] = [b_["snr"] for b_ in a["bins"]]
                cell["snr"][k]["frac_modes_g2_le0"] = (g2[k] <= 0).double().mean().item()
            ce = torch.linalg.eigvalsh(0.5 * (Cr + Cr.T)).clamp_min(0)
            for rule in (RULES if d <= 4096 else tuple(x for x in RULES if x != "qinv")):   # qinv: reference only, skipped at d 8192 (CPU budget)
                f = states.side(ck, idx, s, rule)
                S = states.S_of(f)
                Y = S @ S.T
                R = {}
                # Unit 1: gain profile with full matrices
                M = Qk.T @ Y @ Qk
                y = M.diagonal().clone()
                yh = y * hk
                R["slope_modes"] = ols(lh, yh.log())
                yb = [yh[b].log().mean().item() for b in B]
                R["slope_bins"] = ols(torch.tensor(cell["bins_h"], dtype=dt).log(), torch.tensor(yb, dtype=dt))
                M2 = M.square()
                R["offdiag_frac"] = (1 - M2.diagonal().sum() / M2.sum()).item()
                R["offdiag_frac_bins"] = [(1 - M2.diagonal()[b].sum() / M2[b].sum()).item() for b in B]
                # off-diagonal mass relative to the diagonal gain, per mode: Σ_{i≠j} M_ij² / M_jj² (median per bin)
                ro = (M2.sum(0) - M2.diagonal()) / M2.diagonal()
                R["offdiag_over_diag_bins_median"] = [ro[b].median().item() for b in B]
                # Units 1/4: Sᵀ Cd S modes (full-matrix rates under A6; F centred; lstar's b)
                if rule == "I":                  # S = I: the Cd eigenpairs already in hand
                    Bd, bvals, V = None, h.clone(), Q
                else:
                    Bd = S.T @ Cd_raw @ S
                    bvals, V = torch.linalg.eigh(0.5 * (Bd + Bd.T))
                bvals = bvals.clamp_min(0)
                R["F_centred"] = nonisotropy(bvals)
                W2 = (Qk.T @ (S @ V)).square() * hk[:, None]                   # h_j (q_jᵀ S v_k)²
                good = bvals > bvals.max() * 1e-10
                wn = W2[:, good] / W2[:, good].sum(0, keepdim=True)
                hbar = (wn * lh[:, None]).sum(0).exp()
                R["slope_full_rates"] = ols(hbar.log(), bvals[good].log())
                R["slope_full_rates_check_I"] = None
                if d <= 4096:
                    R["F_raw"] = nonisotropy(torch.linalg.eigvalsh(S.T @ Traw @ S))
                # Unit 3: J (cross) and J (within, old)
                YC = Y * Cd
                tau = NU * YC.sum()
                fnorm = math.sqrt(r * (Y @ Cd @ Y).trace().item() / tau.item())
                alpha = (ce.sqrt().sum() / (tau.sqrt() * ce.sum())).item()
                R["fnorm"], R["alpha"] = fnorm, alpha
                for k, (Ga, Gb) in drifts.items():
                    jj = J_cross(Ga, Gb, Y, Cr, Cd)
                    R[f"J_{k}"], R[f"S2neg_{k}"] = jj["J"], jj["S2_neg_mass"]
                    # Unit 2 full: lstar modes with this drift
                    Ah = sym_pow(jj["S2p"] + jj["tau"] * Cr, -0.25)
                    avals, Ur = torch.linalg.eigh(Ah @ Cr @ Ah)
                    kap = avals.clamp_min(0)[:, None] * (bvals / trCr)[None, :]  # C_d = Cd_raw / tr C_r
                    Ga_ = Ur.T @ Ah @ Ga @ S @ V
                    Gb_ = Ur.T @ Ah @ Gb @ S @ V
                    gam2 = (Ga_ * Gb_).flatten()
                    kap = kap.flatten()
                    kk = kap > kap.max() * 1e-14
                    kc, w_sig = logbin(kap[kk], gam2[kk] / kap[kk])           # Σ γ²/κ per bin
                    kc2, w_kap = logbin(kap[kk], kap[kk])                     # Σ κ per bin
                    assert torch.equal(kc, kc2)
                    store[(t, rule, k, "full")] = {"kc": kc.float(), "sig": w_sig, "kap": w_kap, "fnorm": fnorm}
                    store[(t, rule, k, "diag")] = {"y": y.float(), "h": hk.float(), "g2": g2[k].clone(),
                                                   "a_over_f": alpha / fnorm}
                cell["rules"][rule] = R
                del Y, S, M, M2, Bd, V, W2
            row["t"][str(t)] = cell
            C = cell["rules"]
            print(f"== {stem} t={t} d={d} slope(yh) phi {C['phi']['slope_modes']:+.3f} cand {C['cand']['slope_modes']:+.3f} "
                  f"hyb {C['hybrid_cand']['slope_modes']:+.3f} | off phi {C['phi']['offdiag_frac']:.3f} cand "
                  f"{C['cand']['offdiag_frac']:.3f} hyb {C['hybrid_cand']['offdiag_frac']:.3f} | J cross phi "
                  f"{C['phi']['J_cross']:.4g} cand {C['cand']['J_cross']:.4g} hyb {C['hybrid_cand']['J_cross']:.4g} "
                  f"(within {C['phi']['J_within']:.4g}/{C['cand']['J_within']:.4g}) | F phi {C['phi']['F_centred']:.4f} "
                  f"cand {C['cand']['F_centred']:.4f} hyb {C['hybrid_cand']['F_centred']:.4f} | snr slope cross "
                  f"{cell['snr']['cross']['slope']:+.3f} within {cell['snr']['within']['slope']:+.3f} "
                  f"{time.time() - t0:.0f}s", flush=True)
        json.dump(row, open(os.path.join(outd, f"{stem}.json"), "w"), indent=1)
        torch.save(store, os.path.join(outd, f"{stem}.pt"))
    print("RERUN_OK", len(sys.argv) - 2)


if __name__ == "__main__":
    main()

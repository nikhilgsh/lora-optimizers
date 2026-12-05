"""Optimal LINEAR shrinkage T̃(β) = βT̂ + (1-β)τ̂I under three losses, reported as θ/τ̄ = (1-β)/β
(T̃ ∝ T̂ + θI with θ = τ̂(1-β)/β; τ̂ = tr T̂/d, the estimator's own trace). Truth T := T̄; T̂ = T̄ ± aD/√s as in onestep.py.
  L1  Frobenius E‖T̃ - T‖²_F (Ledoit-Wolf form): exact β* = -Σ⟨A,B⟩/Σ‖A‖², A = T̂ - τ̂I, B = τ̂I - T, sum over draws.
  L2  same restricted to the bulk Q = I - U_k U_kᵀ (U_k = top-k eigvecs of T): ‖Q(βA + B)Q‖²; k_flat = #{t_i > τ̄},
      and k ∈ {16, 64, 256}.
  L3  Stein tr(T̃⁻¹T) - ln det(T̃⁻¹T) - d, mean over the two draws, minimized over β on the θ grid (ln det T dropped,
      constant in β). L3s: Stein with a free overall scale α (α(T̂ + θI)), α* = tr((T̂+θ)⁻¹T)/d, so only the shape
      θ is scored, as in the one-step objective.
Also: fraction of tr T in the top 1, 10, 64, 256 eigenvalues.
usage: python shrink.py <side> [...]   (appends to shrink.jsonl)"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling script, not a package
from onestep import BETA, GRID, N_BLK, TD, peak

HERE = os.path.dirname(os.path.abspath(__file__))
KS = (16, 64, 256)
DEV = os.environ.get("DEV", "cpu")


def side(nm):
    t0 = time.time()
    TT = torch.load(TD + nm.replace("|", "_") + ".pt", map_location="cpu", weights_only=False)
    T1, T2 = TT["T1"].to(DEV, torch.float64), TT["T2"].to(DEV, torch.float64)
    d = T1.shape[0]
    Tb = 0.5 * (T1 + T2); D = T1 - T2
    del T1, T2
    tau = (torch.trace(Tb) / d).item()
    dd = (D * D).sum().item()
    N_half = dd / 2; V_blk = N_BLK * N_half; N_ema = V_blk * (1 - BETA) / (1 + BETA)
    r_eff = ((d * tau) ** 2 + (Tb * Tb).sum().item()) / V_blk
    n_eff = r_eff * (1 + BETA) / (1 - BETA)
    t, U = torch.linalg.eigh(Tb)
    t, U = t.flip(0), U.flip(1)  # descending
    tn = t.clamp_min(0).cpu().numpy()
    frac = {str(k): float(tn[:k].sum() / tn.sum()) for k in (1, 10, 64, 256)}
    k_flat = int((tn > tau).sum())
    Dr = U.T @ D @ U  # noise in T̄'s eigenbasis
    a0 = (N_ema / N_half) ** 0.5 / 2 ** 0.5
    rec = dict(side=nm, d=d, tau=tau, r_eff=r_eff, n_eff=n_eff, frac=frac, k_flat=k_flat, by_s={})
    for s in (1, 8):
        g = d / (s * n_eff)
        out = dict(gamma=g)
        # L1 / L2 in T̄'s eigenbasis: T̄ -> diag(t), D -> Dr
        for lab, k in [("L1", 0), ("L2_flat", k_flat)] + [(f"L2_k{k}", k) for k in KS]:
            num = den = 0.0
            for sg in (+1, -1):
                a = sg * a0 / s ** 0.5
                Eb = a * Dr[k:, k:]
                tb = t[k:]
                tau_hat = tau + a * torch.trace(D).item() / d
                Aq = Eb.clone(); Aq.diagonal().add_(tb - tau_hat)        # Q(T̂ - τ̂I)Q
                Bq = torch.diag(tau_hat - tb)                             # Q(τ̂I - T)Q
                num += -(Aq * Bq).sum().item(); den += (Aq * Aq).sum().item()
            beta = num / den
            out[lab] = (1 - beta) / beta
        # L3 / L3s: eigenbasis of each T̂
        L3 = np.zeros(len(GRID)); L3s = np.zeros(len(GRID))
        for sg in (+1, -1):
            a = sg * a0 / s ** 0.5
            Th = torch.diag(t) + a * Dr
            lam, V = torch.linalg.eigh(Th)
            cdiag = ((V * V) * t[:, None]).sum(0).cpu().numpy()  # diag(Vᵀ diag(t) V)
            lam = lam.cpu().numpy()
            tau_hat = lam.mean()
            for j, c in enumerate(GRID):
                beta = 1.0 / (1.0 + c)
                ev = beta * lam + (1 - beta) * tau_hat
                L3[j] += 0.5 * (np.sum(cdiag / ev) + np.sum(np.log(ev)))
                ev2 = lam + c * tau_hat
                L3s[j] += 0.5 * (d * np.log(np.sum(cdiag / ev2) / d) + np.sum(np.log(ev2)))
            del Th, V
        out["L3"] = peak(GRID, -L3)[0]
        out["L3s"] = peak(GRID, -L3s)[0]
        out["L3_edge"] = bool(np.argmin(L3) in (0, len(GRID) - 1))
        out["L3s_edge"] = bool(np.argmin(L3s) in (0, len(GRID) - 1))
        rec["by_s"][str(s)] = out
        print(f"SHRINK {nm} d={d} s={s} γ={g:.4g} k_flat={k_flat} " +
              " ".join(f"{k}={v:.4g}" for k, v in out.items() if k not in ("gamma",) and not k.endswith("edge")),
              flush=True)
    rec["sec"] = time.time() - t0
    with open(os.path.join(HERE, "shrink.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"SHRINK_OK {nm} top1/10/64/256 = {[round(v, 3) for v in frac.values()]} {rec['sec']:.1f}s", flush=True)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        side(nm)

"""Leakage follow-up: noise block shares, eigenvector leakage and the bulk-inverse ridge.
Truth T := T̄ (eigenbasis U, eigenvalues t descending); T̂ = T̄ ± aD/√s as in onestep.py; k ∈ {k_flat = #{t > τ̄}, 64}.
  shares  ‖E‖²_F split into spike-spike (top k x top k), spike-bulk (both off-diagonal blocks), bulk-bulk.
  leak    L = Σ_{s≤k} ‖P_b û_s‖² (û_s top-k eigvecs of T̂); c_leak = Σ_s t̂_s ‖P_b û_s‖² / tr(P_b T̄ P_b).
  inverse ridge, mean over the two draws, on the θ grid, for the bulk (k = k_flat, 64) and the full space (k = 0):
    abs  θ* = argmin ‖P_b[(T̂+θ)⁻¹ - T̄⁻¹]P_b‖²_F
    rel  θ* = argmin ‖S P_b[(T̂+θ)⁻¹ - T̄⁻¹]P_b S‖²_F,  S = T̄_b^{1/2}  (= ‖S(T̂+θ)⁻¹S - I_b‖²)
  T̄'s eigenvalues are floored at 1e-12·τ̄ for T̄⁻¹ (affects only near-null directions in the absolute version).
  bands: share of each loss at its θ* from rows of the error matrix (T̄ basis) in the top k_flat (full space only),
  the bottom 10% of T̄'s eigenvalues, and the middle.
usage: DEV=cuda python leak.py <side> [...]   (appends to leak.jsonl)"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling script, not a package
from onestep import BETA, GRID, N_BLK, TD, peak

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = os.environ.get("DEV", "cpu")
G = torch.as_tensor(GRID, dtype=torch.float64, device=DEV)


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
    t, U = t.flip(0), U.flip(1)
    tf = t.clamp_min(1e-12 * tau)
    Dr = U.T @ D @ U
    del U, D, Tb
    a0 = (N_ema / N_half) ** 0.5 / 2 ** 0.5
    k_flat = int((t > tau).sum().item())
    nb = int(0.9 * d)  # bottom-10% band starts at this rank (t descending)
    rec = dict(side=nm, d=d, tau=tau, n_eff=n_eff, k_flat=k_flat, shares={}, by_s={})
    tot = (Dr * Dr).sum().item()
    for lab, k in (("flat", k_flat), ("k64", 64)):
        ss = (Dr[:k, :k] ** 2).sum().item(); bb = (Dr[k:, k:] ** 2).sum().item()
        rec["shares"][lab] = dict(k=k, ss=ss / tot, sb=(tot - ss - bb) / tot, bb=bb / tot)
    SETS = (("flat", k_flat), ("k64", 64), ("full", 0))
    for s in (1, 8):
        out = dict(gamma=d / (s * n_eff))
        draws = []
        for sg in (+1, -1):
            a = sg * a0 / s ** 0.5
            lam, V = torch.linalg.eigh(torch.diag(t) + a * Dr)  # V: eigvecs of T̂ in T̄'s basis
            draws.append((lam.flip(0), V.flip(1)))
        acc = {lab: dict(L=0.0, c=0.0, abs=torch.zeros(len(GRID), dtype=torch.float64, device=DEV),
                         rel=torch.zeros(len(GRID), dtype=torch.float64, device=DEV)) for lab, _ in SETS}
        for lam, V in draws:
            W = 1.0 / (lam[:, None] + G[None, :] * tau)  # d x G
            for lab, k in SETS:
                Vb = V[k:, :]
                if k > 0:
                    leakv = (Vb[:, :k] ** 2).sum(0)  # ‖P_b û_s‖², s ≤ k
                    acc[lab]["L"] += leakv.sum().item() / 2
                    acc[lab]["c"] += (lam[:k] * leakv).sum().item() / t[k:].sum().item() / 2
                Gm = Vb.T @ Vb  # ‖A‖² = wᵀ(Gm∘Gm)w, tr(AB) = Σ_i w_i (Vbᵀ diag(1/t_b) Vb)_ii
                h = ((Vb * Vb) / tf[k:, None]).sum(0)
                acc[lab]["abs"] += ((Gm * Gm) @ W * W).sum(0) - 2 * (h[:, None] * W).sum(0)
                del Gm
                Gr = Vb.T @ (t[k:, None].clamp_min(0) * Vb)  # relative: same with rows scaled by √t_b
                acc[lab]["rel"] += ((Gr * Gr) @ W * W).sum(0) - 2 * (torch.diagonal(Gr)[:, None] * W).sum(0)
                del Gr, Vb
            del W
        for lab, k in SETS:
            o = {}
            if k > 0:
                o.update(L=acc[lab]["L"], c_leak=acc[lab]["c"])
            idx = torch.arange(k, d, device=DEV)
            for kind in ("abs", "rel"):
                cur = acc[lab][kind].cpu().numpy()
                th = peak(GRID, -cur)[0]
                o["th_" + kind] = th
                o[kind + "_edge"] = bool(np.argmin(cur) in (0, len(GRID) - 1))
                rows = torch.zeros(d - k, dtype=torch.float64, device=DEV)
                for lam, V in draws:
                    Vb = V[k:, :]
                    if kind == "abs":
                        M = (Vb / (lam + th * tau)) @ Vb.T
                        M.diagonal().sub_(1.0 / tf[k:])
                    else:
                        Sv = t[k:].clamp_min(0).sqrt()[:, None] * Vb
                        M = (Sv / (lam + th * tau)) @ Sv.T
                        M.diagonal().sub_(1.0)
                        del Sv
                    rows += (M * M).sum(1)
                    del M, Vb
                tot_r = rows.sum().item()
                bot = rows[idx >= nb].sum().item() / tot_r
                if k == 0:
                    top = rows[idx < k_flat].sum().item() / tot_r
                    o[kind + "_band"] = dict(top_kflat=top, mid=1 - top - bot, bottom10=bot)
                else:
                    o[kind + "_band"] = dict(mid=1 - bot, bottom10=bot)
            out[lab] = o
        del draws
        rec["by_s"][str(s)] = out
        print(f"LEAK {nm} d={d} s={s} γ={out['gamma']:.4g} " + " ".join(
            f"{lab}: L={out[lab].get('L', float('nan')):.3g} c={out[lab].get('c_leak', float('nan')):.3g} "
            f"abs={out[lab]['th_abs']:.3g}{'*' if out[lab]['abs_edge'] else ''} "
            f"rel={out[lab]['th_rel']:.3g}{'*' if out[lab]['rel_edge'] else ''}" for lab, _ in SETS), flush=True)
    rec["sec"] = time.time() - t0
    with open(os.path.join(HERE, "leak.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"LEAK_OK {nm} shares flat {rec['shares']['flat']} {rec['sec']:.1f}s", flush=True)


if __name__ == "__main__":
    for nm in sys.argv[1:]:
        side(nm)

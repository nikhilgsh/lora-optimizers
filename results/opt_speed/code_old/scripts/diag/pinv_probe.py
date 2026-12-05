"""Pseudoinverse vs damping for the deployed Nystrom d-side metric (down_A, up_B), at the metric and at the step.

M = the metric the step realizes (metric_vs_truth.applied_form: D^1/2 (I + U'(K'-1)U'ᵀ) D^1/2, D = q/q_max + δ),
M = V diag(λ) Vᵀ. For a cutoff c, S = span{v_i : λ_i ≥ c·λ_max}, P⊥ = I - V_S V_Sᵀ. Metrics compared:
  dep      M as stored (what the optimizer applies);
  pinv_c   M^+ on S, zero on S⊥ (DistributedShampoo PseudoInverseConfig: eigenvalues ≤ cutoff get inverse root 0);
  damp_c   M/λ_max + c·I (damping matched to the cutoff level).
Cutoffs: c ∈ {1e-6, 1e-5, 1e-4, 1e-3}; 'pi_default' = PseudoInverseConfig() defaults (rank_rtol = 0, rank_atol = 0:
drop λ ≤ 0) applied to M's float32 eigh; 'pi_rtolNone' = rank_rtol=None (cutoff d·eps_fp32·λ_max, torch matrix_rank).
Per fold h (two disjoint data halves; Ḡ_h and T_h from the SAME half, as in TABLE D2; M is the checkpoint's, nothing
is fitted on T), on the row-major orientation X (r x d; up_B gradients transposed):
  dim_S, ρ_⊥ = tr(P⊥ T_h)/tr(T_h) on the undamped T_h;
  KL_S(Y) = KL(V_Sᵀ T̃_h V_S ‖ a V_Sᵀ Y V_S) at the best a, T̃ = damp(T, δ); on S, pinv_c = dep exactly;
  step(Y) = msign(Ḡ Y^-1/2) Y^-1/2 (the recipe's one-sided d-side polar direction, merged Frobenius rule cancels);
  perp share of a step Δ: ‖Δ P⊥‖²_F/‖Δ‖²_F; descent share ⟨Ḡ P⊥, Δ⟩/⟨Ḡ, Δ⟩; curvature share
  tr(Δ P⊥ T P⊥ Δᵀ)/tr(Δ T Δᵀ); cos between steps; 1 − cos to the truth step step(T̃_h).
Usage: python scripts/diag/pinv_probe.py {downA|upB} --layers 3,11,15 --out results/damping_rescore/pinv_probe_<x>.json
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import ustat_T  # noqa: E402
from dside_step_err import cos, msign  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402
from metric_vs_truth import applied_form, used_dense  # noqa: E402
from mlp_wide_structure import load_acc  # noqa: E402
from structure_kl import damp, logdet  # noqa: E402

CUTS = (1e-6, 1e-5, 1e-4, 1e-3)
DELTAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
ACC1125 = "/mnt/ceph/users/nghosh/dside_kl_fit/_step1125.pt,/mnt/ceph/users/nghosh/dside_kl_fit/b2__step1125.pt"
Q2 = "/mnt/ceph/users/nghosh/downA_structure/q2_gather_L15_f{}.pt"
DEPTH = "/mnt/ceph/users/nghosh/mlp_wide_structure/depth_d{}_step1125.pt"


def kl_diag_model(TS, lam):
    """KL(TS ‖ a diag(lam)) at the best a; TS s x s SPD."""
    s = TS.shape[0]
    try:
        ld = logdet(TS)
    except torch.linalg.LinAlgError:
        return float("nan")
    tr = (TS.diagonal() / lam).sum()
    return 0.5 * (s * torch.log(tr / s) + lam.log().sum() - ld).item()


def eig_pow(lam, V, p, keep=None):
    w = lam.pow(p)
    if keep is not None:
        w = torch.where(keep, w, torch.zeros_like(w))
    return (V * w) @ V.T


def step(G, W):
    return msign(G @ W) @ W


def masks(lam, M):
    lmax = lam[-1]
    out = {f"{c:g}": lam >= c * lmax for c in CUTS}
    l32 = torch.linalg.eigvalsh(M.float())                      # what an fp32 eigh of the stored metric returns
    n0 = int((l32 <= 0).sum())
    keep = torch.ones_like(lam, dtype=torch.bool)
    keep[:n0] = False
    out["pi_default"] = keep
    out["pi_rtolNone"] = lam >= M.shape[0] * torch.finfo(torch.float32).eps * lmax
    return out, n0


def analyse(folds, D, U, K, delta):
    """folds: list of (T_h undamped d x d, Gbar_h r x d)."""
    Up, Kp = applied_form(U, K)
    M = used_dense(D.double(), Up, Kp)
    M = 0.5 * (M + M.T)
    lam, V = torch.linalg.eigh(M)
    lmax = lam[-1]
    mk, n0_fp32 = masks(lam, M)
    W_dep = eig_pow(lam, V, -0.5)
    # δ ladder of the deployed form: (relD) D' = q/q_max + δ' under the stored low-rank factor; (relL) M0 + δ'·λ_max(M0)
    # with M0 the stored metric with D's δ removed. U, K are kept (a refresh under δ' would re-fit them).
    D0 = D.double() - delta
    assert D0.min() > -1e-12 and abs(D0.max().item() - 1.0) < 1e-6, (D0.min().item(), D0.max().item())
    D0 = D0.clamp_min(0)
    l0, V0 = torch.linalg.eigh(0.5 * (lambda X: X + X.T)(used_dense(D0, Up, Kp)))
    l0 = l0.clamp_min(0)
    Wd = {}
    for dl in DELTAS:
        Mx = used_dense(D0 + dl, Up, Kp)
        lx, Vx = torch.linalg.eigh(0.5 * (Mx + Mx.T))
        Wd[f"relD_{dl:g}"] = (eig_pow(lx, Vx, -0.5), (lx, Vx))
        Wd[f"relL_{dl:g}"] = (eig_pow(l0 + dl * l0[-1], V0, -0.5), (l0 + dl * l0[-1], V0))
    del V0
    res = {"d": M.shape[0], "lam_min_over_max": (lam[0] / lmax).item(), "n_le0_fp32": n0_fp32,
           "n_below": {k: int((~m).sum()) for k, m in mk.items()}, "folds": []}
    for T, G in folds:
        T = 0.5 * (T + T.T)
        Tt = damp(T, delta)
        lt, Vt = torch.linalg.eigh(Tt)
        WT = eig_pow(lt, Vt, -0.5)
        ldt = lt.log().sum()
        trT = T.diagonal().sum()
        s_dep, s_T = step(G, W_dep), step(G, WT)
        fr = {"full_KL_dep": kl_best_scale(Tt, M, ldt), "dep_1mcos_truth": 1 - cos(s_dep, s_T), "cuts": {}}
        for key, keep in mk.items():
            VS = V[:, keep]
            Pp = torch.eye(M.shape[0], dtype=M.dtype, device=M.device) - VS @ VS.T
            c = float(key) if key[0].isdigit() else (lam[~keep].max() / lmax).item() if (~keep).any() else 0.0
            ls = lam[keep]
            TtS = VS.T @ Tt @ VS
            W_pi = eig_pow(lam, V, -0.5, keep)
            lam_d = lam / lmax + c
            W_dm = eig_pow(lam_d, V, -0.5)
            s_pi, s_dm = step(G, W_pi), step(G, W_dm)

            def shares(X):
                Xp = X @ Pp
                return dict(perp=(Xp.square().sum() / X.square().sum()).item(),
                            descent=((G @ Pp * X).sum() / (G * X).sum()).item(),
                            curv=((Xp @ T * Xp).sum() / (X @ T * X).sum()).item())
            fr["cuts"][key] = dict(
                c=c, dim_S=int(keep.sum()), rho_perp=((trT - (VS.T @ T @ VS).diagonal().sum()) / trT).item(),
                KL_S_dep=kl_diag_model(TtS, ls), KL_S_damp=kl_diag_model(TtS, ls / lmax + c),
                full_KL_damp=kl_best_scale(Tt, damp(M, c), ldt) if c > 0 else fr["full_KL_dep"],
                dep=shares(s_dep), damp=shares(s_dm), truth=shares(s_T), grad_perp=((G @ Pp).square().sum()
                                                                                    / G.square().sum()).item(),
                cos_dep_pinv=cos(s_dep, s_pi), cos_damp_pinv=cos(s_dm, s_pi), cos_dep_damp=cos(s_dep, s_dm),
                pinv_1mcos_truth=1 - cos(s_pi, s_T), damp_1mcos_truth=1 - cos(s_dm, s_T))
        Pp = torch.eye(M.shape[0], dtype=M.dtype, device=M.device) - V[:, mk["0.0001"]] @ V[:, mk["0.0001"]].T
        fr["delta_ladder"] = {}
        for key, (W, (lx, Vx)) in Wd.items():
            sx = step(G, W)
            fr["delta_ladder"][key] = dict(perp_S1e4=((sx @ Pp).square().sum() / sx.square().sum()).item(),
                                           cos_to_dep=cos(sx, s_dep), one_m_cos_truth=1 - cos(sx, s_T),
                                           full_KL=kl_best_scale(Tt, (Vx * lx) @ Vx.T, ldt))
        res["folds"].append(fr)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["downA", "upB"])
    ap.add_argument("--layers", default="3,11,15")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    res = {}
    for L in [int(x) for x in a.layers.split(",")]:
        t0 = time.time()
        if a.which == "downA" and L != 15:
            pays, meta = load_acc(ACC1125)
            i = {(LL, m): int(j) for j, (LL, m) in meta["names"].items()}[(L, "down_proj")]
            folds = []
            for p in pays:
                g = lambda k: p["acc"][f"{i}|{k}"].to(dev).double()
                H, S, m = g("HA0") + g("HA1"), g("SA0") + g("SA1"), p["meta"]["M"]
                folds.append((ustat_T(H, S, m, meta["accum"], meta["lora_r"]), meta["accum"] * S / m))
            used, delta = pays[0]["used"][f"{i}|A"], meta["delta"]
        elif a.which == "downA":
            gp = [torch.load(Q2.format(f), weights_only=False, mmap=True) for f in "AB"]
            m0 = gp[0]["meta"]
            folds = []
            for p in gp:
                H, S, m = p["acc"]["H"].to(dev).double(), p["acc"]["S"].to(dev).double(), p["acc"]["M"]
                assert S.shape[0] == m0["lora_r"], S.shape
                folds.append((ustat_T(H, S, m, m0["accum"], m0["lora_r"]), m0["accum"] * S / m))
            used, delta = gp[0]["extra"]["used_down_A"], m0["delta"]
        else:
            bl = sorted((torch.load(DEPTH.format(j), weights_only=False, mmap=True) for j in range(6)),
                        key=lambda b: b["meta"]["data_start"])
            w0 = next(b for b in bl if b["extra"])["extra"]
            m0 = bl[0]["meta"]
            folds = []
            for half in (bl[:3], bl[3:]):
                H = sum(b["acc"][f"{L}|H"].to(dev).double() for b in half)
                S = sum(b["acc"][f"{L}|S"].to(dev).double() for b in half)        # d_out x r
                m = sum(b["acc"][f"{L}|M"] for b in half)
                assert S.shape[1] == m0["lora_r"], S.shape
                folds.append((ustat_T(H, S.T, m, m0["accum"], m0["lora_r"]), m0["accum"] * S.T / m))
            used, delta = w0[f"{L}|used_up_proj_B"], m0["delta"]
        res[L] = analyse(folds, *(x.to(dev).double() for x in used), delta)
        print(L, round(time.time() - t0), json.dumps({k: v for k, v in res[L].items() if k != "folds"}), flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

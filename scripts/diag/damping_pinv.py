"""Pseudoinverse view of the Nystrom metric: restrict to the span S of M's eigenvectors with eigenvalue >= c·λ_max(M).

M = the metric the step realizes, metric_vs_truth.applied_form (D^1/2 (I + U'(K'-1)U'ᵀ) D^1/2). For each cutoff c:
  dim S;  ρ_⊥ = tr(P_⊥ T)/tr(T) on the UNDAMPED truth T;
  KL_S(X) = KL(V_Sᵀ T V_S ‖ a V_Sᵀ X V_S) at the best a, for X = M as stored (V_Sᵀ M V_S = diag λ_S) and
  X = damp(M, δ) (diag λ_S/λ_max + δ), on the undamped T (key 'T') and on T̃ = damp(T, δ) (key 'Tt').
Nothing is fitted on T (S and the metrics come from the checkpoint alone), so the merged truth of all blocks is used.
Usage: python scripts/diag/damping_pinv.py {downA|upB} --out results/damping_rescore/pinv_<x>.json
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import ustat_T  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402
from metric_vs_truth import applied_form, used_dense  # noqa: E402
from mlp_wide_structure import _depth_T, load_acc, truth  # noqa: E402
from structure_kl import damp, logdet  # noqa: E402

CUTS = (1e-6, 1e-5, 1e-4, 1e-3)
ACC1125 = "/mnt/ceph/users/nghosh/dside_kl_fit/_step1125.pt,/mnt/ceph/users/nghosh/dside_kl_fit/b2__step1125.pt"


def kl_diag_model(TS, lam):
    """KL(TS ‖ a diag(lam)) at the best a; TS s x s SPD."""
    s = TS.shape[0]
    try:
        ld = logdet(TS)
    except torch.linalg.LinAlgError:
        return float("nan")
    tr = (TS.diagonal() / lam).sum()
    return 0.5 * (s * torch.log(tr / s) + lam.log().sum() - ld).item()


def analyse(T, D, U, K, delta):
    T = 0.5 * (T + T.T)
    Up, Kp = applied_form(U, K)
    M = used_dense(D.double(), Up, Kp)
    lam, V = torch.linalg.eigh(0.5 * (M + M.T))
    lmax = lam[-1]
    Tt = damp(T, delta)
    trT = T.diagonal().sum()
    out = {"d": T.shape[0], "lam_min_over_max": (lam[0] / lmax).item()}
    for c in CUTS:
        sel = lam >= c * lmax
        VS = V[:, sel]
        ls = lam[sel]
        TS, TtS = VS.T @ T @ VS, VS.T @ Tt @ VS
        perp = (trT - TS.diagonal().sum()) / trT
        out[f"{c:g}"] = dict(dim_S=int(sel.sum()), rho_perp=perp.item(),
                             KL_S_T_asis=kl_diag_model(TS, ls), KL_S_T_damp=kl_diag_model(TS, ls / lmax + delta),
                             KL_S_Tt_asis=kl_diag_model(TtS, ls), KL_S_Tt_damp=kl_diag_model(TtS, ls / lmax + delta))
    # full-space references
    ldt = logdet(Tt)
    out["full_KL_Tt_asis"] = kl_best_scale(Tt, M, ldt)
    out["full_KL_Tt_damp"] = kl_best_scale(Tt, damp(M, delta), ldt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["downA", "upB"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    res = {}
    if a.which == "downA":
        pays, meta = load_acc(ACC1125)
        pair = {(L, m): int(i) for i, (L, m) in meta["names"].items()}
        for L in (3, 11):
            t0 = time.time()
            i = pair[(L, "down_proj")]
            T = truth(pays, meta, i, "A", dev)
            res[L] = analyse(T, *(x.to(dev).double() for x in pays[0]["used"][f"{i}|A"]), meta["delta"])
            print(L, round(time.time() - t0), json.dumps(res[L]), flush=True)
        gp = [torch.load(f"/mnt/ceph/users/nghosh/downA_structure/q2_gather_L15_f{f}.pt", weights_only=False,
                         mmap=True) for f in "AB"]
        H = sum(p["acc"]["H"].to(dev).double() for p in gp)
        S = sum(p["acc"]["S"].to(dev).double() for p in gp)
        T = ustat_T(H, S, sum(p["acc"]["M"] for p in gp), gp[0]["meta"]["accum"], gp[0]["meta"]["lora_r"])
        del H, S
        res[15] = analyse(T, *(x.to(dev).double() for x in gp[0]["extra"]["used_down_A"]), gp[0]["meta"]["delta"])
        print(15, json.dumps(res[15]), flush=True)
    else:
        G = "/mnt/ceph/users/nghosh/mlp_wide_structure"
        bl = [torch.load(f"{G}/depth_d{i}_step1125.pt", weights_only=False, mmap=True) for i in range(6)]
        w0 = next(b for b in bl if b["extra"])["extra"]
        for L in (3, 11, 15):
            T = _depth_T(bl, L, dev)[0]
            res[L] = analyse(T, *(x.to(dev).double() for x in w0[f"{L}|used_up_proj_B"]), bl[0]["meta"]["delta"])
            print(L, json.dumps(res[L]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

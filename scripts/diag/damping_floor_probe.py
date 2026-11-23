"""Where the deployed Nystrom metric's floor sits relative to the score's damping floor δ·λ_max(T), down_A.

Deployed metric (LowRankCurvatureWhitenLoRA, rdinv_variant A): N = D^1/2 (I + U(K-1)Uᵀ) D^1/2, D = (q/q_max + δ)
(CurvatureWhitenLoRA._rdinv), K clamped at 1e-8 at refresh. Score truth T̃ = T/λ_max(T) + δI (structure_kl.damp).
Per layer: λ_max(T), max diag T, λ_max(N), λ_min(N), D_min/D_max, K_min, and the count of N's eigenvalues below
δ·λ_max(N) (the directions damp(N) lifts), vs T's count below δ·λ_max(T).
Usage: python scripts/diag/damping_floor_probe.py --out results/damping_rescore/floor_downA.json
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import ustat_T  # noqa: E402
from metric_vs_truth import used_dense  # noqa: E402
from mlp_wide_structure import load_acc, truth  # noqa: E402

ACC = "/mnt/ceph/users/nghosh/dside_kl_fit/_step1125.pt,/mnt/ceph/users/nghosh/dside_kl_fit/b2__step1125.pt"
G = "/mnt/ceph/users/nghosh/downA_structure"


def stats(T, D, U, K, delta):
    N = used_dense(D, U, K)
    N = 0.5 * (N + N.T)
    eT = torch.linalg.eigvalsh(0.5 * (T + T.T))
    eN = torch.linalg.eigvalsh(N)
    return dict(lam_max_T=eT[-1].item(), maxdiag_T_over_lammax_T=(T.diagonal().max() / eT[-1]).item(),
                T_n_below_delta=int((eT < delta * eT[-1]).sum()),
                N_lam_min_over_lam_max=(eN[0] / eN[-1]).item(), N_n_below_delta=int((eN < delta * eN[-1]).sum()),
                D_min_over_D_max=(D.min() / D.max()).item(), D_n_at_floor=int((D < 2 * delta * D.max()).sum()),
                K_min=K.min().item(), K_n_below_1e_3=int((K < 1e-3).sum()), K_n_at_clamp=int((K < 2e-8).sum()),
                maxdiag_N_over_lammax_N=(N.diagonal().max() / eN[-1]).item(), d=T.shape[0], delta=delta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    pays, meta = load_acc(ACC)
    pair = {(L, m): int(i) for i, (L, m) in meta["names"].items()}
    out = {}
    for L in (3, 11):
        i = pair[(L, "down_proj")]
        T = truth(pays, meta, i, "A", dev)
        out[L] = stats(T, *(x.to(dev).double() for x in pays[0]["used"][f"{i}|A"]), meta["delta"])
        print(L, json.dumps(out[L]), flush=True)
    gp = [torch.load(f"{G}/q2_gather_L15_f{f}.pt", weights_only=False, mmap=True) for f in "AB"]
    H = sum(p["acc"]["H"].to(dev).double() for p in gp)
    S = sum(p["acc"]["S"].to(dev).double() for p in gp)
    M = sum(p["acc"]["M"] for p in gp)
    T = ustat_T(H, S, M, gp[0]["meta"]["accum"], gp[0]["meta"]["lora_r"])
    out[15] = stats(T, *(x.to(dev).double() for x in gp[0]["extra"]["used_down_A"]), gp[0]["meta"]["delta"])
    print(15, json.dumps(out[15]), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

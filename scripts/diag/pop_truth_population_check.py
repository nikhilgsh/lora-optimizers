"""Is the truth's population the training stream's population?

The truth passes and the estimator test read CONTIGUOUS blocks of the train split (rows 300000-322048 in stored order);
training reads a shuffle of the whole split. If the stored order has locality, T* from those blocks is the second
moment of a neighbourhood, not of the training distribution. Test with statistics that are LINEAR in the batch second
moment (so a handful of batches estimates them without bias): with V_k the top-k eigenvectors of one truth pass (at
polon's diagonal D_t, undamped) and C_1 that pass's matrix,
    s_k(batches) = Σ_b tr(V_kᵀ C_b V_k) / Σ_b tr(C_b),      a(batches) = Σ_b tr(C_b C_1) / (Σ_b tr(C_b) ‖C_1‖_F),
C_b = D_t^-1/2 Z_bᵀZ_b D_t^-1/2, evaluated on (i) the OTHER truth pass (what a draw from the truth's population gives),
(ii) the estimator test's 128 batches at θ_t (contiguous rows 320000+; with the spread of 8-batch means), (iii) the
captured TRAINING rows of the steps around t (the row block of step u is the gradient at θ_{u-1}; step t+1 is exactly
at θ_t). (iii) below (i)-(ii) by more than the 8-batch spread = the training stream sees a different population
(data locality) or the metric moves within the window.

    python scripts/diag/pop_truth_population_check.py --step 200 --out results/pop_truth_early/popcheck200.json
"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
import pop_truth_early as P  # noqa: E402
from dmm_leftover import eig_desc  # noqa: E402


def stats(Zs, V, C1, isq, ks):
    """Zs (n, r, d) raw rows -> per-batch (tr C_b, {k: tr(V_kᵀ C_b V_k)}, tr(C_b C_1))."""
    out = []
    for Z in Zs:
        Zw = Z.to(isq.device, P.DT) * isq
        ZV = Zw @ V
        out.append([Zw.square().sum().item()] + [ZV[:, :k].square().sum().item() for k in ks]
                   + [((Zw @ C1) * Zw).sum().item()])
    return torch.tensor(out, dtype=torch.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--sides", default="3.up_proj.B,3.gate_proj.B,3.q_proj.A,3.q_proj.B,3.v_proj.B")
    ap.add_argument("--rows", default=P.ROWS)
    ap.add_argument("--truth", default=P.TRUTH)
    ap.add_argument("--est", default="/mnt/ceph/users/nghosh/dside_kl_fit/early_est_b16")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    ks = (8, 32, 256)
    t = a.step
    Gall = torch.load(os.path.join(a.est, f"step{t}", "batch_rows.pt"), map_location="cpu", weights_only=False, mmap=True)
    res = {}
    for spec in a.sides.split(","):
        layer, mod, side = spec.split(".")
        f = torch.load(os.path.join(a.rows, f"rows_{spec}.pt"), map_location="cpu", weights_only=False, mmap=True)
        raw = f["raw"][t - 1].to(dev)
        delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
        isq = (raw / raw.max() + delta).to(P.DT).rsqrt()
        n = f["rows"].shape[0]
        T, _, _ = P.load_truth(a.truth, t, int(layer), mod, side, dev)
        C = {p: T[p] * isq.unsqueeze(1) * isq.unsqueeze(0) for p in ("p1", "p2")}
        del T
        rec = {}
        wins = {"train_t+1": [t + 1], "train_t-3..t+4": list(range(t - 3, t + 5)), "train_t-7..t": list(range(t - 7, t + 1)),
                "train_t-31..t": list(range(t - 31, t + 1)), "train_t-99..t-68": list(range(t - 99, t - 67))}
        acc = {}
        for build, other in (("p1", "p2"), ("p2", "p1")):
            lam, V = eig_desc(C[build].float())
            V = V[:, :max(ks)].to(P.DT)
            C1 = C[build]
            nrm = C1.square().sum().sqrt().item()
            Co = C[other]
            tr_o = Co.diagonal().sum().item()
            ref = [((Co @ V[:, :k]) * V[:, :k]).sum().item() / tr_o for k in ks] + [P.tr2(Co, C1) / tr_o / nrm]
            acc.setdefault("truth_other_pass", []).append(ref)
            E = stats(Gall[spec], V, C1, isq, ks)
            tot = E.sum(0)
            acc.setdefault("est_128", []).append(((tot[1:] / tot[0]) / torch.tensor([1.0] * len(ks) + [nrm])).tolist())
            g8 = E.reshape(16, 8, -1).sum(1)
            r8 = g8[:, 1:] / g8[:, :1] / torch.tensor([1.0] * len(ks) + [nrm])
            acc.setdefault("est_8batch_sd", []).append(r8.std(0).tolist())
            for nm, steps in wins.items():
                steps = [u for u in steps if 1 <= u <= n]
                if not steps:
                    continue
                S = stats(torch.stack([f["rows"][u - 1].float() for u in steps]), V, C1, isq, ks).sum(0)
                acc.setdefault(nm, []).append(((S[1:] / S[0]) / torch.tensor([1.0] * len(ks) + [nrm])).tolist())
            del V
        for nm, v in acc.items():
            rec[nm] = [sum(x[j] for x in v) / len(v) for j in range(len(ks) + 1)]
        res[spec] = rec
        print(f"## {spec} step {t}: share of the batch second moment inside the truth's top-k span (k = {ks}) and "
              f"alignment a with the truth")
        for nm, v in rec.items():
            print(f"  {nm:20s} " + " ".join(f"{x:7.4f}" for x in v), flush=True)
        del C
        torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(step=t, ks=ks, sides=res), open(a.out, "w"), indent=1)
    print("POPCHECK_OK", a.out)


if __name__ == "__main__":
    main()

"""How fast the oi tracker's d-side statistics change over training (adiabaticity check).

Per checkpoint, pair, side s (A: d = d_in, q = pair_state Q; B: d = d_out, q = P), read as the optimizer stores them
(`lora_playground/applied_metric.py` / optim.py `_oi_observe`):
  trT    = Σ_j q_j                      (q: the d-side diagonal of the weight-gradient second moment, raw units)
  ell    = lroil_s                      (the tracker's PPCA level, whitened coordinates)
  K      = lroiK_s (k = 256)            (tracked eigenvalues, whitened coordinates); K1 = max K, K16 = mean of top 16
  U      = lroiU_s (d x k)              stored in the whitening wh = lroiW_s (rebase: re-expressed each sketch)
Between two checkpoints t0 < t1:
  dln_X  = ln X(t1) - ln X(t0) for X in trT, ell, K1, K16, sumK
  qshape = rms_j of (Δ ln q_j - mean_j Δ ln q_j)  (change of the diagonal's shape, which sets Dinv = rdinv(q))
  rot_k  = 1 - mean_i cos² θ_i, θ the principal angles between span U_top-k(t0) and span U_top-k(t1) mapped into
           t0's whitening (U(t1) ⊙ wh(t0)/wh(t1), re-orthonormalized); k = 16 (top by K) and k = 256 (all tracked).
           rot_raw_k: the same without the coordinate map (stored coordinates). Random reference: 1 - k/d.
usage: python results/early_stats/measure.py   (writes results/early_stats/raw.json)
"""
import json
import os
import re
import sys
import time

import torch

from lora_playground.applied_metric import ORDER, Checkpoint

torch.set_num_threads(int(os.environ.get("NT", "16")))
O = os.path.dirname(os.path.abspath(__file__))
ARMS = ["lin_cand_lr0.12", "lin_cand_l1_lr0.12"]
EARLY = list(range(250, 2001, 250))
LATE = [4500, 6000, 7500, 8500]
KTOPS = (16, 256)


def path(arm, st):
    if st <= 2000:
        return f"/mnt/ceph/users/nghosh/lora_ckpt/long_pair/{arm}/ckpt_step{st}"
    return f"/mnt/ceph/users/nghosh/lora_ckpt/sharpen_decay/{arm}/keep/ckpt_step{st}"


def extract(ck):
    out = []
    for i in range(len(ck.ps)):
        st = ck.ps[i]
        row = {}
        for s in ("A", "B"):
            q = st["Q" if s == "A" else "P"].float()
            K = st[f"lroiK_{s}"].float()
            order = K.argsort(descending=True)
            U = st[f"lroiU_{s}"].float()[:, order]
            row[s] = {"q": q, "K": K[order], "l": st[f"lroil_{s}"].float().item(), "U": U,
                      "W": st[f"lroiW_{s}"].float()}
        out.append(row)
    return out


def orth(X):
    Q, _ = torch.linalg.qr(X)
    return Q


def rot(U0, U1):
    c = torch.linalg.svdvals(U0.T @ U1)
    return (1.0 - c.square().mean()).item()


def compare(a, b):
    """Per-side change between states a (t0) and b (t1)."""
    r = {}
    r["dln_trT"] = (b["q"].sum() / a["q"].sum()).log().item()
    r["dln_ell"] = torch.tensor(b["l"] / a["l"]).log().item()
    r["dln_K1"] = (b["K"][0] / a["K"][0]).log().item()
    r["dln_K16"] = (b["K"][:16].mean() / a["K"][:16].mean()).log().item()
    r["dln_sumK"] = (b["K"].sum() / a["K"].sum()).log().item()
    fl = 1e-12 * torch.maximum(a["q"].max(), b["q"].max())
    dq = (b["q"] + fl).log() - (a["q"] + fl).log()
    r["qshape"] = (dq - dq.mean()).square().mean().sqrt().item()
    sc = a["W"] / b["W"].clamp_min(1e-300)
    ok = (a["W"].max() > 0) and (b["W"].max() > 0)
    for k in KTOPS:
        k_ = min(k, a["U"].shape[1])
        U0 = orth(a["U"][:, :k_])
        U1 = orth(b["U"][:, :k_])
        r[f"rot_raw_{k}"] = rot(U0, U1)
        U1m = orth(sc[:, None] * b["U"][:, :k_]) if ok else U1
        r[f"rot_{k}"] = rot(U0, U1m)
    return r


def main():
    arm = sys.argv[1]
    out = os.path.join(O, f"raw_{arm}.json")
    res = {"pairs": {}, "states": {}, "names": None}
    steps = EARLY + LATE
    keep, prev = {}, None
    for st in steps:
        t = time.time()
        ck = Checkpoint(path(arm, st))
        assert ck.step == st and not ck.main_diag, (ck.path, ck.step, ck.main_diag)
        cur = extract(ck)
        if res["names"] is None:
            res["names"] = [f"{L}.{m}" for L in range(len(ck.ps) // 7) for m in ORDER]
        del ck
        res["states"][f"{arm}|{st}"] = [{s: {"trT": p[s]["q"].sum().item(), "ell": p[s]["l"],
                                              "K1": p[s]["K"][0].item(), "K16": p[s]["K"][:16].mean().item(),
                                              "sumK": p[s]["K"].sum().item(), "d": p[s]["q"].numel(),
                                              "k": p[s]["K"].numel()} for s in ("A", "B")} for p in cur]
        bases = [(prev[0], prev[1])] if prev else []
        bases += [(b, keep[b]) for b in (250, 1000) if b in keep and st <= 2000 and (not prev or b != prev[0])]
        for t0, s0 in bases:
            res["pairs"][f"{arm}|{t0}|{st}"] = [{s: compare(s0[i][s], cur[i][s]) for s in ("A", "B")}
                                                for i in range(len(cur))]
        if st in (250, 1000):
            keep[st] = cur
        prev = (st, cur)
        json.dump(res, open(out, "w"))
        print(f"{arm} {st} done {time.time() - t:.1f}s ({len(bases)} comparisons)", flush=True)
    print("WROTE", out)


if __name__ == "__main__":
    main()

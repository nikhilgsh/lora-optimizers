"""Offline check of --lowrank_floor_pq_every N: does a phase-subsampled window move the prequential selector's c?

Input: scripts/diag/ridge_preq_gather.py's file (per pair side H_0, H_1 = Σ X_sᵀX_s over the even / odd steps of a
frozen n-step stream, and the stored metric D, U, K). H_0 and H_1 are the two phase subsamples at N = 2 of the pooled
window H = H_0 + H_1, each with about n/2 samples. The deployed rule (LowRankCurvatureWhitenLoRA._pq_select) reads a
window only through r1 = a2/a1 and r2 = a3/a1, a_j = tr(M_c0^-j H); a_j is linear in H, so averaged over the N phases
the subsampled window's a_j is a_j(H)/N and the ratios are unbiased to first order. This script measures the
remaining finite-sample spread: per side, the exact Newton trajectory (same rule, same clip, dense fp64 eigh of M0,
offline only) over n_win windows from a start c, with every window equal to
  pooled  H (n samples; the N = 1 reference),
  h0, h1  one phase alone (n/2 samples, the N = 2 subsample of each phase),
  alt     h0, h1, h0, ... (consecutive windows taking alternate phases),
and reports the final c of each, log10(c / c_pooled), and the held-out regret ½(J_pooled(c) - min J_pooled) in nats
per row. The production window at N = 10 has 20 samples per 200-step refresh period, so windows of n/2 = 12-13
samples are a harsher subsample than production.
Usage:
  python scripts/diag/pq_subsample_check.py --gather /mnt/ceph/users/$USER/ridge_preq/H_1125.pt \
      --out results/damping_rescore/pq_subsample_check_1125.json
"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from metric_vs_truth import applied_form, used_dense  # noqa: E402
from ridge_preq_check import CNUM, LN10, minimize_log  # noqa: E402


def newton(mu, a_seq, c_start, n_win, d):
    """The deployed one-Newton-step-per-window rule in x = log c on exact window moments (see ridge_preq_check)."""
    c0, traj = c_start, [c_start]
    for it in range(n_win):
        a = a_seq[it % len(a_seq)]
        y = 1.0 / (mu + c0)
        T, T1, T2 = (a * y).sum().item(), -(a * y * y).sum().item(), 2 * (a * y ** 3).sum().item()
        l1, l2 = y.sum().item(), -(y * y).sum().item()
        g = l1 + d * T1 / T
        gp = l2 + d * (T2 / T - (T1 / T) ** 2)
        Jx, Jxx = c0 * g, c0 * g + c0 * c0 * gp
        dx = -Jx / Jxx if Jxx > 0 else -math.copysign(LN10, Jx)
        dx = max(-LN10, min(LN10, dx))
        c0 = max(math.exp(math.log(c0) + dx), CNUM)
        traj.append(c0)
    return traj


def side(D, U, K, delta, Hs, starts, n_win, dev):
    D0 = (D.double() - delta).clamp_min(0).to(dev)
    d = D0.shape[0]
    if U is not None:
        Up, Kp = applied_form(U.to(dev), K.to(dev))
        M0 = used_dense(D0, Up, Kp)
    else:
        M0 = torch.diag(D0)
    mu, V = torch.linalg.eigh(0.5 * (M0 + M0.T))
    del M0
    mu = mu.clamp_min(0)
    A = [((H.to(dev).double() @ V) * V).sum(0).clamp_min(0) for H in Hs]
    del V
    P = A[0] + A[1]

    def J(x):
        c = math.exp(x)
        return torch.log(mu + c).sum().item() + d * math.log((P / (mu + c)).sum().item() / d)
    lmax = mu[-1].item()
    xstar, Jstar = minimize_log(J, math.log(lmax * 1e-12), math.log(lmax * 1e3))
    res = dict(d=d, cstar_pooled=math.exp(xstar))
    for sn, cs in starts.items():
        cp = None
        for mode, seq in (("pooled", [P]), ("h0", [A[0]]), ("h1", [A[1]]), ("alt", [A[0], A[1]])):
            traj = newton(mu, seq, cs, n_win, d)
            c = traj[-1]
            cp = c if mode == "pooled" else cp
            res[f"{sn}_{mode}_c"] = c
            res[f"{sn}_{mode}_log10_vs_pooled"] = math.log10(c / cp)
            res[f"{sn}_{mode}_regret"] = 0.5 * (J(math.log(c)) - Jstar)
            res[f"{sn}_{mode}_traj"] = traj
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gather", required=True)
    ap.add_argument("--n_win", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    g = torch.load(a.gather, weights_only=False, mmap=True)
    meta = g["meta"]
    rows = []
    keys = sorted(g["stored"].keys(), key=lambda k: (int(k.split("|")[0]), k.split("|")[1]))
    for key in keys:
        i, s = int(key.split("|")[0]), key.split("|")[1]
        D, U, K = g["stored"][key]
        Hs = [g["H"][f"{i}|{s}|{h}"] for h in (0, 1)]
        r = side(D, U, K, meta["delta"], Hs, {"d1e-4": meta["delta"], "cnum": CNUM}, a.n_win, dev)
        r.update(pair=i, side=s, layer=meta["names"][i][0], module=meta["names"][i][1])
        rows.append(r)
        print(json.dumps({k: v for k, v in r.items() if not k.endswith("_traj")}), flush=True)
    summ = {}
    for sn in ("d1e-4", "cnum"):
        for mode in ("h0", "h1", "alt"):
            dl = [abs(r[f"{sn}_{mode}_log10_vs_pooled"]) for r in rows]
            dr = [r[f"{sn}_{mode}_regret"] - r[f"{sn}_pooled_regret"] for r in rows]
            summ[f"{sn}_{mode}"] = dict(
                median_abs_log10=sorted(dl)[len(dl) // 2], max_abs_log10=max(dl),
                n_within_0p05_decade=sum(x <= 0.05 for x in dl), n=len(dl),
                sum_extra_regret_nats=sum(dr), max_extra_regret_nats=max(dr))
        # "in expectation": the phase-averaged log c (mean over h0, h1) against the pooled window's
        ph = [0.5 * (r[f"{sn}_h0_log10_vs_pooled"] + r[f"{sn}_h1_log10_vs_pooled"]) for r in rows]
        summ[f"{sn}_phase_mean"] = dict(median_abs_log10=sorted(abs(x) for x in ph)[len(ph) // 2],
                                        max_abs_log10=max(abs(x) for x in ph), mean_log10=sum(ph) / len(ph))
    print(json.dumps({"summary": summ}, indent=1))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(meta={k: v for k, v in meta.items() if k not in ("names", "gnorms")}, summary=summ, rows=rows),
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

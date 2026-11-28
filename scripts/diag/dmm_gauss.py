"""Is a Gaussian (Wishart) sampling model the right size for the dense d-side reference's optimism? Monte Carlo test.

Real side (five interleaved step streams, as scripts/diag/dmm_oracle.py; stream 0 fits, streams 1-4 are held out), at
--steps, for the candidates diag (stream 0's damped diagonal), exact top-k of C0 (K = λ, level 1) and dense C0:
  J0 (in-sample, against C0), J× (cross form, mean over the stream pairs (1,2) and (3,4)), optimism = J× - J0,
  and the inflation λ_i / s_i of the top sample eigenvalues (s_i = u_iᵀ C̄ u_i, C̄ = mean of the held-out streams).
Gaussian model: population P = C̄ - δ D0^-1 (the held-out mean without the damping term, clamped PSD), a sample
S = δ D0^-1 + P^1/2 (GᵀG / n) P^1/2 with n i.i.d. Gaussian rows, the same candidates refitted on S (diagonal of S;
exact top-k of S whitened by its own diagonal; dense S), in-sample J against S and population J against C̄ (exact),
for n = the measured n_eff of that side and step (results/dmm_replay/oracle_<side>.json) and n = the nominal row
count; --draws draws each. C̄ is itself a noisy estimate of the population (4 x n_eff rows): the model's population is
spikier than the truth, which if anything raises its predicted optimism.
Also, for the real stream 0: how much of each top sample eigenvalue λ_i comes from single steps
(c_j = w_j ‖Zw_j u_i‖², max_j c_j / Σ c_j and the participation (Σc)² / Σc² in steps), and per step the share of its
energy in its own top direction.

    python scripts/diag/dmm_gauss.py --side 3.up_proj.B --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_cross import Cross, dense_cross, diag_cross  # noqa: E402
from dmm_heldout import Basis, jt_dense64, metric, whiten  # noqa: E402
from dmm_leftover import eig_desc  # noqa: E402
from dmm_replay import ROWS  # noqa: E402

NS = 5
IDX = [0, 1, 3, 7, 15, 31, 47, 63, 95, 127, 191, 255]


def topk_in_sample(lam, k, d):
    lb = lam[k:].double()
    return (1.0 - (k + lb.sum()) / (d * (k + lb.square().sum())).sqrt()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="130,200")
    ap.add_argument("--neff_from", default="results/dmm_replay")
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows = f["rows"].to(dev)
    n, r, d = rows.shape
    cb = f["curvature_beta"]
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    k = max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    orc = json.load(open(os.path.join(a.neff_from, f"oracle_{a.side}.json")))
    neff = {x["step"]: x["neff"] for x in orc["rows"]}
    idx = [i for i in IDX if i < k]
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    upd0 = []
    out = dict(side=a.side, d=d, k=k, rows=[])
    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s == 0:
            upd0.append(t)
        if t not in steps:
            continue
        D0 = metric(T[0], delta).diagonal().clone()
        C = [whiten(metric(x, delta), D0) for x in T]
        Cbar = 0.25 * (C[1] + C[2] + C[3] + C[4])
        lam, V = eig_desc(C[0])
        Vk, lk = V[:, :k].clone(), lam[:k]
        del V
        pairs = ((C[1], C[2]), (C[3], C[4]))
        mean2 = lambda fn: 0.5 * (fn(*pairs[0]) + fn(*pairs[1]))
        real = dict(diag=dict(J0=(1.0 - (d / C[0].double().square().sum()).sqrt() * C[0].diagonal().sum().double() / d).item(),
                              Jx=mean2(diag_cross)),
                    topk=dict(J0=topk_in_sample(lam, k, d), Jx=mean2(lambda x, y: Cross(x, y, Vk).J(1.0 / lk, 1.0)[0])),
                    dense=dict(J0=0.0, Jx=mean2(lambda x, y: dense_cross(C[0], x, y))))
        s_pop = ((Cbar @ Vk) * Vk).sum(0)
        real["infl"] = [(lk[i] / s_pop[i]).item() for i in idx]
        # single-step composition of the top sample eigenvalues (stream 0)
        isq = D0.rsqrt()
        tau = T[0].diagonal().amax().item()
        wts = [(1.0 - b) * b ** j / tau for j in range(len(upd0))]
        cj, top1 = [], []
        for w, s_ in zip(wts, reversed(upd0)):
            Zw = rows[s_ - 1].float() / math.sqrt(r) * isq
            cj.append(w * (Zw @ Vk[:, idx]).square().sum(0))
            sv = torch.linalg.svdvals(Zw)
            top1.append((sv[0] ** 2 / sv.square().sum()).item())
        cj = torch.stack(cj)                                      # (steps, len(idx))
        real["step_max_share"] = (cj.amax(0) / cj.sum(0)).tolist()
        real["step_participation"] = (cj.sum(0) ** 2 / cj.square().sum(0)).tolist()
        real["step_top1_share_med"] = float(torch.tensor(top1).median())
        real["n_updates"] = len(upd0)
        # Gaussian model
        dmp = delta / D0                                          # the damping term δ D0^-1 (diagonal) in D0's coordinates
        P = Cbar.clone()
        P.diagonal().sub_(dmp)
        ev, Q = torch.linalg.eigh(P.double() if d <= 2048 else P)
        Ph = ((Q * ev.clamp_min(0).sqrt()) @ Q.T).float()
        del Q, P
        model = {}
        for tag, nn in (("neff", max(int(round(neff[t]["rows"])), 2)), ("nominal", int(round(neff[t]["nominal_rows"])))):
            acc = []
            for _ in range(a.draws):
                X = torch.randn(nn, d, generator=gen, device=dev) @ Ph
                S = (X.T @ X) / nn
                del X
                S.diagonal().add_(dmp)
                ds = S.diagonal().clone()
                Sw, Cw = whiten(S, ds), whiten(Cbar, ds)
                ls, Vs = eig_desc(Sw)
                Us, lsk = Vs[:, :k].clone(), ls[:k]
                del Vs
                B = Basis(Cw, Us)
                sp = ((Cw @ Us) * Us).sum(0)
                acc.append(dict(diag=((1.0 - (d / Sw.double().square().sum()).sqrt()).item(),
                                      (1.0 - Cw.diagonal().sum().double() / (d * Cw.double().square().sum()).sqrt()).item()),
                                topk=(topk_in_sample(ls, k, d), B.J(1.0 / lsk, 1.0)[0]),
                                dense=(0.0, jt_dense64(S, Cbar)),
                                infl=[(lsk[i] / sp[i]).item() for i in idx]))
                del S, Sw, Cw, B
            model[tag] = dict(n=nn, **{c: dict(J0=sum(x[c][0] for x in acc) / len(acc),
                                               Jpop=sum(x[c][1] for x in acc) / len(acc)) for c in ("diag", "topk", "dense")},
                              infl=[sum(x["infl"][j] for x in acc) / len(acc) for j in range(len(idx))],
                              spread=max(abs(acc[0][c][1] - acc[-1][c][1]) for c in ("topk", "dense")))
        out["rows"].append(dict(step=t, idx=idx, real=real, model=model))
        del C, Cbar, Ph
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    F = lambda v: f"{v:6.3f}"
    print(f"## {a.side} d={d} k={k}")
    for x in out["rows"]:
        R, M = x["real"], x["model"]
        print(f"step {x['step']}: candidate | measured J0, J×, optimism | Gaussian n_eff={M['neff']['n']}: J0, J pop, optimism | Gaussian nominal n={M['nominal']['n']}: J0, J pop, optimism")
        for c in ("diag", "topk", "dense"):
            print(f"  {c:>5} | {F(R[c]['J0'])} {F(R[c]['Jx'])} {F(R[c]['Jx'] - R[c]['J0'])} | "
                  + " | ".join(f"{F(M[g][c]['J0'])} {F(M[g][c]['Jpop'])} {F(M[g][c]['Jpop'] - M[g][c]['J0'])}" for g in ("neff", "nominal")))
        print("  inflation λ_i / s_i:  i      | " + " ".join(f"{i:6d}" for i in x["idx"]))
        print("    measured                   | " + " ".join(f"{v:6.2f}" for v in R["infl"]))
        print("    Gaussian at n_eff          | " + " ".join(f"{v:6.2f}" for v in M["neff"]["infl"]))
        print("    Gaussian at nominal n      | " + " ".join(f"{v:6.2f}" for v in M["nominal"]["infl"]))
        print("    largest single step's share| " + " ".join(f"{v:6.2f}" for v in R["step_max_share"]))
        print("    participation in steps     | " + " ".join(f"{v:6.1f}" for v in R["step_participation"])
              + f"   (of {R['n_updates']} updates; a step's own top direction holds a median {R['step_top1_share_med']:.2f} of its energy)")
        print(f"    (draw-to-draw spread of the model's population J: {M['neff']['spread']:.3f} at n_eff, {M['nominal']['spread']:.3f} at nominal)")
    print(f"DMM_GAUSS_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

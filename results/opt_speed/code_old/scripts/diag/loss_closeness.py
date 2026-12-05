"""Closeness of a d-side metric to the dense one measured by expected one-step loss decrease, not step cosine.

For a step rule Δ(M; Q) = msign(M Q^-1/2) Q^-1/2, polon's merged Frobenius rule (optim.py merged_fro_step) applies
the unit-Frobenius direction u = Δ/‖Δ‖_F times a scheduled lr tuned once per arm. Under the quadratic model with
Hessian H = T̃ (the damped reference, T ≈ Gauss-Newton; one side, r side identity) the expected decrease at the tuned lr is
    𝒟(Q) = (E_M <ḡ, u(M; Q)>)² / (2 E_M ‖u(M; Q)‖²_T̃),
and J_loss(Q̂) = 1 - 𝒟(Q̂) / 𝒟(T̃): the fraction of the dense step's expected decrease that Q̂ loses.
Momenta: (syn) M = a ḡ + b G Σ^1/2, Σ = T - ḡᵀḡ/r, G iid N(0,1), a / b from the momentum-signal model (measured a per
side, b² = 0.0706 for the cw_nesterov vector), ḡ = mean of the two truth passes; (real) the recorded window momenta with
<ḡ, Δ> cross-fitted against truth pass 1 (independent of the momenta). Reported next to the T-weighted step error J_T of
the same candidates (metric_oracle.candidate_forms), with the per-side Spearman between the two rankings.

    python scripts/diag/loss_closeness.py --moms m.pt --acc a.pt,b.pt --signal_dir results/oracle_window --out <json>
"""
import argparse
import json
import os
import sys

import torch

from lora_playground.metric_oracle import candidate_forms, cos_err, dense_step, lowrank_step, sym_pow

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from head_block_score import truth  # noqa: E402


def spearman(x, y):
    rx = torch.tensor(x).argsort().argsort().double()
    ry = torch.tensor(y).argsort().argsort().double()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return (rx * ry).sum().item() / (rx.norm() * ry.norm()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--signal_dir", required=True)
    ap.add_argument("--draws", type=int, default=64)
    ap.add_argument("--b2", type=float, default=0.0706)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev, dt = torch.device("cuda"), torch.float32
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    moms, fixed, names = mm["moms"], mm["fixed"], mm["names"]
    pays = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")]
    assert len(pays) == 2
    a_meas = {}
    for L in (3, 11):
        f = os.path.join(a.signal_dir, f"momentum_signal_step8000_L{L}.json")
        if os.path.exists(f):
            d_ = json.load(open(f))
            for r_ in (d_ if isinstance(d_, list) else d_.get("rows", [])):
                v = r_.get("a_meas")
                if isinstance(v, (int, float)):
                    a_meas[(r_["layer"], r_["module"], r_["side"])] = float(v)
    win = sorted({o for o, _, _ in moms})[1:]
    gen = torch.Generator(device=dev).manual_seed(0)
    rows = []
    for i, (L, mod) in sorted(names.items()):
        if a.layer is not None and L != a.layer:
            continue
        for side in "AB":
            fx = fixed[(i, side)]
            D, q, U, K = (fx[x].to(dev) for x in ("D", "q", "U", "K"))
            A_ = torch.stack([q, torch.ones_like(q)], 1)
            ca, cb = torch.linalg.lstsq(A_, D.unsqueeze(1)).solution.squeeze(1).tolist()
            d = D.numel()
            (T1, G1), (T2, G2) = (truth(p, i, side, dev) for p in pays)
            orient = lambda G: G if G.shape[-1] == d else G.T
            G1, G2 = orient(G1).double(), orient(G2).double()
            r = G1.shape[0]
            T = 0.5 * (T1 + T2)
            gbar = 0.5 * (G1 + G2)
            Tt = (ca * T + cb * torch.eye(d, dtype=torch.float64, device=dev)).to(dt)
            Sig = T - gbar.T @ gbar / r
            w, V = torch.linalg.eigh(0.5 * (Sig + Sig.T))
            Sh = ((V * w.clamp_min(0).sqrt()) @ V.T).to(dt)
            av = a_meas.get((L, mod, side), 0.25)
            Ms = torch.stack([moms[(o, i, side)] for o in win]).to(dev, dt)
            Tis = sym_pow(Tt, -0.5)
            refs = dense_step(Ms, Tis)
            forms, _, _, _, _ = candidate_forms(Tt, D.to(dt), U.to(dt), K.to(dt), Ms, refs)
            Msyn = av * gbar.to(dt)[None] + a.b2 ** 0.5 * torch.randn(a.draws, r, d, dtype=dt, device=dev, generator=gen) @ Sh
            g_syn, g_real = gbar.to(dt), G1.to(dt)
            def decr(steps, g):
                steps = steps / steps.norm(dim=(-2, -1), keepdim=True)          # the merged rule's unit direction
                num = (steps * g).sum((-2, -1)).mean()
                den = ((steps @ Tt) * steps).sum((-2, -1)).mean()
                return (num.clamp_min(0) ** 2 / (2 * den)).item()
            rules = {**{n: (lambda M, f=f: lowrank_step(M, *f)) for n, f in forms.items()}, "dense": lambda M: dense_step(M, Tis)}
            res = {}
            for n, fn in rules.items():
                s_syn, s_real = fn(Msyn), fn(Ms)
                res[n] = dict(D_syn=decr(s_syn, g_syn), D_real=decr(s_real, g_real),
                              J_T=0.0 if n == "dense" else cos_err(s_real, dense_step(Ms, Tis), Tt).mean().item())
            for n in res:
                res[n]["Jloss_syn"] = 1 - res[n]["D_syn"] / res["dense"]["D_syn"]
                res[n]["Jloss_real"] = 1 - res[n]["D_real"] / res["dense"]["D_real"] if res["dense"]["D_real"] > 0 else float("nan")
            names_c = [n for n in res if n != "dense"]
            row = dict(layer=L, module=mod, side=side, d=d, a=av, cand=res,
                       rho_syn=spearman([res[n]["J_T"] for n in names_c], [res[n]["Jloss_syn"] for n in names_c]),
                       rho_real=spearman([res[n]["J_T"] for n in names_c], [res[n]["Jloss_real"] for n in names_c]))
            rows.append(row)
            print(json.dumps(dict(side=f"{L}.{mod}.{side}", d=d, a=round(av, 3), rho_syn=round(row["rho_syn"], 2),
                                  rho_real=round(row["rho_real"], 2),
                                  **{n: (round(v["J_T"], 3), round(v["Jloss_syn"], 3), round(v["Jloss_real"], 3)) for n, v in res.items()})),
                  flush=True)
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump(rows, open(a.out, "w"), indent=1)
    print(f"LOSS_CLOSENESS_OK rows {len(rows)}", flush=True)


if __name__ == "__main__":
    main()

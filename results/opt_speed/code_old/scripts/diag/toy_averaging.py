"""Does iterate averaging close the strong conditioner's short-horizon deficit in the linearized-polar toy?
Same problem/optimizer as scripts/diag/toy_short_horizon.py (p in {0, 1/2}, paired seeds, mu = om = 0.9, linear
decay to 0). Estimators of the final weights:
  last   : last iterate
  bema_* : BEMA exactly as lora_playground/bema.py (Block & Zhang arXiv 2508.00180 Alg. 1): theta_0 = initial weights,
           burn-in tau = 0; at steps t (1-indexed, after the step) with t % phi == 0: beta_t = (rho+gamma t)^-kappa,
           alpha_t = (rho+gamma t)^-eta, mu_EMA <- (1-beta_t) mu_EMA + beta_t theta_t,
           mu_hat = alpha_t (theta_t - theta_0) + mu_EMA; kappa 0.5, eta 0.2, gamma 1, rho 10.
           phi = 400 (train.py default, literal steps), phi = 400*T/1125 (same fraction of the run as phi=400 at the LLM's
           1125-step batch-128 run), phi = 10.
  ema_h* : bias-corrected EMA over the whole run with half-life h = 5% / 20% of T (as lora_playground/weight_ema.py).

    python scripts/diag/toy_averaging.py --out results/toy_short_horizon
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling diag scripts, not an installed package
from toy_short_horizon import setup, direction_fast, binsum, tuned, DT   # noqa: E402

torch.set_num_threads(4)
KAPPA, ETA_B, GAMMA, RHO = 0.5, 0.2, 1.0, 10.0
PLAN = {256: (128, 512), 1024: (8, 128), 4096: (32, 128), 16384: (8,)}


def run(pb, T, Bs, etas, mu, om, S, c0, gen):
    P, nB, E = 2, len(Bs), len(etas)
    shape = (P, nB, E, S) + tuple(pb["W0"].shape)
    W = pb["W0"].expand(shape).clone()
    W0 = W.clone()
    m = torch.zeros_like(W)
    L, R = pb["L"][:, None, None, None], pb["R"][:, None, None, None]
    Bt = torch.tensor(Bs, dtype=DT).reshape(1, nB, 1, 1, 1, 1, 1)
    et = etas.reshape(1, 1, E, 1, 1, 1, 1)
    phis = {"bema_phi400": 400, "bema_phiLLM": max(1, round(400*T/1125)), "bema_phi10": 10}
    bema = {k: dict(ema=W0.clone(), hat=W0.clone(), n=0) for k in phis}
    hl = {"ema_h5": 0.05*T, "ema_h20": 0.2*T}
    ema = {k: dict(acc=torch.zeros_like(W), b=1 - 2**(-1/h), w=0.0) for k, h in hl.items()}
    for t0 in range(T):
        f = 1 - t0/T
        Z = torch.randn((1, 1, 1, S) + tuple(pb["W0"].shape), generator=gen, dtype=DT)
        g = pb["Gr"] @ W @ pb["Gd"] + torch.sqrt(c0/Bt)*Z
        m = mu*m + (1 - mu)*g
        q = om*m + (1 - om)*g
        W = W - et*f*direction_fast(q, L, R, pb["r"])
        t = t0 + 1                                       # 1-indexed step, as train.py calls bema.update(step)
        for k, phi in phis.items():
            if t % phi == 0:
                x = RHO + GAMMA*t
                beta, alpha = x**(-KAPPA), x**(-ETA_B)
                st = bema[k]
                st["ema"].mul_(1 - beta).add_(W, alpha=beta)
                st["hat"] = alpha*(W - W0) + st["ema"]
                st["n"] += 1
        for st in ema.values():
            st["acc"].mul_(1 - st["b"]).add_(W, alpha=st["b"])
            st["w"] = st["w"]*(1 - st["b"]) + st["b"]
    est = {"last": W}
    for k, st in bema.items():
        est[k] = st["hat"] if st["n"] > 0 else None
    for k, st in ema.items():
        est[k] = st["acc"]/st["w"]
    return est, {k: bema[k]["n"] for k in phis}, phis


def stats(Wf, pb, S):
    z = pb["Ur"].mT @ Wf @ pb["Ud"]
    lam = pb["lam"]
    loss = (0.5*lam*z.pow(2)).sum((-3, -2, -1))                     # (P,nB,E,S)
    mean, var = z.mean(3), z.var(3, unbiased=True)
    bias = binsum(0.5*lam*(mean.pow(2) - var/S), pb["bins"])
    fl = binsum(0.5*lam*var, pb["bins"])
    return loss.mean(-1), bias, fl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/toy_short_horizon")
    ap.add_argument("--S", type=int, default=12)
    a = ap.parse_args()
    pb = setup(4, 8, 32, 2)
    etas = torch.logspace(-2.75, -0.25, 16, dtype=DT)
    rows = []
    for T, Bs in PLAN.items():
        t0 = time.time()
        gen = torch.Generator().manual_seed(1000 + T)              # same seeds as toy_short_horizon's map run
        est, nupd, phis = run(pb, T, list(Bs), etas, 0.9, 0.9, a.S, 1.0, gen)
        st = {k: (stats(v, pb, a.S) if v is not None else None) for k, v in est.items()}
        for pi, p in enumerate((0.0, 0.5)):
            for bi, B in enumerate(Bs):
                k_last = tuned(etas, st["last"][0][pi, bi])[2]
                for name, s in st.items():
                    if s is None:
                        rows.append(dict(T=T, B=B, p=p, est=name, n_updates=nupd.get(name), phi=phis.get(name)))
                        continue
                    Lm = s[0][pi, bi]
                    e_own, l_own, k_own, br_own = tuned(etas, Lm)
                    rows.append(dict(T=T, B=B, N=B*T, p=p, est=name, n_updates=nupd.get(name), phi=phis.get(name),
                                     loss_at_last_lr=Lm[k_last].item(), eta_last=etas[k_last].item(),
                                     loss_own=l_own, eta_own=e_own, bracketed_own=br_own,
                                     bias_at_last_lr=s[1][pi, bi, k_last].tolist(),
                                     fluct_at_last_lr=s[2][pi, bi, k_last].tolist()))
        print(f"T={T} done {time.time() - t0:.1f}s", flush=True)
    json.dump(dict(etas=etas.tolist(), bin_lam=None, rows=rows), open(os.path.join(a.out, "averaging.json"), "w"))


if __name__ == "__main__":
    main()

"""Batch dependence of the strong-conditioner penalty R = L(p=1/2)/L(p=0) at FIXED token budget N, with and without
momentum, in the linearized-polar toy (setup of scripts/diag/toy_short_horizon.py; fixed conditioners, paired seeds,
linear lr decay to 0, lr tuned per arm for the last iterate). Momentum configs (mu, om): (0,0), (0.5,0.5), (0.9,0.9),
(0.9,1) [no Nesterov lookahead], batched as one tensor dimension. Cap proximity: per-mode per-step contraction
a = eta_t * k * lambda (k = regression slope across seeds of the step's mode component on the momentum input's) at
t/T in {0, 0.25}; reported as max over modes / a_crit(mu, om) = 2(1+mu)/(1+mu-2 om mu).

    python scripts/diag/toy_fixedN.py --out results/toy_short_horizon
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling diag scripts, not an installed package
from toy_short_horizon import setup, direction_fast, binsum, tuned, DT, P_IDX   # noqa: E402

torch.set_num_threads(4)
MOM = ((0.0, 0.0), (0.5, 0.5), (0.9, 0.9), (0.9, 1.0))
PLAN = {131072: (8, 32, 128, 512, 2048), 524288: (32, 128, 512, 2048)}   # N=524288, B=8 (T=65536) skipped: cost


def a_crit(mu, om):
    return 2*(1 + mu)/(1 + mu - 2*om*mu)


def run(pb, T, B, etas, S, c0, gen):
    P, M, E = len(P_IDX), len(MOM), len(etas)
    shape = (P, M, E, S) + tuple(pb["W0"].shape)
    W = pb["W0"].expand(shape).clone()
    m = torch.zeros_like(W)
    L, R = pb["L"][:, None, None, None], pb["R"][:, None, None, None]
    mu = torch.tensor([x[0] for x in MOM], dtype=DT).reshape(1, M, 1, 1, 1, 1, 1)
    om = torch.tensor([x[1] for x in MOM], dtype=DT).reshape(1, M, 1, 1, 1, 1, 1)
    et = etas.reshape(1, 1, E, 1, 1, 1, 1)
    Ur, Ud, lam = pb["Ur"], pb["Ud"], pb["lam"]
    cap = {}
    rec = {0: "t0", T//4: "t25"}
    for t in range(T):
        f = 1 - t/T
        Z = torch.randn((1, 1, 1, S) + tuple(pb["W0"].shape), generator=gen, dtype=DT)
        g = pb["Gr"] @ W @ pb["Gd"] + math.sqrt(c0/B)*Z
        m = mu*m + (1 - mu)*g
        q = om*m + (1 - om)*g
        D = direction_fast(q, L, R, pb["r"])
        if t in rec:
            Dz, qz = Ur.mT @ D @ Ud, Ur.mT @ q @ Ud
            k = (Dz*qz).sum(3)/qz.pow(2).sum(3).clamp_min(1e-30)
            a = (et[:, :, :, 0]*f*k*lam).flatten(-3).amax(-1)            # (P,M,E)
            cap[rec[t]] = a
        W = W - et*f*D
    z = Ur.mT @ W @ Ud
    loss = (0.5*lam*z.pow(2)).sum((-3, -2, -1)).mean(-1)                # (P,M,E)
    mean, var = z.mean(3), z.var(3, unbiased=True)
    return loss, binsum(0.5*lam*(mean.pow(2) - var/S), pb["bins"]), binsum(0.5*lam*var, pb["bins"]), cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/toy_short_horizon")
    ap.add_argument("--S", type=int, default=12)
    a = ap.parse_args()
    pb = setup(4, 8, 32, 2)
    etas = torch.logspace(-2.75, 0.25, 19, dtype=DT)
    rows = []
    for N, Bs in PLAN.items():
        for B in Bs:
            T = N//B
            t0 = time.time()
            gen = torch.Generator().manual_seed(2000 + T)
            loss, bias, fl, cap = run(pb, T, B, etas, a.S, 1.0, gen)
            for pi, p in enumerate((0.0, 0.5)):
                for mi, (mu, om) in enumerate(MOM):
                    e, l, k, br = tuned(etas, loss[pi, mi])
                    ac = a_crit(mu, om)
                    rows.append(dict(N=N, B=B, T=T, p=p, mu=mu, om=om, eta=e, loss=l, bracketed=br,
                                     cap0=cap["t0"][pi, mi, k].item()/ac, cap25=cap["t25"][pi, mi, k].item()/ac,
                                     bias=bias[pi, mi, k].tolist(), fluct=fl[pi, mi, k].tolist()))
            print(f"N={N} B={B} T={T} done {time.time() - t0:.1f}s", flush=True)
    json.dump(dict(etas=etas.tolist(), rows=rows), open(os.path.join(a.out, "fixedN.json"), "w"))
    Rw = {(r["N"], r["B"], r["mu"], r["om"], r["p"]): r for r in rows}
    lines = ["# R = L(1/2)/L(0) at the tuned lr, fixed N; cap = max-mode eta_t k lambda / a_crit at t/T = 0 | 0.25 "
             "(p0, p1/2); * = lr optimum at grid edge"]
    for N, Bs in PLAN.items():
        for mu, om in MOM:
            lines.append(f"N={N} mu={mu} om={om}")
            for B in Bs:
                a0, a1 = Rw[(N, B, mu, om, 0.0)], Rw[(N, B, mu, om, 0.5)]
                fl = ("" if a0["bracketed"] else "*") + ("" if a1["bracketed"] else "*")
                lines.append(f"   B={B:<5} T={N//B:<6} L {a0['loss']:.4f}/{a1['loss']:.4f} R={a1['loss']/a0['loss']:.3f}{fl:<2}"
                             f" eta {a0['eta']:.3g}/{a1['eta']:.3g}  cap t0 {a0['cap0']:.3f}/{a1['cap0']:.3f}"
                             f"  t25 {a0['cap25']:.3f}/{a1['cap25']:.3f}")
    Bmax = max(PLAN[131072])
    lines.append(f"\n# per-decile (p1/2 - p0) bias | fluct at N=131072 B={Bmax} (decile 0 = flattest)")
    for mu, om in MOM:
        a0, a1 = Rw[(131072, Bmax, mu, om, 0.0)], Rw[(131072, Bmax, mu, om, 0.5)]
        db = [y - x for x, y in zip(a0["bias"], a1["bias"])]
        df = [y - x for x, y in zip(a0["fluct"], a1["fluct"])]
        lines.append(f"mu={mu} om={om}: bias " + " ".join(f"{x:+.4f}" for x in db) + f" (sum {sum(db):+.4f}) | fluct "
                     + " ".join(f"{x:+.4f}" for x in df) + f" (sum {sum(df):+.4f})")
    txt = "\n".join(lines)
    open(os.path.join(a.out, "fixedN.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

"""Conditioner-power annealing in the linearized-polar toy (setup of scripts/diag/toy_short_horizon.py).
Arms: fixed p=0, fixed p=1/2, and p(t) = 1/2 for t < t_s then linear to 0 at t = T, t_s in {0, 0.5T, 0.75T};
L = G_r^-p(t), R = G_d^-p(t) recomputed each step from the known eigenbasis (no damping, as make_problem's fixed
conditioners); Frobenius normalization unchanged. Paired seeds, mu = om = 0.9, linear lr decay to 0; lr tuned per arm for
the last iterate.

    python scripts/diag/toy_anneal.py --out results/toy_short_horizon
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
ARMS = (("p0", None), ("p0.5", None), ("anneal_ts0", 0.0), ("anneal_ts0.5", 0.5), ("anneal_ts0.75", 0.75))
PLAN = {256: (128,), 1024: (8, 128), 4096: (128,), 16384: (8,)}


ARMS_REV = (("p0", None), ("p0.5", None), ("rev_ts0", 0.0), ("rev_ts0.5", 0.5), ("rev_ts0.75", 0.75),
            ("rev_logistic", 0.5))


def p_of_t(arm, ts, t, T):
    if arm.startswith("rev_logistic"):                # 0 -> 1/2, centred at ts*T, width 0.1 T
        return 0.5/(1 + math.exp(-(t - ts*T)/(0.1*T)))
    if arm.startswith("rev_"):                        # 0 until ts*T, then linear up to 1/2 at T
        return 0.0 if t < ts*T else 0.5*(t - ts*T)/((1 - ts)*T)
    if arm == "p0":
        return 0.0
    if arm == "p0.5" or t < ts*T:
        return 0.5
    return 0.5*(1 - (t - ts*T)/((1 - ts)*T))


def run(pb, T, Bs, etas, mu, om, S, c0, gen):
    A, nB, E = len(ARMS), len(Bs), len(etas)
    shape = (A, nB, E, S) + tuple(pb["W0"].shape)
    W = pb["W0"].expand(shape).clone()
    m = torch.zeros_like(W)
    Ur, Ud = pb["Ur"], pb["Ud"]
    lr_ = torch.linalg.eigvalsh(pb["Gr"])                     # (nb, r) ascending, matches pb["Ur"]
    ld = torch.linalg.eigvalsh(pb["Gd"])
    Bt = torch.tensor(Bs, dtype=DT).reshape(1, nB, 1, 1, 1, 1, 1)
    et = etas.reshape(1, 1, E, 1, 1, 1, 1)
    for t in range(T):
        ps = torch.tensor([p_of_t(a, ts, t, T) for a, ts in ARMS], dtype=DT).reshape(A, 1, 1)
        L = ((Ur[None]*lr_[None, :, None, :]**(-ps[..., None])) @ Ur.mT[None])[:, None, None, None]   # (A,1,1,1,nb,r,r)
        R = ((Ud[None]*ld[None, :, None, :]**(-ps[..., None])) @ Ud.mT[None])[:, None, None, None]
        f = 1 - t/T
        Z = torch.randn((1, 1, 1, S) + tuple(pb["W0"].shape), generator=gen, dtype=DT)
        g = pb["Gr"] @ W @ pb["Gd"] + torch.sqrt(c0/Bt)*Z
        m = mu*m + (1 - mu)*g
        q = om*m + (1 - om)*g
        W = W - et*f*direction_fast(q, L, R, pb["r"])
    z = Ur.mT @ W @ Ud
    lam = pb["lam"]
    loss = (0.5*lam*z.pow(2)).sum((-3, -2, -1)).mean(-1)
    mean, var = z.mean(3), z.var(3, unbiased=True)
    return loss, binsum(0.5*lam*(mean.pow(2) - var/S), pb["bins"]), binsum(0.5*lam*var, pb["bins"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/toy_short_horizon")
    ap.add_argument("--S", type=int, default=12)
    ap.add_argument("--reverse", action="store_true")
    a = ap.parse_args()
    global ARMS
    tag = "anneal"
    if a.reverse:
        ARMS, tag = ARMS_REV, "anneal_reverse"
    pb = setup(4, 8, 32, 2)
    etas = torch.logspace(-2.75, -0.25, 16, dtype=DT)
    rows = []
    for T, Bs in PLAN.items():
        t0 = time.time()
        gen = torch.Generator().manual_seed(1000 + T)               # same noise stream as the map / averaging runs
        loss, bias, fl = run(pb, T, list(Bs), etas, 0.9, 0.9, a.S, 1.0, gen)
        for ai, (arm, _) in enumerate(ARMS):
            for bi, B in enumerate(Bs):
                e, l, k, br = tuned(etas, loss[ai, bi])
                rows.append(dict(T=T, B=B, arm=arm, eta=e, loss=l, bracketed=br,
                                 bias=bias[ai, bi, k].tolist(), fluct=fl[ai, bi, k].tolist()))
        print(f"T={T} done {time.time() - t0:.1f}s", flush=True)
    json.dump(dict(etas=etas.tolist(), rows=rows), open(os.path.join(a.out, f"{tag}.json"), "w"))
    R = {(r["T"], r["B"], r["arm"]): r for r in rows}
    lines = ["# tuned last-iterate loss and R = L(arm)/L(p0); * = lr optimum at grid edge"]
    for T, Bs in PLAN.items():
        for B in Bs:
            base = R[(T, B, "p0")]["loss"]
            lines.append(f"T={T:<6} B={B:<4} " + "  ".join(
                f"{arm}: {R[(T, B, arm)]['loss']:.4f} R={R[(T, B, arm)]['loss']/base:.3f}{'' if R[(T, B, arm)]['bracketed'] else '*'}"
                for arm, _ in ARMS))
    for T, B in ((1024, 128), (1024, 8)):
        lines.append(f"\n# per-decile bias | fluct at T={T} B={B} (decile 0 = flattest)")
        for arm, _ in ARMS:
            r = R[(T, B, arm)]
            lines.append(f"{arm:<14} bias " + " ".join(f"{x:+.4f}" for x in r["bias"]) + f" (sum {sum(r['bias']):.4f})"
                         f" | fluct " + " ".join(f"{x:.4f}" for x in r["fluct"]) + f" (sum {sum(r['fluct']):.4f})"
                         f" | flat0-3 fluct {sum(r['fluct'][:4]):.4f}")
    txt = "\n".join(lines)
    open(os.path.join(a.out, f"{tag}.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

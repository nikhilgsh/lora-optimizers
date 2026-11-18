"""Is the strong conditioner's short-horizon penalty (p = 1/2 vs p = 0) a property of the lr schedule?

Same toy as scripts/diag/toy_short_horizon.py (make_problem seed 2, isotropic init, 4 blocks of 8 x 32, isotropic noise
c0 = 1, the real conditioned-polar optimizer with momentum mu = om = 0.9, S = 12 noise seeds shared across every arm and
drawn exactly as there, so the linear-decay arms reproduce results/toy_short_horizon/map.json).

Arms, all as tensor dimensions of one run per (T, p): schedule x batch x lr x seed.
  schedules  linear (1 - t/T), constant, wsd (constant, then linear to 0 over the last 20%),
             isqrt_a/b (sqrt(t0/(t+t0)), t0 = T/100 or T/10), inv_a/b (t0/(t+t0)), hyb_a/b (inv until 0.8T, then linear
             from there to 0)
  estimators last iterate; Polyak uniform average of the iterates from t >= T/2 ('avg_half') and from t >= 0.1T
             ('avg_01'); growing-window EMA from 0.1T with beta_t' = 1 - 2/(t'+2) ('ema_lin', linearly increasing
             weights)
The lr grid is 10^(-3.25 + i/6), i = 0..26, which contains map.json's 16-point grid.

    python scripts/diag/toy_schedules.py --T 1024 --p 0.5 --out results/toy_schedules
    python scripts/diag/toy_schedules.py --summary --out results/toy_schedules
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling diag scripts, not an installed package
from linearized_polar_nqm import make_problem, PS, a_crit   # noqa: E402
from toy_short_horizon import direction_fast, binsum, tuned, NBIN   # noqa: E402

DT = torch.float32
SCHED = ("linear", "constant", "wsd", "isqrt_a", "isqrt_b", "inv_a", "inv_b", "hyb_a", "hyb_b")
EST = ("last", "avg_half", "avg_01", "ema_lin")
BS = (128, 512)


def sched_factors(T):
    """(n_sched, T) multiplicative lr factors."""
    t = torch.arange(T, dtype=torch.float64)
    ta, tb = max(T/100, 1.0), T/10
    lin = 1 - t/T
    wsd = torch.where(t < 0.8*T, torch.ones_like(t), (T - t)/(0.2*T))

    def inv(t0):
        return t0/(t + t0)

    def hyb(t0):
        tc = 0.8*T
        return torch.where(t < tc, inv(t0), (t0/(tc + t0))*(T - t)/(T - tc))
    rows = [lin, torch.ones_like(t), wsd, torch.sqrt(ta/(t + ta)), torch.sqrt(tb/(t + tb)), inv(ta), inv(tb),
            hyb(ta), hyb(tb)]
    return torch.stack(rows).to(DT)


def setup(p, seed=2, nb=4, r=8, d=32):
    pr = make_problem(1, nb, r, d, DT, seed=seed)
    Gr, Gd, W0 = pr["Gr"][0, 0, 0], pr["Gd"][0, 0, 0], pr["W0"][0, 0, 0]
    i = PS.index(p)
    L, R = pr["L"][i, 0, 0], pr["R"][i, 0, 0]
    lr_, Ur = torch.linalg.eigh(Gr)
    ld, Ud = torch.linalg.eigh(Gd)
    lam = lr_[..., :, None]*ld[..., None, :]
    edges = torch.quantile(lam.flatten(), torch.linspace(0, 1, NBIN + 1, dtype=DT))
    bins = torch.bucketize(lam, edges[1:-1])
    return dict(Gr=Gr, Gd=Gd, W0=W0, L=L, R=R, Ur=Ur, Ud=Ud, lam=lam, bins=bins, r=r)


def run(pb, T, etas, S, mu=0.9, om=0.9, c0=1.0, seed_T=None):
    gen = torch.Generator().manual_seed(1000 + T if seed_T is None else seed_T)
    F = sched_factors(T)                                          # (C, T)
    C, nB, E = F.shape[0], len(BS), len(etas)
    shape = (C, nB, E, S) + tuple(pb["W0"].shape)
    W = pb["W0"].expand(shape).clone()
    m = torch.zeros_like(W)
    acc = {k: torch.zeros_like(W) for k in ("avg_half", "avg_01", "ema_lin")}
    n_half = n_01 = 0
    t_half, t_01 = int(math.ceil(T/2)), int(math.ceil(0.1*T))
    Bt = torch.tensor(BS, dtype=DT).reshape(1, nB, 1, 1, 1, 1, 1)
    et = etas.reshape(1, 1, E, 1, 1, 1, 1)
    lam, Ur, Ud = pb["lam"], pb["Ur"], pb["Ud"]
    cap = {}
    for t in range(T):
        f = F[:, t].reshape(C, 1, 1, 1, 1, 1, 1)
        Z = torch.randn((1, 1, 1, S) + tuple(pb["W0"].shape), generator=gen, dtype=DT)
        g = pb["Gr"] @ W @ pb["Gd"] + torch.sqrt(c0/Bt)*Z
        m = mu*m + (1 - mu)*g
        q = om*m + (1 - om)*g
        D = direction_fast(q, pb["L"], pb["R"], pb["r"])
        if t in (0, T//4):                                        # cap proximity: max over modes of eta_t k lambda
            Dz, qz = Ur.mT @ D @ Ud, Ur.mT @ q @ Ud
            k = (Dz*qz).sum(3)/qz.pow(2).sum(3).clamp_min(1e-30)    # (C,nB,E,nb,r,d)
            a = (et[..., 0, :, :, :]*f[..., 0, :, :, :]*k*lam).flatten(3).amax(-1)
            cap[t] = (a/a_crit(mu, om)).tolist()
        W = W - et*f*D
        if t + 1 >= t_half:
            n_half += 1
            acc["avg_half"] += (W - acc["avg_half"])/n_half
        if t + 1 >= t_01:
            n_01 += 1
            acc["avg_01"] += (W - acc["avg_01"])/n_01
            beta = 1 - 2/(n_01 + 1)                                  # t' = n_01 - 1: beta = 1 - 2/(t'+2)
            acc["ema_lin"] = beta*acc["ema_lin"] + (1 - beta)*W
    out = {}
    for name, X in (("last", W), *acc.items()):
        z = Ur.mT @ X @ Ud
        loss = (0.5*lam*z.pow(2)).sum((-3, -2, -1))                 # (C,nB,E,S)
        mean, var = z.mean(3), z.var(3, unbiased=True)
        bias = binsum(0.5*lam*(mean.pow(2) - var/S), pb["bins"])     # (C,nB,E,NBIN)
        fl = binsum(0.5*lam*var, pb["bins"])
        out[name] = dict(loss=loss.mean(-1).tolist(), loss_se=(loss.std(-1)/math.sqrt(S)).tolist(),
                         bias=bias.tolist(), fluct=fl.tolist())
    return out, cap


def summary(out_dir):
    rows = {}
    for fn in sorted(glob.glob(os.path.join(out_dir, "T*_p*.json"))):
        d = json.load(open(fn))
        rows[(d["T"], d["p"])] = d
    etas = torch.tensor(next(iter(rows.values()))["etas"], dtype=torch.float64)
    Ts = sorted({k[0] for k in rows})
    ps = sorted({k[1] for k in rows})
    best = {}                                                       # (T,B,p,sched,est) -> (eta, loss, k, br)
    for (T, p), d in rows.items():
        for ci, s in enumerate(SCHED):
            for bi, B in enumerate(BS):
                for est in EST:
                    Lm = torch.tensor(d["res"][est]["loss"][ci][bi], dtype=torch.float64)
                    best[(T, B, p, s, est)] = tuned(etas, Lm)
    lines = []
    lines.append("# toy_schedules: tuned loss per (cell, p, schedule, estimator); * = lr optimum at grid edge")
    lines.append("# R(p) = L(p)/L(p=0) at the same schedule and estimator; best = min over schedule x estimator")
    for B in BS:
        for T in Ts:
            if not all((T, p) in rows for p in ps):
                continue
            lines.append(f"\n## B={B} T={T} N={B*T}")
            hdr = "sched/est".ljust(22) + "".join(f"L(p={p:g})".rjust(12) for p in ps) + "  R(1/4)  R(1/2)"
            lines.append(hdr)
            for s in SCHED:
                for est in EST:
                    vals = [best[(T, B, p, s, est)] for p in ps]
                    star = ["*" if not v[3] else " " for v in vals]
                    L0 = vals[ps.index(0.0)][1]
                    rq = vals[ps.index(0.25)][1]/L0 if 0.25 in ps else float("nan")
                    rh = vals[ps.index(0.5)][1]/L0 if 0.5 in ps else float("nan")
                    lines.append(f"{s}/{est}".ljust(22) + "".join(f"{v[1]:11.4f}{st}" for v, st in zip(vals, star))
                                 + f"  {rq:6.3f}  {rh:6.3f}")
            for p in ps:
                k = min(((s, est) for s in SCHED for est in EST), key=lambda se: best[(T, B, p, se[0], se[1])][1])
                lines.append(f"best p={p:g}: {k[0]}/{k[1]} L={best[(T, B, p) + k][1]:.4f} "
                             f"(linear/last {best[(T, B, p, 'linear', 'last')][1]:.4f})")
    open(os.path.join(out_dir, "summary.txt"), "w").write("\n".join(lines) + "\n")
    json.dump({"|".join(map(str, k)): v for k, v in best.items()}, open(os.path.join(out_dir, "best.json"), "w"))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/toy_schedules")
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--S", type=int, default=12)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--time_steps", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.summary:
        summary(a.out)
        return
    torch.set_num_threads(a.threads)
    etas = torch.tensor([10**(-3.25 + i/6) for i in range(27)], dtype=DT)
    pb = setup(a.p)
    t0 = time.time()
    if a.time_steps:
        run(pb, a.time_steps, etas, a.S)
        dt = (time.time() - t0)/a.time_steps
        print(f"{dt*1e3:.1f} ms/step -> T={a.T}: {dt*a.T/60:.1f} min", flush=True)
        return
    res, cap = run(pb, a.T, etas, a.S)
    json.dump(dict(T=a.T, p=a.p, S=a.S, Bs=BS, sched=SCHED, est=EST, etas=etas.tolist(), res=res,
                   cap={str(k): v for k, v in cap.items()}, sec=time.time() - t0),
              open(os.path.join(a.out, f"T{a.T}_p{a.p:g}.json"), "w"))
    print(f"T={a.T} p={a.p} done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

"""Dissect the short-horizon penalty of the strong conditioner (p = 1/2 vs p = 0) in the linearized-polar toy
(scripts/diag/linearized_polar_nqm.py; same problem, optimizer and fixed conditioners as its `longsweep` part).

One problem instance (make_problem seed 2, isotropic init, nb=4 blocks of r x d = 8 x 32, c0 = 1), S noise seeds that are
SHARED across p, B and lr (paired comparisons). Batch B only scales the noise, so all B are one tensor dimension.
Linear decay to 0 over T steps. Per-mode decomposition in the eigenbasis of G_r (x) G_d (lambda_ij = lr_i * ld_j):
final loss per mode 1/2 lambda E[z^2] = bias 1/2 lambda (E z)^2 + fluctuation 1/2 lambda Var(z) over the S seeds.

    python scripts/diag/toy_short_horizon.py --out results/toy_short_horizon
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # sibling diag script, not an installed package
from linearized_polar_nqm import make_problem, direction, PS   # noqa: E402

torch.set_num_threads(4)
DT = torch.float32
P_IDX = (PS.index(0.0), PS.index(0.5))      # conditioners compared: p = 0, p = 1/2
NBIN = 10


def setup(nb, r, d, seed):
    pr = make_problem(1, nb, r, d, DT, seed=seed)
    Gr, Gd, W0 = pr["Gr"][0, 0, 0], pr["Gd"][0, 0, 0], pr["W0"][0, 0, 0]          # (nb,r,r) (nb,d,d) (nb,r,d)
    L = torch.stack([pr["L"][i, 0, 0] for i in P_IDX])                             # (P,nb,r,r)
    R = torch.stack([pr["R"][i, 0, 0] for i in P_IDX])
    lr_, Ur = torch.linalg.eigh(Gr)
    ld, Ud = torch.linalg.eigh(Gd)
    lam = lr_[..., :, None]*ld[..., None, :]                                       # (nb,r,d)
    edges = torch.quantile(lam.flatten(), torch.linspace(0, 1, NBIN + 1, dtype=DT))
    bins = torch.bucketize(lam, edges[1:-1])                                       # 0 = flattest decile
    return dict(Gr=Gr, Gd=Gd, W0=W0, L=L, R=R, Ur=Ur, Ud=Ud, lam=lam, bins=bins, r=r, d=d, nb=nb)


def direction_fast(q, L, R, r):
    """Same map as linearized_polar_nqm.direction (L msign(L q R) R, Frobenius-normalized to sqrt(r)), with msign of the
    wide r x d input computed as (X X^T)^-1/2 X via an r x r eigh instead of an r x d SVD (exact for full row rank)."""
    X = L @ q @ R
    ev, U = torch.linalg.eigh(X @ X.mT)
    D = L @ ((U*ev.clamp_min(1e-300).rsqrt()[..., None, :]) @ U.mT @ X) @ R
    return D*(math.sqrt(r)/D.norm(dim=(-2, -1), keepdim=True))


def binsum(x, bins):
    """x (..., nb, r, d) -> (..., NBIN) sums per curvature decile."""
    flat = x.flatten(-3)
    b = bins.flatten().expand_as(flat)
    out = torch.zeros(flat.shape[:-1] + (NBIN,), dtype=x.dtype)
    return out.scatter_add_(-1, b, flat)


def binmedian(x, bins):
    flat = x.flatten(-3)
    return torch.stack([flat[..., bins.flatten() == k].median(-1).values for k in range(NBIN)], -1)


def run(pb, T, Bs, etas, mu, om, S, c0, gen, nrec=32):
    """Cells (P, nB, E, S, nb, r, d). Returns final per-mode z stats and per-decile trajectories."""
    P, nB, E = len(P_IDX), len(Bs), len(etas)
    shape = (P, nB, E, S) + tuple(pb["W0"].shape)
    W = pb["W0"].expand(shape).clone()
    m = torch.zeros_like(W)
    L, R = pb["L"][:, None, None, None], pb["R"][:, None, None, None]
    Bt = torch.tensor(Bs, dtype=DT).reshape(1, nB, 1, 1, 1, 1, 1)
    et = etas.reshape(1, 1, E, 1, 1, 1, 1)
    Ur, Ud, lam, bins = pb["Ur"], pb["Ud"], pb["lam"], pb["bins"]
    rec_at = set(int(round(k*T/nrec)) for k in range(nrec)) | {T}
    traj = []

    def to_modes(X):
        return Ur.mT @ X @ Ud

    def record(t, D=None, q=None, f=None):
        z = to_modes(W)
        mean, var = z.mean(3), z.var(3, unbiased=True)
        bias = 0.5*lam*(mean.pow(2) - var/S)                 # unbiased estimate of 1/2 lambda (E z)^2
        fl = 0.5*lam*var
        row = dict(t=t, bias=binsum(bias, bins), fluct=binsum(fl, bins))
        if D is not None:
            Dz, qz = to_modes(D), to_modes(q)
            k = (Dz*qz).sum(3)/qz.pow(2).sum(3).clamp_min(1e-300)   # per-mode gain of step on momentum input
            row["a_eff"] = binmedian(et[:, :, :, 0]*f*k*lam, bins)  # per-step contraction eta_t * k * lambda
        traj.append(row)

    for t in range(T):
        f = 1 - t/T
        Z = torch.randn((1, 1, 1, S) + tuple(pb["W0"].shape), generator=gen, dtype=DT)
        g = pb["Gr"] @ W @ pb["Gd"] + torch.sqrt(c0/Bt)*Z
        m = mu*m + (1 - mu)*g
        q = om*m + (1 - om)*g
        D = direction_fast(q, L, R, pb["r"])
        if t in rec_at:
            record(t, D, q, f)
        W = W - et*f*D
    record(T)
    z = to_modes(W)
    loss = (0.5*lam*z.pow(2)).sum((-3, -2, -1))                  # (P,nB,E,S)
    return dict(loss=loss, traj=traj)


def tuned(etas, Lm):
    """Lm (E,) mean loss. Returns (eta*, loss at grid argmin, index, bracketed)."""
    k = int(Lm.argmin())
    br = 0 < k < len(etas) - 1
    if br:
        y = Lm[k - 1:k + 2].log()
        den = (y[0] - 2*y[1] + y[2]).item()
        off = 0.5*(y[0] - y[2]).item()/den if den > 0 else 0.0
        e = math.exp(math.log(etas[k].item()) + off*math.log(etas[1].item()/etas[0].item()))
    else:
        e = etas[k].item()
    return e, Lm[k].item(), k, br


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/toy_short_horizon")
    ap.add_argument("--S", type=int, default=16)
    ap.add_argument("--Bs", default="8,32,128,512")
    ap.add_argument("--Ts", default="256,1024,4096,16384")
    ap.add_argument("--mus", default="0.9")                 # momentum ablation: e.g. 0,0.5 (om = mu)
    ap.add_argument("--om", type=float, default=None)       # default om = mu
    ap.add_argument("--neta", type=int, default=25)
    ap.add_argument("--eta_lo", type=float, default=-3.0)
    ap.add_argument("--eta_hi", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--tag", default="map")
    ap.add_argument("--time_only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pb = setup(4, 8, 32, a.seed)
    Bs = [int(x) for x in a.Bs.split(",")]
    etas = torch.logspace(a.eta_lo, a.eta_hi, a.neta, dtype=DT)
    res = dict(args=vars(a), etas=etas.tolist(), Bs=Bs, bin_lam=[pb["lam"].flatten()[pb["bins"].flatten() == k].mean().item()
                                                                   for k in range(NBIN)], cells=[])
    for mu in [float(x) for x in a.mus.split(",")]:
        om = mu if a.om is None else a.om
        for T in [int(x) for x in a.Ts.split(",")]:
            gen = torch.Generator().manual_seed(1000 + T)
            t0 = time.time()
            if a.time_only:
                run(pb, 20, Bs, etas, mu, om, a.S, 1.0, gen, nrec=2)
                print(f"20 steps: {time.time() - t0:.2f}s -> T={T}: {(time.time() - t0)/20*T:.0f}s", flush=True)
                continue
            out = run(pb, T, Bs, etas, mu, om, a.S, 1.0, gen)
            Lm = out["loss"].mean(-1)                                   # (P,nB,E)
            for pi, p in enumerate((0.0, 0.5)):
                for bi, B in enumerate(Bs):
                    e, l, k, br = tuned(etas, Lm[pi, bi])
                    traj = [dict(t=row["t"], bias=row["bias"][pi, bi, k].tolist(),
                                 fluct=row["fluct"][pi, bi, k].tolist(),
                                 a_eff=row["a_eff"][pi, bi, k].tolist() if "a_eff" in row else None)
                            for row in out["traj"]]
                    res["cells"].append(dict(mu=mu, om=om, T=T, B=B, N=B*T, p=p, eta=e, loss=l, k=k, bracketed=br,
                                             loss_curve=Lm[pi, bi].tolist(),
                                             loss_se=(out["loss"][pi, bi, k].std()/math.sqrt(a.S)).item(),
                                             final_bias=traj[-1]["bias"], final_fluct=traj[-1]["fluct"], traj=traj))
            print(f"mu={mu} T={T} done {time.time() - t0:.1f}s", flush=True)
    if not a.time_only:
        with open(os.path.join(a.out, f"{a.tag}.json"), "w") as fh:
            json.dump(res, fh)


if __name__ == "__main__":
    main()

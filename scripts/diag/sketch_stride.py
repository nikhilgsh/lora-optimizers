"""Offline: can kl-lowrank-polar-lora's Nyström sketch Ny be updated on a stride of steps, and
stored in bf16, without losing the refresh's quality?

One refresh cycle of the training estimator on the recorded curvature stream (the dense
lr 1e-2 run, layer 7, 300 steps from step 8001): the sketch is re-seeded at step --reseed
from the rank-l Nyström + exact diagonal (Ω = [top-k eigenvectors | p Gaussian columns],
whitened by the diagonal, as `_refresh_members` does), then accumulates to the last step,
where it is reconstructed and scored against the true EMA there (closure 1 - KL/KL_diag of
the KL-selected diag + rank-k fit, and the whitened spectrum's max/min as `tails`).

Arms: stride s in --strides (update only on every s-th step, with weight 1 - β^s, decay β^s)
x storage in {fp32, bf16 round-to-nearest, bf16 stochastic rounding} of Ny between steps, plus the
"sum" protocol (fp32): every whitened sample is added to a running sum S over the s steps, and on the
s-th step the sketch takes S, scaled so its noise second moment is unbiased: Y += (1 - β^s) Sᵀ(S Ω) / s
(E[SᵀS] = s E[XᵀX] for independent zero-mean samples; the mean term is weighted s times too).
The exact diagonal EMA is updated every step in every arm (it is O(d), not the sketch).

    python scripts/diag/sketch_stride.py --stream_dir <dir> --out results/kron_headroom/sketch_stride_step8000.json
"""
import argparse
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from structure_kl import damp, logdet, lowrank  # noqa: E402
from structured_rotation import tails  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402
from nystrom_lowrank import nystrom, MODS  # noqa: E402


def bf16_rn(Y):
    return Y.float().to(torch.bfloat16).to(Y.dtype)


def bf16_sr(Y, gen):
    """Stochastic rounding of fp32 values to bf16: add uniform noise below the bf16 mantissa, truncate."""
    b = Y.float().contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, b.shape, generator=gen, device=b.device, dtype=torch.int32)
    return ((b + noise) & -65536).view(torch.float32).to(Y.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream_dir", required=True)
    ap.add_argument("--ks", default="64,256")
    ap.add_argument("--p", type=int, default=64)
    ap.add_argument("--reseed", type=int, default=100)
    ap.add_argument("--strides", default="1,2,4,8")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    ks = [int(x) for x in a.ks.split(",")]
    strides = [int(x) for x in a.strides.split(",")]
    stores = ("fp32", "bf16_rn", "bf16_sr", "sum")
    acc = {}
    files = sorted(glob.glob(os.path.join(a.stream_dir, "step_*.pt")))
    first = torch.load(files[0], map_location="cpu")
    beta = first["curvature_beta"]
    keys = [(i, s) for i in sorted(first["pairs"]) for s in ("A", "B")]
    Q = {k: first["pairs"][k[0]][f"Cd_{k[1]}_before"].to(dev).double() for k in keys}
    diag = {k: Q[k].diagonal().clone() for k in keys}
    st, s0 = {}, {}

    def sample(rec, side):
        if side == "A":
            g, Ci = rec["gA"].to(dev).double(), rec["CBinv"].to(dev).double()
        else:
            g, Ci = rec["gB"].to(dev).double().T, rec["CAinv"].to(dev).double()
        return torch.linalg.cholesky(0.5 * (Ci + Ci.T)).T @ g / Ci.shape[0] ** 0.5

    for t, f in enumerate(files):
        recs = torch.load(f, map_location="cpu")["pairs"]
        for k in keys:
            X = sample(recs[k[0]], k[1])
            Q[k].mul_(beta).add_(X.T @ X, alpha=1 - beta)
            diag[k].mul_(beta).add_(X.square().sum(0), alpha=1 - beta)
            if t + 1 == a.reseed:
                # re-seed from the truth (a sketch that had been running well), in the
                # coordinates whitened by the current diagonal, as a refresh does
                s0[k] = diag[k].clamp_min(1e-30).rsqrt()
                Qw = s0[k].unsqueeze(1) * Q[k] * s0[k].unsqueeze(0)
                V = torch.linalg.eigh(0.5 * (Qw + Qw.T))[1]
                d = Qw.shape[0]
                for kk in ks:
                    ell = min(kk + a.p, d)
                    Om = torch.cat([V[:, -kk:], torch.randn(d, ell - kk, dtype=Qw.dtype, device=dev)], 1)
                    Om = Om / Om.norm(dim=0, keepdim=True)
                    for sd in strides:
                        for sto in stores:
                            st[(k, kk, sd, sto)] = [Om, Qw @ Om]
            elif t + 1 > a.reseed:
                Xw = X * s0[k].unsqueeze(0)
                since = t + 1 - a.reseed
                for sd in strides:      # "sum" protocol: running sum of the samples since the last sketch
                    acc[(k, sd)] = Xw.clone() if (since - 1) % sd == 0 else acc[(k, sd)] + Xw
                for kk in ks:
                    for sd in strides:
                        if since % sd:
                            continue
                        b = beta ** sd
                        for sto in stores:
                            Om, Y = st[(k, kk, sd, sto)]
                            if sto == "sum":
                                S = acc[(k, sd)]
                                Y.mul_(b).add_(S.T @ (S @ Om), alpha=(1 - b) / sd)
                                continue
                            Y.mul_(b).add_(Xw.T @ (Xw @ Om), alpha=1 - b)
                            if sto == "bf16_rn":
                                Y.copy_(bf16_rn(Y))
                            elif sto == "bf16_sr":
                                Y.copy_(bf16_sr(Y, gen))
    rows = []
    for k in keys:
        T = damp(Q[k].float(), a.delta)
        ldQ = logdet(T)
        kd = kl_best_scale(T, torch.diag(T.diagonal()), ldQ)
        row = {"pair": k[0], "module": MODS[k[0] % 7], "side": k[1], "d": T.shape[0]}
        sq = s0[k].reciprocal().float()
        for kk in ks:
            if kk >= T.shape[0]:
                continue
            fits = {f"oracle{kk}": lowrank(T, kk)}
            for sd in strides:
                for sto in stores:
                    Om, Y = st[(k, kk, sd, sto)]
                    Ql = nystrom(Y, Om).float()
                    Ql = sq.unsqueeze(1) * Ql * sq.unsqueeze(0)
                    Qs = Ql + torch.diag((diag[k].float() - Ql.diagonal()).clamp_min(0))
                    fits[f"s{sd}_{sto}_{kk}"] = lowrank(damp(Qs, a.delta), kk)
            for n, S in fits.items():
                row[f"{n}_closed"] = 1 - kl_best_scale(T, S, ldQ) / kd
                row[f"{n}_hi"], row[f"{n}_lo"] = tails(T, 0.5 * (S + S.T))
        rows.append(row)
        print(json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in row.items()}), flush=True)
    names = [n[:-7] for n in rows[0] if n.endswith("_closed")]
    summary = {n: {"closed_median": float(torch.tensor([r[f"{n}_closed"] for r in rows if f"{n}_closed" in r]).median()),
                   "hi_median": float(torch.tensor([r[f"{n}_hi"] for r in rows if f"{n}_hi" in r]).median())}
               for n in names}
    print(json.dumps({"summary": summary}, indent=1))
    json.dump(dict(args=vars(a), rows=rows, summary=summary), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

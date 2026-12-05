"""Family floor against the time-averaged population: denoise the running average by pooling interleaved step streams.

Streams s = t mod 6 of the captured rows, each with its own dense EMA at decay β^6 per update (the production time
constant in steps, the same trajectory and lag). Pool p = mean of the EMAs of streams 0..p-1 (p = 1..4: p x the
samples at the same lag); streams 4, 5 are never fitted on and score everything with the cross form
  J× = 1 - tr(Q̂^-1 T̄) / sqrt(d tr(Q̂^-1 T4 Q̂^-1 T5)),  T̄ = (T4 + T5) / 2      (dmm_cross.py)
in the coordinates of the candidate's own damped diagonal D_p. Candidates at --steps:
  top-256 of pool p (K = λ; level 1, its own level z = S2/S1, and the J×-best level), dense pool p, and polon's
  sketch run on stream 0 (p = 1) and on streams 0-2 (p = 3: half of the steps, as production's stride 2).
Extrapolation: least squares of J×(p) on 1/p over p = 1..4 and over p = 2..4 (the intercept is the p -> ∞ value at
this lag; the two intercepts' difference is reported as its uncertainty).
Bases: the single-stream basis (stream 0) against the INDEPENDENT pooled basis of streams 1-3 (re-based): overlap of
the top-m subspaces, and for bands of the single-stream index the mean share of each direction inside the pooled
top-256.
n: nominal rows per stream r (Σw)² / Σw² and the measured n_eff of one stream (dmm_oracle.py's self-term form).

    python scripts/diag/dmm_pool.py --side 3.up_proj.B --out <json>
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
from dmm_heldout import metric, whiten  # noqa: E402
from dmm_leftover import eig_desc  # noqa: E402
from dmm_replay import Sim, due, parse  # noqa: E402
from lora_playground.warm_sketch import probe_columns  # noqa: E402

ROWS = "/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16_400"
NS, PMAX = 6, 4
BANDS = ((0, 4), (4, 16), (16, 64), (64, 128), (128, 256))


def lsq_intercept(ps, js):
    x = torch.tensor([1.0 / p for p in ps], dtype=torch.float64)
    y = torch.tensor(js, dtype=torch.float64)
    A = torch.stack([torch.ones_like(x), x], 1)
    return torch.linalg.lstsq(A, y.unsqueeze(1)).solution[0].item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="128,200,250,300")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    energy = rows.float().square().sum((1, 2))
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sims = {1: Sim(parse("rule=none"), d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 1), dev, U0, G0),
            3: Sim(parse("rule=none"), d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 2), dev, U0, G0)}
    last_obs = {1: 0, 3: 0}
    seen = {1: False, 3: False}
    fit_step = {1: None, 3: None}
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    nupd = 0
    out = dict(side=a.side, d=d, k=k, r=r, n_steps=n, rows=[])
    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        nupd += s == 0
        for pp, sim in sims.items():
            if s < pp:
                bb = cb ** (t - last_obs[pp])
                sim.observe(Z, bb)
                last_obs[pp] = t
                seen[pp] = seen[pp] or bool(Z.abs().max() > 0)      # an A side's first gradient is exactly 0 (B = 0)
            if due(t, every, warm) and seen[pp]:
                sim.refresh(raws[t - 1], t, T[0], 1.0, False)
                fit_step[pp] = t
        if t not in steps:
            continue
        row = dict(step=t, polon_fit_step=fit_step[1], top=[], top1=[], top_best=[], dense=[], own_z=[])
        med = energy[max(0, t - 100):t].median()
        heavy = [(j + 1, round((energy[j] / med).item(), 1), (j + 1) % NS) for j in range(max(0, t - 100), t)
                 if energy[j] > 2.5 * med]
        row["heavy"] = heavy
        bases = {}
        for p in range(1, PMAX + 1):
            Mp = metric(sum(T[:p]) / p, delta)
            Dp = Mp.diagonal().clone()
            Cp = whiten(Mp, Dp)
            del Mp
            C4, C5 = whiten(metric(T[4], delta), Dp), whiten(metric(T[5], delta), Dp)
            lam, V = eig_desc(Cp)
            Vk, lk = V[:, :k].clone(), lam[:k]
            del V
            l64 = lam.double()
            z = ((l64[k:] ** 2).sum() / l64[k:].sum()).item()
            X = Cross(C4, C5, Vk)
            row["top1"].append(X.J(1.0 / lk, 1.0)[0])
            row["top"].append(X.J(1.0 / lk, 1.0 / z)[0])
            row["top_best"].append(X.J(1.0 / lk)[0])
            row["own_z"].append(z)
            row["dense"].append(dense_cross(Cp, C4, C5))
            if p == 1:
                row["diag"] = diag_cross(C4, C5)
                bases[1] = (Vk, Dp)
            for pp, sim in sims.items():
                if pp == p:
                    row[f"polon{pp}"] = Cross(C4, C5, sim.U).J(1.0 / sim.K, 1.0)[0]
            del X, Cp, C4, C5
        row["floor_14"] = lsq_intercept([1, 2, 3, 4], row["top"])
        row["floor_24"] = lsq_intercept([2, 3, 4], row["top"][1:])
        row["dense_floor_14"] = lsq_intercept([1, 2, 3, 4], row["dense"])
        row["dense_floor_24"] = lsq_intercept([2, 3, 4], row["dense"][1:])
        # single-stream basis vs the independent pool of streams 1-3
        Mi = metric(sum(T[1:4]) / 3, delta)
        Di = Mi.diagonal().clone()
        _, Vi = eig_desc(whiten(Mi, Di))
        Vi = Vi[:, :k].clone()
        V1, D1 = bases[1]
        V1r = (D1 / Di).sqrt().unsqueeze(1) * V1
        row["overlap"] = {m: ((torch.linalg.qr(V1r[:, :m]).Q.T @ Vi[:, :m]).square().sum() / m).item()
                          for m in (4, 16, 64, 256) if m <= k}
        cap = (Vi.T @ (V1r / V1r.norm(dim=0, keepdim=True))).square().sum(0)       # share of v1_i inside the pooled top-k
        row["captured"] = [cap[lo:hi].mean().item() for lo, hi in BANDS if hi <= k]
        del Mi, Vi
        # sample sizes
        wts = [(1.0 - b) * b ** j for j in range(int(nupd))]
        row["nominal_rows"] = sum(wts) ** 2 / sum(w * w for w in wts) * r
        tau = T[0].diagonal().amax()
        D1 = bases[1][1]
        Wm = [whiten(x / tau, D1) for x in T]
        self2 = sum(x.double().square().sum() for x in Wm) / NS
        cross = sum((Wm[i].double() * Wm[j].double()).sum() for i in range(NS) for j in range(i + 1, NS)) / (NS * (NS - 1) / 2)
        trm = sum(x.diagonal().sum().double() for x in Wm) / NS
        row["n_eff_rows"] = ((trm * trm + cross) / (self2 - cross)).item()
        del Wm
        out["rows"].append(row)
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    F = lambda v: "    -" if v is None else f"{v:5.3f}"
    print(f"## {a.side} d={d} k={k}  ({n} captured steps; J× on streams 4, 5)")
    print("step | diag | polon p=1, p=3 | top-256 own level p=1..4 | floor (1/p fit over 1-4, over 2-4) | dense p=1..4 | dense floor (1-4, 2-4) | top-256 level 1 p=1..4 | best level p=1..4")
    for x in out["rows"]:
        print(f"  {x['step']:4d}{'' if x['polon_fit_step'] == x['step'] else '*'} | {F(x['diag'])} | {F(x.get('polon1'))} {F(x.get('polon3'))} | "
              + " ".join(F(v) for v in x["top"]) + f" | {F(x['floor_14'])} {F(x['floor_24'])} | " + " ".join(F(v) for v in x["dense"])
              + f" | {F(x['dense_floor_14'])} {F(x['dense_floor_24'])} | " + " ".join(F(v) for v in x["top1"]) + " | "
              + " ".join(F(v) for v in x["top_best"]))
        print(f"        rows per stream: nominal {x['nominal_rows']:.0f}, measured n_eff {x['n_eff_rows']:.0f}; own z p=1..4 "
              + " ".join(f"{v:.2f}" for v in x["own_z"]) + f"; heavy steps in the last 100 (step, x median, stream): {x['heavy']}")
        print("        stream-0 basis vs independent pool of streams 1-3: top-m overlap " + " ".join(f"m={m}: {v:.3f}" for m, v in x["overlap"].items())
              + " | share inside the pooled top-256 by index band " + " ".join(f"[{lo},{hi}): {v:.3f}" for (lo, hi), v in zip(BANDS, x["captured"])))
    print(f"DMM_POOL_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

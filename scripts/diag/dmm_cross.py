"""Noise-unbiased scores of d-side metrics against the population, from three interleaved step streams.

Streams s = t mod 3 of the captured rows (different steps = different minibatches; the rows of one step share one
minibatch gradient and are not samples). Each stream keeps its own dense EMA at decay β^3 per update (the same time
constant in steps as the production reference; a third fewer updates than the production stride-2 EMA's half).
Candidates are FITTED on stream 0 only (whitened by its damped diagonal D0); streams 1 and 2 are independent of them:
  J×  = 1 - tr(Q̂^-1 T̄) / sqrt(d tr(Q̂^-1 T1 Q̂^-1 T2)),  T̄ = (T1 + T2) / 2      (the quadratic term has no 1/n noise
        term: T1, T2 independent given the candidate)
  J1  = the naive J_T,w against the single stream T1 (noise-biased), J0 = against its own stream T0 (in-sample).
T_s here is M_s = EMA_s / max diag + δ I in D0's coordinates. Candidates at --steps: the diagonal; polon's sketch run
on stream 0 (refreshes on the production schedule; level 1 and the J×-best level); exact top-k' of T0 for k' in --ks
(level 1, its own level z = S2/S1, the J×-best level); dense T0. n_eff = (Σw)² / Σw² updates of one stream's EMA
(x r rows) is printed per step.

    python scripts/diag/dmm_cross.py --side 3.up_proj.B --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_heldout import metric, whiten  # noqa: E402
from dmm_leftover import eig_desc  # noqa: E402
from dmm_replay import ROWS, Sim, due, parse  # noqa: E402
from lora_playground.warm_sketch import probe_columns  # noqa: E402

WGRID = [2.0 ** (j / 4.0) for j in range(-24, 25)]


class Cross:
    """Traces of two references Ca, Cb on an orthonormal basis U, for Q̂^-1 = w P⊥ + U diag(n) Uᵀ on the first kk
    columns: J = 1 - lin / sqrt(d quad), lin from (Ca + Cb) / 2, quad = tr(Q̂^-1 Ca Q̂^-1 Cb)."""

    def __init__(self, Ca, Cb, U):
        self.d = Ca.shape[0]
        Ud = U.double()
        Xa = (Ca @ U).double()
        Xb = Xa if Cb is Ca else (Cb @ U).double()
        self.Ga, self.Gb = Ud.T @ Xa, Ud.T @ Xb
        self.Ga, self.Gb = 0.5 * (self.Ga + self.Ga.T), 0.5 * (self.Gb + self.Gb.T)
        self.xx = (Xa * Xb).sum(0)
        self.tr = 0.5 * (Ca.diagonal().sum() + Cb.diagonal().sum()).double()
        self.trab = (Ca.double() * Cb.double()).sum()

    def J(self, n, w=None):
        n = n.double()
        kk = n.numel()
        Ga, Gb = self.Ga[:kk, :kk], self.Gb[:kk, :kk]
        gd = 0.5 * (Ga.diagonal() + Gb.diagonal())
        a = self.tr - gd.sum()
        b = self.trab - 2.0 * self.xx[:kk].sum() + (Ga * Gb).sum()
        e = self.xx[:kk] - (Ga * Gb).sum(0)
        c1, c2, c3 = (n * gd).sum(), (n * e).sum(), n @ ((Ga * Gb) @ n)
        f = lambda w_: (1.0 - (w_ * a + c1) / (self.d * (w_ * w_ * b + 2.0 * w_ * c2 + c3).clamp_min(1e-300)).sqrt()).item()
        if w is not None:
            return f(w), 1.0 / w
        best = min((f(w_), w_) for w_ in WGRID)
        return best[0], 1.0 / best[1]


def diag_cross(Ca, Cb):
    return (1.0 - 0.5 * (Ca.diagonal().sum() + Cb.diagonal().sum()).double()
            / (Ca.shape[0] * (Ca.double() * Cb.double()).sum()).sqrt()).item()


def dense_cross(Q, Ca, Cb):
    Xa = torch.linalg.solve(Q.double(), Ca.double())
    Xb = Xa if Cb is Ca else torch.linalg.solve(Q.double(), Cb.double())
    return (1.0 - 0.5 * (Xa.diagonal().sum() + Xb.diagonal().sum()) / (Q.shape[0] * (Xa * Xb.T).sum()).sqrt()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="64,128,200,252,300")
    ap.add_argument("--ks", default="32,64,128,256")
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
    p, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** 3
    steps = sorted(int(x) for x in a.steps.split(","))
    ks = [x for x in (int(y) for y in a.ks.split(",")) if x <= k]
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    sim = Sim(parse("rule=none"), d, k, p, torch.Generator(device=dev).manual_seed(a.seed + 1), dev, U0,
              probe_columns(d, p, gen, "rademacher", torch.float32, dev))
    T = [torch.zeros(d, d, device=dev) for _ in range(3)]
    seen, last_ref, nupd = False, None, 0
    out = dict(side=a.side, d=d, k=k, r=r, rows=[])
    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % 3
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s == 0:
            sim.observe(Z, b)
            seen, nupd = True, nupd + 1
        if due(t, every, warm) and seen:
            sim.refresh(raws[t - 1], t, T[0], 1.0, False)
            last_ref = t
        if t not in steps:
            continue
        M = [metric(x, delta) for x in T]
        D0 = M[0].diagonal().clone()
        C0, C1, C2 = (whiten(x, D0) for x in M)
        del M
        lam, V = eig_desc(C0)
        Vk, lk = V[:, :k].clone(), lam[:k]
        l64 = lam.double()
        del V
        zk = {kk: ((l64[kk:] ** 2).sum() / l64[kk:].sum()).item() for kk in ks}
        w2 = sum(b ** (2 * j) for j in range(nupd))
        w1 = sum(b ** j for j in range(nupd))
        row = dict(step=t, polon_fit_step=last_ref, n_eff_updates=w1 * w1 / w2, own_z=zk[k], ks=ks)
        for tag, Ca, Cb in (("x", C1, C2), ("j1", C1, C1), ("j0", C0, C0)):
            Bp, Be = Cross(Ca, Cb, sim.U), Cross(Ca, Cb, Vk)
            pb, eb = Bp.J(1.0 / sim.K), Be.J(1.0 / lk)
            row[tag] = dict(diag=diag_cross(Ca, Cb), polon_1=Bp.J(1.0 / sim.K, 1.0)[0], polon_best=pb[0],
                            polon_best_z=pb[1], exact_1=Be.J(1.0 / lk, 1.0)[0],
                            exact_z=Be.J(1.0 / lk, 1.0 / zk[k])[0], exact_best=eb[0], exact_best_z=eb[1],
                            dense=dense_cross(C0, Ca, Cb) if tag != "j0" else 0.0,
                            trunc_own=[Be.J(1.0 / lk[:kk], 1.0 / zk[kk])[0] for kk in ks],
                            trunc_best=[Be.J(1.0 / lk[:kk])[0] for kk in ks])
            del Bp, Be
        out["rows"].append(row)
        del C0, C1, C2
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    F = lambda v: "    -" if v is None else f"{v:5.3f}"
    print(f"## {a.side} d={d} k={k}  (x = cross form on streams 1, 2; j1 = naive vs stream 1; j0 = in-sample vs stream 0)")
    print("step score | diag | polon sketched lvl1, best lvl (z) | exact top-256 lvl1, own z, best lvl (z) | dense T0 | exact top-k' own level k'="
          + ",".join(map(str, ks)) + " | best level")
    for x in out["rows"]:
        for tag in ("x", "j1", "j0"):
            h = x[tag]
            print(f"  {x['step']:4d}{' ' if x['polon_fit_step'] == x['step'] else '*'} {tag:>2} | {F(h['diag'])} | {F(h['polon_1'])} {F(h['polon_best'])} ({h['polon_best_z']:.2f}) | "
                  f"{F(h['exact_1'])} {F(h['exact_z'])} {F(h['exact_best'])} ({h['exact_best_z']:.2f}) | {F(h['dense'])} | "
                  + " ".join(F(v) for v in h["trunc_own"]) + " | " + " ".join(F(v) for v in h["trunc_best"]))
        print(f"        n_eff {x['n_eff_updates']:.0f} updates x {r} rows = {x['n_eff_updates'] * r:.0f} rows vs d = {d}; own z {x['own_z']:.2f}")
    print(f"DMM_CROSS_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

"""Is the dense d-side reference's movement drift or sampling noise? Held-out scoring on captured early-training rows.

Independence. The r = 256 rows of one step are NOT samples: on a B side row i is G a_i (a_i the i-th row of A), on an
A side row i is b_iᵀ G (b_i the i-th column of B), with ONE minibatch gradient G per step, so every row of a step
carries the same minibatch noise and a row split shares it. Independent data are different steps (different batches).
The production reference already uses every second step (lowrank_sketch_stride = 2), so the split costs nothing:
  T1 = the production dense EMA (steps t % 2 == 0, decay β^2 per update)        -- everything is FITTED on this stream
  T2 = the same EMA over the odd steps (same decay, same number of updates)     -- the held-out reference
(for comparison, "rows": the even-step EMA split into even / odd ROWS, which shares G).
Scores: J_T,w (metric_oracle.surrogate_jt), J = 1 - tr(X) / sqrt(d tr(X²)), X = Q̂^-1 T, invariant to a common
congruence, so every candidate fitted on stream 1 is kept in stream 1's whitened coordinates (D1 = diag T1 / max + δ)
and T is the reference M2 = T2 / max diag T2 + δ I whitened by that D1. Dense-vs-dense solves in fp64.
Per side, at --steps:
  floor    J(dense T1 | T2), J(dense T2 | T1); the row-split pair (mean of both directions); the step-split pair at
           the longer time constants --betas (zero-initialised EMAs: by step 300 they have seen the same rows, weighted
           more evenly).
  honest   against T2 at the same time: diagonal | polon sketched on stream 1 (level 1, best level in hindsight) |
           exact top-256 of T1 (level 1, its own level z = S2/S1, best level in hindsight) | dense T1; beside the
           in-sample values (the same objects against T1).
  stale    the objects fitted at t, used as-is in the live coordinates (as deployed: D live, the rest frozen), against
           T2 at t + lag.
  trunc    exact top-k' of T1 (k' = 32 .. 256) at its own level and at the best level, against T2; and eigenvalue
           shrinkage K_i -> z + ρ (K_i - z) of the top-256 with one ρ chosen in hindsight on T2.

    python scripts/diag/dmm_heldout.py --side 3.up_proj.B --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_leftover import eig_desc  # noqa: E402
from dmm_replay import ROWS, Sim, due, parse  # noqa: E402
from lora_playground.warm_sketch import probe_columns  # noqa: E402


def metric(T, delta):
    """M = T / max diag T + δ I and its diagonal D."""
    M = T / T.diagonal().amax()
    M = 0.5 * (M + M.T)
    M.diagonal().add_(delta)
    return M


def whiten(M, D):
    s = D.rsqrt()
    return M * s.unsqueeze(1) * s.unsqueeze(0)


def jt_dense64(Q, T):
    """J of the dense metric Q against the reference T (fp64 solve)."""
    X = torch.linalg.solve(Q.double(), T.double())
    return (1.0 - X.diagonal().sum() / (T.shape[0] * (X * X.T).sum()).sqrt()).item()


class Basis:
    """Traces of a reference C on an orthonormal basis U (columns ordered), for metrics Q̂^-1 = w P⊥ + U diag(n) Uᵀ on
    the first kk columns: J(n, w) and the J-optimal w given n."""

    def __init__(self, C, U):
        self.d = C.shape[0]
        CU = (C @ U).double()
        self.G = U.double().T @ CU
        self.G = 0.5 * (self.G + self.G.T)
        self.M = CU.T @ CU
        self.trC, self.trC2 = C.diagonal().sum().double(), C.double().square().sum()
        self.cu2 = CU.square().sum(0)

    def ab(self, kk):
        G = self.G[:kk, :kk]
        a = self.trC - G.diagonal().sum()
        b = self.trC2 - 2.0 * self.cu2[:kk].sum() + G.square().sum()
        e = self.M[:kk, :kk].diagonal() - G.square().sum(0)
        return a, b, G, e

    def J(self, n, w=None):
        """n (kk,): inverse core eigenvalues; w: inverse level (None = the best one). Returns (J, z = 1 / w)."""
        n = n.double()
        a, b, G, e = self.ab(n.numel())
        c1, c2, c3 = (n * G.diagonal()).sum(), (n * e).sum(), n @ (G.square() @ n)
        if w is None:
            w = ((a * c3 - c1 * c2) / (b * c1 - a * c2)).item()
            if not (w > 0 and math.isfinite(w)):     # no interior optimum: scan (factors 2^(1/4), 1/64 .. 64)
                w = min(((1.0 - (w_ * a + c1) / (self.d * (w_ * w_ * b + 2.0 * w_ * c2 + c3)).sqrt()).item(), w_)
                        for w_ in (2.0 ** (j / 4.0) for j in range(-24, 25)))[1]
        return (1.0 - (w * a + c1) / (self.d * (w * w * b + 2.0 * w * c2 + c3)).sqrt()).item(), 1.0 / w


def diag_j(C):
    return (1.0 - C.diagonal().sum() / (C.shape[0] * C.square().sum()).sqrt()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="64,128,200,300")
    ap.add_argument("--lags", default="50,100,200")
    ap.add_argument("--betas", default="0.995,0.998")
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
    cb, stride, every, warm = f["curvature_beta"], f["sketch_stride"], f["refresh_every"], f["refresh_warmup"]
    assert stride == 2, "the even / odd step split assumes lowrank_sketch_stride = 2"
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    p, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    steps = sorted(int(x) for x in a.steps.split(","))
    lags = [int(x) for x in a.lags.split(",")]
    betas = [float(x) for x in a.betas.split(",")]
    ks = [x for x in (int(y) for y in a.ks.split(",")) if x <= k]
    score_at = {}                                   # step -> fit steps scored there with a lag
    for s in steps:
        for lg in lags:
            if s + lg <= n:
                score_at.setdefault(s + lg, []).append(s)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    sim = Sim(parse("rule=none"), d, k, p, torch.Generator(device=dev).manual_seed(a.seed + 1), dev, U0,
              probe_columns(d, p, gen, "rademacher", torch.float32, dev))
    Z0 = lambda: torch.zeros(d, d, device=dev)
    T = {1: Z0(), 2: Z0()}
    Tr = {1: Z0(), 2: Z0()}                         # the even-step EMA split by rows
    Tb = {be: {1: Z0(), 2: Z0()} for be in betas}
    seen, last_ref = False, None
    out = dict(side=a.side, d=d, k=k, beta=cb, floor=[], honest=[], stale=[], trunc=[])
    fits = {}
    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        i = 1 if t % 2 == 0 else 2
        T[i].mul_(cb ** 2).addmm_(Z.T, Z, alpha=1.0 - cb ** 2)
        for be in betas:
            Tb[be][i].mul_(be ** 2).addmm_(Z.T, Z, alpha=1.0 - be ** 2)
        if i == 1:
            for j in (1, 2):
                Zh = Z[j - 1::2]
                Tr[j].mul_(cb ** 2).addmm_(Zh.T, Zh, alpha=1.0 - cb ** 2)
            sim.observe(Z, cb ** 2)
            seen = True
        if due(t, every, warm) and seen:
            sim.refresh(raws[t - 1], t, T[1], 1.0, False)
            last_ref = t
        if not (t in steps or t in score_at):
            continue
        M1, M2 = metric(T[1], delta), metric(T[2], delta)
        D1 = M1.diagonal().clone()
        C21 = whiten(M2, D1)                        # the held-out reference in stream 1's coordinates
        if t in score_at:
            for s in score_at[t]:
                o = fits[s]
                Bp, Be = Basis(C21, o["U"]), Basis(C21, o["V"])
                out["stale"].append(dict(fit=s, step=t, lag=t - s, diag_now=diag_j(C21),
                                         polon=Bp.J(1.0 / o["K"], 1.0)[0] if o["U_step"] == s else None,
                                         exact_1=Be.J(1.0 / o["lam"], 1.0)[0],
                                         exact_z=Be.J(1.0 / o["lam"], 1.0 / o["z"])[0],
                                         dense=jt_dense64(o["C1"], C21)))
                del Bp, Be
        if t in steps:
            # floor
            fl = dict(step=t, t1_vs_t2=jt_dense64(M1, M2), t2_vs_t1=jt_dense64(M2, M1))
            Ma, Mb = metric(Tr[1], delta), metric(Tr[2], delta)
            fl["rows"] = 0.5 * (jt_dense64(Ma, Mb) + jt_dense64(Mb, Ma))
            del Ma, Mb
            for be in betas:
                Ma, Mb = metric(Tb[be][1], delta), metric(Tb[be][2], delta)
                fl[f"beta{be:g}"] = 0.5 * (jt_dense64(Ma, Mb) + jt_dense64(Mb, Ma))
                del Ma, Mb
            out["floor"].append(fl)
            # honest
            C1 = whiten(M1, D1)
            lam, V = eig_desc(C1)
            Vk, lk = V[:, :k].clone(), lam[:k].clone()
            l64 = lam.double()
            zk = {kk: ((l64[kk:] ** 2).sum() / l64[kk:].sum()).item() for kk in ks}
            del V
            hon = dict(step=t, polon_fit_step=last_ref)
            for tag, C in (("out", C21), ("in", C1)):
                Bp, Be = Basis(C, sim.U), Basis(C, Vk)
                hon[tag] = dict(diag=diag_j(C), polon_1=Bp.J(1.0 / sim.K, 1.0)[0], polon_best=Bp.J(1.0 / sim.K)[0],
                                polon_best_z=Bp.J(1.0 / sim.K)[1], exact_1=Be.J(1.0 / lk, 1.0)[0],
                                exact_z=Be.J(1.0 / lk, 1.0 / zk[k])[0], exact_best=Be.J(1.0 / lk)[0],
                                exact_best_z=Be.J(1.0 / lk)[1], own_z=zk[k],
                                dense=jt_dense64(C1, C) if tag == "out" else 0.0)
                if tag == "out":
                    tr = dict(step=t, ks=ks, own=[], best=[], best_z=[], own_z=[])
                    for kk in ks:
                        tr["own"].append(Be.J(1.0 / lk[:kk], 1.0 / zk[kk])[0])
                        jb, zb = Be.J(1.0 / lk[:kk])
                        tr["best"].append(jb); tr["best_z"].append(zb); tr["own_z"].append(zk[kk])
                    best = (2.0, None, None)
                    for rho in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5):
                        for zz, wv in ((zk[k], 1.0 / zk[k]), (None, None)):
                            z_use = zk[k] if zz is not None else Be.J(1.0 / lk)[1]
                            J_ = Be.J(1.0 / (z_use + rho * (lk - z_use)).clamp_min(1e-8), 1.0 / z_use)[0]
                            if J_ < best[0]:
                                best = (J_, rho, z_use)
                    tr["shrink_J"], tr["shrink_rho"], tr["shrink_z"] = best
                    out["trunc"].append(tr)
                del Bp, Be
            out["honest"].append(hon)
            fits[t] = dict(U=sim.U.clone(), K=sim.K.clone(), U_step=last_ref, V=Vk, lam=lk, z=zk[k], C1=C1)
        del M1, M2, C21
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    F = lambda v: "    -" if v is None else f"{v:5.3f}"
    print(f"## {a.side} d={d} k={k}")
    print("floor: step | J(dense T1|T2) J(dense T2|T1) | row-split pair | " + " ".join(f"beta={be:g}" for be in betas))
    for x in out["floor"]:
        print(f"  {x['step']:4d} | {F(x['t1_vs_t2'])} {F(x['t2_vs_t1'])} | {F(x['rows'])} | " + " ".join(F(x[f"beta{be:g}"]) for be in betas))
    print("honest (vs held-out T2 | vs its own T1): step | diag | polon sketched lvl1, best lvl (z) | exact top-256 lvl1, own z, best lvl (z) | dense T1")
    for x in out["honest"]:
        for tag in ("out", "in"):
            h = x[tag]
            print(f"  {x['step']:4d}{'' if x['polon_fit_step'] == x['step'] else '*'} {tag:>3} | {F(h['diag'])} | {F(h['polon_1'])} {F(h['polon_best'])} ({h['polon_best_z']:.2f}) | "
                  f"{F(h['exact_1'])} {F(h['exact_z'])} {F(h['exact_best'])} ({h['exact_best_z']:.2f}; own {h['own_z']:.2f}) | {F(h['dense'])}")
    print("stale (vs T2 at fit + lag, objects as-is in the live coordinates): fit lag | diag now | polon sketched | exact top-256 lvl1, own z | dense T1")
    for x in out["stale"]:
        print(f"  {x['fit']:4d} +{x['lag']:3d} | {F(x['diag_now'])} | {F(x['polon'])} | {F(x['exact_1'])} {F(x['exact_z'])} | {F(x['dense'])}")
    print("trunc (vs T2): step | exact top-k' of T1 at its own level, k'=" + ",".join(map(str, ks)) + " | at the best level | shrinkage of top-256: J (rho, z)")
    for x in out["trunc"]:
        print(f"  {x['step']:4d} | " + " ".join(F(v) for v in x["own"]) + " | " + " ".join(F(v) for v in x["best"])
              + f" | {F(x['shrink_J'])} ({x['shrink_rho']}, {x['shrink_z']:.2f})")
    print(f"DMM_HELDOUT_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

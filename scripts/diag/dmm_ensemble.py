"""Does averaging several rank-256 metrics beat one? Ensembles over streams and over time, and a raw-row basis.

Yardstick of scripts/diag/dmm_pool.py (six interleaved step streams, J× on streams 4, 5). Everything is expressed in
ONE diagonal, D = the damped diagonal of the pooled streams 0-3 at the scoring step. An inverse metric X (d x d,
whitened coordinates) scores J× = 1 - tr(X C̄) / sqrt(d tr(X C4 X C5)).
A (--step_a): fits X_j = (1/z_j)(I - U_jU_jᵀ) + U_j Λ_j^-1 U_jᵀ of the exact top-256 of stream j alone (own level
  z_j = S2/S1), j = 0..3. For m = 1..4:
    ens_inv   mean_j X_j                      ens_met  (mean_j X_j^-1)^-1          ens_sqrt  (mean_j X_j^1/2)²
    pool_top  exact top-256 of the pooled streams 0..m-1 (one basis, the same data), own level
    pool_big  exact top-(256 m) of the pooled streams (the rank the ensemble spends), own level
    pool_dense the pooled dense reference
  and the "particle" bases on the pooled streams 0-2 (C3): W = orthonormalized newest r rows (the last step of
  streams 0-2), or r rows sampled from their last 8 steps; Rayleigh-Ritz of C3 on span(W) (U = W V, K = eig WᵀC3W),
  complement at level 1, at C3's in-sample leftover level, and at the J×-best level; beside exact top-256 of C3.
B (--step_b): the same stream-0 fits made at --times (as deployed: as-is in the live coordinates) averaged over the
  last n of them (ens_inv), for: exact top-256 of stream 0's reference; polon's sketch on stream 0, warm-started
  (probe [U | G]) and cold (probe redrawn at random at every refresh); with the subspace overlap of consecutive bases.

    python scripts/diag/dmm_ensemble.py --side 3.up_proj.B --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_cross import Cross, dense_cross  # noqa: E402
from dmm_heldout import metric, whiten  # noqa: E402
from dmm_leftover import eig_desc  # noqa: E402
from dmm_replay import Sim, due, leftover_level, parse  # noqa: E402
from lora_playground.warm_sketch import probe_columns, refresh  # noqa: E402

ROWS = "/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16_400"
NS = 6


def jx_dense(X, Ca, Cb):
    A, B = X @ Ca, X @ Cb
    return (1.0 - 0.5 * (A.diagonal().sum() + B.diagonal().sum()).double()
            / (X.shape[0] * (A.double() * B.double().T).sum()).sqrt()).item()


def lowrank_x(U, K, z, power=1.0):
    """(Q̂^-1)^power for Q̂ = z (I - UUᵀ) + U diag(K) Uᵀ."""
    X = (U * (K.pow(-power) - z ** -power)) @ U.T
    X.diagonal().add_(z ** -power)
    return X


def topk_fit(C, k):
    lam, V = eig_desc(C)
    l64 = lam.double()
    z = ((l64[k:] ** 2).sum() / l64[k:].sum()).item()
    return V[:, :k].clone(), lam[:k].clone(), z


class TSim(Sim):
    """polon's sketch on stream 0 with refreshes at given steps; cold: the probe's k columns are redrawn at random."""

    def __init__(self, cold, d, k, p, gen, dev, U0, G0):
        super().__init__(parse("rule=none"), d, k, p, gen, dev, U0, G0)
        self.cold, self.last_obs, self.seen = cold, 0, False

    def do_refresh(self, raw):
        rawc = raw.clamp_min(raw.max() * 1e-12 + 1e-30)
        U, K = refresh(self.Ny, self.Om, self.Dw, rawc, self.k, "kl")
        self.U, self.K, self.Dw = U, K, rawc
        self.G = probe_columns(self.d, self.p, self.gen, "rademacher", U.dtype, U.device)
        lead = (torch.linalg.qr(torch.randn(self.d, self.k, generator=self.gen, device=U.device)).Q if self.cold else U)
        self.Om = torch.cat([lead, self.G], 1)
        self.Ny = self.Om + U @ ((K - 1.0).unsqueeze(1) * (U.T @ self.Om))        # R̂ Om
        self.nref += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--step_a", type=int, default=200)
    ap.add_argument("--step_b", type=int, default=300)
    ap.add_argument("--times", default="128,200,250,300")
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
    times = sorted(int(x) for x in a.times.split(","))
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sims = {"warm": TSim(False, d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 1), dev, U0, G0),
            "cold": TSim(True, d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 2), dev, U0, G0)}
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    out = dict(side=a.side, d=d, k=k, A=None, B=None)
    tfits = {"exact": [], "warm": [], "cold": []}          # (step, U, K, z, D at the fit)
    for t in range(1, max(a.step_a, a.step_b) + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s == 0:
            for sim in sims.values():
                sim.observe(Z, cb ** (t - sim.last_obs))
                sim.last_obs, sim.seen = t, sim.seen or bool(Z.abs().max() > 0)
        if due(t, every, warm) or t in times:
            for sim in sims.values():
                if sim.seen:
                    sim.do_refresh(raws[t - 1])
        if t in times:
            M0 = metric(T[0], delta)
            D0 = M0.diagonal().clone()
            U, lam, z = topk_fit(whiten(M0, D0), k)
            tfits["exact"].append((t, U, lam, z, D0))
            for name, sim in sims.items():
                tfits[name].append((t, sim.U.clone(), sim.K.clone(), 1.0, D0))
            del M0
        if t == a.step_a:
            Dp = metric(sum(T[:4]) / 4, delta).diagonal().clone()
            wh = lambda Tm: whiten(metric(Tm, delta), Dp)
            C4, C5 = wh(T[4]), wh(T[5])
            A = dict(step=t, ens_inv=[], ens_met=[], ens_sqrt=[], pool_top=[], pool_big=[], pool_dense=[], single=[],
                     overlap01=None)
            Xs, Qs, Rs, Us = [], [], [], []
            for j in range(4):
                U, lam, z = topk_fit(wh(T[j]), k)
                Xs.append(lowrank_x(U, lam, z)); Rs.append(lowrank_x(U, lam, z, 0.5)); Qs.append(lowrank_x(U, lam, z, -1.0))
                Us.append(U)
                A["single"].append(Cross(C4, C5, U).J(1.0 / lam, 1.0 / z)[0])
            A["overlap_pairs"] = [((Us[i].T @ Us[j]).square().sum() / k).item() for i in range(4) for j in range(i + 1, 4)]
            for m in range(1, 5):
                A["ens_inv"].append(jx_dense(sum(Xs[:m]) / m, C4, C5))
                Qm = (sum(Qs[:m]) / m).double()
                A["ens_met"].append(jx_dense(torch.linalg.inv(Qm).float(), C4, C5))
                Rm = sum(Rs[:m]) / m
                A["ens_sqrt"].append(jx_dense(Rm @ Rm, C4, C5))
                Cp = wh(sum(T[:m]) / m)
                lam, V = eig_desc(Cp)
                l64 = lam.double()
                for key, kk in (("pool_top", k), ("pool_big", min(k * m, d // 2))):
                    z = ((l64[kk:] ** 2).sum() / l64[kk:].sum()).item()
                    A[key].append(Cross(C4, C5, V[:, :kk]).J(1.0 / lam[:kk], 1.0 / z)[0])
                A["pool_dense"].append(dense_cross(Cp, C4, C5))
                del V, Cp, Qm, Rm
            del Xs, Qs, Rs
            # particle bases on the pooled streams 0-2
            C3 = wh(sum(T[:3]) / 3)
            isq = Dp.rsqrt()
            fit_steps = [s_ for s_ in range(t, 0, -1) if s_ % NS < 3]
            newest = rows[fit_steps[0] - 1].float() * isq
            g2 = torch.Generator(device=dev).manual_seed(a.seed + 7)
            per = r // 8
            samp = torch.cat([rows[s_ - 1].float()[torch.randperm(r, generator=g2, device=dev)[:per]] for s_ in fit_steps[:8]]) * isq
            U3, lam3, z3 = topk_fit(C3, k)
            X3 = Cross(C4, C5, U3)
            A["particle"] = {"exact_top": dict(lvl1=X3.J(1.0 / lam3, 1.0)[0], own=X3.J(1.0 / lam3, 1.0 / z3)[0], best=X3.J(1.0 / lam3)[0])}
            for name, Rw in (("newest_rows", newest), ("rows_last8", samp)):
                W = torch.linalg.qr(Rw.T).Q[:, :k]
                G = W.T @ (C3 @ W)
                kap, Vg = torch.linalg.eigh(0.5 * (G + G.T).double())
                U, K = W @ Vg.float(), kap.float().clamp_min(1e-8)
                X = Cross(C4, C5, U)
                zin = leftover_level(C3, U)
                A["particle"][name] = dict(lvl1=X.J(1.0 / K, 1.0)[0], own=X.J(1.0 / K, 1.0 / zin)[0], best=X.J(1.0 / K)[0],
                                           z_in=zin, overlap_with_top=((U.T @ U3).square().sum() / k).item(),
                                           captured_trace=(kap.sum() / C3.diagonal().sum().double()).item(),
                                           top_captured_trace=(lam3.sum() / C3.diagonal().sum()).item())
            out["A"] = A
            del C3, C4, C5
        if t == a.step_b:
            Dp = metric(sum(T[:4]) / 4, delta).diagonal().clone()
            wh = lambda Tm: whiten(metric(Tm, delta), Dp)
            C4, C5 = wh(T[4]), wh(T[5])
            B = dict(step=t, times=[x[0] for x in tfits["exact"]])
            for name, fits in tfits.items():
                Xs = [lowrank_x(U, K, z) for (_, U, K, z, _) in fits]         # as deployed: as-is in the live coordinates
                B[name] = dict(each=[jx_dense(X, C4, C5) for X in Xs],
                               ens_last=[jx_dense(sum(Xs[-m:]) / m, C4, C5) for m in range(1, len(Xs) + 1)],
                               overlap_consecutive=[((fits[i][1].T @ fits[i + 1][1]).square().sum() / k).item()
                                                    for i in range(len(fits) - 1)])
                del Xs
            lam, V = eig_desc(wh(T[0]))
            B["pool_dense_p1"] = dense_cross(wh(T[0]), C4, C5)
            out["B"] = B
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    F = lambda v: f"{v:5.3f}"
    L = lambda xs: " ".join(F(v) for v in xs)
    A, B = out["A"], out["B"]
    print(f"## {a.side} d={d} k={k}")
    print(f"A, step {A['step']}, m = 1..4 (J× on streams 4, 5; one diagonal for all)")
    print(f"  single-stream top-256 fits j=0..3      : {L(A['single'])}   (pairwise subspace overlap: {L(A['overlap_pairs'])})")
    print(f"  ensemble, mean of inverse metrics      : {L(A['ens_inv'])}")
    print(f"  ensemble, mean of metrics              : {L(A['ens_met'])}")
    print(f"  ensemble, mean of inverse square roots : {L(A['ens_sqrt'])}")
    print(f"  pooled top-256 (one basis, same data)  : {L(A['pool_top'])}")
    print(f"  pooled top-(256 m)                     : {L(A['pool_big'])}")
    print(f"  pooled dense                           : {L(A['pool_dense'])}")
    print("  particle bases on pooled streams 0-2 (level 1 / in-sample level / best level):")
    for name, c in A["particle"].items():
        extra = "" if name == "exact_top" else (f"   overlap with top-256 {c['overlap_with_top']:.3f}; trace captured {c['captured_trace']:.3f} "
                                                f"(top-256: {c['top_captured_trace']:.3f}); z_in {c['z_in']:.2f}")
        print(f"    {name:<12} {F(c['lvl1'])} / {F(c['own'])} / {F(c['best'])}{extra}")
    print(f"B, step {B['step']}: stream-0 fits made at {B['times']}, as deployed")
    for name in ("exact", "warm", "cold"):
        c = B[name]
        print(f"  {name:<5} each fit alone: {L(c['each'])} | mean of the last 1..{len(c['each'])} inverse metrics: {L(c['ens_last'])} | overlap of consecutive bases: {L(c['overlap_consecutive'])}")
    print(f"  dense stream 0 alone at step {B['step']}: {F(B['pool_dense_p1'])}")
    print(f"DMM_ENSEMBLE_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

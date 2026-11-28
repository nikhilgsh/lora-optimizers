"""Directions extraction with the sketch refreshed at EVERY update (stride 1), under the one-direction diagonal.

Data the algorithm has: streams 0-2 of the six interleaved streams (scripts/diag/dmm_pool.py). The dense reference is
R_t = the mean of their running averages. Diagonal: D_t = D0_t exp(θ p1), D0 = diag(R_t) / τ + 1e-8, p1 = centred
log h, h = diag(P⊥ C0 P⊥) for the tracker's CURRENT basis (C0 = R_t in D0's coordinates), θ = the non-myopic fit of
results/dmm_dirs at step 200, held fixed. Trackers (each with its own basis and so its own D):
  sketch@prod     the streamed sketch (warm_sketch.refresh / reseed, p probes), refreshed on the production schedule
                  (powers of two, then every 200): the basis and D move only then
  sketch@1        the same, refreshed after every fit-stream update: Nyström from the streamed sketch
                  Ny = (previous rank-k model + the update's rows) [U | G], re-based to the new D, fresh probes, re-seed
  dense@1         one Nyström pass per update on the dense R_t itself from [U | G] (what a sketch that held the whole
                  average would give: separates "one pass per update" from "the re-seed keeps only a rank-k model")
At --steps, for each tracker at ITS D: overlap of its basis with the exact top-k of R_t at that D, and J× (streams
4, 5, undamped target) of both with one weights rule: K_i = the Rayleigh quotient of R_t on the direction, level by the
two-coefficient cone fit (metric_conditions.solve_atoms) on the fit pair {0,1}|{2,3}.

    python scripts/diag/refresh_every_step.py --side 3.q_proj.A --out results/refresh_every_step/3.q_proj.A.json
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from consistent_alt import Dense, jfr  # noqa: E402
from dmm_replay import due  # noqa: E402
from family_cross_optimum import NS, ROWS  # noqa: E402
from joint_family_ceiling import eig_desc  # noqa: E402
from lora_playground import metric_conditions as mc  # noqa: E402
from lora_playground.warm_sketch import probe_columns, refresh, reseed  # noqa: E402

PFIT = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="128,200,250")
    ap.add_argument("--probes", default="16")
    ap.add_argument("--variants", action="store_true", help="also the re-seed remedies and the fixed-test-matrix sketch")
    ap.add_argument("--theta", type=float, default=None)
    ap.add_argument("--dirs_dir", default="results/dmm_dirs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows = f["rows"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    k = max(min(f["rank"], d - f["oversample"]), 1)
    b6 = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    theta = a.theta
    if theta is None:
        dj = {x["step"]: x for x in json.load(open(os.path.join(a.dirs_dir, f"{a.side}_s0.json")))["rows"]}
        theta = dj[200]["theta"]["d1_nm"][0]
    edt = torch.float64 if d <= 2048 else torch.float32
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    trk = {}
    variants = []
    for p in (int(x) for x in a.probes.split(",")):
        variants += [("sketch@prod", p, 0, False), ("sketch@1", p, 0, False), ("dense@1", p, 0, False)]
    if a.variants:
        # remedies for the re-seed (16 fresh probes each): retain k + p' Ritz pairs in the re-seeded model; re-seed the
        # complement at its level instead of the identity; both
        variants += [("sketch@1", 16, 16, False), ("sketch@1", 16, 64, False), ("sketch@1", 16, 256, False), ("sketch@1", 16, 0, True),
                     ("sketch@1", 16, 64, True), ("sketch@prod", 16, 64, True)]
    for kind, p, ret, lvl in variants:
        kk = k + ret
        if kk + p > d:
            continue
        U0 = torch.linalg.qr(torch.randn(d, kk, generator=gen, device=dev)).Q
        G = probe_columns(d, p, gen, "rademacher", torch.float32, dev)
        Om, Ny = reseed(U0, torch.ones(kk, device=dev), G)
        nm = f"{kind} p={p}" + (f" retain {ret}" if ret else "") + (" level" if lvl else "")
        trk[nm] = dict(kind=kind, p=p, ret=ret, lvl=lvl, U=U0.clone(), K=torch.ones(kk, device=dev), Dw=torch.ones(d, device=dev),
                       Om=Om, Ny=torch.zeros_like(Ny), n_ref=0, seen=False)
    # the textbook streaming form: a FIXED test matrix Ω in raw coordinates, Y = R Ω accumulated exactly as R is (no
    # re-seed); in D's coordinates C (D^1/2 Ω) = D^-1/2 Y and (D^1/2 Ω)ᵀ C (D^1/2 Ω) = Ωᵀ Y: single-pass Nyström
    fixed = {}
    if a.variants:
        for p in (16, 64, 256, 1024):
            if k + p <= d:
                Omf = torch.randn(d, k + p, generator=gen, device=dev) / math.sqrt(d)
                fixed[f"fixed Ω p={p}"] = dict(Om=Omf, Y=[torch.zeros(d, k + p, device=dev) for _ in range(PFIT)])
    out = dict(side=a.side, d=d, k=k, theta=theta, rows=[])
    last = 0

    def pooled():
        R = sum(T[:PFIT]) / PFIT
        q = R.diagonal().clone()
        return R, q

    def one_dir(tr, R, q):
        """The one-direction diagonal for the tracker's current basis, in raw units (q-scale)."""
        tau = q.amax()
        D0 = q + 1e-8 * tau
        if tr["n_ref"] == 0:
            return D0
        Uq = torch.linalg.qr((tr["Dw"] / D0).sqrt().unsqueeze(1) * tr["U"][:, :k]).Q  # the basis in D0's coordinates
        s0 = D0.rsqrt()
        X = s0.unsqueeze(1) * (R @ (s0.unsqueeze(1) * Uq))
        h = (q / D0 - 2.0 * (Uq * X).sum(1) + ((Uq @ (Uq.T @ X)) * Uq).sum(1)).clamp_min(1e-12)
        p1 = h.log() - h.log().mean()
        return D0 * (theta * p1).exp()

    def do_refresh(tr, R, q):
        Dn = one_dir(tr, R, q)
        if tr["kind"] == "dense@1":
            sn = Dn.rsqrt()
            Uw = (Dn / tr["Dw"]).sqrt().unsqueeze(1) * tr["U"] if tr["n_ref"] else tr["U"]
            Om = torch.linalg.qr(torch.cat([Uw, probe_columns(d, tr["p"], gen, "rademacher", torch.float32, dev)], 1)).Q
            cm = lambda X: sn.unsqueeze(1) * (R @ (sn.unsqueeze(1) * X))
            Qm = torch.linalg.qr(cm(Om)).Q                      # the range of the sketch C [U | G]; Rayleigh-Ritz on it
            B = (Qm.T @ cm(Qm)).double()
            ev, Wv = torch.linalg.eigh(0.5 * (B + B.T))
            tr["U"], tr["K"] = (Qm @ Wv[:, -k:].flip(1).float()).contiguous(), ev[-k:].flip(0).float().clamp_min(1e-12)
        else:
            U, K = refresh(tr["Ny"], tr["Om"], tr["Dw"], Dn, k + tr["ret"], "top", cdiag=(q / Dn))
            order = K.argsort(descending=True)
            U, K = U[:, order].contiguous(), K[order]
            tr["U"], tr["K"] = U, K
            Gn = probe_columns(d, tr["p"], gen, "rademacher", torch.float32, dev)
            if tr["lvl"]:                                         # R̂ = z I + U (K - z) Uᵀ, z = the leftover's mean eigenvalue
                z = (((q / Dn).sum() - K.sum()) / (d - K.numel())).clamp_min(1e-6)
                tr["Om"] = torch.cat([U, Gn], 1)
                tr["Ny"] = z * tr["Om"] + U @ ((K - z).unsqueeze(1) * (U.T @ tr["Om"]))
            else:
                tr["Om"], tr["Ny"] = reseed(U, K, Gn)
        tr["Dw"] = Dn
        tr["n_ref"] += 1

    for t in range(1, steps[-1] + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b6).addmm_(Z.T, Z, alpha=1.0 - b6)
        if s < PFIT:
            bb = cb ** (t - last)
            last = t
            nz = bool(Z.abs().max() > 0)
            for fx in fixed.values():
                fx["Y"][s].mul_(b6).add_(Z.T @ (Z @ fx["Om"]), alpha=1.0 - b6)
            R, q = pooled()
            for tr in trk.values():
                tr["seen"] = tr["seen"] or nz
                if tr["kind"] != "dense@1":
                    Zw = Z * tr["Dw"].rsqrt()
                    tr["Ny"].mul_(bb).add_(Zw.T @ (Zw @ tr["Om"]), alpha=1.0 - bb)
                if tr["seen"] and tr["kind"] != "sketch@prod":
                    do_refresh(tr, R, q)
        if due(t, every, warm):
            R, q = pooled()
            for tr in trk.values():
                if tr["seen"] and tr["kind"] == "sketch@prod" and bool(q.max() > 0):
                    do_refresh(tr, R, q)
        if t not in steps:
            continue
        R, q = pooled()
        tau = q.amax()
        row = dict(step=t, trackers={})
        alltr = dict(trk)
        for nm, fx in fixed.items():
            Yr = sum(fx["Y"]) / PFIT
            Bm = (fx["Om"].T @ Yr).double()
            Bm = 0.5 * (Bm + Bm.T)

            def nys(Dm):
                shift = 1e-9 * Bm.diagonal().mean()
                for _ in range(8):
                    Lc, info = torch.linalg.cholesky_ex(Bm + shift * torch.eye(Bm.shape[0], dtype=torch.float64, device=dev))
                    if int(info) == 0:
                        break
                    shift = shift * 10
                Fm = torch.linalg.solve_triangular(Lc, (Dm.rsqrt().unsqueeze(1) * Yr).double().T, upper=False).T
                return torch.linalg.svd(Fm, full_matrices=False)[0][:, :k].float().contiguous()

            ft = dict(kind="fixed", p=fx["Om"].shape[1] - k, U=None, Dw=q + 1e-8 * tau, n_ref=1)
            ft["U"] = nys(ft["Dw"])
            Dn = one_dir(ft, R, q)                              # the one-direction diagonal for that basis, then the basis at it
            ft["U"], ft["Dw"] = nys(Dn), Dn
            alltr[nm] = ft
        for nm, tr in alltr.items():
            Dm = tr["Dw"]
            sm = Dm.rsqrt() * math.sqrt(tau)                     # coordinates of the tracker's D (T / τ units)

            def wh(Tx, ridge=True):
                C = sm.unsqueeze(1) * (Tx / tau) * sm.unsqueeze(0)
                C = 0.5 * (C + C.T)
                if ridge:
                    C.diagonal().add_(1e-8 * sm * sm)
                return C

            Cr = wh(R)
            lam, V = eig_desc(Cr, edt)
            Vk = V[:, :k].float().contiguous()
            fitp = Dense(wh((T[0] + T[1]) / 2), wh((T[2] + T[3]) / 2))
            held = Dense(wh(T[4]), wh(T[5]))

            def score(Ub):
                rq = (Ub * (Cr @ Ub)).sum(0).double().clamp_min(1e-30)             # Rayleigh quotients on the dense average
                w0, w = mc.solve_atoms(fitp.frame(Ub), [(1.0, -torch.ones(k, dtype=torch.float64, device=dev)), (0.0, 1.0 / rq)])
                if not bool(w0 > 0):
                    w0, w = torch.tensor(1.0), 1.0 / rq - 1.0
                w = w.clamp_min(-(1.0 - 1e-4) * float(w0))
                return jfr(held.frame(Ub), float(w0), w)[0]

            Ub = torch.linalg.qr(tr["U"][:, :k]).Q
            rec = dict(overlap=((Vk.T @ Ub).square().sum() / k).item(), J=score(Ub), J_exact=score(Vk), n_refresh=tr["n_ref"],
                       diag_logstd=(Dm / (q + 1e-8 * tau)).log().std().item())
            rec["cost"] = rec["J"] - rec["J_exact"]
            row["trackers"][nm] = rec
            print(f"  step {t} {nm:18s} overlap {rec['overlap']:.3f}  J× {rec['J']:.4f}  exact top-{k} at the same D {rec['J_exact']:.4f}  "
                  f"cost {rec['cost']:+.4f}  ({rec['n_refresh']} refreshes, diag log-std {rec['diag_logstd']:.3f})", flush=True)
            del Cr, V, fitp, held
        out["rows"].append(row)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
    out["total_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"REFRESH_EVERY_STEP_OK {a.side} rows {len(out['rows'])} of {len(steps)} θ {theta:+.2f} total {out['total_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

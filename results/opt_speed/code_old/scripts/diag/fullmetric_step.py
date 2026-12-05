"""polon's applied d-side step vs the step with the full d x d metric, on the checkpoint's own momentum.

At a checkpoint of a one-sided kl-lowrank-polar-lora run (layers of the truth accumulators):
  full     Δ* = msign(M T̃^-1/2) T̃^-1/2,  T̃ = damped truth (dside_kl_fit / head_block_score.truth, structure_kl.damp)
  current  Δ  with the metric the next step applies: D^1/2 (I + U (K - I) Uᵀ) D^1/2 (realized_dside_metric parts)
  zres     same U, K/z:  z = s2/s1 of the spectrum the rank-k part leaves, R = D^-1/2 T̃ D^-1/2 (normalized to
           unit mean diagonal): s1 = tr R - Σ λ_U, s2 = tr R² - Σ λ_U², λ_U = diag(Uᵀ R U)
  best     same U, K/z at the z (grid) that best matches Δ* for this M (oracle of the rescale)
  diag     D only
M = the stored momentum (m_A, r x d; m_B transposed). Score: 1 - cos(Δ, Δ*) (scale-free; the merged rule sets the size).
For B, the step Q^-1/2 msign(Q^-1/2 M_B) is the transpose of the A form on M_Bᵀ.

    python scripts/diag/fullmetric_step.py --ckpt <ckpt> --acc a.pt[,b.pt] --out <json>
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import load_frozen, merge  # noqa: E402
from head_block_score import truth  # noqa: E402
from structure_kl import damp  # noqa: E402


def isqrt(S):
    w, V = torch.linalg.eigh(0.5 * (S + S.T))
    return (V * w.clamp_min(1e-30).rsqrt()) @ V.T


def step(M, W):
    """msign(M W) Wᵀ (W W^T = metric^-1 up to a rotation on the right: the same step as the symmetric root)."""
    U_, _, Vh = torch.linalg.svd(M @ W, full_matrices=False)
    return U_ @ Vh @ W.T


def cosd(a, b):
    return 1 - ((a * b).sum() / (a.norm() * b.norm())).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--acc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--matched", action="store_true", help="reference damped like the step's own diagonal")
    a = ap.parse_args()
    dev = torch.device("cuda")
    pays = [torch.load(p, map_location="cpu", weights_only=False) for p in a.acc.split(",")]
    pay = merge(pays) if len(pays) > 1 else pays[0]
    names = {int(i): tuple(v) for i, v in pay["meta"]["names"].items()}
    layers = sorted({L for L, _ in names.values()})
    fz = load_frozen(a.ckpt, layers, dev)
    opt = fz["opt"]
    rows = []
    for i, (L, mod) in sorted(names.items()):
        S = opt.pair_state[i]
        idxs = next(ix for ix in opt._lr_groups if i in ix)
        g = opt._lowrank_group(list(idxs))
        Q, P = S["Q"].float(), S["P"].float()
        for side in "AB":
            if f"{i}|H{side}0" not in pay["acc"]:
                continue
            x, other = (Q, P) if side == "A" else (P, Q)
            D = opt._rdinv(x, partner_trace=other.sum(-1, keepdim=True)).square().reciprocal().double().to(dev)
            U, km1, _ = g[side]
            U = U[list(idxs).index(i)].double().to(dev)
            K = km1[list(idxs).index(i)].double().to(dev) + 1.0
            opt._lr_cache = {}
            T, _ = truth(pay, i, side, dev)
            if a.matched:   # reference damped exactly as the step's diagonal: D = ca q + cb  =>  T_ref = ca T + cb I
                q = x.double().to(dev)
                A_ = torch.stack([q, torch.ones_like(q)], 1)
                ca, cb = torch.linalg.lstsq(A_, D.unsqueeze(1)).solution.squeeze(1).tolist()
                fit_err = ((A_ @ torch.tensor([ca, cb], dtype=torch.float64, device=dev) - D).abs().max() / D.max()).item()
                Tt = ca * T.double() + cb * torch.eye(T.shape[0], dtype=torch.float64, device=dev)
            else:
                Tt, fit_err = damp(T, pay["meta"]["delta"]), 0.0
            M = (S["m_A"] if side == "A" else S["m_B"].T).double().to(dev)
            ds = D.sqrt()
            # W = D^-1/2 (I + U (K^-1/2 - 1) Uᵀ): W Wᵀ = metric^-1 (UᵀU = I), O(d k) instead of an eigh
            wfac = lambda Kv: (1.0 / ds)[:, None] * (U * (Kv.rsqrt() - 1)) @ U.T + torch.diag(1.0 / ds)
            ref = step(M, isqrt(Tt.float()).double())   # fp32 eigh: T̃ is damped (cond <= ~1e4)
            # z from the truth's spectrum in the step's own whitening (D), normalized to unit mean diagonal
            R = Tt / ds[:, None] / ds[None, :]
            R = R / R.diagonal().mean()
            lu = (U * (R @ U)).sum(0)
            s1 = R.diagonal().sum() - lu.sum()
            s2 = (R * R).sum() - (lu * lu).sum()
            z = (s2 / s1).item()
            sc = {"diag": cosd(step(M, torch.diag(1.0 / ds)), ref),
                  "current": cosd(step(M, wfac(K)), ref),
                  "zres": cosd(step(M, wfac(K / z)), ref)}
            grid = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5]
            gz = [cosd(step(M, wfac(K / zz)), ref) for zz in grid]
            sc["best"], zb = min(zip(gz, grid))
            # oracle U: the reference's own top-k eigenvectors in the step's whitening, exact eigenvalues
            Rw = Tt / ds[:, None] / ds[None, :]
            lam, V = torch.linalg.eigh(Rw.float())
            lam, V = lam.double(), V.double()
            for kk in (U.shape[1], 2 * U.shape[1]):
                if kk >= D.numel():
                    continue
                Uo, Ko = V[:, -kk:], lam[-kk:].clamp_min(1e-12)
                Wo = (1.0 / ds)[:, None] * (Uo * (Ko.rsqrt() - 1)) @ Uo.T + torch.diag(1.0 / ds)
                sc[f"oracle{kk}"] = cosd(step(M, Wo), ref)
            # diagonal-core fit (static oracle): R̂^-1 = I + U diag(x) Uᵀ maximizing (d + bᵀx)^2 / (v + 2qᵀx + xᵀTx),
            # stats from the reference in the step's whitening (R = Rw normalized to unit mean diagonal)
            Rn = Rw / Rw.diagonal().mean()
            RU = Rn @ U
            Bm = U.T @ RU
            bb, qq, vv = Bm.diagonal(), (RU * RU).sum(0), (Rn * Rn).sum()
            k = U.shape[1]
            Mq = torch.zeros(k + 1, k + 1, dtype=torch.float64, device=dev)
            Mq[0, 0], Mq[0, 1:], Mq[1:, 0], Mq[1:, 1:] = vv, qq, qq, Bm * Bm
            cvec = torch.cat([torch.tensor([float(Rn.shape[0])], dtype=torch.float64, device=dev), bb])
            y = torch.linalg.solve(Mq + 1e-9 * Mq.diagonal().mean() * torch.eye(k + 1, dtype=torch.float64, device=dev), cvec)
            xg = (y[1:] / y[0]).clamp_min(-0.999)            # inverse gains a = 1 + x > 0
            ainv = 1.0 + xg                                    # K^-1 diag: W = D^-1/2 (I + U (a^1/2 - 1) Uᵀ)
            Wd = (1.0 / ds)[:, None] * (U * (ainv.sqrt() - 1)) @ U.T + torch.diag(1.0 / ds)
            sc["diagfit"] = cosd(step(M, Wd), ref)
            sc["frac_clamped"] = (y[1:] / y[0] < -0.999).float().mean().item()
            # M-aware P (the exactness construction): in the step's whitening h = M D^-1/2, X = Rw^-1 hᵀ.
            # rank 2r, always PD: U2 = orth([X, Rw X]), core = U2ᵀ Rw U2  =>  R̂^-1 hᵀ = Rw^-1 hᵀ exactly.
            h = M / ds[None, :]
            Xw = torch.linalg.solve(Rw, h.T)
            dd = Rw.shape[0]
            if 2 * k < dd:
                U2 = torch.linalg.qr(torch.cat([Xw, Rw @ Xw], 1)).Q
                Kc = U2.T @ Rw @ U2
                wk, Vk = torch.linalg.eigh(0.5 * (Kc + Kc.T))
                Kih = (Vk * wk.clamp_min(1e-30).rsqrt()) @ Vk.T
                W2 = (1.0 / ds)[:, None] * (U2 @ (Kih - torch.eye(2 * k, dtype=torch.float64, device=dev)) @ U2.T) \
                    + torch.diag(1.0 / ds)
                sc["maware512"] = cosd(step(M, W2), ref)
            # rank r (Nyström on R - I, the pasted construction): R̂ = I + E X (Xᵀ E X)^-1 Xᵀ E, E = Rw - I; PD not guaranteed
            E = Rw - torch.eye(dd, dtype=torch.float64, device=dev)
            EX = E @ Xw
            Vr = torch.linalg.qr(EX).Q
            Cr = Vr.T @ EX @ torch.linalg.solve(Xw.T @ EX, EX.T @ Vr)
            Cr = 0.5 * (Cr + Cr.T)
            wr, Vc = torch.linalg.eigh(torch.eye(k, dtype=torch.float64, device=dev) + Cr)
            sc["maware256_mineig"] = wr.min().item()
            if wr.min() > 0:
                Kih = (Vc * wr.rsqrt()) @ Vc.T
                W1 = (1.0 / ds)[:, None] * (Vr @ (Kih - torch.eye(k, dtype=torch.float64, device=dev)) @ Vr.T) \
                    + torch.diag(1.0 / ds)
                sc["maware256"] = cosd(step(M, W1), ref)
            sc["fit_err"] = fit_err
            rows.append(dict(layer=L, module=mod, side=side, d=D.numel(), z=z, zbest=zb, **sc))
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(ckpt=a.ckpt, acc=a.acc, rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

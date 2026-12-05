"""Linearized stochastic central-flow prediction for toy.py's grid (derivation.md section 3), CPU float64.

Around the teacher A*: H = full-batch Hessian at A*, C = per-sample gradient covariance at A* (label noise),
x0 = vec(0 - A*). Per config (alpha, rho, eta), P = I_r (x) diag(y), H~ = P^1/2 H P^1/2 = V Lam V^T:
  mean (stationary-flow, per mode i):   x~_i(t) = exp(-lam_i E(t)) x~_i(0),  E(t) = sum_s eps_s,  x~ = V^T P^-1/2 x
  eps_t = eta / sqrt(nu_t),  nu_t = ||P H x(t)||^2 + KAPPA_N tr(P C P) / B                       (eq. N1)
  covariance (per mode, exact discrete Nesterov-EMA Lyapunov at step eps_T): Sig~_ii(eps)                (eq. N3)
  predicted eval excess = 1/2 x(T)^T H x(T) + 1/2 sum_i lam_i Sig~_ii
Also reports the shape statistics of the spectrum {lam_i}: cv2 = Var(a)/E[a^2] and lam_max/mean (eq. D1-D2).
usage: python predict.py  -> predict.json (reads grid.json for the configs and T)
"""
import json
import math
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling standalone script, not a package
import toy  # noqa: E402

OUT = toy.OUT
B1, KN, BATCH = toy.B1, toy.KAPPA_N, 64


def per_mode_var(eps_lam, eps, c_ii, batch):
    """Stationary var of x~_i for Nesterov-EMA momentum, linear mode with curvature lam, noise var c_ii / batch.
    state s = (x, m_prev); g = lam x + xi; m = b m_prev + (1-b) g; x' = x - eps (b m + (1-b) g)."""
    b = B1
    el = eps_lam
    N = el.shape[0]
    F = np.zeros((N, 2, 2))
    F[:, 0, 0] = 1 - el * (b * (1 - b) + (1 - b))
    F[:, 0, 1] = -eps * b * b * np.ones(N)  # coefficient on m_prev is -eps b^2 (m_prev in gradient units)
    F[:, 1, 0] = (1 - b) * el / np.maximum(eps, 1e-300)  # m in gradient units: (1-b) lam x
    F[:, 1, 1] = b
    bv = np.stack([-eps * (b * (1 - b) + (1 - b)) * np.ones(N), (1 - b) * np.ones(N)], 1)
    rho = np.abs(np.linalg.eigvals(F)).max(1)
    K = np.einsum("nij,nkl->nikjl", F, F).reshape(N, 4, 4)
    rhs = (bv[:, :, None] * bv[:, None, :]).reshape(N, 4) * (c_ii / batch)[:, None]
    S = np.full((N, 4), np.inf)
    ok = rho < 1
    S[ok] = np.linalg.solve(np.eye(4)[None] - K[ok], rhs[ok][..., None])[..., 0]
    return S[:, 0], rho


def main():
    P = toy.make_problem()
    G = json.load(open(OUT + "grid.json"))
    cfgs, T = G["cfgs"], G["T"]
    X, Bm, Y = P["X"].double().cpu(), P["B"].double().cpu(), P["Y"].double().cpu()
    Xe, Ye = P["Xe"].double().cpu(), P["Ye"].double().cpu()
    ws = P["As"].double().cpu().reshape(-1)
    H = toy.hess(ws, Xe, Bm, Ye).numpy()  # population (noiseless-eval) Hessian at A*
    H = 0.5 * (H + H.T)
    per = torch.func.vmap(torch.func.grad(toy.loss_single), in_dims=(None, 0, None, 0))(ws, X[:, None], Bm, Y[:, None])
    per = per.numpy()
    gm = per.mean(0)
    C = (per - gm).T @ (per - gm) / per.shape[0]
    x0 = -ws.numpy()
    lam = P["lam"].double().cpu()
    out = []
    for c in cfgs:
        y = toy.gains(lam, c["alpha"], c["rho"]).numpy()
        pv = np.tile(y, toy.r)
        sq = np.sqrt(pv)
        Ht = sq[:, None] * H * sq[None, :]
        Lam, V = np.linalg.eigh(Ht)
        Lam = np.maximum(Lam, 0.0)
        xt0 = V.T @ (x0 / sq)
        trPCP = float(np.sum((pv[:, None] * C * pv[None, :]).diagonal()))
        Ct = V.T @ (sq[:, None] * C * sq[None, :]) @ V
        HPH = Ht @ (pv[:, None] * Ht)  # x~^T H~ P H~ x~ = ||P H x||^2 in raw coords (x = P^1/2 x~)
        HPHv = V.T @ HPH @ V
        E, eps = 0.0, None
        for t in range(T):
            xt = np.exp(-Lam * E) * xt0
            nu = float(xt @ HPHv @ xt) + KN * trPCP / BATCH
            eps = c["eta"] / math.sqrt(nu)
            E += eps
        xt = np.exp(-Lam * E) * xt0
        var, rho_spec = per_mode_var(eps * Lam, eps, np.diag(Ct), BATCH)
        excess = 0.5 * float(np.sum(Lam * xt ** 2)) + 0.5 * float(np.sum(Lam * var))
        a = Lam[Lam > 1e-10 * Lam.max()]
        out.append(dict(**c, pred_eval=excess, eps_T=eps, edge=float(eps * Lam.max() * toy.GAMMA / 2),
                        cv2=float(a.var() / np.mean(a ** 2)), lmax_over_mean=float(a.max() / a.mean()),
                        floor=0.5 * float(np.sum(Lam * var)), mean_part=0.5 * float(np.sum(Lam * xt ** 2))))
    json.dump(out, open(OUT + "predict.json", "w"))
    print("done", len(out))


if __name__ == "__main__":
    main()

"""Central-flow toy for the normalized, d-side-preconditioned step (derivation.md).

Model: f(x) = tanh(B A x), A in R^{r x d} trained, B in R^{m x r} fixed (one factor side), MSE loss.
Inputs x ~ N(0, diag(lam)), lam_j = j^{-XA}. Teacher y = tanh(B A* x) + sigma_n * noise, with A* columns scaled
by lam^{-1/2} so that every input coordinate carries the same share of the preactivation (whitened signal isotropic).
State-dependent curvature: the Hessian in A is E[(B^T J(x) B) (x) x x^T] with J = tanh'-weights that move with A.

Step (one side, the rest fixed): m <- b1 m + (1-b1) g ; mh = b1 m + (1-b1) g (Nesterov, b1 = 0.9)
  linear: u = mh Y            polar: u = msign(mh Y^{1/2}) Y^{1/2}           A <- A - eta u / ||u||_F
Y = diag(y), y_j = lam_j^{-alpha} * (rho if j in top-10% curvature coordinates else 1).
rho > 1 mimics Phi (more gain on high-curvature coordinates); rho = 1 the candidate. By scale invariance of the
normalized step, rho also equals 1 / (relative bulk gain), i.e. raising the level l on the complement <=> rho < 1.

usage: python toy.py grid   -> grid.json   (all configs batched: alpha x rho x eta x {det, sgd} x {linear, polar})
       python toy.py flow   -> flow.json   (deterministic discrete runs vs the predicted central flow, 2 arms)
"""
import json
import math
import sys
import time

import torch

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
OUT = "/mnt/home/nghosh/lora/results/central_flow/"
d, r, m, n = 64, 8, 16, 4096
XA, SIGN, PRE_STD = 1.5, 0.3, 1.5
B1 = 0.9
GAMMA = (1 - B1) * (1 + 2 * B1) / (1 + B1)  # period-2 gain of Nesterov EMA momentum (derivation.md eq. M1)
KAPPA_N = (1 - B1) ** 2 * ((1 + B1) ** 2 + B1 ** 4 / (1 - B1 ** 2))  # white-noise variance gain (eq. M2)
NTOP = int(math.ceil(0.1 * d))


def make_problem(seed=0):
    g = torch.Generator().manual_seed(seed)
    lam = torch.arange(1, d + 1, dtype=torch.float64) ** (-XA)
    X = torch.randn(n, d, generator=g, dtype=torch.float64) * lam.sqrt()
    Bm = torch.randn(m, r, generator=g, dtype=torch.float64) / math.sqrt(r)
    As = torch.randn(r, d, generator=g, dtype=torch.float64) / (d * lam).sqrt()
    pre = X @ As.T @ Bm.T
    As = As * (PRE_STD / pre.std())
    Yt = torch.tanh(X @ As.T @ Bm.T) + SIGN * torch.randn(n, m, generator=g, dtype=torch.float64)
    Xe = torch.randn(n, d, generator=g, dtype=torch.float64) * lam.sqrt()
    Ye = torch.tanh(Xe @ As.T @ Bm.T)  # noiseless eval target
    f = lambda t: t.float().to(dev)
    return dict(lam=f(lam), X=f(X), B=f(Bm), Y=f(Yt), Xe=f(Xe), Ye=f(Ye), As=f(As))


def loss_batched(A, X, Bm, Y):
    """A: (C, r, d). Returns per-config mean loss 0.5 * mean_n ||tanh(BAx) - y||^2."""
    F = torch.tanh(torch.einsum("nd,crd,mr->cnm", X, A, Bm))
    return 0.5 * (F - Y).square().sum(-1).mean(-1)


def grad_batched(A, X, Bm, Y):
    Z = torch.einsum("nd,crd->cnr", X, A)
    F = torch.tanh(Z @ Bm.T)
    dP = (F - Y) * (1 - F * F) / X.shape[0]
    dZ = dP @ Bm
    return torch.einsum("cnr,nd->crd", dZ, X)


def msign(M):
    """(M M^T)^{-1/2} M for r <= d (full row rank), via a batched r x r eigh in float64."""
    G = (M @ M.transpose(-1, -2)).double()
    ev, V = torch.linalg.eigh(G)
    Gi = (V * ev.clamp_min(ev.amax(-1, keepdim=True) * 1e-12).rsqrt()[..., None, :]) @ V.transpose(-1, -2)
    return (Gi.to(M.dtype)) @ M


def gains(lam, alpha, rho):
    y = lam ** (-alpha)
    y = y.clone()
    y[:NTOP] *= rho  # lam is sorted descending: first NTOP = highest curvature coordinates
    return y / y.mean()


def run_grid(P, cfgs, T, batch, polar, seed=1, log_every=50, keep_traj=False):
    C = len(cfgs)
    Ys = torch.stack([gains(P["lam"], c["alpha"], c["rho"]) for c in cfgs])  # (C, d)
    eta = torch.tensor([c["eta"] for c in cfgs], device=dev)
    A = torch.zeros(C, r, d, device=dev)
    mom = torch.zeros_like(A)
    gen = torch.Generator(device=dev).manual_seed(seed)
    logs = {k: [] for k in ["step", "loss", "eval", "nu", "cos_prog"]}
    traj = []
    for t in range(T):
        if batch is None:
            Xb, Yb = P["X"], P["Y"]
        else:
            idx = torch.randint(0, n, (batch,), device=dev, generator=gen)
            Xb, Yb = P["X"][idx], P["Y"][idx]
        g = grad_batched(A, Xb, P["B"], Yb)
        mom = B1 * mom + (1 - B1) * g
        mh = B1 * mom + (1 - B1) * g
        if polar:
            s = Ys.sqrt()[:, None, :]
            u = msign(mh * s) * s
        else:
            u = mh * Ys[:, None, :]
        nu = u.flatten(1).norm(dim=1)
        A = A - eta[:, None, None] * u / nu[:, None, None]
        if keep_traj:
            traj.append(A.detach().cpu())
        if t % log_every == 0 or t == T - 1:
            logs["step"].append(t)
            logs["loss"].append(loss_batched(A, P["X"], P["B"], P["Y"]).tolist())
            logs["eval"].append(loss_batched(A, P["Xe"], P["B"], P["Ye"]).tolist())
            logs["nu"].append(nu.tolist())
    out = dict(logs=logs)
    if keep_traj:
        out["traj"] = torch.stack(traj)  # (T, C, r, d)
    return out


# ---------- full-batch Hessian machinery (single config, float64 on device) ----------
def loss_single(a_flat, X, Bm, Y):
    A = a_flat.view(r, d)
    F = torch.tanh(X @ A.T @ Bm.T)
    return 0.5 * (F - Y).square().sum(-1).mean()


def hess(a_flat, X, Bm, Y):
    return torch.func.hessian(loss_single)(a_flat, X, Bm, Y)


def pen_grad(a_flat, e, X, Bm, Y):
    """grad_w (e^T H(w) e) with e fixed (third derivative contracted twice), via double autograd."""
    def eHe(w):
        gfun = lambda w_: torch.func.grad(loss_single)(w_, X, Bm, Y)
        _, hv = torch.func.jvp(gfun, (w,), (e,))
        return (e * hv).sum()
    return torch.func.grad(eHe)(a_flat)


def precond_vec(y):
    """vec(A) is row-major (r, d): P = I_r (x) diag(y) -> diagonal of length r*d."""
    return y.repeat(r)


def eff_sharpness(a_flat, pv, P64):
    H = hess(a_flat, *P64)
    s = pv.sqrt()
    Ht = s[:, None] * H * s[None, :]
    ev, V = torch.linalg.eigh(Ht)
    return ev, V, H


def central_flow(P, alpha, rho, eta, T, dt=1.0, every=25):
    """One-unstable-eigenvalue NGD-with-momentum central flow (derivation.md eqs. CF1-CF3)."""
    P64 = (P["X"].double(), P["B"].double(), P["Y"].double())
    y = gains(P["lam"], alpha, rho).double()
    pv = precond_vec(y)
    w = torch.zeros(r * d, device=dev, dtype=torch.float64)
    rec = {k: [] for k in ["t", "L", "Lpred", "S_eff", "eps", "trSigma", "regime", "gap12", "f_prog"]}
    for k in range(int(T / dt)):
        g = torch.func.grad(loss_single)(w, *P64)
        H = hess(w, *P64)
        sq = pv.sqrt()
        Ht = sq[:, None] * H * sq[None, :]
        # warm-started subspace iteration (4 vectors, 8 sweeps) + Rayleigh-Ritz for the top eigenpair of H~
        Qs = torch.linalg.qr(Ht @ Qs)[0] if k > 0 else torch.linalg.qr(torch.randn(r * d, 4, device=dev, dtype=torch.float64))[0]
        for _ in range(8):
            Qs = torch.linalg.qr(Ht @ Qs)[0]
        evs, Vs = torch.linalg.eigh(Qs.T @ Ht @ Qs)
        S, v = evs[-1], Qs @ Vs[:, -1]
        ev = evs
        Pg = pv * g
        nPg = Pg.norm()
        eps_st = eta / nPg
        if eps_st * GAMMA * S < 2:  # stable NGD flow
            eps, s2, pen, regime = eps_st, 0.0, torch.zeros_like(w), 0
            eHe = 0.0
        else:
            eps = 2.0 / (GAMMA * S)
            s2 = eta ** 2 / 4 - (nPg / (GAMMA * S)) ** 2
            s2 = max(float(s2), 0.0)
            e = pv.sqrt() * v
            e = e / e.norm()
            pen = 0.5 * s2 * pen_grad(w, e, *P64)
            eHe = float(e @ H @ e)
            regime = 1
        L = float(loss_single(w, *P64))
        if k % int(every / dt) == 0:
            rec["t"].append(k * dt)
            rec["L"].append(L)
            rec["Lpred"].append(L + 0.5 * s2 * eHe)
            rec["S_eff"].append(float(S))
            rec["eps"].append(float(eps))
            rec["trSigma"].append(s2)
            rec["regime"].append(regime)
            rec["gap12"].append(float(ev[-2] / ev[-1]))
            print(f"flow t={k*dt:.0f} L={L:.4f} S={float(S):.2f} eps*g*S={float(eps*GAMMA*S):.3f} trS={s2:.2e} reg={regime}", flush=True)
            rec["f_prog"].append(float((eps * nPg / eta) ** 2))
        w = w - dt * eps * pv * (g + pen)
    return rec, w


def discrete_diag(P, alpha, rho, eta, T, every=25, win=10):
    """Deterministic discrete run with per-step trajectory: smoothed path, empirical Sigma, S_eff, eps."""
    cfg = [dict(alpha=alpha, rho=rho, eta=eta)]
    out = run_grid(P, cfg, T, None, polar=False, keep_traj=True, log_every=1)
    tr = out["traj"][:, 0].reshape(T, -1).double()  # (T, r*d)
    nu = torch.tensor([x[0] for x in out["logs"]["nu"]], dtype=torch.float64)
    P64 = (P["X"].double(), P["B"].double(), P["Y"].double())
    y = gains(P["lam"], alpha, rho).double()
    pv = precond_vec(y)
    rec = {k: [] for k in ["t", "L_raw_avg", "L_smooth", "S_eff_raw", "S_eff_smooth", "eps_avg", "trSigma_emp",
                           "osc_frac_topdir"]}
    ker = torch.ones(2 * win + 1, dtype=torch.float64) / (2 * win + 1)
    Ls = torch.tensor(out["logs"]["loss"], dtype=torch.float64)[:, 0]
    for t0 in range(win, T - win, every):
        sl = slice(t0 - win, t0 + win + 1)
        wbar = tr[sl].mean(0)
        dev_ = tr[sl] - wbar
        trS = float(dev_.square().sum(1).mean())
        wb = wbar.to(dev)
        evb, Vb, _ = eff_sharpness(wb, pv, P64)
        evr, _, _ = eff_sharpness(tr[t0].to(dev), pv, P64)
        e = (pv.sqrt() * Vb[:, -1]).cpu()
        e = e / e.norm()
        osc_top = float(((dev_ @ e) ** 2).mean() / max(trS, 1e-30))
        rec["t"].append(t0)
        rec["L_raw_avg"].append(float(Ls[sl].mean()))
        rec["L_smooth"].append(float(loss_single(wb, *P64)))
        rec["S_eff_raw"].append(float(evr[-1]))
        rec["S_eff_smooth"].append(float(evb[-1]))
        rec["eps_avg"].append(float((eta / nu[sl]).mean()))
        rec["trSigma_emp"].append(trS)
        rec["osc_frac_topdir"].append(osc_top)
    return rec


if __name__ == "__main__":
    mode = sys.argv[1]
    P = make_problem()
    t0 = time.time()
    if mode == "grid":
        T = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
        alphas, rhos = [0.5, 1.0, 1.5], [0.25, 0.5, 1.0, 2.0, 4.0]
        etas = [0.0025 * 2 ** k for k in range(7)]
        cfgs = [dict(alpha=a, rho=p, eta=e) for a in alphas for p in rhos for e in etas]
        res = dict(cfgs=cfgs, T=T, GAMMA=GAMMA, KAPPA_N=KAPPA_N, runs={})
        for regime, batch in [("det", None), ("sgd", 64)]:
            for polar in [False, True]:
                key = f"{regime}_{'polar' if polar else 'linear'}"
                o = run_grid(P, cfgs, T, batch, polar)
                res["runs"][key] = o["logs"]
                print(key, f"{time.time() - t0:.1f}s", flush=True)
        json.dump(res, open(OUT + "grid.json", "w"))
    elif mode == "flow":
        T = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
        alpha, eta = float(sys.argv[3]), float(sys.argv[4])
        res = {}
        for rho in [1.0, 2.0]:
            cf, _ = central_flow(P, alpha, rho, eta, T)
            dd = discrete_diag(P, alpha, rho, eta, T)
            res[str(rho)] = dict(flow=cf, disc=dd)
            print("rho", rho, f"{time.time() - t0:.1f}s", flush=True)
        json.dump(dict(alpha=alpha, eta=eta, T=T, GAMMA=GAMMA, res=res),
                  open(OUT + f"flow_a{alpha}_eta{eta}.json", "w"))


if __name__ == "__main__" and sys.argv[1] == "diag":
    # discrete full-batch runs only: test CF1-CF2 (eps gamma S~ -> 2, trSigma -> eta^2/4 - ||P g||^2/(gamma S~)^2)
    P = make_problem()
    T, alpha, eta = int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    res = {}
    for rho in [1.0, 2.0]:
        dd = discrete_diag(P, alpha, rho, eta, T, every=100)
        dd["edge"] = [e * GAMMA * s for e, s in zip(dd["eps_avg"], dd["S_eff_smooth"])]
        dd["trSigma_pred_upper"] = eta ** 2 / 4
        res[str(rho)] = dd
        print("rho", rho, "edge(last 5)", [round(x, 3) for x in dd["edge"][-5:]],
              "trS_emp/(eta^2/4) (last 5)", [round(x / (eta ** 2 / 4), 3) for x in dd["trSigma_emp"][-5:]],
              "osc share on top dir", [round(x, 3) for x in dd["osc_frac_topdir"][-5:]], flush=True)
    json.dump(dict(alpha=alpha, eta=eta, T=T, GAMMA=GAMMA, res=res), open(OUT + f"diag_a{alpha}_eta{eta}.json", "w"))

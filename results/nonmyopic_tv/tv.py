"""Time-varying per-direction gains on a linear decay: optimal control of the final loss (CPU, about a minute).

Model (same toy as results/nonmyopic/toy.py): direction j has loss ½ h_j x², gradient h_j x + ξ, Var ξ = n_j,
step Δx = -q (gradient) with per-step gain q_t = ε_t y_j(t), schedule ε_t = ε0 (1 - t/T). The shape obeys
Σ_j y_j(t)² ν n_j = 1 at every step. n_j = τ_j = j^-1.2, h_j = n_j / c, signal s_j² = σ̄ n_j w_j with σ̄ = 0.05 ν,
x_j0 = s_j / h_j, no initial fluctuation. Exact discrete SGD recursion (no momentum) on u_j := E[x_j²]:
    u_{t+1} = (1 - q_t h)² u_t + q_t² n,     L = ½ Σ_j h_j u_j(T).
Momentum enters through ν only; every rule is also scored with the exact EMA-Nesterov recursion.

Solvers and rules (all obey the norm at every step):
    pmp          per-step optimum by forward-backward sweep of the discrete Pontryagin conditions
    direct K     direct optimization (L-BFGS) of y piecewise constant in K equal time blocks; K = 1 is the best fixed shape
    myopic       y ∝ SNR_j / (h_j + θ(t)), θ(t) from the norm at ε(t)  (Proposition 1 of optimal_metric.md; θ ~ 1/ε)
    myo_state    pmp formula with D = 1 and the current u_j (no look-ahead), θ(t) from the norm
    online       pmp formula with the current u_j and D_j estimated from the previous step's y and the planned schedule
    pmp_constθ   pmp formula (oracle u, D from a converged pmp run of the same rule) with θ held constant, best θ on a grid
"""
import json
import math
import sys
import time

import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def nu(beta=0.9, n=4000):
    a = (1 - beta) * beta ** (np.arange(n) + 1.0)
    a[0] = 1 - beta ** 2
    return float((a ** 2).sum())


NU = nu(0.9)


def config(name, d=200, alpha=1.2, c=30.0, T=2000, eps0=1.0, scatter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    tau = np.arange(1, d + 1, dtype=np.float64) ** -alpha
    n = tau.copy()
    h = n / c
    w = np.exp(scatter * rng.standard_normal(d) - scatter ** 2 / 2) if scatter > 0 else np.ones(d)
    s2 = 0.05 * NU * n * w
    eps = eps0 * (1 - np.arange(T) / T)
    return dict(name=name, n=n, h=h, s2=s2, x0sq=s2 / h ** 2, eps=eps, T=T, c=c)


def normalize(y, n):
    """Rows of y (..., d) scaled to Σ y² ν n = 1."""
    return y / np.sqrt((y ** 2 * NU * n).sum(-1, keepdims=True))


# ---------------------------------------------------------------- losses
def loss_sgd(Y, cfg):
    """Exact final loss of the discrete SGD recursion, Y (T, d) per-step shapes."""
    h, n, eps = cfg["h"], cfg["n"], cfg["eps"]
    u = cfg["x0sq"].copy()
    for t in range(cfg["T"]):
        q = eps[t] * Y[t]
        u = (1 - q * h) ** 2 * u + q * q * n
    return 0.5 * float((h * u).sum())


def loss_sgd_torch(Y, h, n, eps, x0sq):
    """Vectorized form of loss_sgd: u_T = Π a_t u_0 + Σ_t b_t Π_{s>t} a_s, a = (1 - q h)², b = q² n."""
    q = eps[:, None] * Y
    la = torch.log((1 - q * h) ** 2)
    tail = torch.flip(torch.cumsum(torch.flip(la, [0]), 0), [0]) - la      # Σ_{s>t} log a_s
    uT = torch.exp(la.sum(0)) * x0sq + (q * q * n * torch.exp(tail)).sum(0)
    return 0.5 * (h * uT).sum()


def loss_mom(Y, cfg, beta=0.9):
    """Exact final loss of the EMA-Nesterov recursion (optim.py cw_nesterov): m' = βm + (1-β)g, step uses βm' + (1-β)g."""
    h, n, eps = cfg["h"], cfg["n"], cfg["eps"]
    b2 = beta * beta
    mx = np.sqrt(cfg["x0sq"])
    mm = np.zeros_like(h)
    Cxx, Cxm, Cmm = np.zeros_like(h), np.zeros_like(h), np.zeros_like(h)
    for t in range(cfg["T"]):
        qt = eps[t] * Y[t]
        a = 1 - qt * (1 - b2) * h
        bm = -qt * b2
        bx = -qt * (1 - b2)
        c_ = (1 - beta) * h
        mx, mm = a * mx + bm * mm, c_ * mx + beta * mm
        nCxx = a * a * Cxx + 2 * a * bm * Cxm + bm * bm * Cmm + bx * bx * n
        nCxm = a * c_ * Cxx + (a * beta + bm * c_) * Cxm + bm * beta * Cmm + bx * (1 - beta) * n
        nCmm = c_ * c_ * Cxx + 2 * c_ * beta * Cxm + beta * beta * Cmm + (1 - beta) ** 2 * n
        Cxx, Cxm, Cmm = nCxx, nCxm, nCmm
    return 0.5 * float((h * (mx ** 2 + Cxx)).sum())


# ---------------------------------------------------------------- pointwise PMP solve
def pmp_step(lam, u, eps_t, h, n, theta=None):
    """Minimize λ[(1-εyh)²u + ε²y²n] over y on the norm sphere. lam, u (..., d); eps_t (...,).
    y = λεhu / (λε²(h²u+n) + μνn). Returns (y, θ) with θ := 2μν/ε². If theta is given, use it and renormalize."""
    e = np.asarray(eps_t)[..., None]
    num = lam * e * h * u
    base = lam * e ** 2 * (h * h * u + n)
    if theta is not None:
        mu = theta * e ** 2 / (2 * NU)
        k = base + mu * NU * n
        y = np.where(k > 0, num / np.maximum(k, 1e-300), 0.0)
        return normalize(y, n), theta
    mu_min = -(base / (NU * n)).min(-1, keepdims=True)                      # k_j > 0 for all j
    scale = np.abs(mu_min) + (num ** 2 / (NU * n)).sum(-1, keepdims=True) ** 0.5 + 1e-300
    lo, hi = np.full(mu_min.shape, -40.0), np.full(mu_min.shape, 40.0)       # μ = μ_min + scale·e^ℓ
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        mu = mu_min + scale * np.exp(mid)
        y = num / (base + mu * NU * n)
        big = (y ** 2 * NU * n).sum(-1, keepdims=True) > 1
        lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
    mu = mu_min + scale * np.exp(0.5 * (lo + hi))
    y = normalize(num / (base + mu * NU * n), n)
    return y, (2 * mu * NU / e ** 2)[..., 0]


def forward(Y, cfg):
    """u_t for t = 0..T (T+1, d)."""
    h, n, eps = cfg["h"], cfg["n"], cfg["eps"]
    U = np.empty((cfg["T"] + 1, len(h)))
    U[0] = cfg["x0sq"]
    for t in range(cfg["T"]):
        q = eps[t] * Y[t]
        U[t + 1] = (1 - q * h) ** 2 * U[t] + q * q * n
    return U


def backward(Y, cfg):
    """λ_{t+1} for t = 0..T-1 (T, d): costate of u_{t+1}; λ_T = h/2, λ_t = (1 - q_t h)² λ_{t+1}."""
    h, eps = cfg["h"], cfg["eps"]
    L = np.empty((cfg["T"], len(h)))
    lam = 0.5 * h
    for t in range(cfg["T"] - 1, -1, -1):
        L[t] = lam
        q = eps[t] * Y[t]
        lam = (1 - q * h) ** 2 * lam
    return L


def pmp_solve(cfg, Y0, iters=400, omega=0.3, tol=1e-12):
    Y = Y0.copy()
    hist = []
    for it in range(iters):
        U = forward(Y, cfg)
        Lam = backward(Y, cfg)
        Ynew, theta = pmp_step(Lam, U[:-1], cfg["eps"], cfg["h"], cfg["n"])
        dY = np.abs(np.log(Ynew / Y)).max()
        Y = normalize((1 - omega) * Y + omega * Ynew, cfg["n"])
        hist.append(loss_sgd(Y, cfg))
        if dY < 1e-9 or (it > 20 and abs(hist[-2] - hist[-1]) < tol * hist[-1] and dY < 1e-6):
            break
    U = forward(Y, cfg)
    Lam = backward(Y, cfg)
    _, theta = pmp_step(Lam, U[:-1], cfg["eps"], cfg["h"], cfg["n"])
    return Y, theta, dict(iters=it + 1, last_dlogy=float(dY), loss_hist=hist[-3:])


# ---------------------------------------------------------------- direct block optimization
def direct_opt(cfg, K, Yinit, max_iter=3000):
    T = cfg["T"]
    blk = np.minimum(np.arange(T) * K // T, K - 1)
    h, n, eps, x0sq = (torch.tensor(cfg[k]) for k in ("h", "n", "eps", "x0sq"))
    Yb0 = np.stack([Yinit[blk == k].mean(0) for k in range(K)])
    phi = torch.tensor(np.log(normalize(Yb0, cfg["n"])), requires_grad=True)
    idx = torch.tensor(blk)

    def shape(phi):
        y = torch.exp(phi)
        return y / torch.sqrt((y * y * NU * n).sum(-1, keepdim=True))

    opt = torch.optim.LBFGS([phi], lr=1, max_iter=max_iter, tolerance_grad=1e-14, tolerance_change=1e-16,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        L = loss_sgd_torch(shape(phi)[idx], h, n, eps, x0sq)
        L.backward()
        return L
    for _ in range(4):
        opt.step(closure)
    yb = shape(phi).detach().requires_grad_(True)                 # θ_k from the block KKT conditions
    L = loss_sgd_torch(yb[idx], h, n, eps, x0sq)
    (g,) = torch.autograd.grad(L, yb)
    yb, g = yb.detach().numpy(), g.numpy()
    mu = -(yb * g).sum(-1) / 2                                    # Σ_j y (g + 2μνny) = 0 with Σ νny² = 1
    e2 = np.array([(cfg["eps"][blk == k] ** 2).sum() for k in range(K)])
    theta = 2 * NU * mu / e2
    resid = np.abs(g + 2 * mu[:, None] * NU * cfg["n"] * yb).max() / np.abs(g).max()
    return yb[blk], yb, theta, blk, float(resid)


# ---------------------------------------------------------------- online rules
def run_online(cfg, kind, theta_const=None):
    """Simulate a rule that sets y_t from the current state. kind: myopic | myo_state | online."""
    h, n, eps, T = cfg["h"], cfg["n"], cfg["eps"], cfg["T"]
    snr = cfg["s2"] / n
    E_after = np.concatenate([np.cumsum(eps[::-1])[::-1][1:], [0.0]])        # Σ_{s>t} ε_s
    u = cfg["x0sq"].copy()
    Y = np.empty((T, len(h)))
    TH = np.empty(T)
    yprev = normalize(np.ones_like(h), n)
    for t in range(T):
        if kind == "myopic":                                                  # static signal, no state, no drain
            lam, uu = 0.5 * h, cfg["x0sq"]
        elif kind == "myo_state":
            lam, uu = 0.5 * h, u
        elif kind == "online":
            lam, uu = 0.5 * h * np.exp(-2 * h * yprev * E_after[t]), u
        y, th = pmp_step(lam[None], uu[None], np.array([eps[t]]), h, n,
                         theta=None if theta_const is None else theta_const)
        Y[t], TH[t] = y[0], np.atleast_1d(th)[0]
        yprev = Y[t]
        q = eps[t] * Y[t]
        u = (1 - q * h) ** 2 * u + q * q * n
    return Y, TH


def pmp_const_theta(cfg, Ypmp, thetas):
    """PMP shape with oracle u and D (frozen from the pmp solution) but one constant θ; best θ on the grid."""
    U = forward(Ypmp, cfg)
    Lam = backward(Ypmp, cfg)
    best = None
    for th in thetas:
        with np.errstate(invalid="ignore", divide="ignore"):
            Y, _ = pmp_step(Lam, U[:-1], cfg["eps"], cfg["h"], cfg["n"], theta=th)
        if not np.isfinite(Y).all():                      # θ < -h_j D_j for every j at some step: no admissible shape
            continue
        L = loss_sgd(Y, cfg)
        if best is None or L < best[0]:
            best = (L, th, Y)
    return best


# ---------------------------------------------------------------- driver
def run(cfg, K_list=(1, 20)):
    t0 = time.time()
    T = cfg["T"]
    h, n = cfg["h"], cfg["n"]
    out = dict(name=cfg["name"])
    Yinit = np.tile(normalize(1 / n, n), (T, 1))
    Ypmp, th_pmp, info = pmp_solve(cfg, Yinit)
    out["pmp_info"] = info
    rules = {"pmp": Ypmp}
    thetas_blk = {}
    for K in K_list:
        for init_name, Y0 in (("polon", Yinit), ("pmp", Ypmp)):
            Yk, yb, thk, blk, resid = direct_opt(cfg, K, Y0)
            rules[f"direct K={K} (init {init_name})"] = Yk
            thetas_blk[f"K={K} init {init_name}"] = dict(theta=thk.tolist(), kkt_resid=resid)
    Ymy, th_my = run_online(cfg, "myopic")
    Yms, th_ms = run_online(cfg, "myo_state")
    Yon, th_on = run_online(cfg, "online")
    rules.update({"myopic": Ymy, "myo_state": Yms, "online": Yon})
    pos = th_pmp[th_pmp > 0]
    grid = np.concatenate([-np.logspace(np.log10(h.min() * 1e-3), np.log10(h.max()), 30)[::-1],
                           np.logspace(np.log10(max(pos.min() if pos.size else h.min(), 1e-12) * 0.1),
                                       np.log10(max(np.abs(th_pmp).max(), h.max()) * 10), 60)])
    Lc, thc, Yc = pmp_const_theta(cfg, Ypmp, grid)
    rules["pmp_constθ"] = Yc
    rules["polon(1/n)"] = Yinit
    out["theta_const_best"] = float(thc)
    out["losses"] = {k: dict(sgd=loss_sgd(Y, cfg), mom=loss_mom(Y, cfg)) for k, Y in rules.items()}
    # θ(t) of the pmp solution, block averages weighted by ε², and against the direct K=20 blocks
    K = 20
    blk = np.minimum(np.arange(T) * K // T, K - 1)
    e2 = cfg["eps"] ** 2
    out["theta_pmp_blocks"] = [float((th_pmp * e2)[blk == k].sum() / e2[blk == k].sum()) for k in range(K)]
    out["theta_direct_blocks"] = thetas_blk
    out["theta_pmp_t"] = {str(t): float(th_pmp[t]) for t in (0, 100, 500, 1000, 1500, 1800, 1900, 1950, 1990, 1999)}
    out["theta_myopic_t"] = {str(t): float(th_my[t]) for t in (0, 100, 500, 1000, 1500, 1800, 1900, 1950, 1990, 1999)}
    # direct K=20 vs pmp shapes, block means
    Yd = rules["direct K=20 (init polon)"]
    Ypb = np.stack([Ypmp[blk == k].mean(0) for k in range(K)])
    Ydb = np.stack([Yd[blk == k].mean(0) for k in range(K)])
    out["shape_logdiff_pmp_vs_directK20"] = dict(median=float(np.median(np.abs(np.log(Ydb / Ypb)))),
                                                 max=float(np.abs(np.log(Ydb / Ypb)).max()))
    # regime: Λ_j = h_j Σ ε y (log relaxation), and h_j D_j against θ
    Lam = h * (cfg["eps"][:, None] * Ypmp).sum(0)
    out["relax_Lambda"] = dict(min=float(Lam.min()), med=float(np.median(Lam)), max=float(Lam.max()))
    Ufin = forward(Ypmp, cfg)
    g_ratio = (h ** 2 * Ufin[:-1] / n) / (cfg["s2"] / n)                  # (h²u/n) / SNR: displacement-gradient over static signal
    out["greedy_over_snr_median_t"] = {str(t): float(np.median(g_ratio[t])) for t in (0, 500, 1000, 1500, 1999)}
    out["t_sec"] = time.time() - t0
    np.savez_compressed(f"tv_{cfg['tag']}.npz", Ypmp=Ypmp, th_pmp=th_pmp, th_my=th_my, th_ms=th_ms, th_on=th_on,
                        Yd20=Yd, h=h, n=n, s2=cfg["s2"], eps=cfg["eps"])
    return out


def main():
    cfgs = [("u30", config("uniform SNR, c=30", c=30.0)),
            ("s30", config("scattered SNR (σ=1), c=30", c=30.0, scatter=1.0)),
            ("u300", config("uniform SNR, c=300", c=300.0)),
            ("u3", config("uniform SNR, c=3 (over budget)", c=3.0))]
    res = []
    for tag, cfg in cfgs:
        cfg["tag"] = tag
        r = run(cfg)
        res.append(r)
        base = r["losses"]["pmp"]["sgd"]
        print(f"\n== {r['name']}  ({r['t_sec']:.0f}s; pmp sweep {r['pmp_info']['iters']} iters, "
              f"last max|Δlog y| {r['pmp_info']['last_dlogy']:.1e})")
        print(f"   {'rule':28s} {'L_sgd':>12s} {'excess':>9s} {'L_mom':>12s} {'excess':>9s}")
        bm = r["losses"]["pmp"]["mom"]
        for k, v in r["losses"].items():
            print(f"   {k:28s} {v['sgd']:12.6e} {(v['sgd'] - base) / base:9.3%} {v['mom']:12.6e} {(v['mom'] - bm) / bm:9.3%}")
        print(f"   best constant θ in pmp shape: {r['theta_const_best']:.3e}")
        print("   θ_pmp block means (ε²-weighted):", " ".join(f"{x:.2e}" for x in r["theta_pmp_blocks"]))
        for k, v in r["theta_direct_blocks"].items():
            if k.startswith("K=20"):
                print(f"   θ direct {k:16s} (KKT resid {v['kkt_resid']:.1e}):", " ".join(f"{x:.2e}" for x in v["theta"]))
            else:
                print(f"   θ direct {k:16s} (KKT resid {v['kkt_resid']:.1e}): {v['theta'][0]:.3e}")
        print("   θ_pmp(t):   ", r["theta_pmp_t"])
        print("   θ_myopic(t):", r["theta_myopic_t"])
        print("   shape |log| diff, pmp vs direct K=20 block means:", r["shape_logdiff_pmp_vs_directK20"])
        print("   Λ_j = h Σ ε y:", r["relax_Lambda"], " median (h²u/n)/SNR by t:", r["greedy_over_snr_median_t"])
    json.dump(res, open("tv.json", "w"), indent=1, default=float)
    print("\nTV_OK")


if __name__ == "__main__":
    sys.exit(main())

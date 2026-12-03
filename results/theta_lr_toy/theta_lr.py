"""Is theta_s a per-side learning-rate correction?  Test inside the parent linearized model (P) of
docs/notes/model_hierarchy.md (worktree agent-a2c9ec3a53be86c32), momentum-free (beta = 0), exact moment recursion
(loss() of results/theta_justification/check.py, imported; run with that directory on PYTHONPATH).

Setup: S_SIDES sides, side s has Jacobian J_s = c_s * (random, coh 0) with c_s log-spaced (different per-side optimal
step sizes), Fisher metric statistic T_s = J_s^T J_s / N (premise of (6)), Init ensemble signal Cov r0 = Sig0.
In T_s's eigenbasis (tau_j, e_j): a_j = J_s e_j, B_j = a_j^T Sig0 a_j, SNR_j = B_j / tau_j (audit F2 definition).
Shape family: Y_s(theta) = V diag(SNR_j / (tau_j + theta)) V^T, theta in (-tau_min, inf), normalized tr(Y T Y) = 1,
then scaled by a norm multiplier m_s (rho_s = m_s * rho_global); global lr multiplies all sides.

Global tuned point: theta_s = 0, m_s = 1, lr tuned (1-D).
 (a) m*_s = rho*_s / rho_s : 1-D argmin of L_T over m_s, others fixed.
 (b) theta*_s : 1-D argmin of L_T over theta_s at m_s = 1, others fixed (family above).
 (c) lambda_s = -dL/d(rho_s^2) at the global point = tr(Y_s P_s)/(2 rho_s^2), P_s = -dL/dY_s (side_stats of check.py
     computes it this way); reported as lambda_s rho_s^2 = -(1/2) dL/d ln m_s and as theta_s = 2 lambda_s/(N c1).
Complementary: all m_s tuned jointly (coordinate descent, theta = 0), then theta*_s per side there; and the
unconstrained free-PSD oracle (lr = global, Y_s free) compared with the SNR/tau shape.

PREDICTION (written before running): sign(theta*_s) = sign(m*_s - 1) = sign(lambda_s) on every side, |theta*_s|
increasing with |ln m*_s|; at per-side tuned norms |theta*_s|/tau_min << 1 and the oracle shape ~ SNR_j/tau_j.
Kill: sign agreement no better than chance, or no monotone relation.
"""
import math
import sys

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr

import check as C

torch.set_default_dtype(torch.float64)
f64 = torch.float64


def make(n=96, n_sides=8, d=8, N=50.0, T_run=100, ens=0.1, cspan=(0.3, 3.0), seed=0):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(n, n, generator=g))
    scale = torch.arange(1, n + 1, dtype=f64) ** -0.6
    cs = np.exp(np.linspace(math.log(cspan[0]), math.log(cspan[1]), n_sides))
    perm = torch.randperm(n_sides, generator=g).numpy(); cs = cs[perm]       # c_s not ordered with side index
    J = [float(c) * Q @ (scale[:, None] * torch.randn(n, d, generator=g)) / math.sqrt(n) for c in cs]
    amp = torch.arange(1, n + 1, dtype=f64) ** -0.3
    Sig0 = ens ** 2 * Q @ torch.diag(amp ** 2) @ Q.T
    T = [Js.T @ Js / N for Js in J]
    eta = 1 - torch.arange(T_run, dtype=f64) / T_run
    P = dict(J=J, r0=torch.zeros(n), delta=torch.zeros(n), N=N, n=n, T=T, eta=eta, T_run=T_run, Sig0=Sig0, c=cs)
    P["eig"] = []
    for Js, Ts in zip(J, T):
        tau, V = torch.linalg.eigh(Ts); a = Js @ V
        B = torch.einsum("ij,jk,ki->i", a.T, Sig0, a)
        P["eig"].append((tau, V, B / tau))
    return P


def set_oracle_numerator(P, lr):
    """Family B: numerator of (6), n_j = S SNR_j - c1 khat_j, khat_j = ahat_j^T K_other ahat_j, evaluated at the
    family-A global point (theta = 0, m = 1, lr); negative n_j clamped to 1e-6 max (zero gain). Frozen afterwards."""
    S = lr * P["eta"].sum().item(); c1 = lr ** 2 * (P["eta"] ** 2).sum().item()
    Ys = [shape(P, s, 0.0) for s in range(len(P["J"]))]; K = C.Kof(P, Ys); new = []; info = []
    for s, (Js, Y) in enumerate(zip(P["J"], Ys)):
        tau, V, snr = P["eig"][s]; a = Js @ V; ah = a / a.norm(dim=0)
        kh = torch.einsum("ij,jk,ki->i", ah.T, K - Js @ Y @ Js.T, ah)
        num = S * snr - c1 * kh
        info.append(((c1 * kh) / (S * snr)).median().item()); nneg = int((num <= 0).sum())
        num = torch.clamp(num, min=1e-6 * num.max().item()); new.append((tau, V, num)); info[-1] = (info[-1], nneg)
    P["eig"] = new
    return info


def shape(P, s, theta, m=1.0):
    tau, V, snr = P["eig"][s]
    y = snr / (tau + theta)
    Y = V @ torch.diag(y) @ V.T
    return m * Y / torch.sqrt(torch.trace(Y @ P["T"][s] @ Y))


def L(P, th, ms, lr):
    with torch.no_grad():
        Ys = [shape(P, s, th[s], ms[s]) for s in range(len(P["J"]))]
        if lr * torch.linalg.eigvalsh(C.Kof(P, Ys))[-1].item() >= 1.9:      # stability guard (as check.oracle's cap)
            return float("inf")
        return C.loss(P, Ys, torch.tensor(lr)).item()


def argmin_log(f, lo, hi, n=41):
    xs = np.linspace(lo, hi, n); v = np.array([f(x) for x in xs]); v[~np.isfinite(v)] = np.inf; i = int(np.argmin(v))
    if i in (0, n - 1):
        return xs[i], v[i], True
    r = minimize_scalar(f, bounds=(xs[i - 1], xs[i + 1]), method="bounded", options={"xatol": 1e-9})
    return (r.x, r.fun, False) if r.fun <= v[i] else (xs[i], v[i], False)


def tune_lr(P, th, ms):
    lx, Lv, edge = argmin_log(lambda x: L(P, th, ms, math.exp(x)), -14, 4, 61)
    return math.exp(lx), Lv, edge


def theta_star(P, th, ms, lr, s):
    tmin = P["eig"][s][0].min().item()
    # theta = tmin * x, x in (-1, inf): parametrize x = exp(u) - 1 + 1e-9 ... two branches, take the better
    def f_pos(u):
        t = list(th); t[s] = tmin * math.exp(u); return L(P, t, ms, lr)

    def f_neg(u):                       # x = -(1 - exp(u)), u < 0 -> x in (-1, 0)
        t = list(th); t[s] = -tmin * (1 - math.exp(u)); return L(P, t, ms, lr)
    up, Lp, ep = argmin_log(f_pos, -12, 8)
    un, Ln, en = argmin_log(f_neg, -14, -1e-6)
    L0 = L(P, th, ms, lr)
    if Lp <= Ln:
        x = math.exp(up); edge = ep and up > 0
        if up <= -12 + 1e-9:
            x = 0.0
    else:
        x = -(1 - math.exp(un)); edge = en and un < -13
    return x, min(Lp, Ln, L0), L0, edge


def lam_rho2(P, th, ms, lr, s, h=1e-4):
    up = list(ms); dn = list(ms); up[s] *= math.exp(h); dn[s] *= math.exp(-h)
    return -0.5 * (L(P, th, up, lr) - L(P, th, dn, lr)) / (2 * h)      # lambda_s rho_s^2


def zmax(P, th, ms, lr):
    K = C.Kof(P, [shape(P, s, th[s], ms[s]) for s in range(len(P["J"]))])
    return 2 * lr * P["eta"].sum().item() * torch.linalg.eigvalsh(K)[-1].item()


def regime(name, P):
    S_ = len(P["J"]); th0 = [0.0] * S_; ms0 = [1.0] * S_
    lr, Lg, edge = tune_lr(P, th0, ms0)
    c1 = lr ** 2 * (P["eta"] ** 2).sum().item(); N = P["N"]
    print(f"\n######## {name}: tuned global lr={lr:.4g} (edge={edge})  z_max={zmax(P, th0, ms0, lr):.3g}  L={Lg:.6e}"
          f"  L(lr=0)={L(P, th0, ms0, 0.0):.6e}")
    rows = []
    print("side | c_s | rho*/rho | lam rho^2 | theta_lam/tau_min | theta*/tau_min | theta_lam(at theta*)/tau_min | dL(theta*) | dL(m*) | sign agree")
    for s in range(S_):
        tmin = P["eig"][s][0].min().item()
        lm, Lm, em = argmin_log(lambda x: L(P, th0, [math.exp(x) if k == s else 1.0 for k in range(S_)], lr), -4, 4)
        mstar = math.exp(lm)
        lr2 = lam_rho2(P, th0, ms0, lr, s)
        theta_lam = 2 * lr2 / (N * c1) / tmin            # rho_s^2 = 1 in shape units; scripts' theta = 2 lam/(N c1)
        x, Lt, L0, et = theta_star(P, th0, ms0, lr, s)
        sg = (np.sign(x), np.sign(mstar - 1), np.sign(lr2))
        agree = sg[0] == sg[1] == sg[2]
        rows.append((s, mstar, lr2, x, agree))
        tl = list(th0); tl[s] = x * tmin; th_star_lam = 2 * lam_rho2(P, tl, ms0, lr, s) / (N * c1) / tmin
        print(f"  {s} | {P['c'][s]:.3f} | {mstar:.4f}{'(edge)' if em else ''} | {lr2:+.3e} | {theta_lam:+.3e} | "
              f"{x:+.3e}{'(edge)' if et else ''} | {th_star_lam:+.3e} | {Lt - L0:+.2e} | {Lm - Lg:+.2e} | {'Y' if agree else 'N'}")
    lr2s = np.array([r[2] for r in rows]); xs = np.array([r[3] for r in rows]); lnm = np.log([r[1] for r in rows])
    print(f"  sum_s lam rho^2 / sum |.| = {lr2s.sum() / np.abs(lr2s).sum():+.2e}   sign agree {sum(r[4] for r in rows)}/{S_}")
    print(f"  Spearman(|theta*|, |ln m*|) = {spearmanr(np.abs(xs), np.abs(lnm))[0]:+.3f};"
          f"  Spearman(theta*, ln m*) = {spearmanr(xs, lnm)[0]:+.3f}")

    # ---- complementary: per-side tuned norms (theta = 0), coordinate descent
    ms = list(ms0)
    for sweep in range(8):
        old = list(ms)
        for s in range(S_):
            lm, _, _ = argmin_log(lambda x: L(P, th0, [math.exp(x) if k == s else ms[k] for k in range(S_)], lr),
                                  math.log(ms[s]) - 2, math.log(ms[s]) + 2, 21)
            ms[s] = math.exp(lm)
        if max(abs(math.log(a / b)) for a, b in zip(ms, old)) < 1e-5:
            break
    Lpt = L(P, th0, ms, lr)
    print(f"  per-side tuned norms (theta=0, {sweep + 1} sweeps): L={Lpt:.6e} (global {Lg:.6e}); m_s = "
          + ", ".join(f"{m:.3f}" for m in ms))
    print("  side | theta*/tau_min at per-side tuned rho | dL(theta*) | lam rho^2 there")
    for s in range(S_):
        x, Lt, L0, et = theta_star(P, th0, ms, lr, s)
        print(f"    {s} | {x:+.3e}{'(edge)' if et else ''} | {Lt - L0:+.2e} | {lam_rho2(P, th0, ms, lr, s):+.2e}")
    return lr, ms


def free_oracle(P, lr, ms):
    """Unconstrained free-PSD Y_s at fixed lr (= per-side tuned norms and shapes), warm start at SNR/tau with m_s."""
    S_ = len(P["J"])
    Zs = [torch.linalg.cholesky(shape(P, s, 0.0, ms[s]) + 1e-12 * torch.eye(P["T"][s].shape[0])).reshape(-1).clone().requires_grad_(True)
          for s in range(S_)]
    dd = [P["T"][s].shape[0] for s in range(S_)]
    Ysof = lambda: [Z.view(d, d) @ Z.view(d, d).T for Z, d in zip(Zs, dd)]
    Lnull = L(P, [0.0] * S_, ms, 0.0); L0 = L(P, [0.0] * S_, ms, lr); sc = abs(L0 - Lnull)
    opt = torch.optim.LBFGS(Zs, lr=1, max_iter=200, tolerance_grad=1e-14, tolerance_change=1e-18, history_size=50,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(); v = (C.loss(P, Ysof(), torch.tensor(lr)) - Lnull) / sc; v.backward(); return v
    prev = None
    for _ in range(15):
        v = opt.step(closure).item()
        if prev is not None and abs(prev - v) < 1e-15:
            break
        prev = v
    with torch.no_grad():
        Ys = Ysof(); Lo = C.loss(P, Ys, torch.tensor(lr)).item()
    print(f"  free oracle: L={Lo:.6e} vs SNR/tau at tuned norms {L0:.6e} (gap {L0 - Lo:.2e} = {(L0 - Lo) / (Lnull - Lo):.2e} of total progress)")
    print("  side | oracle vs SNR/tau shape: rms log err | best a/(tau+theta) * SNR fit theta/tau_min (rms log) | offdiag frac")
    for s in range(S_):
        tau, V, snr = P["eig"][s]
        y = torch.einsum("ij,jk,ki->i", V.T, Ys[s], V)
        Yd = V.T @ Ys[s] @ V; off = (torch.linalg.norm(Yd - torch.diag(torch.diag(Yd))) / torch.linalg.norm(Yd)).item()
        if (y <= 0).any():
            print(f"    {s} | nonpositive diag gains"); continue
        ref = snr / tau; d0 = torch.log(y) - torch.log(ref); e0 = torch.sqrt(((d0 - d0.mean()) ** 2).mean()).item()
        best = (e0, 0.0); tmin = tau.min().item()
        for x in np.concatenate([-1 + np.logspace(-6, 0, 200)[:-1], np.logspace(-6, 6, 400)]):
            d1 = torch.log(y) - torch.log(snr / (tau + x * tmin)); e1 = torch.sqrt(((d1 - d1.mean()) ** 2).mean()).item()
            if e1 < best[0]:
                best = (e1, x)
        print(f"    {s} | {e0:.3f} | {best[1]:+.3e} ({best[0]:.3f}) | {off:.2e}")


if __name__ == "__main__":
    import builtins, functools, time
    builtins.print = functools.partial(builtins.print, flush=True)
    ens_list = [float(a) for a in sys.argv[1:]] or [0.02, 0.2]
    for ens in ens_list:
        t0 = time.time()
        P = make(ens=ens)
        lr, ms = regime(f"family A (SNR/(tau+theta)), ens={ens}", P)
        free_oracle(P, lr, ms)
        info = set_oracle_numerator(P, lr)
        print("  family B numerator: median c1 khat/(S SNR) per side, #clamped: " + ", ".join(f"{a:.2f}/{b}" for a, b in info))
        lrB, msB = regime(f"family B ((S SNR - c1 khat)/(tau+theta), frozen at A's global point), ens={ens}", P)
        print(f"  [{time.time() - t0:.0f}s]")
    print("THETA_LR_DONE")

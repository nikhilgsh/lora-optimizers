"""Which per-direction SNR (raw single-run vs floor-free) sets the optimal d-side metric shape in the parent model (P)?
CPU, float64, momentum-free parent (model_hierarchy.md (P), beta = 0), exact moment recursion.

Model. Outputs n, sides s, Jacobian J_s (n x d_s), K = sum_s J_s Y_s J_s^T, eps_t = lr (1 - t/T).
  r_{t+1} = (I - eps_t K) r_t - eps_t J Y xi_t,  Cov xi = J^T J / N (Fisher),  E r_0 = 0, Cov r_0 = Sig0 (signal).
  Second moment splits exactly by source: M_t = Msig_t + V_t,
     Msig_{t+1} = A_t Msig_t A_t^T,  Msig_0 = Sig0;   V_{t+1} = A_t V_t A_t^T + eps_t^2 K^2 / N,  V_0 = 0  (the floor).
  L_T = 1/2 tr(Msig_T + V_T).  T_s := J_s^T J_s / N (Fisher; noise-only, audit F4/F8), eigenpairs (tau_j, v_j),
  a_j = J_s v_j, |a_j|^2 = N tau_j.  Per-side norm tr(Y_s T_s Y_s) = 1; lr tuned (cap 1.9/mu_max(K)).

Exact gradient (derived in the report):
  P_s = -dL/dY_s = sym sum_t eps_t J_s^T W_{t+1} [ A_t (Msig_t + V_t) - eps_t K / N ] J_s,
  W_{t} = Phi(T,t)^T Phi(T,t), Phi(T,t) = A_{T-1}...A_t.
  -> P_sig (Msig), P_floor (V: enters exactly like signal), P_inj (-eps^2 K/N: same-step injection, drained by W).

Measurements at t_mid = T/2 (expectation over runs and batches, exact):
  RAW_j  = E (v_j^T gbar_t)^2 over a single realized run = a_j^T (Msig_t + V_t) a_j  (cross-half product, unbiased)
  FREE_j = a_j^T Msig_t a_j   (the part not built by the run's own noise-driven displacement)
  SNR_raw = RAW/tau, SNR_free = FREE/tau  (per-step noise variance along v_j is tau_j).

PREDICTION (written before running): the floor enters P exactly as signal, but it is self-generated: own-side floor
along a_j grows with the gain y_j and comes with an injection penalty that is always larger (isolated mode:
d/dmu [mu^2 phi(2 mu S)] > 0), so it cannot justify gain on its own. At first order in z the floor drops out of P
(it is O(z) relative to the injection term) and the consistent numerator is FREE. Expect: SNR_free/(tau+theta) fits
the oracle best at z_max <~ 0.05 (and there the floor share is small, since floor/signal ~ z at a tuned lr, so both
agree); at z_max ~ 0.5 and larger floor share, SNR_free/(tau+theta) beats SNR_raw/(tau+theta), and SNR_raw/tau (no
damping) predicts a shape too flat (slope above the oracle's) on the beta_free = 0 profile. Kill: SNR_raw-based fit
better than SNR_free-based fit by > 0.05 rms log in the large-floor regimes.

PREDICTION 2 (added after the regime scan, before any shape test): at a tuned interior lr, own-mode floor/signal at
mid-run ~ (7/16) z, so a 30-90% floor share needs z ~ 1-20 (small z with a large floor is not reachable). In a drained
direction the stationary floor gives SNR_floor,j ~ eps_t mu_j / 2 = eps_t N tau_j y_j^run / 2, i.e. it measures the
measuring run's OWN gain: beta_floor ~ 1 + p_run for y_run ~ tau^p_run, and SNR_raw/tau ~ y_run (any metric is a
fixed point). So RAW measured on the oracle run will look right (circular), and on a y~tau^-0.5 run gives
beta_raw near 0.5 regardless of the oracle. Discriminating test = measurement runs whose metric differs from the oracle.
"""
import json
import math
import sys
import time

import numpy as np
import torch

torch.set_default_dtype(torch.float64)
f64 = torch.float64


def make(n=60, ds=(12, 12, 12), N=50.0, T_run=100, sig=0.1, beta_sig=0.0, spec=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(n, n, generator=g))
    scale = torch.arange(1, n + 1, dtype=f64) ** -spec
    J = [Q @ (scale[:, None] * torch.randn(n, d, generator=g)) / math.sqrt(n) for d in ds]
    G = sum(Js @ Js.T for Js in J)
    w, U = torch.linalg.eigh(G); w = torch.clamp(w, min=0) / (w.clamp(min=0).sum() / n)
    Sig0 = sig ** 2 * U @ torch.diag(w ** beta_sig if beta_sig > 0 else torch.ones(n)) @ U.T
    T = [Js.T @ Js / N for Js in J]
    eig = [torch.linalg.eigh(Ts) for Ts in T]
    eta = 1 - torch.arange(T_run, dtype=f64) / T_run
    return dict(J=J, N=N, n=n, T=T, eig=eig, eta=eta, T_run=T_run, Sig0=Sig0, ds=ds)


def Ys_of(P, us):
    out = []
    for (tau, V), u, Ts in zip(P["eig"], us, P["T"]):
        Y = V @ torch.diag(torch.exp(u)) @ V.T
        out.append(Y / torch.sqrt(torch.trace(Y @ Ts @ Y)))
    return out


def Kof(P, Ys):
    return sum(Js @ Y @ Js.T for Js, Y in zip(P["J"], Ys))


def loss(P, Ys, lr):
    K = Kof(P, Ys); n, N = P["n"], P["N"]; I = torch.eye(n); K2 = K @ K / N
    M = P["Sig0"].clone()
    for et in P["eta"]:
        e = lr * et; A = I - e * K
        M = A @ M @ A.T + e * e * K2
    return 0.5 * torch.trace(M)


def oracle(P, rounds=15):
    us = [torch.log(1 / tau).clone().requires_grad_(True) for tau, _ in P["eig"]]
    q = torch.tensor(0.0, requires_grad=True)

    def lr_of(Ys):
        return 1.9 / torch.linalg.eigvalsh(Kof(P, Ys))[-1] * torch.sigmoid(q)
    with torch.no_grad():
        L0 = loss(P, Ys_of(P, us), torch.tensor(0.0)).item()
        sc = abs(L0 - loss(P, Ys_of(P, us), lr_of(Ys_of(P, us))).item()) + 1e-300
    opt = torch.optim.LBFGS(us + [q], lr=1, max_iter=200, tolerance_grad=1e-12, tolerance_change=1e-16,
                            history_size=50, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(); Ys = Ys_of(P, us); v = (loss(P, Ys, lr_of(Ys)) - L0) / sc; v.backward(); return v
    prev = None
    for _ in range(rounds):
        v = opt.step(closure).item()
        if prev is not None and abs(prev - v) < 1e-14:
            break
        prev = v
    with torch.no_grad():
        Ys = Ys_of(P, us); lr = lr_of(Ys).item(); cap = 1.9 / torch.linalg.eigvalsh(Kof(P, Ys))[-1].item()
    # gradient norm wrt u (stationarity check)
    us2 = [u.detach().clone().requires_grad_(True) for u in us]
    Lt = loss(P, Ys_of(P, us2), torch.tensor(lr)); Lt.backward()
    gnorm = max(u.grad.abs().max().item() for u in us2) / sc
    return Ys, lr, cap, L0, Lt.item(), gnorm


def trajectories(P, Ys, lr):
    K = Kof(P, Ys); n, N = P["n"], P["N"]; I = torch.eye(n)
    Ms, Vs, As, es = [P["Sig0"].clone()], [torch.zeros(n, n)], [], []
    for et in P["eta"]:
        e = lr * et.item(); A = I - e * K; As.append(A); es.append(e)
        Ms.append(A @ Ms[-1] @ A.T); Vs.append(A @ Vs[-1] @ A.T + e * e * K @ K / N)
    W = [None] * (len(es) + 1); W[-1] = I
    for t in range(len(es) - 1, -1, -1):
        W[t] = As[t].T @ W[t + 1] @ As[t]
    return K, Ms, Vs, As, es, W


def P_split(P, Ys, lr, tr):
    K, Ms, Vs, As, es, W = tr; N = P["N"]; out = []
    for Js in P["J"]:
        ps = pf = pi = 0
        for t, e in enumerate(es):
            Wn = W[t + 1]
            ps = ps + e * Js.T @ Wn @ As[t] @ Ms[t] @ Js
            pf = pf + e * Js.T @ Wn @ As[t] @ Vs[t] @ Js
            pi = pi - e * e * Js.T @ Wn @ K @ Js / N
        sym = lambda X: 0.5 * (X + X.T)
        out.append((sym(ps), sym(pf), sym(pi)))
    return out


def rmslog(y, f):
    d = torch.log(y) - torch.log(f); return torch.sqrt(((d - d.mean()) ** 2).mean()).item()


def best_theta(y, num, tau):
    tmin = tau.min().item()
    xs = np.concatenate([-1 + np.logspace(-6, 0, 120)[:-1], [0.0], np.logspace(-4, 5, 400)])
    best = (float("inf"), 0.0)
    for x in xs:
        e = rmslog(y, num / (tau + x * tmin))
        if e < best[0]:
            best = (e, x)
    return best


def slope(x, y):
    lx, ly = torch.log(x), torch.log(y)
    lx = lx - lx.mean(); return ((lx * (ly - ly.mean())).sum() / (lx * lx).sum()).item()


def shape_Ys(P, p):
    return Ys_of(P, [p * torch.log(tau) for tau, _ in P["eig"]])


def tune_lr_fixed(P, Ys):
    from scipy.optimize import minimize_scalar
    cap = 1.9 / torch.linalg.eigvalsh(Kof(P, Ys))[-1].item()
    with torch.no_grad():
        f = lambda x: loss(P, Ys, torch.tensor(cap / (1 + math.exp(-x)))).item()
        xs = np.linspace(-14, 8, 45); v = [f(x) for x in xs]; i = int(np.argmin(v))
        if 0 < i < len(xs) - 1:
            r = minimize_scalar(f, bounds=(xs[i - 1], xs[i + 1]), method="bounded"); x = r.x
        else:
            x = xs[i]
    return cap / (1 + math.exp(-x)), cap


def measure(P, Ys, lr, tm):
    tr = trajectories(P, Ys, lr); out = []
    for s, Js in enumerate(P["J"]):
        tau, V = P["eig"][s]; a = Js @ V
        free = torch.einsum("ij,jk,ki->i", a.T, tr[1][tm], a); flo = torch.einsum("ij,jk,ki->i", a.T, tr[2][tm], a)
        out.append((free, flo))
    S = lr * P["eta"].sum().item(); zmax = 2 * S * torch.linalg.eigvalsh(tr[0])[-1].item()
    return out, tr, zmax


def analyze(name, P, runs=(("oracle", None), ("y~tau^-0.5", -0.5), ("y~tau^-1", -1.0))):
    t0 = time.time()
    Ys, lr, cap, L0, Lo, gn = oracle(P)
    tm = P["T_run"] // 2
    meas, tr, zmax = measure(P, Ys, lr, tm)
    Yl = [Y.clone().requires_grad_(True) for Y in Ys]; L = loss(P, Yl, torch.tensor(lr)); L.backward()
    split = P_split(P, Ys, lr, tr)
    print(f"\n== {name} ==  oracle: lr/cap={lr / cap:.3f}  z_max={zmax:.3g}  drop={(L0 - Lo) / L0:.3f}  |dL/du|/scale={gn:.1e}")
    yo = []
    print("  ORACLE | side | P-split err | P_floor/|P_inj| | oracle slope | 1/tau rmslog | 1/(tau+th) rmslog [th/tmin]")
    for s, (Js, Y) in enumerate(zip(P["J"], Ys)):
        tau, V = P["eig"][s]
        Pa = -0.5 * (Yl[s].grad + Yl[s].grad.T); ps, pf, pi = split[s]
        err = (torch.linalg.norm(ps + pf + pi - Pa) / torch.linalg.norm(Pa)).item()
        dg = lambda X: torch.einsum("ij,jk,ki->i", V.T, X, V)
        pfr = (dg(pf).sum() / dg(pi).abs().sum()).item()
        y = dg(Y); yo.append(y)
        dmp, th = best_theta(y, torch.ones_like(tau), tau)
        print(f"  ORACLE | {s} | {err:.1e} | {pfr:+.3f} | {slope(tau, y):+.3f} | {rmslog(y, 1 / tau):.3f} | {dmp:.3f} [{th:+.2g}]")
    res = dict(name=name, lr_cap=lr / cap, zmax=zmax, drop=(L0 - Lo) / L0, runs={})
    print("  MEAS run | side | z_max(run) | floor share | beta_raw | beta_free | beta_floor | rmslog vs oracle: raw/tau  free/tau"
          "  raw/(tau+th) [th/tmin]  free/(tau+th) [th/tmin]")
    for rname, p in runs:
        if p is None:
            me, zr = meas, zmax
        else:
            Yr = shape_Ys(P, p); lrr, _ = tune_lr_fixed(P, Yr); me, _, zr = measure(P, Yr, lrr, tm)
        rows = []
        for s, (free, flo) in enumerate(me):
            tau = P["eig"][s][0]; y = yo[s]; raw = free + flo
            sr, sf = raw / tau, free / tau
            d = dict(floor_share=(flo.sum() / raw.sum()).item(), beta_raw=slope(tau, sr), beta_free=slope(tau, sf),
                     beta_floor=slope(tau, flo / tau), e_raw=rmslog(y, sr / tau), e_free=rmslog(y, sf / tau))
            d["e_raw_d"], d["th_raw"] = best_theta(y, sr, tau); d["e_free_d"], d["th_free"] = best_theta(y, sf, tau)
            rows.append(d)
            print(f"  {rname} | {s} | {zr:.3g} | {d['floor_share']:.3f} | {d['beta_raw']:+.3f} | {d['beta_free']:+.3f} | "
                  f"{d['beta_floor']:+.3f} | {d['e_raw']:.3f}  {d['e_free']:.3f}  {d['e_raw_d']:.3f} [{d['th_raw']:+.2g}]  "
                  f"{d['e_free_d']:.3f} [{d['th_free']:+.2g}]")
        res["runs"][rname] = rows
    res["oracle_y"] = [y.tolist() for y in yo]; res["tau"] = [P["eig"][s][0].tolist() for s in range(len(P["J"]))]
    print(f"  [{time.time() - t0:.0f}s]")
    return res


if __name__ == "__main__":
    import builtins, functools
    builtins.print = functools.partial(builtins.print, flush=True)
    mode = sys.argv[1] if len(sys.argv) > 1 else "time"
    if mode == "time":
        P = make(); Ys = Ys_of(P, [torch.log(1 / t) for t, _ in P["eig"]])
        t0 = time.time()
        for _ in range(10):
            loss(P, Ys, torch.tensor(0.1))
        print(f"loss eval {(time.time() - t0) / 10 * 1e3:.1f} ms")
    elif mode == "scan":
        for N in (5.0, 50.0, 500.0):
            for sig in (0.03, 0.3):
                P = make(N=N, sig=sig)
                Ys, lr, cap, L0, Lo, gn = oracle(P, rounds=6)
                tr = trajectories(P, Ys, lr); K = tr[0]; S = lr * P["eta"].sum().item()
                tm = P["T_run"] // 2
                fs = [(torch.einsum("ij,jk,ki->i", (Js @ V).T, tr[2][tm], Js @ V).sum() /
                       torch.einsum("ij,jk,ki->i", (Js @ V).T, tr[1][tm] + tr[2][tm], Js @ V).sum()).item()
                      for Js, (tau, V) in zip(P["J"], P["eig"])]
                print(f"N={N} sig={sig}: lr/cap={lr / cap:.3f} z_max={2 * S * torch.linalg.eigvalsh(K)[-1].item():.3g}"
                      f" drop={(L0 - Lo) / L0:.3f} floor share={', '.join(f'{f:.2f}' for f in fs)}")
    else:
        cases = json.loads(mode)
        out = [analyze(c["name"], make(**c["kw"])) for c in cases]
        with open(sys.argv[2], "w") as f:
            json.dump(out, f)

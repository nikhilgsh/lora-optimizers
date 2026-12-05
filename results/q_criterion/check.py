"""Numerical checks for results/q_criterion/derivation.md (float64, CPU, d = 64, k = 4).

Two criteria over the family (3) of docs/notes/dside_metric_coherent.md, Y = P (metric) = D^-1/2 R D^-1/2:
  J_cos: T-weighted cosine of the step to the dense step (H = T̃ = T here), small-ρ surrogate
         cos(P) = tr(P C) / sqrt(tr(P T P C) tr(T^-1 C)),  C = E[M̂ᵀM̂]   (lora_playground/momentum_model.py:94)
         and its finite-ρ deterministic equivalent (lora_playground/polar_deteq.py: polar_deteq_T).
  NQM:   excess loss after t steps of the noisy quadratic of docs/notes/longrun_quadratic.md in its linear-step limit
         Y_{s+1} = Y_s - η (Y_s H + ε_s) P, rows of ε iid N(0, Σ), Y_0 = ḡ H^-1, Σ = T - ḡᵀḡ / r, η tuned.

    python results/q_criterion/check.py > results/q_criterion/check_output.txt
"""
import math

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from lora_playground.longrun_quadratic import simulate
from lora_playground.polar_deteq import polar_deteq_T

torch.set_default_dtype(torch.float64)
torch.set_num_threads(4)


def sym(X):
    return 0.5 * (X + X.mT)


def spow(S, p):
    w, V = torch.linalg.eigh(sym(S))
    return (V * w ** p) @ V.T


# ---------------------------------------------------------------- instance
def make_T(d, seed, n_spikes=4, support=8, amps=(30.0, 15.0, 8.0, 4.0)):
    g = torch.Generator().manual_seed(seed)
    D0 = torch.exp(torch.randn(d, generator=g))
    O, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    bulk = O @ torch.diag(torch.arange(1, d + 1, dtype=torch.float64) ** -0.5) @ O.T
    sc = bulk.diagonal().mean()
    spk = torch.zeros(d, d)
    for i in range(n_spikes):
        v = torch.zeros(d)
        idx = torch.randperm(d, generator=g)[:support]
        v[idx] = torch.randn(support, generator=g)
        spk = spk + amps[i] * sc * torch.outer(v / v.norm(), v / v.norm())
    Dh = D0.sqrt()
    return sym(Dh[:, None] * (bulk + spk) * Dh[None, :]), sym(Dh[:, None] * bulk * Dh[None, :])


def make_signal(S0, T, r, snr, seed):
    """ḡ (r x d), rows N(0, S0) rescaled so ‖ḡ‖² / (r tr Σ) = snr with Σ = T - ḡᵀḡ / r."""
    g = torch.Generator().manual_seed(seed)
    gb = torch.randn(r, S0.shape[0], generator=g) @ torch.linalg.cholesky(S0).T
    # ‖ḡ‖² = snr r (tr T - ‖ḡ‖²/r)  ->  ‖ḡ‖² = snr r tr T / (1 + snr)
    gb = gb * math.sqrt(snr * r * T.trace() / (1 + snr)) / gb.norm()
    Sig = sym(T - gb.T @ gb / r)
    assert torch.linalg.eigvalsh(Sig).min() > 0, "Σ not PD; lower snr"
    return gb, Sig


# ---------------------------------------------------------------- family
def member_theta(D, U, th):
    d = D.numel()
    R = th[0] * (torch.eye(d) - U @ U.T) + U @ torch.diag(th[1:]) @ U.T
    Di = D.rsqrt()
    return Di[:, None] * R * Di[None, :]


def member(D, U, K, ell):
    return member_theta(D, U, torch.cat([(1 / ell).reshape(1), 1 / K]))


def whiten(D, S):
    Di = D.rsqrt()
    return Di[:, None] * S * Di[None, :]


def thm6f(D, T, k):
    lam, V = torch.linalg.eigh(whiten(D, T))
    return V[:, -k:], lam[-k:], lam[:-k].mean()


def Njj(U, K, ell):
    return ell * (1 - (U ** 2).sum(1)) + U ** 2 @ K


def phi_joint(T, k, iters=5000, tol=1e-13):
    m, D = T.diagonal(), T.diagonal().clone()
    for it in range(iters):
        U, K, ell = thm6f(D, T, k)
        Dn = m / Njj(U, K, ell)
        done = (Dn / D - 1).abs().max() < tol
        D = Dn
        if done:
            break
    U, K, ell = thm6f(D, T, k)
    return D, U, K, ell, it


def candidate(T, k):
    D = T.diagonal().clone()
    U, K, ell = thm6f(D, T, k)
    return D, U, K, ell


def kappa(U, K, ell):
    return (U ** 2 @ K) / ell


# ---------------------------------------------------------------- J_cos
def cos_small(P, T, C):
    PC = P @ C
    return PC.trace() / torch.sqrt((P @ T @ PC).trace() * torch.linalg.solve(T, C).trace())


def theta_system_cos(D, U, T, C):
    """cos² ∝ (θᵀb)² / θᵀAθ with b_a = tr(B_a C), A_ab = tr(B_a T B_b C) (sym), B_a the k+1 basis matrices."""
    d, k = U.shape
    Cw, Cc = whiten(D, T), whiten(D, C)
    Pm = [torch.eye(d) - U @ U.T] + [torch.outer(U[:, i], U[:, i]) for i in range(k)]
    b = torch.stack([(Pa * Cc).sum() for Pa in Pm])
    A = torch.stack([torch.stack([0.5 * ((Pa @ Cw @ Pb) * Cc.T).sum() + 0.5 * ((Pb @ Cw @ Pa) * Cc.T).sum()
                                  for Pb in Pm]) for Pa in Pm])
    return b, A


def dlogcos_dlogD(D, U, th, T, C):
    """Analytic ∂ log cos / ∂ log D_j (derivation.md (J-b))."""
    P = member_theta(D, U, th)
    PC, PT = P @ C, P @ T
    t1 = PC.diagonal() / PC.trace()
    t2 = 0.5 * ((PT @ PC).diagonal() + (PC @ PT).diagonal()) / (PT @ PC).trace()
    return -(t1 - t2)


# ---------------------------------------------------------------- NQM, linear-step limit
def nqm_excess(P, H, gb, Sig, eta, t):
    """Exact E ½ tr(Y_t H Y_tᵀ) for Y_{s+1} = Y_s - η (Y_s H + ε_s) P (derivation.md (N1)); differentiable.
    Whitened: z = y H^1/2, A = H^1/2 P H^1/2, B = I - ηA, z_{s+1} = z_s B - η ξ_s A, cov ξ = Σ̂ = H^-1/2 Σ H^-1/2.
    E = ½ tr(B^t Ĝ B^t) + ½ r η² tr(Σ_{s<t} B^s A Σ̂ A B^s)."""
    r = gb.shape[0]
    Hh, Hih = spow(H, 0.5), spow(H, -0.5)
    A = sym(Hh @ P @ Hh)
    B = torch.eye(A.shape[0]) - eta * A
    Gh = Hih @ gb.T @ gb @ Hih
    Cn = A @ (Hih @ Sig @ Hih) @ A
    # binary doubling for (B^t, N_t = Σ_{s<t} B^s Cn B^s)
    Pw, Nw = torch.eye(A.shape[0]), torch.zeros_like(A)      # accumulated: B^n, N_n
    Bp, Np = B, Cn                                           # current power-of-two block: B^m, N_m
    n = t
    while n:
        if n & 1:
            Nw = Nw + Pw @ Np @ Pw
            Pw = Pw @ Bp
        Np = Np + Bp @ Np @ Bp
        Bp = Bp @ Bp
        n >>= 1
    return 0.5 * (Pw @ Gh @ Pw).trace() + 0.5 * r * eta ** 2 * Nw.trace()


def nqm_tuned(P, H, gb, Sig, t):
    """min over η of the exact excess; returns (excess, η)."""
    A = sym(spow(H, 0.5) @ P @ spow(H, 0.5))
    amax = torch.linalg.eigvalsh(A).max().item()
    f = lambda le: nqm_excess(P, H, gb, Sig, math.exp(le), t).item()
    grid = np.linspace(math.log(1e-5 / amax), math.log(1.99 / amax), 80)
    vals = [f(x) for x in grid]
    j = int(np.argmin(vals))
    lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
    res = minimize_scalar(f, bounds=(lo, hi), method="bounded", options=dict(xatol=1e-10))
    return res.fun, math.exp(res.x)


def ej(x, G, S, r, t):
    """Per-direction excess in the aligned case: ½ G (1-x)^{2t} + ½ r S x (1-(1-x)^{2t}) / (2-x)."""
    q2t = (1 - x) ** (2 * t)
    return 0.5 * G * q2t + 0.5 * r * S * x * (1 - q2t) / (2 - x)


def u_star(c):
    """root of e^u + u - 1 = c (continuous-time per-direction optimum, u = 2 x t)."""
    from scipy.optimize import brentq
    return brentq(lambda u: math.exp(u) + u - 1 - c, 0.0, max(1.0, math.log(c + 1) + 1))


def aligned_nqm(D, U, T, gb, Sig, t, k):
    """Semi-closed form at aligned U (eigvecs of C_w = D^-1/2 T D^-1/2), η = 1 gauge:
    retained i: x_i* = argmin_x e_i(x); complement: s = argmin Σ_c e_j(s λ_j).  η_i = x_i*/λ_i, w = s."""
    r = gb.shape[0]
    lam, V = torch.linalg.eigh(whiten(D, T))
    gw = gb * D.rsqrt()[None, :]
    Sw = whiten(D, Sig)
    Gj = ((gw @ V) ** 2).sum(0) / lam
    Sj = torch.einsum("ij,ik,kj->j", V, Sw, V) / lam
    idx_top = list(range(len(lam) - k, len(lam)))
    xs = []
    for i in idx_top:
        f = lambda lx: ej(math.exp(lx), Gj[i].item(), Sj[i].item(), r, t)
        res = minimize_scalar(f, bounds=(math.log(1e-7), math.log(1.99)), method="bounded", options=dict(xatol=1e-12))
        xs.append(math.exp(res.x))
    c = list(range(len(lam) - k))
    lc = lam[c]
    fs = lambda ls: sum(ej(math.exp(ls) * lc[j].item(), Gj[c[j]].item(), Sj[c[j]].item(), r, t) for j in range(len(c)))
    res = minimize_scalar(fs, bounds=(math.log(1e-7 / lc.max().item()), math.log(1.99 / lc.max().item())),
                          method="bounded", options=dict(xatol=1e-12))
    s = math.exp(res.x)
    xs = torch.tensor(xs)
    th = torch.cat([torch.tensor([s]), xs / lam[idx_top]])
    rho = Gj / (r * Sj)
    sep = sum(ej(xs[n].item(), Gj[i].item(), Sj[i].item(), r, t) for n, i in enumerate(idx_top)) + res.fun
    return V[:, idx_top], th, xs, s, rho, lam, sep


# ---------------------------------------------------------------- joint autograd maximizers
def unpack(params):
    logD, Ur, a, c = params
    U, Rq = torch.linalg.qr(Ur)
    U = U * torch.sign(torch.diagonal(Rq))[None, :]
    w = a.exp()
    return logD.exp(), U, torch.cat([w.reshape(1), w * torch.sigmoid(c)])


def joint_opt(loss_fn, init, iters=300, fix_D=False, fix_U=False):
    """Minimize loss_fn(D, U, θ) over the constrained family (η_i < w ⇔ K_i > ℓ) from init (D, U, K, ℓ)."""
    D0, U0, K0, l0 = init
    logD = D0.log().clone().requires_grad_(not fix_D)
    Ur = U0.clone(memory_format=torch.contiguous_format).requires_grad_(not fix_U)
    a = torch.tensor(-math.log(l0)).requires_grad_()
    ratio = (l0 / K0).clamp(1e-6, 1 - 1e-6)
    c = torch.log(ratio / (1 - ratio)).clone().requires_grad_()
    ps = [p for p in (logD, Ur, a, c) if p.requires_grad]
    opt = torch.optim.LBFGS(ps, lr=1, max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-11,
                            tolerance_change=1e-14, history_size=50)

    def closure():
        opt.zero_grad()
        loss = loss_fn(*unpack((logD, Ur, a, c)))
        loss.backward()
        return loss

    for _ in range(3):
        opt.step(closure)
    with torch.no_grad():
        return unpack((logD, Ur, a, c))


def hr(s):
    print("\n" + "=" * 110 + "\n" + s + "\n" + "=" * 110, flush=True)


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1])


def main():
    d, k, r = 64, 4, 8
    T, Tbulk = make_T(d, seed=0)
    H = T
    Dp, Up, Kp, lp, it = phi_joint(T, k)
    Dc, Uc, Kc, lc = candidate(T, k)
    kapP = kappa(Up, Kp, lp)
    print(f"instance: d {d}, k {k}, r {r}; Φ fixed point after {it} alternations; "
          f"top whitened eigenvalues at Φ's D {np.round(Kp.numpy(), 2)}, Φ level {lp:.4f}")
    print(f"candidate vs Φ: log(D_cand/D_Φ) = log N_jj: {torch.allclose(Dc / Dp, Njj(Up, Kp, lp), rtol=1e-8)}; "
          f"corr(log D_cand/D_Φ, log κ_Φ) {corr(np.log((Dc / Dp).numpy()), np.log(kapP.numpy() + 1e-12)):+.3f}")
    g = torch.Generator().manual_seed(5)

    # ============================================================== J_cos
    hr("J1  J_cos block (a): cos² = (θᵀb)²/θᵀAθ maximized by θ ∝ A^-1 b; aligned U: K_i = λ_i, ℓ = tr(C_c C̃)/tr(P_c C̃)")
    gb_b, Sig_b = make_signal(Tbulk, T, r, 0.01, seed=3)
    S_models = {"C = rT (A6; exact for raw gradients in the NQM model)": r * T,
                # β = 0.9 EMA momentum: signal + noise scaled by (1-β)/(1+β); signal off the spikes at SNR 0.05
                "C = ḡᵀḡ + (1-β)/(1+β) rΣ, signal off the spikes": gb_b.T @ gb_b + (0.1 / 1.9) * r * Sig_b}
    for name, C in S_models.items():
        U, lam, _ = thm6f(Dp, T, k)
        b, A = theta_system_cos(Dp, U, T, C)
        th = torch.linalg.solve(A, b)
        th = th / th[0]
        Cw, Cc_ = whiten(Dp, T), whiten(Dp, C)
        Pc = torch.eye(d) - U @ U.T
        ell_cf = ((Pc @ Cw @ Pc) * Cc_).sum() / (Pc * Cc_).sum()
        th_cf = torch.cat([torch.ones(1), ell_cf / lam])
        offd = (A - torch.diag(A.diagonal())).abs().max() / A.diagonal().abs().max()
        P0 = member_theta(Dp, U, th)
        c0 = cos_small(P0, T, C)
        worst = max((cos_small(member_theta(Dp, U, th * torch.exp(1e-3 * torch.randn(k + 1, generator=g))), T, C) / c0 - 1).item()
                    for _ in range(300))
        lamc = torch.linalg.eigvalsh(Cw)[:-k]
        print(f"{name}: |closed form - A^-1 b| {(th - th_cf).abs().max():.1e}, A offdiag/diag {offd:.1e}, "
              f"max gain of 300 perturbations {worst:+.1e}")
        print(f"    ℓ_J {ell_cf:.4f} | S₂/S₁ {(lamc ** 2).sum() / lamc.sum():.4f} | Φ level (mean) {lamc.mean():.4f}; "
              f"K_i ≥ ℓ_J: {bool((lam >= ell_cf).all())}; cos at J-(a) {c0:.4f}, at Φ {cos_small(member(Dp, Up, Kp, lp), T, C):.4f}")

    hr("J2  J_cos block (b): analytic ∂log cos/∂log D vs autograd; at C = rT and aligned (a) it is result 14's q_j = z* h_j")
    C = r * T
    U, lam, _ = thm6f(Dp, T, k)
    b, A = theta_system_cos(Dp, U, T, C)
    th = torch.linalg.solve(A, b)
    lD = Dp.log().clone().requires_grad_()
    torch.log(cos_small(member_theta(lD.exp(), U, th), T, C)).backward()
    an = dlogcos_dlogD(Dp, U, th, T, C)
    Cw = whiten(Dp, T)
    lw, Vw = torch.linalg.eigh(Cw)
    Hc = Vw[:, :-k] @ torch.diag(lw[:-k]) @ Vw[:, :-k].T
    z = (lw[:-k] ** 2).sum() / lw[:-k].sum()
    hj, qj = Hc.diagonal(), (Hc @ Hc).diagonal()
    print(f"max |analytic - autograd| {(an - lD.grad).abs().max():.2e} (scale {an.abs().max():.2e}); Σ_j ∂ = {an.sum():.1e}")
    print(f"analytic ∂ ∝ (q_j - z* h_j): corr {corr(an.numpy(), (qj - z * hj).numpy()):+.6f}, "
          f"ratio spread {((an / (qj - z * hj)).std() / (an / (qj - z * hj)).mean().abs()).item():.1e}")

    hr("J3  J_cos joint (small ρ, C = rT): autograd over (D, U, K, ℓ) from Φ and from the candidate")
    lossJ = lambda D_, U_, th_: -torch.log(cos_small(member_theta(D_, U_, th_), T, r * T))
    res = []
    for nm, init in (("Φ", (Dp, Up, Kp, lp)), ("cand", (Dc, Uc, Kc, lc))):
        DJ, UJ, thJ = joint_opt(lossJ, init)
        res.append((cos_small(member_theta(DJ, UJ, thJ), T, r * T).item(), nm, DJ, UJ, thJ))
    res.sort(key=lambda x: -x[0])
    cJ, nm, DJ, UJ, thJ = res[0]
    KJ, lJ = 1 / thJ[1:], 1 / thJ[0]
    UJa, lamJ, _ = thm6f(DJ, T, k)
    sh = np.log((DJ / Dp).numpy()); sh -= sh.mean()
    shc = np.log((Dc / Dp).numpy()); shc -= shc.mean()
    print(f"cos: Φ {cos_small(member(Dp, Up, Kp, lp), T, r * T):.4f}  cand {cos_small(member(Dc, Uc, Kc, lc), T, r * T):.4f}  "
          f"J-joint {cJ:.4f} (best start {nm}; other start {res[1][0]:.4f})  dense 1")
    print(f"J-joint: U = top-k eigvecs of C_w at its D: min cos of principal angles {torch.linalg.svdvals(UJ.T @ UJa).min():.6f}; "
          f"K_J/λ {np.round((KJ / lamJ).numpy(), 4)}; ℓ_J/(S₂/S₁) "
          f"{(lJ / ((torch.linalg.eigvalsh(whiten(DJ, T))[:-k] ** 2).sum() / torch.linalg.eigvalsh(whiten(DJ, T))[:-k].sum())).item():.4f}")
    print(f"D shift J vs Φ (demeaned log): corr with log κ_Φ {corr(sh, np.log(kapP.numpy() + 1e-12)):+.3f}, "
          f"with the candidate's shift {corr(sh, shc):+.3f}, std {sh.std():.3f} (candidate std {shc.std():.3f})")
    print(f"κ_top: Φ {(Kp.max() / lp).item():.2f}  J-joint {(KJ.max() / lJ).item():.2f}  cand {(Kc.max() / lc).item():.2f}")

    hr("J4  finite ρ (deteq polar_deteq_T): optimal level ratio at Φ's (D, U) with K_i = λ_i c (retained a_i equal)")
    lw_all = torch.linalg.eigvalsh(whiten(Dp, T))
    lam_c, lam_t = lw_all[:-k].numpy(), lw_all[-k:].numpy()
    z_small = (lam_c ** 2).sum() / lam_c.sum()
    for rr in (2, 8, 32, 64):
        def Jdet(lz, rr=rr):
            zz = math.exp(lz)
            a = np.concatenate([np.ones(k), lam_c / zz])
            return polar_deteq_T(a, rr).J
        resz = minimize_scalar(Jdet, bounds=(math.log(z_small / 4), math.log(z_small * 4)), method="bounded",
                               options=dict(xatol=1e-5))
        zs = math.exp(resz.x)
        # are equal retained a_i optimal? perturb retained a_i individually
        a0 = np.concatenate([np.ones(k), lam_c / zs])
        j0 = polar_deteq_T(a0, rr).J
        gains = []
        for i in range(k):
            for f in (0.97, 1.03):
                a1 = a0.copy(); a1[i] *= f
                gains.append(j0 - polar_deteq_T(a1, rr).J)
        print(f"r {rr:2d} (ρ {rr / d:.3f}): z*_deteq {zs:.4f}  (small-ρ S₂/S₁ {z_small:.4f}, Φ mean {lam_c.mean():.4f}); "
              f"J at z*: {j0:.5f}, at S₂/S₁ {Jdet(math.log(z_small)):.5f}, at Φ mean {Jdet(math.log(lam_c.mean())):.5f}; "
              f"max J decrease from perturbing one retained a_i ±3% {max(gains):+.1e}")

    # ============================================================== NQM
    hr("N1  linear-step NQM: closed form (N1) vs direct simulation (no momentum, no normalization)")
    gb, Sig = make_signal(T, T, r, 0.005, seed=1)
    P = member(Dp, Up, Kp, lp)
    for t in (50, 200):
        eta = 0.3 / torch.linalg.eigvalsh(sym(spow(H, .5) @ P @ spow(H, .5))).max().item()
        n = 20000
        gen = torch.Generator().manual_seed(2)
        Y = (torch.linalg.solve(H, gb.T).T).expand(n, r, d).clone()
        Lh = torch.linalg.cholesky(Sig)
        for s in range(t):
            Y = Y - eta * ((Y @ H + torch.randn(n, r, d, generator=gen) @ Lh.T) @ P)
        ex = 0.5 * ((Y @ H) * Y).sum((-2, -1))
        print(f"t {t}: MC {ex.mean():.6f} ± {ex.std() / math.sqrt(n):.1e}   closed form {nqm_excess(P, H, gb, Sig, eta, t):.6f}")

    hr("N2  linear limit vs the note's simulator (β = 0.9 Nesterov EMA momentum, unit-Frobenius steps; "
       "longrun_quadratic.simulate), tuned lr, linear step_fn M ↦ M P")
    for nmP, Pm in (("Φ", member(Dp, Up, Kp, lp)), ("cand", member(Dc, Uc, Kc, lc)), ("dense", torch.linalg.inv(T))):
        Y0 = torch.linalg.solve(H, gb.T).T
        L0 = 0.5 * ((Y0 @ H) * Y0).sum().item()
        out = {}
        for t in (200, 1000):
            ex_cf, eta_cf = nqm_tuned(Pm, H, gb, Sig, t)
            out[t] = ex_cf / L0
        # simulate on a log lr grid
        lrs = torch.tensor([Y0.norm().item() * 0.0078 * 2 ** (j / 2) for j in range(-8, 5)])
        simr = simulate(lambda M: M @ Pm, H, Y0, spow(Sig, 0.5), lrs, 32, 1000, [200, 1000], seed=0)
        sm = {t: (simr["excess"][t].mean(1) / simr["L0"]) for t in (200, 1000)}
        best = {t: (sm[t].min().item(), int(sm[t].argmin())) for t in (200, 1000)}
        print(f"{nmP:6s} tuned excess/L₀: linear-limit formula T=200 {out[200]:.4f}, T=1000 {out[1000]:.4f} | "
              f"simulator T=200 {best[200][0]:.4f} (lr idx {best[200][1]}), T=1000 {best[1000][0]:.4f} (lr idx {best[1000][1]}; grid 0..12)")

    hr("N3  aligned NQM semi-closed form: separable sum = exact formula; per-direction x* vs the u-equation")
    for t in (200, 1000):
        U, th, xs, s, rho, lam, sep = aligned_nqm(Dp, Up, T, gb, Sig, t, k)
        Pm = member_theta(Dp, U, th)
        ex = nqm_excess(Pm, H, gb, Sig, 1.0, t).item()
        uu = torch.tensor([u_star(4 * t * rho[-k + i].item()) / (2 * t) for i in range(k)])
        print(f"t {t}: separable {sep:.8f} vs exact {ex:.8f}; x* {np.round(xs.numpy(), 5)} u-eq {np.round(uu.numpy(), 5)}; "
              f"SNR ρ_i (retained) {np.round(rho[-k:].numpy(), 4)}")

    hr("N4  NQM family optimum vs Φ, candidate, J_cos-joint, dense (tuned η, exact linear-limit excess / L₀)")
    sigmods = {"signal ∝ T (Ĝ ≈ isotropic)": T, "signal ∝ diag T": torch.diag(T.diagonal()), "signal off the spikes (bulk)": Tbulk}
    PJ = member_theta(DJ, UJ, thJ)
    for sname, S0 in sigmods.items():
        for snr in (0.0005, 0.005, 0.02):
            try:
                gb, Sig = make_signal(S0, T, r, snr, seed=1)
            except AssertionError:
                print(f"\n{sname}, SNR {snr}: Σ = T - ḡᵀḡ/r not PD, skipped")
                continue
            Y0 = torch.linalg.solve(H, gb.T).T
            L0 = 0.5 * ((Y0 @ H) * Y0).sum().item()
            print(f"\n{sname}, SNR ‖ḡ‖²/(r trΣ) = {snr}")
            for t in (200, 1000):
                vals = {nm: nqm_tuned(Pm, H, gb, Sig, t)[0] / L0 for nm, Pm in
                        (("Φ", member(Dp, Up, Kp, lp)), ("cand", member(Dc, Uc, Kc, lc)), ("Jcos", PJ),
                         ("dense", torch.linalg.inv(T)))}
                Ua, tha, xs, s_, rho, lam, sep = aligned_nqm(Dp, Up, T, gb, Sig, t, k)
                vals["NQM-aligned@Φ D"] = sep / L0
                eta0 = nqm_tuned(member(Dp, Up, Kp, lp), H, gb, Sig, t)[1]
                lossN = lambda D_, U_, th_: torch.log(nqm_excess(member_theta(D_, U_, th_), H, gb, Sig, eta0, t))
                best = None
                for init in ((Dp, Ua, 1 / tha[1:] * eta0, 1 / tha[0] * eta0), (Dc, Uc, Kc, lc)):
                    try:
                        DN, UN, thN = joint_opt(lossN, init, iters=200)
                        vN = nqm_tuned(member_theta(DN, UN, thN), H, gb, Sig, t)[0] / L0
                    except Exception as e:  # noqa: BLE001
                        print("  joint failed:", e)
                        continue
                    if best is None or vN < best[0]:
                        best = (vN, DN, UN, thN)
                vals["NQM-joint"] = best[0]
                _, DN, UN, thN = best
                KN, lN = 1 / thN[1:], 1 / thN[0]
                shN = np.log((DN / Dp).numpy()); shN -= shN.mean()
                ka = (tha[0] / tha[1:])  # aligned κ_i = w/η_i
                print(f"  T={t:4d}: " + "  ".join(f"{a} {b:.4f}" for a, b in vals.items()))
                print(f"          κ (retained, ascending λ): Φ {np.round((Kp / lp).numpy(), 2)}  J_cos-(a) "
                      f"{np.round((Kp / z_small).numpy(), 2)}  NQM-aligned {np.round(ka.numpy(), 2)}  "
                      f"NQM-joint top {(KN.max() / lN).item():.2f};  SNR ρ_i {np.round(rho[-k:].numpy(), 4)}, "
                      f"complement median ρ {rho[:-k].median().item():.4f}")
                print(f"          NQM-joint D shift vs Φ: corr with log κ_Φ {corr(shN, np.log(kapP.numpy() + 1e-12)):+.2f}, "
                      f"with candidate's shift {corr(shN, shc):+.2f}, std {shN.std():.2f}")


if __name__ == "__main__":
    main()

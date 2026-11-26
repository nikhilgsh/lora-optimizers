"""Fixed-window oracle for polon's d-side metric: the best diagonal + rank-k metric held fixed over a refresh window.

Shapes: M (r x d) a momentum (m_A, or m_Bᵀ); D (d,) the step's diagonal, ds = D^1/2; U (d x k) orthonormal; K (k,) > 0.
The metric is Q̂ = D^1/2 (I + U (K - 1) Uᵀ) D^1/2, applied through the factor
    W = D^-1/2 S,  S = I + U (K^-1/2 - 1) Uᵀ,  W Wᵀ = Q̂^-1,
so W = Q̂^-1/2 O for an orthogonal O and the step msign(M W) Wᵀ = msign(M Q̂^-1/2) Q̂^-1/2 (all in O(r d k)).
The reference is the dense step with the true metric T: msign(M T^-1/2) T^-1/2.
Error of a step: e = 1 - cos(Δ, Δ_ref) (Frobenius; scale-free, the merged rule sets the size).

Oracle: minimize the mean error over a TRAIN set of momenta over (U, log K) [and optionally log D], by Adam with
U = qr(Z).Q, from several initializations; report the best-by-train fit's error on a disjoint TEST set.
  (a) Q-only:     momenta synthetic, M = G T^1/2 with G iid Gaussian (r x d), so M T^-1/2 = G;
  (b) hindsight:  momenta the real ones recorded over the window (train / test interleaved in time).
Lower bound (fixed D): any diagonal + rank-k metric with diagonal part D gives mean error over momenta M_1..M_L
    >= (1 / 2L) Σ_{i>k} σ_i(V Π)²,  V = stacked unit-norm references, Π = projector off span of the rows of M_h D^-1
(scripts/diag/lowrank_bound.py derivation; Q̂^-1 = D^-1 + E, rank E <= k).
"""
import torch


def w_apply(X, ds, U, K):
    """X W for X (..., r, d)."""
    Y = X / ds
    return Y + ((Y @ U) * (K.rsqrt() - 1)) @ U.mT


def wt_apply(Y, ds, U, K):
    """Y Wᵀ for Y (..., r, d)."""
    return (Y + ((Y @ U) * (K.rsqrt() - 1)) @ U.mT) / ds


def msign(X):
    """(X Xᵀ)^-1/2 X for X (..., r, d), r <= d, full row rank. Runs in float64 (the Gram squares cond(X))."""
    Xd = X.double()
    G = Xd @ Xd.mT
    G = 0.5 * (G + G.mT)
    w, V = torch.linalg.eigh(G)
    Gi = (V * w.clamp_min(w.amax(-1, keepdim=True) * 1e-14).rsqrt().unsqueeze(-2)) @ V.mT
    return (Gi @ Xd).to(X.dtype)


def lowrank_step(M, ds, U, K):
    return wt_apply(msign(w_apply(M, ds, U, K)), ds, U, K)


def dense_step(M, Tisqrt):
    return msign(M @ Tisqrt) @ Tisqrt


def cos_err(A, B, W=None):
    """1 - cos per leading index, for A, B (..., r, d); W (d x d, SPD) weights the inner product tr(A W Bᵀ)
    (None: Frobenius; W = T: the loss-relevant geometry when T ~ Gauss-Newton)."""
    AW, BW = (A, B) if W is None else (A @ W, B @ W)
    num = (AW * B).sum((-2, -1))
    return 1 - num / torch.sqrt((AW * A).sum((-2, -1)) * (BW * B).sum((-2, -1)))


def sym_pow(T, p):
    w, V = torch.linalg.eigh(0.5 * (T + T.mT))
    return (V * w.clamp_min(w.amax() * 1e-12) ** p) @ V.mT


def eig_init(T, ds, k, select="kl"):
    """k eigenpairs of R = D^-1/2 T D^-1/2 (the metric's own whitening), chosen by the KL score lam - 1 - log lam
    (select="kl", polon's rule; exact when R - I has rank <= k) or by the largest lam (select="top", the oracle of
    fullmetric_step, which never keeps a lam < 1 direction)."""
    R = T / ds[:, None] / ds[None, :]
    lam, V = torch.linalg.eigh(0.5 * (R + R.mT))
    lam = lam.clamp_min(lam[-1] * 1e-12)
    idx = (lam - 1 - lam.log()).topk(k).indices if select == "kl" else torch.arange(lam.numel() - k, lam.numel())
    return V[:, idx].contiguous(), lam[idx]


def rank_bound(refs, Ms, D, k):
    """(1 / 2L) Σ_{i>k} σ_i(V Π)² for refs, Ms (L, r, d): the lower bound on the mean error of any metric with
    diagonal part D and a rank-k correction (module docstring)."""
    L, r, d = Ms.shape
    S = (Ms / D).reshape(L * r, d)
    if S.shape[0] >= d:
        return 0.0
    Qs = torch.linalg.qr(S.mT).Q
    V = (refs / refs.norm(dim=(-2, -1), keepdim=True)).reshape(L * r, d)
    VP = V - (V @ Qs) @ Qs.mT
    sv = torch.linalg.svdvals(VP)
    return ((sv[k:] ** 2).sum() / (2 * L)).item()


def fit_oracle(Mtr, refs_tr, ds, inits, iters=300, lr=0.03, free_diag=False, log_every=0, batch_fn=None,
               eval_every=25, freeze_U=False, freeze_K=False, W=None):
    """Minimize mean cos_err(lowrank_step(M, ds', U, K), ref) over (U, log K) [and log of a diagonal rescale of D].

    Mtr, refs_tr (L, r, d); inits: list of (name, U0, K0) or (name, U0, K0, ds0) (ds0 replaces ds for that init).
    Adam; U = qr(Z).Q (columns sign-fixed to Z's), Z's step scaled by 1/sqrt(d) so the relative change per step matches
    log K's. Returns dict(name, U, K, ds, train, curve) of the best iterate (by train error) over all inits;
    'per_init' gives each init's best train error.
    batch_fn: if given, each gradient step uses a fresh batch (Ms, refs) = batch_fn() (stochastic minimization of an
    expected error), and the best iterate is tracked on the fixed (Mtr, refs_tr) every eval_every steps.
    freeze_U / freeze_K hold U / K at the init (ablations: which part of the metric the oracle's gain comes from)."""
    d = ds.numel()
    best, per_init = None, {}
    for init in inits:
        name, U0, K0 = init[:3]
        ds0 = init[3] if len(init) > 3 else ds
        Z = U0.clone().requires_grad_(True)
        lk = K0.log().clone().requires_grad_(True)
        ld = torch.zeros_like(ds0).requires_grad_(True)
        groups = ([] if freeze_U else [dict(params=[Z], lr=lr / d ** 0.5)]) + ([] if freeze_K else [dict(params=[lk], lr=lr)])
        if free_diag:
            groups.append(dict(params=[ld], lr=lr))
        if not groups:
            raise ValueError("fit_oracle: nothing to fit (U and K frozen, diagonal fixed)")
        opt = torch.optim.Adam(groups)
        cur, curve = None, []
        for it in range(iters + 1):
            Qz, Rz = torch.linalg.qr(Z)
            dg = torch.diagonal(Rz)
            U = Qz * torch.where(dg != 0, torch.sign(dg), torch.ones_like(dg))
            dsi = ds0 * ld.exp() if free_diag else ds0
            track = batch_fn is None or it % eval_every == 0 or it == iters
            if batch_fn is None:
                loss = cos_err(lowrank_step(Mtr, dsi, U, lk.exp()), refs_tr, W).mean()
                v = loss.item()
            else:
                if track:
                    with torch.no_grad():
                        v = cos_err(lowrank_step(Mtr, dsi, U, lk.exp()), refs_tr, W).mean().item()
                Mb, Rb = batch_fn()
                loss = cos_err(lowrank_step(Mb, dsi, U, lk.exp()), Rb, W).mean()
            if track:
                curve.append(v)
            if track and (cur is None or v < cur["train"]):
                cur = dict(name=name, U=U.detach().clone(), K=lk.detach().exp(), ds=dsi.detach().clone(), train=v,
                           it=it)
            if log_every and it % log_every == 0:
                print(f"  [{name}] it {it} train {v:.5f}", flush=True)
            if it == iters:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        cur["curve"] = curve
        per_init[name] = dict(train=cur["train"], it=cur["it"], start=curve[0])
        if best is None or cur["train"] < best["train"]:
            best = cur
    best["per_init"] = per_init
    return best


def score_side(T, D, U, K, M_tr, M_te, k=None, iters=300, lr=0.03, synthetic=0, gen=None, free_diag=False,
               live=None, log_every=0):
    """Polon vs the fixed-window oracle on one module side.

    T (d x d) the reference metric (damped as the step's diagonal); D, U, K polon's metric at the window start;
    M_tr, M_te (L, r, d) real momenta (train / test split of the window). synthetic > 0 also fits oracle (a) on that
    many synthetic momenta per split (G T^1/2, G ~ N(0, 1) from gen). live: optional list over M_te of polon's
    applied (D, U, K) at that momentum, scored as 'polon_live'.
    Returns errors (mean over the split) of diag, polon (window-start metric held fixed), oracle_b [, oracle_a,
    polon_live], the rank bound on each split, and h = (polon - oracle) / (diag - oracle) on test."""
    k = U.shape[1] if k is None else k
    ds = D.sqrt()
    Tis = sym_pow(T, -0.5)
    ref_tr, ref_te = dense_step(M_tr, Tis), dense_step(M_te, Tis)
    one = torch.ones(k, dtype=D.dtype, device=D.device)
    Ue, Ke = eig_init(T, ds, k)
    Ut, Kt = eig_init(T, ds, k, "top")
    ev = lambda Ms, refs, ds_, U_, K_: cos_err(lowrank_step(Ms, ds_, U_, K_), refs).mean().item()
    out = dict(d=D.numel(), k=k)
    for split, Ms, refs in (("train", M_tr, ref_tr), ("test", M_te, ref_te)):
        out[f"diag_{split}"] = ev(Ms, refs, ds, U, one)
        out[f"polon_{split}"] = ev(Ms, refs, ds, U, K)
        out[f"eig_{split}"] = ev(Ms, refs, ds, Ue, Ke)
        out[f"eigtop_{split}"] = ev(Ms, refs, ds, Ut, Kt)
        # the bound holds for metrics whose diagonal part is D: not for the free-diagonal oracle
        out[f"bound_{split}"] = None if free_diag else rank_bound(refs, Ms, D, k)
    inits = [("polon", U, K), ("eig", Ue, Ke), ("eigtop", Ut, Kt)]
    fb = fit_oracle(M_tr, ref_tr, ds, inits, iters, lr, free_diag, log_every)
    out["oracle_b_train"] = fb["train"]
    out["oracle_b_test"] = ev(M_te, ref_te, fb["ds"], fb["U"], fb["K"])
    out["oracle_b_init"] = fb["name"]
    out["oracle_b_per_init"] = fb["per_init"]
    if synthetic:
        Th = sym_pow(T, 0.5)
        r = M_tr.shape[-2]
        G_tr = torch.randn(synthetic, r, D.numel(), dtype=D.dtype, device=D.device, generator=gen)
        G_te = torch.randn(synthetic, r, D.numel(), dtype=D.dtype, device=D.device, generator=gen)
        S_tr, S_te = G_tr @ Th, G_te @ Th
        sr_tr, sr_te = msign(G_tr) @ Tis, msign(G_te) @ Tis        # M T^-1/2 = G
        fa = fit_oracle(S_tr, sr_tr, ds, inits, iters, lr, free_diag, log_every)
        out["oracle_a_train_syn"] = fa["train"]
        out["oracle_a_test_syn"] = ev(S_te, sr_te, fa["ds"], fa["U"], fa["K"])
        out["polon_test_syn"] = ev(S_te, sr_te, ds, U, K)
        out["diag_test_syn"] = ev(S_te, sr_te, ds, U, one)
        out["oracle_a_test"] = ev(M_te, ref_te, fa["ds"], fa["U"], fa["K"])    # the Q-only fit on the real momenta
        out["oracle_a_init"] = fa["name"]
    if live is not None:
        errs = [cos_err(lowrank_step(M[None], Dl.sqrt(), Ul, Kl), R[None]).item()
                for M, R, (Dl, Ul, Kl) in zip(M_te, ref_te, live)]
        out["polon_live_test"] = sum(errs) / len(errs)
    for o in ("oracle_b", "oracle_a"):
        if f"{o}_test" in out:
            den = out["diag_test"] - out[f"{o}_test"]
            out[f"h_{o}"] = (out["polon_test"] - out[f"{o}_test"]) / den if den > 0 else float("nan")
    return out


def filler_form(ds, U, K, z):
    """The metric D^1/2 (diag(z) + U C Uᵀ) D^1/2, C = diag(K) - Uᵀ diag(z) U (U's values kept at K, every direction
    outside U filled at z_j per coordinate), rewritten in this module's form D'^1/2 (I + U' (K' - I) U'ᵀ) D'^1/2:
    D' = D z, B = Z^-1/2 U = Qb Rb, Rb C Rbᵀ = V E Vᵀ, U' = Qb V, K' = 1 + E. z: (d,) > 0 or a scalar.
    Raises if the metric is not PD (K' <= 0)."""
    z = torch.as_tensor(z, dtype=ds.dtype, device=ds.device).expand_as(ds)
    C = torch.diag(K) - U.mT @ (z[:, None] * U)
    Qb, Rb = torch.linalg.qr(U / z.sqrt()[:, None])
    E, V = torch.linalg.eigh(0.5 * (Rb @ C @ Rb.mT + (Rb @ C @ Rb.mT).mT))
    Kp = 1 + E
    if Kp.min() <= 0:
        raise ValueError(f"filler metric not PD: min K' = {Kp.min().item():.3e}")
    return ds * z.sqrt(), Qb @ V, Kp


def own_fillers(U, K, floor=0.02):
    """Leftover levels from polon's own U, K, assuming diag(D^-1/2 T D^-1/2) = 1 (what D is fitted to make true):
    scalar z = (d - Σ K) / (d - k); per coordinate z_j = (1 - Σ_i K_i U_ji²) / (1 - Σ_i U_ji²), floored."""
    d, k = U.shape
    z = ((d - K.sum()) / (d - k)).clamp_min(floor)
    lev = (U ** 2).sum(1)
    zj = ((1 - (U ** 2 * K).sum(1)) / (1 - lev).clamp_min(1e-3)).clamp_min(floor)
    return z, zj


def candidate_forms(T, D, U, K, Ms, refs, zgrid=(0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0), W=None):
    """score_window's structured candidates {name: (ds, U, K)} (see its docstring); the z grids select on refs.
    Returns (forms, zbest, not_pd, z, zj)."""
    k = U.shape[1]
    ds = D.sqrt()
    one = torch.ones(k, dtype=D.dtype, device=D.device)
    err_fit = lambda ds_, U_, K_: cos_err(lowrank_step(Ms, ds_, U_, K_), refs, W).mean().item()
    z, zj = own_fillers(U, K)
    Ue, Ke = eig_init(T, ds, k)
    Ut, Kt = eig_init(T, ds, k, "top")
    forms = {"diag": (ds, U, one), "polon": (ds, U, K), "eigkl": (ds, Ue, Ke), "eigtop": (ds, Ut, Kt)}
    not_pd = []
    for n, zz in (("polon_z", z), ("polon_zj", zj)):
        try:
            forms[n] = filler_form(ds, U, K, zz)
        except ValueError:          # the filled metric is indefinite (small K where z_j is large): candidate skipped
            not_pd.append(n)
    zbest = {}
    for base, (U_, K_) in (("polon", (U, K)), ("eigtop", (Ut, Kt))):
        gz = []
        for zz in zgrid:
            try:
                f = filler_form(ds, U_, K_, zz)
                gz.append((err_fit(*f), zz, f))
            except ValueError:
                pass
        e, zz, f = min(gz, key=lambda t: t[0])
        forms[f"{base}_zgrid"] = f
        zbest[base] = zz
    return forms, zbest, not_pd, z, zj


def surrogate_jw(T, ds, U, K, Tinv_tr=None):
    """Small-r surrogate of the expected step error under M = G T^1/2 (msign acting as a scalar on G A):
    J_w = 1 - tr(Q̂^-1) / sqrt(tr(T Q̂^-2) tr(T^-1)) = 1 - cos_T(Q̂^-1, T^-1), <X, Y>_T = tr(X T Y)."""
    W = (1.0 / ds)[:, None] * (torch.eye(ds.numel(), dtype=ds.dtype, device=ds.device) + U @ torch.diag(K.rsqrt() - 1) @ U.mT)
    Qi = W @ W.mT
    TQi = T @ Qi
    ti = torch.linalg.inv(T).diagonal().sum() if Tinv_tr is None else Tinv_tr
    return (1 - Qi.diagonal().sum() / (torch.sqrt((TQi * Qi.mT).sum()) * ti.sqrt())).item()


def surrogate_jt(T, ds, U, K):
    """Small-r surrogate of the expected T-weighted step error (<X, Y> = tr(X T Yᵀ), the loss-relevant geometry when T
    ~ Gauss-Newton): J_T,w = 1 - tr(A) / sqrt(d tr(A²)) = 1 - mean(c) / rms(c), c = eig(A), A = T^1/2 Q̂^-1 T^1/2."""
    W = (1.0 / ds)[:, None] * (torch.eye(ds.numel(), dtype=ds.dtype, device=ds.device) + U @ torch.diag(K.rsqrt() - 1) @ U.mT)
    QiT = W @ W.mT @ T
    return (1 - QiT.diagonal().sum() / torch.sqrt(ds.numel() * (QiT * QiT.mT).sum())).item()


def score_window(T, D, U, K, Ms, iters=600, lr=0.03, syn_batch=8, syn_eval=16, gen=None, inits_top=2,
                 zgrid=(0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0), log_every=0, T_eval=None, q_variants=None,
                 geom="fro"):
    """Candidates and oracles for one module side over one refresh window (Ms (L, r, d): every momentum of the window,
    all stepped with the window-start metric D, U, K; T the reference metric, damped as D).

    Candidates (error = mean 1 - cos to the dense step over Ms): diag; polon; polon_z / polon_zj (polon + its own
    scalar / per-coordinate leftover level, own_fillers); polon_zgrid (best scalar z on zgrid, uses the truth); eigkl,
    eigtop (exact eigenpairs of D^-1/2 T D^-1/2, KL / largest-lam selected) and eigtop_zgrid.
    Oracles over all diagonal + rank-k metrics (free diagonal), each started from the inits_top best candidates:
      oracle_hind  fitted to Ms themselves (in-sample): the best metric held fixed over this window, knowing its momenta
      oracle_q     fitted by stochastic descent on fresh synthetic momenta G T^1/2 each step (uses T only), tracked on a
                   fixed synthetic set of syn_eval draws, then scored on Ms
    h_<cand>_<oracle> = (cand - oracle) / (diag - oracle): the fraction of the reachable gain the candidate misses.
    T_eval (cross-fit): if given, every error is measured against dense steps with T_eval while everything fitted or
    selected (oracles, eigenpairs, z grid) uses T only; 'dense' = the dense step with T itself scored against T_eval
    (the floor any metric estimated like T can reach). With T and T_eval from disjoint draws, an oracle cannot gain by
    fitting T's sampling noise.
    geom: "fro" (Frobenius cosine) or "T" (cosine in <X, Y> = tr(X T Yᵀ): T weights the fit, T_eval (or T) the scoring;
    both oracles then optimize the T-weighted error).
    q_variants: extra Q-only oracle fits {name: dict(free_diag=, freeze_U=, freeze_K=)} reported as oracle_q_<name>."""
    k = U.shape[1]
    ds = D.sqrt()
    Tis, Th = sym_pow(T, -0.5), sym_pow(T, 0.5)
    refs = dense_step(Ms, Tis)                                       # fit target
    refs_ev = refs if T_eval is None else dense_step(Ms, sym_pow(T_eval, -0.5))
    one = torch.ones(k, dtype=D.dtype, device=D.device)
    if geom not in ("fro", "T"):
        raise ValueError(f"geom must be fro / T, got {geom!r}")
    W = T if geom == "T" else None
    Wev = (T if T_eval is None else T_eval) if geom == "T" else None
    err = lambda ds_, U_, K_: cos_err(lowrank_step(Ms, ds_, U_, K_), refs_ev, Wev).mean().item()
    err_fit = lambda ds_, U_, K_: cos_err(lowrank_step(Ms, ds_, U_, K_), refs, W).mean().item()
    forms, zbest, not_pd, z, zj = candidate_forms(T, D, U, K, Ms, refs, zgrid, W)
    out = dict(d=D.numel(), k=k, L=Ms.shape[0], z_own=z.item(), zj_q=[zj.quantile(q).item() for q in (0.05, .5, .95)])
    out.update({f"{b}_zgrid_z": v for b, v in zbest.items()})
    out["not_pd"] = not_pd
    for n, f in forms.items():
        out[n] = err(*f)
    out["dense"] = cos_err(refs, refs_ev, Wev).mean().item()
    out["geom"] = geom
    cands = sorted((n for n in forms if n != "diag"), key=lambda n: err_fit(*forms[n]))[:inits_top]
    inits = [(n, f[1], f[2], f[0]) for n, f in ((n, forms[n]) for n in cands)]
    fh = fit_oracle(Ms, refs, ds, inits, iters, lr, free_diag=True, log_every=log_every, W=W)
    out["oracle_hind"], out["oracle_hind_init"] = err(fh["ds"], fh["U"], fh["K"]), fh["name"]
    r, d = Ms.shape[-2:]
    mk = lambda n: (lambda G: (G @ Th, msign(G) @ Tis))(
        torch.randn(n, r, d, dtype=D.dtype, device=D.device, generator=gen))
    Sev, Rev = mk(syn_eval)
    fq = fit_oracle(Sev, Rev, ds, inits, iters, lr, free_diag=True, log_every=log_every,
                    batch_fn=lambda: mk(syn_batch), W=W)
    out["oracle_q"], out["oracle_q_syn"], out["oracle_q_init"] = err(fq["ds"], fq["U"], fq["K"]), fq["train"], fq["name"]
    for vn, kw in (q_variants or {}).items():
        fv = fit_oracle(Sev, Rev, ds, inits, iters, lr, log_every=log_every, batch_fn=lambda: mk(syn_batch), W=W, **kw)
        out[f"oracle_q_{vn}"] = err(fv["ds"], fv["U"], fv["K"])
    for n in forms:
        if n == "diag":
            continue
        for o in ("oracle_hind", "oracle_q"):
            den = out["diag"] - out[o]
            out[f"h_{n}_{o}"] = (out[n] - out[o]) / den if den > 0 else float("nan")
    return out

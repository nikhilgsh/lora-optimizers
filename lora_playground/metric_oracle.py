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


def cos_err(A, B):
    """1 - cos per leading index, for A, B (..., r, d)."""
    num = (A * B).sum((-2, -1))
    return 1 - num / (A.norm(dim=(-2, -1)) * B.norm(dim=(-2, -1)))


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


def fit_oracle(Mtr, refs_tr, ds, inits, iters=300, lr=0.03, free_diag=False, log_every=0):
    """Minimize mean cos_err(lowrank_step(M, ds', U, K), ref) over (U, log K) [and log of a diagonal rescale of D].

    Mtr, refs_tr (L, r, d); inits: list of (name, U0, K0). Adam; U = qr(Z).Q (columns sign-fixed to Z's), Z's step
    scaled by 1/sqrt(d) so the relative change per step matches log K's. Returns dict(name, U, K, ds, train, curve)
    of the best iterate (by train error) over all inits; 'per_init' gives each init's best train error."""
    d = ds.numel()
    best, per_init = None, {}
    for name, U0, K0 in inits:
        Z = U0.clone().requires_grad_(True)
        lk = K0.log().clone().requires_grad_(True)
        ld = torch.zeros_like(ds).requires_grad_(True)
        groups = [dict(params=[Z], lr=lr / d ** 0.5), dict(params=[lk], lr=lr)]
        if free_diag:
            groups.append(dict(params=[ld], lr=lr))
        opt = torch.optim.Adam(groups)
        cur, curve = None, []
        for it in range(iters + 1):
            Qz, Rz = torch.linalg.qr(Z)
            dg = torch.diagonal(Rz)
            U = Qz * torch.where(dg != 0, torch.sign(dg), torch.ones_like(dg))
            dsi = ds * ld.exp() if free_diag else ds
            loss = cos_err(lowrank_step(Mtr, dsi, U, lk.exp()), refs_tr).mean()
            v = loss.item()
            curve.append(v)
            if cur is None or v < cur["train"]:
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

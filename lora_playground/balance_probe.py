"""Balance probe for one LoRA pair and one optimizer step (preconditioned-Muon balance theory).

Theory being instrumented. A LoRA pair A (r x d_in), B (d_out x r), merged weight W = s B A. A preconditioned-Muon step is

    dA = -eta_A L_A Phi(L_A M_A R_A) R_A,        dB = -eta_B L_B Phi(L_B M_B R_B) R_B,

with Phi the polar map, L_A (r x r) and R_B (r x r) the r-side conditioners, R_A (d_in x d_in) and L_B (d_out x d_out)
the d-side conditioners. The balance matrix is

    Delta_1 = (A A^T)^{1/2} - (B^T B)^{1/2}   (r x r),     tr Delta_1 = ||A||_* - ||B||_*.

In the idealized aligned case (A = O S_A V^T, B = U S_B O^T, gradient U g V^T, conditioners diagonal in these bases)
Phi(L M R) = -O V^T and the per-direction factor singular values move at

    sigma_dot_{A,i} = eta_A l_{A,i} rho_{A,i},     sigma_dot_{B,i} = eta_B l_{B,i} rho_{B,i},

with l_{A,i} = o_i^T L_A o_i, rho_{A,i} = v_i^T R_A v_i, l_{B,i} = u_i^T L_B u_i, rho_{B,i} = o_i^T R_B o_i, so Delta_1
is conserved iff the per-direction gains match.

`pair_probe(A, B, dA, dB, ...)` measures, for the realized step (dA, dB) of one optimizer step from (A, B):
  (a) balance       rel_delta1 = ||Delta_1||_F / (||A||_F + ||B||_F)   [||(AA^T)^{1/2}||_F = ||A||_F],
                    tr_delta1_rel = tr Delta_1 / (||A||_* + ||B||_*),
                    gram_imb = ||AA^T - B^TB||_F / (||AA^T||_F + ||B^TB||_F),
                    fro_imb = (||A||_F^2 - ||B||_F^2) / (||A||_F^2 + ||B||_F^2).
  (b) alignment     comm = ||[AA^T, B^TB]||_F / (||AA^T - mean||_F ||B^TB - mean||_F) (centred norms), and comm_rand,
                    the same with B^TB replaced by R B^TB R^T for Haar-random R (mean over n_rot draws);
                    ov_k = ||E_A^T E_B||_F^2 / k, E_A / E_B the top-k eigenvectors of AA^T / B^TB (random: k / r);
                    dir_cos_median = median_i cos(A v_i, B^T u_i).
  (c) aligned basis W = U Sigma V^T from QR of B and A^T plus the r x r SVD of R_B R_A^T (no d x d SVD); a common r-side
                    basis O = polar(A V + B^T U) (= the true O in the aligned case); sigma_{A,i} = (o_i^T AA^T o_i)^{1/2},
                    sigma_{B,i} = (o_i^T B^TB o_i)^{1/2}.
  (d) gains         g_{A,i} = o_i^T dA v_i, g_{B,i} = u_i^T dB o_i (measured);
                    pred_{A,i} = ||dA||_F l_{A,i} rho_{A,i} / ||D_A||_F with D_A = L_A Phi(Z_A) R_A the conditioned
                    direction (Z_A the pre-polar matrix), so the scalar eta_A of the theory is the realized
                    ||dA||_F / ||D_A||_F; likewise B. offdiag mass of each conditioner in the aligned basis
                    ||offdiag(X^T C X)||_F / ||X^T C X||_F (X = O for r-side, V / U for d-side), and d-side leak
                    ||(I - V V^T) R V||_F / ||R V||_F. recon_cos = cos(-dA, D_A) checks the conditioners and Z
                    reproduce the applied direction. polar_align_i = -(O^T Phi(Z_A) V)_ii (1 in the ideal case).
                    Fits over directions: corr / OLS slope through the origin of g vs pred (A, B, and A - B).
  (e) step          eta_A = ||dA||_F, eta_B = ||dB||_F, branch norms ||s B dA||_F, ||s dB A||_F, merged ||U||_F
                    (U = s(B dA + dB A)) and ||U||_F / lr.
  (f) rotation      for the r-side conditioner X acting on M' (the pre-polar matrix before X, M' = M_A R_A for A,
                    L_B M_B for B): P = (M' M'^T)^{1/2} (A) or (M'^T M')^{1/2} (B), rel_comm = ||XP - PX||_F /
                    ||XP||_F, cos = tr(polar(XP)) / r (A) or tr(polar(PX)) / r (B)
                    (docs/notes/lora_effective_schedule.md section 7 lemma).
  Drift: d(tr Delta_1) to first order = <polar(A), dA> - <polar(B), dB> (exact, no alignment assumed; drift_fo),
                    sum_i (g_{A,i} - g_{B,i}) (drift_aligned), sum_i (pred_{A,i} - pred_{B,i}) (drift_pred).
  Mismatch decomposition over directions: m_i = ln pred_{A,i} - ln pred_{B,i}
                    = ln(eta_A ||D_B|| / (eta_B ||D_A||)) [scalar] + (ln l_{A,i} - ln rho_{B,i}) [r side]
                      + (ln rho_{A,i} - ln l_{B,i}) [d side]; mean and sd of each part, and its share
                    cov(part, m) / var(m) of the spread of m.

Conditioner specs (`FactorCond`): each side is None (identity), a 1-D tensor (diagonal in the factor's own
coordinates), a 2-D tensor (matrix), or a callable. A callable `left` maps X (n x k) -> L X; a callable `right` maps
X (k x n) -> X R. `left_out` / `right_out` (optional) are the maps applied after the polar when they differ from the
inner ones (low-rank d side: inner x -> N(x q), outer x -> N(x) q); default = the inner map (symmetric
conditioners). `inner` is the pre-polar matrix Z = L M R; `pre_r` is the r-side's input (M R for A, L M for B).

Everything is computed in float64 on the input device from r x r objects or r x d products; the only
factorizations are QR of the factors and eigh / SVD of r x r matrices.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Union

import torch

Cond = Union[None, torch.Tensor, Callable]
_F64 = torch.float64


@dataclass
class FactorCond:
    left: Cond = None
    right: Cond = None
    left_out: Cond = None
    right_out: Cond = None
    inner: Optional[torch.Tensor] = None
    pre_r: Optional[torch.Tensor] = None


# ── small linear algebra (float64) ──────────────────────────────────────────────

def _sym(M):
    return 0.5 * (M + M.transpose(-2, -1))


def psd_sqrt(G, inv=False, rel_floor=1e-12):
    """(G)^{1/2} or the pseudo-inverse (G)^{-1/2} of a PSD r x r matrix via eigh; eigenvalues below rel_floor * max
    are treated as zero."""
    w, Q = torch.linalg.eigh(_sym(G))
    w = w.clamp_min(0)
    cut = rel_floor * w.max().clamp_min(1e-300)
    if inv:
        s = torch.where(w > cut, w.rsqrt(), torch.zeros_like(w))
    else:
        s = w.sqrt()
    return (Q * s) @ Q.T


def polar(Z):
    """Phi(Z) = Z (Z^T Z)^{-1/2} for Z with min(shape) small; formed from the min-side Gram."""
    if Z.shape[0] <= Z.shape[1]:
        return psd_sqrt(Z @ Z.T, inv=True) @ Z
    return Z @ psd_sqrt(Z.T @ Z, inv=True)


def _cos(a, b):
    na, nb = a.norm(), b.norm()
    if float(na) == 0 or float(nb) == 0:
        return float("nan")
    return float((a * b).sum() / (na * nb))


def _left_op(c):
    if c is None:
        return lambda X: X
    if callable(c) and not isinstance(c, torch.Tensor):
        return lambda X: c(X).to(_F64)
    c = c.to(_F64)
    if c.dim() == 1:
        return lambda X: c[:, None] * X
    return lambda X: c @ X


def _right_op(c):
    if c is None:
        return lambda X: X
    if callable(c) and not isinstance(c, torch.Tensor):
        return lambda X: c(X).to(_F64)
    c = c.to(_F64)
    if c.dim() == 1:
        return lambda X: X * c[None, :]
    return lambda X: X @ c


def _offdiag_frac(M):
    n = M.norm()
    if float(n) == 0:
        return float("nan")
    return float((M - torch.diag_embed(M.diagonal())).norm() / n)


def _fit(y, x):
    """Pearson correlation and OLS slope through the origin of y on x (over directions)."""
    ok = torch.isfinite(x) & torch.isfinite(y)
    x, y = x[ok], y[ok]
    if x.numel() < 2:
        return float("nan"), float("nan")
    xc, yc = x - x.mean(), y - y.mean()
    den = float(xc.norm() * yc.norm())
    corr = float((xc * yc).sum()) / den if den > 0 else float("nan")
    sx = float((x * x).sum())
    slope = float((x * y).sum()) / sx if sx > 0 else float("nan")
    return corr, slope


def haar_orthogonal(r, n, gen, device):
    """n Haar-random r x r orthogonal matrices (QR of Gaussians with sign fix)."""
    G = torch.randn(n, r, r, generator=gen, dtype=_F64).to(device)
    Q, R = torch.linalg.qr(G)
    return Q * torch.sign(torch.diagonal(R, dim1=-2, dim2=-1)).unsqueeze(-2)


# ── aligned basis ───────────────────────────────────────────────────────────────

def aligned_basis(A, B):
    """W = B A = U Sigma V^T (unscaled) from QR(B), QR(A^T) and the r x r SVD of R_B R_A^T.
    Returns dict(U (d_out x r), S (r), V (d_in x r), O (r x r), AAt, BtB) in float64."""
    A, B = A.to(_F64), B.to(_F64)
    Qb, Rb = torch.linalg.qr(B)                   # B = Qb Rb
    Qa, Ra = torch.linalg.qr(A.T)                 # A^T = Qa Ra, A = Ra^T Qa^T
    K = Rb @ Ra.T                                 # r x r core: B A = Qb K Qa^T
    Wk, S, Zh = torch.linalg.svd(K)
    U, V = Qb @ Wk, Qa @ Zh.T
    AV, BtU = Ra.T @ Zh.T, Rb.T @ Wk              # A V, B^T U (r x r)
    O = polar(AV + BtU)
    return dict(U=U, S=S, V=V, O=O, AV=AV, BtU=BtU, AAt=Ra.T @ Ra, BtB=Rb.T @ Rb)


# ── the probe ───────────────────────────────────────────────────────────────────

def pair_probe(A, B, dA, dB, *, scale=1.0, lr=None, cond_A: Optional[FactorCond] = None,
               cond_B: Optional[FactorCond] = None, n_rot=4, seed=0, ks=None, per_direction=False):
    """Balance / alignment / gain probe of one pair and one step (see module docstring). A, B are the factors before
    the step, dA, dB the realized changes. Returns a flat dict of floats (plus `dir` lists if per_direction)."""
    dev = A.device
    A, B, dA, dB = (x.detach().to(_F64) for x in (A, B, dA, dB))
    r = A.shape[0]
    out = {}
    ab = aligned_basis(A, B)
    U, S, V, O, AAt, BtB = ab["U"], ab["S"], ab["V"], ab["O"], ab["AAt"], ab["BtB"]

    # (a) balance
    sqA, sqB = psd_sqrt(AAt), psd_sqrt(BtB)
    D1 = sqA - sqB
    fA, fB = float(A.norm()), float(B.norm())
    nucA, nucB = float(torch.trace(sqA)), float(torch.trace(sqB))
    out.update(fro_A=fA, fro_B=fB, nuc_A=nucA, nuc_B=nucB, tr_delta1=nucA - nucB,
               delta1_fro=float(D1.norm()),
               rel_delta1=float(D1.norm()) / max(fA + fB, 1e-300),
               tr_delta1_rel=(nucA - nucB) / max(nucA + nucB, 1e-300),
               gram_imb=float((AAt - BtB).norm()) / max(float(AAt.norm() + BtB.norm()), 1e-300),
               fro_imb=(fA ** 2 - fB ** 2) / max(fA ** 2 + fB ** 2, 1e-300),
               merged_fro=scale * float(S.norm()))

    # (b) alignment
    I = torch.eye(r, dtype=_F64, device=dev)
    G1c = AAt - torch.trace(AAt) / r * I
    G2c = BtB - torch.trace(BtB) / r * I
    den = float(G1c.norm() * G2c.norm())
    comm = float((AAt @ BtB - BtB @ AAt).norm()) / den if den > 0 else float("nan")
    gen = torch.Generator().manual_seed(seed)
    Rr = haar_orthogonal(r, n_rot, gen, dev)
    G2r = Rr @ BtB @ Rr.transpose(-2, -1)
    cr = (AAt @ G2r - G2r @ AAt).flatten(1).norm(dim=1)
    out.update(comm=comm, comm_rand=float(cr.mean()) / den if den > 0 else float("nan"))
    out["comm_ratio"] = out["comm"] / out["comm_rand"] if out["comm_rand"] and out["comm_rand"] == out["comm_rand"] \
        else float("nan")
    _, EA = torch.linalg.eigh(_sym(AAt))
    _, EB = torch.linalg.eigh(_sym(BtB))
    for k in (ks or sorted({max(1, r // 8), max(1, r // 4)})):
        out[f"ov_{k}"] = float((EA[:, -k:].T @ EB[:, -k:]).norm() ** 2) / k
        out[f"ov_{k}_rand"] = k / r
    nAV, nBU = ab["AV"].norm(dim=0), ab["BtU"].norm(dim=0)
    dcos = (ab["AV"] * ab["BtU"]).sum(0) / (nAV * nBU).clamp_min(1e-300)
    out["dir_cos_median"] = float(dcos.median())

    # (c) per-direction factor singular values in the common basis
    sA = ((O * (AAt @ O)).sum(0)).clamp_min(0).sqrt()
    sB = ((O * (BtB @ O)).sum(0)).clamp_min(0).sqrt()
    delta_i = sA - sB

    # (d) measured gains
    gA = ((O.T @ dA @ V).diagonal())
    gB = ((U.T @ dB @ O).diagonal())
    etaA, etaB = float(dA.norm()), float(dB.norm())

    # (e) step
    BdA, dBA = B @ dA, dB @ A
    out.update(eta_A=etaA, eta_B=etaB, branch_A=scale * float(BdA.norm()), branch_B=scale * float(dBA.norm()),
               merged_step=scale * float((BdA + dBA).norm()))
    if lr is not None:
        out["merged_over_lr"] = out["merged_step"] / lr if lr > 0 else float("nan")
    # first-order change of tr Delta_1: <polar(A), dA> - <polar(B), dB>
    pA = psd_sqrt(AAt, inv=True) @ A
    pB = B @ psd_sqrt(BtB, inv=True)
    out["drift_fo"] = float((pA * dA).sum() - (pB * dB).sum())
    out["drift_aligned"] = float((gA - gB).sum())

    # predicted gains from the conditioners
    pred = {}
    for side, cond, eta in (("A", cond_A, etaA), ("B", cond_B, etaB)):
        c = cond or FactorCond()
        if side == "A":
            Lop, Rop = _left_op(c.left), _right_op(c.right)      # L_A: r side, R_A: d_in side
            l = (O * Lop(O)).sum(0)                               # o_i^T L o_i
            Yd = Rop(V.T)                                         # V^T R  (r x d_in)
            rho = (Yd * V.T).sum(1)
            Mr, Md = O.T @ Lop(O), Yd @ V
            leak = float((Yd - (Yd @ V) @ V.T).norm() / Yd.norm().clamp_min(1e-300))
            r_side, d_side = l, rho
        else:
            Lop, Rop = _left_op(c.left), _right_op(c.right)      # L_B: d_out side, R_B: r side
            Yd = Lop(U)                                           # L U (d_out x r)
            l = (U * Yd).sum(0)                                   # u_i^T L u_i
            Ro = Rop(O.T)                                         # O^T R (r x r)
            rho = (Ro * O.T).sum(1)                               # o_i^T R o_i
            Mr, Md = Ro @ O, U.T @ Yd
            leak = float((Yd - U @ (U.T @ Yd)).norm() / Yd.norm().clamp_min(1e-300))
            r_side, d_side = rho, l
        out[f"offdiag_r_{side}"] = _offdiag_frac(Mr)
        out[f"offdiag_d_{side}"] = _offdiag_frac(Md)
        out[f"leak_d_{side}"] = leak
        out[f"spread_r_{side}"] = float(r_side.clamp_min(1e-300).log().std()) if r > 1 else 0.0
        out[f"spread_d_{side}"] = float(d_side.clamp_min(1e-300).log().std()) if r > 1 else 0.0
        X = dA if side == "A" else dB
        if c.inner is not None:
            Z = c.inner.detach().to(_F64)
            Ph = polar(Z)
            Lo = _left_op(c.left_out if c.left_out is not None else c.left)
            Ro_ = _right_op(c.right_out if c.right_out is not None else c.right)
            D = Lo(Ro_(Ph))
            out[f"recon_cos_{side}"] = _cos(-X, D)
            nD = float(D.norm())
            align = -((O.T @ Ph @ V).diagonal() if side == "A" else (U.T @ Ph @ O).diagonal())
        elif cond is None or (c.left is None and c.right is None):
            # identity conditioners (plain Muon): D = Phi(M) has ||D||_F = sqrt(rank), direction = -dA / ||dA||
            nD = math.sqrt(r)
            align = (gA if side == "A" else gB) / max(eta, 1e-300) * nD     # Phi = -dX sqrt(r) / ||dX||
            out[f"recon_cos_{side}"] = float("nan")
        else:
            raise ValueError(f"cond_{side}: conditioners given without the pre-polar matrix `inner`")
        p = eta * l * rho / max(nD, 1e-300)
        pred[side] = dict(p=p, l=l, rho=rho, nD=nD, align=align)
        out[f"polar_align_{side}_median"] = float(align.median())
        # (f) rotation by the r-side conditioner
        X_r = c.left if side == "A" else c.right
        if X_r is not None and c.inner is not None:
            Xm = (_left_op(X_r)(I) if side == "A" else _right_op(X_r)(I))
            if c.pre_r is not None:
                Mp = c.pre_r.detach().to(_F64)
            else:                                                 # undo the r-side map from Z
                Mp = torch.linalg.solve(Xm, Z) if side == "A" else torch.linalg.solve(Xm.T, Z.T).T
            if side == "A":
                P = psd_sqrt(Mp @ Mp.T)
                XP, PX = Xm @ P, P @ Xm
                rot = torch.trace(polar(XP)) / r
                out[f"rot_comm_{side}"] = float((XP - PX).norm() / XP.norm().clamp_min(1e-300))
            else:
                P = psd_sqrt(Mp.T @ Mp)
                PX, XP = P @ Xm, Xm @ P
                rot = torch.trace(polar(PX)) / r
                out[f"rot_comm_{side}"] = float((PX - XP).norm() / PX.norm().clamp_min(1e-300))
            out[f"rot_cos_{side}"] = float(rot)
    pa, pb = pred["A"]["p"], pred["B"]["p"]
    out["drift_pred"] = float((pa - pb).sum())
    for nm, (y, x) in dict(A=(gA, pa), B=(gB, pb), diff=(gA - gB, pa - pb)).items():
        c_, s_ = _fit(y, x)
        out[f"gain_corr_{nm}"], out[f"gain_slope_{nm}"] = c_, s_
    # mismatch decomposition: m_i = ln pa_i - ln pb_i = scalar + r part + d part
    ln = lambda x: x.clamp_min(1e-300).log()
    scal = math.log(max(etaA, 1e-300) * pred["B"]["nD"] / (max(etaB, 1e-300) * pred["A"]["nD"]))
    rpart = ln(pred["A"]["l"]) - ln(pred["B"]["rho"])
    dpart = ln(pred["A"]["rho"]) - ln(pred["B"]["l"])
    m = scal + rpart + dpart
    vm = float(m.var()) if r > 1 else 0.0
    out.update(mis_scalar=scal, mis_r_mean=float(rpart.mean()), mis_d_mean=float(dpart.mean()),
               mis_mean=float(m.mean()), mis_sd=math.sqrt(vm),
               mis_r_sd=float(rpart.std()) if r > 1 else 0.0, mis_d_sd=float(dpart.std()) if r > 1 else 0.0,
               mis_r_share=float(((rpart - rpart.mean()) * (m - m.mean())).mean() * r / (r - 1)) / vm if vm > 0
               else float("nan"),
               mis_d_share=float(((dpart - dpart.mean()) * (m - m.mean())).mean() * r / (r - 1)) / vm if vm > 0
               else float("nan"))
    # per-side log spreads of the four conditioner factors
    out.update(sd_lnl_A=float(ln(pred["A"]["l"]).std()), sd_lnrho_A=float(ln(pred["A"]["rho"]).std()),
               sd_lnl_B=float(ln(pred["B"]["l"]).std()), sd_lnrho_B=float(ln(pred["B"]["rho"]).std()))
    # does the measured per-direction delta drift follow the predicted gain mismatch?
    c_, _ = _fit(delta_i, pa - pb)
    out["delta_vs_predmis_corr"] = c_
    if per_direction:
        tl = lambda x: [float(v) for v in x]
        out["dir"] = dict(S=tl(S * scale), sigma_A=tl(sA), sigma_B=tl(sB), delta=tl(delta_i), g_A=tl(gA),
                          g_B=tl(gB), pred_A=tl(pa), pred_B=tl(pb), l_A=tl(pred["A"]["l"]),
                          rho_A=tl(pred["A"]["rho"]), l_B=tl(pred["B"]["l"]), rho_B=tl(pred["B"]["rho"]),
                          align_A=tl(pred["A"]["align"]), align_B=tl(pred["B"]["align"]))
    return out


# ── conditioners from the optimizers' state ─────────────────────────────────────

def dimuon_conds(old_A, old_B, m_new_A, m_new_B, damping, power=0.25):
    """DiMuon's per-factor diagonal conditioners (third_party/dimuon.py _conditioner, ce_momentum.DimuonPow._cond):
    from the OLD momentum (before the step), (energy / peak + damping)^-power with energy the row (dim -1) / column
    (dim -2) sums of squares; identity when the old momentum is zero. A: left = r side, right = d_in side; B: left =
    d_out side, right = r side. Inner = left * m_new * right."""
    def cond(m, dim):
        m = m.to(_F64)
        e = (m * m).sum(dim=dim)
        peak = e.max()
        if float(peak) <= 0:
            return torch.ones_like(e)
        return (e / peak + damping) ** (-power)
    out = []
    for old, mn in ((old_A, m_new_A), (old_B, m_new_B)):
        left, right = cond(old, -1), cond(old, -2)
        mn = mn.to(_F64)
        out.append((left, right, left[:, None] * mn * right[None, :], mn))
    (lA, rA, zA, mA), (lB, rB, zB, mB) = out
    return (FactorCond(left=lA, right=rA, inner=zA, pre_r=mA * rA[None, :]),
            FactorCond(left=lB, right=rB, inner=zB, pre_r=lB[:, None] * mB))


def cw_conds(cap):
    """CurvatureWhitenLoRA conditioners from one pair's capture entry (optim.CurvatureWhitenLoRA._balance_capture,
    filled by _cw_apply_grouped when the capture dict is set): L_A = r x r whitener on A's left (the `_whA` map),
    R_B = r x r whitener on B's right (`_whB`), d side = the diagonal Q^-1/2 (A's right) / P^-1/2 (B's left), plus
    for the low-rank (Nystrom) d side the operator N = I + Uk (K^-1/2 - I) Uk^T applied inside as x -> N(x q)
    (A) / N(p x) (B) and outside as x -> N(x) q / p N(x)."""
    if cap.get("unsupported"):
        return None, None
    LA, RB = cap["L_A"].to(_F64), cap["R_B"].to(_F64)
    q, p = cap["q"].to(_F64), cap["p"].to(_F64)
    if cap.get("lowrank") is None:
        return (FactorCond(left=LA, right=q, inner=cap["zA"]), FactorCond(left=p, right=RB, inner=cap["zB"]))
    UA, kA, UB, kB = (x.to(_F64) for x in cap["lowrank"])
    NA = lambda X: X + ((X @ UA) * kA[None, :]) @ UA.T          # right-multiply rows of X (k x d_in)
    NB = lambda X: X + UB @ (kB[:, None] * (UB.T @ X))          # left-multiply columns of X (d_out x k)
    return (FactorCond(left=LA, right=lambda X: NA(X * q[None, :]), right_out=lambda X: NA(X) * q[None, :],
                       inner=cap["zA"]),
            FactorCond(left=lambda X: NB(p[:, None] * X), left_out=lambda X: p[:, None] * NB(X), right=RB,
                       inner=cap["zB"]))


# ── summaries over pairs ────────────────────────────────────────────────────────

SUMMARY_KEYS = ("rel_delta1", "tr_delta1_rel", "gram_imb", "fro_imb", "comm", "comm_rand", "comm_ratio",
                "dir_cos_median", "eta_A", "eta_B", "branch_A", "branch_B", "merged_step", "merged_over_lr",
                "drift_fo", "drift_aligned", "drift_pred", "gain_corr_A", "gain_corr_B", "gain_corr_diff",
                "gain_slope_A", "gain_slope_B", "gain_slope_diff", "offdiag_r_A", "offdiag_d_A", "offdiag_r_B",
                "offdiag_d_B", "leak_d_A", "leak_d_B", "recon_cos_A", "recon_cos_B", "polar_align_A_median",
                "polar_align_B_median", "rot_comm_A", "rot_cos_A", "rot_comm_B", "rot_cos_B", "mis_mean", "mis_sd",
                "mis_scalar", "mis_r_mean", "mis_d_mean", "mis_r_sd", "mis_d_sd", "mis_r_share", "mis_d_share",
                "sd_lnl_A", "sd_lnrho_A", "sd_lnl_B", "sd_lnrho_B")


def quantiles(vals, qs=(0.1, 0.5, 0.9)):
    v = sorted(x for x in vals if x == x and x not in (float("inf"), float("-inf")))
    if not v:
        return [None] * len(qs)
    out = []
    for q in qs:
        pos = q * (len(v) - 1)
        lo = int(math.floor(pos))
        hi = min(lo + 1, len(v) - 1)
        out.append(v[lo] + (pos - lo) * (v[hi] - v[lo]))
    return out


def summarize(records, names=None, keys=SUMMARY_KEYS, qs=(0.1, 0.5, 0.9), module_types=None, named=None):
    """Quantiles over pairs of each key, overall and per module type (the last dotted component of the pair name
    that matches one of `module_types`), plus the full records of the `named` pairs."""
    out = {"n_pairs": len(records), "quantiles": list(qs)}
    out["all"] = {k: quantiles([r.get(k, float("nan")) for r in records], qs) for k in keys
                  if any(k in r for r in records)}
    if names is not None and module_types:
        by = {}
        for r, n in zip(records, names):
            t = next((m for m in module_types if m in n), None)
            if t is not None:
                by.setdefault(t, []).append(r)
        out["by_type"] = {t: {k: quantiles([r.get(k, float("nan")) for r in rs], (0.5,))[0] for k in keys
                              if any(k in r for r in rs)} for t, rs in by.items()}
    if names is not None and named:
        out["named"] = {n: {k: r.get(k) for k in keys if k in r} for r, n in zip(records, names) if n in named}
    return out


# ── trainer driver ──────────────────────────────────────────────────────────────

MODULE_TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
# keys that need the optimizer's conditioners; dropped when they are not available (pair_probe would otherwise read
# missing conditioners as the identity)
_COND_KEYS = ("pred", "mis_", "gain_", "offdiag_", "recon_cos", "polar_align", "rot_", "spread_", "sd_ln", "leak_",
              "delta_vs_predmis", "drift_pred")


class TrainerBalanceProbe:
    """Per-pair balance probe around one optimizer step of lora_playground/train.py (--balance_diagnostics_every).

    pre(optimizer) runs right before optimizer.step() (after clipping): snapshots each pair's factors and, by
    optimizer family,
      * vendored Dimuon (dimuon-lora) and DimuonSplit (dimuon-split-lora): the old momentum and the step's gradient
        of each factor; the conditioners are recomputed exactly as the step forms them (dimuon_conds; power 1/4,
        the optimizer's damping, beta1 from param_groups (Dimuon) or the attribute (DimuonSplit));
      * CurvatureWhitenLoRA family (kl-diag-polar-lora, kl-lowrank-polar-lora, ...): arms the class's
        `_balance_capture` (eager step only; a compiled step is probed without conditioners);
      * anything else: realized-step quantities only.
    post(optimizer, lr) returns the `balance` event payload: quantiles over pairs, medians per module type, and the
    full scalar records of a few named pairs. Nothing here writes optimizer state or parameters."""

    def __init__(self, bare_model, scale, named=None, module_types=MODULE_TYPES, qs=(0.1, 0.5, 0.9)):
        from .utils import collect_lora_pairs_named
        trip = collect_lora_pairs_named(bare_model)
        self.pairs = [(A, B) for A, B, _ in trip]
        self.names = [n for _, _, n in trip]
        self.scale = float(scale)
        if named is None and self.names:
            named = sorted({self.names[0], self.names[len(self.names) // 2], self.names[-1]})
        self.named, self.module_types, self.qs = named, module_types, qs
        self._pre = None

    def _family(self, optimizer):
        from .third_party.dimuon import Dimuon
        from .dimuon_split import DimuonSplit
        from .optim import CurvatureWhitenLoRA
        if isinstance(optimizer, (Dimuon, DimuonSplit)):
            return "dimuon"
        if isinstance(optimizer, CurvatureWhitenLoRA):
            return "cw_compiled" if optimizer._step_compiled is not None else "cw"
        return "none"

    @torch.no_grad()
    def pre(self, optimizer):
        fam = self._family(optimizer)
        snap = {"family": fam, "AB": [(A.detach().clone(), B.detach().clone()) for A, B in self.pairs]}
        if fam == "dimuon":
            from .dimuon_split import DimuonSplit
            if isinstance(optimizer, DimuonSplit):
                beta1, sdt = optimizer.beta1, torch.float32
            else:
                beta1, sdt = optimizer.param_groups[0]["beta1"], optimizer.state_dtype
                assert getattr(optimizer, "grad_clip_norm", 0.0) == 0.0, "balance probe: Dimuon grad clipping"
            mom = []
            for A, B in self.pairs:
                ent = []
                for p in (A, B):
                    st = optimizer.state[p]
                    old = st["momentum"].to(sdt).clone() if "momentum" in st else torch.zeros_like(p, dtype=sdt)
                    g = torch.zeros_like(p, dtype=sdt) if p.grad is None else p.grad.to(sdt).clone()
                    ent.append((old, beta1 * old + (1.0 - beta1) * g))
                mom.append(ent)
            snap.update(mom=mom, damping=optimizer.damping)
        elif fam == "cw":
            optimizer._balance_capture = {}
            ids = {(id(A), id(B)): i for i, (A, B) in enumerate(optimizer.pairs)}
            snap["cw_index"] = [ids.get((id(A), id(B))) for A, B in self.pairs]
        self._pre = snap

    @torch.no_grad()
    def post(self, optimizer, lr=None):
        snap, self._pre = self._pre, None
        assert snap is not None, "post() without pre()"
        fam = snap["family"]
        cap = getattr(optimizer, "_balance_capture", None) if fam == "cw" else None
        if fam == "cw":
            optimizer._balance_capture = None
        recs, n_cond = [], 0
        for k, ((A, B), (A0, B0)) in enumerate(zip(self.pairs, snap["AB"])):
            cA = cB = None
            if fam == "dimuon":
                (oA, mA), (oB, mB) = snap["mom"][k]
                cA, cB = dimuon_conds(oA, oB, mA, mB, snap["damping"])
            elif fam == "cw":
                i = snap["cw_index"][k]
                ent = None if (cap is None or i is None) else cap.get(i)
                if ent is not None and "L_A" in ent:
                    cA, cB = cw_conds(ent)
            rec = pair_probe(A0, B0, A.detach() - A0, B.detach() - B0, scale=self.scale, lr=lr, cond_A=cA,
                             cond_B=cB, seed=k)
            if cA is None:
                rec = {key: v for key, v in rec.items() if not key.startswith(_COND_KEYS)}
            else:
                n_cond += 1
            recs.append(rec)
        out = summarize(recs, self.names, qs=self.qs, module_types=self.module_types, named=self.named)
        out.update(family=fam, n_pairs_with_conditioners=n_cond, lr=lr)
        return out

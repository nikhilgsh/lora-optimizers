"""What is the structure of the cross-LAYER co-variation of factor gradients that the Kronecker cross block misses?

Context (scripts/diag/cross_layer_fit.py, results/cross_layer_fit): adjacent-layer factor gradients co-vary by unbiased
linear CKA of per-microbatch vec(g) (o_B 0.35-0.62, down_B 0.34-0.51), but the r-contracted (Σ⊗I_r) cross block, which
pairs rank column k of layer L with column k of layer L+1, carries zero cross information.

HYPOTHESIS. Each member gradient is a token sum g = Σ_t u_t v_tᵀ (d x r) of a d-side vector u_t and a rank-side vector v_t:
    output side (o_B, down_B):  u_t = δ_t = ∂L/∂(module output) (the residual-stream gradient), v_t = z_t = A h_t;
    input side (q_A, gate_A):   u_t = x_t (the normed residual read by the module),           v_t = e_t = ∂L/∂(A x_t).
The skip connections make u_t nearly shared between layers L and L+1, while v_t lives in each LoRA pair's own rank
basis, so the coupling is real but rank-rotated: g_{L+1} ≈ g_L R for an r x r rotation R.

MEASUREMENTS (one GPU pass, hooks of cross_block_fit.gpu_pass, per layer pair (L, L+1) and module):
 1. d side, no rank. Per-token cos(u^L_t, u^{L+1}_t) (distribution; energy-weighted mean, weight ‖u^L‖‖u^{L+1}‖);
    unbiased linear CKA of the per-microbatch sums s_i = Σ_t u_t (cross_layer_fit.rv); top-k eigvec overlap
    ov_k = ‖U_kᵀ V_k‖_F²/k of the token second moments E[u^L u^Lᵀ], E[u^H u^Hᵀ] (chance k/d; ceiling = same layer, even vs
    odd microbatches); token RV = ‖Σ_LH‖_F² / (‖Σ_LL‖_F ‖Σ_HH‖_F) on token covariances.
 2. Rank alignment. C = Σ_i (g_L,i - ḡ_L)ᵀ (g_H,i - ḡ_H) (r x r) on fold F (even microbatches), R = polar(C) (orthogonal
    Procrustes, argmin_R Σ_i ‖g_L,i R - g_H,i‖), evaluated on fold E (odd), and the reverse; averaged.
    corr(R) = <R, C_E> / sqrt(Σ_E ‖g̃_L‖² Σ_E ‖g̃_H‖²) (held-out vec correlation of g_L R with g_H; corr² is comparable
    with CKA). Kronecker cross information after rotating: I, I_db, share of the stack [g_L R; g_H] exactly as
    cross_layer_fit (λ_max-normalized member blocks, + δI, I_db = 2 I(m) - mean I(m/2) on the held-out fold).
    Candidate rotations: I (identity, = cross_layer_fit at m = 384), R (cross-fit Procrustes), R_null (Procrustes fit on
    the shifted pairing i ↔ i+32), R_tok = polar(Σ_t <u^L_t, u^H_t> v^L_t v^H_tᵀ) (the token-diagonal term of C: what
    the hypothesis predicts from the d-side sharing, fit on fold F's tokens), R_fac = polar(Mᵀ) with M = A_H A_L^+
    (output side: z^H = M z^L if the modules read the same input) or M = B_Hᵀ (B_Lᵀ)^+ (input side: e^H = M e^L if the
    module outputs receive the same gradient). Overlap of two rotations: tr(R1ᵀ R2)/r (1 = equal, ~0 = unrelated).
 3. Shape. Cross-covariance of vec(g_L), vec(g_H) from the per-microbatch Grams (rotation-invariant): singular values σ_k
    of X_Lᵀ X_H on fold F (centered); in-sample fraction of Σσ² in the top 1/8/64 and participation ratio
    (Σσ²)²/Σσ⁴; cross-fitted: share of the held-out cross energy (unbiased HSIC on fold E) inside fold F's top-k
    singular subspaces, hsic_u(Y_L Y_Lᵀ, Y_H Y_Hᵀ)/hsic_u(K_L, K_H), Y = held-out projections.
Nulls: microbatch i of L with microbatch i+32 of L+1 (the next B128 draw; for token statistics u^L of microbatch i with
u^H of microbatch i-32); fold splits as above.

Usage:
  python scripts/diag/cross_layer_structure.py --ckpt <ckpt> --pairs 3,11 --n_draws 24 --data_offset 300000 \
      --gram_ref /mnt/ceph/users/nghosh/cross_layer_fit/b1_step1125.pt --out results/cross_layer_structure/b1_step1125.json
  python scripts/diag/cross_layer_structure.py --spectrum <a.pt>,<b.pt>,... --out results/cross_layer_structure/spectrum.json
  python scripts/diag/cross_layer_structure.py --summarize results/cross_layer_structure
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from cross_block_fit import gpu_pass  # noqa: E402
from cross_layer_fit import SHIFT, SIDES, case_pairs, cross_info, dampn, hsic_u, normalize, rv, short, spec_for  # noqa: E402
from dside_kl_fit import mm32, ustat_T  # noqa: E402

KS = (1, 8, 64)
NBIN = 200


# ── rank alignment (CPU-testable) ──────────────────────────────────────────────

def polar(C):
    U, _, Vh = torch.linalg.svd(C.double())
    return U @ Vh


def overlap(R1, R2):
    return (torch.trace(R1.T @ R2) / R1.shape[0]).item()


def fold_moments(Ga, Gb):
    """Ga, Gb: (m, d, r). Centered cross moment C = Σ_i (Ga_i - μa)ᵀ (Gb_i - μb) (r x r) and centered squared norms."""
    m, d, r = Ga.shape
    A, B = Ga.float().reshape(m * d, r), Gb.float().reshape(m * d, r)
    ma, mb = Ga.float().mean(0), Gb.float().mean(0)
    C = mm32(A.T, B).double() - m * mm32(ma.T, mb).double()
    na = (A.square().sum() - m * ma.square().sum()).item()
    nb = (B.square().sum() - m * mb.square().sum()).item()
    return C, na, nb


def stack_share(Ga, Gb, R, accum, delta, idx, dref=None):
    """Kronecker cross information of the stack [Ga R; Gb] on microbatches idx, debiased with halves idx[0::2], idx[1::2]
    (as cross_layer_fit.score_stack): returns dict(I, I_half, I_db, kl_diag_db, share) and the separability measures of
    the B128 truth T (before normalization) on idx: xmag = ‖T_LH‖_F/sqrt(‖T_LL‖_F‖T_HH‖_F); sep_cosL/H = Frobenius cosine
    of sym(T_LH) with T_LL / T_HH (1: the rotated cross block is the per-layer d-side moment, C ⊗ S separable with a
    shared S); sep_cos_tok = the same against dref (the token-level d-side cross moment E[u^L u^Hᵀ])."""
    d, r = Ga.shape[1], Ga.shape[2]
    Rf = R.to(Ga.device, torch.float32)

    def moments(ii):
        G = torch.cat([Ga[ii].float() @ Rf, Gb[ii].float()], 1)       # (m, 2d, r)
        X = G.permute(1, 0, 2).reshape(2 * d, -1)
        return mm32(X, X.T).double(), G.sum(0).double(), len(ii)

    def T_of(ii):
        H, S, m = moments(ii)
        return ustat_T(H, S.T, m, accum, r)

    assert len(idx) // 2 > accum, ("ustat_T is PSD only for m > accum microbatches", len(idx) // 2, accum)
    T = T_of(idx)
    TLL, THH, TLH = T[:d, :d], T[d:, d:], T[:d, d:]
    cf = lambda X, Y: (torch.sum(X * Y) / (X.norm() * Y.norm())).item()
    sep = dict(xmag=(TLH.norm() / (TLL.norm() * THH.norm()).sqrt()).item(),    # ‖T_LH‖_F / sqrt(‖T_LL‖‖T_HH‖)
               sep_cosL=cf(0.5 * (TLH + TLH.T), TLL), sep_cosH=cf(0.5 * (TLH + TLH.T), THH))
    if dref is not None:
        sep["sep_cos_tok"] = cf(0.5 * (TLH + TLH.T), 0.5 * (dref + dref.T).to(T))
    Tn, lams = normalize(T, [d, d])
    I, kd = cross_info(dampn(Tn, delta), [d, d])
    hs = [cross_info(dampn(normalize(T_of(h), [d, d], lams)[0], delta), [d, d]) for h in (idx[0::2], idx[1::2])]
    I_db = 2 * I - (hs[0][0] + hs[1][0]) / 2
    kd_db = 2 * kd - (hs[0][1] + hs[1][1]) / 2
    return dict(I=I, I_half=[h[0] for h in hs], I_db=I_db, kl_diag_db=kd_db, share=I_db / kd_db, **sep)


def factor_map(fac_L, fac_H, side):
    """M with v^H ≈ M v^L under shared d-side inputs: output side M = A_H A_L^+; input side M = B_Hᵀ (B_Lᵀ)^+."""
    if side == "B":
        AL, AH = fac_L[0].double(), fac_H[0].double()                   # (r, d_in)
        return AH @ torch.linalg.pinv(AL)
    BL, BH = fac_L[1].double(), fac_H[1].double()                       # (d_out, r)
    return BH.T @ torch.linalg.pinv(BL.T)


def procrustes_scores(Ga, Gb, accum, delta, R_tok=None, R_fac=None, shift=SHIFT, shares=True, dref=None):
    """Two-fold cross-fit Procrustes between members a (layer L) and b (layer H). Ga, Gb: (M, d, r) per-microbatch
    gradients, M even, shift even. R_tok: {fold parity: r x r} token-diagonal predictions; R_fac: r x r."""
    M = Ga.shape[0]
    assert M % 2 == 0 and shift % 2 == 0, (M, shift)
    dev = Ga.device
    if R_tok is not None:
        R_tok = {p: R.to(dev, torch.float64) for p, R in R_tok.items()}
    if R_fac is not None:
        R_fac = R_fac.to(dev, torch.float64)
    folds = [torch.arange(p, M, 2, device=dev) for p in (0, 1)]
    sh = lambda ii: (ii + shift) % M
    mom = [fold_moments(Ga[f], Gb[f]) for f in folds]
    mom0 = [fold_moments(Ga[f], Gb[sh(f)]) for f in folds]
    Rs = [polar(c[0]) for c in mom]
    Rn = [polar(c[0]) for c in mom0]
    out = {k: [] for k in ("corr_I", "corr_R", "corr_Rnull", "corr_R_on_null", "corr_insample", "corr_tok", "corr_fac",
                           "ov_R_tok", "ov_R_fac", "ov_R_Rnull", "ov_tok_null", "trfrac", "nucfrac", "trfrac_null",
                           "nucfrac_null")}
    sh_rows = {}
    for f, e in ((0, 1), (1, 0)):
        C, na, nb = mom[e]
        den = (na * nb) ** 0.5
        C0, na0, nb0 = mom0[e]
        corr = lambda R, CC=C, dd=den: (torch.sum(R * CC) / dd).item()
        r_ = C.shape[0]
        for tg, CC in (("", C), ("_null", C0)):    # what the Σ⊗I_r cross block sees (tr C) vs all of C
            out["trfrac" + tg].append((torch.trace(CC).abs() / (r_ ** 0.5 * CC.norm())).item())
            out["nucfrac" + tg].append((torch.linalg.svdvals(CC).sum() / (r_ ** 0.5 * CC.norm())).item())
        out["corr_I"].append(torch.trace(C).item() / den)
        out["corr_R"].append(corr(Rs[f]))
        out["corr_Rnull"].append(corr(Rn[f]))
        out["corr_R_on_null"].append(corr(Rs[f], C0, (na0 * nb0) ** 0.5))
        out["corr_insample"].append(torch.linalg.svdvals(C).sum().item() / den)
        out["ov_R_Rnull"].append(overlap(Rs[f], Rn[f]))
        rots = {"I": torch.eye(C.shape[0], dtype=torch.float64, device=C.device), "R": Rs[f], "Rnull": Rn[f]}
        if R_tok is not None:
            out["corr_tok"].append(corr(R_tok[f]))
            out["ov_R_tok"].append(overlap(Rs[f], R_tok[f]))
            out["ov_tok_null"].append(overlap(R_tok[f], Rn[f]))
            rots["tok"] = R_tok[f]
        if R_fac is not None:
            out["corr_fac"].append(corr(R_fac))
            out["ov_R_fac"].append(overlap(Rs[f], R_fac))
            rots["fac"] = R_fac
        if shares:
            for nm, R in rots.items():
                sh_rows.setdefault(nm, []).append(stack_share(Ga, Gb, R.to(dev), accum, delta, folds[e], dref))
    res = {k: sum(v) / len(v) for k, v in out.items() if v}
    res["ov_R_folds"] = overlap(Rs[0], Rs[1])
    res["ov_Rnull_folds"] = overlap(Rn[0], Rn[1])
    for nm, rows in sh_rows.items():
        for k in ("I", "I_db", "kl_diag_db", "share", "xmag", "sep_cosL", "sep_cosH", "sep_cos_tok"):
            if k not in rows[0]:
                continue
            res[f"{k}_{nm}"] = sum(x[k] for x in rows) / len(rows)
    return res


def _polar_svd(X):
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    return U @ Vh, S


def msign_compare(Ga, Gb, group=32, shift=SHIFT):
    """Horizontal stack [g_L | g_H] (d x 2r) of the B128 gradients (sums of `group` consecutive microbatches): cosine
    between msign([g_L | g_H]) and [msign g_L | msign g_H] (exact polar factors, SVD); sv_dev = ‖σ(stack) - σ(union of
    the blocks' σ)‖/‖σ(union)‖ (0 when g_Lᵀ g_H = 0, i.e. no rank-space cross term; then the stacked msign is the
    blockwise one); null: g_H of the next B128 draw."""
    M = Ga.shape[0]
    n = M // group
    gL = Ga[:n * group].float().reshape(n, group, *Ga.shape[1:]).sum(1)
    gH = Gb[:n * group].float().reshape(n, group, *Gb.shape[1:]).sum(1)
    out = {}
    for tg, gh in (("", gH), ("_null", torch.roll(gH, -max(shift // group, 1), 0))):
        cs, dv = [], []
        for i in range(n):
            P, S = _polar_svd(torch.cat([gL[i], gh[i]], 1))
            PL, SL = _polar_svd(gL[i])
            PH, SH = _polar_svd(gh[i])
            Q = torch.cat([PL, PH], 1)
            cs.append((torch.sum(P * Q) / (P.norm() * Q.norm())).item())
            U = torch.sort(torch.cat([SL, SH]), descending=True).values
            dv.append(((S - U).norm() / U.norm()).item())
        out["msign_cos" + tg] = sum(cs) / n
        out["sv_dev" + tg] = sum(dv) / n
    return out


def svd_align(Ga, Gb, group=32, k=8, shift=SHIFT):
    """TEON's stacking criterion (arXiv 2601.23261 Prop. 4.6) on the B128 gradients g = sum of `group` consecutive
    microbatches, each member as d x r (output side g_B: d = d_out rows; input side g_Aᵀ: d = d_in rows; r = rank).
    u = left (d side), v = right (r side) singular vectors. u1 = |<u1^L, u1^H>|, v1 likewise; ovU/ovV = ‖U_kᵀU'_k‖_F²/k.
    _null: g_H of the next B128 draw (microbatches i+32); _ceil: the same layer L, first vs second half of each draw's
    microbatches (split-half self-agreement); chance: u1 ~ sqrt(2/(π d)), ov ~ k/d."""
    M = Ga.shape[0]
    n = M // group
    rs = lambda G: G[:n * group].float().reshape(n, group, *G.shape[1:])
    A, B = rs(Ga), rs(Gb)
    gL, gH = A.sum(1), B.sum(1)
    h = group // 2
    hL0, hL1 = A[:, :h].sum(1), A[:, h:].sum(1)

    def stats(X, Y):
        U1, _, V1 = torch.linalg.svd(X, full_matrices=False)
        U2, _, V2 = torch.linalg.svd(Y, full_matrices=False)
        V1, V2 = V1.mT, V2.mT
        return dict(u1=(U1[..., 0] * U2[..., 0]).sum(-1).abs().mean().item(),
                    v1=(V1[..., 0] * V2[..., 0]).sum(-1).abs().mean().item(),
                    ovU=((U1[..., :k].mT @ U2[..., :k]).square().sum((-2, -1)) / k).mean().item(),
                    ovV=((V1[..., :k].mT @ V2[..., :k]).square().sum((-2, -1)) / k).mean().item())
    out = {f"teon_{a}": b for a, b in stats(gL, gH).items()}
    out.update({f"teon_{a}_null": b for a, b in stats(gL, torch.roll(gH, -max(shift // group, 1), 0)).items()})
    out.update({f"teon_{a}_ceil": b for a, b in stats(hL0, hL1).items()})
    d, r = Ga.shape[1], Ga.shape[2]
    out.update(teon_u1_chance=(2 / (3.14159265 * d)) ** 0.5, teon_v1_chance=(2 / (3.14159265 * r)) ** 0.5,
               teon_ovU_chance=k / d, teon_ovV_chance=k / r)
    return out


def gram_of(G, chunk=1 << 20):
    """Per-microbatch Gram K[i, i'] = <vec G_i, vec G_i'> of G (M, d, r) in fp32, accumulated over column chunks."""
    X = G.reshape(G.shape[0], -1)
    K = torch.zeros(X.shape[0], X.shape[0], device=X.device)
    for c in range(0, X.shape[1], chunk):
        Y = X[:, c:c + chunk].float()
        K += mm32(Y, Y.T)
    return K


# ── cross-covariance spectrum from Grams (CPU-testable) ───────────────────────

def _center(K):
    return K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()


def _ccenter(K):
    """Cross Gram K[E, F] of samples centered by their own fold means."""
    return K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()


def xcov_fit(Ka, Kb, rel_tol=1e-9):
    """Singular values² of the centered cross-covariance X_aᵀ X_b from the fold Grams Ka = X_a X_aᵀ, Kb; and the maps
    Pa, Pb (n x n') with U = X_aᵀ Pa, V = X_bᵀ Pb (the singular vectors, orthonormal) in terms of centered samples."""
    la, Qa = torch.linalg.eigh(_center(Ka))
    lb, Qb = torch.linalg.eigh(_center(Kb))
    ka, kb = la > rel_tol * la.max(), lb > rel_tol * lb.max()
    la, Qa, lb, Qb = la[ka], Qa[:, ka], lb[kb], Qb[:, kb]
    S = la.sqrt()[:, None] * (Qa.T @ Qb) * lb.sqrt()[None, :]
    P, sig, Oh = torch.linalg.svd(S, full_matrices=False)
    return sig.square(), Qa @ (P / la.sqrt()[:, None]), Qb @ (Oh.T / lb.sqrt()[:, None])


def spectrum_scores(Ka, Kb, ks=KS, shift=SHIFT):
    """Two-fold (even / odd microbatch) cross-covariance spectrum of members a, b from full M x M Grams; the null pairs
    microbatch i of a with i + shift of b."""
    M = Ka.shape[0]
    Ka, Kb = Ka.double(), Kb.double()
    out = {}
    for tag, perm in (("", torch.arange(M)), ("_null", torch.roll(torch.arange(M), -shift))):
        Kbp = Kb[perm][:, perm]
        acc = {}
        for f, e in ((0, 1), (1, 0)):
            F, E = torch.arange(f, M, 2), torch.arange(e, M, 2)
            s2, Pa, Pb = xcov_fit(Ka[F][:, F], Kbp[F][:, F])
            tot = s2.sum()
            row = {f"in_top{k}": (s2[:k].sum() / tot).item() for k in ks}
            row["pr"] = (tot.square() / s2.square().sum()).item()
            den = hsic_u(Ka[E][:, E], Kbp[E][:, E])
            for k in ks:
                Ya = _ccenter(Ka[E][:, F]) @ Pa[:, :k]
                Yb = _ccenter(Kbp[E][:, F]) @ Pb[:, :k]
                row[f"xf_top{k}"] = (hsic_u(Ya @ Ya.T, Yb @ Yb.T) / den).item()
            row["cka"] = (den / (hsic_u(Ka[E][:, E], Ka[E][:, E]) * hsic_u(Kbp[E][:, E], Kbp[E][:, E])).sqrt()).item()
            for k, v in row.items():
                acc.setdefault(k, []).append(v)
        out.update({k + tag: sum(v) / len(v) for k, v in acc.items()})
    return out


# ── token-level d-side statistics (GPU tap; scoring CPU-testable) ─────────────

class TokenStats:
    """tap for cross_block_fit.gpu_pass. Per (stack, L, module): in backward, layer H = L+1 arrives before L within a
    microbatch; on L's arrival, token statistics of u^L against u^H (same microbatch) and u^H of microbatch i - SHIFT.
    Pairs are (L, L+1) with L the stack's first layer (cross_layer_fit.spec_for)."""

    def __init__(self, n_max):
        self.n_max, self.key, self.st = n_max, {}, {}

    def bind(self, members):
        members = {k: v for k, v in members.items() if "-" in v[0]}     # layer-pair stacks only ("L-L+1")
        L0 = {}
        for (i, side), (gk, L, mod) in members.items():
            L0[gk] = min(L0.get(gk, L), L)
        for (i, side), (gk, L, mod) in members.items():
            self.key[(i, side)] = ((gk, L0[gk], short(mod, side)), L - L0[gk])

    def _init(self, k, d, r, dev):
        z = lambda *s: torch.zeros(*s, device=dev, dtype=torch.float64)
        self.st[k] = dict(
            cur=None, ring=[None] * SHIFT, n=0,
            M={(nm, p): torch.zeros(d, d, device=dev) for nm in ("LL", "HH", "LH", "LH0") for p in (0, 1)},
            s={(nm, p): z(d) for nm in ("L", "H", "H0") for p in (0, 1)},
            ntok={(nm, p): 0 for nm in ("", "0") for p in (0, 1)},
            P={(nm, p): z(r, r) for nm in ("w", "u") for p in (0, 1)},
            hist={nm: z(NBIN) for nm in ("c", "w", "c0", "w0")},
            sums={nm: z(()) for nm in ("c", "wc", "w", "n", "c0", "wc0", "w0", "n0")},
            SL=torch.zeros(self.n_max, d, device=dev), SH=torch.zeros(self.n_max, d, device=dev))

    def _cos(self, uL, uH, tag):
        nL, nH = uL.norm(dim=1), uH.norm(dim=1)
        ok = (nL > 1e-30) & (nH > 1e-30)
        w = (nL * nH)[ok]
        c = ((uL * uH).sum(1)[ok] / w).clamp(-1, 1)
        b = ((c + 1) / 2 * NBIN).long().clamp(0, NBIN - 1)
        st = self.cur_st
        st["hist"]["c" + tag] += torch.bincount(b, minlength=NBIN).double()
        st["hist"]["w" + tag] += torch.bincount(b, weights=w.double(), minlength=NBIN)
        st["sums"]["c" + tag] += c.double().sum()
        st["sums"]["wc" + tag] += (w * c).double().sum()
        st["sums"]["w" + tag] += w.double().sum()
        st["sums"]["n" + tag] += ok.sum().double()

    def __call__(self, i, side, z, e):
        if (i, side) not in self.key:
            return
        k, lvl = self.key[(i, side)]
        u, v = (e, z) if side == "B" else (z, e)
        if k not in self.st:
            self._init(k, u.shape[1], v.shape[1], u.device)
        st = self.st[k]
        if lvl == 1:
            assert st["cur"] is None, (k, "layer L+1 arrived twice before layer L")
            st["cur"] = (u, v)
            return
        assert st["cur"] is not None, (k, "layer L arrived before layer L+1")
        uH, vH = st["cur"]
        n, p = st["n"], st["n"] % 2
        self.cur_st = st
        with torch.no_grad():
            self._cos(u, uH, "")
            st["M"][("LL", p)] += mm32(u.T, u)
            st["M"][("HH", p)] += mm32(uH.T, uH)
            st["M"][("LH", p)] += mm32(u.T, uH)
            st["s"][("L", p)] += u.sum(0).double()
            st["s"][("H", p)] += uH.sum(0).double()
            st["ntok"][("", p)] += u.shape[0]
            w = (u * uH).sum(1)
            st["P"][("w", p)] += mm32((v * w[:, None]).T, vH).double()
            st["P"][("u", p)] += mm32(v.T, vH).double()
            if n < st["SL"].shape[0]:
                st["SL"][n] = u.sum(0)
                st["SH"][n] = uH.sum(0)
            old = st["ring"][n % SHIFT]
            if old is not None:
                o = old.float()
                self._cos(u, o, "0")
                st["M"][("LH0", p)] += mm32(u.T, o)
                st["s"][("H0", p)] += o.sum(0).double()
                st["ntok"][("0", p)] += u.shape[0]
            st["ring"][n % SHIFT] = uH.to(torch.bfloat16)
        st["cur"] = None
        st["n"] += 1

    def export(self):
        """CPU payload of the accumulators (ring buffers and current-microbatch references dropped)."""
        out = {}
        for k, st in self.st.items():
            n = min(st["n"], st["SL"].shape[0])
            out["|".join(map(str, k))] = dict(
                n=st["n"], ntok={f"{a}{p}": v for (a, p), v in st["ntok"].items()},
                M={f"{a}{p}": v.cpu() for (a, p), v in st["M"].items()},
                s={f"{a}{p}": v.cpu() for (a, p), v in st["s"].items()},
                P={f"{a}{p}": v.cpu() for (a, p), v in st["P"].items()},
                hist={a: v.cpu() for a, v in st["hist"].items()}, sums={a: v.item() for a, v in st["sums"].items()},
                SL=st["SL"][:n].cpu(), SH=st["SH"][:n].cpu())
        return out


def hist_quantiles(h, qs=(0.1, 0.5, 0.9)):
    c = torch.cumsum(h, 0) / h.sum()
    edges = torch.linspace(-1, 1, NBIN + 1, dtype=torch.float64)
    return [edges[int(torch.searchsorted(c, torch.tensor(q, dtype=c.dtype)))].item() + 1.0 / NBIN for q in qs]


def top_overlap(S1, S2, k):
    _, U = torch.linalg.eigh(S1.double())
    _, V = torch.linalg.eigh(S2.double())
    U, V = U[:, -k:], V[:, -k:]
    return ((U.T @ V).square().sum() / k).item()


def rv_mat(SLL, SHH, SLH):
    return (SLH.square().sum() / (SLL.norm() * SHH.norm())).item()


def token_scores(x, ks=KS):
    """x: one TokenStats.export() entry. d-side sharing statistics of u^L vs u^{L+1}."""
    s = x["sums"]
    out = dict(cos_mean=s["c"] / s["n"], cos_wmean=s["wc"] / s["w"], cos_null_mean=s["c0"] / max(s["n0"], 1),
               cos_null_wmean=s["wc0"] / max(s["w0"], 1e-300), frac_valid=s["n"] / max(x["ntok"]["0"] + x["ntok"]["1"], 1))
    out.update({f"cos_q{int(100 * q)}": v for q, v in zip((0.1, 0.5, 0.9), hist_quantiles(x["hist"]["c"]))})
    out.update({f"cos_wq{int(100 * q)}": v for q, v in zip((0.1, 0.5, 0.9), hist_quantiles(x["hist"]["w"]))})
    out.update({f"cos_null_q{int(100 * q)}": v for q, v in zip((0.1, 0.5, 0.9), hist_quantiles(x["hist"]["c0"]))})
    SL, SH = x["SL"].double(), x["SH"].double()
    KL_, KH_ = SL @ SL.T, SH @ SH.T
    out.update(cka_sum=rv(KL_, KH_, offdiag=True), cka_sum_null=rv(KL_, KH_, SHIFT, offdiag=True),
               cka_sum_cos=rv(KL_, KH_, cos=True, offdiag=True), cka_sum_cos_null=rv(KL_, KH_, SHIFT, cos=True, offdiag=True))
    M = {k: v.double() for k, v in x["M"].items()}
    sm = {k: v.double() for k, v in x["s"].items()}
    n = {p: x["ntok"][f"{p}"] for p in ("0", "1")}
    n0 = {p: x["ntok"][f"0{p}"] for p in ("0", "1")}
    N, N0 = n["0"] + n["1"], n0["0"] + n0["1"]
    sec = lambda a, p=None: (M[f"{a}0"] + M[f"{a}1"]) / N if p is None else M[f"{a}{p}"] / n[p]
    mu = lambda a: (sm[f"{a}0"] + sm[f"{a}1"]) / (N0 if a == "H0" else N)
    LL, HH = sec("LL"), sec("HH")
    d = LL.shape[0]
    for k in ks:
        out[f"ov{k}"] = top_overlap(LL, HH, k)
        out[f"ov{k}_ceilL"] = top_overlap(sec("LL", "0"), sec("LL", "1"), k)
        out[f"ov{k}_ceilH"] = top_overlap(sec("HH", "0"), sec("HH", "1"), k)
        out[f"ov{k}_chance"] = k / d
    muL, muH = mu("L"), mu("H")
    CLL, CHH = LL - torch.outer(muL, muL), HH - torch.outer(muH, muH)
    out["rv_tok"] = rv_mat(CLL, CHH, sec("LH") - torch.outer(muL, muH))
    out["rv_tok_unc"] = rv_mat(LL, HH, sec("LH"))
    if N0:
        LH0 = (M["LH00"] + M["LH01"]) / N0
        out["rv_tok_null"] = rv_mat(CLL, CHH, LH0 - torch.outer(muL, mu("H0")))
        out["rv_tok_unc_null"] = rv_mat(LL, HH, LH0)
    out["mean_energy_L"] = (muL.square().sum() / LL.trace()).item()      # share of E‖u‖² in the token mean
    out["mean_energy_H"] = (muH.square().sum() / HH.trace()).item()
    return out


def tok_rotations(x):
    """R_tok per fold parity (token-diagonal weighted cross moment) and the unweighted variant."""
    return ({p: polar(x["P"][f"w{p}"]) for p in (0, 1)}, {p: polar(x["P"][f"u{p}"]) for p in (0, 1)})


# ── driver ─────────────────────────────────────────────────────────────────────

def gather(a, t0):
    pairs = [int(x) for x in a.pairs.split(",")]
    spec = spec_for(pairs)
    n_pair_stacks = len(spec)
    for L in pairs:       # within-layer output-side groups (coordinator addition B)
        spec[f"{L}|qkv_B"] = [(L, m, "B") for m in ("q_proj", "k_proj", "v_proj")]
        spec[f"{L}|gu_B"] = [(L, m, "B") for m in ("gate_proj", "up_proj")]
    ts = TokenStats(a.n_draws * 32)
    pay = gpu_pass(a, t0, spec=spec, keep_gram=a.n_draws * 32, tap=ts, keep_store=True)
    assert all(st["n"] == pay["meta"]["M"] and st["cur"] is None for st in ts.st.values()), \
        {k: st["n"] for k, st in ts.st.items()}
    assert len(ts.st) == 4 * n_pair_stacks, list(ts.st)
    return pay, ts


def within_layer_rows(gk, G, meta, accum, delta):
    """Within-layer cross-module pairs (coordinator addition B): unbiased linear CKA of per-microbatch vec(g) with the
    i+32 null, the cross-covariance spectrum (spectrum_scores), and, when the d sides coincide (gate_B / up_B: the same
    8192 MLP channels), the rank cross moment C, its trace / Frobenius ratios and the cross-fit Procrustes correlation."""
    K = {nm: gram_of(g).cpu().double() for nm, g in G.items()}
    names = list(G)
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_, b_ = names[i], names[j]
            tq = time.time()
            row = dict(kind="within", step=meta["step"], stack=gk, label=f"{a_[1]}|{b_[1]}({a_[0]})", M=meta["M"],
                       data_start=meta["data_start"], cka_all=rv(K[a_], K[b_], offdiag=True),
                       cka_all_null=rv(K[a_], K[b_], SHIFT, offdiag=True), **spectrum_scores(K[a_], K[b_]))
            if G[a_].shape[1] == G[b_].shape[1]:
                row.update(procrustes_scores(G[a_], G[b_], accum, delta, shares=False))
            row["sec"] = round(time.time() - tq, 1)
            print(json.dumps(row), flush=True)
            rows.append(row)
    return rows


def run(a, t0):
    pay, ts = gather(a, t0)
    meta = pay["meta"]
    dev = torch.device("cuda")
    M, accum, delta = meta["M"], meta["accum"], meta["delta"]
    tok = ts.export()
    print(json.dumps({"event": "gathered", "M": M, "sec": time.time() - t0}), flush=True)
    ref = torch.load(a.gram_ref, weights_only=False, mmap=True) if a.gram_ref else None
    rows = []
    for gk, mem in meta["members"].items():
        L0 = mem[0][0]
        off, d = {}, {}
        o = 0
        for L, mod, side, i, dd in mem:
            off[(L, short(mod, side))] = (o, i, side)
            d[(L, short(mod, side))] = dd
            o += dd
        St = pay["store"][gk]
        G = {nm: St[:, o_:o_ + d[nm], :] for nm, (o_, _, _) in off.items()}
        if "|" in gk:       # within-layer output-side group (q/k/v, gate/up): rotation-invariant measures only
            rows += within_layer_rows(gk, G, meta, accum, delta)
            del G
            pay["store"][gk] = None
            torch.cuda.empty_cache()
            continue
        gram_err = {}
        if ref is not None:      # this pass vs cross_layer_fit's Grams on the same rows (deterministic data, same ckpt)
            for (L, nm), (o_, i, side) in off.items():
                X = G[(L, nm)].reshape(M, -1).float()
                K = mm32(X, X.T).cpu()
                mod = [m for m, s in SIDES if short(m, s) == nm][0]
                R0 = ref["gram"][f"{gk}|{L}|{mod}|{side}"].float()
                gram_err[f"{L}|{nm}"] = ((K - R0).norm() / R0.norm()).item()
                del X
        for case, label, aa, bb in case_pairs(L0):
            row = dict(kind="pair", step=meta["step"], stack=gk, case=case, label=label, M=M,
                       data_start=meta["data_start"])
            R_tok = R_fac = None
            if case == "a":
                x = tok[f"{gk}|{L0}|{aa[1]}"]
                row["tok"] = token_scores(x)
                R_tok, R_tok_u = tok_rotations(x)
                side = off[aa][2]
                R_fac = polar(factor_map(pay["factors"][off[aa][1]], pay["factors"][off[bb][1]], side).T)
            tq = time.time()
            dref = None
            if case == "a":
                dref = ((x["M"]["LH0"] + x["M"]["LH1"]) / (x["ntok"]["0"] + x["ntok"]["1"])).to(dev).double()
            row.update(procrustes_scores(G[aa], G[bb], accum, delta, R_tok, R_fac, dref=dref))
            if case == "a":
                row["ov_tok_tokunw"] = sum(overlap(R_tok[p], R_tok_u[p]) for p in (0, 1)) / 2
                row.update(msign_compare(G[aa], G[bb], group=accum))
                row.update(svd_align(G[aa], G[bb], group=accum))
            row["sec"] = round(time.time() - tq, 1)
            print(json.dumps({k: v for k, v in row.items() if k != "tok"} | {"tok": row.get("tok")}), flush=True)
            rows.append(row)
        rows.append(dict(kind="gram_check", stack=gk, relerr=gram_err))
        print(json.dumps(rows[-1]), flush=True)
        torch.save(rows, a.out + ".partial.pt")      # rows so far, in case a later stack fails
        del G
        pay["store"][gk] = None
        torch.cuda.empty_cache()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), meta={k: v for k, v in meta.items()}, git_commit=commit, seconds=time.time() - t0,
                   rows=rows), open(a.out, "w"), indent=1)
    if a.tok_out:
        torch.save(tok, a.tok_out)


def spectrum(a):
    rows = []
    for f in a.spectrum.split(","):
        p = torch.load(f, weights_only=False, mmap=True)
        m = p["meta"]
        for gk, mem in m["members"].items():
            L0 = mem[0][0]
            gname = {(L, short(mod, side)): f"{gk}|{L}|{mod}|{side}" for L, mod, side, i, d in mem}
            for case, label, aa, bb in case_pairs(L0):
                t = time.time()
                row = dict(kind="spectrum", file=os.path.basename(f), step=m["step"], data_start=m["data_start"],
                           stack=gk, case=case, label=label, M=m["n_gram"],
                           **spectrum_scores(p["gram"][gname[aa]], p["gram"][gname[bb]]))
                row["sec"] = round(time.time() - t, 1)
                print(json.dumps(row), flush=True)
                rows.append(row)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


def _avg(rows, key):
    v = [r[key] for r in rows if key in r]
    return sum(v) / len(v) if v else float("nan")


def summarize(d):
    W = []
    w = W.append
    w("DEFINITIONS (scripts/diag/cross_layer_structure.py). Per member the B128 factor gradient as a token sum "
      "g = Σ_t u_t v_tᵀ (2048 x r, r = 256): output side (o_B, down_B) u_t = δ_t = ∂L/∂(module output), the "
      "residual-stream gradient (o_proj/down_proj outputs add to the residual), v_t = z_t = A h_t; input side (q_A, "
      "gate_A) u_t = x_t, the normed residual the module reads, v_t = e_t = ∂L/∂(A x_t). L = lower layer, H = L+1.")
    w("Table 1 (d side, no rank, token level over all microbatches): cos = per-token cos(u^L_t, u^H_t) (q50 median, "
      "wmean = mean weighted by ‖u^L_t‖‖u^H_t‖); CKAs = unbiased linear CKA of per-microbatch sums s_i = Σ_t u_t (768 "
      "microbatches); ov_k = ‖U_kᵀV_k‖_F²/k for the top-k eigvecs of E[u^L u^Lᵀ] and E[u^H u^Hᵀ] (chance k/2048; ceil = "
      "the same layer's even- vs odd-microbatch estimates, averaged over L and H); RVtok = ‖Σ_LH‖_F²/(‖Σ_LL‖_F‖Σ_HH‖_F) "
      "on token covariances. *0 = null: u^L of microbatch i against u^H of microbatch i-32 (CKA: i vs i+32).")
    w("Table 2 (rank alignment, two-fold cross-fit, fit on even microbatches, evaluated on odd and reverse, m = 384 "
      "each): C = Σ_i g̃_L,iᵀ g̃_H,i (r x r, centered), R = polar(C) = argmin_R Σ‖g_L R - g_H‖ (orthogonal Procrustes). "
      "corr(X) = <X, C_eval>/sqrt(Σ‖g̃_L‖²Σ‖g̃_H‖²): held-out vec correlation of g_L X with g_H (corr² is on CKA's "
      "scale). X: I (no rotation); R; Rnull (Procrustes fit on the i ↔ i+32 pairing); tok = polar(Σ_t <u^L_t,u^H_t> "
      "v^L_t v^H_tᵀ), the token-diagonal part of C, i.e. the rotation the d-side sharing predicts; fac = polar(Mᵀ), "
      "M = A_H A_L^+ (output side) or B_Hᵀ(B_Lᵀ)^+ (input side), the map between rank sides if the two modules saw the "
      "same input / output gradient. ins = in-sample max corr (nuclear norm of C_eval; selection-biased upper bound). "
      "R@null = R evaluated on the shifted pairing. ov(X,Y) = tr(XᵀY)/r (1 equal, 0 unrelated); ovF = R fold 0 vs fold 1.")
    w("share(X) = Kronecker cross information of the stack [g_L X; g_H] as cross_layer_fit (member blocks λ_max = 1, "
      "+1e-4 I; I_db = 2 I(384) - mean I(192); share = I_db / KL_db(T̃‖diag T̃)) on the held-out fold.")
    w("Table 3 (shape, from cross_layer_fit's per-member Grams of vec g over 768 microbatches per data block): singular "
      "values σ_k of the centered cross-covariance X_Lᵀ X_H on one fold; in_k = Σ_top-k σ² / Σσ² in sample; PR = "
      "(Σσ²)²/Σσ⁴; xf_k = held-out cross energy (unbiased HSIC) inside the fit fold's top-k singular subspaces / held-out "
      "total; *0 = the same on the i ↔ i+32 pairing.")
    w("PREDICTIONS stated before the run. Confirm: (i) d side shared: o_B/down_B per-token cos median >= 0.7 and CKAs "
      ">= 0.5 against nulls ~0; (ii) cross-fit Procrustes recovers dependence: corr(R)² of the order of the CKA "
      "(>= half of it) and share(R) >= 0.05 and >= 10x |share(I)|; (iii) tok close to R (ov(R,tok) well above "
      "ov(R,Rnull)). Refute: cos median < 0.3, or share(R) < 0.01 with corr(R)² << CKA (coupling not an orthogonal rank "
      "rotation).")
    files = sorted(glob.glob(os.path.join(d, "b[0-9]_step*.json")))
    R = [json.load(open(f)) for f in files]
    w("Run: mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128 task_1 (lr 0.20), Llama-3.2-1B r256 OpenMath; "
      "layer pairs (3,4), (11,12); data rows as cross_layer_fit (b1 from 300000, b2 from 303072, 24 B128 = 768 "
      "microbatches each).")
    for r in R:
        m = r["meta"]
        ge = [x for x in r["rows"] if x["kind"] == "gram_check"]
        worst = max((v for x in ge for v in x["relerr"].values()), default=float("nan"))
        w(f"  {os.path.basename(r['args']['out'])}: step {m['step']}, M = {m['M']}, rows from {m['data_start']}, hook-sum "
          f"vs .grad {m['hook_relerr']:.1e}, per-member Gram vs cross_layer_fit's (same rows) max relerr {worst:.1e}, "
          f"git {r['git_commit'][:8]}")
    w("Rows are averaged over the data blocks of a step (b1, b2 where present).")
    w("")
    groups = {}
    for r in R:
        for x in r["rows"]:
            if x["kind"] == "pair":
                groups.setdefault((x["step"], x["stack"], x["label"]), []).append(x)
    keyorder = sorted(groups, key=lambda k: (k[0], int(k[1].split("-")[0])))
    w("TABLE 1. d-side sharing of u between layers L and L+1 (case a pairs).")
    w(f"{'step':>5} {'pair':>22} | {'cos q10':>7} {'q50':>6} {'q90':>6} {'wmean':>6} {'q50_0':>6} | {'CKAs':>6} "
      f"{'CKAs0':>6} | {'ov1':>5} {'ov8':>5} {'ov64':>5} {'ceil64':>6} | {'RVtok':>6} {'RVtok0':>6} {'mean%':>6}")
    for k in keyorder:
        xs = [x["tok"] for x in groups[k] if "tok" in x]
        if not xs:
            continue
        g = lambda key: sum(x[key] for x in xs) / len(xs)
        w(f"{k[0]:>5} {k[2]:>22} | {g('cos_q10'):7.2f} {g('cos_q50'):6.2f} {g('cos_q90'):6.2f} {g('cos_wmean'):6.3f} "
          f"{g('cos_null_q50'):6.2f} | {g('cka_sum'):6.3f} {g('cka_sum_null'):6.3f} | {g('ov1'):5.2f} {g('ov8'):5.2f} "
          f"{g('ov64'):5.2f} {(g('ov64_ceilL') + g('ov64_ceilH')) / 2:6.2f} | {g('rv_tok'):6.3f} {g('rv_tok_null'):6.3f} "
          f"{100 * (g('mean_energy_L') + g('mean_energy_H')) / 2:6.1f}")
    w("")
    w("TABLE 2 (HEADLINE). Rank alignment: held-out corr and Kronecker cross share after rotating layer L's rank basis.")
    w(f"{'step':>5} {'cs':>2} {'pair':>22} | {'cI':>6} {'cR':>6} {'cRnul':>6} {'R@nul':>6} {'ctok':>6} {'cfac':>6} "
      f"{'ins':>6} | {'shI':>7} {'shR':>7} {'shRnul':>7} {'shtok':>7} {'shfac':>7} | {'ovF':>5} {'ovRtok':>6} "
      f"{'ovRfac':>6} {'ovRnul':>6}")
    for k in keyorder:
        xs = groups[k]
        g = lambda key: _avg(xs, key)
        w(f"{k[0]:>5} {xs[0]['case']:>2} {k[2]:>22} | {g('corr_I'):6.3f} {g('corr_R'):6.3f} {g('corr_Rnull'):6.3f} "
          f"{g('corr_R_on_null'):6.3f} {g('corr_tok'):6.3f} {g('corr_fac'):6.3f} {g('corr_insample'):6.3f} | "
          f"{g('share_I'):7.4f} {g('share_R'):7.4f} {g('share_Rnull'):7.4f} {g('share_tok'):7.4f} {g('share_fac'):7.4f} | "
          f"{g('ov_R_folds'):5.2f} {g('ov_R_tok'):6.2f} {g('ov_R_fac'):6.2f} {g('ov_R_Rnull'):6.2f}")
    w("")
    w("TABLE 2b (separability, coordinator addition A). trF = |tr C|/(sqrt(r)‖C‖_F): the share of the rank cross moment C "
      "the Σ⊗I_r cross block sees (1 if C ∝ I; ~1/sqrt(r) = 0.06 for an unaligned C); nuc = ‖C‖_*/(sqrt(r)‖C‖_F) (1 if C "
      "is a scaled rotation); *0 = shifted pairing. On the held-out B128 truth T of the stack [g_L X; g_H]: xmag(X) = "
      "‖T_LH‖_F/sqrt(‖T_LL‖_F‖T_HH‖_F) (cross-block magnitude); sepL/sepH(X) = Frobenius cosine of sym(T_LH) with T_LL / "
      "T_HH (1 = the rotated cross block is the layers' own d-side moment: C ⊗ S separable with shared S); septok = "
      "the same against the token-level E[u^L u^Hᵀ].")
    w(f"{'step':>5} {'pair':>22} | {'trF':>6} {'trF0':>6} {'nuc':>6} {'nuc0':>6} | {'xmagI':>6} {'xmagR':>6} {'xmagRn':>6} | "
      f"{'sepL_I':>6} {'sepL_R':>6} {'sepH_R':>6} {'septokR':>7} {'sepL_Rn':>7}")
    for k in keyorder:
        xs = groups[k]
        if xs[0]["case"] != "a":
            continue
        g = lambda key: _avg(xs, key)
        w(f"{k[0]:>5} {k[2]:>22} | {g('trfrac'):6.3f} {g('trfrac_null'):6.3f} {g('nucfrac'):6.3f} {g('nucfrac_null'):6.3f} | "
          f"{g('xmag_I'):6.3f} {g('xmag_R'):6.3f} {g('xmag_Rnull'):6.3f} | {g('sep_cosL_I'):6.2f} {g('sep_cosL_R'):6.2f} "
          f"{g('sep_cosH_R'):6.2f} {g('sep_cos_tok_R'):7.2f} {g('sep_cosL_Rnull'):7.2f}")
    w("")
    w("TABLE 4 (coordinator additions C, D; per B128 gradient g = sum of 32 microbatches, 24 per data block). C: mcos = "
      "Frobenius cosine of msign([g_L | g_H]) (d x 2r, horizontal stack = TEON mode-2) with [msign g_L | msign g_H]; svd = "
      "‖σ(stack) - σ(blocks' union)‖/‖σ(union)‖. D (TEON Prop. 4.6): u1 = |<u1^L, u1^H>| of the leading LEFT singular "
      "vectors = d side (rows: d_out of g_B, d_in of g_Aᵀ), v1 = RIGHT = r side; ovU8/ovV8 = top-8 subspace overlap. "
      "*0 = g_H of the next B128 draw; ceil = layer L, first vs second 16 microbatches of a draw; chance u1 0.018 "
      "(d = 2048), v1 0.050 (r = 256), ovU8 0.004, ovV8 0.031. k_A/v_A are not in these stacks (not measured).")
    w(f"{'step':>5} {'pair':>22} | {'mcos':>6} {'mcos0':>6} {'svd':>5} {'svd0':>5} | {'u1':>5} {'u1_0':>5} {'u1cl':>5} | "
      f"{'v1':>5} {'v1_0':>5} {'v1cl':>5} | {'ovU8':>5} {'ovU8_0':>6} {'ovU8cl':>6} | {'ovV8':>5} {'ovV8_0':>6} {'ovV8cl':>6}")
    for k in keyorder:
        xs = [x for x in groups[k] if "teon_u1" in x]
        if not xs:
            continue
        g = lambda key: _avg(xs, key)
        w(f"{k[0]:>5} {k[2]:>22} | {g('msign_cos'):6.3f} {g('msign_cos_null'):6.3f} {g('sv_dev'):5.3f} "
          f"{g('sv_dev_null'):5.3f} | {g('teon_u1'):5.2f} {g('teon_u1_null'):5.2f} {g('teon_u1_ceil'):5.2f} | "
          f"{g('teon_v1'):5.2f} {g('teon_v1_null'):5.2f} {g('teon_v1_ceil'):5.2f} | {g('teon_ovU'):5.2f} "
          f"{g('teon_ovU_null'):6.2f} {g('teon_ovU_ceil'):6.2f} | {g('teon_ovV'):5.2f} {g('teon_ovV_null'):6.2f} "
          f"{g('teon_ovV_ceil'):6.2f}")
    wg = {}
    for r in R:
        for x in r["rows"]:
            if x["kind"] == "within":
                wg.setdefault((x["step"], x["label"]), []).append(x)
    if wg:
        w("")
        w("TABLE 5 (coordinator addition B, within-layer output sides g_B of q/k/v and gate/up, layers 3 and 11). CKA = "
          "unbiased linear CKA of per-microbatch vec(g) over 768 microbatches (CKA0: i+32 null); in64/xf64 as Table 3; "
          "for gate|up (same 8192 channels) the rank cross moment C: trF, nuc, and held-out corr after R (Table 2 "
          "definitions); q vs k/v have different d sides (2048 vs 512), so C is undefined there.")
        w(f"{'step':>5} {'pair':>18} | {'CKA':>6} {'CKA0':>6} | {'in64':>5} {'in64_0':>6} {'xf64':>6} | {'trF':>6} {'trF0':>6} "
          f"{'nuc':>6} {'nuc0':>6} | {'cI':>6} {'cR':>6} {'cRnul':>6}")
        for k in sorted(wg):
            xs = wg[k]
            g = lambda key: _avg(xs, key)
            w(f"{k[0]:>5} {k[1]:>18} | {g('cka_all'):6.3f} {g('cka_all_null'):6.3f} | {g('in_top64'):5.2f} "
              f"{g('in_top64_null'):6.2f} {g('xf_top64'):6.3f} | {g('trfrac'):6.3f} {g('trfrac_null'):6.3f} "
              f"{g('nucfrac'):6.3f} {g('nucfrac_null'):6.3f} | {g('corr_I'):6.3f} {g('corr_R'):6.3f} {g('corr_Rnull'):6.3f}")
    sp = os.path.join(d, "spectrum.json")
    if os.path.exists(sp):
        S = json.load(open(sp))["rows"]
        sg = {}
        for x in S:
            sg.setdefault((x["step"], x["stack"], x["label"]), []).append(x)
        w("")
        w("TABLE 3. Shape of the cross-covariance of vec(g_L), vec(g_H) (averaged over folds and data blocks).")
        w(f"{'step':>5} {'pair':>22} | {'CKA':>6} {'CKA0':>6} | {'in1':>5} {'in8':>5} {'in64':>5} {'PR':>6} | "
          f"{'in1_0':>5} {'in64_0':>6} {'PR0':>6} | {'xf1':>6} {'xf8':>6} {'xf64':>6} | {'xf64_0':>6}")
        for k in sorted(sg, key=lambda k: (k[0], int(k[1].split("-")[0]))):
            xs = sg[k]
            g = lambda key: _avg(xs, key)
            w(f"{k[0]:>5} {k[2]:>22} | {g('cka'):6.3f} {g('cka_null'):6.3f} | {g('in_top1'):5.2f} {g('in_top8'):5.2f} "
              f"{g('in_top64'):5.2f} {g('pr'):6.1f} | {g('in_top1_null'):5.2f} {g('in_top64_null'):6.2f} "
              f"{g('pr_null'):6.1f} | {g('xf_top1'):6.3f} {g('xf_top8'):6.3f} {g('xf_top64'):6.3f} | "
              f"{g('xf_top64_null'):6.3f}")
        w("(xf64_0 is a ratio of two near-zero held-out HSICs on the null pairing and is unstable; read in64 against in64_0 "
          "and PR against PR0 for the null.)")
    w("")
    notes = os.path.join(d, "notes.txt")
    if os.path.exists(notes):
        W += ["NOTES", open(notes).read()]
    open(os.path.join(d, "summary.txt"), "w").write("\n".join(W) + "\n")
    print("\n".join(W))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--pairs", default="3,11", help="first layer L of each adjacent pair (L, L+1)")
    ap.add_argument("--n_draws", type=int, default=24)
    ap.add_argument("--data_offset", type=int, default=300_000)
    ap.add_argument("--gram_ref", default="", help="cross_layer_fit accumulator on the same rows (Gram cross-check)")
    ap.add_argument("--tok_out", default="", help="optional .pt for the token accumulators")
    ap.add_argument("--spectrum", default="", help="comma list of cross_layer_fit accumulators (Grams) to score")
    ap.add_argument("--out")
    ap.add_argument("--summarize", default="")
    a = ap.parse_args()
    a.acc_out = ""
    if a.summarize:
        return summarize(a.summarize)
    if a.spectrum:
        return spectrum(a)
    run(a, time.time())


if __name__ == "__main__":
    main()

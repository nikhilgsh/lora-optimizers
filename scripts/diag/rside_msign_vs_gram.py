"""How close is the recipe's msign step to an expected-Gram r-side whitening of the same momentum?

State: a one-sided Nystrom recipe checkpoint (kl-lowrank-polar-lora, precond one-sided, cw_merged_fro), loaded through
the production optimizer (build_optimizer_from_args + apply_checkpoint). Per pair, with M_A = m_A (r x d_in), M_B = m_B
(d_out x r) the stored momentum, and the optimizer's own d-side operators (S_A = D_A^-1/2 X_A, X = I + U(K^-1/2 - I)Uᵀ,
applied exactly as _cw_apply_grouped does; S_A S_Aᵀ = R_A⁻¹):
    Z_A = M_A S_A                    (r x d_in, the matrix the step feeds to the polar)
    today   W_A = msign(Z_A) S_Aᵀ    = (M R⁻¹ Mᵀ)^-1/2 M R⁻¹
    (a)     W_A = L_A^-1/2 Z_A S_Aᵀ  = L^-1/2 M R⁻¹
    (b)     W_A = L_A^-1/2 Z_A       = L^-1/2 M R^-1/2
    L_A = (1/d_in) E[Z_g Z_gᵀ] + c_A I,  Z_g = G_A S_A,  G_A a fresh production-batch (B = 128) factor gradient.
B mirrored (Z_B = S_Bᵀ M_B, L_B = (1/d_out) E[Z_gᵀ Z_g], W_B = S_B Z_B L_B^-1/2 for (a), Z_B L_B^-1/2 for (b)).
Ridge c (absolute, per pair side): minimizes the two-fold held-out Gaussian score of the columns (rows for B) of Z_g,
    J(c) = Σ_f [log det(L̂_f + cI) + r log(tr((L̂_f + cI)⁻¹ L̂_f') / r)],
L̂_f the Gram of fold f's gradients (even / odd draws), f' the other fold; c on a log grid c = τ tr(L̂)/r.
Every variant goes through merged_fro_step (unit-Frobenius factors, one per-pair s so ‖scale(B dA + dB A)‖_F = 1).
Per pair and factor: cos(dX_v, dX_today), ‖dX_v - dX_today‖_F/‖dX_today‖_F; merged-update cos; singular-value spread
(σ_max/σ_min and std/mean over the r singular values) of the whitened core (msign core: all ones) and of the final
factor step, as the ratio variant / today. Near-null share at --null_layers: M = the realized dense d-side metric
(realized_dside_metric), P⊥ = complement of span{v : λ_v ≥ c λ_max}; share ‖dA P⊥‖²/‖dA‖² (‖P⊥ dB‖²/‖dB‖² for B).
Check: today's reconstruction vs the optimizer's own step() from the stored state with zero gradient (cos ≈ 1).

Usage: python scripts/diag/rside_msign_vs_gram.py --ckpt <ckpt_stepN> --out results/rside_msign_vs_gram/s<N>.json
"""
import argparse
import json
import math
import os
import re
import shlex
import time
from collections import defaultdict

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
from lora_playground.data import PackingCollator
from lora_playground.optim import MERGED_FRO_FLOOR_FRAC, merged_fro_step
from lora_playground.utils import collect_lora_pairs_named

T0 = time.time()
TAUS = torch.logspace(-8, 2, 61, dtype=torch.float64)
NULL_CUTS = (1e-5, 1e-4, 1e-3)


def log(**d):
    d["sec"] = round(time.time() - T0, 1)
    print(json.dumps(d), flush=True)


def run_args(ckpt):
    from lora_playground.train import make_parser
    cmd = json.load(open(os.path.join(ckpt, "meta.json")))["cfg_snapshot"]["command"]
    a = make_parser().parse_args(shlex.split(cmd)[1:])
    a.compile = False
    a.checkpoint_dir = a.resume_from = None
    return a, cmd


def isqrt_sym(L):
    lam, V = torch.linalg.eigh(L.double())
    return ((V * lam.clamp_min(1e-300).rsqrt().unsqueeze(-2)) @ V.transpose(-2, -1)).float(), lam


def ridge_select(S0, S1, n0, n1):
    """S_f: (n, r, r) summed Grams per fold (already divided by d), n_f draws. Returns c* (n,), tau* (n,), edge flag."""
    L0, L1 = (S0 / n0).double(), (S1 / n1).double()
    r = L0.shape[-1]
    scale = ((L0 + L1).diagonal(dim1=-2, dim2=-1).sum(-1) / (2 * r))           # tr(L̂)/r
    lam0, V0 = torch.linalg.eigh(L0)
    lam1, V1 = torch.linalg.eigh(L1)
    a01 = ((V0.transpose(-2, -1) @ L1 @ V0).diagonal(dim1=-2, dim2=-1)).clamp_min(0)   # test L1 in L0's basis
    a10 = ((V1.transpose(-2, -1) @ L0 @ V1).diagonal(dim1=-2, dim2=-1)).clamp_min(0)
    J = []
    for tau in TAUS:
        c = (tau * scale).unsqueeze(-1)
        j = 0
        for lam, aa in ((lam0, a01), (lam1, a10)):
            mu = lam.clamp_min(0) + c
            j = j + torch.log(mu).sum(-1) + r * torch.log((aa / mu).sum(-1) / r)
        J.append(j)
    J = torch.stack(J, -1)                                                       # (n, n_tau)
    k = J.argmin(-1)
    tau = TAUS.to(k.device)[k]
    edge = (k == 0) | (k == len(TAUS) - 1)
    return (tau * scale).float(), tau.float(), edge


def sv_stats(X, side):
    """Singular values of each (n, p, q) factor via the r x r Gram: σ_max/σ_min and std/mean."""
    G = X @ X.transpose(-2, -1) if side == "A" else X.transpose(-2, -1) @ X
    s = torch.linalg.eigvalsh(G.double()).clamp_min(0).sqrt()
    return (s[:, -1] / s[:, 0].clamp_min(1e-300)).float(), (s.std(-1) / s.mean(-1)).float()


def merged_inner(A, B, dA1, dB1, dA2, dB2):
    """<B dA1 + dB1 A, B dA2 + dB2 A>_F from skinny products (per pair)."""
    BtB, AAt = B.transpose(-2, -1) @ B, A @ A.transpose(-2, -1)
    t = ((BtB @ dA1) * dA2).sum((-2, -1)) + ((dB1.transpose(-2, -1) @ dB2) * AAt).sum((-2, -1))
    t = t + ((B.transpose(-2, -1) @ dB2) * (dA1 @ A.transpose(-2, -1))).sum((-2, -1))
    t = t + ((B.transpose(-2, -1) @ dB1) * (dA2 @ A.transpose(-2, -1))).sum((-2, -1))
    return t


def sym_pow(X, p):
    lam, V = torch.linalg.eigh(0.5 * (X + X.T))
    return (V * lam.clamp_min(lam[-1] * 1e-12).pow(p)) @ V.T, lam


def kl_best_scale(X, Y):
    """KL(N(0,X) ‖ N(0,aY)) at the best a, per dimension: ½[log(tr(Y⁻¹X)/d) + (logdet Y - logdet X)/d]."""
    d = X.shape[0]
    cY = torch.linalg.cholesky(Y.double())
    cX = torch.linalg.cholesky(X.double())
    tr = torch.cholesky_solve(X.double(), cY).diagonal().sum()
    ldY, ldX = 2 * cY.diagonal().log().sum(), 2 * cX.diagonal().log().sum()
    return (0.5 * (torch.log(tr / d) + (ldY - ldX) / d)).item()


def kls_side(Gs, delta, n_alt):
    """KL-Shampoo alternation on one side's gradients Gs (N, r, d) (A orientation; B passed as Bᵀ):
        R = (1/r) mean Gᵀ L⁻¹ G + δ λ_max I,    L = (1/d) mean G R⁻¹ Gᵀ + c I (c: prequential ridge_select, folds =
    even / odd draws), L normalized to tr L = r. Start L = I. Returns R_I (the L = I fit), L_1 (L given R_I), R*, L*
    after n_alt alternations, and per-iteration diagnostics."""
    from lora_playground.spectral import lambda_max_power_iter_psd_batched as lmax_b
    N, r, d = Gs.shape

    def R_of(Linv):
        R = torch.zeros(d, d, device=Gs.device)
        for G in Gs:
            R += G.T @ (Linv @ G)
        R /= N * r
        lm, _ = lmax_b(R.unsqueeze(0), n_iters=30)
        return R + delta * lm[0] * torch.eye(d, device=Gs.device)

    def L_of(R):
        C = torch.linalg.cholesky(R.double())
        S = [torch.zeros(r, r, device=Gs.device, dtype=torch.float64) for _ in range(2)]
        for k, G in enumerate(Gs):
            X = torch.linalg.solve_triangular(C, G.T.double(), upper=False)          # C⁻¹ Gᵀ (d x r)
            S[k % 2] += X.T @ X / d
        c, tau, edge = ridge_select(S[0].float().unsqueeze(0), S[1].float().unsqueeze(0), (N + 1) // 2, N // 2)
        L = (S[0] + S[1]).float() / N + c[0] * torch.eye(r, device=Gs.device)
        return L * (r / L.diagonal().sum()), tau[0].item(), bool(edge[0])

    def cond(X):
        lam = torch.linalg.eigvalsh(0.5 * (X + X.T).double())
        return (lam[-1] / lam[0]).item(), (lam[int(0.9 * len(lam))] / lam[int(0.1 * len(lam))]).item()

    R_I = R_of(torch.eye(r, device=Gs.device))
    L, tau, edge = L_of(R_I)
    L1, R = L, R_I
    diag = dict(L1_cond=cond(L1)[0], L1_p90p10=cond(L1)[1], L1_tau=tau, L1_tau_edge=edge, iters=[])
    for t in range(n_alt):
        Li, _ = sym_pow(L, -1.0)
        Rn = R_of(Li)
        Ln, tau, edge = L_of(Rn)
        diag["iters"].append(dict(kl_RI_R=kl_best_scale(R_I, Rn), kl_Rprev_R=kl_best_scale(R, Rn),
                                  kl_Lprev_L=kl_best_scale(L, Ln), L_cond=cond(Ln)[0], L_p90p10=cond(Ln)[1],
                                  tau=tau, tau_edge=edge))
        R, L = Rn, Ln
    return R_I, L1, R, L, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_g", type=int, default=8, help="production-batch gradients for L (split even / odd)")
    ap.add_argument("--data_offset", type=int, default=300_000, help="train-split row (run consumed 1125*128 rows)")
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--null_layers", default="3,11,15")
    ap.add_argument("--no_check", action="store_true")
    ap.add_argument("--kls", action="store_true", help="KL-Shampoo alternation (dense d x d per pair side)")
    ap.add_argument("--kls_delta", type=float, default=1e-4, help="R ridge, relative to λ_max(R)")
    ap.add_argument("--kls_alt", type=int, default=4)
    a = ap.parse_args()
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    ra, cmd = run_args(a.ckpt)
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare = peft.bare_model
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    ck = read_checkpoint(a.ckpt, adapter_in_memory=True)
    meta = apply_checkpoint(ck, bare_model=bare, optimizer=opt)
    del ck
    assert opt.precond == "one-sided" and opt.cw_merged_fro and opt.lowrank_rank > 0, (opt.precond,)
    assert not opt._hb_on and opt.msign == "full" and opt.polar_method == "polar_express"
    trip = collect_lora_pairs_named(bare, "default")
    names = [nm for _, _, nm in trip]
    n = len(trip)
    assert [id(A) for A, _ in opt.pairs] == [id(A) for A, _, _ in trip]
    lay = []
    for nm in names:
        mm = re.search(r"layers\.(\d+)\..*?(\w+_proj)", nm)
        lay.append((int(mm.group(1)), mm.group(2)))
    S = opt.pair_state
    step = int(S[0]["step"])
    log(event="loaded", ckpt=a.ckpt, step=step, pairs=n, optimizer=eff, lowrank_floor_ref=opt.lowrank_floor_ref)

    groups = defaultdict(list)
    for i, (A, B) in enumerate(opt.pairs):
        groups[(A.shape[1], B.shape[0])].append(i)
    groups = list(groups.values())
    ops = {}

    @torch.no_grad()
    def build_ops(idxs):
        Q = torch.stack([S[i]["Q"] for i in idxs])
        P = torch.stack([S[i]["P"] for i in idxs])
        Qi = opt._rdinv_side(idxs, "A", Q, partner_trace=P.sum(dim=-1, keepdim=True))
        Pi = opt._rdinv_side(idxs, "B", P, partner_trace=Q.sum(dim=-1, keepdim=True))
        lr = opt._lowrank_group(idxs)
        lr = {k: tuple(t.clone() for t in v) for k, v in lr.items()}
        opt._lr_cache = {}
        return Qi, Pi, lr

    for idxs in groups:
        ops[tuple(idxs)] = build_ops(idxs)

    def fwdA(g, X):
        Qi, _, lr = ops[g]
        return opt._lowrank_isqrt(lr, "A", X * Qi.unsqueeze(1))

    def unA(g, Y):
        Qi, _, lr = ops[g]
        return opt._lowrank_isqrt(lr, "A", Y) * Qi.unsqueeze(1)

    def fwdB(g, X):
        _, Pi, lr = ops[g]
        return opt._lowrank_isqrt(lr, "B", Pi.unsqueeze(-1) * X)

    def unB(g, Y):
        _, Pi, lr = ops[g]
        return Pi.unsqueeze(-1) * opt._lowrank_isqrt(lr, "B", Y)

    # ── L: r-side Grams of whitened production-batch gradients, two folds ──
    bs = ra.batch_size * ra.grad_accum_steps
    accum = bs // a.micro
    ds = load_from_disk(os.path.join(ra.data_dir, "train"))
    assert a.data_offset >= ra.max_steps * bs and a.data_offset + a.n_g * bs <= len(ds)
    rows = ds.select(range(a.data_offset, a.data_offset + a.n_g * bs))
    coll = PackingCollator(seq_length=ra.max_seq_length, mask_dtype=torch.bfloat16)
    it = iter(DataLoader(rows, batch_size=a.micro, shuffle=False, num_workers=0, collate_fn=coll))
    params = [p for A, B, _ in trip for p in (A, B)]
    for p in bare.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    bare.train()
    GST = {}                # --kls: raw gradients per pair, (A list, Bᵀ list)
    SG = {g: [[torch.zeros(len(g), ra.lora_r, ra.lora_r, device=dev) for _ in range(2)] for _ in range(2)]
          for g in ops}     # SG[g][side][fold]
    for k in range(a.n_g):
        tg = time.time()
        for p in params:
            p.grad = None
        for _ in range(accum):
            b = {kk: v.to(dev) for kk, v in next(it).items()}
            (bare(**b).loss / accum).backward()
        with torch.no_grad():
            for g in ops:
                gA = torch.stack([opt.pairs[i][0].grad.float() for i in g])
                gB = torch.stack([opt.pairs[i][1].grad.float() for i in g])
                zA, zB = fwdA(g, gA), fwdB(g, gB)
                SG[g][0][k % 2] += zA @ zA.transpose(-2, -1) / zA.shape[-1]
                SG[g][1][k % 2] += zB.transpose(-2, -1) @ zB / zB.shape[-2]
                if a.kls:
                    for j, i in enumerate(g):
                        GST.setdefault(i, ([], []))
                        GST[i][0].append(gA[j].clone())
                        GST[i][1].append(gB[j].T.contiguous())          # r x d_out orientation
        log(event="grad", k=k, sec_grad=round(time.time() - tg, 1))
    for p in params:
        p.grad = None
        p.requires_grad_(False)
    n0, n1 = (a.n_g + 1) // 2, a.n_g // 2

    # ── directions ──
    out = []
    keep = {}
    with torch.no_grad():
        for g in ops:
            idx = list(g)
            Aw = torch.stack([opt.pairs[i][0].detach().float() for i in idx])
            Bw = torch.stack([opt.pairs[i][1].detach().float() for i in idx])
            MA = torch.stack([S[i]["m_A"] for i in idx]).float()
            MB = torch.stack([S[i]["m_B"] for i in idx]).float()
            zA, zB = fwdA(g, MA), fwdB(g, MB)
            pA, pB = opt._polar_pair(zA, zB)
            cA, tauA, edA = ridge_select(*SG[g][0], n0, n1)
            cB, tauB, edB = ridge_select(*SG[g][1], n0, n1)
            eye = torch.eye(ra.lora_r, device=dev)
            LA = (SG[g][0][0] + SG[g][0][1]) / a.n_g + cA.view(-1, 1, 1) * eye
            LB = (SG[g][1][0] + SG[g][1][1]) / a.n_g + cB.view(-1, 1, 1) * eye
            LAi, lamA = isqrt_sym(LA)
            LBi, lamB = isqrt_sym(LB)
            coreA, coreB = LAi @ zA, zB @ LBi
            W = {"today": (unA(g, pA), unB(g, pB)), "a": (unA(g, coreA), unB(g, coreB)), "b": (coreA, coreB)}
            D = {}
            for v, (WA, WB) in W.items():
                dA, dB, s, _ = merged_fro_step(Aw, Bw, WA, WB, 1.0, opt.cw_merged_lora_scale,
                                               opt.lora_plus_multiplier, MERGED_FRO_FLOOR_FRAC)
                D[v] = (-dA, -dB, s)
            kc = {"A": sv_stats(coreA, "A"), "B": sv_stats(coreB, "B")}
            kp = {"A": sv_stats(pA, "A"), "B": sv_stats(pB, "B")}
            kf = {v: {"A": sv_stats(D[v][0], "A"), "B": sv_stats(D[v][1], "B")} for v in D}
            mt = merged_inner(Aw, Bw, D["today"][0], D["today"][1], D["today"][0], D["today"][1])
            for j, i in enumerate(idx):
                row = dict(pair=i, layer=lay[i][0], module=lay[i][1],
                           ridge=dict(A=dict(c=cA[j].item(), tau=tauA[j].item(), edge=bool(edA[j]),
                                             L_cond=(lamA[j, -1] / lamA[j, 0]).item()),
                                      B=dict(c=cB[j].item(), tau=tauB[j].item(), edge=bool(edB[j]),
                                             L_cond=(lamB[j, -1] / lamB[j, 0]).item())),
                           msign_core_kappa=dict(A=kp["A"][0][j].item(), B=kp["B"][0][j].item()),
                           core_a=dict(A=dict(kappa=kc["A"][0][j].item(), cv=kc["A"][1][j].item()),
                                       B=dict(kappa=kc["B"][0][j].item(), cv=kc["B"][1][j].item())))
                for v in ("a", "b"):
                    r_ = {}
                    for si, sd in ((0, "A"), (1, "B")):
                        X, Y = D[v][si][j], D["today"][si][j]
                        r_[sd] = dict(cos=(X * Y).sum().div(X.norm() * Y.norm()).item(),
                                      reldiff=((X - Y).norm() / Y.norm()).item(),
                                      kappa_ratio=(kf[v][sd][0][j] / kf["today"][sd][0][j]).item(),
                                      cv_ratio=(kf[v][sd][1][j] / kf["today"][sd][1][j]).item())
                    mv = merged_inner(Aw[j:j + 1], Bw[j:j + 1], D[v][0][j:j + 1], D[v][1][j:j + 1],
                                      D[v][0][j:j + 1], D[v][1][j:j + 1])
                    mx = merged_inner(Aw[j:j + 1], Bw[j:j + 1], D[v][0][j:j + 1], D[v][1][j:j + 1],
                                      D["today"][0][j:j + 1], D["today"][1][j:j + 1])
                    r_["merged_cos"] = (mx / (mv * mt[j]).sqrt()).item()
                    row[v] = r_
                out.append(row)
            if a.kls:
                for j, i in enumerate(idx):
                    tk = time.time()
                    res_k, Wk = {}, {"b_samp": [None, None], "b_star": [None, None]}
                    for si, sd in ((0, "A"), (1, "B")):
                        Gs = torch.stack(GST[i][si])
                        Mo = MA[j] if sd == "A" else MB[j].T                       # r x d orientation
                        R_I, L1, Rs, Ls, dg = kls_side(Gs, a.kls_delta, a.kls_alt)
                        for v, (Lx, Rx) in (("b_samp", (L1, R_I)), ("b_star", (Ls, Rs))):
                            W_ = sym_pow(Lx, -0.5)[0] @ Mo @ sym_pow(Rx, -0.5)[0]
                            Wk[v][si] = W_ if sd == "A" else W_.T
                        res_k[sd] = dg
                        del Gs, R_I, Rs
                    for v in ("b_samp", "b_star"):
                        dA, dB, _, _ = merged_fro_step(Aw[j:j + 1], Bw[j:j + 1], Wk[v][0][None], Wk[v][1][None], 1.0,
                                                       opt.cw_merged_lora_scale, opt.lora_plus_multiplier,
                                                       MERGED_FRO_FLOOR_FRAC)
                        r_ = {}
                        for sd, X, ref in (("A", -dA[0], D["today"][0][j]), ("B", -dB[0], D["today"][1][j])):
                            Xb = D["b"][0][j] if sd == "A" else D["b"][1][j]
                            r_[sd] = dict(cos=(X * ref).sum().div(X.norm() * ref.norm()).item(),
                                          reldiff=((X - ref).norm() / ref.norm()).item(),
                                          cos_vs_b=(X * Xb).sum().div(X.norm() * Xb.norm()).item(),
                                          kappa_ratio=(sv_stats(X[None], sd)[0][0]
                                                       / kf["today"][sd][0][j]).item())
                        mv = merged_inner(Aw[j:j + 1], Bw[j:j + 1], -dA, -dB, -dA, -dB)
                        mx = merged_inner(Aw[j:j + 1], Bw[j:j + 1], -dA, -dB, D["today"][0][j:j + 1],
                                          D["today"][1][j:j + 1])
                        r_["merged_cos"] = (mx / (mv * mt[j]).sqrt()).item()
                        out[-len(idx) + j][v] = r_
                    out[-len(idx) + j]["kls"] = res_k
                    del GST[i]
                    log(event="kls_pair", pair=i, layer=lay[i][0], module=lay[i][1], sec_pair=round(time.time() - tk, 1),
                        A_L1cond=res_k["A"]["L1_cond"], B_L1cond=res_k["B"]["L1_cond"],
                        A_klRI_R1=res_k["A"]["iters"][0]["kl_RI_R"], B_klRI_R1=res_k["B"]["iters"][0]["kl_RI_R"],
                        cos_bstar_A=out[-len(idx) + j]["b_star"]["A"]["cos"])
            nl = {int(x) for x in a.null_layers.split(",")}
            for j, i in enumerate(idx):
                if lay[i][0] in nl:
                    keep[i] = {v: (D[v][0][j].cpu(), D[v][1][j].cpu()) for v in D}
                    keep[i]["M"] = (MA[j].cpu(), MB[j].cpu())
            del SG[g]
    out.sort(key=lambda r: r["pair"])
    log(event="directions_done")

    # ── near-null share at the selected layers ──
    null = []
    for i in sorted(keep):
        for si, sd in ((0, "A"), (1, "B")):
            Mt = opt.realized_dside_metric(i, sd).to(dev).float()
            lam, V = torch.linalg.eigh(0.5 * (Mt + Mt.T))
            del Mt
            r = dict(pair=i, layer=lay[i][0], module=lay[i][1], side=sd, d=lam.shape[0])
            for c in NULL_CUTS:
                Vs = V[:, lam >= c * lam[-1]]
                r[f"dimS_{c:g}"] = Vs.shape[1]
                for v, X in keep[i].items():
                    X = X[si].to(dev).float()
                    Xr = X if sd == "A" else X.T                              # rows x d
                    par = (Xr @ Vs).square().sum()
                    r[f"{v}_perp_{c:g}"] = (1 - par / Xr.square().sum()).item()
            null.append(r)
            del V, lam
        torch.cuda.empty_cache()
    log(event="null_done", n=len(null))

    # ── check: the optimizer's own step from the stored state, zero gradient ──
    chk = None
    if not a.no_check:
        with torch.no_grad():
            P0 = [p.detach().clone() for p in params]
            for p in params:
                p.grad = torch.zeros_like(p)
            opt.step()
            cs = []
            for i in range(n):
                for si in (0, 1):
                    cs.append((i, si, P0[2 * i + si].float() - params[2 * i + si].detach().float()))
        cos_list = []
        # rebuild today's per-pair steps with the pre-step operators (the step reads the metric before updating it)
        with torch.no_grad():
            dmap = {(i, si): dd for i, si, dd in cs}
            for g in ops:
                idx = list(g)
                Aw = torch.stack([P0[2 * i].float() for i in idx])
                Bw = torch.stack([P0[2 * i + 1].float() for i in idx])
                MA = torch.stack([S[i]["m_A"] for i in idx]).float()   # post-step state: m <- b1 m (zero grad)
                MB = torch.stack([S[i]["m_B"] for i in idx]).float()
                pA, pB = opt._polar_pair(fwdA(g, MA), fwdB(g, MB))
                dA, dB, _, _ = merged_fro_step(Aw, Bw, unA(g, pA), unB(g, pB), 1.0, opt.cw_merged_lora_scale,
                                               opt.lora_plus_multiplier, MERGED_FRO_FLOOR_FRAC)
                for j, i in enumerate(idx):
                    for si, X in ((0, -dA[j]), (1, -dB[j])):
                        Y = dmap[(i, si)]
                        cos_list.append((X * Y).sum().div(X.norm() * Y.norm().clamp_min(1e-30)).item())
        chk = dict(min_cos=min(cos_list), median_cos=sorted(cos_list)[len(cos_list) // 2])
        log(event="check", **chk)

    res = dict(ckpt=a.ckpt, step=step, command=cmd, args=vars(a), n_g=a.n_g, pairs=out, null=null, check=chk,
               git=os.popen("git rev-parse HEAD").read().strip())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    log(event="done", out=a.out)


if __name__ == "__main__":
    main()

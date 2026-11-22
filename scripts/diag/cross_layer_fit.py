"""Is there cross-LAYER structure in the factor-gradient second moments that a cross-layer preconditioner could use?

TRUTH (as scripts/diag/cross_block_fit.py, one-sided estimator target C = I): per side, the B128 factor gradient as a
(d x r) matrix, g = g_B (output side, d_out x r) or g = g_Aᵀ (input side, d_in x r); a stack of members g = [g_1; g_2;
...] (Σd x r) has the truth T = E[g gᵀ]/r at the frozen checkpoint, estimated from M microbatch gradients by
dside_kl_fit.ustat_T (cross_block_fit.gpu_pass hooks, spec = members below). One stack per layer pair (L, L+1):
    q_A, gate_A (input side: d_in = 2048, read the normed residual), o_B, down_B (output side: d_out = 2048, write the
    residual), each at layers L and L+1 (8 x 2048 = 16384).
NORMALIZATION. Each member block is scaled by its own λ_max (a block-diagonal congruence, which leaves every quantity
below unchanged except through the damping), then T̃ = T_n + δI (δ = 1e-4): the per-module damping of the recipe.

CASES (pairs of members (a, b), each 2048-dim):
 (a) same module, same side, adjacent layers: q_A(L)|q_A(L+1), gate_A, o_B, down_B.
 (b) writer -> reader through the residual: o_B(L), down_B(L) vs q_A(L+1), gate_A(L+1) (and o_B(L) -> gate_A(L),
     the same-layer attention -> MLP read, as a within-layer reference).
 (c) metric reuse across layers: does T̃(L) serve as a metric for T̃(L+1), same module and side?

MEASURES.
 I(a,b) = KL(T̃_ab ‖ blockdiag(c_a T̃_aa, c_b T̃_bb)) at the best per-block scales (nlalib.spd.gaussian_kl_block_scaled):
          the cross information of the joint (r-contracted, Kronecker Σ⊗I_r) truth. The multi-information identity
          KL(T̃‖diag T̃) = I + KL(T̃_aa‖diag) + KL(T̃_bb‖diag) holds at fixed scales.
 I_db   = 2 I(M) - mean over halves of I(M/2) (1/M estimation bias removed; halves = even / odd microbatches).
 cross_share = I_db / KL(T̃_ab ‖ diag T̃_ab): the share of the joint's total dependence that is cross-member.
 Thresholds stated up front: cross_share < 0.1 -> nothing to build; > 0.3 -> worth building.
 CAVEAT: the joint above contracts the r index of two DIFFERENT LoRA pairs, whose rank coordinates have no shared
 meaning. A cross-member Kronecker preconditioner on the current factors sees exactly this, but structure in vec(g)
 that a rank rotation would align is invisible to it. Rotation-invariant check: RV coefficient of the centered
 per-microbatch Gram matrices, RV = tr(K̄_a K̄_b) / sqrt(tr K̄_a² tr K̄_b²) (K_a[i,i'] = <g_a,i, g_a,i'>, K̄ = HKH),
 against a null that pairs microbatch i of a with microbatch i+32 (next B128 draw) of b.
 Metric similarity / reuse (cases b, c): for target t and source s (both 2048):
    kl_reuse = KL(T̃_t ‖ c T̃_s) best scale; kl_diag = KL(T̃_t ‖ diag T̃_t); kl_corr = KL(T̃_t ‖ D_t^1/2 R_s D_t^1/2)
    (own diagonal, borrowed correlation R_s = D_s^-1/2 T̃_s D_s^-1/2); kl_nys = KL(T̃_t ‖ the recipe's own metric of t);
    kl_split = KL(T̃_t,0 ‖ T̃_t,1) (t's own metric from independent half data, at M/2; the reuse ceiling).
    closed(X) = 1 - kl_X / kl_diag (> 0: beats t's own diagonal). Debiased variants: X_db = 2 X(M) - mean_h X_h(M/2),
    with source and target from the same half h.

Usage (GPU gather, one data block):
  python scripts/diag/cross_layer_fit.py --ckpt <ckpt> --pairs 3,11 --n_draws 24 --data_offset 300000 --acc_out <.pt>
Score (merges blocks):
  python scripts/diag/cross_layer_fit.py --score <a.pt>,<b.pt> --check_ref <dside a.pt>,<dside b.pt> --out <json>
  python scripts/diag/cross_layer_fit.py --summarize results/cross_layer_fit
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from cross_block_fit import gpu_pass  # noqa: E402
from dside_kl_fit import ustat_T  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402
from metric_vs_truth import used_dense  # noqa: E402
from structure_kl import logdet  # noqa: E402

from lora_playground.spectral import lambda_max_power_iter_psd_batched  # noqa: E402
from nlalib.spd import gaussian_kl_block_scaled  # noqa: E402

SIDES = (("q_proj", "A"), ("gate_proj", "A"), ("o_proj", "B"), ("down_proj", "B"))
SHIFT = 32          # RV null: microbatch i of a against microbatch i + SHIFT of b (the next B128 draw)


def short(mod, side):
    return mod.split("_")[0] + "_" + side


def spec_for(pairs):
    return {f"{L}-{L + 1}": [(LL, m, s) for LL in (L, L + 1) for m, s in SIDES] for L in pairs}


def case_pairs(L):
    """[(case, label, a, b)] with members as (layer, short name)."""
    out = []
    for m, s in SIDES:
        n = short(m, s)
        out.append(("a", f"{n}({L})|{n}({L + 1})", (L, n), (L + 1, n)))
    for w in ("o_B", "down_B"):
        for rd in ("q_A", "gate_A"):
            out.append(("b", f"{w}({L})->{rd}({L + 1})", (L, w), (L + 1, rd)))
    out.append(("b0", f"o_B({L})->gate_A({L})", (L, "o_B"), (L, "gate_A")))
    return out


def reuse_pairs(L):
    """[(case, label, target, source)]."""
    out = [("c", f"{short(m, s)}: {L} for {L + 1}", (L + 1, short(m, s)), (L, short(m, s))) for m, s in SIDES]
    for w in ("o_B", "down_B"):
        for rd in ("q_A", "gate_A"):
            out.append(("b", f"{rd}({L + 1}) from {w}({L})", (L + 1, rd), (L, w)))
            out.append(("b", f"{w}({L}) from {rd}({L + 1})", (L, w), (L + 1, rd)))
    return out


# ── scoring (CPU-testable) ─────────────────────────────────────────────────────

def lam_max(X):
    lam, _ = lambda_max_power_iter_psd_batched(0.5 * (X + X.T).unsqueeze(0), n_iters=30)
    return lam.clamp_min(1e-300).reshape(())


def normalize(T, sizes, lams=None):
    """Scale block b of T by 1/sqrt(λ_b λ_b') (each diagonal block to λ_max = 1); returns (T_n, lams)."""
    if lams is None:
        o, lams = 0, []
        for d in sizes:
            lams.append(lam_max(T[o:o + d, o:o + d]))
            o += d
    s = torch.cat([torch.full((d,), 1.0, dtype=T.dtype, device=T.device) / lam.sqrt() for d, lam in zip(sizes, lams)])
    return s[:, None] * T * s[None, :], lams


def dampn(Tn, delta):
    return 0.5 * (Tn + Tn.T) + delta * torch.eye(Tn.shape[0], dtype=Tn.dtype, device=Tn.device)


def cross_info(Tt, sizes):
    """KL(T̃‖blockdiag) at best per-block scales, and KL(T̃‖diag T̃) at the best scale."""
    ld = logdet(Tt)
    o, B = 0, []
    for d in sizes:
        B.append(Tt[o:o + d, o:o + d])
        o += d
    return gaussian_kl_block_scaled(Tt, B, sizes, ld), kl_best_scale(Tt, torch.diag(Tt.diagonal()), ld)


def corr_borrow(Tt_t, Tt_s):
    """D_t^1/2 R_s D_t^1/2: target's own diagonal with the source's correlation."""
    ds = Tt_s.diagonal().rsqrt()
    R = ds[:, None] * Tt_s * ds[None, :]
    dt = Tt_t.diagonal().sqrt()
    return dt[:, None] * R * dt[None, :]


def reuse_scores(Tt, Ts, nys=None):
    """Target Tt, source Ts (damped). kl at best scale of: Ts, own diag, own-diag x borrowed corr, nys."""
    ld = logdet(Tt)
    out = dict(kl_reuse=kl_best_scale(Tt, Ts, ld), kl_diag=kl_best_scale(Tt, torch.diag(Tt.diagonal()), ld),
               kl_corr=kl_best_scale(Tt, corr_borrow(Tt, Ts), ld))
    if nys is not None:
        out["kl_nys"] = kl_best_scale(Tt, nys, ld)
    return out


def hsic_u(K, L):
    """Unbiased HSIC U-statistic (Song et al. 2012) of two n x n Grams: an unbiased estimate of ‖Cov(x, y)‖_F² for
    linear kernels, invariant to a constant shift of either feature map."""
    n = K.shape[0]
    K, L = K - torch.diag(K.diagonal()), L - torch.diag(L.diagonal())
    o = torch.ones(n, dtype=K.dtype, device=K.device)
    return ((K * L).sum() + (o @ K @ o) * (o @ L @ o) / ((n - 1) * (n - 2))
            - 2 / (n - 2) * (o @ K @ (L @ o))) / (n * (n - 3))


def rv(Ka, Kb, shift=0, cos=False, offdiag=False):
    """RV coefficient of centered Grams; shift > 0 pairs microbatch i of a with i + shift of b (null).
    cos: unit-normalize each microbatch gradient first (K -> D^-1/2 K D^-1/2), removing the per-microbatch gradient
    scale shared by all modules. offdiag: unbiased linear CKA (HSIC U-statistic on zero-diagonal Grams); in high
    dimension the near-orthogonal g_i make every centered Gram ≈ c I, so the plain RV is ≈ 1 even for independent members."""
    if cos:
        Ka = Ka / Ka.diagonal().sqrt()[:, None] / Ka.diagonal().sqrt()[None, :]
        Kb = Kb / Kb.diagonal().sqrt()[:, None] / Kb.diagonal().sqrt()[None, :]
    if shift:
        p = torch.roll(torch.arange(Kb.shape[0]), -shift)
        Kb = Kb[p][:, p]
    n = Ka.shape[0]
    if offdiag:     # unbiased HSIC U-statistic (Song et al. 2012) on zero-diagonal Grams -> unbiased linear CKA
        return (hsic_u(Ka, Kb) / (hsic_u(Ka, Ka) * hsic_u(Kb, Kb)).sqrt()).item()
    H = torch.eye(n, dtype=Ka.dtype) - 1.0 / n
    A, B = H @ Ka @ H, H @ Kb @ H
    return ((A * B).sum() / ((A * A).sum() * (B * B).sum()).sqrt()).item()


RV_MODES = {"rv": {}, "rvm": dict(offdiag=True), "rvc": dict(cos=True, offdiag=True)}


def score_stack(H, S, Hh, Sh, M, accum, r, delta, members, used=None, grams=None):
    """H, S: summed accumulators (S: Σd x r); Hh, Sh: per-half lists. members: [(L, short name, d)].
    Returns rows for cases a/b (cross information) and b/c (metric reuse)."""
    sizes = [d for _, _, d in members]
    names = [(L, n) for L, n, _ in members]
    off = {nm: sum(sizes[:j]) for j, nm in enumerate(names)}
    dim = dict(zip(names, sizes))
    m_h = [(M + 1) // 2, M // 2]
    T = ustat_T(H, S.T, M, accum, r)
    Tn, lams = normalize(T, sizes)
    Th = [normalize(ustat_T(Hh[h], Sh[h].T, m_h[h], accum, r), sizes, lams)[0] for h in (0, 1)]

    def sub(X, nms):
        idx = torch.cat([torch.arange(off[n], off[n] + dim[n], device=X.device) for n in nms])
        return dampn(X[idx][:, idx], delta)

    L0 = members[0][0]
    rows = []
    for case, label, a, b in case_pairs(L0):
        I, kd = cross_info(sub(Tn, [a, b]), [dim[a], dim[b]])
        hs = [cross_info(sub(X, [a, b]), [dim[a], dim[b]]) for X in Th]
        I_db = 2 * I - (hs[0][0] + hs[1][0]) / 2
        kd_db = 2 * kd - (hs[0][1] + hs[1][1]) / 2
        row = dict(kind="cross", case=case, label=label, I=I, I_half=[x[0] for x in hs], I_db=I_db, kl_diag=kd,
                   kl_diag_db=kd_db, cross_share=I_db / kd_db)
        if grams is not None:
            Ka, Kb = grams[a], grams[b]
            row.update(rv=rv(Ka, Kb), rv_null=rv(Ka, Kb, SHIFT))
        rows.append(row)
    for case, label, t, s in reuse_pairs(L0):
        Tt, Ts = sub(Tn, [t]), sub(Tn, [s])
        nys = used.get(t) if used else None
        full = reuse_scores(Tt, Ts, nys)
        half = [reuse_scores(sub(X, [t]), sub(X, [s])) for X in Th]
        db = {k: 2 * full[k] - (half[0][k] + half[1][k]) / 2 for k in ("kl_reuse", "kl_diag", "kl_corr")}
        A0, A1 = sub(Th[0], [t]), sub(Th[1], [t])
        split = 0.5 * (kl_best_scale(A0, A1, logdet(A1)) + kl_best_scale(A1, A0, logdet(A0)))
        kd_half = (half[0]["kl_diag"] + half[1]["kl_diag"]) / 2
        row = dict(kind="reuse", case=case, label=label, **full, half=half,
                   **{k + "_db": v for k, v in db.items()}, kl_split=split, kl_diag_half=kd_half)
        row["closed_reuse"] = 1 - full["kl_reuse"] / full["kl_diag"]
        row["closed_corr"] = 1 - full["kl_corr"] / full["kl_diag"]
        row["closed_reuse_db"] = 1 - db["kl_reuse"] / db["kl_diag"]
        row["closed_corr_db"] = 1 - db["kl_corr"] / db["kl_diag"]
        row["closed_split_half"] = 1 - split / kd_half          # own metric from independent data, at M/2
        if "kl_nys" in full:
            row["closed_nys"] = 1 - full["kl_nys"] / full["kl_diag"]
        rows.append(row)
    return rows


# ── driver ─────────────────────────────────────────────────────────────────────

def merge_blocks(pays):
    p0 = pays[0]
    for p in pays[1:]:
        assert p["meta"]["step"] == p0["meta"]["step"] and p["meta"]["data_start"] != p0["meta"]["data_start"]
        assert p["meta"]["members"] == p0["meta"]["members"]
        assert all(p["meta"]["M"] % 2 == 0 for p in pays)       # parity halves pool across blocks
    meta = dict(p0["meta"])
    meta["M"] = sum(p["meta"]["M"] for p in pays)
    meta["N"] = sum(p["meta"]["N"] for p in pays)
    meta["data_start"] = [p["meta"]["data_start"] for p in pays]
    meta["hook_relerr"] = max(p["meta"]["hook_relerr"] for p in pays)
    acc = {k: sum(p["acc"][k].float() for p in pays) for k in p0["acc"]}
    grams = [p.get("gram") for p in pays]
    return dict(meta=meta, acc=acc, used=p0["used"], grams=grams)


def check_against(pays, ref_files, dev):
    """Layer-L / L' member blocks of each block's H (H0 + H1) vs dside_kl_fit's HA / HB on the same rows."""
    from dside_kl_fit import merge  # noqa: F401  (same file format)
    worst, n = 0.0, 0
    for p, f in zip(pays, ref_files.split(",")):
        ref = torch.load(f, weights_only=False, mmap=True)
        assert ref["meta"]["data_start"] == p["meta"]["data_start"], (f, ref["meta"]["data_start"])
        for gk, mem in p["meta"]["members"].items():
            o = 0
            for L, mod, side, i, d in mem:
                k0 = f"{i}|H{side}0"
                if k0 in ref["acc"]:
                    R = (ref["acc"][k0] + ref["acc"][f"{i}|H{side}1"]).to(dev).float()
                    H = (p["acc"][f"{gk}|H0"][o:o + d, o:o + d] + p["acc"][f"{gk}|H1"][o:o + d, o:o + d]).to(dev)
                    worst = max(worst, ((H - R).norm() / R.norm()).item())
                    n += 1
                o += d
    return worst, n


def score(a, t0):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pays = [torch.load(f, weights_only=False, mmap=True) for f in a.score.split(",")]
    relerr = check_against(pays, a.check_ref, dev) if a.check_ref else None
    print(json.dumps({"event": "check", "member_blocks_vs_dside": relerr, "sec": time.time() - t0}), flush=True)
    pay = merge_blocks(pays)
    meta = pay["meta"]
    M, accum, r, delta = meta["M"], meta["accum"], meta["lora_r"], meta["delta"]
    rows = []
    for gk, mem in meta["members"].items():
        members = [(L, short(mod, side), d) for L, mod, side, i, d in mem]
        get = lambda k: pay["acc"][f"{gk}|{k}"].to(dev).double()
        H0, H1, S0, S1 = get("H0"), get("H1"), get("S0"), get("S1")
        used = {}
        for L, mod, side, i, d in mem:
            D, U, K = (None if x is None else x.to(dev).double() for x in pay["used"][f"{i}|{side}"])
            used[(L, short(mod, side))] = used_dense(D, U, K)
        grams = None
        if all(g is not None for g in pay["grams"]):
            grams = {}
            for L, mod, side, i, d in mem:      # RV per data block, averaged at the row level below
                grams[(L, short(mod, side))] = [g[f"{gk}|{L}|{mod}|{side}"].double() for g in pay["grams"]]
        res = score_stack(H0 + H1, S0 + S1, [H0, H1], [S0, S1], M, accum, r, delta, members, used, None)
        if grams is not None:
            for row in res:
                if row["kind"] != "cross":
                    continue
                a_, b_ = [x for c, lab, *x in case_pairs(members[0][0]) if lab == row["label"]][0]
                for nm, kw in RV_MODES.items():     # per data block, averaged over blocks
                    v = [rv(Ka, Kb, **kw) for Ka, Kb in zip(grams[a_], grams[b_])]
                    vn = [rv(Ka, Kb, SHIFT, **kw) for Ka, Kb in zip(grams[a_], grams[b_])]
                    row.update({nm: sum(v) / len(v), nm + "_null": sum(vn) / len(vn)})
        for row in res:
            row.update(step=meta["step"], stack=gk, M=M)
            print(json.dumps({k: v for k, v in row.items() if k != "half"}), flush=True)
        rows += res
        del H0, H1, S0, S1
        torch.cuda.empty_cache()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    meta_out = {k: v for k, v in meta.items()}
    json.dump(dict(args=vars(a), meta=meta_out, member_blocks_vs_dside=relerr, git_commit=commit,
                   seconds=time.time() - t0, rows=rows), open(a.out, "w"), indent=1)


def summarize(d):
    W = []
    w = W.append
    w("DEFINITIONS (scripts/diag/cross_layer_fit.py). Per side the B128 factor gradient as a (2048 x r) matrix: g_B "
      "(output side) or g_Aᵀ (input side). For two members a, b the joint truth T = E[g gᵀ]/r over the stack [g_a; g_b] "
      "(4096 x 4096; r index contracted, as cross_block_fit), each member block scaled to λ_max = 1, then + δI (δ = 1e-4). "
      "I = KL(T̃‖blockdiag) at best per-block scales = the cross information a joint Kronecker (Σ⊗I_r) metric adds "
      "over separate per-member metrics. I_db = 2 I(M) - mean I(M/2) (1/M bias removed; halves = even/odd microbatches). "
      "share = I_db / KL_db(T̃‖diag T̃) (fraction of the joint's total dependence that is cross-member). "
      "RV = rotation-invariant dependence of the per-microbatch vec(g_a), vec(g_b) (centered Gram RV coefficient, "
      "per data block of 768 microbatches, averaged); RVm = unbiased linear CKA (HSIC U-statistic on zero-diagonal Grams, "
      "Song et al. 2012; the plain RV is ≈ 1 for any two high-dimensional members, since near-orthogonal g_i make each "
      "centered Gram ≈ cI); "
      "RVc = RVm on unit-normalized g_i (removes the per-microbatch gradient scale every module shares); X0 = the same "
      "statistic with microbatch i of a paired with microbatch i+32 of b (next B128 draw: different data, the null).")
    w("Metric reuse (target t, source s): closed(X) = 1 - KL(T̃_t‖X)/KL(T̃_t‖diag T̃_t), best scale; reuse X = T̃_s; corr "
      "X = D_t^1/2 R_s D_t^1/2 (own diagonal, source correlation); nys = the recipe's own Nystrom metric of t; split = t's "
      "own metric from the other half of the data (at M/2: the ceiling any reuse can approach). _db: each KL debiased "
      "as 2 KL(M) - mean KL(M/2), source and target from the same half.")
    w("Thresholds stated up front: share (cross information) < 0.1 -> nothing to build; > 0.3 -> worth building. "
      "Reuse: closed_db > 0 means the borrowed metric beats the target's own diagonal.")
    w("Run: mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128 task_1 (lr 0.20), Llama-3.2-1B r256 OpenMath; "
      "layer pairs (3,4), (11,12).")
    files = sorted(glob.glob(os.path.join(d, "step[0-9]*.json")), key=lambda f: int(re.findall(r"\d+", f)[-1]))
    R = [json.load(open(f)) for f in files]
    for r in R:
        m = r["meta"]
        w(f"  step {m['step']}: M = {m['M']} microbatches ({m['N']} B128, rows from {m['data_start']}), hook-sum vs "
          f".grad {m['hook_relerr']:.1e}, layer-3/11 member blocks vs dside_kl_fit H (relerr, n) "
          f"{r['member_blocks_vs_dside']}, git {r['git_commit'][:8]}")
    w("")
    w("TABLE 1 (HEADLINE, cases a and b). Cross information between two 2048-dim members.")
    w(f"{'step':>5} {'case':>4} {'pair':>26} | {'I':>7} {'I(M/2)':>15} {'I_db':>7} {'KLdiag_db':>9} {'share':>7} | "
      + " ".join(f"{c:>6}" for c in ("RV", "RV0", "RVm", "RVm0", "RVc", "RVc0")))
    for r in R:
        for x in r["rows"]:
            if x["kind"] != "cross":
                continue
            w(f"{x['step']:>5} {x['case']:>4} {x['label']:>26} | {x['I']:7.2f} {x['I_half'][0]:7.2f}/{x['I_half'][1]:7.2f} "
              f"{x['I_db']:7.2f} {x['kl_diag_db']:9.1f} {x['cross_share']:7.4f} | "
              + " ".join(f"{x.get(k, float('nan')):6.3f}" for m in RV_MODES for k in (m, m + "_null")))
    w("")
    w("TABLE 2 (cases b and c). Metric reuse: closed(X) for target t from source s; KL(T̃_t‖diag) in nats.")
    w(f"{'step':>5} {'case':>4} {'target from source':>28} | {'KLdiag':>7} {'reuse':>7} {'reuse_db':>8} {'corr':>7} "
      f"{'corr_db':>8} | {'nys':>6} {'split':>6}")
    for r in R:
        for x in r["rows"]:
            if x["kind"] != "reuse":
                continue
            w(f"{x['step']:>5} {x['case']:>4} {x['label']:>28} | {x['kl_diag']:7.1f} {x['closed_reuse']:7.3f} "
              f"{x['closed_reuse_db']:8.3f} {x['closed_corr']:7.3f} {x['closed_corr_db']:8.3f} | "
              f"{x.get('closed_nys', float('nan')):6.3f} {x['closed_split_half']:6.3f}")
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
    ap.add_argument("--keep_gram", type=int, default=768)
    ap.add_argument("--acc_out", default="")
    ap.add_argument("--score", default="", help="comma list of gathered blocks (disjoint data rows) to merge and score")
    ap.add_argument("--check_ref", default="", help="dside_kl_fit accumulators on the same rows, one per block")
    ap.add_argument("--out")
    ap.add_argument("--summarize", default="")
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    t0 = time.time()
    if a.score:
        return score(a, t0)
    spec = spec_for([int(x) for x in a.pairs.split(",")])
    pay = gpu_pass(a, t0, spec=spec, keep_gram=a.keep_gram)
    print(json.dumps({"event": "gathered", "M": pay["meta"]["M"], "out": a.acc_out, "sec": time.time() - t0}),
          flush=True)


if __name__ == "__main__":
    main()

"""One gradient sample, two questions, at one checkpoint (one model load).

Shared sample (as kron_headroom.py): the checkpoint's adapters frozen, N = n_fit + n_eval minibatch gradients
G_s (d_out x d_in) of the BASE weights of a few layers, each the mean over batch_size * grad_accum_steps sequences
(the training step's gradient), plus the input mean μ = mean over tokens of each module's input x (d_in), from a
forward pre-hook on the base layer during the same passes. Factor gradients g_A,s = s Bᵀ G_s (r x d_in) and
g_B,s = s G_s Aᵀ (d_out x r), s = alpha / r.

Part 1 (--out_part1): does a rank-1 term along μ recover the diagonal Kronecker fit's lost NLL?
  Held-out Gaussian NLL (nats/entry) of Q ⊗ P (kron_headroom.py), at each δ:
    diag_obs, diag_full, dense_full     as kron_headroom.py (diag_trained too when the ckpt carries P, Q)
    q:<m>  P = diag_full's P (damped, fixed), Q = model m of kron_headroom.side_variants on
           S_Q = (1/(N d_out)) Σ Gᵀ P̃⁻¹ G:  diag, dense, rk{1,4,16,64}, top1, mu
    p:<m>  the mirror: Q = diag_full's Q fixed, P = model m on S_P (no mu model on this side)
  Geometry: κ of mu/top1; cos² of u_μ = D^{-1/2}μ/‖·‖ with the top eigvec of D^{-1/2} S_Q D^{-1/2}
  (D = diag S_Q), and with the top eigvec of D_f^{-1/2} Q_dense D_f^{-1/2} (Q_dense = dense_full's Q, D_f its diagonal).

Part 2 (--out_part2): momentum energies vs the KL-fitted diagonal. For the A side (columns j of g_A, d_in) and the
B side (rows i of g_B, d_out), with q a reference diagonal (Q / P carried by the optimizer when present; the
diag_obs fixed point at the run's δ always):
  e_j          = ‖m[:, j]‖², m the checkpoint's momentum (PoLoRA m_A / m_B, DiMuon `momentum`)
  Eg2_j        = mean_s ‖g_sj‖²;  trcov_j = tr cov_s(g_sj) (N-1 normalised);  kl_j = (1/r) mean_s g_sjᵀ C⁻¹ g_sj
                 with C = C_B = Bᵀ P̃ B (A side) / C_A = A Q̃ Aᵀ (B side), damped, P̃/Q̃ from diag_obs
  (a) K_j = cov(g_j)/tr cov(g_j); K̄ = mean_j K_j. Split-half debiased cosine
        c_j = ½(⟨K_j¹,K̄²⟩ + ⟨K_j²,K̄¹⟩) / sqrt(⟨K_j¹,K_j²⟩ ⟨K̄¹,K̄²⟩)   (halves ¹,² of the N samples)
      (each ⟨·,·⟩ across independent halves, so sampling noise does not inflate the norms; 1 under
      cov(g_j) ∝ one K). PR_j = tr_j¹ tr_j² / ⟨cov_j¹, cov_j²⟩ (participation ratio, debiased); PR(K̄).
      R² of log trcov_j on log q_j.  corr / Spearman of log kl_j vs log Eg2_j.
  (b) signal fraction sf_j = (‖ḡ_j‖² - trcov_j/N) / Eg2_j; Spearman(sf_j, q_j); top-1 energy share of
      Ḡ diag(q)^{-1/2} (Ḡ the r x d sample mean), against the same for one centred sample / sqrt(N).
  (c) log e_j on log q_j: slope, corr, residual variance. Predicted noise variance of log e_j from an EMA of
      independent steps with this sample's mean a_j and covariance cov_j: c = (1-β)/(1+β),
        E e_j = ‖a_j‖² + c trcov_j,  Var e_j = 2c² tr(cov_j²) + 4c a_jᵀ cov_j a_j,
      Var log e_j ≈ trigamma(ν_j/2), ν_j = 2 (E e_j)² / Var e_j  (Satterthwaite);  pure-noise reference
      trigamma(PR(K̄)/2) and 2/PR(K̄).  Also corr / residual variance of log e_j on log E e_j.

Scales (--scales; scale_stats docstring): per-coordinate input second moment σ_j² = E[x_j²] (forward hook on the
base layer, all tokens and loss tokens), output-gradient second moment E[δ_i²] (tensor hook on the base layer's
output), their ‖δ‖²- / ‖x‖²-weighted versions, the split-half mean energy u_j = ā¹_j·ā²_j, and K̄ vs C_B / C_A.
  python scripts/diag/kron_mu_momentum.py --ckpt <ckpt_dir> --tag <tag> --no-part1 --scales \
      --out_part2 results/momentum_energy/scales_<tag>.json        (worker .tmp_launch/kron_mu_scales.sh)

Regenerate (one process per checkpoint; worker .tmp_launch/kron_mu_momentum.sh):
  python scripts/diag/kron_mu_momentum.py --ckpt <ckpt_dir> --tag <tag> [--part1] \
      --out_part1 results/kron_headroom/mu_rank1_<tag>.json --out_part2 results/momentum_energy/assumptions_<tag>.json
Summary: python scripts/diag/kron_mu_momentum_summary.py
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from kron_headroom import (Factor, ckpt_cfg, collect, damp, fit_full, fit_obs, nll,  # noqa: E402
                           side_moment, side_variants)
from lora_playground.checkpoint import load_optimizer_payload  # noqa: E402
from lora_playground.data import PackingCollator  # noqa: E402
from lora_playground.training_kernel import build_peft_model  # noqa: E402
from lora_playground.utils import collect_lora_pairs_named  # noqa: E402


def ckpt_cfg_any(ckpt):
    """kron_headroom.ckpt_cfg, with precond_delta optional (DiMuon runs have none)."""
    cmd = json.load(open(os.path.join(ckpt, "meta.json")))["cfg_snapshot"]["command"]
    get = lambda k, d=None: (re.search(rf"--{k} (\S+)", cmd).group(1) if re.search(rf"--{k} (\S+)", cmd) else d)
    return dict(command=cmd, optimizer=get("optimizer"), model_name=get("model_name"), data_dir=get("data_dir"),
                lora_r=int(get("lora_r")), lora_alpha=int(get("lora_alpha")),
                max_seq_length=int(get("max_seq_length")), batch_size=int(get("batch_size")),
                grad_accum_steps=int(get("grad_accum_steps")), precond_delta=float(get("precond_delta", "1e-4")),
                beta1=float(get("beta1", "0.9")))


def spearman(x, y):
    rx = x.argsort().argsort().double()
    ry = y.argsort().argsort().double()
    return float(torch.corrcoef(torch.stack([rx, ry]))[0, 1])


def ols(x, y):
    """y = b x + c; returns slope, corr, residual variance, var(y)."""
    xc, yc = x - x.mean(), y - y.mean()
    b = (xc * yc).sum() / (xc * xc).sum()
    res = yc - b * xc
    return dict(slope=float(b), corr=float((xc * yc).sum() / (xc.norm() * yc.norm())),
                resid_var=float(res.var()), var_y=float(yc.var()), power=float((xc * yc).sum() / (yc * yc).sum()))


def col_stats(X, m, qrefs, Cinv, beta, chunk=512):
    """X: (N, r, d) per-sample factor gradients, columns are the d coordinates. m: (r, d) momentum."""
    N, r, d = X.shape
    h = N // 2
    X = X.double()
    mean = X.mean(0)
    Y = X - mean
    Eg2 = (X * X).sum(1).mean(0)
    trcov = (Y * Y).sum(1).sum(0) / (N - 1)
    kl = torch.einsum("srd,rk,skd->d", X, Cinv.double(), X) / (N * r)
    mean2_deb = (mean * mean).sum(0) - trcov / N
    sf = mean2_deb / Eg2
    halves = []
    for sl in (slice(0, h), slice(h, 2 * h)):
        Xh = X[sl]
        Yh = Xh - Xh.mean(0)
        th = (Yh * Yh).sum(1).sum(0) / (h - 1)
        Z = Yh / (th * (h - 1) * d).sqrt()
        Kbar = torch.einsum("srd,skd->rk", Z, Z)
        halves.append((Yh, th, Kbar))
    (Y1, t1, K1), (Y2, t2, K2) = halves
    inner12 = torch.empty(d, dtype=torch.float64, device=X.device)
    for c0 in range(0, d, chunk):
        sl = slice(c0, min(d, c0 + chunk))
        G12 = torch.einsum("srd,trd->std", Y1[:, :, sl], Y2[:, :, sl])
        inner12[sl] = (G12 * G12).sum((0, 1)) / ((h - 1) ** 2)
    tr_cov2 = inner12  # tr(cov_j²) estimated across independent halves
    a1 = torch.einsum("srd,rk,skd->d", Y1, K2, Y1) / ((h - 1) * t1)
    a2 = torch.einsum("srd,rk,skd->d", Y2, K1, Y2) / ((h - 1) * t2)
    KK = (K1 * K2).sum()
    kj = inner12 / (t1 * t2)
    cj = 0.5 * (a1 + a2) / (kj.clamp_min(1e-300) * KK).sqrt()
    cj = torch.where(kj > 0, cj, torch.full_like(cj, float("nan")))
    PRj = torch.where(kj > 0, 1.0 / kj, torch.full_like(kj, float("nan")))
    Kfull = 0.5 * (K1 + K2)
    PRbar = float(Kfull.trace() ** 2 / (Kfull * Kfull).sum())
    PRbar_deb = float(1.0 / KK)  # tr K̄ = 1 per half: 1 / <K̄¹, K̄²>
    # (b) mean structure
    out = dict(N=N, r=r, d=d, PR_Kbar=PRbar, PR_Kbar_split=PRbar_deb,
               c_median=float(cj.nanmedian()), c_q10=float(torch.nanquantile(cj.float(), 0.1)),
               c_q90=float(torch.nanquantile(cj.float(), 0.9)), c_nan_frac=float(cj.isnan().double().mean()),
               PRj_median=float(PRj.nanmedian()),
               sf_median=float(sf.median()), sf_q10=float(sf.quantile(0.1)), sf_q90=float(sf.quantile(0.9)),
               kl_vs_Eg2=ols(Eg2.log(), kl.log()), kl_vs_Eg2_spearman=spearman(kl, Eg2),
               trcov_vs_Eg2_corr=ols(Eg2.log(), trcov.log())["corr"])
    # (c) momentum
    m = m.double()
    e = (m * m).sum(0)
    cema = (1 - beta) / (1 + beta)
    a2n = mean2_deb.clamp_min(0)
    aCa = (torch.einsum("srd,rd->sd", Y, mean) ** 2).sum(0) / (N - 1)
    Ee = a2n + cema * trcov
    Ve = 2 * cema ** 2 * tr_cov2.clamp_min(0) + 4 * cema * aCa
    nu = (2 * Ee ** 2 / Ve.clamp_min(1e-300)).clamp(1e-3, 1e8)
    pred_var = torch.special.polygamma(1, nu / 2)
    sfm = a2n / Ee
    out.update(e_vs_Ee=ols(Ee.log(), e.log()), pred_var_log_e_mean=float(pred_var.mean()),
               pred_var_log_e_median=float(pred_var.median()), nu_median=float(nu.median()),
               momentum_signal_frac_median=float(sfm.median()),
               pure_noise_trigamma=float(torch.special.polygamma(1, torch.tensor(PRbar_deb / 2, dtype=torch.float64))),
               pure_noise_2_over_PR=2.0 / PRbar_deb, ema_c=cema, ema_n_eff=(1 + beta) / (1 - beta))
    for name, q in qrefs.items():
        q = q.double().to(X.device)
        lq = q.log()
        r_e = ols(lq, e.log())
        out[f"e_vs_{name}"] = r_e
        out[f"trcov_vs_{name}_R2"] = ols(lq, trcov.log())["corr"] ** 2
        out[f"Eg2_vs_{name}_R2"] = ols(lq, Eg2.log())["corr"] ** 2
        out[f"kl_vs_{name}_R2"] = ols(lq, kl.log())["corr"] ** 2
        out[f"sf_vs_{name}_spearman"] = spearman(sf, q)
        out[f"var_log_{name}"] = float(lq.var())
        Mq = mean / q.sqrt()
        Yq = Y[0] / q.sqrt() / math.sqrt(N)
        sv = torch.linalg.svdvals(Mq)
        svn = torch.linalg.svdvals(Yq)
        out[f"mean_top1_share_{name}"] = float(sv[0] ** 2 / (sv ** 2).sum())
        out[f"noise_top1_share_{name}"] = float(svn[0] ** 2 / (svn ** 2).sum())
    out["var_log_e"] = float(e.log().var())
    return out


def _bins(key, nb):
    """Equal-count bins of the coordinates sorted by `key`; returns a list of index tensors."""
    return list(torch.argsort(key).chunk(nb))


def _fit(x, y):
    return ols(x, y) if (x.numel() > 2 and torch.isfinite(y).all()) else None


def scale_stats(X, q, scales, Cmats, nb=32):
    """Does one per-coordinate scale drive both the noise and the mean energy of the factor-gradient columns?
    X: (N, r, d) per-sample factor gradients (columns = coordinates). q: KL-fitted diagonal (d). scales: name ->
    per-coordinate scale (d), e.g. σ_j² = E[x_j²]. Cmats: name -> r x r matrix to compare with the pooled K̄.
      u_j = ā¹_j · ā²_j     (split-half product: unbiased for ‖a_j‖², a_j = E g_j; can be negative)
      per-coordinate fits (log-log, all coordinates) of q, tr cov, E‖g‖² on each scale;
      binned fits (nb equal-count bins by the scale) of mean u on the mean scale -- u is too noisy per coordinate;
      bins by q: var across bins of log ū, log σ̄², log(ū/σ̄²) (= log ū - log σ̄²), and log q̄;
      reliability of the per-coordinate mean direction: median over j of cos(ā¹_j, ā²_j);
      K̄ = mean_j cov(g_j)/tr cov(g_j) against each C: Frobenius cosine of the unit-trace matrices, and PR."""
    N, r, d = X.shape
    h = N // 2
    X = X.double()
    a1, a2 = X[:h].mean(0), X[h:2 * h].mean(0)
    u = (a1 * a2).sum(0)
    Y = X - X.mean(0)
    trcov = (Y * Y).sum(1).sum(0) / (N - 1)
    Eg2 = (X * X).sum(1).mean(0)
    q = q.double()
    out = dict(u_neg_frac=float((u <= 0).double().mean()),
               u_over_Eg2_median=float((u / Eg2).median()),
               mean_dir_split_cos_median=float(((a1 * a2).sum(0) / (a1.norm(dim=0) * a2.norm(dim=0))).median()))
    lq = q.log()
    qb = _bins(q, nb)
    qbar = torch.stack([q[i].mean() for i in qb]).log()
    ubar_q = torch.stack([u[i].mean() for i in qb])
    out["u_vs_q_binned"] = _fit(qbar, ubar_q.log()) if (ubar_q > 0).all() else None
    out["var_log_q_bins"] = float(qbar.var())
    out["var_log_u_bins_q"] = float(ubar_q.log().var()) if (ubar_q > 0).all() else float("nan")
    for name, sg in scales.items():
        sg = sg.double().clamp_min(1e-300)
        ls = sg.log()
        o = dict(q=_fit(ls, lq), trcov=_fit(ls, trcov.log()), Eg2=_fit(ls, Eg2.log()), var_log_scale=float(ls.var()))
        sb = _bins(sg, nb)
        sbar = torch.stack([sg[i].mean() for i in sb]).log()
        ub = torch.stack([u[i].mean() for i in sb])
        o["u_binned"] = _fit(sbar, ub.log()) if (ub > 0).all() else None
        o["q_binned"] = _fit(sbar, torch.stack([q[i].mean() for i in sb]).log())
        # bins by q: how much of the q-variation of ū is carried by σ̄² vs by the normalised energy ū/σ̄²
        sq = torch.stack([sg[i].mean() for i in qb]).log()
        o["qbins_var_log_scale"] = float(sq.var())
        if (ubar_q > 0).all():
            lr = ubar_q.log() - sq
            o["qbins_var_log_u_over_scale"] = float(lr.var())
            o["qbins_u_over_scale_vs_q"] = _fit(qbar, lr)
            o["qbins_scale_vs_q"] = _fit(qbar, sq)
        # the same decomposition for q itself: q/σ²
        o["q_over_scale_var_log"] = float((lq - ls).var())
        out[name] = o
    # K̄ vs C
    Z = Y / trcov.clamp_min(1e-300).sqrt()
    Kbar = torch.einsum("srd,skd->rk", Z, Z) / ((N - 1) * d)
    unit = lambda M: (0.5 * (M + M.T)).double() / (0.5 * (M + M.T)).double().trace()
    Kb = unit(Kbar)
    out["PR_Kbar"] = float(1.0 / (Kb * Kb).sum())
    for name, C in Cmats.items():
        Cn = unit(C)
        out[f"cos_Kbar_{name}"] = float((Kb * Cn).sum() / (Kb.norm() * Cn.norm()))
        out[f"PR_{name}"] = float(1.0 / (Cn * Cn).sum())
    return out


def rside_stats(X, e, F_halves, extra, beta):
    """r-side energies of the stored momentum vs K-FAC r-side factors.
    X: (N, r, d) per-sample factor gradients (A side: g_A; B side: g_Bᵀ), e: (r,) r-side momentum energies
    (A: row energies of M_A; B: column energies of M_B). F_halves: the two halves' token sums of the projected
    K-FAC factor (A: Σ_t (Bᵀδ_t)(Bᵀδ_t)ᵀ; B: Σ_t (A x_t)(A x_t)ᵀ). extra: name -> (r,) further references
    (diagonal K-FAC Bᵀ diag(E δ²) B / A diag(E x²) Aᵀ, factor norms).
    References also: K_sum = Σ_j cov(g_j) (r x r, pooled per-column covariance), K̄ = mean_j cov(g_j)/tr cov(g_j).
    Per reference: log-log OLS of e on it (corr, slope). Noise floor: predicted var of log e_k for one draw of an
    EMA of independent steps, columns treated independent: E e_k = Σ_j (u_jk + c v_jk), Var e_k = Σ_j (2c² v_jk² +
    4c u_jk v_jk), v_jk = var_s g_s,jk, u_jk = ā¹_jk ā²_jk, var log e_k ≈ trigamma(ν_k/2). Split-half reliability:
    corr of log diag between the two halves (F, K_sum)."""
    N, r, d = X.shape
    h = N // 2
    X = X.double()
    Y = X - X.mean(0)
    Ksum = torch.einsum("srd,skd->rk", Y, Y) / (N - 1)
    trj = (Y * Y).sum(1).sum(0) / (N - 1)
    Z = Y / trj.clamp_min(1e-300).sqrt()
    Kbar = torch.einsum("srd,skd->rk", Z, Z) / ((N - 1) * d)
    halves = []
    for sl in (slice(0, h), slice(h, 2 * h)):
        Yh = X[sl] - X[sl].mean(0)
        halves.append(torch.einsum("srd,skd->rk", Yh, Yh).diagonal() / (h - 1))
    F = F_halves[0] + F_halves[1]
    refs = dict(F_KFAC=F.diagonal(), Ksum=Ksum.diagonal(), Kbar=Kbar.diagonal(), **extra)
    le = e.clamp_min(1e-300).log()
    out = dict(r=r, var_log_e=float(le.var()))
    for k, v in refs.items():
        lv = v.double().clamp_min(1e-300).log()
        out[k] = ols(lv, le)
        out[k]["var_log_ref"] = float(lv.var())
    rel = lambda p, q: float(torch.corrcoef(torch.stack([p.clamp_min(1e-300).log(), q.clamp_min(1e-300).log()]))[0, 1])
    out["split_corr_F"] = rel(F_halves[0].diagonal(), F_halves[1].diagonal())
    out["split_corr_Ksum"] = rel(halves[0], halves[1])
    c = (1 - beta) / (1 + beta)
    a1, a2 = X[:h].mean(0), X[h:2 * h].mean(0)
    u = (a1 * a2).clamp_min(0)
    v = (Y * Y).sum(0) / (N - 1)
    Ee = (u + c * v).sum(1)
    Ve = (2 * c * c * v * v + 4 * c * u * v).sum(1)
    nu = (2 * Ee ** 2 / Ve.clamp_min(1e-300)).clamp(1e-3, 1e8)
    out["noise_var_log_e"] = float(torch.special.polygamma(1, nu / 2).median())
    out["Ee_model"] = ols(Ee.log(), le)
    unit = lambda M: (0.5 * (M + M.T)) / (0.5 * (M + M.T)).trace()
    cos = lambda P, Q: float((unit(P) * unit(Q)).sum() / (unit(P).norm() * unit(Q).norm()))
    out["cos_F_Kbar"], out["cos_F_Ksum"] = cos(F, Kbar), cos(F, Ksum)
    out["PR_F"] = float(1.0 / (unit(F) ** 2).sum())
    out["PR_Kbar"] = float(1.0 / (unit(Kbar) ** 2).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--layers", default="0,7,15")  # as structure_kl_llama32_r256_step7000_3layers
    ap.add_argument("--modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    ap.add_argument("--n_fit", type=int, default=64)
    ap.add_argument("--n_eval", type=int, default=32)
    ap.add_argument("--micro_batch", type=int, default=None)
    ap.add_argument("--deltas", default=None, help="comma list; default = run's precond_delta,1e-3,1e-2")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--data_offset", type=int, default=5_000_000)
    ap.add_argument("--part1", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--scales", action=argparse.BooleanOptionalAction, default=False,
                    help="per-coordinate input / output-gradient scales and the mean-energy decomposition (scale_stats)")
    ap.add_argument("--rside", action=argparse.BooleanOptionalAction, default=False,
                    help="r-side energies of the stored momentum vs K-FAC r-side factors (rside_stats); implies --scales hooks")
    ap.add_argument("--rside_only", action=argparse.BooleanOptionalAction, default=False,
                    help="skip col_stats / scale_stats (only the r-side comparison)")
    ap.add_argument("--out_part1", default=None)
    ap.add_argument("--out_part2", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cfg = ckpt_cfg_any(a.ckpt)
    deltas = ([float(x) for x in a.deltas.split(",")] if a.deltas
              else sorted({cfg["precond_delta"], 1e-3, 1e-2}))
    dev = torch.device("cuda")
    torch.manual_seed(0)
    t_start = time.time()

    peft = build_peft_model(
        model_name=cfg["model_name"], training_mode="lora", target_modules="all-linear",
        lora_r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0,
        dtype=torch.bfloat16, attn_implementation="sdpa", use_liger=False,
        liger_flce=False, gradient_checkpointing=False, compile_mode=None,
        device=dev, world_size=1, local_rank=0)
    bare, model = peft.bare_model, peft.train_model
    bare.load_adapter(os.path.join(a.ckpt, "adapter"), adapter_name="default", is_trainable=False)
    bare.set_adapter("default")
    print(json.dumps({"event": "phase", "phase": "model_load", "seconds": round(time.time() - t_start, 1)}), flush=True)
    model.train()
    for p in bare.parameters():
        p.requires_grad_(False)

    payload = load_optimizer_payload(a.ckpt)
    pair_state = payload.get("pair_state")
    pt_state = payload["pytorch_state"]["state"]
    named = collect_lora_pairs_named(bare, "default")
    layers = [int(x) for x in a.layers.split(",")]
    mods = a.modules.split(",")
    targets, mu_acc, sc_acc, hooks, _Ad, _Bd = {}, {}, {}, [], {}, {}
    if a.rside:
        a.scales = True  # the r-side factors ride on the scale hooks
    for i, (A, B, name) in enumerate(named):
        mm = re.search(r"layers\.(\d+)\..*?(\w+_proj)\[", name)
        if not mm or int(mm.group(1)) not in layers or mm.group(2) not in mods:
            continue
        mod = bare.get_submodule(name.split("[")[0])
        W = mod.base_layer.weight
        W.requires_grad_(True)
        if pair_state is not None:
            st = pair_state[i]
            m_A, m_B, P_tr, Q_tr = st["m_A"].float(), st["m_B"].float(), st["P"].float(), st["Q"].float()
        else:  # vendored DiMuon: params [A0, B0, A1, B1, ...] in collect_lora_pairs order
            m_A, m_B = pt_state[2 * i]["momentum"].float(), pt_state[2 * i + 1]["momentum"].float()
            P_tr = Q_tr = None
        assert m_A.shape == A.shape and m_B.shape == B.shape, (name, m_A.shape, A.shape)
        targets[name] = dict(W=W, A=A.detach().float(), B=B.detach().float(), s=float(mod.scaling["default"]),
                             m_A=m_A, m_B=m_B, P_tr=P_tr, Q_tr=Q_tr)
        mu_acc[name] = [torch.zeros(W.shape[1], dtype=torch.float64, device=dev), 0]
        z = lambda n: torch.zeros(n, dtype=torch.float64, device=dev)
        sc_acc[name] = dict(x2_all=z(W.shape[1]), x2_loss=z(W.shape[1]), d2=z(W.shape[0]),
                            x2_wd=z(W.shape[1]), d2_wx=z(W.shape[0]), n_all=0, n_loss=0, calls=0)
        r_ = A.shape[0]
        sc_acc[name]["FA"] = [torch.zeros(r_, r_, dtype=torch.float64, device=dev) for _ in range(2)]
        sc_acc[name]["FB"] = [torch.zeros(r_, r_, dtype=torch.float64, device=dev) for _ in range(2)]
        _Ad[name], _Bd[name] = A.detach().float(), B.detach().float()

        def hook(module, args, output, _n=name):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            mu_acc[_n][0] += x.double().sum(0)
            mu_acc[_n][1] += x.shape[0]
            if not a.scales:
                return
            acc = sc_acc[_n]
            acc["x2_all"] += (x * x).sum(0).double()
            acc["n_all"] += x.shape[0]

            def ghook(g, _x=x, _acc=acc):
                dl = g.detach().reshape(-1, g.shape[-1]).float()
                dn = (dl * dl).sum(1)            # ‖δ_t‖² per token
                keep = dn > 0                    # loss tokens (prompt-masked tokens get δ = 0)
                x2 = _x * _x
                _acc["x2_loss"] += x2[keep].sum(0).double()
                _acc["n_loss"] += int(keep.sum())
                _acc["d2"] += (dl * dl).sum(0).double()
                _acc["x2_wd"] += (dn @ x2).double()
                _acc["d2_wx"] += (x2.sum(1) @ (dl * dl)).double()
                if a.rside:  # K-FAC r-side factors, projected per token, per half of the samples
                    hf = int((_acc["calls"] - 1) // accum >= (a.n_fit + a.n_eval) // 2)
                    zB = dl @ _Bd[_n]                    # (tok, r) = (Bᵀ δ_t)ᵀ
                    yA = _x[keep] @ _Ad[_n].T            # (tok, r) = (A x_t)ᵀ
                    _acc["FA"][hf] += (zB.T @ zB).double()
                    _acc["FB"][hf] += (yA.T @ yA).double()
            if a.rside:
                acc["calls"] += 1
            output.register_hook(ghook)
        hooks.append(mod.base_layer.register_forward_hook(hook))
    assert len(targets) == len(layers) * len(mods), (len(targets), list(targets)[:3])
    print(json.dumps({"event": "targets", "n": len(targets), "ckpt": a.ckpt, "optimizer": cfg["optimizer"]}), flush=True)

    mb = a.micro_batch or cfg["batch_size"]
    seqs = cfg["batch_size"] * cfg["grad_accum_steps"]
    assert seqs % mb == 0
    accum = seqs // mb
    ds = load_from_disk(os.path.join(cfg["data_dir"], "train"))
    n_rows = (a.n_fit + a.n_eval) * seqs
    start = min(a.data_offset, len(ds) - n_rows)
    ds = ds.select(range(start, start + n_rows))
    dl = DataLoader(ds, batch_size=mb, shuffle=False, num_workers=2,
                    collate_fn=PackingCollator(seq_length=cfg["max_seq_length"], mask_dtype=torch.bfloat16))
    it = iter(dl)
    t0 = time.time()
    G_fit = collect(model, targets, it, a.n_fit, accum, dev)
    G_eval = collect(model, targets, it, a.n_eval, accum, dev)
    t_collect = time.time() - t0
    for hk in hooks:
        hk.remove()
    for t in targets.values():
        t["W"].requires_grad_(False)
    mus = {k: (v[0] / v[1]).float() for k, v in mu_acc.items()}
    del model, bare, peft
    torch.cuda.empty_cache()
    print(json.dumps({"event": "collected", "seconds": t_collect}), flush=True)

    p1, p2 = [], []
    d_run = cfg["precond_delta"]
    for name, t in targets.items():
        tm = time.time()
        Gf, Ge = G_fit[name].to(dev), G_eval[name].to(dev)
        A, B, s = t["A"].to(dev), t["B"].to(dev), t["s"]
        d_out, d_in = Gf.shape[1:]
        mu = mus[name].to(dev)
        gA = s * torch.einsum("or,noi->nri", B, Gf)
        gB = s * torch.einsum("noi,ri->nor", Gf, A)
        obs = {}
        for delta in (deltas if a.part1 else [d_run]):
            obs[delta] = fit_obs(gA, gB, A, B, delta, True, a.iters)
            if not a.part1:
                continue
            fits = {"diag_obs": obs[delta], "diag_full": fit_full(Gf, delta, True, a.iters),
                    "dense_full": fit_full(Gf, delta, False, a.iters)}
            if t["P_tr"] is not None:
                fits["diag_trained"] = (t["P_tr"].to(dev), t["Q_tr"].to(dev))
            row = dict(module=name, d_out=d_out, d_in=d_in, delta=delta)
            for k, (P, Q) in fits.items():
                Pf, Qf = Factor(damp(P, delta)), Factor(damp(Q, delta))
                row[f"{k}_fit"] = nll(Pf, Qf, Gf)
                row[f"{k}_eval"] = nll(Pf, Qf, Ge)
            Pd, Qd = (damp(x, delta) for x in fits["diag_full"])
            for side, X_other, mu_side in (("q", Pd, mu), ("p", Qd, None)):
                Sf = side_moment(Gf, X_other, side.upper())
                Se = side_moment(Ge, X_other, side.upper())
                ld_other = (X_other.log().sum() / X_other.numel())
                res, geo = side_variants(Sf, Se, ld_other, delta, mu=mu_side)
                for k, (vf, ve) in res.items():
                    row[f"{side}:{k}_fit"], row[f"{side}:{k}_eval"] = vf, ve
                for k, v in geo.items():
                    row[f"{side}:geo_{k}"] = v
                del Sf, Se
            # μ vs the joint dense_full Q, whitened by its own diagonal
            Qdn = fits["dense_full"][1]
            sD = Qdn.diagonal().clamp_min(1e-30).rsqrt()
            Wd = sD.unsqueeze(1) * Qdn * sD.unsqueeze(0)
            _, Vd = torch.linalg.eigh(0.5 * (Wd + Wd.T))
            u = mu * sD
            u = u / u.norm()
            row["cos2_mu_top_whitened_dense_full_Q"] = float((u @ Vd[:, -1]) ** 2)
            _, Vr = torch.linalg.eigh(0.5 * (Qdn + Qdn.T))
            row["cos2_mu_top_raw_dense_full_Q"] = float((mu / mu.norm() @ Vr[:, -1]) ** 2)
            p1.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        # Part 2 on all N samples, at the run's δ
        Gall_A = torch.cat([gA, s * torch.einsum("or,noi->nri", B, Ge)])
        Gall_B = torch.cat([gB, s * torch.einsum("noi,ri->nor", Ge, A)]).transpose(1, 2)
        P_o, Q_o = obs[d_run]
        Pt, Qt = damp(P_o, d_run), damp(Q_o, d_run)
        CBi = Factor(damp(B.T @ (Pt.unsqueeze(1) * B), d_run)).inv()
        CAi = Factor(damp((A * Qt) @ A.T, d_run)).inv()
        qA = {"obs": Q_o}
        qB = {"obs": P_o}
        if t["Q_tr"] is not None:
            qA["trained"], qB["trained"] = t["Q_tr"], t["P_tr"]
        row2 = dict(module=name, d_out=d_out, d_in=d_in, delta=d_run, r=A.shape[0])
        if not a.rside_only:
            row2.update(A_side=col_stats(Gall_A, t["m_A"].to(dev), qA, CBi, cfg["beta1"]),
                        B_side=col_stats(Gall_B, t["m_B"].to(dev).T, qB, CAi, cfg["beta1"]))
        if a.rside:
            sc = sc_acc[name]
            tau2, sig2 = sc["d2"] / sc["n_loss"], sc["x2_loss"] / sc["n_loss"]
            Bd, Ad = B.double(), A.double()
            row2["A_rside"] = rside_stats(Gall_A, (t["m_A"].to(dev).double() ** 2).sum(1), sc["FA"],
                                          dict(F_diagKFAC=(Bd * Bd).T @ tau2, colnorm_B=(Bd * Bd).sum(0)), cfg["beta1"])
            row2["B_rside"] = rside_stats(Gall_B, (t["m_B"].to(dev).double() ** 2).sum(0), sc["FB"],
                                          dict(F_diagKFAC=(Ad * Ad) @ sig2, rownorm_A=(Ad * Ad).sum(1)), cfg["beta1"])
        if a.scales and not a.rside_only:
            sc = sc_acc[name]
            S_P = side_moment(Gf, Qt, "P")
            S_Q = side_moment(Gf, Pt, "Q")
            CA_mats = {"C_A_obs": (A * Qt) @ A.T, "AAt": A @ A.T, "A_SQ_At": A @ S_Q @ A.T}
            CB_mats = {"C_B_obs": B.T @ (Pt.unsqueeze(1) * B), "BtB": B.T @ B, "Bt_SP_B": B.T @ S_P @ B}
            if t["Q_tr"] is not None:
                CA_mats["C_A_trained"] = (A * t["Q_tr"].to(dev)) @ A.T
                CB_mats["C_B_trained"] = B.T @ (t["P_tr"].to(dev).unsqueeze(1) * B)
            row2["A_scale"] = scale_stats(Gall_A, Q_o, dict(x2_all=sc["x2_all"] / sc["n_all"], x2_loss=sc["x2_loss"] / sc["n_loss"],
                                                             x2_wd=sc["x2_wd"] / sc["n_loss"]), CB_mats)
            row2["B_scale"] = scale_stats(Gall_B, P_o, dict(d2=sc["d2"] / sc["n_loss"], d2_wx=sc["d2_wx"] / sc["n_loss"]), CA_mats)
            row2["n_tokens"], row2["n_loss_tokens"] = sc["n_all"], sc["n_loss"]
            del S_P, S_Q
        p2.append(row2)
        prog = {"event": "part2", "module": name, "seconds": round(time.time() - tm, 1)}
        if "A_side" in row2:
            prog.update(A_c_median=round(row2["A_side"]["c_median"], 3),
                        A_e_vs_obs_corr=round(row2["A_side"]["e_vs_obs"]["corr"], 3))
        if "A_rside" in row2:
            prog.update(A_r_corr_F=round(row2["A_rside"]["F_KFAC"]["corr"], 3),
                        B_r_corr_F=round(row2["B_rside"]["F_KFAC"]["corr"], 3))
        print(json.dumps(prog), flush=True)
        del Gf, Ge, gA, gB, Gall_A, Gall_B
        torch.cuda.empty_cache()

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = dict(args=vars(a), ckpt_cfg=cfg, git_commit=commit, micro_batch=mb, accum=accum,
                seconds_collect=t_collect, seconds_total=time.time() - t_start)
    if a.part1 and a.out_part1:
        os.makedirs(os.path.dirname(os.path.abspath(a.out_part1)), exist_ok=True)
        json.dump(dict(meta, results=p1), open(a.out_part1, "w"), indent=1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_part2)), exist_ok=True)
    json.dump(dict(meta, results=p2), open(a.out_part2, "w"), indent=1)
    print(json.dumps({"event": "done", "out_part2": a.out_part2, "seconds_total": time.time() - t_start}), flush=True)
    print("KRON_MU_MOMENTUM_OK", flush=True)


if __name__ == "__main__":
    main()

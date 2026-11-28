"""Why the held-out scale tr(Ŷ T) / d of the replay is not the value docs/notes/dside_metric_coherent.md predicts.

Replay conventions are those of scripts/diag/online_linear.py (streams t % 6; fit streams 0-2, held-out 4, 5, stream 3
unused there; per-stream running averages with decay cb**6; whitening D0 = pooled fit diagonal / τ + δ; polon's sketch
basis from dmm_derived.Sketch; "fresh" scalars from the fit-stream blocks after the last refresh).

Observed, per side and step:
  in-sample   exact top-k eigenvectors of the whitened fit average, K = eigenvalues, ℓ = mean of the rest (replay's
              batch_top_D0), scored on the held-out average: c = [Σ a_i / K_i + (tr_h - Σ a_i) / ℓ] / d
  fresh       sketch basis of the last refresh, K and ℓ from the fit blocks after it (replay's fresh_a)
Every score is linear in per-block statistics (‖Z g‖², ‖Z g u_i‖²), so time weights and bootstraps act on those.

Predictions for the in-sample scale, cumulative:
  note        (5) with a flat complement, n = 25600 Gaussian rows
  +weights    the same with n = 256 / Σ w̃² (w̃ the normalized weights of the fit average at that step)
  +b          measured spectrum: (5)'s general term at the in-sample eigenvalues (first order), and a Gaussian
              surrogate (rows N(0, C_fit), 256 independent rows per block, the same weights; refit, score on C_fit)
  +c          rows independent with their own distribution: multiplier bootstrap with one Poisson(1) weight per ROW
  +a          one weight per BLOCK (keeps the dependence between the 256 rows of a block)
  +lag        one weight per chunk of 6 consecutive steps (keeps dependence between adjacent steps)
  +e          the chunk bootstrap with D re-estimated from each resample (D = diag M*), as the replay does
The bootstrap scale is tr(Ŷ* C_fit) / d with Ŷ* fitted to the resample M*; M* - C_fit has the covariance the level
assumes for M - T. The chunk level, scored on the equally reweighted held-out blocks, gives the standard error of the
observed scale including the refit.
Direct measurements on blocks of streams 3-5 in the fit eigenbasis: variance of the per-block second moments
s_ij = Σ_a x_ai x_aj against the Gaussian value (1 + ρ_ij²) / r, split into the within-row fourth moment and the
dependence between rows; the same at lags 1..24; participation ratio of the block Gram matrix; kurtosis.
Fresh scale: against the held-out blocks of the SAME window (Proposition 7's own target) and against the running
average (the replay's target); the ratio is drift. Variants: D from stream 3 (e), exact eigenvectors at the refresh (f).

    python scripts/diag/scale_gap.py --side 3.v_proj.B --out results/scale_gap/3.v_proj.B.json
    python scripts/diag/scale_gap.py --summarize results/scale_gap
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers

SIDES = ["3.up_proj.B", "3.gate_proj.B", "3.down_proj.A", "3.q_proj.A", "3.q_proj.B", "3.v_proj.B"]
LAGS = (1, 2, 4, 5, 6, 12, 18, 24)
CHUNK = 6
F64 = torch.float64


def sym(A):
    return 0.5 * (A + A.T)


def ema_weights(t, cb, ns, streams):
    """Weights of steps 1..t in the mean over `streams` of the per-stream running averages (decay cb**ns, not debiased)."""
    b = cb ** ns
    w = torch.zeros(t + 1, dtype=F64)
    for s in streams:
        idx = [u for u in range(1, t + 1) if u % ns == s]
        for j, u in enumerate(reversed(idx)):
            w[u] = (1.0 - b) * b ** j / len(streams)
    return w


def window_weights(t0, t, cb, ns, streams):
    """The replay's fresh average over the steps of `streams` in (t0, t]: F <- be F + (1 - be) S, be = cb**(gap),
    divided by its weight sum and multiplied by 1 - cb**t (the scale of the undebiased running averages)."""
    w = torch.zeros(t + 1, dtype=F64)
    prev = [u for u in range(1, t0 + 1) if u % ns in streams]
    last, wsum, n = (prev[-1] if prev else 0), 0.0, 0
    for u in range(t0 + 1, t + 1):
        if u % ns in streams:
            be = cb ** (u - last)
            w *= be
            w[u] = 1.0 - be
            wsum = be * wsum + 1.0 - be
            last, n = u, n + 1
    return (w / wsum * (1.0 - cb ** t) if n else None), n


class Stats:
    """Per-block statistics of the whitened rows at a basis: tot[u] = ‖Z_u g‖², proj[u, i] = ‖Z_u g u_i‖² (fp64)."""

    def __init__(self, rows, r, g, U, t, tau, delta, steps=None):
        d, k = U.shape
        dev = U.device
        self.d, self.k, self.tau = d, k, tau
        self.tot = torch.zeros(t + 1, dtype=F64, device=dev)
        self.proj = torch.zeros(t + 1, k, dtype=F64, device=dev)
        gs = (g / math.sqrt(r)).float()
        for u in (steps if steps is not None else range(1, t + 1)):
            Zg = rows[u - 1].float() * gs
            self.tot[u] = Zg.double().square().sum()
            self.proj[u] = (Zg @ U).double().square().sum(0)
        g2 = g.double().square()
        self.dtot = delta * g2.sum()
        self.dproj = delta * (U.double().square() * g2.unsqueeze(1)).sum(0)

    def scalars(self, w):
        """(K, tr) of the whitened average with step weights w (… x (t + 1))."""
        w = w.to(self.tot.device)
        return (w @ self.proj) / self.tau + self.dproj, (w @ self.tot) / self.tau + self.dtot

    def fit(self, w):
        K, tr = self.scalars(w)
        K = K.clamp_min(1e-10)
        return K, (tr - K.sum(-1)) / (self.d - self.k)


def scale(K, ell, a, tr, d):
    """Held-out scale of the member (K, ℓ) at a basis against target statistics (a_i, trace)."""
    return ((a / K).sum(-1) + (tr - a.sum(-1)) / ell) / d


def hajek(w, m):
    """Step weights w times multipliers m (B x steps), rescaled to the weight sum of w (a resampled weighted mean)."""
    wm = w.to(m.device) * m
    return wm * (w.sum() / wm.sum(-1, keepdim=True).clamp_min(1e-300))


def chunk_mult(B, t, gen, dev):
    """B x (t + 1) Poisson(1) multipliers shared by chunks of CHUNK consecutive steps."""
    nc = t // CHUNK + 2
    m = torch.poisson(torch.ones(B, nc, dtype=F64, device=dev), generator=gen)
    return m[:, torch.arange(t + 1, device=dev) // CHUNK]


def lag_var(x, steps, ns, lag=6):
    """Half the mean squared lag-`lag` difference of a per-block series x[u] (… per column) over `steps`."""
    ss = set(steps)
    pairs = [(u, u + lag) for u in steps if u + lag in ss]
    a = torch.stack([x[u] for u, _ in pairs])
    b = torch.stack([x[v] for _, v in pairs])
    dlt = a - b
    var = 0.5 * dlt.square().mean(0)
    kurt = 2.0 * (dlt.pow(4).mean(0) / dlt.square().mean(0).square() - 3.0)       # excess kurtosis of the series
    return var, kurt, len(pairs)


# ----------------------------------------------------------------------------------------------------------------------
def pair_stats(rows, r, g, V, k, t, ns, window, edt):
    """Second moments of the per-block s_ij in the eigenbasis V (d x d, ascending) on the blocks of streams 3-5 in
    (t - window, t], each coordinate scaled to unit mean square on those blocks. Returns the lag curves Γ(L) =
    mean_u Σ_ij s_ij(u) s_ij(u + L) for the classes out (i in the top k, j below), in (both in the top k, i != j),
    the diagonal series and the level series, with the within-row fourth-moment sums."""
    d = V.shape[0]
    steps = [u for u in range(max(1, t - window + 1), t + 1) if u % ns >= 3]
    gs = (g / math.sqrt(r)).float()
    X = {u: (rows[u - 1].float() * gs) @ V for u in steps}
    a = torch.stack([x.double().square().sum(0) for x in X.values()]).mean(0).clamp_min(1e-30)   # held-out Rayleigh quotients
    sa = a.rsqrt().float()
    J, I = slice(0, d - k), slice(d - k, d)
    lev = {u: X[u][:, J].double().square().sum() / (d - k) for u in steps}
    for u in steps:
        X[u] = X[u] * sa
    diag = {u: X[u][:, I].double().square().sum(0) for u in steps}
    rsa = a[J].sqrt().float()
    m4_out = torch.stack([r * (X[u][:, I].double().square().sum(1) * X[u][:, J].double().square().sum(1)).sum() for u in steps]).mean().item()
    m4_in = torch.stack([r * (X[u][:, I].double().square().sum(1).square().sum() - X[u][:, I].double().pow(4).sum()) for u in steps]).mean().item()
    m4_diag = torch.stack([r * X[u][:, I].double().pow(4).sum(0) for u in steps]).mean(0)
    m4_comp = torch.stack([r * X[u][:, J].double().pow(4).sum(0) for u in steps]).mean(0).mean().item() / 3.0
    # participation ratio of the block Gram matrix (whitened rows, not rescaled per coordinate)
    pr, tr1, tr2s = [], [], []
    ss = set(steps)
    gam = {L: dict(out=[], inn=[], jj=[]) for L in (0,) + LAGS}
    for u in steps:
        for L in (0,) + LAGS:
            v = u + L
            if v not in ss:
                continue
            EI = (X[u][:, I] @ X[v][:, I].T).double()
            EJ = (X[u][:, J] @ X[v][:, J].T).double()
            EJr = ((X[u][:, J] * rsa) @ (X[v][:, J] * rsa).T).double()
            gam[L]["out"].append((EI * EJ).sum().item())
            gam[L]["inn"].append((EI.square().sum() - (diag[u] * diag[v]).sum()).item())
            gam[L]["jj"].append(EJr.square().sum().item())
            if L == 0:
                Xr = X[u] / sa
                G = (Xr @ Xr.T).double()
                pr.append((G.diagonal().sum().square() / G.square().sum()).item())
                tr1.append(G.diagonal().sum().item())
            elif L == 6:
                Xu, Xv = X[u] / sa, X[v] / sa
                tr2s.append((Xu @ Xv.T).double().square().sum().item())
    mean = lambda x: sum(x) / max(len(x), 1)
    G_ = {L: {c: mean(v) for c, v in gam[L].items()} for L in gam}
    far = lambda c: mean([G_[L][c] for L in (12, 18, 24)])
    vdiag, kdiag, npair = lag_var(diag, steps, ns)
    vlev, klev, _ = lag_var(lev, steps, ns)
    n_out, n_in = k * (d - k), k * (k - 1)
    trC, trC2 = mean(tr1), mean(tr2s)                       # tr C and tr C² (the latter from two blocks of one stream, lag 6)
    out = dict(n_blocks=len(steps), n_pairs_lag6=npair, lag_curve={L: G_[L] for L in G_},
               rho2_out=far("out") / n_out, rho2_in=far("inn") / n_in,
               # variance of s_ij over blocks against the Gaussian (1 + ρ²) / r, summed over the class
               kappa_out=(G_[0]["out"] - G_[6]["out"]) * r / (n_out + far("out")),
               kappa_out_total=(G_[0]["out"] - far("out")) * r / (n_out + far("out")),
               kappa_out_lag1=(G_[0]["out"] - G_[1]["out"]) * r / (n_out + far("out")),
               kappa_out_rows=(m4_out - far("out")) / (n_out + far("out")),
               kappa_in=(G_[0]["inn"] - G_[6]["inn"]) * r / (n_in + far("inn")),
               kappa_in_rows=(m4_in - far("inn")) / (n_in + far("inn")),
               kappa_diag=(vdiag * r / 2.0).mean().item(), kappa_diag_median=(vdiag * r / 2.0).median().item(),
               kappa_diag_rows=((m4_diag - 1.0) / 2.0).mean().item(),
               kappa_lev=(vlev / (2.0 * far("jj") / (r * (d - k) ** 2))).item(),
               cv2_level_block=(vlev / torch.stack(list(lev.values())).mean().square()).item(),
               lag1_corr_out=(G_[1]["out"] - far("out")) / (G_[0]["out"] - far("out")),
               lag6_corr_out=(G_[6]["out"] - far("out")) / (G_[0]["out"] - far("out")),
               kurt_diag_median=kdiag.median().item(), kurt_level=klev.item(),
               # per-row fourth moment of one projection over 3 (1 for Gaussian rows; the elliptical factor if rows are elliptical)
               row_kurt_top=(m4_diag.mean().item() / 3.0), row_kurt_top_median=(m4_diag.median().item() / 3.0), row_kurt_comp=m4_comp,
               pr_block=mean(pr), pr_gauss=r * trC ** 2 / (trC ** 2 + (r + 1) * trC2), stable_rank_C=trC ** 2 / trC2)
    del X
    return out, a


def first_order(lam, k, r, sw2, kap=None):
    """(5) per coordinate at eigenvalues lam (ascending), Var(C - C0)_ij = κ τ_i τ_j Σw̃² / r."""
    d = lam.numel()
    lam = lam.double()
    top, comp = lam[d - k:], lam[:d - k]
    ell = comp.mean()
    om = ((comp.unsqueeze(0) / ell) * (top.unsqueeze(1) - ell) / (top.unsqueeze(1) - comp.unsqueeze(0)))
    bad = (top.unsqueeze(1) * comp.unsqueeze(0) * sw2 / r > 0.25 * (top.unsqueeze(1) - comp.unsqueeze(0)).square())
    m2 = (comp.square().mean() / ell ** 2).item()
    kap = kap or dict(diag=1.0, inn=1.0, lev=1.0, out=1.0)
    flat = 2.0 * sw2 / r * (k * kap["diag"] + k * (k - 1) / 2 * kap["inn"] + kap["lev"] + k * (d - k) * kap["out"])
    gen = 2.0 * sw2 / r * (k * kap["diag"] + k * (k - 1) / 2 * kap["inn"] + m2 * kap["lev"] + om.sum().item() * kap["out"])
    return dict(flat=1.0 + flat / d, general=1.0 + gen / d, omega_mean=om.mean().item(), m2=m2,
                frac_pairs_outside=bad.double().mean().item(), frac_sum_outside=(om * bad).sum().item() / om.sum().item())


# ----------------------------------------------------------------------------------------------------------------------
def main_side(a):
    from dmm_derived import NS, ROWS, Sketch
    from dmm_replay import due
    from lora_playground.warm_sketch import probe_columns
    torch.backends.cuda.matmul.allow_tf32 = False
    t0w = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows or ROWS, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    steps = sorted(int(x) for x in a.steps.split(","))
    fsteps = sorted(int(x) for x in a.fresh_steps.split(","))
    tmax = max(steps + fsteps)
    rows, raws = f["rows"][:tmax].to(dev), f["raw"][:tmax].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    edt = F64 if d <= 2048 else torch.float32
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sk = Sketch(d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 2), dev, U0, G0, "top")
    bgen = torch.Generator(device=dev).manual_seed(a.seed + 77)
    T = [torch.zeros(d, d, device=dev) for _ in range(3)]
    d3 = torch.zeros(d, device=dev)
    out = dict(side=a.side, d=d, k=k, r=r, cb=cb, every=every, insample=[], fresh=[], timing={})
    ref_ins, ref_fr = {}, {}
    for pth, dst in ((f"results/online_linear/{a.side}.json", ref_ins), (f"results/online_linear/{a.side}_fresh.json", ref_fr)):
        if os.path.exists(pth):
            for x in json.load(open(pth))["rows"]:
                dst[x["step"]] = {key: v["c"] for key, v in x["m"].items() if v}
    basis = None

    def dump():
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)

    def coords():
        Tb = sum(T) / 3
        tau = Tb.diagonal().amax()
        return Tb, tau, Tb.diagonal() / tau + a.delta

    def whiten(M, tau, g):
        C = sym(M / tau)
        C.diagonal().add_(a.delta)
        return C * g.unsqueeze(1) * g.unsqueeze(0)

    def eig_top(Cw):
        lam, V = torch.linalg.eigh(sym(Cw).to(edt))
        return lam.double().clamp_min(1e-12), V.float()

    def against(U, K, ell, Cw):
        """Scale of the member (U, K, ℓ) against a dense whitened matrix."""
        aa = ((Cw @ U.to(Cw.dtype)) * U.to(Cw.dtype)).sum(0).double()
        return (((aa / K).sum() + (Cw.diagonal().double().sum() - aa.sum()) / ell) / d).item()

    def boot_fresh(st, w_fit, w_tar, B):
        """Chunk bootstrap of a fresh scale at a fixed basis: (se, replicates used)."""
        m = chunk_mult(B, st.tot.numel() - 1, bgen, dev)
        wf, wt = hajek(w_fit, m), hajek(w_tar, m)
        K, ell = st.fit(wf)
        ah, trh = st.scalars(wt)
        c = scale(K, ell, ah, trh, d)
        c = c[torch.isfinite(c) & (wf.sum(1) > 0) & (wt.sum(1) > 0)]
        return c.std().item(), int(c.numel())

    def eval_basis(t, U, t_ref, g, tau, tag):
        """In-sample and fresh scalars at a fixed basis; fresh window (t_ref, t]."""
        st = Stats(rows, r, g, U, t, tau, a.delta)
        w_fit, w_held, w_s3 = ema_weights(t, cb, NS, (0, 1, 2)), ema_weights(t, cb, NS, (4, 5)), ema_weights(t, cb, NS, (3,))
        ah, trh = st.scalars(w_held)
        Kin, lin = st.fit(w_fit)
        rec = dict(step=t, basis_step=t_ref, tag=tag, ins_scale=scale(Kin, lin, ah, trh, d).item())
        w_fr, n_fr = window_weights(t_ref, t, cb, NS, (0, 1, 2))
        w_mh, n_mh = window_weights(t_ref, t, cb, NS, (4, 5))
        rec.update(n_fresh=n_fr, n_held_window=n_mh)
        if not n_fr or not n_mh:
            return rec
        Kf, lf = st.fit(w_fr)
        am, trm = st.scalars(w_mh)
        Km, lm = st.fit(w_mh)
        wn = w_fr / w_fr.sum()
        sw2 = wn.square().sum().item()
        wm = w_mh / w_mh.sum()
        sw2m = wm.square().sum().item()
        # block-to-block variance of the scalars, from streams 3-5 (independent of the fit blocks) in (t - 120, t]
        hs = [u for u in range(max(1, t - 119), t + 1) if u % NS >= 3]
        levs = (st.tot - st.proj.sum(1)) / (d - k)
        vK, kK, npair = lag_var(st.proj, hs, NS)
        vl, kl, _ = lag_var(levs, hs, NS)
        mK = torch.stack([st.proj[u] for u in hs]).mean(0)
        ml = torch.stack([levs[u] for u in hs]).mean()
        cv2K, cv2l = vK / mK.square(), (vl / ml.square()).item()
        pred_m = 1.0 + sw2 * (cv2K.sum().item() + (d - k) * cv2l) / d
        # drift: held-out scalars of the window against the held-out running average, without the window's own noise
        alpha = 1.0 - cb ** (t - t_ref)
        Rk = alpha + (ah / am - alpha) / (1.0 + sw2m * cv2K)
        Rl = alpha + (((trh - ah.sum()) / (d - k)) / lm - alpha) / (1.0 + sw2m * cv2l)
        drift = ((Rk.sum() + (d - k) * Rl) / d).item()
        obs, mat = scale(Kf, lf, ah, trh, d).item(), scale(Kf, lf, am, trm, d).item()
        se, nb = boot_fresh(st, w_fr, w_held, a.boot_cheap)
        se_m, _ = boot_fresh(st, w_fr, w_mh, a.boot_cheap)
        a3, tr3 = st.scalars(w_s3)
        mb = chunk_mult(a.boot_cheap, t, bgen, dev)
        amb, trmb = st.scalars(hajek(w_mh, mb))
        ahb, trhb = st.scalars(hajek(w_held, mb))
        drb = ((ahb / amb).sum(-1) + (trhb - ahb.sum(-1)) / ((trmb - amb.sum(-1)) / (d - k))) / d
        drb = drb[torch.isfinite(drb)]
        bins = []                                           # mean block trace per 25 steps over the mean of (t - 150, t]
        base = torch.stack([st.tot[u] for u in range(max(1, t - 149), t + 1)]).mean()
        for lo in range(t - 150, t, 25):
            if lo >= 0:
                bins.append((lo + 1, lo + 25, (torch.stack([st.tot[u] for u in range(lo + 1, lo + 26)]).mean() / base).item()))
        rec.update(drift_se=drb.std().item(), trace_bins=bins)
        rec.update(fresh_scale=obs, fresh_se=se, fresh_boot_n=nb, fresh_matched=mat, fresh_matched_se=se_m,
                   fresh_vs_stream3=scale(Kf, lf, a3, tr3, d).item(),
                   drift_ratio_same_Y=obs / mat, drift_heldout=drift, drift_span=(Rk.mean()).item(), drift_level=Rl.item(),
                   prop7=1.0 + 2.0 * k / ((r * n_fr - 2) * d), sw2_fresh=sw2, n_blocks_eff=1.0 / sw2,
                   pred_matched_neff=pred_m, pred_full=drift + pred_m - 1.0,
                   cv2_K_block_median=cv2K.median().item(), cv2_K_block_mean=cv2K.mean().item(), cv2_level_block=cv2l,
                   n_eff_rows_K=2.0 / cv2K.median().item(), n_eff_rows_level_gauss_ref=None,
                   kurt_K_median=kK.median().item(), kurt_level=kl.item(), n_pairs_lag6=npair,
                   span_ratio_fresh=(ah / Kf).mean().item(), level_ratio_fresh=(((trh - ah.sum()) / (d - k)) / lf).item(),
                   span_ratio_matched=(am / Kf).mean().item(), level_ratio_matched=(((trm - am.sum()) / (d - k)) / lf).item(),
                   fresh_over_insample_K_median=(Kf / Kin).median().item(), ell_fresh=lf.item(), ell_insample=lin.item())
        return rec

    def fresh_all(t, bs):
        _, tau, Dp = coords()
        g = Dp.rsqrt()
        D3 = d3 / d3.amax() + a.delta
        for tag, U, gg in (("sketch|D0", bs["U"], g), ("sketch|D3", bs["U"], D3.rsqrt() * (d3.amax() / tau).sqrt()),
                           ("exact|D0", bs["V"], g)):
            rec = eval_basis(t, U, bs["step"], gg, tau, tag)
            rec["ref_fresh_a"] = ref_fr.get(t, {}).get("fresh_a") if bs["step"] == max([s_ for s_ in (64, 128, 200) if s_ < t], default=None) or True else None
            rec["ref_insample_kl"] = ref_fr.get(t, {}).get("insample_kl")
            out["fresh"].append(rec)
            if "fresh_scale" in rec:
                print(f"   fresh {a.side} step {t} basis {bs['step']} {tag:10s} n_fresh {rec['n_fresh']:3d}: scale {rec['fresh_scale']:.3f} ± {rec['fresh_se']:.3f} "
                      f"(replay {rec['ref_fresh_a']}) | same-window target {rec['fresh_matched']:.3f} ± {rec['fresh_matched_se']:.3f} | drift {rec['drift_heldout']:.3f} ± {rec['drift_se']:.3f} "
                      f"(span {rec['drift_span']:.3f}, level {rec['drift_level']:.3f}) | Prop.7 {rec['prop7']:.4f}  with block variance {rec['pred_matched_neff']:.3f} "
                      f"-> with drift {rec['pred_full']:.3f} | in-sample scalars at this basis {rec['ins_scale']:.3f} (replay {rec['ref_insample_kl']})", flush=True)

    def insample(t):
        ts = time.time()
        Tb, tau, Dp = coords()
        g = Dp.rsqrt()
        Cw = whiten(Tb, tau, g)
        te = time.time()
        lam, V = eig_top(Cw)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t_eig = time.time() - te
        U, K, ell = V[:, d - k:].contiguous(), lam[d - k:], lam[:d - k].mean()
        st = Stats(rows, r, g, U, t, tau, a.delta)
        w_fit, w_held, w_s3 = ema_weights(t, cb, NS, (0, 1, 2)), ema_weights(t, cb, NS, (4, 5)), ema_weights(t, cb, NS, (3,))
        Kchk, lchk = st.fit(w_fit)
        ah, trh = st.scalars(w_held)
        a3, tr3 = st.scalars(w_s3)
        obs = scale(K, ell, ah, trh, d).item()
        m = chunk_mult(a.boot_cheap, t, bgen, dev)
        ahb, trhb = st.scalars(hajek(w_held, m))
        se_cond = scale(K, ell, ahb, trhb, d).std().item()
        wn = (w_fit / w_fit.sum())
        sw2 = wn.square().sum().item()
        rec = dict(step=t, observed=obs, se_target_only=se_cond, ref_batch_top_D0=ref_ins.get(t, {}).get("batch_top_D0"),
                   observed_vs_stream3=scale(K, ell, a3, tr3, d).item(), eig_s=t_eig,
                   check_K_rel=((Kchk - K).abs().max() / K.max()).item(), check_ell_rel=abs(lchk.item() / ell.item() - 1.0),
                   span_ratio=(ah / K).mean().item(), span_ratio_median=(ah / K).median().item(), level_ratio=(((trh - ah.sum()) / (d - k)) / ell).item(),
                   ell_insample=ell.item(), K_min_over_ell=(K.min() / ell).item(), K_median_over_ell=(K.median() / ell).item(),
                   lam_cut_ratio=(lam[d - k] / lam[d - k - 1]).item(), lam_cut_ratio_16=(lam[d - k + 15] / lam[d - k - 16]).item(),
                   sw2_fit=sw2, n_blocks_eff=1.0 / sw2, n_rows_note=25600, n_rows_weights=r / sw2,
                   pred_note=1.0 + 2.0 * (k + k * (k - 1) / 2 + 1 + k * (d - k)) / (25600 * d))
        rec["pred_weights"] = first_order(lam, k, r, sw2)["flat"]
        rec["first_order_gauss"] = first_order(lam, k, r, sw2)
        print(f"## {a.side} step {t}: in-sample scale {obs:.3f} ± {se_cond:.3f} (target only; replay {rec['ref_batch_top_D0']}) | note {rec['pred_note']:.4f} +weights {rec['pred_weights']:.4f} "
              f"(blocks eff {1 / sw2:.1f}) | span a/K {rec['span_ratio']:.3f} level {rec['level_ratio']:.3f} | eigh {t_eig:.1f}s", flush=True)
        # ---- direct measurement of the block-level variances
        ps, _ = pair_stats(rows, r, g, V, k, t, NS, a.window, edt)
        rec["pairs"] = ps
        kap = dict(diag=ps["kappa_diag"], inn=ps["kappa_in"], lev=ps["kappa_lev"], out=ps["kappa_out"])
        kap_rows = dict(diag=ps["kappa_diag_rows"], inn=ps["kappa_in_rows"], lev=1.0, out=ps["kappa_out_rows"])
        rec["first_order_rows"] = first_order(lam, k, r, sw2, kap_rows)
        rec["first_order_blocks"] = first_order(lam, k, r, sw2, kap)
        rec["n_eff_rows_per_block"] = dict(out=r / ps["kappa_out"], inn=r / ps["kappa_in"], diag=r / ps["kappa_diag"], lev=r / ps["kappa_lev"],
                                           out_rows_only=r / ps["kappa_out_rows"])
        print(f"   variance of s_ij over blocks / Gaussian: out {ps['kappa_out']:.1f} (rows' 4th moment alone {ps['kappa_out_rows']:.1f}; lag-1 form {ps['kappa_out_lag1']:.1f}) in {ps['kappa_in']:.1f} "
              f"diag {ps['kappa_diag']:.1f} level {ps['kappa_lev']:.1f} | n_eff rows per block: out {r / ps['kappa_out']:.1f} in {r / ps['kappa_in']:.1f} diag {r / ps['kappa_diag']:.1f} "
              f"level {r / ps['kappa_lev']:.1f} | lag-1 corr {ps['lag1_corr_out']:+.3f} lag-6 {ps['lag6_corr_out']:+.3f} | PR block {ps['pr_block']:.1f} Gaussian {ps['pr_gauss']:.1f} | "
              f"kurtosis diag {ps['kurt_diag_median']:.1f} level {ps['kurt_level']:.1f}", flush=True)
        print(f"   first order (5): flat/Gauss {rec['pred_weights']:.4f} | spectrum {rec['first_order_gauss']['general']:.3f} (pairs outside validity {rec['first_order_gauss']['frac_pairs_outside']:.2f}) | "
              f"flat + rows' 4th moments {rec['first_order_rows']['flat']:.3f} | flat + block variance {rec['first_order_blocks']['flat']:.3f} | spectrum + block variance {rec['first_order_blocks']['general']:.3f}", flush=True)
        # ---- D from a disjoint stream (e, observed)
        D3 = d3 / d3.amax() + a.delta
        g3 = D3.rsqrt() * (d3.amax() / tau).sqrt()
        lam3, V3 = eig_top(whiten(Tb, tau, g3))
        U3, K3, ell3 = V3[:, d - k:].contiguous(), lam3[d - k:], lam3[:d - k].mean()
        del V3
        st3 = Stats(rows, r, g3, U3, t, tau, a.delta, steps=[u for u in range(1, t + 1) if u % NS >= 4])
        ah3, trh3 = st3.scalars(w_held)
        rec["observed_D_stream3"] = scale(K3, ell3, ah3, trh3, d).item()
        del U3, st3
        # ---- sketch basis, in-sample scalars (f, observed)
        if basis is not None:
            stS = Stats(rows, r, g, basis["U"], t, tau, a.delta)
            KS, lS = stS.fit(w_fit)
            aS, trS = stS.scalars(w_held)
            rec["observed_sketch_basis"] = scale(KS, lS, aS, trS, d).item()
            rec["sketch_basis_step"] = basis["step"]
            rec["sketch_overlap_exact"] = ((basis["U"].T @ U).square().sum() / k).item()
            del stS
        print(f"   observed with D from stream 3: {rec['observed_D_stream3']:.3f} | sketch basis of step {rec.get('sketch_basis_step')} with in-sample scalars: {rec.get('observed_sketch_basis', float('nan')):.3f} "
              f"(overlap with exact {rec.get('sketch_overlap_exact', float('nan')):.3f}) | target = stream 3: {rec['observed_vs_stream3']:.3f}", flush=True)
        out["insample"].append(rec)
        dump()
        # ---- surrogates and bootstraps (refit)
        reps = a.reps_main if t == a.main_step else a.reps_other
        levels = ["gauss_flat", "gauss", "row", "block", "chunk"] if t == a.main_step else ["block", "chunk"]
        fit_steps = [u for u in range(1, t + 1) if u % NS < 3]
        held_steps = [u for u in range(1, t + 1) if u % NS >= 4]
        boot = {}
        lamf = lam.float()
        for lev in levels:
            res = dict(opt=[], held=[], opt_e=[])
            tb = time.time()
            for rep in range(reps if lev != "gauss_flat" else max(1, min(reps, 2))):
                if lev.startswith("gauss"):
                    lm_ = lamf if lev == "gauss" else torch.cat([lamf[:d - k].mean().expand(d - k), lamf[d - k:]])
                    sq = (lm_ / r).sqrt()
                    M = torch.zeros(d, d, device=dev)
                    for u in fit_steps:
                        Y = torch.randn(r, d, generator=bgen, device=dev) * sq
                        M.addmm_(Y.T, Y, alpha=wn[u].item())
                    ls, Vs = eig_top(M)
                    Us, Ks, es = Vs[:, d - k:], ls[d - k:], ls[:d - k].mean()
                    aa = (Us.double().square() * lm_.double().unsqueeze(1)).sum(0)
                    res["opt"].append((((aa / Ks).sum() + (lm_.double().sum() - aa.sum()) / es) / d).item())
                    del M, Vs
                    continue
                mc = torch.poisson(torch.ones(t // CHUNK + 2, dtype=F64, device=dev), generator=bgen)
                M = torch.zeros(d, d, device=dev)
                wsum = 0.0
                for u in fit_steps:
                    Z = rows[u - 1].float() / math.sqrt(r)
                    al = w_fit[u].item()
                    if lev == "row":
                        mr = torch.poisson(torch.ones(r, device=dev), generator=bgen)
                        Z = Z * (mr * r / mr.sum().clamp_min(1.0)).sqrt().unsqueeze(1)
                    elif lev == "block":
                        al *= torch.poisson(torch.ones(1, device=dev), generator=bgen).item()
                    else:
                        al *= mc[u // CHUNK].item()
                    wsum += al
                    if al > 0:
                        M.addmm_(Z.T, Z, alpha=al)
                M.mul_(w_fit.sum().item() / wsum)           # a resampled weighted mean keeps the weight sum
                ls, Vs = eig_top(whiten(M, tau, g))
                Us, Ks, es = Vs[:, d - k:].contiguous(), ls[d - k:], ls[:d - k].mean()
                del Vs
                res["opt"].append(against(Us, Ks, es, Cw))
                if lev == "chunk":
                    sth = Stats(rows, r, g, Us, t, tau, a.delta, steps=held_steps)
                    wh = hajek(w_held, mc[torch.arange(t + 1, device=dev) // CHUNK])
                    ahs, trs = sth.scalars(wh)
                    res["held"].append(scale(Ks, es, ahs, trs, d).item())
                    del sth
                    if a.do_e:                              # D re-estimated from the resample, truth whitened the same way
                        taus = M.diagonal().amax()
                        gs_ = (M.diagonal() / taus + a.delta).rsqrt()
                        le, Ve = eig_top(whiten(M, taus, gs_))
                        res["opt_e"].append(against(Ve[:, d - k:].contiguous(), le[d - k:], le[:d - k].mean(), whiten(Tb, taus, gs_)))
                        del Ve
                del M, Us
            ms = lambda x: (sum(x) / len(x), (torch.tensor(x).std().item() if len(x) > 1 else None), len(x)) if x else None
            boot[lev] = dict(opt=ms(res["opt"]), held=ms(res["held"]), opt_e=ms(res["opt_e"]), raw=res, s=time.time() - tb)
            rec["boot"] = boot
            dump()
            fm = lambda v: "-" if v is None else f"{v[0]:.3f} (sd {v[1] if v[1] is None else round(v[1], 3)}, n {v[2]})"
            print(f"   {lev:10s} scale of the refit against the fit average {fm(boot[lev]['opt'])} | chunk-resampled held-out {fm(boot[lev]['held'])} | D refit {fm(boot[lev]['opt_e'])} [{boot[lev]['s']:.0f}s]", flush=True)
        if boot.get("chunk", {}).get("held"):
            rec["se_refit"] = boot["chunk"]["held"][1]
        rec["s"] = time.time() - ts
        dump()
        del Cw, V, U, st
        print(f"   step {t} done in {rec['s']:.0f}s (total {time.time() - t0w:.0f}s)", flush=True)

    for t in range(1, tmax + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        if s < 3:
            T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
            sk.observe(Z, t, cb)
        elif s == 3:
            d3.mul_(b).add_(Z.square().sum(0), alpha=1.0 - b)
        is_ref = due(t, every, warm) and sk.seen
        if is_ref and basis is not None and t in fsteps:
            fresh_all(t, basis)                             # the window that ends at this refresh
        if is_ref:
            sk.refresh(raws[t - 1], t)
            if t >= a.start:
                Tb, tau, Dp = coords()
                _, V = eig_top(whiten(Tb, tau, Dp.rsqrt()))
                basis = dict(U=sk.U.clone(), V=V[:, d - k:].contiguous(), step=t)
                del V, Tb
        if t in fsteps and basis is not None and not is_ref:
            fresh_all(t, basis)
            dump()
        if t in steps:
            insample(t)
    out["wall_s"] = time.time() - t0w
    dump()
    n_ok = len(out["insample"])
    print(f"SCALE_GAP_OK {a.side} in-sample rows {n_ok} of {len(steps)}, fresh rows {len(out['fresh'])}, wall {out['wall_s']:.0f}s", flush=True)
    sys.exit(0 if n_ok == len(steps) else 3)


# ----------------------------------------------------------------------------------------------------------------------
def summarize(a):
    res = {}
    for pth in sorted(glob.glob(os.path.join(a.summarize, "3.*.json"))):
        j = json.load(open(pth))
        res[j["side"]] = j
    L = []
    P = L.append
    f3 = lambda v: "   -  " if v is None else f"{v:6.3f}"
    bm = lambda rec, lev, key="opt": (rec.get("boot", {}).get(lev) or {}).get(key)
    bv = lambda rec, lev, key="opt": None if bm(rec, lev, key) is None else bm(rec, lev, key)[0]
    P("### Table 1. In-sample scale tr(Ŷ T_held) / d: observed, and predictions with the assumptions corrected one at a time")
    P("# obs ± se: se from the chunk bootstrap with refit where run (n replicates in Table 1b), else target-only. note: (5) flat, n = 25600. +w: n = 256 / Σw̃².")
    P("# +b G: Gaussian surrogate at the fit spectrum (b1: first-order general term of (5) at that spectrum). +c row / +a block / +lag chunk: multiplier bootstrap, refit scored on the fit average.")
    P("# +e: chunk bootstrap with D = diag of the resample. D3: observed with D from stream 3. sk: observed with the sketch basis (its refresh step) and in-sample scalars.")
    P(f"{'side':14s} step |    obs     se |   note     +w | +b(b1)   +b G | +c row +a block +lag chunk  +e | obs D3  obs sk(step)")
    for side in SIDES:
        for rec in res.get(side, {}).get("insample", []):
            se = rec.get("se_refit") or rec["se_target_only"]
            P(f"{side:14s} {rec['step']:4d} | {rec['observed']:6.3f} {se:6.3f} | {rec['pred_note']:6.3f} {rec['pred_weights']:6.3f} | {rec['first_order_gauss']['general']:6.2f} {f3(bv(rec, 'gauss'))} | "
              f"{f3(bv(rec, 'row'))} {f3(bv(rec, 'block'))}  {f3(bv(rec, 'chunk'))}  {f3(bv(rec, 'chunk', 'opt_e'))} | {rec['observed_D_stream3']:6.3f}  {f3(rec.get('observed_sketch_basis'))} ({rec.get('sketch_basis_step')})")
    P("")
    P("### Table 1b. Standard errors and controls of Table 1")
    P(f"{'side':14s} step | se target-only  se refit (n) | sd over replicates: G row block chunk | Gaussian flat surrogate vs (5) flat | replay value | obs vs stream 3")
    for side in SIDES:
        for rec in res.get(side, {}).get("insample", []):
            sd = lambda lev: "  -  " if bm(rec, lev) is None or bm(rec, lev)[1] is None else f"{bm(rec, lev)[1]:.3f}"
            nr = bm(rec, "chunk", "held")
            P(f"{side:14s} {rec['step']:4d} | {rec['se_target_only']:.4f}  {f3(rec.get('se_refit'))} ({nr[2] if nr else 0}) | {sd('gauss')} {sd('row')} {sd('block')} {sd('chunk')} | "
              f"{f3(bv(rec, 'gauss_flat'))} vs {rec['pred_weights']:.4f} | {f3(rec.get('ref_batch_top_D0'))} | {rec['observed_vs_stream3']:.3f}")
    P("")
    P("### Table 2. Effective independent rows per block (of 256), from the variance over blocks of s_ij in the fit eigenbasis (streams 3-5, lag-6 differences)")
    P("# κ = measured variance / Gaussian-row variance; n_eff = 256 / κ. rows: the part of κ carried by one row's fourth moment (independent rows). PR: participation ratio of the block Gram matrix.")
    P(f"{'side':14s} step | κ out (rows)  κ in (rows)  κ diag (rows)  κ level | n_eff out   in  diag level | lag-1 corr lag-6 | PR block / Gaussian | kurt diag level | ρ² off-diag of held-out in fit basis")
    for side in SIDES:
        for rec in res.get(side, {}).get("insample", []):
            ps = rec.get("pairs")
            if not ps:
                continue
            r = res[side]["r"]
            P(f"{side:14s} {rec['step']:4d} | {ps['kappa_out']:6.1f} ({ps['kappa_out_rows']:5.1f}) {ps['kappa_in']:6.1f} ({ps['kappa_in_rows']:5.1f}) {ps['kappa_diag']:6.1f} ({ps['kappa_diag_rows']:5.1f}) {ps['kappa_lev']:7.1f} | "
              f"{r / ps['kappa_out']:6.1f} {r / ps['kappa_in']:5.1f} {r / ps['kappa_diag']:5.1f} {r / ps['kappa_lev']:5.1f} | {ps['lag1_corr_out']:+.3f} {ps['lag6_corr_out']:+.3f} | "
              f"{ps['pr_block']:6.1f} / {ps['pr_gauss']:6.1f} | {ps['kurt_diag_median']:5.1f} {ps['kurt_level']:5.1f} | {ps['rho2_out']:.2e}")
    P("")
    P("### Table 3. First-order formula (5) with the measured variances (per coordinate, +1)")
    P(f"{'side':14s} step | flat Gauss | spectrum Gauss (pairs outside validity) | flat + row 4th moments | flat + block variance | spectrum + block variance | observed | rows the flat formula needs for the observed")
    for side in SIDES:
        for rec in res.get(side, {}).get("insample", []):
            if "first_order_blocks" not in rec:
                continue
            d, k = res[side]["d"], res[side]["k"]
            need = 2.0 * (k + k * (k - 1) / 2 + 1 + k * (d - k)) / (d * max(rec["observed"] - 1.0, 1e-9))
            P(f"{side:14s} {rec['step']:4d} | {rec['pred_weights']:6.3f} | {rec['first_order_gauss']['general']:7.2f} ({rec['first_order_gauss']['frac_pairs_outside']:.2f}) | {rec['first_order_rows']['flat']:6.3f} | "
              f"{rec['first_order_blocks']['flat']:6.3f} | {rec['first_order_blocks']['general']:8.2f} | {rec['observed']:6.3f} | {need:7.0f} total = {need * rec['sw2_fit']:5.1f} per block")
    P("")
    P("### Table 4. Fresh (cross-fitted) scale: observed against the running average, against the held-out blocks of the same window, and drift")
    P("# P7: 1 + 2k / ((n' - 2) d), n' = 256 n_fresh. +var: 1 + Σw'² [Σ_i CV²(K_i) + (d - k) CV²(ℓ)] / d from the block-to-block variance (streams 3-5). drift: held-out window scalars")
    P("# against the held-out running average (noise of the window removed to second order). +drift = drift + (+var) - 1. same-window = the fresh member against held-out blocks of (refresh, step].")
    P(f"{'side':14s} step basis variant    n_fr |    obs     se |     P7   +var +drift | same-window  se | drift     se   span  level | CV² per block: K median, level | blocks for 1% level s.e.")
    for side in SIDES:
        for rec in res.get(side, {}).get("fresh", []):
            if "fresh_scale" not in rec:
                continue
            P(f"{side:14s} {rec['step']:4d} {rec['basis_step']:5d} {rec['tag']:10s} {rec['n_fresh']:4d} | {rec['fresh_scale']:6.3f} {rec['fresh_se']:6.3f} | {rec['prop7']:6.4f} {rec['pred_matched_neff']:6.3f} {rec['pred_full']:6.3f} | "
              f"{rec['fresh_matched']:6.3f} {rec['fresh_matched_se']:6.3f} | {rec['drift_heldout']:6.3f} {f3(rec['drift_se'] if rec['drift_se'] < 1 else None)} {rec['drift_span']:6.3f} {rec['drift_level']:6.3f} | {rec['cv2_K_block_median']:.3f} {rec['cv2_level_block']:.4f} | {rec['cv2_level_block'] / 1e-4:7.0f}")
    P("")
    P("### Table 5. One row's fourth moments (1 = Gaussian) against the block-level variance ratio, and the split of the in-sample scale")
    P("# E x⁴/3 of one whitened row's projection on a retained (top) or complement fit eigenvector; E x_i² x_j² over out-of-span pairs (the elliptical factor if rows were elliptical).")
    P("# span: mean held-out a_i / in-sample K_i; level: held-out complement mean / in-sample ℓ (scale = [k span + (d - k) level] / d up to the weighting by 1 / K_i).")
    P(f"{'side':14s} step | E x⁴/3 top (median) comp | E x_i²x_j² out | κ out (blocks) | span  level | CV² of the block level")
    for side in SIDES:
        for rec in res.get(side, {}).get("insample", []):
            ps = rec["pairs"]
            P(f"{side:14s} {rec['step']:4d} | {ps['row_kurt_top']:5.2f} ({ps['row_kurt_top_median']:5.2f}) {ps['row_kurt_comp']:5.2f} | {ps['kappa_out_rows']:5.2f} | {ps['kappa_out']:6.1f} | "
              f"{rec['span_ratio']:5.3f} {rec['level_ratio']:5.3f} | {ps['cv2_level_block']:.4f}")
    n_i = sum(len(v.get("insample", [])) for v in res.values())
    n_f = sum(len([x for x in v.get("fresh", []) if "fresh_scale" in x]) for v in res.values())
    P("")
    P(f"SCALE_GAP_SUMMARY sides {len(res)} of {len(SIDES)}, in-sample rows {n_i}, fresh rows {n_f}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(a.summarize, "summary.txt"), "w").write(txt + "\n")
    return 0 if len(res) == len(SIDES) else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side")
    ap.add_argument("--rows", default=None)
    ap.add_argument("--steps", default="200,250,300")
    ap.add_argument("--fresh_steps", default="140,164,188,200,206,212,224,250,300")
    ap.add_argument("--main_step", type=int, default=250)
    ap.add_argument("--start", type=int, default=64)
    ap.add_argument("--window", type=int, default=120)
    ap.add_argument("--reps_main", type=int, default=4)
    ap.add_argument("--reps_other", type=int, default=2)
    ap.add_argument("--boot_cheap", type=int, default=400)
    ap.add_argument("--do_e", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--delta", type=float, default=1e-8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out")
    ap.add_argument("--summarize")
    a = ap.parse_args()
    if a.summarize:
        sys.exit(summarize(a))
    main_side(a)


if __name__ == "__main__":
    main()

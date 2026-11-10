"""Toy test of the step-response floor identity  F = (1/4) tr(J C)  and of its estimator.

Quadratic loss L(x) = 1/2 sum_i lam_i x_i^2 with n modes, minibatch gradient g = lam * x + xi, xi ~ N(0, diag c).
Nesterov momentum as in CurvatureWhitenLoRA (lora_playground/optim.py, cw_nesterov branch):
    m <- beta1 m + (1 - beta1) g,     mhat = beta1 m + (1 - beta1) g
and four steps u(mhat):
    sgdm     u = -ell * mhat                               (linear; the identity is exact as ell*lam -> 0)
    global   u = -S * mhat / ||mhat||                      (one normalization)
    block    u_b = -S_b * mhat_b / ||mhat_b||  per block   (stand-in for per-layer / per-direction normalization)
    polar    x is an (r x d) matrix, u = -s * polar(mhat)  (all singular values of the step equal s)
An ensemble of E runs started at x = 0 (so the mean iterate stays at 0 and E L is the floor) is run to stationarity.

Measured:
  F_true    ensemble mean of L(x) - L(ensemble-mean x), averaged over the last `late` steps
  trJC      the estimator of lora_playground/update_noise.py: at the frozen final state (x, m) of each member,
            redraw B minibatches, take the step u_b on each, and
                cross_cov = B/(B-1) * (mean_b <g_b, u_b> - <gbar, ubar>),   trJC = -cross_cov / kappa,
            kappa = (1 - beta1)(1 + beta1) the weight of the fresh gradient in mhat. Averaged over members;
            trJC_sd1 is the spread of the single-member estimate (the real probe uses one state).
  F_ema[b]  floor seen by a bias-corrected weight EMA of coefficient b over the last n_avg steps: L(x) - L(x_ema)
  ratio     F_true / (trJC / 4), and ratio_curved = F_true / ((1/4) trJC * share of tr C on modes with lam > 0)
`--row_conc q` puts the share q of tr C on one matrix row, so the polar step (and a block step with nb = r)
amplifies the quiet rows relative to the noisy one.
Spectrum options: `flat_share` puts that share of tr C on lam = 0 modes; `neg_share` on modes with
lam = -1 / (ell * T) (so ell |lam| T = 1 and the run stays bounded over the horizon).

Usage: python scripts/toy/step_response_floor.py --out results/toy/step_response_floor/all.json
CPU only (numpy), about a minute per polar configuration and seconds for the others.
"""
import argparse
import json
import math
import time

import numpy as np


def make_step(opt, S, n, nb, r):
    if opt == "sgdm":
        return lambda mh: -S * mh
    if opt == "global":
        return lambda mh: -S * mh / np.linalg.norm(mh, axis=-1, keepdims=True)
    if opt == "block":
        def f(mh):
            b = mh.reshape(*mh.shape[:-1], nb, n // nb)
            return (-S * b / np.linalg.norm(b, axis=-1, keepdims=True)).reshape(mh.shape)
        return f
    if opt == "polar":
        def f(mh):
            M = mh.reshape(*mh.shape[:-1], r, n // r)
            U, _, Vt = np.linalg.svd(M, full_matrices=False)
            return (-S * (U @ Vt)).reshape(mh.shape)
        return f
    raise ValueError(opt)


def run(opt, noise, ell_lam_max, flat_share, neg_share, a, rng):
    n, E, b1 = a.n, a.E, a.beta1
    kappa = (1 - b1) * (1 + b1)
    n_flat = int(round(n * flat_share)) if flat_share else 0
    n_neg = int(round(n * neg_share)) if neg_share else 0
    n_pos = n - n_flat - n_neg
    lam_pos = np.logspace(-math.log10(a.cond), 0.0, n_pos)
    ell_target = ell_lam_max                      # lam_max = 1
    T = int(min(a.T_max, max(a.T_min, 8.0 / (ell_target * lam_pos[0]))))
    lam = np.concatenate([lam_pos, np.zeros(n_flat), -np.ones(n_neg) / (ell_target * T)])
    c = np.concatenate([lam_pos ** (1.0 if noise == "fisher" else 0.0), np.ones(n_flat), np.ones(n_neg)])
    # shares of tr C: positive modes get 1 - flat_share - neg_share, split by the noise model
    c[:n_pos] *= (1 - flat_share - neg_share) / c[:n_pos].sum()
    if n_flat:
        c[n_pos:n_pos + n_flat] *= flat_share / n_flat
    if n_neg:
        c[n_pos + n_flat:] *= neg_share / n_neg
    perm = rng.permutation(n)                     # modes are not aligned with blocks / matrix rows
    lam, c = lam[perm], c[perm]
    if a.row_conc:                                # put the share row_conc of tr C on the first matrix row / block
        k0, tot = n // a.r, c.sum()
        c[:k0] *= a.row_conc * tot / c[:k0].sum()
        c[k0:] *= (1 - a.row_conc) * tot / c[k0:].sum()
    sd = np.sqrt(c)
    # step size giving the target effective learning rate ell = (step length) / ||mhat|| on pure noise
    s_hat = (1 - b1) ** 2 * ((1 + b1) ** 2 + b1 ** 4 / (1 - b1 ** 2))     # Var(mhat_i) / c_i at stationarity
    if opt == "sgdm":
        S = ell_target
    elif opt == "global":
        S = ell_target * math.sqrt(s_hat * c.sum())
    elif opt == "block":
        S = ell_target * math.sqrt(s_hat * c.sum() / a.nb)
    else:                                          # polar: Frobenius length s*sqrt(r) ~ ell * sqrt(s_hat tr C)
        S = ell_target * math.sqrt(s_hat * c.sum() / a.r)
    step = make_step(opt, S, n, a.nb, a.r)

    x = np.zeros((E, n)); m = np.zeros((E, n))
    ema = {b: np.zeros((E, n)) for b in a.ema}
    F_acc, ell_acc, k = 0.0, 0.0, 0
    for t in range(T):
        g = lam * x + sd * rng.standard_normal((E, n))
        m = b1 * m + (1 - b1) * g
        mh = b1 * m + (1 - b1) * g
        u = step(mh)
        x = x + u
        if t >= T - a.n_avg:
            for b in a.ema:
                ema[b] = b * ema[b] + (1 - b) * x
        if t >= T - a.late:
            loss = 0.5 * (lam * x ** 2).sum(1)
            xb = x.mean(0)
            F_acc += loss.mean() - 0.5 * (lam * xb ** 2).sum()
            ell_acc += np.linalg.norm(u, axis=1).mean() / np.linalg.norm(mh, axis=1).mean()
            k += 1
    loss = 0.5 * (lam * x ** 2).sum(1)
    F_ema = {}
    for b in a.ema:
        xe = ema[b] / (1 - b ** a.n_avg)
        F_ema[str(b)] = float((loss - 0.5 * (lam * xe ** 2).sum(1)).mean())
    # estimator at the frozen final state: B redraws per member
    B = a.B
    xi = sd * rng.standard_normal((B, E, n))
    gb = lam * x + xi
    mb = b1 * m + (1 - b1) * gb
    ub = step(b1 * mb + (1 - b1) * gb)
    cross = B / (B - 1) * ((gb * ub).sum(-1).mean(0) - (gb.mean(0) * ub.mean(0)).sum(-1))     # (E,)
    trJC_each = -cross / kappa
    trC_est = B / (B - 1) * ((gb ** 2).sum(-1).mean(0) - (gb.mean(0) ** 2).sum(-1))
    F_true, trJC = F_acc / k, trJC_each.mean()
    share_pos = c[lam > 0].sum() / c.sum()
    return dict(opt=opt, noise=noise, ell_lam_max=ell_lam_max, flat_share=flat_share, neg_share=neg_share, T=T,
                ell_eff=ell_acc / k, F_true=F_true, F_true_se=float(loss.std() / math.sqrt(E)),
                trJC=float(trJC), trJC_se=float(trJC_each.std() / math.sqrt(E)), trJC_sd1=float(trJC_each.std()),
                trC=float(c.sum()), trC_est=float(trC_est.mean()), ell_trC=float(ell_acc / k * c.sum()),
                ratio=float(F_true / (trJC / 4)), ratio_curved=float(F_true / (trJC / 4 * share_pos)),
                share_pos=float(share_pos), F_ema=F_ema, n_avg=a.n_avg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--nb", type=int, default=16, help="blocks of the block-normalized step")
    ap.add_argument("--r", type=int, default=8, help="rows of the polar step's matrix (n / r columns)")
    ap.add_argument("--E", type=int, default=512)
    ap.add_argument("--B", type=int, default=32)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--cond", type=float, default=30.0, help="lam_max / lam_min of the positive modes")
    ap.add_argument("--T_min", type=int, default=3000)
    ap.add_argument("--T_max", type=int, default=6000)
    ap.add_argument("--late", type=int, default=400)
    ap.add_argument("--n_avg", type=int, default=500)
    ap.add_argument("--ema", type=float, nargs="*", default=[0.9, 0.98, 0.99, 0.995])
    ap.add_argument("--opts", nargs="*", default=["sgdm", "global", "block", "polar"])
    ap.add_argument("--ells", type=float, nargs="*", default=[0.05, 0.5, 1.5])
    ap.add_argument("--row_conc", type=float, default=0.0,
                    help="share of tr C placed on the first of the r matrix rows (anisotropic noise for the polar / "
                         "block steps); runs the all-positive iso configurations only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rows = []
    cfgs = [(noise, e, 0.0, 0.0) for noise in ("iso", "fisher") for e in a.ells]
    cfgs += [("fisher", 0.5, 0.5, 0.0), ("fisher", 0.5, 0.0, 0.11), ("fisher", 0.05, 0.0, 0.11)]
    if a.row_conc:
        cfgs = [("iso", e, 0.0, 0.0) for e in a.ells]
    for noise, e, fl, ng in cfgs:
        for opt in a.opts:
            t0 = time.time()
            r = run(opt, noise, e, fl, ng, a, rng)
            rows.append(r)
            print(f"{opt:6s} {noise:6s} ell*lam_max {e:<4g} flat {fl:<4g} neg {ng:<4g} T {r['T']:5d} | ell_eff {r['ell_eff']:.3f} "
                  f"F_true {r['F_true']:.4e} trJC/4 {r['trJC'] / 4:.4e} (se {r['trJC_se'] / 4:.1e}, 1-state sd {r['trJC_sd1'] / 4:.1e}) "
                  f"ell*trC/4 {r['ell_trC'] / 4:.4e} | ratio {r['ratio']:.3f} curved {r['ratio_curved']:.3f} "
                  f"| ema " + " ".join(f"{v / r['F_true']:.2f}" for v in r["F_ema"].values()) + f" ({time.time() - t0:.0f}s)",
                  flush=True)
            json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

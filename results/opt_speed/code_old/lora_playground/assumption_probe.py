"""Direct tests of the assumptions of docs/notes/sstar_rank_invariance.md (sections 5-6, Appendices C-D).

At a fixed checkpoint (factors + optimizer state), optionally with the adapter weights replaced by an averaged
("mean-path") adapter, n draws each reload the checkpoint, accumulate the factor gradient on fresh microbatches
(grad accum k), and take one optimizer step. Notation per adapted matrix (PEFT scale alpha/r = 1 in these runs):

    x   = (A.grad, B.grad) = (B^T g, g A^T)    factor gradient, unclipped        A side r x d_in, B side d_out x r
    xbar = E x, zeta = x - xbar, C = Cov(zeta)
    U   = B0 dA + dB A0                         first-order merged step;  S = median over matrices of sqrt(E||U||^2)
    u   = -U / S

Pass 1 (all n draws) stores every x_d on the host and records the ordinary step. Tests:

T1  r x r Grams per matrix and side: Gram(Y) = Y Y^T (A side) or Y^T Y (B side).
      noise Gram  Gn = 1/(n-1) sum_d Gram(x_d - mean x)            (per draw)
      mean Gram   Gm = Gram(mean x) - Gn / n                        (unbiased for Gram(xbar))
    eigenvalues of both, stable rank tr(Gm)/lambda_max(Gm), spike over noise lambda_max(Gm) / (tr(Gn)/r).
T2  Directional derivative of the step map at fixed optimizer state, for draw d < n2 with gradient x_d:
      Delta u(v) = [u(x_d + eps v) - u(x_d - eps v)] / (2 eps),  gamma(v) = <v, Delta u(v)> / ||v||^2
    (factor inner product = merged inner product, to first order), with
      v = xbar_{-d}  (mean of the other n-1 draws)  and  v = zeta' = (x_a - x_b)/sqrt 2,  a = n2+2d, b = n2+2d+1.
    eps = rel_eps ||x_d|| / ||v||. omega = mean gamma(xbar) / mean gamma(zeta'), jackknife SE over draws.
    xbar_{-d} carries estimation noise of covariance C/(n-1); the corrected omega removes it:
      gamma_c(xbar) = [mean <v,Kv> - mean <zeta',K zeta'>/(n-1)] / [mean ||v||^2 - tr C/(n-1)].
    stein_N = mean <zeta', Delta u(zeta')> (= tr(K C) = N by Stein's lemma), against N = -cross_cov / S.
    Checks: the injected step at eps = 0 reproduces draw 0's ordinary step; eps/2 on the first n_half draws.
T3  Projections of zeta_d onto n_dirs seeded random unit directions in factor space and onto the leave-one-out
    mean direction xbar_{-d}/||xbar_{-d}||: Shapiro-Wilk p-value, skewness, excess kurtosis per direction.
T4  Coefficient of variation over draws of ||U_d||_F: total (all matrices) and per matrix (median reported).
T5  m = -cross_mean / S, N = -cross_cov / S as in update_noise.py (cross_mean bias-corrected), and S T m.
"""
from __future__ import annotations

import json
import math
import statistics

import torch

from .checkpoint import load_checkpoint
from .training_kernel import run_one_train_step


def _norm_name(n):
    return n.replace("_orig_mod.", "")


def load_ema_adapter(path, pairs, names):
    """{index: (A, B)} float32 tensors from a --save_ema_adapter file, matched by module name."""
    from safetensors.torch import load_file
    t = {_norm_name(k): v for k, v in load_file(path).items()}
    out = []
    for (A, B), n in zip(pairs, names):
        a, b = t[f"{_norm_name(n)}.A"], t[f"{_norm_name(n)}.B"]
        if a.shape != A.shape or b.shape != B.shape:
            raise ValueError(f"EMA adapter shape mismatch at {n}: {tuple(a.shape)} vs {tuple(A.shape)}")
        out.append((a.to(A.device), b.to(B.device)))
    return out


def _gram(Y, side):
    return Y @ Y.T if side == 0 else Y.T @ Y


def _stats(vals):
    """Shapiro-Wilk p, skewness, excess kurtosis of a 1-d sample."""
    from scipy import stats
    v = [float(x) for x in vals]
    return {"shapiro_p": float(stats.shapiro(v).pvalue), "skew": float(stats.skew(v)),
            "excess_kurtosis": float(stats.kurtosis(v))}


def _jackknife_ratio(a, b):
    """Ratio of means mean(a)/mean(b) and its jackknife SE over paired samples."""
    n = len(a)
    sa, sb = sum(a), sum(b)
    est = sa / sb
    loo = [(sa - a[i]) / (sb - b[i]) for i in range(n)]
    lm = sum(loo) / n
    se = math.sqrt((n - 1) / n * sum((x - lm) ** 2 for x in loo))
    return est, se


def assumption_probe(*, ckpt, bare_model, model, optimizer, scheduler, pairs, names, train_iter, train_loader,
                     n_draws, grad_accum, max_grad_norm, device, log, ema_adapter=None, n_t2=16, n_half=0,
                     rel_eps=1e-2, n_dirs=16, seed=0, horizon=2000):
    n = n_draws
    if n < 3 * n_t2:
        raise ValueError(f"T2 needs n_draws >= 3 n_t2 (pairs for zeta'); got n={n}, n_t2={n_t2}")
    ema = load_ema_adapter(ema_adapter, pairs, names) if ema_adapter else None
    P = len(pairs)

    def reload():
        meta = load_checkpoint(ckpt, bare_model=bare_model, optimizer=optimizer, scheduler=scheduler)
        if ema is not None:
            with torch.no_grad():
                for (A, B), (a, b) in zip(pairs, ema):
                    A.copy_(a.to(A.dtype)); B.copy_(b.to(B.dtype))
        return meta

    def factor_step(pre):
        with torch.no_grad():
            return [(A.float() - A0.float(), B.float() - B0.float()) for (A, B), (A0, B0) in zip(pairs, pre)]

    def merged_norms(pre, steps):
        with torch.no_grad():
            return [(B0.float() @ dA + dB @ A0.float()).norm().item() for (A0, B0), (dA, dB) in zip(pre, steps)]

    # ---------------- pass 1: gradients and ordinary steps ----------------
    X = [[None] * n for _ in range(P)]          # X[i][d] = (xA, xB) on host, float32, unclipped
    dsum = [None] * P                           # running sum of factor steps (device)
    cross = [0.0] * n                           # per draw: <x_d, step_d> summed over matrices
    unorm = [[0.0] * P for _ in range(n)]       # per draw, per matrix ||U_d||_F
    step0 = None
    meta = None
    for d in range(n):
        meta = reload()
        pre = [(A.detach().clone(), B.detach().clone()) for A, B in pairs]
        grads = []

        def grab():
            grads.extend((A.grad.detach().float().clone(), B.grad.detach().float().clone()) for A, B in pairs)
        _, _, train_iter, ns = run_one_train_step(model, optimizer, train_iter, train_loader, grad_accum_steps=grad_accum,
                                                  max_grad_norm=max_grad_norm, device=device, pre_step_callback=grab)
        gn = ns.get("grad_l2", 0.0)
        unclip = max(1.0, gn / max_grad_norm) if max_grad_norm and max_grad_norm > 0 else 1.0
        steps = factor_step(pre)
        unorm[d] = merged_norms(pre, steps)
        with torch.no_grad():
            for i in range(P):
                xA, xB = grads[i][0] * unclip, grads[i][1] * unclip
                dA, dB = steps[i]
                cross[d] += (xA * dA).sum().item() + (xB * dB).sum().item()
                if dsum[i] is None:
                    dsum[i] = [dA.clone(), dB.clone()]
                else:
                    dsum[i][0] += dA; dsum[i][1] += dB
                X[i][d] = (xA.cpu(), xB.cpu())
        if d == 0:
            step0 = [(a.cpu(), b.cpu()) for a, b in steps]
        del pre, grads, steps
        torch.cuda.empty_cache()
        log({"event": "assumption_draw", "draw": d, "grad_l2": gn, "unclip": unclip})

    # ---------------- per-matrix statistics (T1, T3 projections, T5 sums) ----------------
    gens = [torch.Generator(device=device) for _ in range(n_dirs)]
    for k, g in enumerate(gens):
        g.manual_seed(1_000_003 * (seed + 1) + k)
    Gdd = torch.zeros(n, n, dtype=torch.float64)          # <x_d, x_e> summed over all matrices and sides
    proj = torch.zeros(n, n_dirs, dtype=torch.float64)     # <x_d, theta_k> (unnormalised theta)
    th2 = torch.zeros(n_dirs, dtype=torch.float64)         # ||theta_k||^2
    mean_dot = 0.0                                         # <mean x, mean step>
    grad_mean2 = trC = 0.0
    per = []
    for i in range(P):
        rec = {"name": names[i]}
        for side, tag in ((0, "A"), (1, "B")):
            Xs = torch.stack([X[i][d][side] for d in range(n)]).to(device)      # n x (shape)
            M = Xs.mean(0)
            Z = Xs - M
            r = Xs.shape[1] if side == 0 else Xs.shape[2]
            Gn = sum(_gram(Z[d].double(), side) for d in range(n)) / (n - 1)
            Gm = _gram(M.double(), side) - Gn / n
            em = torch.linalg.eigvalsh(Gm).flip(0)
            en = torch.linalg.eigvalsh(Gn).flip(0)
            trm, trn = Gm.trace().item(), Gn.trace().item()
            rec[tag] = {"r": r, "eig_mean": em.cpu().tolist(), "eig_noise": en.cpu().tolist(),
                        "tr_mean": trm, "lmax_mean": em[0].item(), "tr_noise": trn, "lmax_noise": en[0].item(),
                        "stable_rank_mean": trm / em[0].item() if em[0].item() > 0 else float("nan"),
                        "stable_rank_noise": trn / en[0].item(),
                        "spike_over_noise": em[0].item() / (trn / r)}
            grad_mean2 += M.double().square().sum().item()
            trC += trn
            flat = Xs.reshape(n, -1).double()
            Gdd += (flat @ flat.T).cpu()
            for k in range(n_dirs):
                th = torch.randn(flat.shape[1], generator=gens[k], device=device, dtype=torch.float32).double()
                proj[:, k] += (flat @ th).cpu()
                th2[k] += th.square().sum().item()
            ds = dsum[i][side] / n
            mean_dot += (M.double() * ds.double()).sum().item()
            del Xs, M, Z, flat
        un = [unorm[d][i] for d in range(n)]
        mu = sum(un) / n
        rec["step_norm_mean"] = mu
        rec["step_norm_cv"] = statistics.stdev(un) / mu if mu > 0 else float("nan")
        rec["rms_step"] = math.sqrt(sum(u * u for u in un) / n)
        per.append(rec)
    torch.cuda.empty_cache()

    S = statistics.median(p["rms_step"] for p in per)
    unb = n / (n - 1)
    cross_cov = unb * (sum(cross) / n - mean_dot)
    cross_mean = mean_dot - cross_cov / n
    N = -cross_cov / S
    m = -cross_mean / S
    grad_mean2_unb = grad_mean2 - trC / n

    # T3: projections of zeta_d (mean-removed) on random directions, and on the leave-one-out mean direction
    pz = proj - proj.mean(0, keepdim=True)
    t3_rand = []
    for k in range(n_dirs):
        t3_rand.append(_stats((pz[:, k] / th2[k].sqrt()).tolist()))
    rs = Gdd.sum(1)
    tot = Gdd.sum()
    loo = []
    for d in range(n):
        xd_dot_mloo = (rs[d] - Gdd[d, d]) / (n - 1)
        mloo2 = (tot - 2 * rs[d] + Gdd[d, d]) / (n - 1) ** 2
        loo.append(((xd_dot_mloo - mloo2) / mloo2.sqrt()).item())
    t3_mean = _stats(loo)
    tot_norm = [math.sqrt(sum(u * u for u in unorm[d])) for d in range(n)]
    tmu = sum(tot_norm) / n

    # ---------------- pass 2: directional derivatives (T2) ----------------
    def inject(xs):
        """Optimizer step from the reloaded state with factor gradients xs (device, unclipped); returns factor steps."""
        reload()
        pre = [(A.detach().clone(), B.detach().clone()) for A, B in pairs]
        optimizer.zero_grad(set_to_none=True)
        tot2 = sum(a.double().square().sum() + b.double().square().sum() for a, b in xs).sqrt().item()
        sc = 1.0
        if max_grad_norm and max_grad_norm > 0:
            sc = min(1.0, max_grad_norm / (tot2 + 1e-6))     # torch.nn.utils.clip_grad_norm_'s factor
        for (A, B), (a, b) in zip(pairs, xs):
            A.grad = (a * sc).to(A.dtype); B.grad = (b * sc).to(B.dtype)
        optimizer.step()
        st = factor_step(pre)
        optimizer.zero_grad(set_to_none=True)
        return st, pre

    def dev(i, d):
        return X[i][d][0].to(device), X[i][d][1].to(device)

    msum = [(sum(X[i][d][0] for d in range(n)), sum(X[i][d][1] for d in range(n))) for i in range(P)]   # host

    def fdot(u, v):
        return sum((a.double() * c.double()).sum().item() + (b.double() * e.double()).sum().item()
                   for (a, b), (c, e) in zip(u, v))

    # eps = 0 check: injected draw-0 gradient reproduces draw 0's ordinary step
    st, _ = inject([dev(i, 0) for i in range(P)])
    num = sum((a.cpu() - a0).square().sum().item() + (b.cpu() - b0).square().sum().item()
              for (a, b), (a0, b0) in zip(st, step0))
    den = sum(a0.square().sum().item() + b0.square().sum().item() for a0, b0 in step0)
    eps0_rel = math.sqrt(num / den)
    log({"event": "assumption_eps0_check", "rel_diff": eps0_rel})
    del st

    t2 = []
    for d in range(n_t2):
        a_idx, b_idx = n_t2 + 2 * d, n_t2 + 2 * d + 1
        xd = [dev(i, d) for i in range(P)]
        vbar = [(((msum[i][0] - X[i][d][0]) / (n - 1)).to(device), ((msum[i][1] - X[i][d][1]) / (n - 1)).to(device))
                for i in range(P)]
        vz = [((X[i][a_idx][0] - X[i][b_idx][0]).to(device) / math.sqrt(2),
               (X[i][a_idx][1] - X[i][b_idx][1]).to(device) / math.sqrt(2)) for i in range(P)]
        xn = math.sqrt(fdot(xd, xd))
        row = {"draw": d, "pair": [a_idx, b_idx], "x_norm2": xn ** 2}
        for tag, v in (("xbar", vbar), ("zeta", vz)):
            v2 = fdot(v, v)
            scales = [1.0, 0.5] if d < n_half else [1.0]
            for sc in scales:
                eps = sc * rel_eps * xn / math.sqrt(v2)
                sp, _ = inject([(a + eps * c, b + eps * e) for (a, b), (c, e) in zip(xd, v)])
                sm, _ = inject([(a - eps * c, b - eps * e) for (a, b), (c, e) in zip(xd, v)])
                diff = [(p1 - m1, p2 - m2) for (p1, p2), (m1, m2) in zip(sp, sm)]
                vKv = -fdot(v, diff) / (2 * eps * S)       # <v, Delta u>, Delta u per unit S
                key = tag if sc == 1.0 else f"{tag}_half"
                row[key] = {"eps": eps, "v_norm2": v2, "vKv": vKv, "gamma": vKv / v2}
                del sp, sm, diff
        t2.append(row)
        del xd, vbar, vz
        torch.cuda.empty_cache()
        log({"event": "assumption_t2_draw", "draw": d, "gamma_xbar": row["xbar"]["gamma"],
             "gamma_zeta": row["zeta"]["gamma"]})

    gx = [r_["xbar"]["gamma"] for r_ in t2]
    gz = [r_["zeta"]["gamma"] for r_ in t2]
    omega, omega_se = _jackknife_ratio(gx, gz)
    # bias-corrected: remove the estimation noise of xbar_{-d} (covariance C/(n-1)) from <v,Kv> and ||v||^2
    vkv_x = [r_["xbar"]["vKv"] for r_ in t2]
    v2_x = [r_["xbar"]["v_norm2"] for r_ in t2]
    vkv_z = [r_["zeta"]["vKv"] for r_ in t2]
    gz_mean = sum(gz) / len(gz)
    nn = len(t2)

    def omega_c(idx):
        a = sum(vkv_x[j] for j in idx) / len(idx) - sum(vkv_z[j] for j in idx) / len(idx) / (n - 1)
        b = sum(v2_x[j] for j in idx) / len(idx) - trC / (n - 1)
        return (a / b) / (sum(gz[j] for j in idx) / len(idx)), a / b
    oc, gxc = omega_c(range(nn))
    loo_oc = [omega_c([j for j in range(nn) if j != k])[0] for k in range(nn)]
    lm = sum(loo_oc) / nn
    oc_se = math.sqrt((nn - 1) / nn * sum((x - lm) ** 2 for x in loo_oc))
    lin = {}
    if n_half:
        for tag in ("xbar", "zeta"):
            lin[tag] = [r_[f"{tag}_half"]["gamma"] / r_[tag]["gamma"] for r_ in t2 if f"{tag}_half" in r_]
    stein_N = sum(vkv_z) / nn

    def side_sum(tag, key_num, key_den, den_scale=None):
        num = sum(p[tag][key_num] for p in per)
        den = sum(p[tag][key_den] / (p[tag]["r"] if den_scale else 1) for p in per)
        return num / den

    summary = {
        "step": meta["step"] if meta else None, "n_draws": n, "grad_accum": grad_accum, "n_t2": n_t2,
        "ema_adapter": ema_adapter, "lr": scheduler.get_last_lr()[0], "S": S, "horizon_T": horizon,
        # T1
        **{f"stable_rank_mean_{t}_summed": side_sum(t, "tr_mean", "lmax_mean") for t in ("A", "B")},
        **{f"stable_rank_mean_{t}_median": statistics.median(p[t]["stable_rank_mean"] for p in per) for t in ("A", "B")},
        **{f"stable_rank_noise_{t}_median": statistics.median(p[t]["stable_rank_noise"] for p in per) for t in ("A", "B")},
        **{f"spike_over_noise_{t}_summed": side_sum(t, "lmax_mean", "tr_noise", den_scale=True) for t in ("A", "B")},
        **{f"spike_over_noise_{t}_median": statistics.median(p[t]["spike_over_noise"] for p in per) for t in ("A", "B")},
        "snr_f": grad_mean2_unb / trC, "grad_mean2_unbiased": grad_mean2_unb, "trC": trC,
        # T2
        "omega": omega, "omega_se": omega_se, "gamma_xbar": sum(gx) / nn, "gamma_zeta": gz_mean,
        "omega_corrected": oc, "omega_corrected_se": oc_se, "gamma_xbar_corrected": gxc,
        "stein_N": stein_N, "N": N, "stein_N_over_N": stein_N / N if N else float("nan"),
        "eps0_rel_diff": eps0_rel,
        "linearity_half_over_full": {k: (sum(v) / len(v) if v else None) for k, v in lin.items()},
        # T3
        "shapiro_pass_frac_random": sum(s["shapiro_p"] > 0.05 for s in t3_rand) / n_dirs,
        "shapiro_p_xbar_dir": t3_mean["shapiro_p"],
        # T4
        "step_norm_cv_total": statistics.stdev(tot_norm) / tmu,
        "step_norm_cv_median": statistics.median(p["step_norm_cv"] for p in per),
        # T5
        "m": m, "m_over_N": m / N if N else float("nan"), "STm": S * horizon * m,
        "cross_cov": cross_cov, "cross_mean": cross_mean,
    }
    out = {"summary": summary, "t2_draws": t2, "t2_linearity_ratios": lin,
           "t3_random_dirs": t3_rand, "t3_xbar_dir": t3_mean, "t3_xbar_dir_proj": loo,
           "step_norm_total": tot_norm, "per_matrix": per}
    log({"event": "assumption_probe", **summary})
    return out


def write(results, path):
    with open(path, "w") as f:
        json.dump(results, f)

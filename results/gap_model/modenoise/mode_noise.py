"""Per-mode noise against curvature on the mean map (docs/notes/gap_model.md, Part A'): tests C = cH mode by mode.

Runs train_lora.py unchanged (the checkpoint's own command, as results/eos_probe/run_unit_v.sh) with
lora_playground.precond_sharpness._measure_mean replaced IN THIS PROCESS ONLY by `measure_mode_noise` below, which
builds the same operator as the eos_probe _r/_h units (noise-averaged mean map M = P_eff^1/2 G P_eff^1/2, P_eff from
128 held-out sequences, G = token-mean GN on the first 32; precond_sharpness.py:766) and then, at the one read:
  1. Lanczos (40 steps, full reorthogonalisation, fp32 host basis) from P_eff^1/2 K g_ho, exactly as _measure_mean;
     all 40 Ritz pairs (theta_k, e_k), with the Lanczos residual bound beta_m |y_mk| per pair;
  2. 20 random unit vectors r_j (Rademacher / sqrt(D)), with their Rayleigh quotients r^T M r (one product each);
  3. per-sequence noise: for each of the 128 held-out sequences c, u_c = P_eff^1/2 K g_c (g_c the sequence's token-mean
     gradient), and the projections v^T u_c on every Ritz and random vector v;
     n_v = Var_c(v^T u_c) / b_seq (b_seq = 16): the noise variance along v of ONE OPTIMIZER STEP's gradient (the
     floor_test convention: Cov of the B16 step gradient = Cov_seq / 16 for independent sequences);
     also tr(P Cov_step) = sum_c ||u_c - u_bar||^2 / (n - 1) / b_seq, the full-covariance counterpart of trPCov_mean.
  C = cH per mode means n_v / (v^T M v) = c for every v.
Output: torch.save of a dict at $MODE_NOISE_OUT. Env as the eos_probe units (LORA_SHARP_MEAN=1 ...).
usage (one GPU): MODE_NOISE_OUT=<file.pt> python results/gap_model/modenoise/mode_noise.py <train_lora.py args>
"""
import os
import runpy
import sys
import time

import numpy as np
import torch

from lora_playground import precond_sharpness as ps

N_RITZ, N_RAND = 40, 20


def measure_mode_noise(opt, cap, deltas, probe, gprobe, *, ns, lanczos_iters, topk, b_seq, seed, basis_budget):
    from nlalib.lanczos import lanczos_full
    from nlalib.polar import Sandwich
    t0 = time.time()
    fm = ps.build(opt, cap)
    ps.fit_scales(fm, deltas)
    nu = ps.momentum_noise_factor(fm.mu, fm.omega == fm.mu and fm.omega < 1.0)
    nf = len(fm.q)
    n = min(max(ns), len(probe.ctx))
    shapes = [fm.q[i].shape for i in range(nf)]
    sizes = [int(np.prod(s)) for s in shapes]

    def split(x):
        o, res = 0, []
        for s, k in zip(shapes, sizes):
            res.append(x[o:o + k].reshape(s)); o += k
        return res

    def cat(xs):
        return torch.cat([x.reshape(-1).double() for x in xs])

    def apply_A(x):
        zs = split(x)
        gs = gprobe.gn_apply([fm.k_out[i](zs[i].float()) for i in range(nf)])
        return cat([fm.k_in[i](gs[i]) for i in range(nf)])
    _, g_ho = gprobe.grad(fm.theta0)
    kg = [fm.k_in[i](g_ho[i]) for i in range(nf)]
    stats = ps.NoiseStats(fm)
    for g in ps.per_sequence_grads(probe, fm.theta0, range(n)):
        stats.add(g)
    parts, info = stats.mean_map(fm.scales, b_seq, nu, inplace=True)

    def half(x):
        return cat(ps.mean_half(parts, [z.double() for z in split(x)]))
    sand = Sandwich(half, apply_A)
    v0 = half(cat(kg))
    D = v0.numel()
    t1 = time.time()
    res = lanczos_full(sand, v0, N_RITZ, dot_dtype=torch.float32, gpu_rows=4, pin_host=False)
    a, b = np.asarray(res["alpha"]), np.asarray(res["beta"])
    m = len(a)
    T = np.diag(a) + np.diag(b[:m - 1], 1) + np.diag(b[:m - 1], -1)
    th, Y = np.linalg.eigh(T)
    order = np.argsort(th)[::-1]
    th, Y = th[order], Y[:, order]
    resid = np.abs(float(res["beta_last"]) * Y[m - 1, :])                   # Lanczos residual bound per Ritz pair
    Q = res["Qg"].cpu() if res.get("Qc") is None else torch.cat([res["Qg"].cpu(), res["Qc"]])
    E = (torch.as_tensor(Y.T.copy(), dtype=torch.float32) @ Q[:m].float())        # (m, D) host, unit rows
    del Q, res
    t2 = time.time()
    g = torch.Generator().manual_seed(1234 + int(seed))
    R = (torch.randint(0, 2, (N_RAND, D), generator=g, dtype=torch.int8).float() * 2 - 1) / float(np.sqrt(D))
    lam_r = []
    for j in range(N_RAND):
        r = R[j].to(v0.device, torch.float64)
        lam_r.append(float((r * sand(0, r)).sum()))
    t3 = time.time()
    proj, sq, usum = [], [], None
    for gc in ps.per_sequence_grads(probe, fm.theta0, range(n)):
        u = half(cat([fm.k_in[i](gc[i]) for i in range(nf)])).float().cpu()
        proj.append(torch.cat([E @ u, R @ u]).double())                         # no (m + N_RAND, D) copy
        sq.append(float((u.double() ** 2).sum()))
        usum = u.double() if usum is None else usum + u.double()
    Pm = torch.stack(proj)                                                       # (n, m + N_RAND)
    ubar2 = float((usum / n).pow(2).sum())
    trPCov = (sum(sq) - n * ubar2) / (n - 1) / b_seq
    nvar = Pm.var(0, unbiased=True) / b_seq
    out = dict(step=None, D=D, n_seq=n, b_seq=b_seq, nu=nu, theta=th.tolist(), ritz_resid=resid.tolist(),
               lam_rand=lam_r, n_ritz=nvar[:m].tolist(), n_rand=nvar[m:].tolist(), trPCov_full=trPCov,
               trPCov_kron=info["trPCov"], proj_mean=Pm.mean(0).tolist(), scales_median=float(np.median(fm.scales)),
               seconds=dict(setup=t1 - t0, lanczos=t2 - t1, rand=t3 - t2, noise=time.time() - t3))
    path = os.environ["MODE_NOISE_OUT"]
    torch.save(out, path)
    print(f"MODE_NOISE saved {path}: theta1 {th[0]:.3f} n/theta top5 "
          f"{[round(out['n_ritz'][k] / th[k], 8) for k in range(5)]} rand n/lam "
          f"{np.mean(out['n_rand']) / np.mean(lam_r):.3e} trPCov full {trPCov:.4f} kron {info['trPCov']:.4f}", flush=True)
    return {"mode_noise_out": path, "lambda_top_mean_n128": [float(x) for x in th[:20]]}


ps._measure_mean = measure_mode_noise
if __name__ == "__main__":
    sys.argv = ["train_lora.py"] + sys.argv[1:]
    runpy.run_path("/mnt/home/nghosh/lora/train_lora.py", run_name="__main__")

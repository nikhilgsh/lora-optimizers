"""Multiplicative noise: per-sequence dispersion of the preconditioned GN along the top modes of M (eos_seos.md §2).

Same operator and hook as results/gap_model/modenoise/mode_noise.py: train_lora.py runs unchanged from the checkpoint,
and precond_sharpness._measure_mean is replaced IN THIS PROCESS ONLY by `measure` below, which
  1. builds M = P_eff^1/2 G P_eff^1/2 (P_eff from 128 held-out sequences, G = token-mean GN on the first 32), Lanczos 40
     steps from P_eff^1/2 K g_ho; keeps the top N_TOP Ritz vectors and N_MID Ritz vectors from the band 0.6 <= theta < 2;
  2. adds N_RAND Rademacher unit vectors;
  3. for each of N_SEQ single held-out sequences zeta (probe.ctx[:N_SEQ]), forms y_zeta(v) = w_zeta M_zeta v with
     M_zeta = P_eff^1/2 K^T G_zeta K P_eff^1/2, G_zeta the token-mean GN of that one sequence (nlalib.curvature, exact
     JVP+VJP via probe.gn.gn_into_grad(idx=[zeta]), LoRA params); that call returns w_zeta G_zeta with
     w_zeta = n_tok(zeta) / mean n_tok over the 128 probe sequences, the weight a sequence carries in a minibatch's
     token-mean GN (up to the ratio estimator).
Per direction v: Mbar v = mean_zeta y_zeta, D2 = sum ||y_zeta - Mbar v||^2 / (n - 1), q_zeta = v^T y_zeta.
  r_vec(v) = D2 / ||Mbar v||^2                  (E||(G_zeta - G) v||^2 / ||G v||^2, per single sequence)
  r_ray(v) = Var(q_zeta) / mean(q)^2            (Rayleigh form; along an eigenvector = B* = S_V / S in 1-D)
Output: torch.save of a dict at $MULT_NOISE_OUT.
usage (one GPU): MULT_NOISE_OUT=<file.pt> python results/mult_noise/mult_noise.py <train_lora.py args>
"""
import os
import runpy
import sys
import time

import numpy as np
import torch

from lora_playground import precond_sharpness as ps

N_LANCZOS, N_TOP, N_MID, N_RAND = 40, 8, 4, 4
N_SEQ = int(os.environ.get("MULT_NOISE_NSEQ", "64"))


def measure(opt, cap, deltas, probe, gprobe, *, ns, lanczos_iters, topk, b_seq, seed, basis_budget):
    from nlalib.lanczos import lanczos_full
    from nlalib.polar import Sandwich
    path = os.environ["MULT_NOISE_OUT"]
    t0 = time.time()
    fm = ps.build(opt, cap)
    ps.fit_scales(fm, deltas)
    nu = ps.momentum_noise_factor(fm.mu, fm.omega == fm.mu and fm.omega < 1.0)
    nf = len(fm.q)
    n_noise = min(max(ns), len(probe.ctx))
    shapes = [fm.q[i].shape for i in range(nf)]
    sizes = [int(np.prod(s)) for s in shapes]

    def split(x):
        o, res = 0, []
        for s, k in zip(shapes, sizes):
            res.append(x[o:o + k].reshape(s)); o += k
        return res

    def cat(xs):
        return torch.cat([x.reshape(-1).double() for x in xs])

    def apply_with(pr):
        def apply_A(x):
            zs = split(x)
            gs = pr.gn_apply([fm.k_out[i](zs[i].float()) for i in range(nf)])
            return cat([fm.k_in[i](gs[i]) for i in range(nf)])
        return apply_A

    _, g_ho = gprobe.grad(fm.theta0)
    kg = [fm.k_in[i](g_ho[i]) for i in range(nf)]
    stats = ps.NoiseStats(fm)
    for g in ps.per_sequence_grads(probe, fm.theta0, range(n_noise)):
        stats.add(g)
    parts, info = stats.mean_map(fm.scales, b_seq, nu, inplace=True)

    def half(x):
        return cat(ps.mean_half(parts, [z.double() for z in split(x)]))
    sand = Sandwich(half, apply_with(gprobe))
    v0 = half(cat(kg))
    D = v0.numel()
    dev = v0.device
    t1 = time.time()
    res = lanczos_full(sand, v0, N_LANCZOS, dot_dtype=torch.float32, gpu_rows=4, pin_host=False)
    a, b = np.asarray(res["alpha"]), np.asarray(res["beta"])
    m = len(a)
    T = np.diag(a) + np.diag(b[:m - 1], 1) + np.diag(b[:m - 1], -1)
    th, Y = np.linalg.eigh(T)
    order = np.argsort(th)[::-1]
    th, Y = th[order], Y[:, order]
    resid = np.abs(float(res["beta_last"]) * Y[m - 1, :])
    mid = [k for k in range(m) if 0.6 <= th[k] < 2.0]
    mid = [mid[j] for j in np.linspace(0, len(mid) - 1, N_MID).round().astype(int)] if len(mid) >= N_MID else \
        list(range(m // 2, m // 2 + N_MID))
    pick = list(range(N_TOP)) + mid
    Q = res["Qg"].cpu() if res.get("Qc") is None else torch.cat([res["Qg"].cpu(), res["Qc"]])
    E = torch.as_tensor(Y[:, pick].T.copy(), dtype=torch.float32) @ Q[:m].float()        # (len(pick), D) unit rows
    del Q, res
    g = torch.Generator().manual_seed(4321 + int(seed))
    R = (torch.randint(0, 2, (N_RAND, D), generator=g, dtype=torch.int8).float() * 2 - 1) / float(np.sqrt(D))
    V = torch.cat([E, R])                                                                   # (nv, D) host
    kinds = ["top"] * N_TOP + ["mid"] * N_MID + ["rand"] * N_RAND
    theta_v = [float(th[k]) for k in pick] + [float("nan")] * N_RAND
    nv = V.shape[0]
    # inputs to G_zeta: X_v = K P^1/2 v, computed once (host, fp32)
    X = []
    for j in range(nv):
        hv = split(half(V[j].to(dev, torch.float64)))
        X.append([fm.k_out[i](hv[i].float()).cpu() for i in range(nf)])
    t2 = time.time()
    ntok = [float(mk.sum()) for mk in probe.masks[:N_SEQ]]   # probe.gn idx=[c] product = (n_c / nbar_probe) G_c
    ysum = torch.zeros(nv, D, dtype=torch.float32, device=dev)
    ysq = np.zeros(nv)
    q = np.zeros((N_SEQ, nv))
    per_seq_s = []
    for c in range(N_SEQ):
        tc = time.time()
        for j in range(nv):
            gs = probe.from_flat(probe.gn.gn_into_grad(probe.to_flat([x.to(dev) for x in X[j]]), idx=[c]).clone())
            y = half(cat([fm.k_in[i](gs[i]) for i in range(nf)]))
            ysum[j] += y.float()
            ysq[j] += float((y * y).sum())
            q[c, j] = float((V[j].to(dev, torch.float64) * y).sum())
        per_seq_s.append(time.time() - tc)
        if c == 0:
            print(f"MULT_NOISE first sequence {per_seq_s[0]:.1f} s for {nv} directions; projected {per_seq_s[0] * N_SEQ:.0f} s",
                  flush=True)
        if c + 1 in (8, 16, 32, N_SEQ):
            n = c + 1
            mbar = ysum / n
            mb2 = (mbar.double() ** 2).sum(1).cpu().numpy()
            D2 = (ysq - n * mb2) / (n - 1)
            qm, qv = q[:n].mean(0), q[:n].var(0, ddof=1)
            out = dict(n_seq=n, D=D, b_seq=b_seq, kinds=kinds, theta=theta_v, ritz_all=th.tolist(),
                       ritz_resid=[float(resid[k]) for k in pick] + [float("nan")] * N_RAND,
                       Mv_norm2=mb2.tolist(), D2=D2.tolist(), r_vec=(D2 / mb2).tolist(),
                       q_mean=qm.tolist(), q_var=qv.tolist(), r_ray=(qv / qm ** 2).tolist(), q=q[:n].tolist(),
                       ntok=ntok[:n], per_seq_s=per_seq_s,
                       seconds=dict(setup=t1 - t0, lanczos=t2 - t1, seq=time.time() - t2))
            torch.save(out, path)
            print(f"MULT_NOISE n={n}: " + " | ".join(
                f"{k}{j} th={theta_v[j]:.3g} r_vec={D2[j] / mb2[j]:.3g} r_ray={qv[j] / qm[j] ** 2:.3g}"
                for j, k in enumerate(kinds)), flush=True)
    return {"mult_noise_out": path, "lambda_top_mean_n128": [float(x) for x in th[:20]]}


ps._measure_mean = measure
if __name__ == "__main__":
    sys.argv = ["train_lora.py"] + sys.argv[1:]
    runpy.run_path("/mnt/home/nghosh/lora/train_lora.py", run_name="__main__")

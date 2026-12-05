"""Run train_lora.py with precond_sharpness's mean-map measurement replaced by one that also keeps the top-20 Ritz
vectors of H = P_eff^1/2 G P_eff^1/2 and projects saved steps onto them (no tracked file edited).

Operator (lora_playground/precond_sharpness.py `_measure_mean`, one noise size n = LORA_SHARP_NOISE_N): on the K-image
("Z space", same shapes as the factors), half(z) = sqrt(s) Wop^1/2 z (`mean_half`), apply_A(z) = K G K^T z, and
H = half o apply_A o half, so with M = K^T o half (Z space -> parameter space) P_eff = M M^T and H = M^T G M. Lanczos as
in `_measure_mean` (full reorthogonalisation, fp32 host basis, LORA_SHARP_MEAN_ITERS iterations, start half(K g_ho)).

Mode coordinates of a step Delta (parameter space), for Ritz pair (z_i, v_i), two ways:
  direct:      x_i = v_i^T M^-1 Delta,       M^-1 = half^-1 o K^-T,
               K^-T: A side Z = X_A^-1 (Delta / qw) (X on the right), B side Z = X_B^-1 (Delta / pw[:, None]) (left),
               X^-1 = I + U ((1 + kmh)^-1 - 1) U^T (from the deployed X = I + U kmh U^T); half^-1 = entrywise 1/sqrt(s W)
               in the (Vc, Vt) eigenbases;
  G-weighted:  x_i = Delta^T G M v_i / z_i.
Both equal the coefficient of Delta on the right eigenvector M v_i of P_eff G when v_i is an exact eigenvector.
Control: 20 random unit Gaussian directions w in Z space, y_w = w^T M^-1 Delta.

Steps: Delta_t = theta_t - theta_{t-1}, t = FF_STEP0+1 .. FF_STEP0+FF_NSTEPS, theta_t from FF_ITER_DIR/adapter_step<t>.
safetensors and theta_FF_STEP0 = the captured theta0. Outputs FF_OUT_modes.json / FF_OUT_modes.pt (coordinates),
FF_VEC_OUT (Ritz vectors, fp32, Z space)."""
import json
import os
import re
import runpy
import sys
import time

import numpy as np
import torch

from lora_playground import precond_sharpness as PS

ITER_DIR = os.environ["FF_ITER_DIR"]
STEP0 = int(os.environ["FF_STEP0"])
NSTEPS = int(os.environ["FF_NSTEPS"])
OUT = os.environ["FF_OUT"]
VEC_OUT = os.environ.get("FF_VEC_OUT", "")
NRAND = int(os.environ.get("FF_NRAND", "20"))
# Step noise in documents, not slots: a B16 step holds 16 x 3.85 documents (results/trace_reconcile/doc_count_check.json,
# train_docs_per_slot); _measure_mean's b_seq = 16 overstates the step noise by 3.85 (coordinator correction).
BSEQ = float(os.environ.get("FF_BSEQ", "61.6"))
DCHECK = os.environ.get("FF_DCHECK", "1" if os.path.basename(OUT) == "lin_cand_lr0.12" else "0") == "1"
DATA_DIR = "/mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32"


def d_check(fm, parts, probe, split, cat, dev, n_noise=48, accum=4, batch=4, seed=3):
    """Implied D = tr(P Cov_doc) / (16 tr(P Cov_B16)): Cov_doc from the per-document token-mean held-out gradients
    (probe's 128 contexts, as _measure_mean), Cov_B16 from n_noise real B16 training gradients (floor_test convention:
    seed-3 shuffled loader of the packed train split, batch 4 x accum 4, per-microbatch token-mean CE / accum).
    Three metrics P: I (raw), K^T K (whitened), P_eff = M M^T (mean map, this run's b_seq; the ratio does not depend
    on the overall scale of P_eff)."""
    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from lora_playground.data import PackingCollator
    from nlalib.curvature import math_sdpa
    nf = len(fm.q)

    def feats(gs):
        kg = [fm.k_in[i](gs[i].float()) for i in range(nf)]
        h = PS.mean_half(parts, [z.double() for z in kg])
        return [cat(gs, torch.float32), cat(kg, torch.float32), cat(h, torch.float32)]

    def acc(it):
        s1, s2, n = None, [0.0, 0.0, 0.0], 0
        for gs in it:
            fs = feats(gs)
            if s1 is None:
                s1 = [torch.zeros_like(f, dtype=torch.float64) for f in fs]
            for j, f in enumerate(fs):
                s1[j] += f.double(); s2[j] += float((f.double() ** 2).sum())
            n += 1
        return [(s2[j] - float((s1[j] ** 2).sum()) / n) / (n - 1) for j in range(3)], n

    t0 = time.time()
    tr_doc, n_doc = acc(PS.per_sequence_grads(probe, fm.theta0, range(len(probe.ctx))))
    print(f"FF dcheck held-out docs n={n_doc} {time.time() - t0:.0f}s", flush=True)
    ds = load_from_disk(os.path.join(DATA_DIR, "train"))
    dtype = next(probe.model.parameters()).dtype
    loader = iter(DataLoader(ds, batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(seed),
                             drop_last=True, collate_fn=PackingCollator(seq_length=2048, mask_dtype=dtype)))
    ps = [x.detach().to(p.dtype).requires_grad_(True) for x, p in zip(fm.theta0, probe.factors)]
    pd = dict(zip(probe.names, ps))

    def b16_grads():
        for b in range(n_noise):
            gs = [torch.zeros_like(x, dtype=torch.float32) for x in fm.theta0]
            for _ in range(accum):
                mb = next(loader)
                ntok = float((mb["labels"][:, 1:] != -100).sum())
                for j in range(mb["input_ids"].shape[0]):
                    c = {k: v[j:j + 1].to(dev) for k, v in mb.items()}
                    with torch.enable_grad(), math_sdpa():
                        kw = {k: v for k, v in c.items() if k != "labels"}
                        lg = torch.func.functional_call(probe.model, pd, (), kw).logits[0, :-1].float()
                        y = c["labels"][0, 1:]
                        L = torch.nn.functional.cross_entropy(lg, y, ignore_index=-100, reduction="sum") / (ntok * accum)
                        for g, gc in zip(gs, torch.autograd.grad(L, ps)):
                            g += gc.float()
                    del lg, L
            yield gs
    tr_b16, n_b16 = acc(b16_grads())
    out = {"n_doc": n_doc, "n_b16": n_b16, "seconds": time.time() - t0}
    for j, nm in enumerate(["I", "KtK", "Peff"]):
        out[f"trCov_doc_{nm}"] = tr_doc[j]; out[f"trCov_b16_{nm}"] = tr_b16[j]
        out[f"implied_D_{nm}"] = tr_doc[j] / (16.0 * tr_b16[j])
    print("FF dcheck", json.dumps(out), flush=True)
    return out


def _key_to_name(k):
    """'_orig_mod.base_model...down_proj[default].A' -> 'base_model...down_proj.lora_A.default.weight'."""
    k = k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k
    m = re.fullmatch(r"(.*)\[(\w+)\]\.(A|B)", k)
    assert m, k
    return f"{m.group(1)}.lora_{m.group(3)}.{m.group(2)}.weight"


def _load_iterate(step, names):
    from safetensors.torch import load_file
    sd = load_file(os.path.join(ITER_DIR, f"adapter_step{step}.safetensors"))
    by = {_key_to_name(k): v for k, v in sd.items()}
    assert set(by) == set(names), (len(by), len(names), sorted(set(names) - set(by))[:3])
    return [by[n].float() for n in names]


def _kinv_T(opt, cap, fm):
    """Per factor: Delta -> K^-T Delta (inverse of fm.k_out), one-sided branch only."""
    assert PS._one_sided(opt)
    nf = len(fm.q)
    out = [None] * nf
    for idxs in PS._groups(opt.pairs):
        Qw, Pw = cap["dside"][tuple(idxs)]
        lr = cap["lowrank"].get(tuple(idxs))
        for j, i in enumerate(idxs):
            if lr is None:
                lri = None
            else:
                lri = {}
                for sd, v in lr.items():
                    v = tuple(x[j:j + 1] for x in v)
                    if sd in ("A", "B"):
                        U, mid, kmh = v
                        if kmh.dim() == 3:          # matrix core: (I + kmh)^-1 - I
                            I = torch.eye(kmh.shape[-1], dtype=kmh.dtype, device=kmh.device)
                            kinv = torch.linalg.inv(I + kmh) - I
                        else:
                            kinv = 1.0 / (1.0 + kmh) - 1.0
                        lri[sd] = (U, mid, kinv)
                    else:
                        assert not sd.endswith("_lp") and not sd.endswith("_dn"), sd
                        lri[sd] = v

            def f(side, z, _l=lri):
                return z if _l is None else opt._lowrank_isqrt(_l, side, z.unsqueeze(0))[0]
            qw, pw = Qw[j], Pw[j]
            out[2 * i] = lambda D, qw=qw, f=f: f("A", D / qw[None, :])
            out[2 * i + 1] = lambda D, pw=pw, f=f: f("B", D / pw[:, None])
    return out


def _half_inv(parts, zs):
    res = []
    for (Vc, Vt, sW, tr), z in zip(parts, zs):
        x = PS._rows(z.float(), tr)
        y = Vc @ ((Vc.T @ x @ Vt) / sW.clamp_min(1e-30)) @ Vt.T
        res.append(PS._rows(y, tr))
    return res


def measure_mean_modes(opt, cap, deltas, probe, gprobe, *, ns, lanczos_iters, topk, b_seq, seed, basis_budget):
    from nlalib.lanczos import lanczos_full, ritz_top
    from nlalib.polar import Sandwich
    t0 = time.time()
    b_seq_env = b_seq
    b_seq = BSEQ
    print(f"FF b_seq {b_seq_env} -> {b_seq} (documents per B16 step, D_docs = 3.85: "
          "results/trace_reconcile/doc_count_check.json)", flush=True)
    fm = PS.build(opt, cap)
    PS.fit_scales(fm, deltas)
    thr = PS.momentum_threshold(fm.mu, fm.omega)
    nu = PS.momentum_noise_factor(fm.mu, fm.omega == fm.mu and fm.omega < 1.0)
    nf = len(fm.q)
    n = min(max(ns), len(probe.ctx))
    m_iters = int(os.environ.get("LORA_SHARP_MEAN_ITERS", str(lanczos_iters)))
    k = int(os.environ.get("LORA_SHARP_MEAN_TOPK", "20"))
    shapes = [fm.q[i].shape for i in range(nf)]
    sizes = [int(np.prod(s)) for s in shapes]
    dev = fm.q[0].device

    def split(x):
        o, res = 0, []
        for s, kk in zip(shapes, sizes):
            res.append(x[o:o + kk].reshape(s)); o += kk
        return res

    def cat(xs, dt=torch.float64):
        return torch.cat([x.reshape(-1).to(dt) for x in xs])

    def apply_A(x):
        zs = split(x)
        gs = gprobe.gn_apply([fm.k_out[i](zs[i].float()) for i in range(nf)])
        return cat([fm.k_in[i](gs[i]) for i in range(nf)])

    _, g_ho = gprobe.grad(fm.theta0)
    kg = [fm.k_in[i](g_ho[i]) for i in range(nf)]
    stats = PS.NoiseStats(fm)
    it = PS.per_sequence_grads(probe, fm.theta0, range(len(probe.ctx)))
    while stats.n < n:
        stats.add(next(it))
    parts, info = stats.mean_map(fm.scales, b_seq, nu, inplace=True)
    del stats
    print(f"FF spectra done n={n} {time.time() - t0:.0f}s", flush=True)

    def half(x):
        return cat(PS.mean_half(parts, [z.double() for z in split(x)]))
    sand = Sandwich(half, apply_A)
    v0 = half(cat(kg))
    res = lanczos_full(sand, v0, m_iters, dot_dtype=torch.float32, gpu_rows=4, pin_host=False,
                       log=lambda s: print(s, flush=True))
    th, Wt, resid = ritz_top(res["alpha"], res["beta"], k, res["beta_last"])
    print(f"FF lanczos done {time.time() - t0:.0f}s top {th[:4]} edge {th[0] / thr:.3f}", flush=True)
    # Ritz vectors on the host, fp32 (k x D)
    Qg = res["Qg"].cpu()
    mrows = len(res["alpha"])
    Wt_t = torch.as_tensor(Wt, dtype=torch.float32)
    V = Wt_t[:Qg.shape[0]].T @ Qg
    if res["Qc"] is not None:
        V += Wt_t[Qg.shape[0]:mrows].T @ res["Qc"]
    del res, Qg
    V = V / V.norm(dim=1, keepdim=True)
    vnorm_check = float((V @ V.T - torch.eye(k)).abs().max())
    if VEC_OUT:
        torch.save({"theta": th, "V": V, "resid": resid, "shapes": [list(s) for s in shapes],
                    "names": gprobe.names}, VEC_OUT)
    # check: Rayleigh quotient / residual of the top Ritz vector with one more product
    v1 = V[0].to(dev).double()
    Hv = sand(0, v1)
    rq0 = float((v1 * Hv).sum()); res0 = float((Hv - rq0 * v1).norm())
    del Hv, v1
    # G-weighted coefficient vectors c_i = G M v_i / z_i (parameter space, host fp32)
    kinvT = _kinv_T(opt, cap, fm)
    Cg = torch.empty(k, V.shape[1], dtype=torch.float32)
    for i in range(k):
        vi = V[i].to(dev).double()
        u = [fm.k_out[f](z.float()) for f, z in enumerate(split(half(vi)))]
        Cg[i] = (cat(gprobe.gn_apply(u), torch.float32) / float(th[i])).cpu()
        if i == 0:   # inverse checks on u = M v_0: M^-1 u should return v_0
            zz = [kinvT[f](u[f]) for f in range(nf)]
            kchk = max(float((fm.k_out[f](zz[f]) - u[f]).norm() / u[f].norm().clamp_min(1e-30)) for f in range(nf))
            back = cat(_half_inv(parts, zz))
            minv_chk = float((back - vi).norm() / vi.norm())
        del vi, u
    print(f"FF G-weighted vectors done {time.time() - t0:.0f}s kinv {kchk:.2e} Minv {minv_chk:.2e}", flush=True)
    # steps
    names = gprobe.names
    prev = [x.float().cpu() for x in fm.theta0]
    xd = torch.zeros(k, NSTEPS, dtype=torch.float64); xg = torch.zeros_like(xd)
    yr = torch.zeros(NRAND, NSTEPS, dtype=torch.float64)
    dnorm = torch.zeros(NSTEPS, dtype=torch.float64); ynorm = torch.zeros_like(dnorm)
    d0_chk = None
    for t in range(NSTEPS):
        cur = _load_iterate(STEP0 + 1 + t, names)
        D = [c - p for c, p in zip(cur, prev)]
        prev = cur
        if t == 0:   # the continuation's first step vs this process's own step 2001
            d0_chk = float(torch.sqrt(sum(((a - b.cpu()) ** 2).sum() for a, b in zip(D, deltas))) /
                           torch.sqrt(sum((b.cpu() ** 2).sum() for b in deltas)))
        Dflat = cat(D, torch.float32)
        xg[:, t] = (Cg @ Dflat).double()
        Dd = [d.to(dev) for d in D]
        y = cat(_half_inv(parts, [kinvT[f](Dd[f]) for f in range(nf)]), torch.float32)
        ycpu = y.cpu()
        xd[:, t] = (V @ ycpu).double()
        gen = torch.Generator(device=dev).manual_seed(1234)
        for r in range(NRAND):
            w = torch.randn(y.numel(), generator=gen, device=dev, dtype=torch.float32)
            yr[r, t] = float((w @ y) / w.norm())
        dnorm[t] = float(Dflat.norm()); ynorm[t] = float(y.norm())
        del Dd, y, ycpu, Dflat, D
        print(f"FF step {STEP0 + 1 + t} done", flush=True)
    out = {"z": [float(x) for x in th], "z_over_zc": [float(x) / thr for x in th], "ritz_resid": [float(x) for x in resid],
           "thr": thr, "n_noise": n, "lanczos_iters": m_iters, "dim": int(V.shape[1]), "ritz_orth_err": vnorm_check,
           "top_rayleigh_recheck": rq0, "top_resid_recheck": res0, "kinvT_relerr": kchk, "Minv_relerr": minv_chk,
           "first_step_vs_continuation_relerr": d0_chk, "fit_resid_max": float(np.max(fm.fit_resid)),
           "trPCov": info["trPCov"], "seconds": time.time() - t0}
    torch.save({"x_direct": xd, "x_gweighted": xg, "y_random": yr, "delta_norm": dnorm, "y_norm": ynorm, **out},
               OUT + "_modes.pt")
    json.dump(out, open(OUT + "_modes.json", "w"), indent=1)
    print("FF_DONE", json.dumps(out), flush=True)
    out["b_seq"] = b_seq
    json.dump(out, open(OUT + "_modes.json", "w"), indent=1)
    if DCHECK:
        try:
            del Cg, V
            dc = d_check(fm, parts, probe, split, cat, dev)
            dc["b_seq"] = b_seq
            json.dump(dc, open(OUT + "_dcheck.json", "w"), indent=1)
        except Exception as e:   # the modes are already saved
            import traceback; traceback.print_exc()
            print("FF dcheck failed", repr(e), flush=True)
    return {"lambda_top_mean_ff": out["z"], "edge_ratio_mean_ff": out["z_over_zc"][0]}


PS._measure_mean = measure_mean_modes
print("FF modes wrap", PS.__file__, flush=True)
sys.argv = [os.path.join(os.getcwd(), "train_lora.py")] + sys.argv[1:]
runpy.run_path(os.path.join(os.getcwd(), "train_lora.py"), run_name="__main__")

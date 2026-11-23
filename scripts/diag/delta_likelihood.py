"""Choose the damping δ of the deployed Nystrom d-side metric by Gaussian likelihood (cross-validated shrinkage).

Metric family (the checkpoint's stored state, metric_vs_truth.applied_form; R = I + U'(K'-1)U'ᵀ, D0 = D_stored - δ_stored,
so D0 = q/q_max with max 1):
  relD  M_δ = (D0+δ)^½ R (D0+δ)^½           (the deployed diagonal-anchored damping; δ = 1e-4 is the stored metric)
  relL  M_δ = M0 + δ·λ_max(M0)·I,  M0 = D0^½ R D0^½   (λ_max-anchored)
Score, for an observation second moment H (d x d, any normalization; NEVER used to build M):
  J(M) = log det M + d·log(tr(M⁻¹H)/d)      (−2·log-likelihood per row of a zero-mean Gaussian with covariance c·M,
                                              minimized over the scale c; ½ΔJ = ΔKL at the best scale)
log det and tr(M⁻¹H) are closed form for relD (Σ log(D0+δ) + Σ log K'; Woodbury through R⁻¹ = I + U'(1/K'-1)U'ᵀ)
and come from one eigh of M0 for relL. Because M is independent of H, J is an unbiased-in-tr score for any rank of H:
finite-sample rank deficiency of H cannot make the selection degenerate (it only adds noise).
Two observation sources:
  oracle  H = the UNDAMPED held-out truth T (dside_kl_fit U-statistic) of each data block / fold — an oracle the
          optimizer never has (≈1536 microbatches at a frozen checkpoint): a measurement, not a training setting.
  preq    PREQUENTIAL: the checkpoint's metric (built only from the stream before it) scored on the B128 factor
          gradients of the next n steps of a resumed training stream (set_seed(seed + step), shuffled train loader,
          exactly what --resume_from draws), parameters FROZEN at the checkpoint; H_A = Σ_s g_Aᵀ g_A, H_B = Σ_s g_B g_Bᵀ
          (clipped as train.py clips, max_grad_norm over all LoRA params). Folds = first / second half of the steps.
Per block and anchoring: J on a δ grid (1e-8 … 1, 4 per decade) per fold and on the pooled H; δ*; ΔKL = ½(J(δ) − J*)
at 1e-5/1e-4/1e-3; r(δ) = (J(δ) − J*)/(J_iso − J*) (fraction of the gain over the identity lost); cross-fold
regret r of fold 0's δ* scored on fold 1 and vice versa. Noise floor: ν = ‖H_0 − H_1‖₂ / (2 λ_max(H̄)) (fold-difference
operator norm in λ_max units, comparable to relL's δ).
Usage:
  python scripts/diag/delta_likelihood.py oracle_dside --layers 3,11 --out results/damping_rescore/delta_lik_oracle_dside.json
  python scripts/diag/delta_likelihood.py oracle_q2 --out results/damping_rescore/delta_lik_oracle_dA15.json
  python scripts/diag/delta_likelihood.py oracle_depth --out results/damping_rescore/delta_lik_oracle_uB.json
  python scripts/diag/delta_likelihood.py preq --ckpt <ckpt_stepN> --n_steps 50 --out results/damping_rescore/delta_lik_preq_<N>.json
  python scripts/diag/delta_likelihood.py summary results/damping_rescore/delta_lik_*.json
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
from metric_vs_truth import applied_form, used_dense  # noqa: E402

GRID = [10 ** (e / 4) for e in range(-32, 1)]
REPORT = (1e-5, 1e-4, 1e-3)
ACC1125 = "/mnt/ceph/users/nghosh/dside_kl_fit/_step1125.pt,/mnt/ceph/users/nghosh/dside_kl_fit/b2__step1125.pt"
MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def jscale(ld, tr, d):
    return ld + d * math.log(tr / d)


def curves(D, U, K, delta, Hs):
    """Hs: list of d x d float64 observation moments (folds). Returns per-anchoring J arrays per fold and pooled."""
    dev = D.device
    D, d = D.double(), D.shape[0]
    D0 = D - delta
    info = dict(d=d, D0_min=D0.min().item(), D0_max=D0.max().item())
    D0 = D0.clamp_min(0)
    if U is not None:
        Up, Kp = applied_form(U.to(dev), K.to(dev))
        c, ldK = 1.0 / Kp - 1.0, Kp.log().sum().item()
    else:
        Up = None
        ldK = 0.0
    Hs = [0.5 * (H + H.T) for H in Hs]
    Hs = Hs + [sum(Hs)]
    out = {"relD": [[] for _ in Hs], "relL": [[] for _ in Hs], "iso": []}
    for k, H in enumerate(Hs):
        out["iso"].append(jscale(0.0, H.diagonal().sum().item(), d))
    for dl in GRID:
        Dd = D0 + dl
        ld = Dd.log().sum().item() + ldK
        if Up is not None:
            W = Dd.rsqrt()[:, None] * Up
        for k, H in enumerate(Hs):
            tr = (H.diagonal() / Dd).sum()
            if Up is not None:
                tr = tr + ((W * (H @ W)).sum(0) * c).sum()
            out["relD"][k].append(jscale(ld, tr.item(), d))
    # dense check of relD at the stored δ on the pooled H
    Ms = used_dense(D0 + delta, Up, Kp) if Up is not None else torch.diag(D0 + delta)
    Ms = 0.5 * (Ms + Ms.T)
    L = torch.linalg.cholesky(Ms)
    trs = torch.cholesky_solve(Hs[-1], L).diagonal().sum().item()
    j_dense = jscale(2 * L.diagonal().log().sum().item(), trs, d)
    j_closed = out["relD"][-1][min(range(len(GRID)), key=lambda i: abs(math.log(GRID[i] / delta)))]
    info["relD_dense_check"] = j_dense - j_closed
    assert abs(j_dense - j_closed) < 1e-6 * max(1.0, abs(j_dense)) + 1e-3, (j_dense, j_closed)
    del Ms, L
    M0 = used_dense(D0, Up, Kp) if Up is not None else torch.diag(D0)
    l0, V0 = torch.linalg.eigh(0.5 * (M0 + M0.T))
    del M0
    info["M0_neg_eigs"] = int((l0 < 0).sum())
    l0 = l0.clamp_min(0)
    lmax = l0[-1].item()
    info["M0_lmin_over_lmax"] = (l0[0] / lmax).item()
    ts = [((H @ V0) * V0).sum(0) for H in Hs]
    del V0
    for dl in GRID:
        lam = l0 + dl * lmax
        ld = lam.log().sum().item()
        for k, t in enumerate(ts):
            out["relL"][k].append(jscale(ld, (t / lam).sum().item(), d))
    # noise floor of the moment: fold-difference operator norm in λ_max(H̄) units
    from lora_playground.spectral import lambda_max_power_iter_psd_batched
    from nlalib.power import sigma_max_power_iter
    if len(Hs) == 3:
        sd, _ = sigma_max_power_iter(Hs[0] - Hs[1], n_iters=30)
        lm, _ = lambda_max_power_iter_psd_batched((0.5 * Hs[2]).unsqueeze(0), n_iters=30)
        info["noise_floor_nu"] = (0.5 * sd / lm[0]).item()
    return info, out


def digest(info, out):
    """δ*, flatness, cross-fold regret per anchoring (pooled = last entry)."""
    res = dict(info)
    for an in ("relD", "relL"):
        Js = out[an]
        per = []
        for k, J in enumerate(Js):
            i = min(range(len(J)), key=J.__getitem__)
            per.append(dict(dstar=GRID[i], edge=i in (0, len(J) - 1), Jstar=J[i], gain_iso=0.5 * (out["iso"][k] - J[i])))
        Jp, p = Js[-1], per[-1]
        den = out["iso"][-1] - p["Jstar"]
        r = [(j - p["Jstar"]) / den if den > 0 else float("nan") for j in Jp]
        ix = lambda v: min(range(len(GRID)), key=lambda i: abs(math.log(GRID[i] / v)))
        xf = []
        if len(Js) == 3:
            for a, b in ((0, 1), (1, 0)):
                ia = min(range(len(GRID)), key=Js[a].__getitem__)
                db = out["iso"][b] - per[b]["Jstar"]
                xf.append((Js[b][ia] - per[b]["Jstar"]) / db if db > 0 else float("nan"))
        res[an] = dict(dstar=p["dstar"], dstar_folds=[q["dstar"] for q in per[:-1]], edge=p["edge"],
                       gain_over_iso_nats=p["gain_iso"],
                       dKL_at={f"{v:g}": 0.5 * (Jp[ix(v)] - p["Jstar"]) for v in REPORT},
                       r_at={f"{v:g}": r[ix(v)] for v in REPORT}, r=r, J=Jp, crossfold_regret=xf)
    res["iso_J"] = out["iso"][-1]
    return res


def save(rows, path, extra=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    json.dump(dict(grid=GRID, rows=rows, **(extra or {})), open(path, "w"), indent=1)


def log(r):
    print(json.dumps({k: (v if k not in ("relD", "relL") else {kk: vv for kk, vv in v.items() if kk not in ("r", "J")})
                      for k, v in r.items()}), flush=True)


def cmd_oracle_dside(a):
    from mlp_wide_structure import load_acc, truth_block
    dev = torch.device("cuda")
    pays, meta = load_acc(a.acc)
    pays.sort(key=lambda p: p["meta"]["data_start"])
    pair = {(L, m): int(i) for i, (L, m) in meta["names"].items()}
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        for m in MODS:
            for s in "AB":
                t0 = time.time()
                i = pair[(L, m)]
                Hs = [truth_block(p, i, s, dev) for p in pays]
                D, U, K = (None if x is None else x.to(dev).double() for x in pays[0]["used"][f"{i}|{s}"])
                r = digest(*curves(D, U, K, meta["delta"], Hs))
                r.update(source="oracle_dside", layer=L, module=m, side=s, M_per_fold=[p["meta"]["M"] for p in pays],
                         sec=round(time.time() - t0, 1))
                rows.append(r)
                log(r)
                del Hs
                torch.cuda.empty_cache()
                save(rows, a.out)


def cmd_oracle_q2(a):
    from dside_kl_fit import ustat_T
    dev = torch.device("cuda")
    gp = [torch.load(f"{a.gdir}/q2_gather_L15_f{f}.pt", weights_only=False, mmap=True) for f in "AB"]
    m0 = gp[0]["meta"]
    Hs = [ustat_T(p["acc"]["H"].to(dev).double(), p["acc"]["S"].to(dev).double(), p["acc"]["M"], m0["accum"],
                  m0["lora_r"]) for p in gp]
    D, U, K = (x.to(dev).double() for x in gp[0]["extra"]["used_down_A"])
    r = digest(*curves(D, U, K, m0["delta"], Hs))
    r.update(source="oracle_q2", layer=15, module="down_proj", side="A", M_per_fold=[p["acc"]["M"] for p in gp])
    log(r)
    save([r], a.out)


def cmd_oracle_depth(a):
    from mlp_wide_structure import _depth_T
    dev = torch.device("cuda")
    bl = sorted((torch.load(f"{a.gdir}/depth_d{j}_step1125.pt", weights_only=False, mmap=True) for j in range(6)),
                key=lambda b: b["meta"]["data_start"])
    w0 = next(b for b in bl if b["extra"])["extra"]
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        t0 = time.time()
        Hs, Ms = [], []
        for half in (bl[:3], bl[3:]):
            T, _, M = _depth_T(half, L, dev)
            Hs.append(T)
            Ms.append(M)
        D, U, K = (x.to(dev).double() for x in w0[f"{L}|used_up_proj_B"])
        r = digest(*curves(D, U, K, bl[0]["meta"]["delta"], Hs))
        r.update(source="oracle_depth", layer=L, module="up_proj", side="B", M_per_fold=Ms, sec=round(time.time() - t0, 1))
        rows.append(r)
        log(r)
        del Hs
        torch.cuda.empty_cache()
        save(rows, a.out)


def cmd_preq(a):
    from transformers import set_seed

    from dside_kl_fit import load_frozen
    from metric_vs_truth import _NoStep, used_state
    from lora_playground.train import build_loaders, load_datasets
    from lora_playground.training_kernel import run_one_train_step

    dev = torch.device("cuda")
    t0 = time.time()
    layers = [int(x) for x in a.layers.split(",")]
    fz = load_frozen(a.ckpt, layers, dev, allow_product=a.via_step)
    ra, model, opt, idx, names = (fz[k] for k in ("ra", "model", "opt", "idx", "names"))
    assert a.via_step or not a.move, "--move needs --via_step (the deployed update is opt.step)"
    step_T = int(opt.pair_state[0]["step"])
    used = used_state(opt, idx)
    del fz["ck"]
    tok, tr_ds, ev_ds, _ = load_datasets(ra)
    set_seed(ra.seed + step_T)                     # train.py's reseed on --resume_from (non-replay resume)
    loader, _, _ = build_loaders(ra, tr_ds, ev_ds, tok, device=dev, use_bf16=True, world_size=1, rank=0)
    it = iter(loader)
    lora_all = [p for A, B in opt.pairs for p in (A, B)]
    nostep = _NoStep(lora_all)
    half = a.n_steps // 2
    H = {}
    for i in idx:
        A, B = opt.pairs[i]
        for h in (0, 1):
            H[(i, "A", h)] = torch.zeros(A.shape[1], A.shape[1], device=dev)
            H[(i, "B", h)] = torch.zeros(B.shape[0], B.shape[0], device=dev)
    model.train()
    gnorms = []
    print(json.dumps({"event": "loaded", "step": step_T, "precond": opt.precond, "via_step": a.via_step, "move": a.move,
                      "sec": round(time.time() - t0)}), flush=True)
    if a.via_step:
        return _preq_via_step(a, ra, model, opt, idx, names, used, loader, it, lora_all, H, half, step_T, t0, dev)
    for n in range(a.n_steps):
        _, _, it, _ = run_one_train_step(model, nostep, it, loader, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=None, device=dev)
        with torch.no_grad():
            gn = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.float()) for p in lora_all])).item()
            cl = min(1.0, ra.max_grad_norm / (gn + 1e-6)) if ra.max_grad_norm else 1.0
            gnorms.append(gn)
            h = 0 if n < half else 1
            for i in idx:
                gA, gB = opt.pairs[i][0].grad.float() * cl, opt.pairs[i][1].grad.float() * cl
                H[(i, "A", h)].addmm_(gA.T, gA)
                H[(i, "B", h)].addmm_(gB, gB.T)
        if (n + 1) % 5 == 0:
            print(json.dumps({"event": "step", "n": n + 1, "gnorm": gn, "sec": round(time.time() - t0)}), flush=True)
    del model, fz, nostep
    for p in lora_all:
        p.grad = None
    torch.cuda.empty_cache()
    rows = []
    for i in idx:
        for s in "AB":
            D, U, K = (None if x is None else x.to(dev).double() for x in used[(i, s)][:3])
            Hs = [H.pop((i, s, h)).double() for h in (0, 1)]
            r = digest(*curves(D, U, K, float(ra.precond_delta), Hs))
            r.update(source=f"preq_{step_T}", layer=names[i][0], module=names[i][1], side=s, nref=used[(i, s)][3],
                     n_steps_per_fold=[half, a.n_steps - half])
            rows.append(r)
            log(r)
            del Hs
        torch.cuda.empty_cache()
        save(rows, a.out, dict(step=step_T, n_steps=a.n_steps, gnorms=gnorms, frozen_params=True, ckpt=a.ckpt,
                               stream=f"set_seed({ra.seed}+{step_T}) shuffled train loader"))


def _preq_via_step(a, ra, model, opt, idx, names, used, loader, it, lora_all, H, half, step_T, t0, dev):
    """Observations read where the deployed estimator reads them: the real opt.step runs (train.py's clip, the
    schedule's lr at each step) and a wrapper on _lowrank_observe accumulates H_A = Σ g_Aᵀ C_B⁻¹ g_A,
    H_B = Σ g_B C_A⁻¹ g_Bᵀ (C⁻¹ = I under one-sided, the step's r x r slots under product). Frozen (default): the LoRA
    parameters are restored after every step, so only the optimizer state moves. --move keeps the update, so the
    stored metric is scored on gradients at the moving parameters (staleness)."""
    from lora_playground.train import build_scheduler
    from lora_playground.training_kernel import run_one_train_step

    assert len(opt.param_groups) == 1
    lr0 = float(ra.lr)
    for g in opt.param_groups:
        g["lr"] = g["initial_lr"] = lr0
    lam = build_scheduler(ra, opt).lr_lambdas[0]
    iset, seen = set(idx), {}
    orig = opt._lowrank_observe

    def observe(idxs, gA, PAinv, gB, QBinv, cb):
        h = cur["h"]
        for j, i in enumerate(idxs):
            if i not in iset:
                continue
            ga, gb = gA[j].float(), gB[j].float()
            wa = ga if PAinv is None else PAinv[j].float() @ ga
            wb = gb if QBinv is None else gb @ QBinv[j].float()
            H[(i, "A", h)].addmm_(ga.T, wa)
            H[(i, "B", h)].addmm_(wb, gb.T)
            seen[i] = seen.get(i, 0) + 1
        return orig(idxs, gA, PAinv, gB, QBinv, cb)

    opt._lowrank_observe = observe
    cur, gnorms, lrs, drift = {"h": 0}, [], [], []
    p0 = [p.detach().clone() for p in lora_all]
    for n in range(a.n_steps):
        cur["h"] = 0 if n < half else 1
        lr_n = lr0 * lam(step_T + n)
        for g in opt.param_groups:
            g["lr"] = lr_n
        lrs.append(lr_n)
        snap = None if a.move else [p.detach().clone() for p in lora_all]
        def gnorm_cb():   # post-clip norm, read before opt.step (the step releases the grads)
            with torch.no_grad():
                gnorms.append(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.float())
                                                                    for p in lora_all])).item())

        _, _, it, _ = run_one_train_step(model, opt, it, loader, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=ra.max_grad_norm, device=dev, pre_step_callback=gnorm_cb)
        with torch.no_grad():
            if snap is not None:
                for p, q in zip(lora_all, snap):
                    p.copy_(q)
            dd = sum((p.float() - q.float()).square().sum() for p, q in zip(lora_all, p0)).sqrt()
            drift.append((dd / sum(q.float().square().sum() for q in p0).sqrt()).item())
        assert all(seen.get(i, 0) == n + 1 for i in idx), ("observe not called once per step", n, seen)
        if (n + 1) % 5 == 0:
            print(json.dumps({"event": "step", "n": n + 1, "gnorm": gnorms[-1], "lr": lr_n, "rel_param_drift": drift[-1],
                              "sec": round(time.time() - t0)}), flush=True)
    opt._lowrank_observe = orig
    del model
    for p in lora_all:
        p.grad = None
    torch.cuda.empty_cache()
    rows = []
    for i in idx:
        for s in "AB":
            D, U, K = (None if x is None else x.to(dev).double() for x in used[(i, s)][:3])
            Hs = [H.pop((i, s, h)).double() for h in (0, 1)]
            r = digest(*curves(D, U, K, float(ra.precond_delta), Hs))
            r.update(source=f"preq{'_move' if a.move else ''}_{step_T}", layer=names[i][0], module=names[i][1], side=s,
                     nref=used[(i, s)][3], n_steps_per_fold=[half, a.n_steps - half])
            rows.append(r)
            log(r)
            del Hs
        torch.cuda.empty_cache()
        save(rows, a.out, dict(step=step_T, n_steps=a.n_steps, gnorms=gnorms, lrs=lrs, rel_param_drift=drift,
                               frozen_params=not a.move, via_step=True, precond=opt.precond, ckpt=a.ckpt,
                               stream=f"set_seed({ra.seed}+{step_T}) shuffled train loader"))


def cmd_summary(a):
    rows = []
    for f in a.files:
        rows += [dict(r, _file=os.path.basename(f)) for r in json.load(open(f))["rows"]]
    src = sorted({r["source"] for r in rows})
    out = {}
    for sname in src:
        R = [r for r in rows if r["source"] == sname]
        groups = {"all": R}
        for side in "AB":
            groups[f"side{side}"] = [r for r in R if r["side"] == side]
        for an in ("relD", "relL"):
            for g, rr in groups.items():
                if not rr:
                    continue
                worst = [max(r[an]["r"][k] for r in rr) for k in range(len(GRID))]
                med = [sorted(r[an]["r"][k] for r in rr)[len(rr) // 2] for k in range(len(GRID))]
                k = min(range(len(GRID)), key=worst.__getitem__)
                within = [GRID[j] for j in range(len(GRID)) if worst[j] <= 0.01]
                ds = sorted(r[an]["dstar"] for r in rr)
                out[f"{sname}|{an}|{g}"] = dict(n=len(rr), minimax_delta=GRID[k], minimax_worst_r=worst[k],
                                                deltas_worst_r_le_1pct=[min(within), max(within)] if within else None,
                                                dstar_min=ds[0], dstar_med=ds[len(ds) // 2], dstar_max=ds[-1],
                                                worst_r_at={f"{v:g}": worst[min(range(len(GRID)), key=lambda j: abs(math.log(GRID[j] / v)))]
                                                            for v in REPORT},
                                                median_r_at={f"{v:g}": med[min(range(len(GRID)), key=lambda j: abs(math.log(GRID[j] / v)))]
                                                             for v in REPORT})
                print(f"{sname:14s} {an} {g:5s} n={len(rr):3d} δ*[min/med/max]={ds[0]:.1e}/{ds[len(ds)//2]:.1e}/{ds[-1]:.1e} "
                      f"minimax δ={GRID[k]:.1e} worst r={worst[k]:.4f} r≤1% for δ∈{within and (f'{min(within):.1e}..{max(within):.1e}')} "
                      f"worst r@1e-5/1e-4/1e-3={[round(x, 4) for x in out[f'{sname}|{an}|{g}']['worst_r_at'].values()]}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


LOSS_PER_NAT = 4.3e-7   # results/damping_rescore/calib_lossnat.json mean_loss_per_nat (loss per KL nat of one layer)


def cmd_robust(a):
    """Per file (one setting): for each anchoring the uniform-δ worst-block regret r, the minimax δ, δ* spread, and
    the per-layer KL nats of a uniform δ (Σ over the layer's blocks of r·gain = ½(J(δ) − J*)), the excess nats of
    diagonal-anchored δ = 1e-4 over the setting's best uniform (anchoring, δ), and that excess × LOSS_PER_NAT."""
    G = len(GRID)
    ix = lambda v: min(range(G), key=lambda j: abs(math.log(GRID[j] / v)))
    out = {}
    for f in a.files:
        d = json.load(open(f))
        R = d["rows"]
        nl = len({r["layer"] for r in R})
        res = dict(n_blocks=len(R), n_layers=nl, step=d.get("step"), ckpt=d.get("ckpt"), frozen=d.get("frozen_params"),
                   precond=d.get("precond", "one-sided"))
        nats = {}
        # r is undefined where the family's best member does not beat the identity (gain <= 0, r = nan): such blocks
        # are left out of the r statistics and listed; nats come straight from ½(J(δ) − J*) and keep every block
        ok = {an: [r for r in R if r[an]["gain_over_iso_nats"] > 0] for an in ("relD", "relL")}
        res["blocks_no_gain_over_identity"] = {an: [f"L{r['layer']}.{r['module']}.{r['side']}" for r in R
                                                    if r[an]["gain_over_iso_nats"] <= 0] for an in ("relD", "relL")}
        for an in ("relD", "relL"):
            worst = [max(r[an]["r"][k] for r in ok[an]) for k in range(G)]
            nats[an] = [sum(0.5 * (r[an]["J"][k] - min(r[an]["J"])) for r in R) / nl for k in range(G)]
            k = min(range(G), key=worst.__getitem__)
            ds = sorted(r[an]["dstar"] for r in R)
            worst_blk = max(ok[an], key=lambda r: r[an]["r"][ix(1e-4)])
            res[an] = dict(minimax_delta=GRID[k], minimax_worst_r=worst[k], worst_r_at_1em4=worst[ix(1e-4)],
                           worst_block_at_1em4=f"L{worst_blk['layer']}.{worst_blk['module']}.{worst_blk['side']}",
                           median_r_at_1em4=sorted(r[an]["r"][ix(1e-4)] for r in ok[an])[len(ok[an]) // 2],
                           dstar_min=ds[0], dstar_med=ds[len(ds) // 2], dstar_max=ds[-1],
                           nats_per_layer_at_1em4=nats[an][ix(1e-4)],
                           best_uniform_delta_by_nats=GRID[min(range(G), key=nats[an].__getitem__)],
                           nats_per_layer_best=min(nats[an]),
                           r_at_1em4_le_2pct_frac=sum(r[an]["r"][ix(1e-4)] <= 0.02 for r in ok[an]) / len(ok[an]))
        best_w = min((res[an]["minimax_worst_r"], an) for an in ("relD", "relL"))
        best_n = min((min(nats[an]), an) for an in ("relD", "relL"))
        exc = nats["relD"][ix(1e-4)] - best_n[0]
        res.update(minimax_anchoring=best_w[1], minimax_delta=res[best_w[1]]["minimax_delta"],
                   minimax_worst_r=best_w[0],
                   diag1e4_worst_r_gap_over_minimax=res["relD"]["worst_r_at_1em4"] - best_w[0],
                   nats_best_anchoring=best_n[1], nats_best_delta=res[best_n[1]]["best_uniform_delta_by_nats"],
                   diag1e4_excess_nats_per_layer=exc, diag1e4_excess_loss=exc * LOSS_PER_NAT,
                   perblock_oracle_nats_per_layer_below_diag1e4=sum(r["relD"]["dKL_at"]["0.0001"] for r in R) / nl,
                   perblock_any_anchor_excess_nats_per_layer=sum(
                       0.5 * (r["relD"]["J"][ix(1e-4)] - min(min(r["relD"]["J"]), min(r["relL"]["J"]))) for r in R) / nl)
        out[os.path.basename(f)] = res
        print(f"{os.path.basename(f):58s} minimax {best_w[1]} δ={res['minimax_delta']:.1e} worst r={best_w[0]:.4f} | "
              f"worst r@1e-4 relD={res['relD']['worst_r_at_1em4']:.4f} ({res['relD']['worst_block_at_1em4']}) "
              f"relL={res['relL']['worst_r_at_1em4']:.4f} | δ* relD {res['relD']['dstar_min']:.0e}/{res['relD']['dstar_med']:.0e}/"
              f"{res['relD']['dstar_max']:.0e} | excess nats/layer={exc:.1f} (best {best_n[1]} {res['nats_best_delta']:.1e}) "
              f"loss≈{exc * LOSS_PER_NAT:.1e}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


def cmd_ridge(a):
    """Absolute-ridge view of finished preq outputs (validation set for an online floor rule). For each (out.json, ckpt)
    pair: reload only the checkpoint's optimizer state (no data), rebuild M0 = D0^½ R D0^½ (the stored metric with its
    floor δ_stored removed; D0 = D_stored − δ_stored = q/q_max, R the applied I + U'(K'−1)U'ᵀ, as curves() does), and
    take λ_max(M0) (power iteration, Rayleigh quotient). The relL family is exactly M0 + c·I with c = δ·λ_max(M0), so
    per pair-side: c grid, pooled-H J(c) and per-fold J(c), c* (pooled and per fold), edge flag."""
    from dside_kl_fit import load_frozen
    from metric_vs_truth import used_state
    from lora_playground.spectral import lambda_max_power_iter_psd_batched

    dev = torch.device(a.device)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for spec in a.pairs:
        f, ck = spec.split("=", 1)
        d = json.load(open(f))
        R = d["rows"]
        layers = sorted({r["layer"] for r in R})
        fz = load_frozen(ck, layers, dev, allow_product=True)
        opt, idx, names, ra = fz["opt"], fz["idx"], fz["names"], fz["ra"]
        used = used_state(opt, idx)
        key = {(names[i][0], names[i][1], s): (i, s) for i in idx for s in "AB"}
        assert int(opt.pair_state[0]["step"]) == d["step"], (opt.pair_state[0]["step"], d["step"])
        delta = float(ra.precond_delta)
        sides = []
        for r in R:
            D, U, K = (None if x is None else x.to(dev).double() for x in used[key[(r["layer"], r["module"], r["side"])]][:3])
            D0 = (D - delta).clamp_min(0)
            if U is not None:
                Up, Kp = applied_form(U, K)
                M0 = used_dense(D0, Up, Kp)
            else:
                M0 = torch.diag(D0)
            M0 = 0.5 * (M0 + M0.T)
            lm, _ = lambda_max_power_iter_psd_batched(M0.float().unsqueeze(0), n_iters=200)
            lmax = lm[0].item()
            J = r["relL"]["J"]
            k = min(range(len(J)), key=J.__getitem__)
            sides.append(dict(layer=r["layer"], module=r["module"], side=r["side"], d=r["d"], lmax_M0=lmax,
                              trace_M0_over_d=(M0.diagonal().sum() / M0.shape[0]).item(),
                              c_star=GRID[k] * lmax, c_star_edge=k in (0, len(J) - 1),
                              c_star_folds=[x * lmax for x in r["relL"]["dstar_folds"]],
                              c_over_lmax_star=GRID[k], iso_J=r["iso_J"],
                              c_grid=[g * lmax for g in GRID], J_c=J,
                              diagfloor_1e4_r=r["relD"]["r_at"]["0.0001"], relL_r_at_cstar=0.0,
                              noise_floor_nu=r.get("noise_floor_nu")))
            del M0
        res[os.path.basename(f)] = dict(ckpt=ck, step=d["step"], precond=d.get("precond", "one-sided"),
                                        frozen=d.get("frozen_params", True), stored_delta=delta, n_steps=d["n_steps"],
                                        M0_def="D0^1/2 (I + U'(K'-1)U'^T) D0^1/2, D0 = D_stored - delta_stored (max 1)",
                                        J_def="J(c) = logdet(M0 + cI) + d log(tr((M0 + cI)^-1 H)/d), H pooled over both folds",
                                        sides=sides)
        print(json.dumps({"file": os.path.basename(f), "n_sides": len(sides),
                          "c_star_range": [min(x["c_star"] for x in sides), max(x["c_star"] for x in sides)]}), flush=True)
        del fz, opt
        json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("oracle_dside"); p.add_argument("--acc", default=ACC1125); p.add_argument("--layers", default="3,11")
    p.add_argument("--out", required=True); p.set_defaults(f=cmd_oracle_dside)
    p = sp.add_parser("oracle_q2"); p.add_argument("--gdir", default="/mnt/ceph/users/nghosh/downA_structure")
    p.add_argument("--out", required=True); p.set_defaults(f=cmd_oracle_q2)
    p = sp.add_parser("oracle_depth"); p.add_argument("--gdir", default="/mnt/ceph/users/nghosh/mlp_wide_structure")
    p.add_argument("--layers", default="3,7,11,15"); p.add_argument("--out", required=True); p.set_defaults(f=cmd_oracle_depth)
    p = sp.add_parser("preq"); p.add_argument("--ckpt", required=True); p.add_argument("--n_steps", type=int, default=50)
    p.add_argument("--layers", default="3,11,15"); p.add_argument("--out", required=True)
    p.add_argument("--via_step", action="store_true", help="run the real opt.step and read H at _lowrank_observe "
                   "(needed for --precond product: the estimator weights g by the r x r slots)")
    p.add_argument("--move", action="store_true", help="with --via_step: keep the deployed update between scored steps")
    p.set_defaults(f=cmd_preq)
    p = sp.add_parser("summary"); p.add_argument("files", nargs="+"); p.add_argument("--out", default="")
    p.set_defaults(f=cmd_summary)
    p = sp.add_parser("ridge"); p.add_argument("pairs", nargs="+", help="<preq out.json>=<ckpt dir>")
    p.add_argument("--out", required=True); p.add_argument("--device", default="cpu"); p.set_defaults(f=cmd_ridge)
    p = sp.add_parser("robust"); p.add_argument("files", nargs="+"); p.add_argument("--out", default="")
    p.set_defaults(f=cmd_robust)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()

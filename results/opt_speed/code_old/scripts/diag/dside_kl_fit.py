"""How well does each d-side metric M approximate the d-side factor the Nystrom recipe's estimator targets?

TRUTH (kl-lowrank-polar-lora with --precond one-sided; optim.py:2014-2027 and the rr_est_identity branch
optim.py:4112-4124, _lowrank_observe optim.py:5044-5047): one-sided pins C_B = C_A = I_r in the ESTIMATOR, so the
observation is H_A = g_Aᵀ g_A / r (d_in x d_in) and H_B = g_B g_Bᵀ / r (d_out x d_out), g = the clipped, accum-averaged
factor gradient of one B128 optimizer step (no centering: --no-cw_center_stats, optim.py:4075-4076). The truth at
checkpoint step T is the parameter-frozen expectation
    T_A = E[g_Aᵀ g_A] / r,   T_B = E[g_B g_Bᵀ] / r     (g = the B128 = accum x microbatch gradient),
estimated from M = N * accum fresh microbatch gradients g_i (hooks on lora_A / lora_B, checked to sum to .grad) by
the U-statistic  E[g gᵀ] ∝ E[g_i g_iᵀ] + (accum-1) E[g_i g_jᵀ]_(i≠j)  (ustat_T), i.e. the same B128 target with every
microbatch a sample. The clip (max_grad_norm) is not applied; the number of B128 draws whose norm exceeds it is
recorded (clip_draws). Split halves = even / odd microbatches. Damped as metric_vs_truth does
(structure_kl.damp: T/λ_max + δ I, δ = --precond_delta).

METRICS M, each scored by the Gaussian KL at M's best overall scale (head_tail.kl_best_scale):
  nys      the metric step T+1 applies: D^1/2 (I + U (K - I) Uᵀ) D^1/2 (metric_vs_truth.used_state / used_dense)
  nys_D    its diagonal D alone
  diagT    diag(T̃): the best diagonal (PoLoRA-type oracle)
  orc256   diag(T̃) plus the top-256 KL-mass eigen-corrections of D_T^-1/2 T̃ D_T^-1/2 set exactly
           (structure_kl.lowrank; the oracle ceiling of a diagonal + rank-k fit at k = 256)
  I        identity
Headlines: closed(M) = 1 - KL(T̃‖M)/KL(T̃‖diag T̃).

INPUT-SIDE CHAIN (A side, per module), from per-token hooks on lora_A (x_t: module input, e_t = ∂L/∂(A x_t) ∈ R^r, so
A.grad = Σ_t e_t x_tᵀ before clipping):
    Sx  = E[x xᵀ]                (K-FAC input factor, all positions)
    Sw  = E[w x xᵀ], w_t = ‖e_t‖²  (per-token reweighting only; = E[g_Aᵀg_A] with cross-token terms dropped)
    G   = E[g_A,iᵀ g_A,i]         (one microbatch of 4 x 2048 tokens: the cross-token terms within it included)
    T_A = the truth above         (B128: the mean part weighted up by accum - 1 relative to G)
Per pair of these: KL both ways at the best scale, top-32 / top-256 eigenvector overlap (nlalib.spd.subspace_overlap),
λ_i/λ_1 and effective rank (nlalib.spd.effective_rank).

Usage (GPU): python scripts/diag/dside_kl_fit.py --ckpt <ckpt_stepN> --acc_out <ceph .pt> --out <json>
             python scripts/diag/dside_kl_fit.py --ckpt <ckpt_stepN> --acc_in <ceph .pt> --out <json>   (rescore only)
             python scripts/diag/dside_kl_fit.py --summarize results/dside_kl_fit
"""
import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from structure_kl import damp, logdet, lowrank  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402
from metric_vs_truth import _NoStep, run_args, used_dense, used_state  # noqa: E402

from nlalib.spd import effective_rank, subspace_overlap  # noqa: E402

MODS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
RATIO_IDX = (2, 8, 32, 128, 512)          # λ_i / λ_1 reported at these 1-based i
CHAIN = (("Sx", "Sw"), ("Sw", "G"), ("Sx", "G"), ("G", "T"))


def mm32(a, b):
    """a @ b in true fp32 (TF32 off for this product only)."""
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return a @ b
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


# ── scoring (CPU-testable) ─────────────────────────────────────────────────────

def score_side(T, used, delta, T0=None, T1=None, k=256):
    """KL(T̃‖M) at M's best scale for the five metrics; T, T0, T1 float64 (undamped); used = (D, U, K)."""
    Tt = damp(T, delta)
    ldT = logdet(Tt)
    D, U, K = used
    eye = torch.eye(T.shape[0], dtype=T.dtype, device=T.device)
    M = {"nys": used_dense(D, U, K) if U is not None else torch.diag(D), "nys_D": torch.diag(D),
         "diagT": torch.diag(Tt.diagonal()), f"orc{k}": lowrank(Tt, k), "I": eye}
    M["nys_damped"] = damp(M["nys"], delta)      # the metric damped exactly as the truth (λ_max-relative δ)
    kl = {n: kl_best_scale(Tt, S, ldT) for n, S in M.items()}
    out = {f"kl_{n}": v for n, v in kl.items()}
    out["kl_self"] = kl_best_scale(Tt, Tt, ldT)
    for n in ("nys", "nys_D", f"orc{k}", "I", "nys_damped"):
        out[f"closed_{n}"] = 1.0 - kl[n] / kl["diagT"]
    lc = lambda a, b: torch.corrcoef(torch.stack([a.log(), b.log()]))[0, 1].item()
    out["corr_logdiag_D_T"] = lc(D, T.diagonal().clamp_min(1e-300))
    if T0 is not None:
        A0, A1 = damp(T0, delta), damp(T1, delta)
        l0, l1 = logdet(A0), logdet(A1)
        out["split_kl"] = 0.5 * (kl_best_scale(A0, A1, l1) + kl_best_scale(A1, A0, l0))
        kd0 = kl_best_scale(A0, torch.diag(A0.diagonal()), l0)
        kd1 = kl_best_scale(A1, torch.diag(A1.diagonal()), l1)
        S = M["nys"]
        out["split_closed_nys"] = [1 - kl_best_scale(A0, S, l0) / kd0, 1 - kl_best_scale(A1, S, l1) / kd1]
        out["split_kl_diagT"] = [kd0, kd1]
    return out


def spectrum(X):
    lam, V = torch.linalg.eigh(0.5 * (X + X.T))
    lam, V = lam.flip(0), V.flip(1)
    lam1 = lam[0].clamp_min(1e-300)
    rat = {f"r{i}": (lam[i - 1] / lam1).item() for i in RATIO_IDX if i <= lam.numel()}
    return lam, V, dict(erank=effective_rank(lam).item(), **rat)


def chain_scores(mats, delta):
    """mats: name -> undamped float64 d x d. Spectra of each and pairwise KL / overlaps along CHAIN."""
    spec = {n: spectrum(X) for n, X in mats.items()}
    dm = {n: damp(X, delta) for n, X in mats.items()}
    ld = {n: logdet(X) for n, X in dm.items()}
    out = {"spec": {n: s[2] for n, s in spec.items()}}
    for a, b in CHAIN:
        out[f"{a}|{b}"] = dict(kl_ab=kl_best_scale(dm[a], dm[b], ld[a]), kl_ba=kl_best_scale(dm[b], dm[a], ld[b]),
                               ov32=subspace_overlap(spec[a][1][:, :32], spec[b][1][:, :32]).item(),
                               ov256=subspace_overlap(spec[a][1][:, :256], spec[b][1][:, :256]).item())
    out["corr_logdiag_Sx_T"] = torch.corrcoef(torch.stack(
        [mats["Sx"].diagonal().clamp_min(1e-300).log(), mats["T"].diagonal().clamp_min(1e-300).log()]))[0, 1].item()
    return out


# ── GPU pass ───────────────────────────────────────────────────────────────────

def check_stored_metric(opt, payload_ps, idx, used, LR):
    """Independent read of the checkpoint's compact sketch (raw lrUq/lrUs/lrK through LR._dq8, as share_lowrank) against
    used_state's U, K; orthonormality of U; and d of each side. Returns max relative error of R = I + U(K-I)Uᵀ."""
    worst = 0.0
    for i in idx:
        A, B = opt.pairs[i]
        for s, d in (("A", A.shape[1]), ("B", B.shape[0])):
            D, U, K = used[(i, s)][:3]
            assert D.shape[0] == d and U.shape[0] == d, (i, s, D.shape, U.shape, d)
            e = payload_ps[i]
            if f"lrUq_{s}" not in e:
                raise KeyError(f"pair {i} has no compact sketch keys: {sorted(e)[:12]}")
            U2 = LR._dq8(e[f"lrUq_{s}"].unsqueeze(0).float(), e[f"lrUs_{s}"].unsqueeze(0).float(), d)[0].float()
            K2 = e[f"lrK_{s}"].float()
            R1 = (U * (K - 1)) @ U.T
            R2 = (U2 * (K2 - 1)) @ U2.T
            worst = max(worst, ((R1 - R2).norm() / R1.norm().clamp_min(1e-30)).item())
            orth = (U.T @ U - torch.eye(U.shape[1])).abs().max().item()
            assert orth < 5e-2, (i, s, orth)
    return worst


def load_frozen(ckpt, layers, dev, allow_product=False):
    """Model + optimizer of the recipe run restored from ckpt (parameters frozen by the caller's _NoStep); pairs of the
    selected layers. Returns dict(ra, cmd, peft, bare, model, opt, named, idx, names, ck). allow_product also accepts a
    --precond product run (r-side slots C_B, C_A weight the d-side estimator; the caller must read them from the step)."""
    from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer
    from lora_playground.utils import collect_lora_pairs_named

    ra, cmd = run_args(ckpt)
    assert (ra.precond == "one-sided" or allow_product) and not ra.cw_center_stats, (ra.precond, ra.cw_center_stats)
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare, model = peft.bare_model, peft.train_model
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    assert type(opt).__name__ == "LowRankCurvatureWhitenLoRA" and (opt.rr_est_identity or allow_product), type(opt)
    named = collect_lora_pairs_named(bare, "default")
    assert all(n[0] is p[0] for n, p in zip(named, opt.pairs)) and len(named) == len(opt.pairs)
    idx, names = [], {}
    for i, (_, _, name) in enumerate(named):
        m = re.search(r"layers\.(\d+)\..*?(\w+_proj)", name)
        if m and int(m.group(1)) in layers:
            idx.append(i); names[i] = (int(m.group(1)), m.group(2), name)
    assert len(idx) == 7 * len(layers), len(idx)
    ck = read_checkpoint(ckpt)
    apply_checkpoint(ck, bare_model=bare, optimizer=opt)
    return dict(ra=ra, cmd=cmd, peft=peft, bare=bare, model=model, opt=opt, named=named, idx=idx, names=names, ck=ck)


def draw_loader(ra, n_draws, data_offset):
    """The B128 draw stream of dside_kl_fit: rows [start, start + n_draws * batch * accum) of the train split, packed
    per microbatch in order. Returns (dl, start)."""
    from datasets import load_from_disk
    from torch.utils.data import DataLoader

    from lora_playground.data import PackingCollator

    rows_per = ra.batch_size * ra.grad_accum_steps
    ds = load_from_disk(os.path.join(ra.data_dir, "train"))
    n_rows = n_draws * rows_per
    start = min(data_offset, len(ds) - n_rows)
    ds = ds.select(range(start, start + n_rows))
    dl = DataLoader(ds, batch_size=ra.batch_size, shuffle=False, num_workers=2, drop_last=True,
                    collate_fn=PackingCollator(seq_length=ra.max_seq_length, mask_dtype=torch.bfloat16))
    return dl, start


def gpu_pass(a, t0):
    from lora_playground.optim import LowRankCurvatureWhitenLoRA as LR
    from lora_playground.training_kernel import run_one_train_step

    dev = torch.device("cuda")
    layers = [int(x) for x in a.layers.split(",")]
    fz = load_frozen(a.ckpt, layers, dev)
    ra, cmd, peft, bare, model, opt, idx, names, ck = (fz[k] for k in ("ra", "cmd", "peft", "bare", "model", "opt",
                                                                        "idx", "names", "ck"))
    step_T = int(opt.pair_state[0]["step"])
    used = used_state(opt, idx)
    relerr = check_stored_metric(opt, ck["payload"]["pair_state"], idx, used, LR)
    print(json.dumps({"event": "loaded", "step": step_T, "stored_metric_relerr": relerr,
                      "nref": {f"{i}{s}": used[(i, s)][3] for i in idx[:2] for s in "AB"}, "sec": time.time() - t0}),
          flush=True)
    del ck, fz

    accum, rows_per = ra.grad_accum_steps, ra.batch_size * ra.grad_accum_steps
    dl, start = draw_loader(ra, a.n_draws, a.data_offset)
    it = iter(dl)
    model.train()

    # Per-token hooks on lora_A and lora_B of the selected modules. lora_A: x_t (input), e_t = ∂L/∂(A x_t), so the
    # microbatch factor gradient is g_A,i = Σ_t e_t x_tᵀ; lora_B: z_t = A x_t (input), δ_t = ∂L/∂(B z_t), g_B,i = Σ_t δ_t z_tᵀ.
    # Per microbatch i (parity h = i mod 2): H_h += g_iᵀ g_i (A) / g_i g_iᵀ (B), S_h += g_i; plus Sx = Σ x xᵀ and
    # Sw = Σ ‖e_t‖² x xᵀ on the A side.
    by_w = {id(m.weight): m for m in bare.modules() if isinstance(m, torch.nn.Linear)}
    acc, mb, keep = {}, {}, {}          # keep: the first --keep_mb microbatch gradients per side (CPU fp32)
    for i in idx:
        A, B = opt.pairs[i]
        r, d_in, d_out = A.shape[0], A.shape[1], B.shape[0]
        for k_, sh in (("Sx", (d_in, d_in)), ("Sw", (d_in, d_in)), ("HA0", (d_in, d_in)), ("HA1", (d_in, d_in)),
                       ("SA0", (r, d_in)), ("SA1", (r, d_in)), ("HB0", (d_out, d_out)), ("HB1", (d_out, d_out)),
                       ("SB0", (d_out, r)), ("SB1", (d_out, r))):
            acc[(i, k_)] = torch.zeros(*sh, device=dev)
        mb[(i, "A")] = mb[(i, "B")] = 0
    ntok = {i: 0 for i in idx}
    handles = []
    for i in idx:
        modA, modB = by_w[id(opt.pairs[i][0])], by_w[id(opt.pairs[i][1])]   # the lora_A / lora_B Linears

        def fwdA(m, inp, out, i=i):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            acc[(i, "Sx")].add_(mm32(x.T, x))
            ntok[i] += x.shape[0]
            if out.requires_grad:
                def bwd(g, x=x, i=i):
                    e = g.detach().reshape(-1, g.shape[-1]).float()
                    acc[(i, "Sw")].add_(mm32(x.T, x * e.square().sum(1, keepdim=True)))
                    gA = mm32(e.T, x)
                    h = mb[(i, "A")] % 2
                    if mb[(i, "A")] < a.keep_mb:
                        keep.setdefault(f"{i}|A", []).append(gA.cpu())
                    mb[(i, "A")] += 1
                    acc[(i, f"HA{h}")].add_(mm32(gA.T, gA))
                    acc[(i, f"SA{h}")].add_(gA)
                out.register_hook(bwd)

        def fwdB(m, inp, out, i=i):
            z = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            if out.requires_grad:
                def bwd(g, z=z, i=i):
                    gB = mm32(g.detach().reshape(-1, g.shape[-1]).float().T, z)
                    h = mb[(i, "B")] % 2
                    if mb[(i, "B")] < a.keep_mb:
                        keep.setdefault(f"{i}|B", []).append(gB.cpu())
                    mb[(i, "B")] += 1
                    acc[(i, f"HB{h}")].add_(mm32(gB, gB.T))
                    acc[(i, f"SB{h}")].add_(gB)
                out.register_hook(bwd)
        handles += [modA.register_forward_hook(fwdA), modB.register_forward_hook(fwdB)]

    lora = [p for A, B in opt.pairs for p in (A, B)]
    nostep = _NoStep(lora)
    norms, hook_relerr = [], None
    for n in range(a.n_draws):
        _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=accum, max_grad_norm=None,
                                         device=dev)
        with torch.no_grad():
            gn = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.float()) for p in lora])).item()
            norms.append(gn)
            if n == 0:      # the hooks' microbatch gradients must sum to .grad
                hook_relerr = max(max(((acc[(i, "SA0")] + acc[(i, "SA1")] - opt.pairs[i][0].grad.float()).norm()
                                       / opt.pairs[i][0].grad.float().norm()).item(),
                                      ((acc[(i, "SB0")] + acc[(i, "SB1")] - opt.pairs[i][1].grad.float()).norm()
                                       / opt.pairs[i][1].grad.float().norm()).item()) for i in idx)
                assert hook_relerr < 1e-3, hook_relerr
        if n == 0 or (n + 1) % 4 == 0:
            print(json.dumps({"event": "draw", "n": n + 1, "gnorm": gn, "hook_relerr": hook_relerr,
                              "sec": time.time() - t0}), flush=True)
    for hd in handles:
        hd.remove()
    nt = set(ntok.values())
    assert len(nt) == 1, ntok
    nmb = set(mb.values())
    assert len(nmb) == 1, mb
    meta = dict(step=step_T, N=a.n_draws, M=nmb.pop(), accum=accum, hook_relerr=hook_relerr,
                clip_draws=sum(g > ra.max_grad_norm for g in norms), rows_per_draw=rows_per, tokens_per_module=nt.pop(), gnorms=norms,
                delta=float(ra.precond_delta), stored_metric_relerr=relerr, command=cmd, data_start=start,
                names={i: names[i][:2] for i in idx}, lora_r=ra.lora_r)
    pay = dict(meta=meta, acc={f"{i}|{k}": v.cpu() for (i, k), v in acc.items()},
               mb={k: torch.stack(v) for k, v in keep.items()},
               used={f"{i}|{s}": tuple(x for x in used[(i, s)][:3]) for i in idx for s in "AB"})
    if a.acc_out:
        os.makedirs(os.path.dirname(a.acc_out), exist_ok=True)
        torch.save(pay, a.acc_out)
    del model, bare, peft, opt
    torch.cuda.empty_cache()
    return pay


def merge(pays):
    """Sum the accumulators of passes over disjoint data blocks of the same checkpoint (same used state)."""
    p0 = pays[0]
    for p in pays[1:]:
        assert p["meta"]["step"] == p0["meta"]["step"] and p["meta"]["data_start"] != p0["meta"]["data_start"]
        assert all(torch.equal(p["used"][k][0], p0["used"][k][0]) for k in p0["used"])
    meta = dict(p0["meta"])
    for k in ("N", "M", "tokens_per_module", "clip_draws"):
        meta[k] = sum(p["meta"][k] for p in pays)
    meta["gnorms"] = [g for p in pays for g in p["meta"]["gnorms"]]
    meta["hook_relerr"] = max(p["meta"]["hook_relerr"] for p in pays)
    meta["data_start"] = [p["meta"]["data_start"] for p in pays]
    # halves: even/odd microbatch parity within each block, pooled across blocks (M per block is even)
    acc = {k: sum(p["acc"][k].float() for p in pays) for k in p0["acc"]}
    return dict(meta=meta, acc=acc, used=p0["used"])


def ustat_T(H, S, m, accum, r):
    """B128 second moment from m microbatch gradients g_i (each = 1/accum of a microbatch-mean gradient):
    E[g gᵀ]_B = accum E[g_i g_iᵀ] + accum (accum-1) E[g_i g_jᵀ]_(i≠j), estimated by H/m and (SᵀS - H)/(m(m-1)),
    then /r (the estimator's 1/r). H = Σ g_iᵀ g_i (A; g_i g_iᵀ for B with S passed as Sᵀ), S = Σ g_i (r x d)."""
    cross = (S.mT @ S - H) / (m * (m - 1))          # .mT: batched over leading axes (per-head stacks)
    T = accum * H / m + accum * (accum - 1) * cross
    return 0.5 * (T + T.mT) / r


def score(pay, a, t0):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pay["meta"]
    N, delta, M, accum, r = meta["N"], meta["delta"], meta["M"], meta["accum"], meta["lora_r"]
    m0, m1 = (M + 1) // 2, M // 2
    acc = pay["acc"]
    get = lambda i, k: acc[f"{i}|{k}"].to(dev).double()
    rows = []
    for i, (L, mod) in sorted(meta["names"].items(), key=lambda x: int(x[0])):
        i = int(i)
        for s in "AB":
            H0, H1, S0, S1 = (get(i, f"{x}{s}{h}") for x in "HS" for h in (0, 1))
            if s == "B":
                S0, S1 = S0.T, S1.T
            T0, T1 = ustat_T(H0, S0, m0, accum, r), ustat_T(H1, S1, m1, accum, r)
            T = ustat_T(H0 + H1, S0 + S1, M, accum, r)
            D, U, K = (None if x is None else x.to(dev).double() for x in pay["used"][f"{i}|{s}"])
            tq = time.time()
            ev = torch.linalg.eigvalsh(T)
            row = dict(pair=i, layer=L, module=mod, side=s, d=T.shape[0], step=meta["step"], N=N, M=M,
                       Tmin_eig_rel=(ev[0] / ev[-1]).item())
            row.update(score_side(T, (D, U, K), delta, T0, T1, k=a.k))
            if s == "A":
                mats = {"Sx": get(i, "Sx") / meta["tokens_per_module"], "Sw": get(i, "Sw") / meta["tokens_per_module"],
                        "G": (H0 + H1) / M, "T": T}
                row["chain"] = chain_scores(mats, delta)
            row["sec"] = round(time.time() - tq, 1)
            rows.append(row)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                              if k not in ("chain",)}), flush=True)
            del T0, T1, T, H0, H1, S0, S1
            torch.cuda.empty_cache()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {k: v for k, v in meta.items() if k != "names"}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), meta=meta, git_commit=commit, seconds=time.time() - t0, rows=rows),
              open(a.out, "w"), indent=1)
    bad = [r for r in rows if not (abs(r["kl_self"]) < 1e-6 and r["kl_diagT"] >= r[f"kl_orc{a.k}"] - 1e-9
                                   and r[f"kl_orc{a.k}"] >= -1e-9)]
    print(json.dumps({"event": "done", "out": a.out, "rows": len(rows), "sanity_fail": len(bad),
                      "sec": time.time() - t0}), flush=True)


# ── summary ────────────────────────────────────────────────────────────────────

def summarize(d):
    import statistics as st
    files = sorted(glob.glob(os.path.join(d, "step[0-9]*.json")), key=lambda f: int(re.findall(r"\d+", f)[-1]))
    R = [(json.load(open(f))) for f in files]
    k = R[0]["args"]["k"]
    L = []
    w = L.append
    w("DEFINITIONS. Truth T_A = E[g_Aᵀg_A]/r (d_in x d_in), T_B = E[g_B g_Bᵀ]/r (d_out x d_out): the target of "
      "kl-lowrank-polar-lora's d-side estimator under --precond one-sided (C_B = C_A = I in the estimator, "
      "optim.py:2014-2027, 4112-4124, 5044-5047), g = the B128 factor gradient at the frozen checkpoint. Estimated "
      "from M microbatch gradients g_i (B128 = 32 microbatches of 4 x 2048) as the B128 step's second moment up to "
      "scale, (1/32)(E[g_i g_iᵀ] + 31 E[g_i g_jᵀ]_(i≠j)); clip inactive (clip_draws below). Damped T̃ = T/λ_max + δI "
      "(δ = 1e-4). KL(T̃‖M) = Gaussian KL at M's best scale (head_tail.kl_best_scale). "
      "closed(M) = 1 - KL(T̃‖M)/KL(T̃‖diag T̃). Script scripts/diag/dside_kl_fit.py.")
    w("Metrics: nys = D^1/2(I+U(K-I)Uᵀ)D^1/2 applied at step T+1 (from the checkpoint); nys_D = its diagonal D; "
      f"diagT = diag(T̃); orc{k} = diag(T̃) + top-{k} KL-mass eigen-corrections of D_T^-1/2 T̃ D_T^-1/2 "
      "(structure_kl.lowrank); I = identity.")
    w("Run: mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128 task_1 (lr 0.20), Llama-3.2-1B r256 "
      "OpenMath, B128. Noise floor: split_kl = symmetric KL between the even/odd-microbatch half estimates (M/2 each); "
      "the full-M estimate's own KL from the population is ≈ split_kl/4; reported relative to KL(T̃‖diag T̃).")
    for r in R:
        m = r["meta"]
        w(f"  step {m['step']}: M = {m['M']} microbatches (= {m['N']} B128), tokens/module = {m['tokens_per_module']}, "
          f"median ‖g_B128‖ = {st.median(m['gnorms']):.3g} (clip_draws {m['clip_draws']}/{m['N']}), hook-sum vs .grad "
          f"rel err {m['hook_relerr']:.1e}, stored-metric reread rel err {m['stored_metric_relerr']:.1e}, "
          f"git {r['git_commit'][:8]}")
    w("")
    short = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o", "gate_proj": "gate", "up_proj": "up",
             "down_proj": "down"}
    for r in R:
        step = r["meta"]["step"]
        w(f"TABLE 1 (step {step}). KL(T̃‖M) per module x side (layer: L), and closed fractions. "
          f"split = split-half KL.")
        w(f"{'L':>3} {'mod':>5} {'s':>2} {'d':>5} | {'nys':>7} {'nys_D':>7} {'diagT':>7} {'orc'+str(k):>7} "
          f"{'I':>7} | {'cl_nys':>7} {'cl_orc':>7} {'cl_D':>7} | {'split':>7} {'cl_nys h0/h1':>13} | corrlogdiag(D,T)")
        for x in r["rows"]:
            w(f"{x['layer']:>3} {short[x['module']]:>5} {x['side']:>2} {x['d']:>5} | {x['kl_nys']:7.2f} "
              f"{x['kl_nys_D']:7.2f} {x['kl_diagT']:7.2f} {x[f'kl_orc{k}']:7.2f} {x['kl_I']:7.2f} | "
              f"{x['closed_nys']:7.3f} {x[f'closed_orc{k}']:7.3f} {x['closed_nys_D']:7.3f} | {x['split_kl']:7.2f} "
              f"{x['split_closed_nys'][0]:6.3f}/{x['split_closed_nys'][1]:6.3f} | {x['corr_logdiag_D_T']:.3f}")
        w("")
    w("TABLE 2. Nystrom against the diagonal, medians over the 14 matrices of a side (layers 3, 11). ratio = "
      "KL(T̃‖nys)/KL(T̃‖diag T̃); KL columns in nats; closed = 1 - KL(·)/KL(diagT); split/KLdT = noise floor.")
    w(f"{'step':>5} {'side':>4} | {'ratio':>6} | {'KL diagT':>9} {'KL nys':>8} {'KL orc':>8} {'KL D':>8} | "
      f"{'cl_nys':>7} {'cl_orc':>7} {'cl_D':>7} | {'split/KLdT':>10}")
    for r in R:
        for s in "AB":
            xs = [x for x in r["rows"] if x["side"] == s]
            md = lambda f: st.median([f(x) for x in xs])
            w(f"{r['meta']['step']:>5} {s:>4} | {md(lambda x: x['kl_nys'] / x['kl_diagT']):6.3f} | "
              f"{md(lambda x: x['kl_diagT']):9.0f} {md(lambda x: x['kl_nys']):8.0f} {md(lambda x: x[f'kl_orc{k}']):8.0f} "
              f"{md(lambda x: x['kl_nys_D']):8.0f} | {md(lambda x: x['closed_nys']):7.3f} "
              f"{md(lambda x: x[f'closed_orc{k}']):7.3f} {md(lambda x: x['closed_nys_D']):7.3f} | "
              f"{md(lambda x: x['split_kl'] / x['kl_diagT']):10.3f}")
    w("")
    last = R[-1]
    w(f"TABLE 2b (step {last['meta']['step']}). Per module type and side, mean of layers 3 and 11: ratio = "
      "KL(nys)/KL(diagT), KL in nats.")
    w(f"{'mod':>5} {'s':>2} {'d':>5} | {'ratio':>6} | {'KL diagT':>9} {'KL nys':>8} {'KL orc':>8} | {'cl_nys':>7} "
      f"{'cl_orc':>7} | {'split/KLdT':>10}")
    for mod in short:
        for s in "AB":
            xs = [x for x in last["rows"] if x["module"] == mod and x["side"] == s]
            mn = lambda f: sum(f(x) for x in xs) / len(xs)
            w(f"{short[mod]:>5} {s:>2} {xs[0]['d']:>5} | {mn(lambda x: x['kl_nys'] / x['kl_diagT']):6.3f} | "
              f"{mn(lambda x: x['kl_diagT']):9.0f} {mn(lambda x: x['kl_nys']):8.0f} {mn(lambda x: x[f'kl_orc{k}']):8.0f} | "
              f"{mn(lambda x: x['closed_nys']):7.3f} {mn(lambda x: x[f'closed_orc{k}']):7.3f} | "
              f"{mn(lambda x: x['split_kl'] / x['kl_diagT']):10.3f}")
    w("")
    w("TABLE 3 (input side chain). Sx = E[xxᵀ], Sw = E[‖e_t‖² x xᵀ] (per-token weight, e_t = ∂L/∂(A x_t)), "
      "G = E[g_iᵀg_i] (one microbatch, cross-token terms included), T = truth T_A (B128). "
      "KL a|b = KL(ã‖b̃) / KL(b̃‖ã) at the best scale; ov32/ov256 = mean squared cosine of top-32/256 eigvecs "
      "(random: k/d).")
    for r in R:
        w(f" step {r['meta']['step']}")
        w(f"{'L':>3} {'mod':>5} | " + " | ".join(f"{a+'|'+b:>21}" for a, b in CHAIN) + " | corr logdiag(Sx,T)")
        w(f"{'':>3} {'':>5} | " + " | ".join(f"{'KLab/KLba ov32 ov256':>21}" for _ in CHAIN))
        for x in r["rows"]:
            if x["side"] != "A":
                continue
            c = x["chain"]
            w(f"{x['layer']:>3} {short[x['module']]:>5} | " + " | ".join(
                f"{c[a+'|'+b]['kl_ab']:5.1f}/{c[a+'|'+b]['kl_ba']:5.1f} {c[a+'|'+b]['ov32']:4.2f} "
                f"{c[a+'|'+b]['ov256']:4.2f}" for a, b in CHAIN) + f" | {c['corr_logdiag_Sx_T']:.3f}")
        w("")
    w("TABLE 4 (input side spectra). erank = exp(entropy of λ/Σλ); r_i = λ_i/λ_1.")
    for r in R:
        w(f" step {r['meta']['step']}")
        w(f"{'L':>3} {'mod':>5} {'mat':>3} | {'erank':>7} " + " ".join(f"{'r'+str(i):>8}" for i in RATIO_IDX))
        for x in r["rows"]:
            if x["side"] != "A":
                continue
            for n in ("Sx", "Sw", "G", "T"):
                sp = x["chain"]["spec"][n]
                w(f"{x['layer']:>3} {short[x['module']]:>5} {n:>3} | {sp['erank']:7.1f} "
                  + " ".join(f"{sp.get('r'+str(i), float('nan')):8.2e}" for i in RATIO_IDX))
        w("")
    blk = {r["meta"]["step"]: json.load(open(os.path.join(d, f"blk1_step{r['meta']['step']}.json")))
           for r in R if os.path.exists(os.path.join(d, f"blk1_step{r['meta']['step']}.json"))}
    if blk:
        w("TABLE 5 (convergence in M). closed(nys) / closed(orc) and split/KL(diagT) from the first data block alone "
          "(M/2) vs both blocks (M). A closed fraction that still moves between the two is noise-limited.")
        w(f"{'step':>5} {'L':>3} {'mod':>5} {'s':>2} {'d':>5} | {'cl_nys M/2':>10} {'cl_nys M':>9} | {'cl_orc M/2':>10} "
          f"{'cl_orc M':>9} | {'split/KLdT M/2':>14} {'M':>6}")
        for r in R:
            b = blk.get(r["meta"]["step"])
            if b is None:
                continue
            for x, y in zip(b["rows"], r["rows"]):
                assert (x["pair"], x["side"]) == (y["pair"], y["side"])
                w(f"{y['step']:>5} {y['layer']:>3} {short[y['module']]:>5} {y['side']:>2} {y['d']:>5} | "
                  f"{x['closed_nys']:10.3f} {y['closed_nys']:9.3f} | {x[f'closed_orc{k}']:10.3f} "
                  f"{y[f'closed_orc{k}']:9.3f} | {x['split_kl'] / x['kl_diagT']:14.3f} "
                  f"{y['split_kl'] / y['kl_diagT']:6.3f}")
        w("")
    notes = os.path.join(d, "notes.txt")          # hand-written verdicts on the tables above
    if os.path.exists(notes):
        L += ["NOTES", open(notes).read()]
    out = os.path.join(d, "summary.txt")
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--layers", default="3,11")
    ap.add_argument("--n_draws", type=int, default=32)
    ap.add_argument("--data_offset", type=int, default=300_000)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--acc_out", default="")
    ap.add_argument("--acc_in", default="")
    ap.add_argument("--out")
    ap.add_argument("--keep_mb", type=int, default=0, help="also save the first N microbatch factor gradients")
    ap.add_argument("--no_score", action="store_true")
    ap.add_argument("--summarize", default="")
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    t0 = time.time()
    pay = merge([torch.load(f, weights_only=False, mmap=True) for f in a.acc_in.split(",")]) if a.acc_in \
        else gpu_pass(a, t0)
    if not a.no_score:
        score(pay, a, t0)


if __name__ == "__main__":
    main()

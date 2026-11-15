"""Gauss-Newton curvature of the two merged branches of an optimizer step at a checkpoint.

Per LoRA pair (A: r x d_in, B: d_out x r, adapter output (alpha/r) B A), a factor step (dA, dB) moves the merged weight,
to first order, by the two branches

    u_A = B dA   (the A-branch),     u_B = dB A   (the B-branch)        (times alpha/r, which cancels in c below)

The factor tangent (dA, 0) moves the logits exactly as the weight tangent u_A does (J_W u_A = J_A dA), and (0, dB) as
u_B, so the curvature along a branch is computed from a JVP in factor space. With z the logits on the masked tokens of
n_ctx fixed sequences, p = softmax(z), dz = J u and the Gauss-Newton matrix G of the mean token cross-entropy,

    u^T G u = (1/ntok) sum_tokens [ sum_v p_v dz_v^2 - (sum_v p_v dz_v)^2 ]          (dz^T (diag p - p p^T) dz)
    c(u)    = u^T G u / ||u||_F^2                                                    (curvature per unit squared norm)

with ||u||_F^2 summed over the pairs u spans. The curvature forward passes run in float32 (model cast to float32, TF32
off, math SDPA).

Reported (`branch_curvature` event / JSON):
  joint     c_A, c_B (u_A, resp. u_B, on all pairs at once) for the mean step over K draws, and the K-draw mean of
            u^T G u and ||u||^2 for the noise parts (draw minus mean step) of each branch; plus the full step c(u_A+u_B).
  per_pair  c_A, c_B per pair (tangent on that pair only) for the mean step, and for the noise part of the first
            `pair_noise_draws` draws.
  energies  E_A = ||u_A||^2, E_B = ||u_B||^2 (mean step and noise), so the equal-noise split w* = c_A/(c_A+c_B) can be
            compared with the realized w = E_B/(E_A+E_B).

Diagnostic exit mode: train.py --branch_curv_draws K (with --resume_from).
"""
from __future__ import annotations

import json
import statistics
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .checkpoint import load_checkpoint
from .optim_diagnostics import snapshot_lora_factors
from .training_kernel import run_one_train_step


def softmax_gn_quad(lg: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
    """sum over rows of dz^T (diag p - p p^T) dz, p = softmax(lg); lg, dz: (n, V) float32. Returns a float64 scalar."""
    p = torch.softmax(lg, -1)
    pdz = (p * dz).sum(-1)
    return ((p * dz * dz).sum(-1) - pdz * pdz).double().sum()


def gn_quad(logits_fn, primals, tangents) -> torch.Tensor:
    """u^T G u (unnormalised token sum) for one context: logits_fn(*primals) -> (n, V) masked logits."""
    with torch.no_grad():
        lg, dz = torch.func.jvp(logits_fn, tuple(primals), tuple(tangents))
        return softmax_gn_quad(lg.float(), dz.float())


def make_logits_fn(bare_model, keys, c):
    """Masked next-token logits of context c as a function of the parameters named `keys` (math SDPA: the fused
    kernels have no forward-mode AD)."""
    # a floating input (the packed collator's additive 4-D attention mask) must match the float32 queries
    kw = {kk: (v.float() if torch.is_floating_point(v) else v) for kk, v in c.items() if kk != "labels"}
    m = c["labels"][:, 1:] != -100

    def f(*ps):
        with sdpa_kernel(SDPBackend.MATH):
            out = torch.func.functional_call(bare_model, dict(zip(keys, ps)), args=(), kwargs=kw).logits
        return out[:, :-1][m]
    return f


def branch_energy(A0, B0, dA, dB):
    """(||B0 dA||_F^2, ||dB A0||_F^2) from r x r Grams (float64)."""
    A0, B0, dA, dB = (t.double() for t in (A0, B0, dA, dB))
    return ((B0.T @ B0) * (dA @ dA.T)).sum().item(), ((dB.T @ dB) * (A0 @ A0.T)).sum().item()


def mean_step_draws(*, ckpt, bare_model, model, optimizer, scheduler, pairs, train_iter, train_loader, n_draws, accum,
                    max_grad_norm, device, log, t0):
    """K real optimizer steps from the checkpoint (momentum as checkpointed, production grad_accum), each from the
    reloaded checkpoint. Returns per-pair lists of the K factor steps (dAs, dBs, float32) and the advanced iterator;
    leaves the weights and optimizer at the checkpoint."""
    n = len(pairs)
    dAs = [[] for _ in range(n)]
    dBs = [[] for _ in range(n)]
    for d in range(n_draws):
        load_checkpoint(ckpt, bare_model=bare_model, optimizer=optimizer, scheduler=scheduler)
        pre = snapshot_lora_factors(pairs)
        _, _, train_iter, _ = run_one_train_step(model, optimizer, train_iter, train_loader, grad_accum_steps=accum,
                                                 max_grad_norm=max_grad_norm, device=device)
        with torch.no_grad():
            for i, ((A, B), (A0, B0)) in enumerate(zip(pairs, pre)):
                dAs[i].append((A.detach().float() - A0.float()))
                dBs[i].append((B.detach().float() - B0.float()))
        del pre
        log({"event": "branch_curv_draw", "draw": d, "sec": time.time() - t0})
    load_checkpoint(ckpt, bare_model=bare_model, optimizer=optimizer, scheduler=scheduler)   # weights at the checkpoint
    return dAs, dBs, train_iter


def next_batch(train_iter, train_loader):
    try:
        return next(train_iter), train_iter
    except StopIteration:
        train_iter = iter(train_loader)
        return next(train_iter), train_iter


def take_contexts(train_iter, train_loader, n_ctx, device):
    """The next n_ctx training sequences as single-sequence batches on device."""
    ctx = []
    while len(ctx) < n_ctx:
        b, train_iter = next_batch(train_iter, train_loader)
        for j in range(b["input_ids"].shape[0]):
            if len(ctx) < n_ctx:
                ctx.append({kk: v[j:j + 1].to(device) for kk, v in b.items()})
    return ctx, train_iter


def branch_curvature(*, ckpt, bare_model, model, optimizer, scheduler, pairs, names, train_iter, train_loader,
                     n_draws, accum, max_grad_norm, device, n_ctx, pair_noise_draws, log):
    t0 = time.time()
    n = len(pairs)
    dAs, dBs, train_iter = mean_step_draws(ckpt=ckpt, bare_model=bare_model, model=model, optimizer=optimizer,
                                           scheduler=scheduler, pairs=pairs, train_iter=train_iter,
                                           train_loader=train_loader, n_draws=n_draws, accum=accum,
                                           max_grad_norm=max_grad_norm, device=device, log=log, t0=t0)
    A0s = [A.detach().float().clone() for A, _ in pairs]
    B0s = [B.detach().float().clone() for _, B in pairs]
    mA = [torch.stack(x).mean(0) for x in dAs]
    mB = [torch.stack(x).mean(0) for x in dBs]

    # ---- fixed contexts and the float32 logits function ----
    ctx, train_iter = take_contexts(train_iter, train_loader, n_ctx, device)
    ntok = sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx)
    bare_model.float()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    pname = {id(p): nm for nm, p in bare_model.named_parameters()}

    def quad(sel, tangA, tangB):
        """u^T G u / ntok for factor tangents on pairs `sel` (None entries = zero tangent on that factor)."""
        params, tangs = [], []
        for i in sel:
            A, B = pairs[i]
            if tangA is not None:
                params.append(A); tangs.append(tangA[i].to(A.dtype))
            if tangB is not None:
                params.append(B); tangs.append(tangB[i].to(B.dtype))
        keys = [pname[id(p)] for p in params]
        acc = torch.zeros((), dtype=torch.float64, device=device)
        for c in ctx:
            acc += gn_quad(make_logits_fn(bare_model, keys, c), [p.detach() for p in params], tangs)
        return acc.item() / ntok

    allp = list(range(n))
    rec = {"n_pairs": n, "n_draws": n_draws, "grad_accum": accum, "n_ctx": n_ctx, "ntok": ntok}
    EA = [branch_energy(A0s[i], B0s[i], mA[i], mB[i]) for i in allp]
    eA, eB = sum(e[0] for e in EA), sum(e[1] for e in EA)
    qA, qB = quad(allp, mA, None), quad(allp, None, mB)
    qAB = quad(allp, mA, mB)
    cross = sum(((B0s[i].double().T @ mB[i].double()) * (mA[i].double() @ A0s[i].double().T)).sum().item() for i in allp)
    rec["mean_step"] = {"E_A": eA, "E_B": eB, "w": eB / (eA + eB), "q_A": qA, "q_B": qB, "c_A": qA / eA,
                        "c_B": qB / eB, "q_full": qAB, "c_full": qAB / (eA + eB + 2 * cross)}
    log({"event": "branch_curv_joint_mean", **rec["mean_step"], "sec": time.time() - t0})
    # noise parts, jointly over pairs
    nz = []
    for d in range(n_draws):
        nA = [dAs[i][d] - mA[i] for i in allp]
        nB = [dBs[i][d] - mB[i] for i in allp]
        en = [branch_energy(A0s[i], B0s[i], nA[i], nB[i]) for i in allp]
        nz.append({"E_A": sum(e[0] for e in en), "E_B": sum(e[1] for e in en),
                   "q_A": quad(allp, nA, None), "q_B": quad(allp, None, nB)})
        log({"event": "branch_curv_joint_noise", "draw": d, **nz[-1], "sec": time.time() - t0})
    mean = lambda k: sum(x[k] for x in nz) / len(nz)
    rec["noise"] = {"E_A": mean("E_A"), "E_B": mean("E_B"), "q_A": mean("q_A"), "q_B": mean("q_B")}
    rec["noise"].update(c_A=rec["noise"]["q_A"] / rec["noise"]["E_A"], c_B=rec["noise"]["q_B"] / rec["noise"]["E_B"],
                        w=rec["noise"]["E_B"] / (rec["noise"]["E_A"] + rec["noise"]["E_B"]))
    # per pair
    per = []
    for i in allp:
        row = {"name": names[i], "E_A": EA[i][0], "E_B": EA[i][1]}
        row["c_A"] = quad([i], mA, None) / max(EA[i][0], 1e-300)
        row["c_B"] = quad([i], None, mB) / max(EA[i][1], 1e-300)
        for d in range(min(pair_noise_draws, n_draws)):
            nA, nB = dAs[i][d] - mA[i], dBs[i][d] - mB[i]
            ea, eb = branch_energy(A0s[i], B0s[i], nA, nB)
            row[f"noise{d}_c_A"] = quad([i], {i: nA}, None) / max(ea, 1e-300)
            row[f"noise{d}_c_B"] = quad([i], None, {i: nB}) / max(eb, 1e-300)
        per.append(row)
        if i % 16 == 0:
            log({"event": "branch_curv_pair", "i": i, **{k: v for k, v in row.items()}, "sec": time.time() - t0})

    def q(xs):
        xs = sorted(xs)
        if len(xs) < 2:
            return None
        qs = statistics.quantiles(xs, n=4)
        return {"median": statistics.median(xs), "q1": qs[0], "q3": qs[2]}
    rec["per_pair_summary"] = {
        "c_A": q([r["c_A"] for r in per]), "c_B": q([r["c_B"] for r in per]),
        "ratio_A_over_B": q([r["c_A"] / r["c_B"] for r in per]),
        "noise_ratio_A_over_B": q([r[f"noise{d}_c_A"] / r[f"noise{d}_c_B"] for r in per
                                   for d in range(min(pair_noise_draws, n_draws))]),
        "w_star_equal_noise": q([r["c_A"] / (r["c_A"] + r["c_B"]) for r in per]),
        "w_realized": q([r["E_B"] / (r["E_A"] + r["E_B"]) for r in per]),
    }
    rec["per_pair"] = per
    ms, nzs = rec["mean_step"], rec["noise"]
    rec["summary"] = {"c_A": ms["c_A"], "c_B": ms["c_B"], "ratio": ms["c_A"] / ms["c_B"],
                      "noise_c_A": nzs["c_A"], "noise_c_B": nzs["c_B"], "noise_ratio": nzs["c_A"] / nzs["c_B"],
                      "w_star_equal_noise": ms["c_A"] / (ms["c_A"] + ms["c_B"]),
                      "w_star_equal_noise_noise": nzs["c_A"] / (nzs["c_A"] + nzs["c_B"]),
                      "w_realized": ms["w"], "sec": time.time() - t0}
    log({"event": "branch_curvature", **rec["summary"], **{f"pp_{k}": v for k, v in rec["per_pair_summary"].items()}})
    torch.backends.cuda.matmul.allow_tf32 = tf32
    return rec


def write(rec, path):
    with open(path, "w") as f:
        json.dump(rec, f, indent=1)

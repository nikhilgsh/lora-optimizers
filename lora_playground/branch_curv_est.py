"""Cheap estimators of the per-pair branch curvature split w* = c_A/(c_A+c_B), compared with the exact JVP form of
branch_curvature.py at one checkpoint.

Per LoRA pair, branches u_A = B dA, u_B = dB A of the mean step (dA, dB), c(u) = u^T G u / ||u||_F^2 with G the
Gauss-Newton matrix of the mean token cross-entropy. For softmax CE, G is the Fisher of the model's own predictive
distribution: with labels y^_t ~ softmax(z_t) drawn independently at each target token, the per-token logit gradient
e_t = p_t - onehot(y^_t) has E[e_t] = 0 and E[e_t e_t^T] = diag p_t - p_t p_t^T, so for g^ = grad_W sum_t CE(z_t, y^_t)

    E[<g^, u>^2] = sum_t (J_t u)^T (diag p_t - p_t p_t^T) (J_t u)        (cross-token terms have mean zero)

which is the token SUM of branch_curvature's form; dividing by the token count gives its mean-over-tokens G.
<g^_W, B dA> = <g^_A, dA> and <g^_W, dB A> = <g^_B, dB> (g^_A = B^T g^_W, g^_B = g^_W A^T are the LoRA factor
gradients, times alpha/r, which also multiplies the JVP tangent), so ONE backward pass reads all 2 x n_pairs forms.

Estimators (all on the same mean step (dA, dB), from branch_curvature.mean_step_draws):
  seq      sampled-label sum-CE gradient of one sequence per pass (fp32, math SDPA, the exact form's numerics);
           `same` cycles the exact form's own contexts with fresh labels (estimates the SAME G), `fresh` reads new
           sequences (estimates the population G, the online use).
  micro    sampled labels drawn from a training micro-batch's own logits, the mean-CE loss backwarded on the retained
           graph (no extra forward): one sample per micro-batch, E[<g^,u>^2] = u^T G u / n (common 1/n, cancels in w*).
           Runs in the production dtype; times the extra backward against the micro-batch's forward + true backward.
  kl_*     curv_w's diagonal Kronecker P (x) Q (dimuon_split.kl_diag_ema_update, bias-corrected EMA with curv_beta) on
           true-label step gradients (mean of `accum` micro-batches: what the optimizer observes), true-label
           per-sequence gradients, or sampled-label per-sequence gradients; then kron_curv on (dA, dB).
Quadratic-form statistics (means, standard errors, the paired share and its delta-method se) are nlalib.quadform.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .branch_curvature import (branch_energy, gn_quad, make_logits_fn, mean_step_draws, next_batch,
                               take_contexts)
from .dimuon_split import kl_diag_ema_update, kron_curv


def sample_labels(lg: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """One label per row of the (n, V) logits from softmax(lg)."""
    with torch.no_grad():
        return torch.multinomial(torch.softmax(lg.detach().float(), -1), 1, generator=gen).squeeze(1)


def projections(grads, pairs_idx, mA, mB) -> torch.Tensor:
    """(n_pairs, 2) float64: <g_A, dA>, <g_B, dB> per pair; grads is the flat list [gA_0, gB_0, gA_1, ...]."""
    out = []
    for i in pairs_idx:
        gA, gB = grads[2 * i], grads[2 * i + 1]
        out.append(torch.stack([(gA.float() * mA[i]).sum(), (gB.float() * mB[i]).sum()]))
    return torch.stack(out).double()


def masked_targets(lg_full, labels):
    m = labels[:, 1:] != -100
    return lg_full[:, :-1][m], labels[:, 1:][m]


def seq_pass(bare_model, params, c, mA, mB, gen, want_grads=False):
    """Sampled-label (and true-label) sum-CE factor gradients of one sequence c in the model's current dtype, through
    make_logits_fn (branch_curvature's forward). Returns (proj_sampled (n, 2), ntok, grads_sampled, grads_true)."""
    lg = make_logits_fn(bare_model, [], c)().float()
    y = c["labels"][:, 1:][c["labels"][:, 1:] != -100]
    yh = sample_labels(lg, gen)
    gs = torch.autograd.grad(F.cross_entropy(lg, yh, reduction="sum"), params, retain_graph=want_grads)
    gt = torch.autograd.grad(F.cross_entropy(lg, y, reduction="sum"), params) if want_grads else None
    n = len(params) // 2
    return projections(gs, range(n), mA, mB), int(y.numel()), (gs if want_grads else None), gt


def micro_pass(model, params, batch, mA, mB, gen, sync):
    """A training micro-batch's forward (production dtype, mean CE as HF), the sampled-label mean-CE backward on the
    retained graph, then the true-label backward. Returns (proj_sampled, ntok, true grads, timings)."""
    sync(); t0 = time.perf_counter()
    lg_full = model(**{k: v for k, v in batch.items() if k != "labels"}).logits
    lg, y = masked_targets(lg_full, batch["labels"])
    lg = lg.float()
    loss_t = F.cross_entropy(lg, y)
    sync(); t1 = time.perf_counter()
    yh = sample_labels(lg, gen)
    gs = torch.autograd.grad(F.cross_entropy(lg, yh), params, retain_graph=True)
    sync(); t2 = time.perf_counter()
    gt = torch.autograd.grad(loss_t, params)
    sync(); t3 = time.perf_counter()
    n = len(params) // 2
    return (projections(gs, range(n), mA, mB), int(y.numel()), gt,
            {"fwd": t1 - t0, "extra_sampled_bwd": t2 - t1, "true_bwd": t3 - t2})


class KLDiag:
    """curv_w's per-pair (P, Q) state fed by factor-gradient observations; w(dA, dB) via kron_curv."""

    def __init__(self, pairs, beta):
        self.pairs, self.beta = pairs, beta
        self.st = [dict() for _ in pairs]

    def observe(self, grads):
        for i, (A, B) in enumerate(self.pairs):
            kl_diag_ema_update(self.st[i], A.detach(), B.detach(), grads[2 * i], grads[2 * i + 1], self.beta)

    def w(self, mA, mB):
        out = []
        for i, (A, B) in enumerate(self.pairs):
            cA, cB = kron_curv(A.detach(), B.detach(), mA[i], mB[i], self.st[i]["kl_p"], self.st[i]["kl_q"])
            out.append((cA / (cA + cB)).item())
        return out


def branch_curv_estimators(*, ckpt, bare_model, model, optimizer, scheduler, pairs, names, train_iter, train_loader,
                           n_draws, accum, max_grad_norm, device, n_ctx, n_seq, n_micro, curv_beta, n_exact_check,
                           seed, log, parts=("seq", "micro", "kl")):
    t0 = time.time()
    n = len(pairs)
    sync = (lambda: torch.cuda.synchronize()) if torch.cuda.is_available() else (lambda: None)
    dAs, dBs, train_iter = mean_step_draws(ckpt=ckpt, bare_model=bare_model, model=model, optimizer=optimizer,
                                           scheduler=scheduler, pairs=pairs, train_iter=train_iter,
                                           train_loader=train_loader, n_draws=n_draws, accum=accum,
                                           max_grad_norm=max_grad_norm, device=device, log=log, t0=t0)
    mA = [torch.stack(x).mean(0) for x in dAs]
    mB = [torch.stack(x).mean(0) for x in dBs]
    del dAs, dBs
    E = np.array([branch_energy(A.detach(), B.detach(), mA[i], mB[i]) for i, (A, B) in enumerate(pairs)])
    ctx, train_iter = take_contexts(train_iter, train_loader, n_ctx, device)    # branch_curvature's contexts
    params = [p for A, B in pairs for p in (A, B)]
    optimizer.zero_grad(set_to_none=True)
    gen = torch.Generator(device=device).manual_seed(seed)
    rec = {"n_pairs": n, "names": names, "n_draws": n_draws, "grad_accum": accum, "n_ctx": n_ctx, "curv_beta": curv_beta,
           "E_A": E[:, 0].tolist(), "E_B": E[:, 1].tolist(), "param_dtype": str(params[0].dtype)}

    # ---- micro-batch sampled labels, production dtype (no extra forward), + KL-diag on true-label step grads ----
    parts = set(parts)
    rec["parts"] = sorted(parts)
    kl_step = KLDiag(pairs, curv_beta)
    P_micro, n_micro_tok, tm, acc = [], [], [], None
    kl_step_w = {}
    for j in range(n_micro if parts & {"micro", "kl"} else 0):
        b, train_iter = next_batch(train_iter, train_loader)
        b = {k: v.to(device) for k, v in b.items()}
        if int((b["labels"][:, 1:] != -100).sum()) == 0:
            continue
        p, nt, gt, tt = micro_pass(model, params, b, mA, mB, gen, sync)
        P_micro.append(p.cpu()); n_micro_tok.append(nt); tm.append(tt)
        acc = [g.float() / accum for g in gt] if acc is None else [a + g.float() / accum for a, g in zip(acc, gt)]
        if (j + 1) % accum == 0:
            kl_step.observe(acc)
            acc = None
            k_obs = (j + 1) // accum
            if k_obs in (4, 8, 16, 32, 64, 128):
                kl_step_w[k_obs] = kl_step.w(mA, mB)
        if j % 32 == 0:
            log({"event": "curv_est_micro", "j": j, **tt, "sec": time.time() - t0})
    if "micro" in parts:
        rec["micro"] = {"proj": torch.stack(P_micro).numpy().tolist(), "ntok": n_micro_tok, "timing": tm}
    if "kl" in parts:
        rec["kl_step"] = {"w_at_obs": kl_step_w}

    # ---- per-sequence timing in the production dtype (one forward + the sampled-label backward) ----
    if "seq" in parts:
        rec["seq_timing_prod_dtype"] = [micro_pass(model, params, c, mA, mB, gen, sync)[3] for c in ctx[:8]]

    # ---- per-sequence passes in float32 / math SDPA (the exact form's numerics) ----
    bare_model.float()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    params = [p for A, B in pairs for p in (A, B)]
    with sdpa_kernel(SDPBackend.MATH):
        same, same_tok, tsame = [], [], []
        for j in range(n_seq if "seq" in parts else 0):
            sync(); a = time.perf_counter()
            p, nt, _, _ = seq_pass(bare_model, params, ctx[j % n_ctx], mA, mB, gen)
            sync(); tsame.append(time.perf_counter() - a)
            same.append(p.cpu()); same_tok.append(nt)
        log({"event": "curv_est_seq_same", "sec": time.time() - t0})
        kl_true, kl_samp = KLDiag(pairs, curv_beta), KLDiag(pairs, curv_beta)
        kl_true_w, kl_samp_w = {}, {}
        fresh, fresh_tok = [], []
        fctx, train_iter = (take_contexts(train_iter, train_loader, n_seq, device) if parts & {"seq", "kl"}
                            else ([], train_iter))
        for j, c in enumerate(fctx):
            p, nt, gs, gt = seq_pass(bare_model, params, c, mA, mB, gen, want_grads=True)
            fresh.append(p.cpu()); fresh_tok.append(nt)
            if "kl" in parts:
                kl_true.observe(gt); kl_samp.observe(gs)
            if "kl" in parts and j + 1 in (8, 16, 32, 64, 128):
                kl_true_w[j + 1] = kl_true.w(mA, mB)
                kl_samp_w[j + 1] = kl_samp.w(mA, mB)
        log({"event": "curv_est_seq_fresh", "sec": time.time() - t0})
    if "seq" in parts:
        rec["seq_same"] = {"proj": torch.stack(same).numpy().tolist(), "ntok": same_tok, "timing_fp32": tsame,
                       "ctx_ntok": [int((c["labels"][:, 1:] != -100).sum()) for c in ctx]}
        rec["seq_fresh"] = {"proj": torch.stack(fresh).numpy().tolist(), "ntok": fresh_tok}
    if "kl" in parts:
        rec["kl_seq_true"] = {"w_at_obs": kl_true_w}
        rec["kl_seq_sampled"] = {"w_at_obs": kl_samp_w}

    # ---- exact JVP form on the first pairs (verifies contexts and mean step reproduce curvature.json) ----
    pname = {id(p): nm for nm, p in bare_model.named_parameters()}
    ntok = sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx)
    chk = []
    for i in range(n_exact_check if "seq" in parts else 0):
        A, B = pairs[i]
        row = {"name": names[i]}
        for br, P, T in (("A", A, mA[i]), ("B", B, mB[i])):
            sync(); a = time.perf_counter()
            q = sum(gn_quad(make_logits_fn(bare_model, [pname[id(P)]], c), [P.detach()], [T.to(P.dtype)]).item()
                    for c in ctx)
            sync()
            row[f"c_{br}"] = q / ntok / max(E[i, 0 if br == "A" else 1], 1e-300)
            row[f"sec_{br}"] = time.perf_counter() - a
        chk.append(row)
        log({"event": "curv_est_exact_check", **row})
    rec["exact_check"] = chk
    torch.backends.cuda.matmul.allow_tf32 = tf32
    rec["sec"] = time.time() - t0
    log({"event": "curv_est_done", "sec": rec["sec"]})
    return rec


def write(rec, path):
    with open(path, "w") as f:
        json.dump(rec, f)

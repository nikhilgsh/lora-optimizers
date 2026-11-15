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
                    max_grad_norm, device, log, t0, on_draw=None):
    """K real optimizer steps from the checkpoint (momentum as checkpointed, production grad_accum), each from the
    reloaded checkpoint. Returns per-pair lists of the K factor steps (dAs, dBs, float32) and the advanced iterator;
    leaves the weights and optimizer at the checkpoint.

    With on_draw, each draw is handed to on_draw(d, dA, dB, grads) instead of stored (the returned lists are empty):
    dA, dB are per-pair factor-step lists and grads the per-pair (g_A, g_B) of the step's pre-clip aggregate gradient
    (mean over the accum micro-batches of the mean-CE loss: what the optimizer observes), in `pairs` order; the clipped
    gradients are rescaled by the clip factor, read as run_one_train_step's pre-clip grad_l2 over the post-clip norm."""
    n = len(pairs)
    dAs = [[] for _ in range(n)]
    dBs = [[] for _ in range(n)]
    for d in range(n_draws):
        load_checkpoint(ckpt, bare_model=bare_model, optimizer=optimizer, scheduler=scheduler)
        pre = snapshot_lora_factors(pairs)
        held = {}

        def grab():   # after clipping, before optimizer.step(): copy the (clipped) factor grads and the clipped norm
            with torch.no_grad():
                held["g"] = [(A.grad.detach().float().clone(), B.grad.detach().float().clone()) for A, B in pairs]
                gs = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
                held["post"] = torch.norm(torch.stack([g.detach().float().norm() for g in gs])).item()
        _, _, train_iter, ns = run_one_train_step(model, optimizer, train_iter, train_loader, grad_accum_steps=accum,
                                                  max_grad_norm=max_grad_norm, device=device,
                                                  pre_step_callback=grab if on_draw is not None else None)
        with torch.no_grad():
            stepA = [A.detach().float() - A0.float() for (A, _), (A0, _) in zip(pairs, pre)]
            stepB = [B.detach().float() - B0.float() for (_, B), (_, B0) in zip(pairs, pre)]
        if on_draw is not None:
            # undo clip_grad_norm_'s common factor: pre-clip = post-clip x (pre-clip norm / post-clip norm)
            f = ns["grad_l2"] / held["post"]
            on_draw(d, stepA, stepB, [(gA.mul_(f), gB.mul_(f)) for gA, gB in held.pop("g")])
        else:
            for i in range(n):
                dAs[i].append(stepA[i])
                dBs[i].append(stepB[i])
        del pre, stepA, stepB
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


# ------------------------------------------------------------------------------- per-branch scalar sign model
# Per pair and branch k in {A, B}: a fixed unit weight direction e_k (the pilot mean step's branch, e_A = u_A/||u_A||),
# the per-batch slope s_{k,j} = -<grad_W L_j, e_k> (L_j the mean-CE loss of training batch j at the effective batch),
# exactly -<grad_A L_j, dA>/||u_A|| (resp. -<grad_B L_j, dB>/||u_B||) since grad_A = (alpha/r) B^T grad_W, and the GN
# curvature c_k = e_k^T G e_k. The scalar model along e_k is L(z) = L0 - mu_k z + c_k z^2/2 with s ~ (mu_k, sigma_k^2);
# its local initial loss is l_k = mu_k^2/(2 c_k), estimated without the 1/M bias of mu-hat^2 as
# (mu-hat^2 - sigma-hat^2/M)/(2 c_k). Sign-model check: a sign step along e_k has E<q, e_k> = 2 Phi(mu/sigma) - 1.

def softmax_gn_bilinear(lg: torch.Tensor, dz1: torch.Tensor, dz2: torch.Tensor):
    """(dz1^T H dz1, dz2^T H dz2, dz1^T H dz2) summed over rows, H = diag p - p p^T, p = softmax(lg); float64."""
    p = torch.softmax(lg, -1)
    a1, a2 = (p * dz1).sum(-1), (p * dz2).sum(-1)
    pd1 = p * dz1
    q11 = ((pd1 * dz1).sum(-1) - a1 * a1).double().sum()
    q12 = ((pd1 * dz2).sum(-1) - a1 * a2).double().sum()
    del pd1
    q22 = ((p * dz2 * dz2).sum(-1) - a2 * a2).double().sum()
    return q11, q22, q12


def token_gn_terms(lg: torch.Tensor, dz1: torch.Tensor, dz2: torch.Tensor, y: torch.Tensor):
    """Per-token GN terms in the inner product <x, z>_p = x^T (diag p - p p^T) z, p = softmax(lg_t), and their
    projections onto two named output directions per token:
      d_temp = lg_t (sharpening), d_tgt = Sigma_p^+ (e_y - p) (target log-prob; <x, d_tgt>_p = x_y - p^T x,
      ||d_tgt||_p^2 = 1/p_y - 1).
    Computed in float64 with centered products (sum_v p_v (a_v - pbar a)(b_v - pbar b)) and 1 - p_y as the sum of the
    other probabilities, so near-deterministic tokens do not cancel catastrophically. A token whose direction has
    ||d||_p^2 <= 1e-12 contributes 0 to that direction's explained part; for the span, a token whose 2 x 2 Gram is
    near-singular (det <= 1e-9 g_tt g_gg) uses the single direction with the larger norm.
    Returns float64 (n,) tensors: q11, q22, q12, the parts explained by d_temp alone (t11, t22, t12), by d_tgt alone
    (g11, g22, g12), by their span (s11, s22, s12), and `degenerate` (1.0 where the span fell back)."""
    lg, dz1, dz2 = lg.double(), dz1.double(), dz2.double()
    lse = torch.logsumexp(lg, -1, keepdim=True)
    p = torch.exp(lg - lse)
    c1 = dz1 - (p * dz1).sum(-1, keepdim=True)
    c2 = dz2 - (p * dz2).sum(-1, keepdim=True)
    cl = lg - (p * lg).sum(-1, keepdim=True)
    ip = lambda a, b: (p * a * b).sum(-1)              # a, b centered
    q11, q22, q12 = ip(c1, c1), ip(c2, c2), ip(c1, c2)
    py = p.gather(1, y[:, None]).squeeze(1)
    one_m_py = p.scatter(1, y[:, None], 0.0).sum(-1)
    tg = lambda c: c.gather(1, y[:, None]).squeeze(1)  # <x, d_tgt>_p = x_y - p^T x for centered x
    a = torch.stack([ip(c1, cl), tg(c1)], -1)
    b = torch.stack([ip(c2, cl), tg(c2)], -1)
    g_tt, g_gg, g_tg = ip(cl, cl), one_m_py / py, tg(cl)
    eps = 1e-12
    ok_t, ok_g = g_tt > eps, g_gg > eps
    t = lambda u, v: torch.where(ok_t, u[:, 0] * v[:, 0] / g_tt.clamp_min(eps), 0.0)
    g = lambda u, v: torch.where(ok_g, u[:, 1] * v[:, 1] / g_gg.clamp_min(eps), 0.0)
    det = g_tt * g_gg - g_tg ** 2
    good = ok_t & ok_g & (det > 1e-9 * g_tt * g_gg)
    detc = torch.where(good, det, torch.ones_like(det))

    def sp(u, v):
        full = (g_gg * u[:, 0] * v[:, 0] - g_tg * (u[:, 0] * v[:, 1] + u[:, 1] * v[:, 0]) + g_tt * u[:, 1] * v[:, 1]) / detc
        single = torch.where(g_tt >= g_gg, t(u, v), g(u, v))
        return torch.where(good, full, single)
    out = {"q11": q11, "q22": q22, "q12": q12, "degenerate": (~good).double()}
    for nm, f in (("t", t), ("g", g), ("s", sp)):
        out[f"{nm}11"], out[f"{nm}22"], out[f"{nm}12"] = f(a, a), f(b, b), f(a, b)
    return out


def token_concentration(terms):
    """From token_gn_terms concatenated over tokens: totals and the GN cosine q12/sqrt(q11 q22); share of each of
    q11, q22, q12 from the top 1% / 10% tokens (ranked by that quantity, |q12| for the cross); the cosine after
    dropping the top 1% tokens by |q12| and by q11 + q22; the fraction of q11, q22, q12 explained by d_temp, d_tgt
    and their span; and the cosine of the residual after removing the span."""
    import numpy as np
    T = {k: v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v) for k, v in terms.items()}
    cos = lambda a, b, c: float(c.sum() / np.sqrt(a.sum() * b.sum()))
    n = len(T["q11"])
    out = {"ntok": n, "q11": float(T["q11"].sum()), "q22": float(T["q22"].sum()), "q12": float(T["q12"].sum()),
           "cos": cos(T["q11"], T["q22"], T["q12"])}
    if "degenerate" in T:
        out["n_degenerate_span"] = int(T["degenerate"].sum())
    for frac in (0.01, 0.10):
        k = max(1, int(round(frac * n)))
        for key in ("q11", "q22", "q12"):
            v = T[key]
            idx = np.argsort(np.abs(v))[::-1][:k]
            out[f"top{int(frac * 100)}pct_share_{key}"] = float(v[idx].sum() / v.sum())
    k = max(1, int(round(0.01 * n)))
    for nm, rank in (("abs_q12", np.abs(T["q12"])), ("q11_plus_q22", T["q11"] + T["q22"])):
        keep = np.ones(n, bool)
        keep[np.argsort(rank)[::-1][:k]] = False
        out[f"cos_drop_top1pct_by_{nm}"] = cos(T["q11"][keep], T["q22"][keep], T["q12"][keep])
    for d, nm in (("t", "temp"), ("g", "tgt"), ("s", "span")):
        for key in ("11", "22", "12"):
            out[f"frac_{nm}_q{key}"] = float(T[f"{d}{key}"].sum() / T[f"q{key}"].sum())
    r11, r22, r12 = T["q11"] - T["s11"], T["q22"] - T["s22"], T["q12"] - T["s12"]
    out["cos_resid_after_span"] = cos(r11, r22, r12)
    return out


def gn_bilinear_tokens(logits_fn, primals, tang1, tang2, y):
    """As gn_bilinear, but returns token_gn_terms (per-token, float64) for targets y."""
    with torch.no_grad():
        lg, dz1 = torch.func.jvp(logits_fn, tuple(primals), tuple(tang1))
        _, dz2 = torch.func.jvp(logits_fn, tuple(primals), tuple(tang2))
        return token_gn_terms(lg.float(), dz1.float(), dz2.float(), y)


def gn_bilinear(logits_fn, primals, tang1, tang2):
    """Two JVPs of one context: (t1^T G t1, t2^T G t2, t1^T G t2), unnormalised token sums."""
    with torch.no_grad():
        lg, dz1 = torch.func.jvp(logits_fn, tuple(primals), tuple(tang1))
        _, dz2 = torch.func.jvp(logits_fn, tuple(primals), tuple(tang2))
        return softmax_gn_bilinear(lg.float(), dz1.float(), dz2.float())


def branch_inner(A0, B0, dA1, dB1, dA2, dB2):
    """(<B0 dA1, B0 dA2>_F, <dB1 A0, dB2 A0>_F) from r x r Grams (float64); branch_energy is the diagonal case."""
    A0, B0, dA1, dB1, dA2, dB2 = (t.double() for t in (A0, B0, dA1, dB1, dA2, dB2))
    return (dA1 * ((B0.T @ B0) @ dA2)).sum().item(), (dB1 * (dB2 @ (A0 @ A0.T))).sum().item()


def line_fit(z, L, L0):
    """Least-squares (slope mu, curvature c) of L(z) - L0 = -mu z + c z^2/2."""
    import numpy as np
    z = np.asarray(z, float)
    X = np.stack([-z, z * z / 2], 1)
    (mu, c), *_ = np.linalg.lstsq(X, np.asarray(L, float) - L0, rcond=None)
    return float(mu), float(c)


def _quart(x):
    import numpy as np
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return None
    return {"median": float(np.median(x)), "q1": float(np.quantile(x, 0.25)), "q3": float(np.quantile(x, 0.75)),
            "q10": float(np.quantile(x, 0.1)), "q90": float(np.quantile(x, 0.9)), "n": int(len(x))}


def _corr(x, y):
    import numpy as np
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    return {"pearson": float(np.corrcoef(x[ok], y[ok])[0, 1]),
            "spearman": float(np.corrcoef(rk(x[ok]), rk(y[ok]))[0, 1]), "n": int(ok.sum())}


def branch_scalar_summary(s, qcos, c, cos_ab, w_real, n_batches):
    """Sign-model parameters from raw draws. s, qcos: (D, P, 2) per-draw slopes s_{k,j} and cosines <q_{k,j}, e_k>
    (the last column-P row may be the joint direction; the caller splits it); the first n_batches draws are the
    slope batches (mu, sigma^2), the rest the sign-check draws (m, p). c: (P, 2) curvature, cos_ab: (P,) curvature
    cosine e_A^T G e_B / sqrt(c_A c_B), w_real: (P,) DiMuon's realized w = E_B/(E_A+E_B). Returns per-row arrays and
    the across-row summary."""
    import math

    import numpy as np
    s, qcos, c = np.asarray(s, float), np.asarray(qcos, float), np.asarray(c, float)
    M = n_batches
    sM, qK = s[:M], qcos[M:]
    mu, var = sM.mean(0), sM.var(0, ddof=1)
    sd = np.sqrt(var)
    erf = np.vectorize(math.erf)
    l = (mu ** 2 - var / M) / (2 * c)
    nc = var / c
    pred = erf(mu / (math.sqrt(2) * sd))
    m = qK.mean(0) if len(qK) else np.full_like(mu, np.nan)
    p = (1 - qK ** 2).mean(0) if len(qK) else np.full_like(mu, np.nan)
    # pooled over all draws (both sets), and the paired agreement sign(s_j) == sign(<q_j, e>)
    mu_all, sd_all = s.mean(0), s.std(0, ddof=1)
    rows = {"mu": mu, "sigma2": var, "c": c, "l": l, "noise_to_curv": nc, "snr": mu / sd, "m": m,
            "pred_m": pred, "p_perp": p, "m_all": qcos.mean(0), "pred_m_all": erf(mu_all / (math.sqrt(2) * sd_all)),
            "sign_agree": (np.sign(s) == np.sign(qcos)).mean(0)}
    rows = {k: v.tolist() for k, v in rows.items()}
    rows.update(cos_ab=np.asarray(cos_ab, float).tolist(), w_eq=(c[:, 0] / c.sum(1)).tolist(),
                w_real=np.asarray(w_real, float).tolist())
    return rows


def branch_scalar_ratios(rows, band=(0.7, 1.4)):
    """Across-pair summary of the A/B ratios from branch_scalar_summary rows (pairs only, not the joint row)."""
    import numpy as np
    g = lambda k: np.asarray(rows[k], float)
    l, nc, mu, sig2, c = g("l"), g("noise_to_curv"), g("mu"), g("sigma2"), g("c")
    lr = l[:, 0] / l[:, 1]
    valid = (l[:, 0] > 0) & (l[:, 1] > 0)
    log_l = np.where(valid, np.log(np.where(valid, lr, 1.0)), np.nan)
    log_nc = np.log(nc[:, 0] / nc[:, 1])
    Y = np.exp(log_l / 2)
    raw_l = mu ** 2 / (2 * c)                            # uncorrected mu-hat^2/(2c), always positive
    Y_raw = np.sqrt(raw_l[:, 0] / raw_l[:, 1])
    w_eq, w_real = g("w_eq"), g("w_real")
    out = {"n_pairs": int(len(lr)), "n_valid_l": int(valid.sum()),
           "n_l_nonpositive": {"A": int((l[:, 0] <= 0).sum()), "B": int((l[:, 1] <= 0).sum())},
           "log_lA_over_lB": _quart(log_l), "log_nc_A_over_nc_B": _quart(log_nc), "Y_A_over_Y_B": _quart(Y),
           "Y_A_over_Y_B_uncorrected": _quart(Y_raw), "nc_A_over_nc_B": _quart(np.exp(log_nc)),
           "log_sigma2_A_over_B": _quart(np.log(sig2[:, 0] / sig2[:, 1])),
           "log_cA_over_cB": _quart(np.log(c[:, 0] / c[:, 1])),
           "snr": {"A": _quart(g("snr")[:, 0]), "B": _quart(g("snr")[:, 1])},
           "cos_ab": _quart(g("cos_ab")), "w_eq": _quart(w_eq), "w_real": _quart(w_real),
           "corr_log_l_ratio_vs_w_eq": _corr(log_l, w_eq), "corr_log_l_ratio_vs_w_real": _corr(log_l, w_real),
           "corr_log_nc_ratio_vs_w_eq": _corr(log_nc, w_eq), "corr_log_nc_ratio_vs_w_real": _corr(log_nc, w_real),
           "corr_w_eq_vs_w_real": _corr(w_eq, w_real)}
    sign = {}
    for j, k in enumerate("AB"):
        m, pm = g("m")[:, j], g("pred_m")[:, j]
        sign[k] = {"m": _quart(m), "pred_m": _quart(pm), "m_minus_pred": _quart(m - pm), "corr_m_pred": _corr(m, pm),
                   "p_perp": _quart(g("p_perp")[:, j]), "m_all": _quart(g("m_all")[:, j]),
                   "pred_m_all": _quart(g("pred_m_all")[:, j]), "sign_agree": _quart(g("sign_agree")[:, j])}
    out["sign_check"] = sign
    yr, nr = out["Y_A_over_Y_B"], out["nc_A_over_nc_B"]
    out["prediction"] = {"band": list(band),
                         "Y_ratio_median": yr and yr["median"],
                         "Y_ratio_in_band": bool(yr and band[0] <= yr["median"] <= band[1]),
                         "nc_ratio_median": nr and nr["median"],
                         "nc_ratio_in_band": bool(nr and band[0] <= nr["median"] <= band[1])}
    return out


MODULE_TYPES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def pick_line_pairs(names, spec=None):
    """Indices of the line-check pairs: `spec` a comma list of name substrings, else one pair per module type with
    the layer spread evenly over depth."""
    import re
    if spec:
        return [next(i for i, nm in enumerate(names) if sub in nm) for sub in spec.split(",") if sub]
    layers = sorted({int(m.group(1)) for nm in names if (m := re.search(r"layers\.(\d+)\.", nm))})
    out = []
    for j, mod in enumerate(MODULE_TYPES):
        L = layers[round(j * (len(layers) - 1) / (len(MODULE_TYPES) - 1))]
        hit = [i for i, nm in enumerate(names) if f"layers.{L}." in nm and f".{mod}" in nm]
        if hit:
            out.append(hit[0])
    return out


def branch_scalar(*, ckpt, bare_model, model, optimizer, scheduler, pairs, names, train_iter, train_loader,
                  eval_loader, n_pilot, n_batches, n_sign, accum, max_grad_norm, device, n_ctx, n_line_ctx,
                  line_pairs, scale, log, z_grid=(-2.0, -1.0, 1.0, 2.0)):
    """Per-pair, per-branch scalar sign-model parameters at a checkpoint (see the block comment above).

    1. pilot: n_pilot DiMuon draws (mean_step_draws) -> mean step (dA, dB) -> e_A, e_B; the n_ctx GN contexts are the
       next training sequences (as branch_curvature, so with the same n_pilot they are its contexts and mean step).
    2./4. n_batches + n_sign further draws (fresh data, each from the reloaded checkpoint): each yields the pre-clip
       aggregate gradient of its batch (slope s_{k,j}) and the DiMuon step itself (cosine <q_{k,j}, e_k>). The first
       n_batches draws give mu, sigma^2; the last n_sign the sign check m, p.
    3. c_k and the curvature cosine from two JVPs per pair (gn_bilinear), float32, math SDPA.
    5. eval-mode held-out loss along e_k at z in z_grid x z* (z* = mu/c) for `line_pairs` and the joint direction.
    Row P of the arrays (index n) is the joint direction (all pairs at once)."""
    import numpy as np
    t0 = time.time()
    n = len(pairs)
    dAs, dBs, train_iter = mean_step_draws(ckpt=ckpt, bare_model=bare_model, model=model, optimizer=optimizer,
                                           scheduler=scheduler, pairs=pairs, train_iter=train_iter,
                                           train_loader=train_loader, n_draws=n_pilot, accum=accum,
                                           max_grad_norm=max_grad_norm, device=device, log=log, t0=t0)
    mA = [torch.stack(x).mean(0) for x in dAs]
    mB = [torch.stack(x).mean(0) for x in dBs]
    del dAs, dBs
    A0s = [A.detach().float().clone() for A, _ in pairs]
    B0s = [B.detach().float().clone() for _, B in pairs]
    E = np.array([branch_energy(A0s[i], B0s[i], mA[i], mB[i]) for i in range(n)])     # unscaled ||B dA||^2, ||dB A||^2
    nrm = scale * np.sqrt(E)                                                             # ||u_k||_F
    nrmJ = scale * np.sqrt(E.sum(0))
    ctx, train_iter = take_contexts(train_iter, train_loader, n_ctx, device)

    D = n_batches + n_sign
    S = np.zeros((D, n + 1, 2))
    Q = np.zeros((D, n + 1, 2))
    Ed = np.zeros((D, n, 2))

    def on_draw(d, stA, stB, g):
        with torch.no_grad():
            pr = np.array([[(g[i][0].double() * mA[i].double()).sum().item(),
                            (g[i][1].double() * mB[i].double()).sum().item()] for i in range(n)])
            inn = np.array([branch_inner(A0s[i], B0s[i], stA[i], stB[i], mA[i], mB[i]) for i in range(n)])
            Ed[d] = [branch_energy(A0s[i], B0s[i], stA[i], stB[i]) for i in range(n)]
        S[d, :n] = -pr / nrm
        S[d, n] = -pr.sum(0) / nrmJ
        Q[d, :n] = inn / np.sqrt(Ed[d] * E)
        Q[d, n] = inn.sum(0) / np.sqrt(Ed[d].sum(0) * E.sum(0))
        log({"event": "branch_scalar_draw", "draw": d, "s_joint": S[d, n].tolist(), "q_joint": Q[d, n].tolist(),
             "sec": time.time() - t0})
    _, _, train_iter = mean_step_draws(ckpt=ckpt, bare_model=bare_model, model=model, optimizer=optimizer,
                                       scheduler=scheduler, pairs=pairs, train_iter=train_iter,
                                       train_loader=train_loader, n_draws=D, accum=accum,
                                       max_grad_norm=max_grad_norm, device=device, log=log, t0=t0, on_draw=on_draw)
    optimizer.zero_grad(set_to_none=True)

    # ---- curvature, float32 ----
    ntok = sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx)
    bare_model.float()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    pname = {id(p): nm for nm, p in bare_model.named_parameters()}
    tA = [mA[i] / float(nrm[i, 0]) for i in range(n)]
    tB = [mB[i] / float(nrm[i, 1]) for i in range(n)]

    def bil(sel, tAs, tBs):
        params = [p for i in sel for p in pairs[i]]
        keys = [pname[id(p)] for p in params]
        z = lambda P: torch.zeros_like(P)
        t1 = [t for i in sel for t in (tAs[i].to(pairs[i][0].dtype), z(pairs[i][1]))]
        t2 = [t for i in sel for t in (z(pairs[i][0]), tBs[i].to(pairs[i][1].dtype))]
        acc = np.zeros(3)
        for cx in ctx:
            acc += [x.item() for x in gn_bilinear(make_logits_fn(bare_model, keys, cx), [p.detach() for p in params],
                                                  t1, t2)]
        return acc / ntok

    C = np.zeros((n + 1, 2))
    cosab = np.zeros(n + 1)
    for i in range(n):
        q11, q22, q12 = bil([i], tA, tB)
        C[i], cosab[i] = (q11, q22), q12 / np.sqrt(q11 * q22)
        if i % 8 == 0:
            log({"event": "branch_scalar_curv", "i": i, "name": names[i], "c_A": q11, "c_B": q22, "cos": cosab[i],
                 "sec": time.time() - t0})
    tAJ = [mA[i] / float(nrmJ[0]) for i in range(n)]
    tBJ = [mB[i] / float(nrmJ[1]) for i in range(n)]
    q11, q22, q12 = bil(list(range(n)), tAJ, tBJ)
    C[n], cosab[n] = (q11, q22), q12 / np.sqrt(q11 * q22)
    log({"event": "branch_scalar_curv_joint", "c_A": q11, "c_B": q22, "cos": cosab[n], "sec": time.time() - t0})

    w_real = np.append(E[:, 1] / E.sum(1), E.sum(0)[1] / E.sum())
    rows = branch_scalar_summary(S, Q, C, cosab, w_real, n_batches)

    # ---- line check: eval-mode held-out loss along e_k ----
    bare_model.eval()
    lctx, cnt = [], 0
    for b in eval_loader:
        lctx.append({k: v.to(device) for k, v in b.items()})
        cnt += b["input_ids"].shape[0]
        if cnt >= n_line_ctx:
            break

    def held_loss():
        tot, nt = 0.0, 0
        with torch.no_grad():
            for cx in lctx:
                lg = make_logits_fn(bare_model, [], cx)().float()
                y = cx["labels"][:, 1:][cx["labels"][:, 1:] != -100]
                tot += torch.nn.functional.cross_entropy(lg, y, reduction="none").double().sum().item()
                nt += int(y.numel())
        return tot / nt, nt
    L0, line_ntok = held_loss()
    line = []
    for idx in list(line_pairs) + ["joint"]:
        sel = list(range(n)) if idx == "joint" else [idx]
        r = n if idx == "joint" else idx
        tAs, tBs = (tAJ, tBJ) if idx == "joint" else (tA, tB)
        rec = {"name": "joint" if idx == "joint" else names[idx]}
        for k, br in enumerate("AB"):
            mu, cc = rows["mu"][r][k], rows["c"][r][k]
            zs = mu / cc
            P = [pairs[i][k] for i in sel]
            T = [(tAs if k == 0 else tBs)[i] for i in sel]
            orig = [p.detach().clone() for p in P]
            Ls = []
            for zz in z_grid:
                with torch.no_grad():
                    for p, o, t in zip(P, orig, T):
                        p.copy_(o + (zz * zs) * t.to(p.dtype))
                Ls.append(held_loss()[0])
            with torch.no_grad():
                for p, o in zip(P, orig):
                    p.copy_(o)
            zabs = [zz * zs for zz in z_grid]
            mu_fit, c_fit = line_fit(zabs, Ls, L0)
            rec[br] = {"mu": mu, "c": cc, "z_star": zs, "z": zabs, "loss": Ls,
                       "pred": [L0 - mu * z + cc * z * z / 2 for z in zabs],
                       "delta": [x - L0 for x in Ls], "pred_delta": [-mu * z + cc * z * z / 2 for z in zabs],
                       "mu_fit": mu_fit, "c_fit": c_fit}
        line.append(rec)
        log({"event": "branch_scalar_line", "name": rec["name"],
             **{f"{br}_{q}": rec[br][q] for br in "AB" for q in ("mu", "mu_fit", "c", "c_fit")},
             "sec": time.time() - t0})
    bare_model.train()
    torch.backends.cuda.matmul.allow_tf32 = tf32

    pair_rows = {k: v[:n] for k, v in rows.items()}
    joint = {k: v[n] for k, v in rows.items()}
    res = {"config": {"n_pairs": n, "n_pilot": n_pilot, "n_batches": n_batches, "n_sign": n_sign,
                      "grad_accum": accum, "batch_size": getattr(train_loader, "batch_size", None),
                      "n_ctx": n_ctx, "ntok_ctx": ntok, "n_line_ctx": cnt, "ntok_line": line_ntok,
                      "lora_scale": scale, "z_grid": list(z_grid), "max_grad_norm": max_grad_norm,
                      "slope_grad": "pre-clip aggregate (mean over grad_accum micro-batches of mean CE)"},
           "names": names, "E_mean_step": E.tolist(), "per_pair": pair_rows, "joint": joint,
           "summary": branch_scalar_ratios(pair_rows), "line": line, "line_L0": L0,
           "raw": {"s": S.tolist(), "qcos": Q.tolist(), "E_draw": Ed.tolist()}, "sec": time.time() - t0}
    log({"event": "branch_scalar", "sec": res["sec"], **res["summary"]["prediction"]})
    return res


def format_summary(res):
    """A short text summary of a branch_scalar result."""
    sm, j, cf = res["summary"], res["joint"], res["config"]
    f = lambda q: "n/a" if not q else f"{q['median']:.3g} [{q['q1']:.3g}, {q['q3']:.3g}]"
    out = [f"branch_scalar: {sm['n_pairs']} pairs, M={cf['n_batches']} slope batches (batch {cf['batch_size']} x accum "
           f"{cf['grad_accum']}), K2={cf['n_sign']} sign draws, n_ctx={cf['n_ctx']}",
           f"  Y_A/Y_B = sqrt(l_A/l_B): median [q1, q3] {f(sm['Y_A_over_Y_B'])} (valid {sm['n_valid_l']}; "
           f"uncorrected {f(sm['Y_A_over_Y_B_uncorrected'])})",
           f"  (sigma_A^2/c_A)/(sigma_B^2/c_B): {f(sm['nc_A_over_nc_B'])};  c_A/c_B: exp {f(sm['log_cA_over_cB'])} (log)",
           f"  curvature cosine e_A^T G e_B/sqrt(c_A c_B): {f(sm['cos_ab'])};  w_eq {f(sm['w_eq'])};  "
           f"w_real {f(sm['w_real'])}",
           f"  prediction (band {sm['prediction']['band']}): Y ratio in band {sm['prediction']['Y_ratio_in_band']}, "
           f"noise/curv ratio in band {sm['prediction']['nc_ratio_in_band']}"]
    for k in "AB":
        sc = sm["sign_check"][k]
        out.append(f"  sign check {k}: m {f(sc['m'])} vs 2Phi(mu/sigma)-1 {f(sc['pred_m'])}; p_perp {f(sc['p_perp'])}")
    out.append("  joint: " + ", ".join(f"{k}=({j[k][0]:.3g}, {j[k][1]:.3g})" for k in
                                       ("mu", "sigma2", "c", "l", "noise_to_curv", "m", "pred_m")))
    for r in res["line"]:
        out.append(f"  line {r['name'][-40:]}: " + "; ".join(
            f"{b}: mu {r[b]['mu']:.3g}/fit {r[b]['mu_fit']:.3g}, c {r[b]['c']:.3g}/fit {r[b]['c_fit']:.3g}"
            for b in "AB"))
    return "\n".join(out)


def gram_cosines(G):
    """From a K x K Gram of K draws of one branch: q_j = u_j/||u_j||, Q = normalized Gram. Returns per-draw
    cos(q_j, mean of the others) (leave-one-out), cos(q_j, mean of all) and the mean-direction quantities
    m = mean_j <q_j, e>, p = mean_j (1 - <q_j, e>^2) with e the unit mean of all K q's (in-sample) and e_{-j} (LOO)."""
    import numpy as np
    G = np.asarray(G, float)
    d = np.sqrt(np.diag(G))
    Q = G / np.outer(d, d)
    K = len(Q)
    tot = Q.sum(1)                                     # <q_j, sum_i q_i>
    S = Q.sum()                                        # ||sum q||^2
    cos_all = tot / np.sqrt(S)
    loo_num = tot - 1.0                                # <q_j, sum_{i != j} q_i>
    loo_nrm2 = S - 2 * tot + 1.0                       # ||sum_{i != j} q_i||^2
    cos_loo = loo_num / np.sqrt(np.maximum(loo_nrm2, 1e-300))
    # residuals q_j - mean_i q_i: their Gram is H Q H (H the centering matrix); its eigenvalues are the residual PCA
    # spectrum (rank <= K - 1)
    H = np.eye(K) - 1.0 / K
    lam = np.clip(np.sort(np.linalg.eigvalsh(H @ Q @ H))[::-1], 0, None)
    tl = lam.sum()
    res_pca = {"top1_frac": float(lam[0] / tl), "top2_frac": float(lam[:2].sum() / tl),
               "participation_ratio": float(tl ** 2 / (lam ** 2).sum()), "max_rank": K - 1,
               "resid_energy_frac": float(tl / K)}     # mean ||q_j - qbar||^2 (q unit)
    return {"cos_loo": cos_loo.tolist(), "cos_all": cos_all.tolist(), "m_loo": float(cos_loo.mean()),
            "p_loo": float((1 - cos_loo ** 2).mean()), "m_all": float(cos_all.mean()),
            "p_all": float((1 - cos_all ** 2).mean()), "mean_offdiag_cos": float((Q.sum() - K) / (K * (K - 1))),
            "resid_pca": res_pca}


def branch_draw_gram(*, ckpt, bare_model, model, optimizer, scheduler, pairs, names, train_iter, train_loader,
                     n_draws, accum, max_grad_norm, device, log, n_ctx=0, scale=1.0, pair_cross_draws=0,
                     tokens=False, gn_gram_draws=0):
    """Item 4 of the scalar sign-model test, from K DiMuon draws alone: per pair and branch the K x K Gram
    <u_{k,i}, u_{k,j}>_F of the branch steps (u_A = B dA, u_B = dB A; alpha/r cancels in cosines), and the joint
    (all-pairs) Gram. The scalar model (each branch moves along one line) predicts |cos| = 1 and p = 0. Draws are
    held on the host (K x one LoRA-sized copy).

    With n_ctx > 0, for the JOINT residuals r_j = q_j - qbar of each branch: GN curvature c(v) = v^T G v/||v||^2
    (float32 JVPs over the next n_ctx training sequences, as branch_curvature) along the top-2 residual principal
    directions v = sum_j a_j r_j (a the unit eigenvectors of the centered Gram, ||v||^2 = lambda), of the residual
    bulk sum_j r_j^T G r_j / sum_j ||r_j||^2 (K JVP sets), and of the mean direction qbar. Also the GN cross-cosine
    between the A- and B-branch NOISE parts of the same draw, n_{A,j} = B (dA_j - mean dA), n_{B,j} = (dB_j - mean dB) A:
    n_A^T G n_B / sqrt(n_A^T G n_A n_B^T G n_B), jointly (all pairs, every draw) and per pair for the first
    `pair_cross_draws` draws (2 JVPs per pair and draw)."""
    import numpy as np
    t0 = time.time()
    n = len(pairs)
    hostA = [[] for _ in range(n)]
    hostB = [[] for _ in range(n)]

    def on_draw(d, stA, stB, g):
        for i in range(n):
            hostA[i].append(stA[i].cpu())
            hostB[i].append(stB[i].cpu())
    _, _, train_iter = mean_step_draws(ckpt=ckpt, bare_model=bare_model, model=model, optimizer=optimizer,
                                       scheduler=scheduler, pairs=pairs, train_iter=train_iter,
                                       train_loader=train_loader, n_draws=n_draws, accum=accum,
                                       max_grad_norm=max_grad_norm, device=device, log=log, t0=t0, on_draw=on_draw)
    optimizer.zero_grad(set_to_none=True)
    GA, GB = np.zeros((n, n_draws, n_draws)), np.zeros((n, n_draws, n_draws))
    with torch.no_grad():
        for i, (A, B) in enumerate(pairs):
            A0, B0 = A.detach().double(), B.detach().double()
            X = torch.stack(hostA[i]).to(device).double()          # (K, r, d_in)
            Y = torch.stack(hostB[i]).to(device).double()          # (K, d_out, r)
            GA[i] = torch.einsum("irc,rs,jsc->ij", X, B0.T @ B0, X).cpu().numpy()
            GB[i] = torch.einsum("iar,rs,jas->ij", Y, A0 @ A0.T, Y).cpu().numpy()
    per = []
    for i in range(n):
        ca, cb = gram_cosines(GA[i]), gram_cosines(GB[i])
        per.append({"name": names[i], "A": ca, "B": cb,
                    "w_draws": (np.diag(GB[i]) / (np.diag(GA[i]) + np.diag(GB[i]))).tolist()})
    joint = {"A": gram_cosines(GA.sum(0)), "B": gram_cosines(GB.sum(0))}
    if n_ctx > 0 and gn_gram_draws > 0:
        joint["gn_gram"] = _joint_gn_gram(bare_model, pairs, hostA, hostB, train_iter, train_loader, n_ctx, device,
                                          gn_gram_draws, log, t0)
    elif n_ctx > 0:
        joint["resid_curv"] = _joint_resid_curv(bare_model, pairs, hostA, hostB, GA.sum(0), GB.sum(0), train_iter,
                                                train_loader, n_ctx, device, scale, log, t0)
        xc = _noise_cross_cos(bare_model, pairs, hostA, hostB, joint["resid_curv"]["ctx"], device, log, t0,
                              pair_cross_draws, tokens=tokens)
        joint["noise_cross_cos"] = xc["joint"]
        for k in ("tokens_mean_step", "tokens_noise_draw0", "tokens_noise_pooled", "tokens_noise_per_draw_median"):
            if k in xc:
                joint[k] = xc[k]
        for i, r in enumerate(per):
            if xc["per_pair"]:
                r["noise_cross_cos"] = xc["per_pair"][i]
        joint["resid_curv"].pop("ctx")
    del hostA, hostB
    summ = {}
    for k in "AB":
        for q in ("p_loo", "m_loo", "p_all", "m_all", "mean_offdiag_cos"):
            summ[f"{q}_{k}"] = _quart([r[k][q] for r in per])
        summ[f"cos_loo_all_draws_{k}"] = _quart([c for r in per for c in r[k]["cos_loo"]])
        for q in ("top1_frac", "top2_frac", "participation_ratio"):
            summ[f"resid_{q}_{k}"] = _quart([r[k]["resid_pca"][q] for r in per])
    if per and "noise_cross_cos" in per[0]:
        summ["noise_cross_cos_pair_mean"] = _quart([float(np.mean(r["noise_cross_cos"])) for r in per])
    res = {"config": {"n_pairs": n, "n_draws": n_draws, "grad_accum": accum,
                      "batch_size": getattr(train_loader, "batch_size", None), "max_grad_norm": max_grad_norm},
           "joint": joint, "summary_over_pairs": summ, "per_pair": per,
           "gram_A": GA.tolist(), "gram_B": GB.tolist(), "sec": time.time() - t0}
    log({"event": "branch_draw_gram", "sec": res["sec"],
         **{f"joint_{k}_{q}": joint[k][q] for k in "AB" for q in ("p_loo", "m_loo")},
         **{f"median_{q}": v["median"] for q, v in summ.items() if v and not q.startswith("cos_loo")}})
    return res


def _joint_resid_curv(bare_model, pairs, hostA, hostB, GA, GB, train_iter, train_loader, n_ctx, device, scale, log,
                      t0):
    import numpy as np
    ctx, _ = take_contexts(train_iter, train_loader, n_ctx, device)
    ntok = sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx)
    bare_model.float()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    pname = {id(p): nm for nm, p in bare_model.named_parameters()}
    out = {"n_ctx": n_ctx, "ntok": ntok}
    for k, G, host in ((0, GA, hostA), (1, GB, hostB)):
        K = len(G)
        nrm = np.sqrt(np.diag(G))                      # unscaled joint ||u_j||
        Q = G / np.outer(nrm, nrm)
        H = np.eye(K) - 1.0 / K
        lam, V = np.linalg.eigh(H @ Q @ H)
        o = np.argsort(lam)[::-1]
        lam, V = lam[o], V[:, o]
        params = [pr[k] for pr in pairs]
        keys = [pname[id(p)] for p in params]

        def quad(coef):                                # tangent sum_j coef_j (factor step j); returns v^T G v / ntok
            cf = torch.as_tensor(coef, dtype=torch.float32, device=device)
            tang = [torch.einsum("j,j...->...", cf, torch.stack(host[i]).to(device).float()).to(p.dtype)
                    for i, p in enumerate(params)]
            acc = 0.0
            for c in ctx:
                acc += gn_quad(make_logits_fn(bare_model, keys, c), [p.detach() for p in params], tang).item()
            return acc / ntok
        rec = {"K": K, "lambda": lam.tolist(), "top1_frac": float(lam[0] / lam.sum()),
               "top2_frac": float(lam[:2].sum() / lam.sum())}
        for m in range(2):
            a = V[:, m] - V[:, m].mean()               # v = sum_j a_j r_j = sum_j (a_j - abar) q_j
            rec[f"c_pc{m + 1}"] = quad(a / (scale * nrm)) / lam[m]     # q_j = scale u_j/(scale ||u_j||)
        num = 0.0
        for j in range(K):
            e = -np.ones(K) / K
            e[j] += 1.0                                # r_j = q_j - qbar
            num += quad(e / (scale * nrm))
        rec["c_bulk"] = num / float(np.trace(H @ Q @ H))
        rec["c_mean_dir"] = quad(np.ones(K) / K / (scale * nrm)) / float(Q.sum() / K ** 2)
        out["AB"[k]] = rec
        log({"event": "branch_draw_gram_curv", "branch": "AB"[k], **{q: rec[q] for q in
             ("c_pc1", "c_pc2", "c_bulk", "c_mean_dir", "top1_frac")}, "sec": time.time() - t0})
    torch.backends.cuda.matmul.allow_tf32 = tf32
    out["ctx"] = ctx
    return out


def _joint_gn_gram(bare_model, pairs, hostA, hostB, train_iter, train_loader, n_ctx, device, n_res, log, t0):
    """Joint (all-pairs) GN and Euclidean Grams of 2 + 2 n_res merged directions: the mean step of each branch
    (mA: B mean(dA), mB: mean(dB) A) and the residuals of the first n_res draws of each branch (rA_j: B (dA_j - mean),
    rB_j: (dB_j - mean) A). GN form = token-mean dz_a^T (diag p - p p^T) dz_b over the next n_ctx training sequences
    (float32 JVPs, centered float64 sums). Returns labels, both Grams and both cosine matrices; the control for the
    same-draw A/B noise GN cosine: same-draw (rA_j, rB_j) vs cross-draw (rA_i, rB_j), (rA_i, rA_j), (rB_i, rB_j)."""
    import numpy as np
    ctx, _ = take_contexts(train_iter, train_loader, n_ctx, device)
    ntok = sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx)
    bare_model.float()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    pname = {id(p): nm for nm, p in bare_model.named_parameters()}
    K = len(hostA[0])
    labels = ["mA", "mB"] + [f"rA{j}" for j in range(n_res)] + [f"rB{j}" for j in range(n_res)]
    coefs = [("A", np.ones(K) / K), ("B", np.ones(K) / K)]
    for br in "AB":
        for j in range(n_res):
            e = -np.ones(K) / K
            e[j] += 1.0
            coefs.append((br, e))
    params = [p for pr in pairs for p in pr]
    keys = [pname[id(p)] for p in params]

    def tangent(br, coef):
        cf = torch.as_tensor(coef, dtype=torch.float32, device=device)
        out = []
        for i, (A, B) in enumerate(pairs):
            if br == "A":
                out += [torch.einsum("j,j...->...", cf, torch.stack(hostA[i]).to(device).float()).to(A.dtype),
                        torch.zeros_like(B)]
            else:
                out += [torch.zeros_like(A),
                        torch.einsum("j,j...->...", cf, torch.stack(hostB[i]).to(device).float()).to(B.dtype)]
        return out
    D = len(coefs)
    G = np.zeros((D, D))
    with torch.no_grad():
        for ci, c in enumerate(ctx):
            f = make_logits_fn(bare_model, keys, c)
            prim = [p.detach() for p in params]
            cs, p = [], None
            for br, coef in coefs:
                lg, dz = torch.func.jvp(f, tuple(prim), tuple(tangent(br, coef)))
                if p is None:
                    p = torch.softmax(lg.float(), -1)
                dz = dz.float()
                cs.append(dz - (p * dz).sum(-1, keepdim=True))
                del dz, lg
            for a in range(D):
                for b in range(a, D):
                    G[a, b] += (p * cs[a] * cs[b]).sum(-1).double().sum().item()
            del cs, p
            log({"event": "branch_gn_gram_ctx", "ctx": ci, "sec": time.time() - t0})
    G = np.triu(G) + np.triu(G, 1).T
    G /= ntok
    # Euclidean Gram of the same merged directions (alpha/r cancels in cosines)
    E = np.zeros((D, D))
    with torch.no_grad():
        for i, (A, B) in enumerate(pairs):
            A0, B0 = A.detach().double(), B.detach().double()
            X = torch.stack(hostA[i]).to(device).double()
            Y = torch.stack(hostB[i]).to(device).double()
            U = [torch.einsum("j,j...->...", torch.as_tensor(cf, dtype=torch.float64, device=device),
                              X if br == "A" else Y) for br, cf in coefs]
            for a in range(D):
                for b in range(a, D):
                    ba, bb = coefs[a][0], coefs[b][0]
                    if ba == "A" and bb == "A":
                        v = (U[a] * ((B0.T @ B0) @ U[b])).sum()
                    elif ba == "B" and bb == "B":
                        v = (U[a] * (U[b] @ (A0 @ A0.T))).sum()
                    else:                              # <B dA, dB A> = tr(dA^T B^T dB A)
                        dA_, dB_ = (U[a], U[b]) if ba == "A" else (U[b], U[a])
                        v = ((B0.T @ dB_) * (dA_ @ A0.T)).sum()
                    E[a, b] += v.item()
    E = np.triu(E) + np.triu(E, 1).T
    cosm = lambda M: M / np.sqrt(np.outer(np.diag(M), np.diag(M)))
    Cg, Ce = cosm(G), cosm(E)
    iA = [labels.index(f"rA{j}") for j in range(n_res)]
    iB = [labels.index(f"rB{j}") for j in range(n_res)]
    off = [(a, b) for a in range(n_res) for b in range(n_res) if a != b]
    summ = {}
    for nm, C in (("gn", Cg), ("euclid", Ce)):
        summ[nm] = {"same_draw_AB": float(np.mean([C[iA[j], iB[j]] for j in range(n_res)])),
                    "cross_draw_AB": float(np.mean([C[iA[a], iB[b]] for a, b in off])),
                    "cross_draw_AA": float(np.mean([C[iA[a], iA[b]] for a, b in off])),
                    "cross_draw_BB": float(np.mean([C[iB[a], iB[b]] for a, b in off])),
                    "resid_vs_mean_A": float(np.mean([C[iA[j], 0] for j in range(n_res)])),
                    "resid_vs_mean_B": float(np.mean([C[iB[j], 1] for j in range(n_res)])),
                    "resid_A_vs_mean_B": float(np.mean([C[iA[j], 1] for j in range(n_res)])),
                    "resid_B_vs_mean_A": float(np.mean([C[iB[j], 0] for j in range(n_res)])),
                    "mean_A_vs_mean_B": float(C[0, 1])}
    torch.backends.cuda.matmul.allow_tf32 = tf32
    log({"event": "branch_gn_gram", **{f"{nm}_{k}": v for nm, d in summ.items() for k, v in d.items()},
         "sec": time.time() - t0})
    return {"labels": labels, "K": K, "n_ctx": n_ctx, "ntok": ntok, "gn_gram": G.tolist(), "euclid_gram": E.tolist(),
            "gn_cos": Cg.tolist(), "euclid_cos": Ce.tolist(), "summary": summ}


def _noise_cross_cos(bare_model, pairs, hostA, hostB, ctx, device, log, t0, pair_cross_draws, tokens=False):
    """GN cross-cosine of the A and B noise parts of each draw (see branch_draw_gram); model already float32."""
    import numpy as np
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    pname = {id(p): nm for nm, p in bare_model.named_parameters()}
    K = len(hostA[0])

    def resid(host, i, j):                             # j = None: the mean step itself
        X = torch.stack(host[i]).to(device).float()
        return X.mean(0) if j is None else X[j] - X.mean(0)

    def bil(sel, j, tok=False):
        params = [p for i in sel for p in pairs[i]]
        keys = [pname[id(p)] for p in params]
        t1, t2 = [], []
        for i in sel:
            A, B = pairs[i]
            t1 += [resid(hostA, i, j).to(A.dtype), torch.zeros_like(B)]
            t2 += [torch.zeros_like(A), resid(hostB, i, j).to(B.dtype)]
        acc, terms = np.zeros(3), []
        for c in ctx:
            f = make_logits_fn(bare_model, keys, c)
            prim = [p.detach() for p in params]
            if tok:
                y = c["labels"][:, 1:][c["labels"][:, 1:] != -100]
                tt = gn_bilinear_tokens(f, prim, t1, t2, y)
                terms.append({k: v.cpu() for k, v in tt.items()})
                acc += [tt["q11"].sum().item(), tt["q22"].sum().item(), tt["q12"].sum().item()]
            else:
                acc += [x.item() for x in gn_bilinear(f, prim, t1, t2)]
        if tok:
            return acc, {k: torch.cat([t[k] for t in terms]) for k in terms[0]}
        return acc
    out = {"joint": {"cos": [], "qA": [], "qB": [], "qAB": []}, "per_pair": None}
    allp = list(range(len(pairs)))
    if tokens:
        _, tm = bil(allp, None, tok=True)
        out["tokens_mean_step"] = token_concentration(tm)
        log({"event": "branch_tokens_mean", **out["tokens_mean_step"], "sec": time.time() - t0})
        noise_terms = []
    for j in range(K):
        if tokens:
            (q11, q22, q12), tn = bil(allp, j, tok=True)
            noise_terms.append(tn)
            if j == 0:
                out["tokens_noise_draw0"] = token_concentration(tn)
        else:
            q11, q22, q12 = bil(allp, j)
        for k, v in (("qA", q11), ("qB", q22), ("qAB", q12), ("cos", q12 / np.sqrt(q11 * q22))):
            out["joint"][k].append(float(v))
        log({"event": "branch_noise_cross_joint", "draw": j, "cos": out["joint"]["cos"][-1], "sec": time.time() - t0})
    if tokens:
        out["tokens_noise_pooled"] = token_concentration({k: torch.cat([t[k] for t in noise_terms])
                                                         for k in noise_terms[0]})
        per = [token_concentration(t) for t in noise_terms]
        out["tokens_noise_per_draw_median"] = {k: float(np.median([d[k] for d in per])) for k in per[0]}
        log({"event": "branch_tokens_noise", **out["tokens_noise_pooled"], "sec": time.time() - t0})
        del noise_terms
    c = np.array(out["joint"]["cos"])
    out["joint"].update(mean_cos=float(c.mean()), sd_cos=float(c.std(ddof=1)) if K > 1 else None,
                        pooled_cos=float(np.sum(out["joint"]["qAB"]) / np.sqrt(np.sum(out["joint"]["qA"]) *
                                                                                 np.sum(out["joint"]["qB"]))))
    if pair_cross_draws > 0:
        out["per_pair"] = []
        for i in allp:
            cs = []
            for j in range(min(pair_cross_draws, K)):
                q11, q22, q12 = bil([i], j)
                cs.append(float(q12 / np.sqrt(q11 * q22)))
            out["per_pair"].append(cs)
            if i % 16 == 0:
                log({"event": "branch_noise_cross_pair", "i": i, "cos": cs, "sec": time.time() - t0})
    torch.backends.cuda.matmul.allow_tf32 = tf32
    return out


def write(rec, path):
    with open(path, "w") as f:
        json.dump(rec, f, indent=1)

"""Metric-shaped LoRA A init for polon (`--lora_init_a_rule whitened`).

A zeroth step on a few held-out batches, with no weight left changed except A:
  1. B = 0: one backward gives G_B = G A0ᵀ. The output metric is p = diag(G_B G_Bᵀ)/r, P = p/max(p) + δ, and the
     step-1 direction dB = D_B / ||D_B||_F with D_B = P^-1/2 msign(P^-1/2 G_B), as polon takes it.
  2. B = B1 = -s1 dB with s1 = lr / (scaling ||dB A0||_F) (the merged Frobenius step from B = 0): a second backward
     gives G_A = B1ᵀ G, the input metric q = diag(G_Aᵀ G_A)/r, Q = q/max(q) + δ (polon's step-2 metric).
  3. A_s = msign(A0 Q^1/2) Q^-1/2: rows orthonormal in the Q metric (A_s Q A_sᵀ = I_r), A0 supplying the randomness.
  4. B = 0 again; a third backward with A = A_s gives the step-1 direction dB_s for A_s and s_s = lr / (scaling
     ||dB_s A_s||_F). Scaling A by c divides the step by c, so ||c A_s||_F = ||B_1(c A_s)||_F = s_s / c gives
     c² = s_s / ||A_s||_F; A ← k c A_s.
Only the diagonal of each metric is used (the rank-k part of polon's metric is the identity until its first refresh
unless --lowrank_refresh_warmup). The torch CPU/CUDA RNG states are restored, so the training data order is unchanged.
"""
import torch

from .utils import collect_lora_pairs_named


def _msign(X):
    U, _, Vh = torch.linalg.svd(X, full_matrices=False)
    return U @ Vh


def _metric(diag, delta):
    return diag / diag.max().clamp_min(torch.finfo(diag.dtype).tiny) + delta


def _backward(model, batches, n_tokens):
    total = float(sum(n_tokens))
    for batch, n in zip(batches, n_tokens):
        (model(**batch).loss * (n / total)).backward()


def _step1_direction(A, B_grad, delta):
    """polon's step-1 B direction from G_B (B = 0): unit-Frobenius D_B."""
    GB = B_grad.float()
    r = GB.shape[1]
    P = _metric((GB * GB).sum(1) / r, delta)
    Pis = P.rsqrt().unsqueeze(1)
    DB = Pis * _msign(Pis * GB)
    return DB / DB.norm()


@torch.no_grad()
def _set(params, values):
    for p, v in zip(params, values):
        p.copy_(v.to(p.dtype))


def whitened_a_init(model, batches, n_tokens, lr, delta, k=1.0, norm="balanced"):
    """Apply the metric-shaped A init in place. `batches` are device batches, `n_tokens` their token counts.
    Returns per-pair diagnostics [(name, c, iso_before, iso_after)] where iso is the isotropy (tr C)²/(r tr C²) of
    C = A Q Aᵀ in the estimated metric. norm="balanced" scales A_s by the balanced c of step 4; norm="peft" instead
    keeps each pair's PEFT Frobenius norm, ||A|| = k ||A0|| (same norm as the default init, metric-shaped)."""
    if norm not in ("balanced", "peft"):
        raise ValueError(f"whitened_a_init norm must be balanced or peft, got {norm!r}")
    triples = collect_lora_pairs_named(model)
    As = [A for A, _, _ in triples]
    Bs = [B for _, B, _ in triples]
    if any(B.detach().abs().max() > 0 for B in Bs):
        raise ValueError("whitened_a_init expects B = 0 (PEFT init)")
    scaling = {}
    for mod_name, mod in model.named_modules():
        if hasattr(mod, "lora_A") and isinstance(getattr(mod, "scaling", None), dict):
            for key, v in mod.scaling.items():
                scaling[f"{mod_name}[{key}]"] = float(v)
    gam = [scaling.get(name, 1.0) for _, _, name in triples]
    A0 = [A.detach().float().clone() for A in As]
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    was_training = model.training
    req = [p.requires_grad for p in As + Bs]
    try:
        model.eval()
        for p in As + Bs:
            p.requires_grad_(True)
            p.grad = None
        # 1. B = 0: step-1 direction and step size.
        _backward(model, batches, n_tokens)
        dB = [_step1_direction(A, B.grad, delta) for A, B in zip(A0, Bs)]
        B1 = [-(lr / (g * (d @ a).norm())) * d for d, a, g in zip(dB, A0, gam)]
        # 2. B = B1: the step-2 input metric.
        for p in As + Bs:
            p.grad = None
        _set(Bs, B1)
        _backward(model, batches, n_tokens)
        Q = [_metric((A.grad.float() ** 2).sum(0) / A.shape[0], delta) for A in As]
        # 3. metric-orthonormal A_s.
        A_s = [_msign(a * q.sqrt().unsqueeze(0)) * q.rsqrt().unsqueeze(0) for a, q in zip(A0, Q)]
        # 4. step-1 direction for A_s, balanced scale.
        for p in As + Bs:
            p.grad = None
        _set(Bs, [torch.zeros_like(b) for b in B1])
        _set(As, A_s)
        _backward(model, batches, n_tokens)
        out, new = [], []
        for (A, B, name), a_s, a0, q, g in zip(triples, A_s, A0, Q, gam):
            d = _step1_direction(a_s, B.grad, delta)
            s = lr / (g * (d @ a_s).norm())
            c = ((s / a_s.norm()).sqrt() if norm == "balanced" else a0.norm() / a_s.norm()).item()
            new.append(k * c * a_s)

            def iso(a):
                C = (a * q.unsqueeze(0)) @ a.T
                return ((C.trace() ** 2) / (C.shape[0] * (C * C).sum())).item()
            out.append((name, k * c, iso(a0), iso(a_s)))
        _set(As, new)
    finally:
        for p, rq in zip(As + Bs, req):
            p.grad = None
            p.requires_grad_(rq)
        model.train(was_training)
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    return out

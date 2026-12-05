"""Gradient energy and gradient-noise energy inside the LoRA support, at a fixed checkpoint.

The support of a pair (A, B) is T = {B X + Y A}, the tangent space of the rank-r manifold at W = BA.
Its orthogonal projector is P(X) = P_B X + X P_A - P_B X P_A, with P_B = B C_B^-1 B^T, P_A = A^T C_A^-1 A,
C_B = B^T B, C_A = A A^T. With PEFT scaling alpha/r = 1 the factor gradients are X_A = B^T X (= A.grad)
and X_B = X A^T (= B.grad), so the dense gradient X never has to be formed:

    ||P(X)||_F^2 = tr(X_A^T C_B^-1 X_A) + tr(X_B C_A^-1 X_B^T) - ||C_B^-1/2 X_A A^T C_A^-1/2||_F^2

Over n single-microbatch gradients G_b (no optimizer step), per pair:

    trSigma_supp = n/(n-1) (mean_b ||P(G_b)||^2 - ||P(Gbar)||^2)     per-microbatch noise energy in T
    Gsupp^2      = ||P(Gbar)||^2 - trSigma_supp / n                   bias-corrected mean-gradient energy in T
    rho_raw^2    = trSigma_supp / Gsupp^2                             at one microbatch (divide by k for k microbatches)

P is linear, so P(Gbar) is computed from the mean factor gradients.
"""
from __future__ import annotations

import json
import statistics

import torch


def _gram_inv_half(C, rel_floor=1e-10):
    """C^-1/2 of a PSD r x r Gram in float64, pseudo-inverse below rel_floor * lambda_max."""
    lam, V = torch.linalg.eigh(C.double())
    keep = lam > rel_floor * lam.max()
    inv_half = torch.zeros_like(lam)
    inv_half[keep] = lam[keep].rsqrt()
    return (V * inv_half) @ V.T


def support_sq_norm(XA, XB, A, B, CB_ih, CA_ih):
    """||P(X)||_F^2 from the factor gradients XA = B^T X (r, d_in) and XB = X A^T (d_out, r)."""
    XA, XB, A = XA.double(), XB.double(), A.double()
    t1 = (CB_ih @ XA).square().sum()
    t2 = (XB @ CA_ih).square().sum()
    t3 = (CB_ih @ XA @ A.T @ CA_ih).square().sum()
    return (t1 + t2 - t3).item()


def support_grad_probe(*, model, pairs, names, train_iter, train_loader, n_micro, device, log):
    Ainv, Binv = [], []
    with torch.no_grad():
        for A, B in pairs:
            Binv.append(_gram_inv_half(B.float().T @ B.float()))
            Ainv.append(_gram_inv_half(A.float() @ A.float().T))
    n = len(pairs)
    sum_A = [torch.zeros_like(A, dtype=torch.float64) for A, _ in pairs]
    sum_B = [torch.zeros_like(B, dtype=torch.float64) for _, B in pairs]
    sum_sq = [0.0] * n
    model.eval()   # dropout off; gradients still flow
    b = 0
    while b < n_micro:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        if "labels" in batch and (batch["labels"] != -100).sum() == 0:
            continue
        for A, B in pairs:
            A.grad = None
            B.grad = None
        model(**batch).loss.backward()
        with torch.no_grad():
            for i, (A, B) in enumerate(pairs):
                sum_A[i] += A.grad.double()
                sum_B[i] += B.grad.double()
                sum_sq[i] += support_sq_norm(A.grad, B.grad, A, B, Binv[i], Ainv[i])
        b += 1
        if b % 64 == 0:
            log({"event": "support_grad_progress", "microbatches": b})
    model.train()
    per = []
    with torch.no_grad():
        for i, (A, B) in enumerate(pairs):
            mean_sq = support_sq_norm(sum_A[i] / n_micro, sum_B[i] / n_micro, A, B, Binv[i], Ainv[i])
            tr_sigma = n_micro / (n_micro - 1) * (sum_sq[i] / n_micro - mean_sq)
            g2 = mean_sq - tr_sigma / n_micro
            per.append({"name": names[i], "tr_sigma_supp": tr_sigma, "gsupp_sq": g2, "mean_sq_raw": mean_sq,
                        "rho_raw_sq_micro": tr_sigma / g2 if g2 > 0 else float("inf"),
                        "resolved": g2 > 0 and tr_sigma / n_micro < g2})
    med = lambda k: statistics.median(p[k] for p in per)
    rec = {"event": "support_grad", "n_micro": n_micro, "lora_r": pairs[0][0].shape[0],
           "median_tr_sigma_supp": med("tr_sigma_supp"), "median_gsupp_sq": med("gsupp_sq"),
           "median_rho_raw_sq_micro": med("rho_raw_sq_micro"),
           "sum_tr_sigma_supp": sum(p["tr_sigma_supp"] for p in per),
           "sum_gsupp_sq": sum(p["gsupp_sq"] for p in per),
           "n_resolved": sum(p["resolved"] for p in per), "per_pair": per}
    log({k: v for k, v in rec.items() if k != "per_pair"})
    return rec


def write(rec, path):
    with open(path, "w") as f:
        json.dump(rec, f)

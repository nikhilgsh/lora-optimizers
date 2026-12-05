"""Non-quadratic toy for S̄* sharing: frozen 2-layer ReLU net, rank-r adapter on the first layer, cross-entropy, CPU
float64 (ported from scripts/toy/sstar_toy_nn.py; same flags -> same instance and trajectory as that script).

Base: logits = W2 relu((W1 + B A) x), x ~ N(0, Σ_x) power-law; labels sampled from a teacher of the same form with a
full-rank W1 perturbation. A (r×d) frozen random (kaiming-uniform scale), B zero-init; step dB = -ρ polar(G_B)
(exact SVD polar on the gradient's support), ρ = η / (σmax(A) + σmax(B)). Every 50 steps the held-out quadratic
coefficient along the step is probed exactly as train.py's loss_delta does: f(1), f(1/2) on a fixed held-out set give
a = 4 f(1/2) - f(1), b = 2 (f(1) - 2 f(1/2)); probes rows are (t, ||dB A||_F, a, b, b from (1/4, 1/2)).
Records held-out loss, S̄ (run-mean ||dB A||_F), b, EMA-of-B held-out loss, and step persistence (mean cosine of
consecutive merged steps, sampled every 10 steps, over the second half of the run so far).
Usage: python scripts/toy/toy.py nn_relu --ranks 8 --etas ... --out results/toy/nn_r8.json"""
import argparse
import json
import math
import os

import torch
import torch.nn.functional as F

from lora_playground.toy.linalg import polar_svd


def add_args(p):
    p.add_argument("--d", type=int, default=128); p.add_argument("--h", type=int, default=256); p.add_argument("--K", type=int, default=32)
    p.add_argument("--ranks", type=int, nargs="+", default=[8, 64]); p.add_argument("--T", type=int, default=4000)
    p.add_argument("--m", type=int, default=64); p.add_argument("--etas", type=float, nargs="+", default=[2 ** k * 1e-2 for k in range(-3, 6)])
    p.add_argument("--delta", type=float, default=1.0, help="teacher W1 perturbation scale (task size)")
    p.add_argument("--teacher_alpha", type=float, default=0.0, help="teacher perturbation singular values ∝ i^-alpha (0: Gaussian, full rank)")
    p.add_argument("--ema", type=float, default=0.99); p.add_argument("--out", default="results/toy/sstar_toy_nn.json")
    return p


def parse(argv=None):
    return add_args(argparse.ArgumentParser()).parse_args(argv)


def smax(M):
    # SPECTRAL_OVERRIDE: exact float64 sigma_max kept so the port reproduces the original trajectory (toy-sized, CPU)
    return torch.linalg.matrix_norm(M, 2).item()


def instance(a):
    """Σ_x^{1/2} factor, base W1, readout W2, teacher W1t from the global RNG at seed 0 (draw order fixed; float64 default
    dtype must already be set; lam is float32 and promotes, as in the original)."""
    torch.manual_seed(0); d, h, K = a.d, a.h, a.K
    lam = torch.arange(1, d + 1, dtype=torch.float32) ** -1.0; lam = lam / lam.mean()
    Sx = torch.linalg.qr(torch.randn(d, d))[0] * lam.sqrt()
    W1 = torch.randn(h, d) / math.sqrt(d); W2 = torch.randn(K, h) * math.sqrt(2.0 / h) * 2
    if a.teacher_alpha > 0:
        sv = torch.arange(1, min(h, d) + 1, dtype=torch.float64) ** -a.teacher_alpha
        P = torch.linalg.qr(torch.randn(h, min(h, d)))[0] @ torch.diag(sv) @ torch.linalg.qr(torch.randn(d, min(h, d)))[0].T
        W1t = W1 + a.delta * P / P.norm() * math.sqrt(h)                                    # same ||.||_F as the Gaussian case
    else:
        W1t = W1 + a.delta * torch.randn(h, d) / math.sqrt(d)
    return Sx, W1, W2, W1t


def run(r, etas, A, sA, W1, f, fb, sample, hl, ck, a):
    """All rates of one rank on the fixed data stream (generator seed 7), batched over the rate axis; returns one
    (rec, probes) per rate. Every rate sees the same stream, so drawing it once per step and stepping the L copies of B
    together is the same computation as one run per rate (float64; batched products agree to rounding). fb is the
    batched forward of f."""
    L = len(etas); eta = torch.tensor(etas)
    g = torch.Generator().manual_seed(7); B = torch.zeros(L, a.h, r); Be = B.clone(); Ssum = torch.zeros(L)
    rec, probes, pers = [{} for _ in etas], [[] for _ in etas], [[] for _ in etas]; Uprev = None
    for t in range(1, a.T + 1):
        x, y = sample(a.m, g); Bv = B.clone().requires_grad_(True)
        z = fb(W1 + Bv @ A, x)                                                              # L x m x K
        sum(F.cross_entropy(z[i], y) for i in range(L)).backward()                          # per-rate mean CE gradients
        # SPECTRAL_OVERRIDE: exact float64 sigma_max kept so the port reproduces the original trajectory (toy-sized, CPU)
        rho = eta / (sA + torch.linalg.matrix_norm(B, 2))
        dB = -rho.view(L, 1, 1) * polar_svd(Bv.grad)                                        # polar on the gradient's support only
        Ustep = dB @ A; Un = torch.linalg.matrix_norm(Ustep); Ssum += Un
        if Uprev is not None and t % 10 == 0:
            c = (Ustep * Uprev).sum((1, 2)) / (Un * torch.linalg.matrix_norm(Uprev))
            for i in range(L):
                pers[i].append((t, c[i].item()))
        Uprev = Ustep
        if t % 50 == 0:
            for i in range(L):
                f0, f1, fh, fq = (hl(W1 + (B[i] + c * dB[i]) @ A) for c in (0.0, 1.0, 0.5, 0.25))
                # b from (1/2, 1) and, as a step-length check, from (1/4, 1/2) rescaled to the full step (equal if quadratic)
                probes[i].append((t, (dB[i] @ A).norm().item(), 4 * (fh - f0) - (f1 - f0), 2 * ((f1 - f0) - 2 * (fh - f0)),
                                  8 * ((fh - f0) - 2 * (fq - f0))))
        B = B + dB; Be = a.ema * Be + (1 - a.ema) * B
        if t in ck:
            for i in range(L):
                late = [c for s_, c in pers[i] if s_ > t / 2]
                rec[i][t] = {"L": hl(W1 + B[i] @ A), "L_ema": hl(W1 + (Be[i] / (1 - a.ema ** t)) @ A), "Sbar": Ssum[i].item() / t,
                             "BA": (B[i] @ A).norm().item(), "persist": sum(late) / max(1, len(late)), "grad_srank": None}
    return list(zip(rec, probes))


def main(argv=None):
    a = parse(argv)
    old_dtype = torch.get_default_dtype(); torch.set_default_dtype(torch.float64)
    try:
        d = a.d
        Sx, W1, W2, W1t = instance(a)
        f = lambda W, x: F.relu(x @ W.T) @ W2.T
        fb = lambda W, x: F.relu(x @ W.transpose(-1, -2)) @ W2.T                               # f for a batch of W

        def sample(n, g):
            x = torch.randn(n, d, generator=g) @ Sx.T
            y = torch.multinomial(F.softmax(f(W1t, x), -1), 1, generator=g).squeeze(1); return x, y
        xh, yh = sample(4096, torch.Generator().manual_seed(123))
        hl = lambda W: F.cross_entropy(f(W, xh), yh).item()
        ck = {250, 500, 1000, 2000, a.T}
        out = {"args": vars(a), "runs": [], "L_base": hl(W1), "L_teacher": hl(W1t)}
        for r in a.ranks:
            A = (torch.rand(r, d, generator=torch.Generator().manual_seed(1000 + r)) * 2 - 1) / math.sqrt(d); sA = smax(A)
            for eta, (rec, probes) in zip(a.etas, run(r, a.etas, A, sA, W1, f, fb, sample, hl, ck, a)):
                out["runs"].append({"r": r, "eta": eta, "rec": rec, "probes": probes, "floor": None})
                print(f"r={r} eta={eta:.4g} " + " ".join(f"T{t}:L={v['L']:.4f}/{v['L_ema']:.4f} S={v['Sbar']:.4f}" for t, v in rec.items()), flush=True)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
    finally:
        torch.set_default_dtype(old_dtype)


if __name__ == "__main__":
    main()

"""Non-quadratic toy for S̄* sharing: frozen 2-layer ReLU net, rank-r adapter on the first layer, cross-entropy.

Base: logits = W2 relu((W1 + B A) x), x ~ N(0, Σ_x) power-law; labels sampled from a teacher of the same form with a
full-rank W1 perturbation. A (r×d) frozen random (kaiming-uniform scale), B zero-init; step dB = -ρ polar(G_B),
ρ = η / (σmax(A) + σmax(B)). Every 50 steps the held-out quadratic coefficient along the step is probed exactly as
train.py's loss_delta does: f(1), f(1/2) on a fixed held-out set give a = 4 f(1/2) - f(1), b = 2 (f(1) - 2 f(1/2)).
Records held-out loss, S̄ (run-mean ||dB A||_F), b, and EMA-of-B held-out loss.
Usage: python scripts/toy/sstar_toy_nn.py --ranks 8 --etas ... --out results/toy/nn_r8.json"""
import argparse, json, math, os
import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--d", type=int, default=128); p.add_argument("--h", type=int, default=256); p.add_argument("--K", type=int, default=32)
p.add_argument("--ranks", type=int, nargs="+", default=[8, 64]); p.add_argument("--T", type=int, default=4000)
p.add_argument("--m", type=int, default=64); p.add_argument("--etas", type=float, nargs="+", default=[2 ** k * 1e-2 for k in range(-3, 6)])
p.add_argument("--delta", type=float, default=1.0, help="teacher W1 perturbation scale (task size)")
p.add_argument("--teacher_alpha", type=float, default=0.0, help="teacher perturbation singular values ∝ i^-alpha (0: Gaussian, full rank)")
p.add_argument("--ema", type=float, default=0.99); p.add_argument("--out", default="results/toy/sstar_toy_nn.json")
a = p.parse_args(); torch.set_default_dtype(torch.float64); torch.manual_seed(0); d, h, K = a.d, a.h, a.K
lam = torch.arange(1, d + 1, dtype=torch.float32) ** -1.0; lam = lam / lam.mean()
Sx = torch.linalg.qr(torch.randn(d, d))[0] * lam.sqrt()
W1 = torch.randn(h, d) / math.sqrt(d); W2 = torch.randn(K, h) * math.sqrt(2.0 / h) * 2
if a.teacher_alpha > 0:
    _sv = torch.arange(1, min(h, d) + 1, dtype=torch.float64) ** -a.teacher_alpha
    _P = torch.linalg.qr(torch.randn(h, min(h, d)))[0] @ torch.diag(_sv) @ torch.linalg.qr(torch.randn(d, min(h, d)))[0].T
    W1t = W1 + a.delta * _P / _P.norm() * math.sqrt(h)                                      # same ||.||_F as the Gaussian case
else:
    W1t = W1 + a.delta * torch.randn(h, d) / math.sqrt(d)
f = lambda W, x: F.relu(x @ W.T) @ W2.T
def sample(n, g):
    x = torch.randn(n, d, generator=g) @ Sx.T
    y = torch.multinomial(F.softmax(f(W1t, x), -1), 1, generator=g).squeeze(1); return x, y
xh, yh = sample(4096, torch.Generator().manual_seed(123))
hl = lambda W: F.cross_entropy(f(W, xh), yh).item()
CK = {250, 500, 1000, 2000, a.T}
out = {"args": vars(a), "runs": [], "L_base": hl(W1), "L_teacher": hl(W1t)}
for r in a.ranks:
    A = (torch.rand(r, d, generator=torch.Generator().manual_seed(1000 + r)) * 2 - 1) / math.sqrt(d); sA = torch.linalg.matrix_norm(A, 2).item()
    for eta in a.etas:
        g = torch.Generator().manual_seed(7); B = torch.zeros(h, r); Be = B.clone(); Ssum = 0.0; rec = {}; probes = []; Uprev = None; pers = []
        for t in range(1, a.T + 1):
            x, y = sample(a.m, g); Bv = B.clone().requires_grad_(True)
            F.cross_entropy(f(W1 + Bv @ A, x), y).backward()
            U, sv, Vh = torch.linalg.svd(Bv.grad, full_matrices=False)
            keep = sv > 1e-6 * sv[0]; U, Vh = U[:, keep], Vh[keep]                                      # polar on the gradient's support only
            dB = -(eta / (sA + torch.linalg.matrix_norm(B, 2).item())) * (U @ Vh)
            Ustep = dB @ A; Ssum += Ustep.norm().item()
            if Uprev is not None and t % 10 == 0:
                pers.append((t, (Ustep * Uprev).sum().item() / (Ustep.norm() * Uprev.norm()).item()))
            Uprev = Ustep
            if t % 50 == 0:
                f0, f1, fh, fq = (hl(W1 + (B + c * dB) @ A) for c in (0.0, 1.0, 0.5, 0.25))
                # b from (1/2, 1) and, as a step-length check, from (1/4, 1/2) rescaled to the full step (equal if quadratic)
                probes.append((t, (dB @ A).norm().item(), 4 * (fh - f0) - (f1 - f0), 2 * ((f1 - f0) - 2 * (fh - f0)), 8 * ((fh - f0) - 2 * (fq - f0))))
            B = B + dB; Be = a.ema * Be + (1 - a.ema) * B
            if t in CK:
                rec[t] = {"L": hl(W1 + B @ A), "L_ema": hl(W1 + (Be / (1 - a.ema ** t)) @ A), "Sbar": Ssum / t, "BA": (B @ A).norm().item(), "persist": sum(c for s_, c in pers if s_ > t / 2) / max(1, sum(1 for s_, c in pers if s_ > t / 2)),
                          "grad_srank": None}
        out["runs"].append({"r": r, "eta": eta, "rec": rec, "probes": probes, "floor": None})
        print(f"r={r} eta={eta:.4g} " + " ".join(f"T{t}:L={v['L']:.4f}/{v['L_ema']:.4f} S={v['Sbar']:.4f}" for t, v in rec.items()), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)

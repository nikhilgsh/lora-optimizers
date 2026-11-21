"""Depth-D residual toy (ported from scripts/toy/deep_sstar_toy.py; same flags, seed -> same instance, trajectory and JSON) for S̄* sharing across LoRA rank, with a LoRA pair on every layer (the real model has 112 pairs).

Student/teacher: h_0 = x ~ N(0, Σx) (spectrum i^-xalpha, mean 1); h_{l+1} = h_l + act(W_l h_l)/sqrt(D); logits z = V h_D.
Teacher W_l = W0_l + D*_l (D*_l power-law singular values i^-alpha, ||D*_l||_F = dnorm); student W_l = W0_l + B_l A_l.
Loss: CE on labels sampled from the teacher softmax (or MSE with --loss mse). Optimizer: PoLoRA polar step per pair with
heavy-ball momentum, rho = eta/(smax A + smax B), every learning rate of the ladder trained in one batched pass.
Logged per lr: final eval loss, S̄ = run mean of the median over layers of ||B dA + dB A||_F, and the one-step probe
a = 4f(1/2) - f(1), b = 2(f(1) - 2f(1/2)) of the whole step (all layers) on the eval set, averaged over the second half.
Usage: python scripts/toy/toy.py deep --depth 4 --ranks 16 --out results/toy/deep/x_r16.json"""
import argparse
import json
import math
import time

import torch

from lora_playground.toy._nonlinear import factor_path_probe, lr_ladder, sample_loss, set_mean, summarize_rank
from lora_playground.toy.linalg import merged_step_norm, polar, smax

ACT = {"tanh": torch.tanh, "gelu": torch.nn.functional.gelu, "id": lambda x: x}


def build(a, dev):
    g = torch.Generator(device=dev).manual_seed(a.seed)
    rn = lambda *s: torch.randn(*s, generator=g, device=dev)
    d = a.d
    lam = torch.arange(1, d + 1, device=dev, dtype=torch.float32) ** (-a.xalpha); lam = lam / lam.mean()
    Qx, _ = torch.linalg.qr(rn(d, d)); Lx = Qx * lam.sqrt()
    s = torch.arange(1, d + 1, device=dev, dtype=torch.float32) ** (-a.alpha); s = a.dnorm * s / s.norm()
    W0, Dst = [], []
    for _ in range(a.depth):
        W0.append(a.w0 * rn(d, d) / math.sqrt(d))
        Q1, _ = torch.linalg.qr(rn(d, d)); Q2, _ = torch.linalg.qr(rn(d, d)); Dst.append((Q1 * s) @ Q2.T)
    V = a.vscale * rn(a.K, d) / math.sqrt(d)
    Xe = Lx @ rn(d, a.n_eval)
    return dict(g=g, Lx=Lx, W0=torch.stack(W0), Dst=torch.stack(Dst), V=V, Xe=Xe)


def forward(X, W0, A, B, M, a):
    """X: d x n (shared) ; A: D x L x r x d ; B: D x L x d x r -> logits L x K x n."""
    act = ACT[a.act]; h = X.expand(A.shape[1], *X.shape)
    for l in range(a.depth):
        # --w0 0 (the default): W0 is exactly zero and W0 @ h adds exact zeros, so the batched d x d product is skipped
        u = B[l] @ (A[l] @ h) if a.w0 == 0 else W0[l] @ h + B[l] @ (A[l] @ h)
        h = h + act(u) / math.sqrt(a.depth)
    return M["V"] @ h


def teacher(X, M, a):
    act = ACT[a.act]; h = X
    for l in range(a.depth):
        h = h + act((M["W0"][l] + M["Dst"][l]) @ h) / math.sqrt(a.depth)
    return M["V"] @ h


def loss(z, zt, a, lab=None):
    """CE (sampled labels lab, or KL(teacher || student) against teacher logits zt) or MSE, mean over samples."""
    return sample_loss(z, zt, a.loss, 1.0, lab)


@torch.no_grad()
def eval_loss(A, B, M, a, chunk=1024):
    return set_mean(lambda X, sl: loss(forward(X, M["W0"], A, B, M, a), M["Zt"][:, sl], a), M["Xe"], chunk)


def xprobe(A, B, dA, dB, M, a, n=2048):
    """Cross-layer coupling of one step: apply layer m's step alone, measure the change of the eval-loss gradient
    (w.r.t. all factors) on the OTHER layers vs on layer m itself. Returns per-lr means over m of
    cross = ||dgrad_other|| / ||grad_other||, self = ||dgrad_m|| / ||grad_m||."""
    X, Zt = M["Xe"][:, :n], M["Zt"][:, :n]
    def grads(A_, B_):
        Ar, Br = A_.clone().requires_grad_(True), B_.clone().requires_grad_(True)
        loss(forward(X, M["W0"], Ar, Br, M, a), Zt, a).sum().backward()
        return Ar.grad, Br.grad
    nrm = lambda gA, gB, idx: (gA[idx].square().flatten(2).sum(-1) + gB[idx].square().flatten(2).sum(-1)).sum(0).sqrt()
    gA0, gB0 = grads(A, B); D = a.n_lora; cross, self_ = 0, 0
    for m in range(D):
        mk = torch.zeros(A.shape[0], 1, 1, 1, device=A.device); mk[m] = 1
        gA, gB = grads(A + dA * mk, B + dB * mk); oth = [l for l in range(D) if l != m]
        cross = cross + nrm(gA - gA0, gB - gB0, oth) / nrm(gA0, gB0, oth).clamp_min(1e-30)
        self_ = self_ + nrm(gA - gA0, gB - gB0, [m]) / nrm(gA0, gB0, [m]).clamp_min(1e-30)
    return (cross / D).tolist(), (self_ / D).tolist()


def forward_merged(X, Wm, M, a):
    """X: d x n ; Wm: D x L x d x d merged weights W0 + BA (float64) -> logits L x K x n."""
    act = ACT[a.act]; h = X.double().expand(Wm.shape[1], *X.shape)
    for l in range(a.depth):
        h = h + act(Wm[l] @ h) / math.sqrt(a.depth)
    return M["V"].double() @ h


@torch.no_grad()
def floor_geometry(BA_T, BA_D, M, a, chunk=1024):
    """Drain displacement D = BA_T - BA_drained over all layers; F = L(T) - L(drained) = F_first + F_quad exactly along D;
    curvature along D-hat at the drained state; |D|^2 per layer; input variance along D (per layer, mean)."""
    W0 = M["W0"].double().unsqueeze(1)
    Lm = lambda Wd: set_mean(lambda X, sl: loss(forward_merged(X, W0 + Wd, M, a), M["Zt"][:, sl].double(), a), M["Xe"], chunk)
    D = BA_T - BA_D; n = D.square().sum((0, 2, 3)).sqrt(); Dh = D / n.view(1, -1, 1, 1).clamp_min(1e-30)
    L0, LT, Lmn = Lm(BA_D), Lm(BA_T), Lm(BA_D - D)
    h = 0.5; st = (h * n).view(1, -1, 1, 1)
    kD = (Lm(BA_D + st * Dh) - 2 * L0 + Lm(BA_D - st * Dh)) / (h * n).clamp_min(1e-30) ** 2
    kdiag = torch.zeros_like(kD)                                               # within-layer part: perturb one layer at a time
    for l in range(D.shape[0]):
        mk = torch.zeros(D.shape[0], 1, 1, 1, device=D.device, dtype=D.dtype); mk[l] = 1
        kdiag = kdiag + (Lm(BA_D + st * Dh * mk) - 2 * L0 + Lm(BA_D - st * Dh * mk)) / (h * n).clamp_min(1e-30) ** 2
    Lx = M["Lx"].double()
    e_in = ((Dh @ Lx).square().sum((2, 3)) / Dh.square().sum((2, 3)).clamp_min(1e-30)).mean(0)
    return {"D_norm": n.tolist(), "D_layer_sq": D.square().sum((2, 3)).T.tolist(), "kD": kD.tolist(), "kD_diag": kdiag.tolist(), "kD_cross": (kD - kdiag).tolist(), "e_in_D": e_in.tolist(),
            "F_first": ((LT - Lmn) / 2).tolist(), "F_quad": ((LT + Lmn - 2 * L0) / 2).tolist()}


def run(rank, lrs, a, dev, lmult=None, lnoise=None, geometry=True, return_state=False, drain_lmult=None):
    """lmult (D x L, optional): per-layer, per-rate multiplier on the polar step (layer l of rate i steps lmult[l, i] times
    the shared size); lnoise (D x L, optional): std of extra weight-space gradient noise xi ~ N(0, s^2 I_dxd) added to layer
    l's factor gradients as B^T xi, xi A^T, drawn from its own generator so the data stream is unchanged. Both default to
    off, which leaves the trajectory bitwise unchanged. geometry=False skips floor_geometry after a drain;
    return_state=True adds BA at T and after the drain (float64) to the record. drain_lmult (D x L, optional): extra
    per-layer multiplier applied during the drain steps only (0 freezes a layer for the drain; default: all drain)."""
    M = build(a, dev); g = M["g"]; d, D, L = a.d, a.depth, len(lrs)
    gn = torch.Generator(device=dev).manual_seed(a.seed + 7919) if lnoise is not None else None
    S_layer = torch.zeros(D, L, device=dev, dtype=torch.float64)
    M["Zt"] = teacher(M["Xe"], M, a)
    A = (torch.randn(D, 1, rank, d, generator=g, device=dev) / math.sqrt(d)).expand(D, L, rank, d).clone()
    B = torch.zeros(D, L, d, rank, device=dev)
    eta = torch.tensor(lrs, device=dev, dtype=torch.float32).view(1, L, 1, 1)
    T, h0 = a.steps, a.steps // 2
    S_sum = torch.zeros(L, device=dev, dtype=torch.float64)
    acc = {k: torch.zeros(L, device=dev, dtype=torch.float64) for k in ("a", "b", "n")}
    L0 = eval_loss(A, B, M, a); mA = mB = None; evals = {}; xp = {}; t0 = time.perf_counter()
    flat = lambda Z: Z.reshape(D * L, *Z.shape[2:])
    fin_T = None
    for t in range(1, T + a.drain_steps + 1):
        if t == T + 1:                                                         # drain at eta*drain_factor
            fin_T = eval_loss(A, B, M, a); eta = eta * a.drain_factor; BA_T = (B @ A).double()
        if t in (10, 50) or t % max(T // 10, 1) == 0:
            el = time.perf_counter() - t0
            print(f"  [r{rank} D{D}] step {t}/{T}  {el:.0f}s elapsed  eta {el / t * (T - t):.0f}s", flush=True)
        X = M["Lx"] @ torch.randn(d, a.batch, generator=g, device=dev)
        with torch.no_grad():
            zt = teacher(X, M, a)
            lab = (torch.multinomial(torch.softmax(zt, 0).T, 1, generator=g).T if a.loss == "ce"
                   else zt + a.noise_std * torch.randn(zt.shape, generator=g, device=dev))
        Ar, Br = A.clone().requires_grad_(True), B.clone().requires_grad_(True)
        loss(forward(X, M["W0"], Ar, Br, M, a), None, a, lab).sum().backward()
        GA, GB = Ar.grad, Br.grad
        if lnoise is not None:
            for l in range(D):
                if bool((lnoise[l] > 0).any()):
                    xi = lnoise[l].view(L, 1, 1) * torch.randn(L, d, d, generator=gn, device=dev)
                    GA[l] = GA[l] + B[l].transpose(1, 2) @ xi; GB[l] = GB[l] + xi @ A[l].transpose(1, 2)
        mB = GB.clone() if t == 1 else a.beta1 * mB + (1 - a.beta1) * GB
        if t > 1:
            mA = GA.clone() if t == 2 else a.beta1 * mA + (1 - a.beta1) * GA
        rho = eta / (smax(flat(A)) + smax(flat(B)) + 1e-30).view(D, L, 1, 1)
        WB = polar(flat(mB)); dB = -rho * (WB / (smax(WB).view(-1, 1, 1) + 1e-30)).view_as(B)
        if t > 1:
            WA = polar(flat(mA)); dA = -rho * (WA / (smax(WA).view(-1, 1, 1) + 1e-30)).view_as(A)
        else:
            dA = torch.zeros_like(A)
        if lmult is not None:
            dA = dA * lmult.view(D, L, 1, 1); dB = dB * lmult.view(D, L, 1, 1)
        if drain_lmult is not None and t > T:
            dA = dA * drain_lmult.view(D, L, 1, 1); dB = dB * drain_lmult.view(D, L, 1, 1)
        if a.n_lora < D:                                                       # only the first n_lora layers are trained
            dA[a.n_lora:] = 0; dB[a.n_lora:] = 0
        if a.round_robin:                                                     # one layer's pair updated per step:
            keep = (t - 1) % a.n_lora                                          # no same-step cross-layer interference
            m = torch.zeros(D, 1, 1, 1, device=dev); m[keep] = 1; dA = dA * m; dB = dB * m
            S_sum += merged_step_norm(A[keep], B[keep], dA[keep], dB[keep]).double()
        else:
            S = merged_step_norm(A, B, dA, dB)[:a.n_lora]   # trained layers x L
            S_sum += S.median(0).values.double() * (t <= T)
            if lmult is not None:
                S_layer += S.double() * (t <= T)
        if t in a.xprobe_steps and a.n_lora > 1:
            xp[t] = dict(zip(("cross", "self"), xprobe(A, B, dA, dB, M, a)), S=S.median(0).values.tolist() if not a.round_robin else None)
        if h0 < t <= T and (t - h0) % a.probe_every == 0:
            _, pa, pb, _ = factor_path_probe(lambda A_, B_: eval_loss(A_, B_, M, a), A, B, dA, dB)
            acc["a"] += pa; acc["b"] += pb; acc["n"] += 1
        A, B = A + dA, B + dB
        if t in a.evals:
            evals[t] = {"loss": eval_loss(A, B, M, a).tolist(), "Sbar": (S_sum / t).tolist()}
        bad = ~(torch.isfinite(A).flatten(2).all(-1).all(0) & torch.isfinite(B).flatten(2).all(-1).all(0))
        if bad.any():
            A[:, bad] = 0; B[:, bad] = 0; eta[:, bad] = 0
    fin = eval_loss(A, B, M, a); fin[eta.view(-1) == 0] = float("nan"); drained = fl = None
    if fin_T is not None:
        drained = fin.tolist(); fl = floor_geometry(BA_T, (B @ A).double(), M, a) if geometry else None; fin = fin_T; fin[eta.view(-1) == 0] = float("nan")
    m = {k: (acc[k] / acc["n"]).cpu().numpy() for k in ("a", "b")}
    return {"loss": fin.tolist(), "L0": float(L0[0]), "Sbar": (S_sum / T).tolist(), "a": m["a"].tolist(), "b": m["b"].tolist(),
            "tstar_probe": (-m["a"] / (2 * m["b"])).tolist(), "evals": evals, "xprobe": xp, "drained": drained, "fluct": fl,
            **({"Sbar_layer": (S_layer / T).tolist()} if lmult is not None else {}),
            **({"state": {"M": M, "BA_T": BA_T if fin_T is not None else (B @ A).double(), "BA_D": (B @ A).double() if fin_T is not None else None}}
               if return_state else {})}


def add_args(p):
    """CLI flags (identical to the former scripts/toy/deep_sstar_toy.py)."""
    p.add_argument("--depth", type=int, default=1); p.add_argument("--act", default="tanh", choices=list(ACT))
    p.add_argument("--loss", default="ce", choices=["ce", "mse"]); p.add_argument("--d", type=int, default=512)
    p.add_argument("--K", type=int, default=512); p.add_argument("--ranks", default="16,256")
    p.add_argument("--lr_min", type=float, default=1e-3); p.add_argument("--lr_max", type=float, default=1.0)
    p.add_argument("--n_lr", type=int, default=19); p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=1024); p.add_argument("--w0", type=float, default=0.0)
    p.add_argument("--vscale", type=float, default=8.0); p.add_argument("--dnorm", type=float, default=32.0)
    p.add_argument("--alpha", type=float, default=1.2); p.add_argument("--xalpha", type=float, default=1.0)
    p.add_argument("--noise_std", type=float, default=1.0); p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--n_eval", type=int, default=4096); p.add_argument("--probe_every", type=int, default=5)
    p.add_argument("--evals", default="250,500,1000"); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--n_lora", type=int, default=None, help="train LoRA on the first n_lora layers only (default: all)")
    p.add_argument("--round_robin", action="store_true", help="update one trained layer per step, cycling")
    p.add_argument("--xprobe_steps", default="", help="steps at which to measure cross-layer gradient coupling")
    p.add_argument("--drain_steps", type=int, default=0); p.add_argument("--drain_factor", type=float, default=0.1)
    p.add_argument("--out", default=None)
    return p


def parse(argv=None):
    a = add_args(argparse.ArgumentParser()).parse_args(argv)
    a.evals = [int(x) for x in a.evals.split(",") if x]; a.n_lora = a.n_lora or a.depth; a.xprobe_steps = [int(x) for x in a.xprobe_steps.split(",") if x]
    return a


def main(argv=None):
    a = parse(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    lrs = lr_ladder(a)
    res = {}
    for r in [int(x) for x in a.ranks.split(",")]:
        v = run(r, lrs, a, "cuda"); res[r] = v
        i = summarize_rank(v, lrs)
        print(f"r{r}: S*={v['S_star']:.4g} eta*={v['eta_star']:.3g} Lmin={v['Lmin']:.5g} L0={v['L0']:.5g} "
              f"t*probe@best={v['tstar_probe'][i]:.3f}{' EDGE' if v['edge'] else ''}", flush=True)
    if a.out:
        json.dump({"args": vars(a), "lrs": lrs, "res": {str(r): v for r, v in res.items()}}, open(a.out, "w"))

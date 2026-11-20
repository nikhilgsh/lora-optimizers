"""LoRA teacher-student toy with a softmax / cross-entropy output and per-example heterogeneity, driven by the REAL
optimizers (lora_playground.train.build_optimizer_from_args with the production argv of scripts/toy/lora_teacher.py).

Model (two LoRA modules in series, frozen bases):
  h = (W1 + ΔW1) x,  logits = (W2 + ΔW2) h + b,   x ~ N(0, Σ_x), Σ_x = V diag(i^-a) Vᵀ (d_in), h ∈ R^{d_h}, V classes.
  ΔWk = (α/r) B_k A_k (PEFT orientation, A Kaiming-uniform, B = 0); b = Zipfian log-prior bias (frozen, shared with
  the teacher), b_c = -zipf·ln c.
Teacher: z*(x) = ((W2 + Δ2*)(W1 + Δ1*) x) / τ(x) + b with rank-k* deltas Δk* = P_k Q_k (Q_1 energy shaped along Σ_x's
  eigenbasis by the source exponent β) and a PER-EXAMPLE temperature τ(x) = exp(u), u ~ U[-ln τ_max, ln τ_max] drawn
  from an independent seed per example and not visible to the student (heterogeneous difficulty, so the
  per-example Gauss-Newton diag(p) - ppᵀ varies and the gradient noise is not curvature-aligned). Labels y ~ p*(·|x).
Loss: mean CE over the minibatch. Eval: KL(p* || p) averaged over a fixed held-out set of n_eval examples (excess CE
  over the teacher entropy), plus held-out CE.

    python scripts/toy/lora_teacher_ce.py --out results/lora_teacher_ce/runs.jsonl --opts dimuon --Bs 16 --lrs 1e-2
"""
import argparse
import json
import math
import time

import torch
import torch.nn as nn

from lora_playground.train import build_optimizer_from_args, build_scheduler, make_parser

import lora_teacher as lt


MID_SEED = 1_000_003      # Net: middle LoRA modules (n_layers > 2) draw their init from generator seed + MID_SEED


class Net(nn.Module):
    """n_layers LoRA modules in series, m1 (d_in -> d_h), m2 .. m{L-1} (d_h -> d_h), mL (d_h -> V). m1 and mL draw
    their init from generator `seed` in that order (L = 2: today's Net bit for bit); the middle modules from
    seed + MID_SEED, so adding layers never changes m1's or mL's init."""

    def __init__(self, d_in, d_h, V, r, seed, n_layers=2):
        super().__init__()
        assert n_layers >= 2
        g = torch.Generator().manual_seed(seed)
        L = n_layers
        self.n_layers = L
        self.m1 = lt.LoRALin(d_in, d_h, r, r, g)
        setattr(self, f"m{L}", lt.LoRALin(d_h, V, r, r, g))
        if L > 2:
            g2 = torch.Generator().manual_seed(seed + MID_SEED)
            for k in range(2, L):
                setattr(self, f"m{k}", lt.LoRALin(d_h, d_h, r, r, g2))

    def mods(self):
        """LoRA modules in forward order."""
        return [getattr(self, f"m{k}") for k in range(1, self.n_layers + 1)]

    def logits(self, x, pb):
        if self.n_layers == 2:
            h = x @ (pb["W1"] + self.m1.dW()).T
            return h @ (pb["W2"] + self.m2.dW()).T + pb["b"][None, :]
        h = x
        for W, m in zip(pb["Ws"], self.mods()):
            h = h @ (W + m.dW()).T
        return h + pb["b"][None, :]


def make_problem(a_, dev):
    g = torch.Generator().manual_seed(20_000 + a_.problem_seed)
    d_in, d_h, V = a_.d_in, a_.d_h, a_.V
    Vx, _ = torch.linalg.qr(torch.randn(d_in, d_in, generator=g))
    lam = torch.arange(1, d_in + 1, dtype=torch.float32) ** (-a_.a)
    lam = lam / lam.mean()
    W1 = torch.randn(d_h, d_in, generator=g) / math.sqrt(d_in)
    W2 = torch.randn(V, d_h, generator=g) * (a_.base_scale / math.sqrt(d_h))
    shape = torch.arange(1, d_in + 1, dtype=torch.float32) ** ((1 - a_.beta) / 2)
    D1 = (torch.randn(d_h, a_.kstar, generator=g) / math.sqrt(a_.kstar)) @ \
        ((torch.randn(a_.kstar, d_in, generator=g) * shape[None, :]) @ Vx.T) / math.sqrt(d_in)
    D2 = (torch.randn(V, a_.kstar, generator=g) / math.sqrt(a_.kstar)) @ \
        (torch.randn(a_.kstar, d_h, generator=g) / math.sqrt(d_h))
    b = -a_.zipf * torch.log(torch.arange(1, V + 1, dtype=torch.float32))
    align = float(getattr(a_, "teacher_input_align", 0.0))
    if align != 0.0:                      # default 0: this branch is skipped and the problem is bit for bit unchanged
        D1 = align_teacher_input(D1, Vx, lam, a_.kstar, align)
    L = int(getattr(a_, "n_layers", 2))
    mids = []                             # (W_k, D_k) of the middle layers k = 2 .. L-1; own generator (L = 2: none)
    if L > 2:
        gm = torch.Generator().manual_seed(40_000 + a_.problem_seed)
        for _ in range(L - 2):            # orthogonal base keeps the composed base map's law; teacher delta as D2's
            Q, _ = torch.linalg.qr(torch.randn(d_h, d_h, generator=gm))
            Dm = (torch.randn(d_h, a_.kstar, generator=gm) / math.sqrt(a_.kstar)) @ \
                (torch.randn(a_.kstar, d_h, generator=gm) / math.sqrt(d_h))
            mids.append((Q, Dm))
    flat = getattr(a_, "teacher_flat_frac", None)
    if flat is not None:                  # default None: skipped, problem bit for bit unchanged
        assert align == 0.0, "teacher_flat_frac builds its own top-aligned part; use teacher_input_align 0"
        D1 = two_part_teacher(D1, Vx, lam, a_, float(flat))
    oexp = float(getattr(a_, "teacher_out_exp", 0.0))
    if oexp != 0.0:                       # default 0: skipped, problem bit for bit unchanged
        after = W2                        # base map from layer 1's output to the logits
        for Q, _ in reversed(mids):
            after = after @ Q
        D1, D2 = shape_teacher_output(D1, D2, Vx, lam, W1, after, b, oexp)
    pb = dict(Vx=Vx, sq=lam.sqrt(), W1=W1, W2=W2, b=b,
              T1=W1 + a_.delta_scale * D1, T2=W2 + a_.delta_scale * D2)
    pb = {k: v.to(dev) for k, v in pb.items()}
    if L > 2:
        pb["Ws"] = [pb["W1"]] + [Q.to(dev) for Q, _ in mids] + [pb["W2"]]
        pb["Ts"] = [pb["T1"]] + [(Q + a_.delta_scale * Dm).to(dev) for Q, Dm in mids] + [pb["T2"]]
    ge = torch.Generator(device=dev).manual_seed(30_000 + a_.problem_seed)
    pb["x_eval"], pb["p_eval"] = sample(pb, a_, a_.n_eval, ge, dev)
    return pb


def align_teacher_input(D1, Vx, lam, k, align):
    """Rotate the teacher delta's input-side singular vectors toward Σ_x's top-k eigenvectors (knob teacher_input_align).

    In Σ_x's eigenbasis, G = D1 Vx = U S V0ᵀ (V0: d_in x k). E = the first k eigen-coordinates, R = polar(E ᵀV0) the
    k x k rotation matching V0 to E (Procrustes), and with φ = align · π/2:
        V(φ) = polar(cos φ · V0 + sin φ · E R)     (align 0: V0; align 1: E R, i.e. inside the top-k eigenspace)
    D1' = c · U S V(φ)ᵀ Vxᵀ, with c chosen so the output signal energy tr(D1' Σ_x D1'ᵀ) = tr(D1 Σ_x D1ᵀ): the knob moves
    WHERE the teacher's signal lives in input space, not how much signal there is. U, the singular-value ratios and
    the output side are unchanged. Float64 arithmetic, cast back to D1's dtype."""
    def polar(M):
        u, _, vh = torch.linalg.svd(M, full_matrices=False)
        return u @ vh
    G = D1.double() @ Vx.double()
    U, S, Vh = torch.linalg.svd(G, full_matrices=False)
    U, S, V0 = U[:, :k], S[:k], Vh[:k].T
    E = torch.zeros_like(V0)
    E[:k, :k] = torch.eye(k, dtype=V0.dtype)
    R = polar(V0[:k, :])
    phi = align * math.pi / 2
    V = polar(math.cos(phi) * V0 + math.sin(phi) * (E @ R))
    G2 = (U * S[None, :]) @ V.T
    lam = lam.double()
    c = math.sqrt(((G * G) @ lam).sum().item() / ((G2 * G2) @ lam).sum().item())
    return (c * G2 @ Vx.double().T).to(D1.dtype)


def _energy(D, Vx, lam):
    """Output signal energy tr(D Σ_x Dᵀ), Σ_x = Vx diag(lam) Vxᵀ (float64)."""
    G = D.double() @ Vx.double()
    return ((G * G) @ lam.double()).sum().item()


def two_part_teacher(D1, Vx, lam, a_, flat):
    """Knob teacher_flat_frac f: Δ1* = top part + flat part. Top = today's D1 rotated into Σ_x's top-k eigenspace
    (align_teacher_input at align 1); flat = a fresh rank-k delta whose input energy is shaped as the source exponent
    beta = -1 (energy ∝ i^2 in Σ_x's eigenbasis, generator 50_000 + problem_seed). The parts are scaled to output signal
    energies (1 - f) E0 and f E0, E0 = tr(D1 Σ_x D1ᵀ) of today's teacher, and the sum is rescaled to E0 exactly."""
    d_h, d_in, k = D1.shape[0], D1.shape[1], a_.kstar
    E0 = _energy(D1, Vx, lam)
    top = align_teacher_input(D1, Vx, lam, k, 1.0).double()
    gf = torch.Generator().manual_seed(50_000 + a_.problem_seed)
    shape = torch.arange(1, d_in + 1, dtype=torch.float32) ** ((1 - (-1.0)) / 2)
    fl = ((torch.randn(d_h, k, generator=gf) / math.sqrt(k)) @
          ((torch.randn(k, d_in, generator=gf) * shape[None, :]) @ Vx.T) / math.sqrt(d_in)).double()
    D = math.sqrt((1 - flat) * E0 / _energy(top, Vx, lam)) * top + math.sqrt(flat * E0 / _energy(fl, Vx, lam)) * fl
    D = D * math.sqrt(E0 / _energy(D, Vx, lam))
    return D.to(D1.dtype)


def shape_teacher_output(D1, D2, Vx, lam, W1, after, b, eps):
    """Knob teacher_out_exp eps: the teacher's OUTPUT-side energy reweighted along the base model's output-side
    curvature eigenbasis, j^eps for the j-th direction by decreasing curvature (eps > 0 moves the teacher toward flat
    output directions, as the source exponent beta does on the input side).
      D2 (logit side): the curvature at the init is ≈ diag(π) - ππᵀ, π = softmax(b) (Zipf prior), whose eigenbasis is
        ≈ the class order, so D2 <- diag(c^(eps/2)) D2 (class c = 1 most frequent).
      D1 (hidden side): curvature ≈ afterᵀ (diag π - ππᵀ) after (after = the base map from the hidden to the logits),
        eigvecs E by decreasing eigenvalue, D1 <- E diag(j^(eps/2)) Eᵀ D1.
    Each delta is rescaled to keep its output signal energy: tr(D1 Σ_x D1ᵀ), tr(D2 Σ_h D2ᵀ), Σ_h = W1 Σ_x W1ᵀ. Float64."""
    pi = torch.softmax(b.double(), -1)
    H = torch.diag(pi) - torch.outer(pi, pi)
    S = after.double().T @ H @ after.double()
    ev, E = torch.linalg.eigh(0.5 * (S + S.T))
    E = E.flip(-1)                                    # decreasing curvature
    j = torch.arange(1, E.shape[0] + 1, dtype=torch.float64)
    D1n = E @ ((j ** (eps / 2))[:, None] * (E.T @ D1.double()))
    D1n = D1n * math.sqrt(_energy(D1, Vx, lam) / _energy(D1n, Vx, lam))
    c = torch.arange(1, D2.shape[0] + 1, dtype=torch.float64)
    D2n = (c ** (eps / 2))[:, None] * D2.double()
    L_h = W1.double() @ Vx.double() * lam.double().sqrt()[None, :]     # Σ_h = L_h L_hᵀ
    e2 = lambda D: ((D @ L_h) ** 2).sum().item()
    D2n = D2n * math.sqrt(e2(D2.double()) / e2(D2n))
    return D1n.to(D1.dtype), D2n.to(D2.dtype)


def sample(pb, a_, n, g, dev):
    z = torch.randn(n, a_.d_in, device=dev, generator=g)
    x = (z * pb["sq"][None, :]) @ pb["Vx"].T
    u = (torch.rand(n, device=dev, generator=g) * 2 - 1) * math.log(a_.tau_max)
    if "Ts" in pb:                        # n_layers > 2: the teacher chain
        zt = x
        for T_ in pb["Ts"]:
            zt = zt @ T_.T
        zt = zt / torch.exp(u)[:, None] + pb["b"][None, :]
    else:
        zt = (x @ pb["T1"].T) @ pb["T2"].T / torch.exp(u)[:, None] + pb["b"][None, :]
    return x, torch.softmax(zt, -1)


@torch.no_grad()
def evaluate(net, pb, dWs=None):
    """Held-out KL(p* || p) and CE; dWs = (ΔW1, ΔW2) evaluates those merged adapter deltas instead of net's."""
    if dWs is None:
        lp = torch.log_softmax(net.logits(pb["x_eval"], pb), -1)
    elif "Ws" in pb:
        h = pb["x_eval"]
        for W, d in zip(pb["Ws"], dWs):
            h = h @ (W + d).T
        lp = torch.log_softmax(h + pb["b"][None, :], -1)
    else:
        h = pb["x_eval"] @ (pb["W1"] + dWs[0]).T
        lp = torch.log_softmax(h @ (pb["W2"] + dWs[1]).T + pb["b"][None, :], -1)
    p = pb["p_eval"]
    ce = -(p * lp).sum(-1).mean().item()
    ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1).mean().item()
    return ce - ent, ce


def run_cell(opt, B, lr, seed, a_):
    dev = "cuda"
    pb = make_problem(a_, dev)
    net = Net(a_.d_in, a_.d_h, a_.V, a_.r, seed, getattr(a_, "n_layers", 2)).to(dev)
    T = a_.N // B
    refresh = max(5, round(a_.refresh_frac * a_.T_ref))
    base_opt = opt
    if opt == "nys_fr":                   # nys with the refresh period at the same FRACTION of this run's T
        base_opt, refresh = "nys", max(5, round(a_.refresh_frac * T))
    argv = lt.opt_argv(base_opt, a_.k, a_.oversample, refresh) + [
        "--lr", repr(lr), "--max_steps", str(T), "--warmup_steps", "0",
        "--lr_scheduler_type", "linear" if a_.schedule == "linear" else "constant",
        "--lora_r", str(a_.r), "--lora_alpha", str(a_.r), "--no-log_basic_diagnostics"]
    args = make_parser().parse_args(argv)
    optim, _ = build_optimizer_from_args(args, net, args.optimizer, None, None)
    assert bool(getattr(optim, "center_stats", False)) == ("--cw_center_stats" in argv), \
        f"center_stats not honored: {opt} -> {getattr(optim, 'center_stats', None)}"
    if a_.schedule == "inv_t":            # η_t = η0 / (1 + t / t0), t0 = t0_frac · T
        t0 = a_.t0_frac * T
        sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda s_: 1.0 / (1.0 + s_ / t0))
    else:                                 # linear decay to 0 (default) or constant (const_avg)
        sched = build_scheduler(args, optim)
    avg_start = int(round(a_.avg_from * T)) if a_.schedule == "const_avg" else None
    avg_sum, n_avg, curve_avg = None, 0, []
    g = torch.Generator(device=dev).manual_seed(1_000_000 + seed)
    rec = {int(round(T * f)) for f in a_.rec_fracs}
    curve, probes = [], []
    params = [m.lora_A["default"].weight for m in (net.m1, net.m2)] + \
        [m.lora_B["default"].weight for m in (net.m1, net.m2)]          # order A1, A2, B1, B2
    if hasattr(optim, "pairs"):                                         # pair_state index i <-> module m{i+1}
        assert all(optim.pairs[i][0] is params[i] and optim.pairs[i][1] is params[2 + i] for i in range(2))
    prec = {s for r_ in rec for s in range(max(1, r_ - a_.probe_window + 1), r_ + 1)}   # window ending at each rec
    for t in range(T):
        probe = a_.probe_gbar and (t + 1) in prec
        if probe:   # ḡ at θ_t from its own generator: the training stream g and the optimizer never see it
            gp = torch.Generator(device=dev).manual_seed(5_000_000 + 7919 * seed + t)
            gbar_h = [population_grad(net, pb, a_, a_.n_gbar // 2, gp, params) for _ in range(2)]
            gbar = [(u + v) / 2 for u, v in zip(*gbar_h)]
            theta0 = [q.detach().clone() for q in params]
        x, p = sample(pb, a_, B, g, dev)
        y = torch.multinomial(p, 1, generator=g).squeeze(1)
        loss = nn.functional.cross_entropy(net.logits(x, pb), y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        if probe:
            gmb = [q.grad.detach().clone() for q in params]
        optim.step()
        sched.step()
        if probe:
            probes.append(probe_record(t + 1, optim, params, theta0, gbar, gbar_h, gmb))
        if avg_start is not None and t + 1 > avg_start:   # uniform average of the MERGED deltas B·A, not factors
            with torch.no_grad():
                cur = (net.m1.dW(), net.m2.dW())
                avg_sum = [c.clone() for c in cur] if avg_sum is None else [u + c for u, c in zip(avg_sum, cur)]
                n_avg += 1
        if t + 1 in rec:
            kl, _ = evaluate(net, pb)
            curve.append((t + 1, kl))
            if n_avg:
                curve_avg.append((t + 1, evaluate(net, pb, [u / n_avg for u in avg_sum])[0]))
            if not math.isfinite(kl):
                break
    kl, ce = evaluate(net, pb)
    out = dict(opt=opt, B=B, T=T, lr=lr, seed=seed)
    if opt == "nys_fr":
        out["refresh"] = refresh
    if a_.schedule != "linear":
        out["schedule"] = a_.schedule
    if n_avg:                             # const_avg: the reported model is the averaged one; last iterate kept
        out.update(final_iter=kl if math.isfinite(kl) else None, curve_avg=curve_avg, n_avg=n_avg)
        kl, ce = evaluate(net, pb, [u / n_avg for u in avg_sum])
    out.update(final=kl if math.isfinite(kl) else None, ce=ce, curve=curve)
    if a_.probe_gbar:
        out["probes"] = probes
    return out


def population_grad(net, pb, a_, n, gp, params, chunk=8192):
    """∇ of the population train loss E_x E_{y~p*(x)} CE = E_x[-Σ_c p*_c log p_c], soft labels on n fresh x."""
    acc = [torch.zeros_like(q) for q in params]
    for s0 in range(0, n, chunk):
        x, p = sample(pb, a_, min(chunk, n - s0), gp, pb["W1"].device)
        L = -(p * torch.log_softmax(net.logits(x, pb), -1)).sum(-1).sum() / n
        for a, gq in zip(acc, torch.autograd.grad(L, params)):
            a += gq
    return acc


def _dot(u, v):
    return sum((a * b).sum() for a, b in zip(u, v)).item()


def probe_record(step, optim, params, theta0, gbar, gbar_h, gmb):
    """Realized update Δ = θ_{t+1} - θ_t vs the population gradient ḡ(θ_t); descent d1 = -⟨ḡ, Δ⟩/‖Δ‖."""
    D = [q.detach() - q0 for q, q0 in zip(params, theta0)]
    nD, ng = math.sqrt(_dot(D, D)), math.sqrt(_dot(gbar, gbar))
    gd = _dot(gbar, D)
    rec = dict(step=step, d1=-gd / nD, cos=-gd / (nD * ng), dnorm=nD, gnorm=ng,
               cos_halves=_dot(*gbar_h) / math.sqrt(_dot(gbar_h[0], gbar_h[0]) * _dot(gbar_h[1], gbar_h[1])),
               cos_mb=_dot(gmb, gbar) / (math.sqrt(_dot(gmb, gmb)) * ng))
    for i, name in enumerate(("m1", "m2")):
        Di, gi = [D[i], D[2 + i]], [gbar[i], gbar[2 + i]]
        rec[f"d1_{name}"] = -_dot(gi, Di) / math.sqrt(_dot(Di, Di))
    st = getattr(optim, "pair_state", None)
    if st is not None and len(st) and "lrK_A" in st[0]:
        for i, name in enumerate(("m1", "m2")):
            for side in ("A", "B"):
                K = st[i][f"lrK_{side}"].float()
                rec[f"K_{name}{side}"] = [round(v, 4) for v in torch.sort(K, descending=True).values[:8].tolist()]
            rec[f"nref_{name}"] = int(st[i]["lrnref_A"].item())
    return rec


def add_args(ap):
    ap.add_argument("--N", type=int, default=64000)
    ap.add_argument("--d_in", type=int, default=256)
    ap.add_argument("--d_h", type=int, default=256)
    ap.add_argument("--V", type=int, default=512)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--kstar", type=int, default=16)
    ap.add_argument("--a", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--zipf", type=float, default=1.0)
    ap.add_argument("--tau_max", type=float, default=2.0, help="per-example temperature spread: τ ∈ [1/τ_max, τ_max]")
    ap.add_argument("--base_scale", type=float, default=3.0)
    ap.add_argument("--delta_scale", type=float, default=1.0)
    ap.add_argument("--n_eval", type=int, default=8192)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--oversample", type=int, default=16)
    ap.add_argument("--refresh_frac", type=float, default=200 / 9000)
    ap.add_argument("--T_ref", type=int, default=4000)
    ap.add_argument("--problem_seed", type=int, default=0)
    ap.add_argument("--teacher_input_align", type=float, default=0.0,
                    help="rotate the teacher's input singular vectors toward Σ_x's top-k eigenvectors by angle "
                         "align·π/2 at fixed output signal energy (0 = today's teacher, bit for bit; 1 = inside the "
                         "top-k eigenspace); align_teacher_input")
    ap.add_argument("--n_layers", type=int, default=2,
                    help="adapted linear layers in series (2 = today's toy bit for bit); middle layers d_h -> d_h with an "
                         "orthogonal base and a D2-like teacher delta (make_problem, Net)")
    ap.add_argument("--teacher_flat_frac", type=float, default=None,
                    help="two-part teacher: top-aligned part + flat (beta -1) part with this output-energy fraction; "
                         "unset = today's teacher bit for bit (two_part_teacher)")
    ap.add_argument("--teacher_out_exp", type=float, default=0.0,
                    help="exponent on the teacher's output-side energy along the output curvature eigenbasis "
                         "(0 = today's teacher bit for bit; > 0 toward flat output directions; shape_teacher_output)")
    ap.add_argument("--schedule", default="linear", choices=["linear", "const_avg", "inv_t"],
                    help="linear decay to 0 | constant lr, report the uniform average of the merged deltas B·A over "
                         "steps (avg_from·T, T] (last iterate in final_iter) | η0/(1 + t/(t0_frac·T))")
    ap.add_argument("--avg_from", type=float, default=0.5)
    ap.add_argument("--t0_frac", type=float, default=0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--opts", default="dimuon")
    ap.add_argument("--Bs", default="16")
    ap.add_argument("--lrs", default="1e-2")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--rec_fracs", default="0.125,0.25,0.375,0.5,0.625,0.75,0.875,1.0")
    ap.add_argument("--probe", action="store_true", help="print the initial KL and exit")
    ap.add_argument("--probe_gbar", action="store_true",
                    help="at each rec step log the realized update vs the population gradient (and low-rank K)")
    ap.add_argument("--probe_window", type=int, default=4, help="probe the last w steps up to each rec step")
    ap.add_argument("--n_gbar", type=int, default=65536, help="fresh examples for the population gradient")
    add_args(ap)
    a_ = ap.parse_args()
    a_.rec_fracs = [float(x) for x in a_.rec_fracs.split(",")]
    torch.backends.cuda.matmul.allow_tf32 = False
    if a_.probe:
        pb = make_problem(a_, "cuda")
        net = Net(a_.d_in, a_.d_h, a_.V, a_.r, 0).cuda()
        p = pb["p_eval"]
        ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1).mean().item()
        print(json.dumps(dict(init_kl=evaluate(net, pb)[0], teacher_entropy=ent, ln_V=math.log(a_.V))))
        return
    knobs = {k: getattr(a_, k) for k in ("N", "d_in", "d_h", "V", "r", "kstar", "a", "beta", "zipf", "tau_max",
                                         "base_scale", "delta_scale", "k", "oversample", "schedule", "avg_from",
                                         "t0_frac")}
    for opt in a_.opts.split(","):
        for B in [int(x) for x in a_.Bs.split(",")]:
            for lr in [float(x) for x in a_.lrs.split(",")]:
                for seed in [int(x) for x in a_.seeds.split(",")]:
                    t0 = time.time()
                    res = run_cell(opt, B, lr, seed, a_)
                    res.update(sec=round(time.time() - t0, 1), knobs=knobs)
                    with open(a_.out, "a") as fh:
                        fh.write(json.dumps(res) + "\n")
                    print(json.dumps({k: res[k] for k in ("opt", "B", "T", "lr", "seed", "final", "sec")}), flush=True)


if __name__ == "__main__":
    main()

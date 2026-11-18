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


class Net(nn.Module):
    def __init__(self, d_in, d_h, V, r, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.m1 = lt.LoRALin(d_in, d_h, r, r, g)
        self.m2 = lt.LoRALin(d_h, V, r, r, g)

    def logits(self, x, pb):
        h = x @ (pb["W1"] + self.m1.dW()).T
        return h @ (pb["W2"] + self.m2.dW()).T + pb["b"][None, :]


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
    pb = dict(Vx=Vx, sq=lam.sqrt(), W1=W1, W2=W2, b=b,
              T1=W1 + a_.delta_scale * D1, T2=W2 + a_.delta_scale * D2)
    pb = {k: v.to(dev) for k, v in pb.items()}
    ge = torch.Generator(device=dev).manual_seed(30_000 + a_.problem_seed)
    pb["x_eval"], pb["p_eval"] = sample(pb, a_, a_.n_eval, ge, dev)
    return pb


def sample(pb, a_, n, g, dev):
    z = torch.randn(n, a_.d_in, device=dev, generator=g)
    x = (z * pb["sq"][None, :]) @ pb["Vx"].T
    u = (torch.rand(n, device=dev, generator=g) * 2 - 1) * math.log(a_.tau_max)
    zt = (x @ pb["T1"].T) @ pb["T2"].T / torch.exp(u)[:, None] + pb["b"][None, :]
    return x, torch.softmax(zt, -1)


@torch.no_grad()
def evaluate(net, pb):
    lp = torch.log_softmax(net.logits(pb["x_eval"], pb), -1)
    p = pb["p_eval"]
    ce = -(p * lp).sum(-1).mean().item()
    ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1).mean().item()
    return ce - ent, ce


def run_cell(opt, B, lr, seed, a_):
    dev = "cuda"
    pb = make_problem(a_, dev)
    net = Net(a_.d_in, a_.d_h, a_.V, a_.r, seed).to(dev)
    T = a_.N // B
    refresh = max(5, round(a_.refresh_frac * a_.T_ref))
    argv = lt.opt_argv(opt, a_.k, a_.oversample, refresh) + [
        "--lr", repr(lr), "--max_steps", str(T), "--lr_scheduler_type", "linear", "--warmup_steps", "0",
        "--lora_r", str(a_.r), "--lora_alpha", str(a_.r), "--no-log_basic_diagnostics"]
    args = make_parser().parse_args(argv)
    optim, _ = build_optimizer_from_args(args, net, args.optimizer, None, None)
    sched = build_scheduler(args, optim)
    g = torch.Generator(device=dev).manual_seed(1_000_000 + seed)
    rec = {int(round(T * f)) for f in a_.rec_fracs}
    curve = []
    for t in range(T):
        x, p = sample(pb, a_, B, g, dev)
        y = torch.multinomial(p, 1, generator=g).squeeze(1)
        loss = nn.functional.cross_entropy(net.logits(x, pb), y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        sched.step()
        if t + 1 in rec:
            kl, _ = evaluate(net, pb)
            curve.append((t + 1, kl))
            if not math.isfinite(kl):
                break
    kl, ce = evaluate(net, pb)
    return dict(opt=opt, B=B, T=T, lr=lr, seed=seed, final=kl if math.isfinite(kl) else None, ce=ce, curve=curve)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--opts", default="dimuon")
    ap.add_argument("--Bs", default="16")
    ap.add_argument("--lrs", default="1e-2")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--rec_fracs", default="0.125,0.25,0.375,0.5,0.625,0.75,0.875,1.0")
    ap.add_argument("--probe", action="store_true", help="print the initial KL and exit")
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
                                         "base_scale", "delta_scale", "k", "oversample")}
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

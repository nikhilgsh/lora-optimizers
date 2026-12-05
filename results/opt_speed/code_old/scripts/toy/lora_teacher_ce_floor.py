"""Irreducible held-out KL floor L∞ of the CE LoRA teacher-student toy (scripts/toy/lora_teacher_ce.py).

Minimizes the POPULATION objective L(θ) = E_x E_τ KL(p*(·|x,τ) || p_θ(·|x)) -- fresh (x, τ) every step, soft labels p*
(no label sampling), large batch -- with Adam on a piecewise-constant decreasing lr ladder, for
  lora : the toy's student (same r, same frozen W1, W2, b from make_problem, same LoRA init for --init_seed), and
  full : an unconstrained full-rank ΔW1 (d_h x d_in), ΔW2 (V x d_h), zero init (reference lower bound).
Reported value = held-out KL on the toy's fixed eval set (lora_teacher_ce.evaluate, identical definition), plus a
fresh-sample population estimate on --n_pop examples. The curve is logged every --eval_every steps.

    python scripts/toy/lora_teacher_ce_floor.py --out results/lora_teacher_ce/floor_runs.jsonl --student lora \
        --init_seed 0 --base_scale 1 --delta_scale 0.3
"""
import argparse
import json
import math
import time

import torch
import torch.nn as nn

import lora_teacher_ce as ce


class FullNet(nn.Module):
    def __init__(self, d_in, d_h, V):
        super().__init__()
        self.D1 = nn.Parameter(torch.zeros(d_h, d_in))
        self.D2 = nn.Parameter(torch.zeros(V, d_h))

    def logits(self, x, pb):
        return (x @ (pb["W1"] + self.D1).T) @ (pb["W2"] + self.D2).T + pb["b"][None, :]

    def dWs(self):
        return self.D1, self.D2


def pop_kl_loss(net, pb, a_, n, g):
    """Soft-label CE on n fresh (x, τ); minus the teacher entropy this is the KL (same gradient)."""
    x, p = ce.sample(pb, a_, n, g, pb["W1"].device)
    lp = torch.log_softmax(net.logits(x, pb), -1)
    return -(p * lp).sum(-1).mean() + (p * torch.log(p.clamp_min(1e-30))).sum(-1).mean()


@torch.no_grad()
def pop_kl(net, pb, a_, n, seed, chunk=32768):
    g = torch.Generator(device=pb["W1"].device).manual_seed(seed)
    return sum(pop_kl_loss(net, pb, a_, min(chunk, n - s), g).item() * min(chunk, n - s)
               for s in range(0, n, chunk)) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--student", default="lora", choices=["lora", "full"])
    ap.add_argument("--init_seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32768)
    ap.add_argument("--lrs", default="1e-2,3e-3,1e-3,3e-4,1e-4,3e-5", help="Adam lr ladder, one phase each")
    ap.add_argument("--phase_steps", type=int, default=5000)
    ap.add_argument("--eval_every", type=int, default=500)
    ap.add_argument("--n_pop", type=int, default=1 << 21)
    ce.add_args(ap)
    a_ = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda"
    pb = ce.make_problem(a_, dev)
    net = (ce.Net(a_.d_in, a_.d_h, a_.V, a_.r, a_.init_seed) if a_.student == "lora"
           else FullNet(a_.d_in, a_.d_h, a_.V)).to(dev)
    params = [q for q in net.parameters() if q.requires_grad]
    opt = torch.optim.Adam(params, lr=1.0)
    g = torch.Generator(device=dev).manual_seed(7_000_000 + 31 * a_.init_seed + (a_.student == "full"))
    curve, t, t0 = [(0, ce.evaluate(net, pb)[0])], 0, time.time()
    for lr in [float(v) for v in a_.lrs.split(",")]:
        for grp in opt.param_groups:
            grp["lr"] = lr
        for _ in range(a_.phase_steps):
            loss = pop_kl_loss(net, pb, a_, a_.batch, g)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            t += 1
            if t % a_.eval_every == 0:
                curve.append((t, ce.evaluate(net, pb)[0], lr))
        print(json.dumps(dict(student=a_.student, seed=a_.init_seed, step=t, lr=lr, kl_eval=curve[-1][1],
                              sec=round(time.time() - t0, 1))), flush=True)
    kl_eval, ce_eval = ce.evaluate(net, pb)
    knobs = {k: getattr(a_, k) for k in ("d_in", "d_h", "V", "r", "kstar", "a", "beta", "zipf", "tau_max",
                                         "base_scale", "delta_scale", "n_eval", "problem_seed")}
    out = dict(student=a_.student, init_seed=a_.init_seed, batch=a_.batch, lrs=a_.lrs, phase_steps=a_.phase_steps,
               steps=t, final_eval=kl_eval, ce_eval=ce_eval,
               final_pop=pop_kl(net, pb, a_, a_.n_pop, 9_000_000 + a_.init_seed), n_pop=a_.n_pop,
               last_phase_change=curve[-1][1] - curve[-1 - a_.phase_steps // a_.eval_every][1],
               curve=curve, sec=round(time.time() - t0, 1), knobs=knobs)
    if a_.student == "lora":
        with torch.no_grad():
            out["dW_norms"] = [net.m1.dW().norm().item(), net.m2.dW().norm().item()]
    with open(a_.out, "a") as fh:
        fh.write(json.dumps(out) + "\n")
    print(json.dumps({k: out[k] for k in ("student", "init_seed", "final_eval", "final_pop", "last_phase_change")}))


if __name__ == "__main__":
    main()

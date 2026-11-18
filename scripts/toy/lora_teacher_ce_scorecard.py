"""Toy side of the toy-vs-LLM alignment scorecard (results/alignment/): gradient noise scale and critical sharpness
along a tuned run of the CE LoRA toy (scripts/toy/lora_teacher_ce.py), measured the way the LLM side measures them.

Per cell (opt, B, lr, seed, linear decay to 0, the cal_a1 settings --base_scale 1 --delta_scale 0.3), the training
loop is lora_teacher_ce.run_cell's (same problem, init, data generator, optimizer argv and scheduler); probes use their
own generators and restore nothing they did not touch, so the trajectory is the unprobed one (checked: `final` is
compared against cal_a1.jsonl by the scorecard).

  B_noise at θ_t, t = round(f·T) for f in --bn_fracs:  K draws g_j, each the mean-CE gradient of b fresh examples
    (labels sampled from p*), over all adapter factors. With S1 = Σ_j g_j, S2 = Σ_j ‖g_j‖²:
      ‖ḡ‖² ≈ (‖S1‖² − S2)/(K(K−1))   (unbiased),   tr Σ_b ≈ (S2 − ‖S1‖²/K)/(K−1),   tr Σ = b · tr Σ_b,
      B_noise = tr Σ / ‖ḡ‖²   (per-example Σ; McCandlish et al. simple noise scale).
    Same estimator as scripts/diag/bnoise_llm.py. Error: jackknife over --groups groups of draws.
    Cross-check: ‖ḡ_pop‖² from population_grad (soft labels, --n_gbar fresh x).
  c_crit at --cc_n evenly spaced steps: Δ = θ_{t+1} − θ_t (the applied step); smallest c with
    L_ho(θ_t + cΔ) > L_ho(θ_t) (lora_playground.precond_sharpness.critical_multiplier, Kalra et al. Def. 2.1), for
    L_ho = population KL on the eval set ("soft") and CE on fixed sampled labels of the first --cc_hard eval examples
    ("hard", the LLM's finite held-out analogue).

    python scripts/toy/lora_teacher_ce_scorecard.py --out results/alignment/toy_probes.jsonl --cells nys:16:0.3:0
"""
import argparse
import json
import math
import time

import torch
import torch.nn as nn

from lora_playground.precond_sharpness import critical_multiplier
from lora_playground.train import build_optimizer_from_args, build_scheduler, make_parser

import lora_teacher as lt
import lora_teacher_ce as ce


def flat_grads(params):
    return torch.cat([q.grad.reshape(-1) for q in params])


def bnoise(net, pb, a_, params, K, b, groups, gen):
    """K minibatch gradients of b examples; returns the jackknifed B_noise and its parts."""
    assert K % groups == 0
    S1g, S2g = [], []
    for _ in range(groups):
        s1, s2 = None, 0.0
        for _ in range(K // groups):
            x, p = ce.sample(pb, a_, b, gen, pb["W1"].device)
            y = torch.multinomial(p, 1, generator=gen).squeeze(1)
            for q in params:
                q.grad = None
            nn.functional.cross_entropy(net.logits(x, pb), y).backward()
            g = flat_grads(params).double()
            s1 = g.clone() if s1 is None else s1 + g
            s2 += float(g @ g)
        S1g.append(s1)
        S2g.append(s2)
    for q in params:
        q.grad = None

    def est(idx):
        k = len(idx) * (K // groups)
        S1 = sum(S1g[i] for i in idx)
        S2 = sum(S2g[i] for i in idx)
        n1 = float(S1 @ S1)
        g2 = (n1 - S2) / (k * (k - 1))
        trS = b * (S2 - n1 / k) / (k - 1)
        return g2, trS
    g2, trS = est(range(groups))
    jk = [est([j for j in range(groups) if j != i]) for i in range(groups)]
    bn_jk = [t / g for g, t in jk]
    m = sum(bn_jk) / groups
    se = math.sqrt((groups - 1) / groups * sum((v - m) ** 2 for v in bn_jk))
    return dict(gbar2=g2, trSigma=trS, B_noise=trS / g2, B_noise_se=se, K=K, b=b)


def run(opt, B, lr, seed, a_):
    dev = "cuda"
    pb = ce.make_problem(a_, dev)
    net = ce.Net(a_.d_in, a_.d_h, a_.V, a_.r, seed).to(dev)
    T = a_.N // B
    refresh = max(5, round(a_.refresh_frac * a_.T_ref))
    argv = lt.opt_argv(opt, a_.k, a_.oversample, refresh) + [
        "--lr", repr(lr), "--max_steps", str(T), "--warmup_steps", "0", "--lr_scheduler_type", "linear",
        "--lora_r", str(a_.r), "--lora_alpha", str(a_.r), "--no-log_basic_diagnostics"]
    args = make_parser().parse_args(argv)
    optim, _ = build_optimizer_from_args(args, net, args.optimizer, None, None)
    sched = build_scheduler(args, optim)
    g = torch.Generator(device=dev).manual_seed(1_000_000 + seed)          # training stream, as run_cell
    gprobe = torch.Generator(device=dev).manual_seed(7_000_000 + seed)     # probe draws, never seen by training
    gh = torch.Generator(device=dev).manual_seed(8_000_000)
    nh = a_.cc_hard
    y_ho = torch.multinomial(pb["p_eval"][:nh], 1, generator=gh).squeeze(1)
    params = [m.lora_A["default"].weight for m in (net.m1, net.m2)] + \
        [m.lora_B["default"].weight for m in (net.m1, net.m2)]
    bn_steps = {int(round(f * T)): f for f in a_.bn_fracs}
    cc_steps = {int(round(T * (i + 0.5) / a_.cc_n)) for i in range(a_.cc_n)}
    rec = {int(round(T * f)) for f in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)}
    out = dict(opt=opt, B=B, T=T, lr=lr, seed=seed, bnoise=[], ccrit=[], curve=[])

    @torch.no_grad()
    def loss_soft(c, theta0, D):
        for q, q0, d in zip(params, theta0, D):
            q.copy_(q0 + c * d)
        return ce.evaluate(net, pb)[0]

    @torch.no_grad()
    def loss_hard(c, theta0, D):
        for q, q0, d in zip(params, theta0, D):
            q.copy_(q0 + c * d)
        return nn.functional.cross_entropy(net.logits(pb["x_eval"][:nh], pb), y_ho).item()

    for t in range(T + 1):
        if t in bn_steps:
            r = bnoise(net, pb, a_, params, a_.K, a_.b, a_.groups, gprobe)
            gp = ce.population_grad(net, pb, a_, a_.n_gbar, gprobe, params)
            r.update(step=t, frac=bn_steps[t], gbar2_pop=sum(float((u.double() ** 2).sum()) for u in gp),
                     kl=ce.evaluate(net, pb)[0])
            out["bnoise"].append(r)
            print(json.dumps({k: r[k] for k in ("step", "B_noise", "B_noise_se", "gbar2", "gbar2_pop")}), flush=True)
        if t == T:
            break
        x, p = ce.sample(pb, a_, B, g, dev)
        y = torch.multinomial(p, 1, generator=g).squeeze(1)
        loss = nn.functional.cross_entropy(net.logits(x, pb), y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        probe = (t + 1) in cc_steps
        if probe:
            theta0 = [q.detach().clone() for q in params]
        optim.step()
        sched.step()
        if probe:
            theta1 = [q.detach().clone() for q in params]
            D = [u - v for u, v in zip(theta1, theta0)]
            cs, _, _ = critical_multiplier(lambda c: loss_soft(c, theta0, D))
            chd, _, _ = critical_multiplier(lambda c: loss_hard(c, theta0, D))
            with torch.no_grad():
                for q, q1 in zip(params, theta1):
                    q.copy_(q1)
            out["ccrit"].append(dict(step=t + 1, frac=(t + 1) / T, c_soft=cs, c_hard=chd))
        if t + 1 in rec:
            out["curve"].append((t + 1, ce.evaluate(net, pb)[0]))
    kl, cel = ce.evaluate(net, pb)
    out.update(final=kl, ce=cel)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", required=True, help="opt:B:lr:seed,...")
    ap.add_argument("--bn_fracs", default="0,0.25,0.5,0.9")
    ap.add_argument("--K", type=int, default=1024)
    ap.add_argument("--b", type=int, default=16)
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--n_gbar", type=int, default=262144)
    ap.add_argument("--cc_n", type=int, default=40)
    ap.add_argument("--cc_hard", type=int, default=8192)
    ap.add_argument("--init_only", action="store_true", help="print init KL / CE / teacher entropy and exit")
    ce.add_args(ap)
    a_ = ap.parse_args()
    a_.bn_fracs = [float(x) for x in a_.bn_fracs.split(",") if x]
    torch.backends.cuda.matmul.allow_tf32 = False
    knobs = {k: getattr(a_, k) for k in ("N", "d_in", "d_h", "V", "r", "kstar", "a", "beta", "zipf", "tau_max",
                                         "base_scale", "delta_scale", "k", "oversample")}
    if a_.init_only:
        pb = ce.make_problem(a_, "cuda")
        net = ce.Net(a_.d_in, a_.d_h, a_.V, a_.r, 0).cuda()
        p = pb["p_eval"]
        ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1).mean().item()
        kl, cel = ce.evaluate(net, pb)
        rec = dict(kind="init", init_kl=kl, init_ce=cel, teacher_entropy=ent, knobs=knobs)
        with open(a_.out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec))
        return
    for cell in a_.cells.split(","):
        o, B, lr, s = cell.split(":")
        t0 = time.time()
        res = run(o, int(B), float(lr), int(s), a_)
        res.update(kind="probe", sec=round(time.time() - t0, 1), knobs=knobs,
                   probe_cfg=dict(K=a_.K, b=a_.b, groups=a_.groups, n_gbar=a_.n_gbar, cc_n=a_.cc_n,
                                  cc_hard=a_.cc_hard))
        with open(a_.out, "a") as fh:
            fh.write(json.dumps(res) + "\n")
        print(json.dumps({k: res[k] for k in ("opt", "B", "lr", "seed", "final", "sec")}), flush=True)


if __name__ == "__main__":
    main()

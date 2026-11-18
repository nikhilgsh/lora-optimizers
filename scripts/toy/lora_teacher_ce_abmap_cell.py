"""One CE LoRA toy cell for the a x beta map, with m labelled examples per "sequence", a dense eval curve with the lr
in effect, and an optional gradient-noise-scale probe.

Trajectory = lora_teacher_ce.run_cell's (same problem, init, training generator, optimizer argv, linear-decay
scheduler) at per-step batch B·m examples for T = N / B steps, where B counts sequences and N sequences; the Nystrom
refresh period is refresh_frac x T_ref with T_ref = N/16 (the batch-16 T, the cal_a1 rule). Evaluation does not touch
any generator, so a denser curve does not change the trajectory.

Curve rows (t, KL, lr_t): KL = held-out KL(p*||p) after t optimizer steps; lr_t = the lr used by step t (the
scheduler's lr before its t-th step).

--bn_frac f: at t = round(f·T) measure the per-EXAMPLE simple noise scale B_noise = tr Σ / ‖ḡ‖² from K minibatch
gradients of b fresh examples on a generator the training stream never sees (estimator copied from
scripts/toy/lora_teacher_ce_scorecard.py:bnoise, jackknife over `groups`), record B·m / B_noise (= B / B_noise per
sequence, since a sequence's noise is 1/m of one example's), and stop.

    python scripts/toy/lora_teacher_ce_abmap_cell.py --out runs.jsonl --opt nys --B 16 --m 32 --lr 0.3 --seed 0 \
        --N 64000 --a 1 --beta 0.15 --base_scale 1 --delta_scale 0.3
"""
import argparse
import json
import math
import time

import torch
import torch.nn as nn

from lora_playground.train import build_optimizer_from_args, build_scheduler, make_parser

import lora_teacher as lt
import lora_teacher_ce as ce

REC = sorted({round(0.02 * i, 4) for i in range(1, 51)} | {0.125, 0.25, 0.375, 0.625, 0.75, 0.875})


def bnoise(net, pb, a_, params, K, b, groups, gen):
    """Copy of lora_teacher_ce_scorecard.bnoise (per-example B_noise, jackknife over groups)."""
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
            g = torch.cat([q.grad.reshape(-1) for q in params]).double()
            s1 = g.clone() if s1 is None else s1 + g
            s2 += float(g @ g)
        S1g.append(s1)
        S2g.append(s2)
    for q in params:
        q.grad = None

    def est(idx):
        S1 = sum(S1g[i] for i in idx)
        S2 = sum(S2g[i] for i in idx)
        k = len(idx) * (K // groups)
        n1 = float(S1 @ S1)
        g2 = (n1 - S2) / (k * (k - 1))
        trS = b * (S2 - n1 / k) / (k - 1)
        return trS / g2, g2, trS

    full = est(range(groups))
    jk = [est([j for j in range(groups) if j != i])[0] for i in range(groups)]
    mj = sum(jk) / groups
    se = math.sqrt((groups - 1) / groups * sum((v - mj) ** 2 for v in jk))
    return dict(B_noise=full[0], B_noise_se=se, gbar2=full[1], trSigma=full[2])


def run(a_):
    dev = "cuda"
    pb = ce.make_problem(a_, dev)
    net = ce.Net(a_.d_in, a_.d_h, a_.V, a_.r, a_.seed).to(dev)
    T = a_.N // a_.B
    Bex = a_.B * a_.m
    refresh = max(5, round(a_.refresh_frac * (a_.N // 16)))
    argv = lt.opt_argv(a_.opt, a_.k, a_.oversample, refresh) + [
        "--lr", repr(a_.lr), "--max_steps", str(T), "--warmup_steps", "0", "--lr_scheduler_type", "linear",
        "--lora_r", str(a_.r), "--lora_alpha", str(a_.r), "--no-log_basic_diagnostics"]
    args = make_parser().parse_args(argv)
    optim, _ = build_optimizer_from_args(args, net, args.optimizer, None, None)
    sched = build_scheduler(args, optim)
    g = torch.Generator(device=dev).manual_seed(1_000_000 + a_.seed)          # training stream, as run_cell
    rec = {int(round(T * f)) for f in REC}
    stop = int(round(a_.bn_frac * T)) if a_.bn_frac is not None else None
    params = [m.lora_A["default"].weight for m in (net.m1, net.m2)] + \
        [m.lora_B["default"].weight for m in (net.m1, net.m2)]
    curve, out = [], dict(opt=a_.opt, B=a_.B, m=a_.m, B_ex=Bex, T=T, lr=a_.lr, seed=a_.seed)
    for t in range(T + 1):
        if t == stop:
            gprobe = torch.Generator(device=dev).manual_seed(7_000_000 + a_.seed)
            r = bnoise(net, pb, a_, params, a_.K, a_.b, a_.groups, gprobe)
            r.update(step=t, frac=a_.bn_frac, kl=ce.evaluate(net, pb)[0], B_over_Bnoise=Bex / r["B_noise"])
            out.update(bnoise=r)
            break
        if t == T:
            break
        x, p = ce.sample(pb, a_, Bex, g, dev)
        y = torch.multinomial(p, 1, generator=g).squeeze(1)
        loss = nn.functional.cross_entropy(net.logits(x, pb), y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        lr_t = optim.param_groups[0]["lr"]
        optim.step()
        sched.step()
        if t + 1 in rec:
            kl = ce.evaluate(net, pb)[0]
            curve.append((t + 1, kl, lr_t))
            if not math.isfinite(kl):
                break
    if stop is None:
        kl, cel = ce.evaluate(net, pb)
        out.update(final=kl if math.isfinite(kl) else None, ce=cel)
    out["curve"] = curve
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--opt", required=True)
    ap.add_argument("--B", type=int, required=True, help="sequences per step")
    ap.add_argument("--m", type=int, default=1, help="labelled examples per sequence")
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bn_frac", type=float, default=None)
    ap.add_argument("--K", type=int, default=1024)
    ap.add_argument("--b", type=int, default=16)
    ap.add_argument("--groups", type=int, default=16)
    ce.add_args(ap)                                   # --N here counts SEQUENCES
    a_ = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    knobs = {k: getattr(a_, k) for k in ("N", "m", "d_in", "d_h", "V", "r", "kstar", "a", "beta", "zipf", "tau_max",
                                         "base_scale", "delta_scale", "k", "oversample", "refresh_frac")}
    t0 = time.time()
    res = run(a_)
    res.update(sec=round(time.time() - t0, 1), knobs=knobs)
    with open(a_.out, "a") as fh:
        fh.write(json.dumps(res) + "\n")
    print(json.dumps({k: res.get(k) for k in ("opt", "B", "m", "T", "lr", "seed", "final", "sec")}), flush=True)


if __name__ == "__main__":
    main()

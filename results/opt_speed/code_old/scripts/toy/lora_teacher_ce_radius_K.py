"""Sweep K: the real optimizers (LoRA factors A, B; batched runner; real optimizer classes) on an exact quadratic in the
merged weights, at the sweep-G setting's problem (m=128, a=1.5 input spectrum, beta=0.15 teacher shape):
    L = 1/2 E||x dW1^T - y1||^2 + 1/2 E||h0 dW2^T - y2||^2,  y1 = Dq1 x + sigma eps1,  h0 = W1 x,  y2 = Dq2 h0 + sigma eps2,
x ~ N(0, Sigma_x) (lora_teacher_ce.make_problem's Vx, lambda_i ~ i^-a), Dq_k = the CE toy's teacher deltas
(T_k - W_k). H = Sigma (x) I per layer; minibatch noise = input sampling + label noise sigma (C ~ H for the label
part). Population loss exact (lora_teacher_ce_batched.quad_eval). sigma calibrated so the per-example B_noise at init
(B = 0, factor space, the abmap_cell.bnoise estimator) equals the CE toy's at the same setting.

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius_K.py calibrate      # GPU; writes radius_K_calibration.json
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius_K.py probe <out.jsonl>
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius_K.py cells <out.jsonl> <probe_runs.jsonl>
    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius_K.py summary "<gpu>" > results/lora_teacher_ce/radius_K_summary.txt
"""
import argparse
import collections
import glob
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

import ce_momentum_summary as ms
import lora_teacher_ce as ce
import lora_teacher_ce_abmap_cell as abc
import lora_teacher_ce_radius as rd

RES = rd.RES
CAL = os.path.join(RES, "radius_K_calibration.json")
m_, a_, b_ = 128, 1.5, 0.15
N0 = 144000
ARMS = ("nys_mfro", "polora_mfro", "dimuon_mfro", "nys", "dimuon")
SCHED = ("linear", "constant")

PREREG = """# Pre-registered readings (written and committed before any K run):
#   gap = L*(nys_mfro) - L*(dimuon_mfro) (and nys - dimuon), tuned per (arm, B, schedule), paired over seeds.
#   If nys wins at B128 after the linear decay on the quadratic (gap < 0 beyond 2 SE), the CE / curvature dynamics of
#   the toy cause the violation (the NQM prediction holds on its own loss).
#   If it still ties (|gap| within 2 SE or <= 0.0003 relative to L), the cause is LoRA's factor dynamics or the
#   optimizer's estimated conditioner, not the CE loss."""


def ns(**over):
    ap = argparse.ArgumentParser()
    ce.add_args(ap)
    c = ap.parse_args([])
    c.__dict__.update(dict(base_scale=1.0, delta_scale=0.3, a=a_, beta=b_, m=m_, T_ref=0))
    c.__dict__.update(over)
    return c


def bnoise_generic(params, loss_fn, gen, K=1024, b=16, groups=16):
    """abmap_cell.bnoise's estimator with an arbitrary minibatch loss loss_fn(n, gen)."""
    S1g, S2g = [], []
    for _ in range(groups):
        s1, s2 = None, 0.0
        for _ in range(K // groups):
            for q in params:
                q.grad = None
            loss_fn(b, gen).backward()
            g = torch.cat([q.grad.reshape(-1) for q in params]).double()
            s1 = g.clone() if s1 is None else s1 + g
            s2 += float(g @ g)
        S1g.append(s1)
        S2g.append(s2)
    S1, S2, k = sum(S1g), sum(S2g), K
    n1 = float(S1 @ S1)
    g2 = (n1 - S2) / (k * (k - 1))
    trS = b * (S2 - n1 / k) / (k - 1)
    return trS / g2


def calibrate():
    dev = "cuda"
    a = ns()
    pb = ce.make_problem(a, dev)
    pb["Dq1"], pb["Dq2"] = pb["T1"] - pb["W1"], pb["T2"] - pb["W2"]
    out = dict(setting=dict(m=m_, a=a_, beta=b_), seeds=[0, 1, 2])
    ce_bn, q_bn = [], collections.defaultdict(list)
    sigmas = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 5.0, 10.0]
    for seed in (0, 1, 2):
        net = ce.Net(a.d_in, a.d_h, a.V, a.r, seed).to(dev)
        params = [mm.lora_A["default"].weight for mm in (net.m1, net.m2)] + \
            [mm.lora_B["default"].weight for mm in (net.m1, net.m2)]
        g = torch.Generator(device=dev).manual_seed(9_000_000 + seed)
        ce_bn.append(abc.bnoise(net, pb, a, params, 1024, 16, 16, g)["B_noise"])
        for sg in sigmas:
            def qloss(n, gen, sg=sg):
                z = torch.randn(n, a.d_in, device=dev, generator=gen)
                x = (z * pb["sq"][None, :]) @ pb["Vx"].T
                y1 = x @ pb["Dq1"].T + sg * torch.randn(n, a.d_h, device=dev, generator=gen)
                h0 = x @ pb["W1"].T
                y2 = h0 @ pb["Dq2"].T + sg * torch.randn(n, a.V, device=dev, generator=gen)
                return 0.5 * (x @ net.m1.dW().T - y1).pow(2).sum(1).mean() + \
                    0.5 * (h0 @ net.m2.dW().T - y2).pow(2).sum(1).mean()
            gq = torch.Generator(device=dev).manual_seed(9_100_000 + seed)
            q_bn[sg].append(bnoise_generic(params, qloss, gq))
    target = float(np.mean(ce_bn))
    curve = {sg: float(np.mean(v)) for sg, v in q_bn.items()}
    out.update(ce_B_noise_init=target, ce_B_noise_per_seed=ce_bn, quad_B_noise_init=curve)
    pts = sorted(curve.items())
    sigma = None
    for (s1, v1), (s2, v2) in zip(pts, pts[1:]):         # interpolate ln B_noise linearly in sigma^2
        if v1 <= target <= v2 and v2 > v1:
            f = (math.log(target) - math.log(v1)) / (math.log(v2) - math.log(v1))
            sigma = math.sqrt(s1 ** 2 + f * (s2 ** 2 - s1 ** 2))
            break
    if sigma is None:
        sigma = 0.0 if target <= pts[0][1] else pts[-1][0]
        out["note"] = "target outside the sigma grid; sigma clipped to the grid end"
    out["sigma"] = sigma
    json.dump(out, open(CAL, "w"), indent=1)
    print(json.dumps(out, indent=1))


def sigma():
    return json.load(open(CAL))["sigma"]


def probe(path):
    sg = sigma()
    with open(path, "w") as f:
        for op in ARMS:
            for B in (16, 128):
                for k in range(-8, 3):                      # half-decade 1e-4 .. 10
                    lr = rd.snap(10 ** (k / 2))
                    f.write(json.dumps(dict(opt=op, B=B, m=m_, a=a_, beta=b_, lr=lr, seed=0, N=N0 // 10, T_ref=N0 // 16,
                                            loss_kind="quad", quad_sigma=sg)) + "\n")


def cells(path, probe_path):
    sg = sigma()
    rows = [json.loads(l) for l in open(probe_path)]
    best = {}
    for r in rows:
        if r["final"] is None:
            continue
        k = (r["opt"], r["B"])
        if k not in best or r["final"] < best[k][1]:
            best[k] = (r["lr"], r["final"])
    with open(path, "w") as f:
        for op in ARMS:
            for B in (16, 128):
                c = best[(op, B)][0] * 0.6                 # full horizon: optimum below the T/10 probe's
                for sc in SCHED:
                    cc = c * (0.3 if sc == "constant" else 1.0)
                    for l in rd.grid(cc, half=4):
                        for s in (0, 1, 2):
                            f.write(json.dumps(dict(opt=op, B=B, m=m_, a=a_, beta=b_, lr=l, seed=s, N=N0,
                                                    T_ref=N0 // 16, loss_kind="quad", quad_sigma=sg,
                                                    schedule=sc)) + "\n")


def summary(gpu):
    cal = json.load(open(CAL))
    print(f"# CE toy sweep K: real optimizers on an exact quadratic in the merged weights at m={m_} a={a_} beta={b_}, "
          f"N={N0}, eager, 3 seeds, GPU {gpu}.\n# Calibration ({CAL}): CE per-example B_noise at init "
          f"{cal['ce_B_noise_init']:.1f}; quadratic B_noise(sigma) {cal['quad_B_noise_init']}; sigma = {cal['sigma']:.4g}"
          f"{' (' + cal['note'] + ')' if 'note' in cal else ''}.\n# Runs: {RES}/radius_K_runs*.jsonl. Loss = population "
          "excess quadratic loss (exact). Regenerate: PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_radius_K.py "
          "summary \"<gpu>\"")
    print(PREREG)
    rows = []
    for p in sorted(glob.glob(os.path.join(RES, "radius_K_runs*.jsonl"))):
        for line in open(p):
            d = json.loads(line)
            if d.get("knobs", {}).get("N") == N0:
                d.setdefault("beta1", 0.9)
                rows.append(d)
    for sc in SCHED:
        tt = ms.tune([r for r in rows if r["knobs"]["schedule"] == sc])
        print(f"\n## schedule {sc}: L*(B) (3-seed mean at the tuned lr; * = lr* at a grid edge), pen = (L*128 - L*16)/L*16")
        for op in ARMS:
            t16, t128 = tt.get((op, 0.9, 16)), tt.get((op, 0.9, 128))
            if not (t16 and t128):
                continue
            print(f"{op:12s} B16 {t16['best']:.5f}@{t16['lr']:g}{'' if t16['bracketed'] else '*'}  B128 "
                  f"{t128['best']:.5f}@{t128['lr']:g}{'' if t128['bracketed'] else '*'}  pen "
                  f"{100 * (t128['best'] - t16['best']) / t16['best']:+.2f}%")
        for o1, o2 in (("nys_mfro", "dimuon_mfro"), ("nys", "dimuon"), ("polora_mfro", "dimuon_mfro")):
            parts = []
            for B in (16, 128):
                t1, t2 = tt.get((o1, 0.9, B)), tt.get((o2, 0.9, B))
                if not (t1 and t2):
                    continue
                d = [t1["per_seed"][s] - t2["per_seed"][s] for s in (0, 1, 2)]
                rel = 100 * float(np.mean(d)) / t2["best"]
                parts.append(f"B{B} {np.mean(d):+.5f}±{ms.sd(d) / math.sqrt(3):.5f} ({rel:+.2f}%)"
                             f"{'' if t1['bracketed'] and t2['bracketed'] else '*'}")
            print(f"# gap {o1} - {o2}: " + "  ".join(parts))


def edge(path):
    """One more quarter-decade lr past the edge for each (opt, B, schedule) whose 3-seed optimum is at a grid edge."""
    sg = sigma()
    rows = []
    for p in sorted(glob.glob(os.path.join(RES, "radius_K_runs*.jsonl"))):
        for line in open(p):
            d = json.loads(line)
            if d.get("knobs", {}).get("N") == N0:
                d.setdefault("beta1", 0.9)
                rows.append(d)
    out = []
    for sc in SCHED:
        tt = ms.tune([r for r in rows if r["knobs"]["schedule"] == sc])
        for (op, _, B), t in tt.items():
            if t["bracketed"]:
                continue
            lrs = sorted(t["grid"])
            k = round(4 * math.log10(t["lr"])) + (-1 if t["lr"] == lrs[0] else 1)
            for kk in (k, k - 1 if t["lr"] == lrs[0] else k + 1):          # two points past the edge
                l = rd.snap(10 ** (kk / 4))
                for s in (0, 1, 2):
                    out.append(dict(opt=op, B=B, m=m_, a=a_, beta=b_, lr=l, seed=s, N=N0, T_ref=N0 // 16,
                                    loss_kind="quad", quad_sigma=sg, schedule=sc))
    with open(path, "w") as f:
        for c in out:
            f.write(json.dumps(c) + "\n")
    print(f"edge: {len(out)} cells")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "edge":
        edge(sys.argv[2])
        sys.exit()
    if mode == "calibrate":
        calibrate()
    elif mode == "probe":
        probe(sys.argv[2])
    elif mode == "cells":
        cells(sys.argv[2], sys.argv[3])
    else:
        summary(sys.argv[2])

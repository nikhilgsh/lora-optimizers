"""Model-free persistent-signal profile vs τ from mean gradients at several checkpoints of one polon run.

Per selected side s at the basis checkpoint (step 4500):
  rows x_b (A: Bᵀ G_b, r x d_in; B side: A G_bᵀ, r x d_out), T_s = mean_b x_bᵀ x_b on batches [0, n_basis) -> V (desc).
  τ_j = mean_b ‖x_b v_j‖² on the measurement batches at step 4500 (out of sample).
Fixed coordinates for every checkpoint t: y_{t,b} = Q_rᵀ G_{t,b} V on the d-side basis V and the r-side orthonormal
  basis Q_r of the step-4500 factor (A side: Q_r = orth(B_4500), d_out x r; B side: Q_r = orth(A_4500ᵀ), d_in x r),
  so a direction's coordinates mean the same thing at every checkpoint.
Measurement batches [n_basis, n_basis + 2 n_h), halves h1, h2 (same batches at every checkpoint).
  m_{t,h} = mean over half h of y_{t,b} (r x d);  C_j(t,t') = ½ Σ_r [m_{t,h1}·m_{t',h2} + m_{t,h2}·m_{t',h1}]_j:
  unbiased for ‖E ḡ_t‖² (t = t', includes the noise-floor restoring gradient) and E ḡ_t·E ḡ_t' (t ≠ t': the floor
  displacements at checkpoints ≥ 1500 steps apart are independent, so it is the persistent signal only).
  n_j(t) = per-batch noise variance along j from the within-half spread.
Also at step 4500, the cross-half s2_j in the optimizer's own factor rows (check vs results/head_xf/dir_*.json s2dir_xf).
# SPLIT: basis [0, n_basis) at step 4500; τ, means and noise on the disjoint measurement batches; halves disjoint
usage: python ckpt_signal.py <out.json> [--layers 5,11] [--n_basis 48] [--n_h 48] [--max_pairs N] [--steps 2000,4500,7000,8500]
"""
import argparse
import json
import re
import time

import numpy as np
import torch

from lora_playground.checkpoint import read_checkpoint
from lora_playground.metric_score import LoraLLMNet

torch.backends.cuda.matmul.allow_tf32 = False
f64 = torch.float64
ROOT = "/mnt/ceph/users/nghosh/lora_ckpt/polon_seed1/polon/ckpt_step{}"
MODS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--layers", default="5,11")
ap.add_argument("--n_basis", type=int, default=48)
ap.add_argument("--n_h", type=int, default=48)
ap.add_argument("--max_pairs", type=int, default=0)
ap.add_argument("--steps", default="2000,4500,7000,8500")
a = ap.parse_args()
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
steps = [int(x) for x in a.steps.split(",")]
assert 4500 in steps
NB0, NH = a.n_basis, a.n_h
MEAS = list(range(NB0, NB0 + 2 * NH))

net = LoraLLMNet(ROOT.format(4500), n_batches=1, n_noise=NB0 + 2 * NH)
names = net.names
layers = [int(x) for x in a.layers.split(",")]
pairs = [n for n in names if int(re.search(r"layers\.(\d+)", n).group(1)) in layers and n.split(".")[-1] in MODS]
if a.max_pairs:
    pairs = pairs[:a.max_pairs]
sel = [(n, s) for n in pairs for s in "AB"]
r = net.fac[names[0]][1].shape[0]
log(f"{len(sel)} sides, r {r}, steps {steps}")


def load_fac(step):
    ck = read_checkpoint(ROOT.format(step), adapter_in_memory=True)
    meta_step = int(ck["meta"]["step"]) if "meta" in ck else step
    fac = {}
    for k, v in ck["adapter"].items():
        mm = re.search(r"(model\.layers\.\d+\.\w+\.\w+_proj)\.lora_A\.weight$", k)
        if mm:
            fac[mm.group(1)] = (ck["adapter"][k.replace("lora_A", "lora_B")].float().to(net.dev), v.float().to(net.dev))
    assert set(fac) == set(names)
    return fac, meta_step


def dense_grads(b):
    """Dense weight gradients G (d_out x d_in) of the selected pairs on noise batch b at net's current factors."""
    net.set_w()
    mbs = net.noise_batches[b]
    for c in mbs:
        h, lb = net.hidden(c)
        ce = torch.nn.functional.cross_entropy(net.model.lm_head(h).float(), lb, reduction="sum")
        (ce / (lb.numel() * len(mbs))).backward()
        del h, ce
    return {n: net.mods[n].weight.grad.detach().float() for n in pairs}


def factor_rows(G, n, s, fac):
    B, A = fac[n]
    return B.T @ G if s == "A" else A @ G.T


# ── basis at step 4500 ──
fac45 = net.fac
Qr = {}
for n in pairs:
    B, A = fac45[n]
    Qr[(n, "A")] = torch.linalg.qr(B)[0]            # d_out x r
    Qr[(n, "B")] = torch.linalg.qr(A.T)[0]          # d_in x r
M = {key: None for key in sel}
for b in range(NB0):
    G = dense_grads(b)
    for (n, s) in sel:
        x = factor_rows(G[n], n, s, fac45).double()
        M[(n, s)] = x.T @ x if M[(n, s)] is None else M[(n, s)].addmm_(x.T, x)
    if b % 16 == 15:
        log(f"basis batch {b + 1}/{NB0}")
V = {}
for key in sel:
    ev, U = torch.linalg.eigh(M[key] / NB0)
    V[key] = U.flip(1).float()
    M[key] = None
log("bases done")


def fixed_rows(G, n, s):
    return Qr[(n, s)].T @ G if s == "A" else Qr[(n, s)].T @ G.T


means, noise = {}, {}
fac_s2 = {}
tau = {}
for t in steps:
    fac, ms = (fac45, 4500) if t == 4500 else load_fac(t)
    assert ms == t, f"checkpoint step {ms} != {t}"
    net.fac = fac
    S1 = {key: [torch.zeros(r, V[key].shape[1], dtype=f64, device="cuda") for _ in range(2)] for key in sel}
    S2 = {key: [torch.zeros(V[key].shape[1], dtype=f64, device="cuda") for _ in range(2)] for key in sel}
    if t == 4500:
        F1 = {key: [torch.zeros(r, V[key].shape[1], dtype=f64, device="cuda") for _ in range(2)] for key in sel}
        TT = {key: torch.zeros(V[key].shape[1], dtype=f64, device="cuda") for key in sel}
    for i, b in enumerate(MEAS):
        h = 0 if i < NH else 1
        G = dense_grads(b)
        for key in sel:
            n, s = key
            p = (fixed_rows(G[n], n, s) @ V[key]).double()
            S1[key][h] += p
            S2[key][h] += (p * p).sum(0)
            if t == 4500:
                q = (factor_rows(G[n], n, s, fac) @ V[key]).double()
                F1[key][h] += q
                TT[key] += (q * q).sum(0)
        if i % 16 == 15:
            log(f"step {t}: measurement batch {i + 1}/{2 * NH}")
    for key in sel:
        m = [S1[key][h] / NH for h in range(2)]
        means[(t, key)] = [x.float().cpu() for x in m]
        # per-batch noise variance along j: within-half sample variance of the r-vector, summed over r
        var = sum(S2[key][h] / NH - (m[h] * m[h]).sum(0) for h in range(2)) / 2 * NH / (NH - 1)
        noise[(t, key)] = var.cpu().numpy()
        if t == 4500:
            mf = [F1[key][h] / NH for h in range(2)]
            fac_s2[key] = (mf[0] * mf[1]).sum(0).cpu().numpy()
            tau[key] = (TT[key] / (2 * NH)).cpu().numpy()
    del S1, S2
    log(f"step {t} done")

out = {"steps": steps, "n_basis": NB0, "n_h": NH, "r": r, "sides": {}}
for key in sel:
    n, s = key
    C = {}
    for i, t in enumerate(steps):
        for t2 in steps[i:]:
            m1, m2 = means[(t, key)], means[(t2, key)]
            C[f"{t}_{t2}"] = (0.5 * ((m1[0] * m2[1]).sum(0) + (m1[1] * m2[0]).sum(0))).double().numpy().tolist()
    out["sides"][f"{n}|{s}"] = {"name": n, "side": s, "d": int(V[key].shape[1]), "tau": tau[key].tolist(),
                                "noise": {str(t): noise[(t, key)].tolist() for t in steps},
                                "C": C, "fac_s2_4500": fac_s2[key].tolist()}
json.dump(out, open(a.out, "w"))
log(f"wrote {a.out}")
print("CKPT_SIGNAL_OK")

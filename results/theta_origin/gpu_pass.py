"""One GPU gradient pass at polon_seed1 step 4500: per-direction quantities of polon's applied d-side metric.

Per side (A rows x = BᵀG, r x d_in; B rows x = A Gᵀ, r x d_out; loader as results/ckpt_signal/atten.py):
  T1 = mean over noise batches [0, n) of xᵀx, T2 over [n, 2n) (disjoint). v_j, τ_j = eigh(T1).
  Polon's metric Q̂ = D^½ R̂ D^½, D = q̃/q_max (D^-½ = applied_metric.rdinv(q, δ)), R̂ = I + U(K−I)Uᵀ, (U, K) the
  stored int8 sketch (U re-orthonormalized by QR, as atten.py).
  w_j = D^-½ v_j;  yhead_j = w_jᵀ U K⁻¹ Uᵀ w_j;  ytail_j = ‖w_j‖² − ‖Uᵀw_j‖²;  y_j = v_jᵀ Q̂⁻¹ v_j (direct, as check)
  f_j = ‖Uᵀ w_j‖² / ‖w_j‖²;  invD_j = ‖w_j‖² = Σ_i v_ji² / D_i;  pr_j = 1 / (d Σ_i v_ji⁴)
  corr_j = Pearson corr over i of (v_ji², 1/q̃_i)
  kx_i = u_iᵀ D^-½ T2 D^-½ u_i (cross-fit of the stored K on fresh data, D units).
Saved: per-side dict of numpy arrays -> <out>.pt; T1, T2 fp32 -> <tdir>/<side>.pt for CPU reuse.
# SPLIT: eigenbasis from T1 [0, n); cross-fit kx from T2 [n, 2n), disjoint. y, f, invD use no T at all.
usage: python gpu_pass.py <out.pt> [--layers 5,11] [--n 48] [--max_pairs 0] [--tdir DIR]
"""
import argparse
import os
import re
import shlex
import time

import numpy as np
import torch

from lora_playground.applied_metric import rdinv
from lora_playground.checkpoint import read_checkpoint
from lora_playground.metric_score import LoraLLMNet

torch.backends.cuda.matmul.allow_tf32 = False
f64 = torch.float64
CK = "/mnt/ceph/users/nghosh/lora_ckpt/polon_seed1/polon/ckpt_step4500"
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--layers", default="5,11")
ap.add_argument("--n", type=int, default=48)
ap.add_argument("--max_pairs", type=int, default=0)
ap.add_argument("--tdir", default="")
a = ap.parse_args()
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

raw = read_checkpoint(CK)
ps, meta = raw["payload"]["pair_state"], raw["meta"]
toks = shlex.split(meta["cfg_snapshot"]["command"])
delta = float([toks[i + 1] for i, t in enumerate(toks[:-1]) if t == "--precond_delta"][-1])
net = LoraLLMNet(CK, n_batches=1, n_noise=2 * a.n)
names = net.names
layers = [int(x) for x in a.layers.split(",")]
pairs = [i for i, n in enumerate(names) if int(re.search(r"layers\.(\d+)", n).group(1)) in layers]
if a.max_pairs:
    pairs = pairs[:a.max_pairs]
sel = [(i, s) for i in pairs for s in "AB"]
log(f"{len(sel)} sides, delta {delta}, n {a.n}")


def dq8(qt, sc_, d):
    k = qt.shape[-1]
    return (qt.reshape(-1, 64, k).float() * sc_.float()[:, None, :]).reshape(-1, k)[:d]


M = {(key, h): None for key in sel for h in (0, 1)}
for b in range(2 * a.n):
    h = 0 if b < a.n else 1
    if b == a.n:
        for key in sel:
            M[(key, 0)] = M[(key, 0)].cpu()
        torch.cuda.empty_cache()
    net.set_w()
    for c in net.noise_batches[b]:
        hh, lb = net.hidden(c)
        ce = torch.nn.functional.cross_entropy(net.model.lm_head(hh).float(), lb, reduction="sum")
        (ce / (lb.numel() * len(net.noise_batches[b]))).backward()
        del hh, ce
    for (i, s) in sel:
        G = net.mods[names[i]].weight.grad.detach().float()
        B, A = net.fac[names[i]]
        x = (B.T @ G if s == "A" else A @ G.T).double()
        M[((i, s), h)] = x.T @ x if M[((i, s), h)] is None else M[((i, s), h)].addmm_(x.T, x)
    if b == 0 or b % 16 == 15:
        log(f"batch {b + 1}/{2 * a.n}")
del net
torch.cuda.empty_cache()

out = {"delta": delta, "ckpt": CK, "n": a.n, "sides": {}}
for (i, s) in sel:
    ts = time.time()
    T1, T2 = M[((i, s), 0)].cuda() / a.n, M[((i, s), 1)] / a.n
    M[((i, s), 0)] = M[((i, s), 1)] = None
    key = f"{names[i]}|{s}"
    if a.tdir:
        torch.save({"T1": T1.float().cpu(), "T2": T2.float().cpu()}, os.path.join(a.tdir, key.replace("|", "_") + ".pt"))
    d = T1.shape[0]
    st = ps[i]
    q = st["Q" if s == "A" else "P"].to("cuda", f64)
    U = dq8(st[f"lrUq_{s}"], st[f"lrUs_{s}"], d).to("cuda", f64)
    U, _ = torch.linalg.qr(U)
    K = st[f"lrK_{s}"].to("cuda", f64)
    Dm12 = rdinv(q, delta)                       # D^-1/2, D = (q + δ q_max)/q_max
    qt = q + delta * q.amax()
    tau, V = torch.linalg.eigh(T1)
    W = Dm12[:, None] * V                        # columns w_j
    UW = U.T @ W                                 # (k, d)
    yhead = (UW.pow(2) / K[:, None]).sum(0)
    nw = W.pow(2).sum(0)
    inU = UW.pow(2).sum(0)
    ytail = nw - inU
    Rinv = torch.eye(d, dtype=f64, device="cuda") + (U * (1 / K - 1)) @ U.T
    Yp = Dm12[:, None] * Rinv * Dm12[None, :]
    y = torch.einsum("ij,ik,kj->j", V, Yp, V)
    V2 = V.pow(2)
    pr = 1.0 / (d * V2.pow(2).sum(0))
    iq = 1.0 / qt
    a_ = V2 - V2.mean(0, keepdim=True); b_ = iq - iq.mean()
    corr = (a_ * b_[:, None]).sum(0) / (a_.pow(2).sum(0).sqrt() * b_.pow(2).sum().sqrt())
    kx = torch.einsum("ij,ik,kj->j", U, Dm12[:, None] * T2 * Dm12[None, :], U)
    diag1 = torch.diagonal(T1)
    r = {k_: v.cpu().numpy() for k_, v in dict(tau=tau, y=y, yhead=yhead, ytail=ytail, f=inU / nw, invD=nw, pr=pr,
                                                corr=corr, K=K, kx=kx, q=q, qt=qt, diagT1=diag1).items()}
    r["d"], r["k"] = d, int(K.numel())
    r["split_err"] = float(((yhead + ytail - y).abs() / y.abs()).max())
    out["sides"][key] = r
    del T1, T2, V, W, Yp, Rinv, V2, a_
    torch.cuda.empty_cache()
    log(f"{key} d={d} k={r['k']} split_err {r['split_err']:.1e} side time {time.time() - ts:.1f}s")
torch.save(out, a.out)
print("GPU_PASS_OK", len(out["sides"]))

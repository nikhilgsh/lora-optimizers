"""Attenuation baseline for the realized-gain slope (is polon flatter than T^-1, or is the measurement attenuated?).

At polon_seed1 step 4500, per side (A rows x = BᵀG, r x d_in; B rows x = A Gᵀ, r x d_out):
  T1 = mean_b x_bᵀ x_b over batches [0, n), T2 over [n, 2n) (disjoint). v_j, τ_j = eigen of T1.
  Slopes p of median y_j per log10(τ_j/τ̄) bin vs log τ (bins with >= 8 directions), for
    in1   : y = v_jᵀ T1^-1 v_j = 1/τ_j                       (sanity, must be -1)
    xf    : y = v_jᵀ (T2 + ε I)^-1 v_j, ε = 1e-6 tr(T2)/d   (perfect inverse, independent estimate: the baseline)
    polon : y = v_jᵀ Q̂^-1 v_j, Q̂ = D^1/2 R̂ D^1/2 from the checkpoint (D^-1/2 = rdinv(q, δ), R̂ = I + U(K-1)Uᵀ)
    polon_T2: polon on T2's eigenbasis (τ from T2), symmetric check
Eigenvalue inflation (does an estimator's head-vs-tail contrast exceed what fresh data supports?), in polon's
D-whitened coordinates W = D^-1/2 (·) D^-1/2 (the coordinates polon's sketch U, K live in):
  stored : polon's checkpoint sketch (U, K) vs cross-fit c_i = u_iᵀ W T2 W u_i  -> ratio_i = K_i / c_i
  fresh  : top-k eigenpairs (λ_i, w_i) of W T1 W refit on T1 vs c_i = w_iᵀ W T2 W w_i -> ratio_i = λ_i / c_i
  Each ratio profile is normalized by its median over ranks k/2..k (scale-free); reported: normalized ratio at the
  top 8 ranks (inflation of the head contrast; 1 = none).
# SPLIT: T1 batches [0, n) and T2 batches [n, 2n) disjoint
usage: python atten.py <out.json> [--layers 5,11] [--n 48]
"""
import argparse
import json
import re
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
a = ap.parse_args()
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

raw = read_checkpoint(CK)
ps, meta = raw["payload"]["pair_state"], raw["meta"]
import shlex
toks = shlex.split(meta["cfg_snapshot"]["command"])
delta = float([toks[i + 1] for i, t in enumerate(toks[:-1]) if t == "--precond_delta"][-1])
net = LoraLLMNet(CK, n_batches=1, n_noise=2 * a.n)
names = net.names
layers = [int(x) for x in a.layers.split(",")]
pairs = [i for i, n in enumerate(names) if int(re.search(r"layers\.(\d+)", n).group(1)) in layers]
if a.max_pairs:
    pairs = pairs[:a.max_pairs]
sel = [(i, s) for i in pairs for s in "AB"]
log(f"{len(sel)} sides, delta {delta}")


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
    if b % 16 == 15:
        log(f"batch {b + 1}/{2 * a.n}")

edges = np.array([-np.inf, -2, -1.5, -1, -0.5, 0, 0.5, 1, np.inf])


def slope(tau, y):
    ok = (tau > 0) & (y > 0)
    lt = np.log10(tau / tau[ok].mean()); b = np.digitize(lt, edges) - 1
    c, w = [], []
    for q in range(len(edges) - 1):
        s = ok & (b == q)
        if s.sum() >= 8:
            c.append(np.log10(np.median(tau[s]))); w.append(np.log10(np.median(y[s])))
    return float(np.polyfit(c, w, 1)[0]) if len(c) >= 3 else float("nan")


out = {}
for (i, s) in sel:
    T1, T2 = M[((i, s), 0)].cuda() / a.n, M[((i, s), 1)] / a.n
    M[((i, s), 0)] = M[((i, s), 1)] = None
    d = T1.shape[0]
    st = ps[i]
    q = st["Q" if s == "A" else "P"].to("cuda", f64)
    U = dq8(st[f"lrUq_{s}"], st[f"lrUs_{s}"], d).to("cuda", f64); U, _ = torch.linalg.qr(U)
    K = st[f"lrK_{s}"].to("cuda", f64)
    Dm12 = rdinv(q, delta)
    Rinv = torch.eye(d, dtype=f64, device="cuda") + (U * (1 / K - 1)) @ U.T
    Yp = Dm12[:, None] * Rinv * Dm12[None, :]
    r = {}
    for nm, Ta, Tb in (("T1", T1, T2), ("T2", T2, T1)):
        w, V = torch.linalg.eigh(Ta)
        tau = w.cpu().numpy()
        eps = 1e-6 * Tb.trace() / d
        Tbi = torch.linalg.inv(Tb + eps * torch.eye(d, dtype=f64, device="cuda"))
        yx = torch.einsum("ij,ik,kj->j", V, Tbi, V).cpu().numpy()
        yp = torch.einsum("ij,ik,kj->j", V, Yp, V).cpu().numpy()
        r[nm] = {"in": slope(tau, 1 / np.where(tau > 0, tau, np.nan)), "xf": slope(tau, yx), "polon": slope(tau, yp)}
    Wd = Dm12[:, None] * T2 * Dm12[None, :]
    kk = K.numel()
    c_st = torch.einsum("ij,ik,kj->j", U, Wd, U)
    ord_ = torch.argsort(K, descending=True)
    rs = (K[ord_] / c_st[ord_]).cpu().numpy()
    w1, V1 = torch.linalg.eigh(Dm12[:, None] * T1 * Dm12[None, :])
    lam, Wv = w1.flip(0)[:kk], V1.flip(1)[:, :kk]
    rf = (lam / torch.einsum("ij,ik,kj->j", Wv, Wd, Wv)).cpu().numpy()
    nrm = lambda x: x / np.median(x[kk // 2:])
    r["infl_stored_top8"] = float(np.median(nrm(rs)[:8])); r["infl_fresh_top8"] = float(np.median(nrm(rf)[:8]))
    r["infl_stored_profile"] = nrm(rs)[::max(1, kk // 16)].tolist(); r["infl_fresh_profile"] = nrm(rf)[::max(1, kk // 16)].tolist()
    del T1, T2, Wd, V1, Yp, Rinv
    torch.cuda.empty_cache()
    out[f"{names[i]}|{s}"] = r
    log(f"{names[i]}|{s} d={d}: in {r['T1']['in']:+.2f} xf {r['T1']['xf']:+.2f} polon {r['T1']['polon']:+.2f} | "
        f"on T2: xf {r['T2']['xf']:+.2f} polon {r['T2']['polon']:+.2f}")
json.dump(out, open(a.out, "w"))
v = lambda k1, k2: np.array([o[k1][k2] for o in out.values()])
print("Columns: y definition | median slope p over sides (y ∝ τ^p, τ and v from T1) | q10 | q90")
for k in ("in", "xf", "polon"):
    x = v("T1", k); print(f"  {k:6s} | {np.nanmedian(x):+.2f} | {np.nanquantile(x, .1):+.2f} | {np.nanquantile(x, .9):+.2f}")
for k in ("infl_stored_top8", "infl_fresh_top8"):
    x = np.array([o[k] for o in out.values()]); print(f"  {k} | {np.median(x):.2f} | {np.quantile(x, .1):.2f} | {np.quantile(x, .9):.2f}")
print("ATTEN_OK")

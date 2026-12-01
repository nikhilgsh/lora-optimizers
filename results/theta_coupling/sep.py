"""Link (Sep): whole-network noise loss tr f(M) against the pinched per-side Σ_s tr f(M_ss), on the step-4500 polon state.

Noise loss (Fisher identity, continuum Lemma 2 of nonmyopic_metric.md): L ∝ tr f(M), f(μ) = μ² φ(2μS). Absorbing 2S
into the preconditioner, M̃ = P̃^{1/2} G P̃^{1/2} has eigenvalues z = 2μS, and tr f ∝ Σ z² φ(z).
Per side s (rows x: A is r x d_in, Bᵀ is r x d_out), the family metric is the step's linear preconditioner
    P_s(θ) = c_s(θ) · (R̄_s^{-1/2} ⊗ Y_s(θ)),   Y_s(θ) = (T_s + θ I)^{-1},   T_s = E_b[x_bᵀ x_b] (raw noise batches),
    R̄_s = Cov_b[x_b Y_s(θ₀)^{1/2}] (linR r-side whitener, held at θ₀), c_s(θ) = s / ‖W_s(θ)‖ (merged-Fro scale at lr η,
    ‖W_s(θ)‖² = E_b ‖R̄^{-1/2} x_b Y_s(θ)‖²_F), and 2S_s = c_s T_run / η (the whole-run step-norm sum, as p1_gate's S).
Basis per side: u_{aj} = e_a ⊗ v_j with e_a eigenvectors of R̄^{-1/2} (ρ_a) and v_j of T (t_j). It diagonalizes P_s(θ)
for every θ: p̃_{aj}(θ) = (T_run/η)(s/‖W(θ)‖) ρ_a / (t_j + θ). K_side directions per side are chosen with the
Fisher-predicted z_{aj} = p̃_{aj} N_tok E[(e_aᵀ x v_j)²] log-spaced over [zlo, zhi].
G restricted to the basis: H_K[i, k] = u_iᵀ G u_k, columns from nlalib NetworkGN.gn_into_grad (exact JVP + VJP, fp64
accumulation) on the eval contexts, `params` = the LoRA factors of the selected pairs only. This process computes
the columns k ≡ slice (mod n_slice); sep_combine.py assembles and reads out.
usage: python sep.py <ckpt> <out_prefix> --slice 0 --n_slice 4
"""
import argparse
import json
import math
import os
import re
import shlex
import time

import numpy as np
import torch

from lora_playground.checkpoint import read_checkpoint
from lora_playground.metric_score import LoraLLMNet, psd_pow
from lora_playground.optim import merged_fro_step

torch.backends.cuda.matmul.allow_tf32 = False
f64 = torch.float64
N_TOK = 23456
T_RUN = 9000

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("out")
ap.add_argument("--pairs", default="5:up_proj,11:up_proj")
ap.add_argument("--k_side", type=int, default=64)
ap.add_argument("--zlo", type=float, default=0.05)
ap.add_argument("--zhi", type=float, default=20.0)
ap.add_argument("--n_noise", type=int, default=64)
ap.add_argument("--eval_batches", type=int, default=3)
ap.add_argument("--slice", type=int, default=0)
ap.add_argument("--n_slice", type=int, default=1)
ap.add_argument("--gate_json", default="/mnt/home/nghosh/lora/results/theta0_gate/s4500_L5_11.json")
a = ap.parse_args()
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

meta = read_checkpoint(a.ckpt)["meta"]
step = int(meta["step"])
toks = shlex.split(meta["cfg_snapshot"]["command"])
flag = lambda f: [toks[i + 1] for i, t in enumerate(toks[:-1]) if t == f][-1]
lr = float(flag("--lr"))
assert int(flag("--max_steps")) == T_RUN
eta = 1.0 - step / T_RUN
lr_eff = lr * eta

net = LoraLLMNet(a.ckpt, n_batches=a.eval_batches, n_noise=a.n_noise)
names = net.names
r = net.fac[names[0]][1].shape[0]
want = [(int(p.split(":")[0]), p.split(":")[1]) for p in a.pairs.split(",")]
pidx = [i for i, n in enumerate(names)
        if (int(re.search(r"layers\.(\d+)", n).group(1)), n.split(".")[-1]) in want]
assert len(pidx) == len(want), pidx
sides = [(i, s) for i in pidx for s in "AB"]
gate = json.load(open(a.gate_json))["per_side"]
theta0 = {key: gate[f"{key[0]}{key[1]}"]["theta0"] for key in sides}
log(f"step {step} eta {eta:.3f}; pairs {[names[i] for i in pidx]}; θ₀ {theta0}")

rows = lambda g, i, s: (g[names[i]][1] if s == "A" else g[names[i]][0].T)

BASIS = f"{a.out}_basis.pt"
if a.slice == 0 and not os.path.exists(BASIS):
    # ── noise pass: T_s and the raw rows (CPU) ──
    X = {key: [] for key in sides}
    T = {key: None for key in sides}
    for b in range(a.n_noise):
        g = net.noise_grad(b)
        for key in sides:
            x = rows(g, *key).double()
            T[key] = x.T @ x if T[key] is None else T[key].addmm_(x.T, x)
            X[key].append(x.float().cpu())
        del g
    log(f"noise pass {a.n_noise} batches")

    info, basis = {}, {}
    for key in sides:
        Tm = T[key] / a.n_noise
        t, V = torch.linalg.eigh(Tm)
        t = t.clamp_min(0)
        th = theta0[key]
        lam = 1.0 / (t + th)                                                  # Y(θ₀) eigenvalues
        C = [(x.cuda().double() @ V) for x in X[key]]                         # r x d coefficients on v_j
        zb = [c * lam.sqrt() for c in C]                                      # rows of x Y^{1/2} in the v basis
        zbar = sum(zb) / len(zb)
        Rb = sum(z @ z.T for z in zb) / len(zb) - zbar @ zbar.T
        Rb = Rb * len(zb) / (len(zb) - 1)
        Ri = psd_pow(Rb, -0.5)
        rho, E = torch.linalg.eigh(Ri)
        tau = sum((E.T @ c) ** 2 for c in C) / len(C)                         # r x d: E[(e_aᵀ x v_j)²]
        w_j = (rho[:, None] ** 2 * tau).sum(0)                                # ‖W(θ)‖² = Σ_j w_j / (t_j + θ)²
        basis[key] = (E, V, rho, t, Ri, lam)
        info[key] = {"t": t.cpu().numpy(), "rho": rho.cpu().numpy(), "tau": tau, "w_j": w_j.cpu().numpy(), "th0": th}
        del C, zb
    log("bases built")

    # merged-Fro magnitude s per pair (median over batches) with the family metric at θ₀
    s_pair = {}
    for i in pidx:
        B, A = net.fac[names[i]]
        ss = []
        for b in range(a.n_noise):
            W = {}
            for s in "AB":
                E, V, rho, t, Ri, lam = basis[(i, s)]
                x = X[(i, s)][b].cuda().double()
                W[s] = (Ri @ ((x @ V) * lam) @ V.T).float()                   # R̄^{-1/2} x Y(θ₀), rows
            _, _, s_, _ = merged_fro_step(A[None], B[None], W["A"][None], W["B"].T[None], lr_eff)
            ss.append(float(s_.reshape(-1)[0]))
        s_pair[i] = float(np.median(ss))
    del X

    sel, ptil0 = [], []
    for key in sides:
        i, s = key
        E, V, rho, t, Ri, lam = basis[key]
        nW = math.sqrt(float((info[key]["w_j"] * (1.0 / (info[key]["t"] + info[key]["th0"])) ** 2).sum()))
        pt = (T_RUN / eta) * (s_pair[i] / nW) * rho[:, None] * lam[None, :]   # r x d: p̃_{aj}(θ₀)
        zp = (pt * N_TOK * info[key]["tau"]).cpu().numpy()
        lz = np.log(np.maximum(zp, 1e-300)).ravel()
        order = np.argsort(lz)
        taken = set()
        for target in np.linspace(math.log(a.zlo), math.log(a.zhi), a.k_side):
            pos = np.searchsorted(lz[order], target)
            for dlt in range(0, len(order)):                                  # nearest untaken candidate
                cands = [p for p in (pos - dlt, pos + dlt) if 0 <= p < len(order) and order[p] not in taken]
                if cands:
                    p = min(cands, key=lambda p: abs(lz[order[p]] - target))
                    taken.add(order[p])
                    break
        for flat in sorted(taken, key=lambda f: lz[f]):
            aa, jj = divmod(int(flat), zp.shape[1])
            sel.append((key, aa, jj))
            ptil0.append(float(pt[aa, jj]))
        info[key]["nW0"] = nW
        log(f"side {names[i]}.{s}: d {V.shape[0]}; s {s_pair[i]:.4e}; ‖W(θ₀)‖ {nW:.4e}; z_pred of selected "
            f"{np.exp(lz[sorted(taken, key=lambda f: lz[f])][[0, -1]])}")
    K = len(sel)
    vec_e = torch.stack([basis[key][0][:, aa] for key, aa, _ in sel]).float().cpu()
    vec_v = [basis[key][1][:, jj].float().cpu() for key, _, jj in sel]
    shared = {"sel": [(sides.index(key), aa, jj) for key, aa, jj in sel], "ptil0": ptil0, "vec_e": vec_e, "vec_v": vec_v,
              "rho_sel": [float(info[key]["rho"][aa]) for key, aa, _ in sel],
              "t_sel": [float(info[key]["t"][jj]) for key, _, jj in sel],
              "s_side": [s_pair[key[0]] for key in sides], "nW0": [info[key]["nW0"] for key in sides],
              "th0": [info[key]["th0"] for key in sides],
              "t_q": [info[key]["t"] for key in sides], "w_q": [info[key]["w_j"] for key in sides]}
    torch.save(shared, BASIS + ".tmp")
    os.replace(BASIS + ".tmp", BASIS)
    log(f"basis saved: {BASIS}")
else:
    while not os.path.exists(BASIS):
        time.sleep(10)
    time.sleep(2)
    shared = torch.load(BASIS, weights_only=False)
    log(f"basis loaded: {BASIS}")
sel = [(sides[q], aa, jj) for q, aa, jj in shared["sel"]]
K = len(sel)
E_sel = shared["vec_e"].to("cuda", f64)
V_sel = [v.to("cuda", f64) for v in shared["vec_v"]]

# ── G columns through nlalib NetworkGN ──
from nlalib.curvature import curvature_operator  # noqa: E402

from lora_playground.metric_score_full import _FactorLoRA  # noqa: E402
from lora_playground.precond_sharpness import _hf_forward, split_contexts  # noqa: E402

wrap = _FactorLoRA(net)
ctx, masks = split_contexts(net.eval_batches, 10 ** 9, net.dev)
pnames = [f"{fs}.{i}" for i in pidx for fs in ("A", "B")]
gn = curvature_operator("gn", wrap, ctx, None, chunk=1, params=set(pnames), forward=_hf_forward, mask=masks)
off = {n: (int(gn.offsets[k]), gn.numel[k], gn.plist[k].shape) for k, n in enumerate(gn.names)}
log(f"NetworkGN on {len(ctx)} contexts, d = {gn.d}, nbar = {gn.nbar:.1f}")


def flat_of(k):
    (i, s), aa, jj = sel[k]
    v = torch.zeros(gn.d, dtype=gn.dtype, device=gn.device)
    rw = torch.outer(E_sel[k], V_sel[k])                                  # r x d rows
    at, m, shp = off[f"{s}.{i}"]
    v[at:at + m] = (rw if s == "A" else rw.T).reshape(-1).to(gn.dtype)
    return v


def coeffs(g):
    """u_iᵀ g = e_iᵀ X_side v_i for every basis vector i."""
    out = np.zeros(K)
    X = {}
    for key in sides:
        i, s = key
        at, m, shp = off[f"{s}.{i}"]
        x = g[at:at + m].reshape(shp).double()
        X[key] = x if s == "A" else x.T
    for k, (key, aa, jj) in enumerate(sel):
        out[k] = (E_sel[k] @ X[key] @ V_sel[k]).item()
    return out



for n in net.names:
    net.mods[n].weight.requires_grad_(False)
ksd = a.k_side
bitrev = lambda j, nb: int(format(j, f"0{nb}b")[::-1], 2)
nbits = max(1, (ksd // a.n_slice - 1).bit_length())
mine = sorted([k for k in range(K) if k % a.n_slice == a.slice],          # interleave sides, spread z early
              key=lambda k: (bitrev((k % ksd) // a.n_slice, nbits), k // ksd))
cols = np.zeros((K, len(mine)))
acc = torch.zeros(gn.d, dtype=f64, device=gn.device)
for c, k in enumerate(mine):
    tk = time.time()
    g = gn.gn_into_grad(flat_of(k), fused=True, acc=acc)
    cols[:, c] = coeffs(g)
    log(f"column {c + 1}/{len(mine)} (k={k}, {time.time() - tk:.0f}s): diag {cols[k, c]:.4e}")
    if c % 8 == 7 or c + 1 == len(mine):
        np.savez(f"{a.out}_slice{a.slice}.npz", cols=cols[:, :c + 1], mine=np.array(mine[:c + 1]),
                 side=np.array([q for q, _, _ in shared["sel"]]), aa=np.array([x[1] for x in shared["sel"]]),
                 jj=np.array([x[2] for x in shared["sel"]]), ptil0=np.array(shared["ptil0"]),
                 rho_sel=np.array(shared["rho_sel"]), t_sel=np.array(shared["t_sel"]),
                 s_side=np.array(shared["s_side"]), nW0=np.array(shared["nW0"]), th0=np.array(shared["th0"]),
                 eta=eta, side_names=np.array([f"{names[i]}.{s}" for i, s in sides]),
                 **{f"t_{q}": np.asarray(shared["t_q"][q]) for q in range(len(sides))},
                 **{f"w_{q}": np.asarray(shared["w_q"][q]) for q in range(len(sides))})
log("SEP_SLICE_OK")

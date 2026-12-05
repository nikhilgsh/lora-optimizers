"""Cross-fit head-band curvature scale m_head and persistent signal b_head at a polon state (θ model's δ-ablation input).

Per selected side s (rows x: A is r x d_in, Bᵀ is r x d_out), batch conventions of results/theta0_gate/p1_gate.py:
  T_s = E_b[x_bᵀ x_b] on noise batches [0, n_basis) -> eigenvectors v_j (descending).
  τ_j = v_jᵀ T v_j on [n_basis, n_basis + n_tau) (out of sample). θ₀ as p1_gate (in-sample trace, polon's s_p).
  Head: τ_j ≥ 9 θ₀. Band (calibration against the gate): θ₀/2 ≤ τ_j ≤ 2 θ₀.
  Δ_k = polon's linearized noise step (Scorer linR, as p1_gate) from batches [n_basis, n_basis + n_k).
  marginal κ_j = Σ_k ⟨(GΔ_k)_s v_j, Δ_k,s v_j⟩ / Σ_k ‖Δ_k,s v_j‖², G = exact whole-network GN (nlalib NetworkGN via
  msf.NlaGN, gn_into_grad) on the eval contexts (eval_seed loader, asserted disjoint from every noise batch).
  m_j = κ_j / (τ_j / c_T), c_T = r / N_tok (own-side Fisher).
  b on a FRESH set [n_basis + n_tau, n_basis + n_tau + n_b): per direction p_b = x_b v_j (r-vector),
  ḡ_j = mean_b p_b, sig = ‖ḡ_j‖², tau' = mean_b ‖p_b‖², n_j = (tau' - sig) n/(n-1), s2_j = sig - n_j/n
  (metric_score_full.side_basis); b = Σ s2 / Σ n pooled over the head. Same statistic also on [0, n_basis) (in sample,
  the basis batches) and on [n_basis, n_basis + n_tau) (the head-selecting batches) for comparison.
# SPLIT: basis [0,n_basis); τ, head selection, Δ samples [n_basis, n_basis+n_tau); b cross-fit [n_basis+n_tau, +n_b); GN eval contexts disjoint (asserted)
usage: python head_xf.py <ckpt> <out_prefix> --modules attn|mlp [--layers 5,11] [--n_k 12] [--max_pairs N]
"""
import argparse
import hashlib
import json
import math
import re
import shlex
import time

import numpy as np
import torch

from lora_playground import metric_score_full as msf
from lora_playground.applied_metric import rdinv
from lora_playground.checkpoint import read_checkpoint
from lora_playground.metric_score import LoraLLMNet, Metric, Scorer
from lora_playground.optim import merged_fro_step

torch.backends.cuda.matmul.allow_tf32 = False
f64 = torch.float64
GAMMA = 0.5772156649
N_TOK = 23456
T_RUN = 9000
MODS = {"attn": ("q_proj", "k_proj", "v_proj", "o_proj"), "mlp": ("gate_proj", "up_proj", "down_proj")}

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("out")
ap.add_argument("--modules", choices=list(MODS), required=True)
ap.add_argument("--layers", default="5,11")
ap.add_argument("--n_basis", type=int, default=48)
ap.add_argument("--n_tau", type=int, default=48)
ap.add_argument("--n_b", type=int, default=96)
ap.add_argument("--n_k", type=int, default=12)
ap.add_argument("--n_sub", type=int, default=16, help="head directions per side in the 16-sample summary")
ap.add_argument("--eval_batches", type=int, default=3)
ap.add_argument("--max_pairs", type=int, default=0)
ap.add_argument("--per_dir", action="store_true", help="also store per-direction cross-fit s2_j, n_j and τ_j")
a = ap.parse_args()
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

raw = read_checkpoint(a.ckpt)
ps, meta = raw["payload"]["pair_state"], raw["meta"]
step = int(meta["step"])
toks = shlex.split(meta["cfg_snapshot"]["command"])
flag = lambda f: [toks[i + 1] for i, t in enumerate(toks[:-1]) if t == f][-1]
lr, max_steps = float(flag("--lr")), int(flag("--max_steps"))
delta = float(flag("--precond_delta"))
assert flag("--optimizer") == "kl-lowrank-polar-lora" and flag("--precond") == "one-sided"
assert max_steps == T_RUN
eta = 1.0 - step / max_steps
lr_eff = lr * eta
log(f"ckpt {a.ckpt} step {step} lr {lr} eta {eta:.3f} delta {delta}")


def dq8(qt, sc_, d):
    k = qt.shape[-1]
    return (qt.reshape(-1, 64, k).float() * sc_.float()[:, None, :]).reshape(-1, k)[:d]


NB0, NB1, NB2 = a.n_basis, a.n_basis + a.n_tau, a.n_basis + a.n_tau + a.n_b
net = LoraLLMNet(a.ckpt, n_batches=a.eval_batches, n_noise=NB2)
names = net.names
r = net.fac[names[0]][1].shape[0]


def row_hashes(mbs):
    out = set()
    for c in mbs:
        for row in c["input_ids"]:
            out.add(hashlib.sha1(row.cpu().numpy().tobytes()).hexdigest())
    return out


h_eval = row_hashes(net.eval_batches)
h_noise = row_hashes([c for bb in net.noise_batches for c in bb])
n_ov = len(h_eval & h_noise)
assert n_ov == 0, f"{n_ov} eval rows coincide with noise rows"
log(f"disjointness: {len(h_eval)} eval rows vs {len(h_noise)} noise rows, overlap {n_ov}")

metrics = {}
for i in range(len(names)):
    st = ps[i]
    for s in "AB":
        q = st["Q" if s == "A" else "P"].to("cuda", torch.float32)
        d = q.shape[0]
        U = dq8(st[f"lrUq_{s}"], st[f"lrUs_{s}"], d).cuda()
        K = st[f"lrK_{s}"].cuda().float()
        metrics[(i, s)] = Metric(rdinv(q, delta), U, K)
layers = [int(x) for x in a.layers.split(",")]
pairs = [i for i, n in enumerate(names) if int(re.search(r"layers\.(\d+)", n).group(1)) in layers
         and n.split(".")[-1] in MODS[a.modules]]
if a.max_pairs:
    pairs = pairs[:a.max_pairs]
sel = [(i, s) for i in pairs for s in "AB"]
log(f"{len(sel)} sides selected ({a.modules}, layers {layers})")

# ── pass 1: scorer on [0, NB1) (as p1_gate), basis moment on [0, NB0); held-out rows of the selected pairs on CPU ──
sc = Scorer(net, {"polon": metrics}, lr_eff, kinds=("linR",), rules=["polon"])
Mb = {key: None for key in sel}
held = {}
for b in range(NB2):
    gb = net.noise_grad(b)
    if b < NB1:
        sc.accumulate(b, gb)
    if b < NB0:
        for (i, s) in sel:
            x = sc.side_rows(gb, names[i])[s].double()
            Mb[(i, s)] = x.T @ x if Mb[(i, s)] is None else Mb[(i, s)].addmm_(x.T, x)
    held[b] = {names[i]: (gb[names[i]][0].cpu(), gb[names[i]][1].cpu()) for i in pairs}
    if b % 16 == 15:
        log(f"noise batch {b + 1}/{NB2}")
sc.finalize()

basis, tr_in = {}, {}
for key in sel:
    M = Mb[key] / NB0
    ev, V = torch.linalg.eigh(M)
    basis[key] = V.flip(1).float()
    tr_in[key] = M.trace().item()
    Mb[key] = None
log("bases done")

# per-direction first/second moments of the projected rows, per batch set
SETS = {"in": (0, NB0), "tau": (NB0, NB1), "xf": (NB1, NB2), "xf1": (NB1, NB1 + a.n_b // 2), "xf2": (NB1 + a.n_b // 2, NB2)}
mom = {key: {k: [torch.zeros(r, basis[key].shape[1], dtype=f64, device="cuda"),
                 torch.zeros(basis[key].shape[1], dtype=f64, device="cuda")] for k in SETS} for key in sel}
for b in range(NB2):
    gb = {n: (held[b][n][0].cuda(), held[b][n][1].cuda()) for n in held[b]}
    for (i, s) in sel:
        p = (Scorer.side_rows(gb, names[i])[s].float() @ basis[(i, s)]).double()      # r x d
        p2 = (p * p).sum(0)
        for k, (lo, hi) in SETS.items():
            if lo <= b < hi:
                mom[(i, s)][k][0] += p
                mom[(i, s)][k][1] += p2
del held


def stats(key, k):
    lo, hi = SETS[k]
    n = hi - lo
    S1, S2 = mom[key][k]
    gbar = S1 / n
    sig = (gbar ** 2).sum(0)
    tau_ = S2 / n
    nj = (tau_ - sig) * n / (n - 1)
    s2 = sig - nj / n
    return tau_.cpu().numpy(), nj.cpu().numpy(), s2.cpu().numpy()


# s_p per pair and θ₀ (p1_gate)
cT = r / N_TOK
side, sel_idx = {}, {}
for i in pairs:
    n = names[i]
    B, A = net.fac[n]
    WA = sc.direction("polon", "polar", i, "A", ps[i]["m_A"].cuda().float())
    WBt = sc.direction("polon", "polar", i, "B", ps[i]["m_B"].cuda().float().T)
    _, _, s_, _ = merged_fro_step(A[None], B[None], WA[None], WBt.T[None], lr_eff)
    s_p = float(s_.reshape(-1)[0])
    for s in "AB":
        key = (i, s)
        d = basis[key].shape[0]
        S = s_p * T_RUN / (2 * eta)
        th0 = cT / S * math.sqrt(msf.NU * tr_in[key] / (math.log(d) + GAMMA))
        tau, _, _ = stats(key, "tau")
        head = np.where(tau >= 9 * th0)[0]
        band = np.where((tau >= th0 / 2) & (tau <= 2 * th0))[0]
        side[key] = {"name": n, "module": n.split(".")[-1], "side": s, "d": d, "s_p": s_p, "theta0": th0,
                     "trace_in": tr_in[key], "n_head": int(len(head)), "n_band": int(len(band))}
        sel_idx[key] = (head, band)
log("head sizes: " + ", ".join(f"{side[k]['module']}{k[1]}{k[0]}:{side[k]['n_head']}" for k in sel))

# ── κ samples: one exact GN product per noise step serves every side and direction ──
gn = msf.NlaGN(net)
log(f"NlaGN on {len(gn.gn.x)} eval contexts")
acc_a = {key: torch.zeros(basis[key].shape[1], dtype=f64, device="cuda") for key in sel}
acc_m = {key: torch.zeros_like(acc_a[key]) for key in sel}
acc_m_k = {key: [] for key in sel}
acc_a_k = {key: [] for key in sel}
for kb in range(a.n_k):
    tk = time.time()
    b = NB0 + kb
    D, _ = sc.step(sc.zeta(net.noise_grad(b)), "polon", "linR")
    GD = gn.apply(D)
    torch.cuda.synchronize()
    for (i, s) in sel:
        n = names[i]
        V = basis[(i, s)]
        pD = (sc.side_rows(D, n)[s].float() @ V).double()
        pG = (sc.side_rows(GD, n)[s].float() @ V).double()
        aa, mm = (pD * pD).sum(0), (pD * pG).sum(0)
        acc_a[(i, s)] += aa
        acc_m[(i, s)] += mm
        acc_a_k[(i, s)].append(aa.cpu().numpy())
        acc_m_k[(i, s)].append(mm.cpu().numpy())
    del D, GD
    log(f"kappa sample {kb + 1}/{a.n_k} ({time.time() - tk:.1f}s)")

    # ── summary (rewritten after every sample, so the first side's numbers exist early) ──
    per = {}
    for key in sel:
        head, band = sel_idx[key]
        tau, _, _ = stats(key, "tau")
        km = (acc_m[key] / acc_a[key]).cpu().numpy()
        m = km * cT / np.maximum(tau, 1e-300)
        Ak = np.array(acc_a_k[key]); Mk = np.array(acc_m_k[key])
        h = len(Ak) // 2
        m1 = Mk[:h].sum(0) / Ak[:h].sum(0) * cT / tau if h else np.full_like(m, np.nan)
        m2 = Mk[h:].sum(0) / Ak[h:].sum(0) * cT / tau if h else np.full_like(m, np.nan)
        sub = head[np.unique(np.round(np.linspace(0, len(head) - 1, min(a.n_sub, len(head)))).astype(int))] \
            if len(head) else head
        rec = dict(side[key])
        rec.update({"head_idx": head.tolist(), "band_idx": band.tolist(), "sub_idx": sub.tolist(),
                    "tau_head": tau[head].tolist(), "m_head": m[head].tolist(), "m_head_h1": m1[head].tolist(),
                    "m_head_h2": m2[head].tolist(), "m_band": m[band].tolist(),
                    "step_energy_head": acc_a[key].cpu().numpy()[head].tolist()})
        for k in SETS:
            _, nj, s2 = stats(key, k)
            rec[f"b_{k}"] = float(s2[head].sum() / nj[head].sum()) if len(head) else float("nan")
            rec[f"s2_{k}"] = float(s2[head].sum()); rec[f"n_{k}"] = float(nj[head].sum())
            if a.per_dir and k in ("xf", "xf1", "xf2"):        # per-direction cross-fit SNR profile (all d dirs)
                rec[f"s2dir_{k}"] = s2.tolist(); rec[f"ndir_{k}"] = nj.tolist()
        if a.per_dir:
            rec["tau_dir"] = tau.tolist()                        # out-of-sample τ_j on the 'tau' set, basis order
        if len(head):
            rec["m_head_med"] = float(np.median(m[head]))
            rec["m_head_harm"] = float(len(head) / np.sum(1.0 / m[head]))
            rec["m_sub_med"] = float(np.median(m[sub]))
            rec["m_head_neg_frac"] = float((m[head] <= 0).mean())
            if h:
                rec["m_head_halves_ratio_med"] = float(np.median(m1[head] / m2[head]))
        if len(band):
            rec["m_band_med"] = float(np.median(m[band]))
        per[f"{key[0]}{key[1]}"] = rec
    json.dump({"ckpt": a.ckpt, "step": step, "lr": lr, "eta": eta, "c_T": cT, "nu": msf.NU, "n_k_done": kb + 1,
               "args": vars(a), "sets": SETS, "per_side": per}, open(a.out + ".json", "w"), indent=1)
    if kb == 0 or kb == a.n_k - 1:
        for kk, v in per.items():
            log(f"  {kk} {v['module']}: n_head {v['n_head']} m_head med {v.get('m_head_med', float('nan')):.2f} "
                f"harm {v.get('m_head_harm', float('nan')):.2f} sub16 {v.get('m_sub_med', float('nan')):.2f} | "
                f"m_band med {v.get('m_band_med', float('nan')):.2f} | b in {v['b_in']:.3e} tau {v['b_tau']:.3e} "
                f"xf {v['b_xf']:.3e} (halves {v['b_xf1']:.3e}, {v['b_xf2']:.3e})")
log("HEAD_XF_OK")

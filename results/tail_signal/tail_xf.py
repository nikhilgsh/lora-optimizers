"""Cross-fit far-tail (tau < theta0/9) SNR b_tail, marginal curvature m_tail and per-direction gains at a polon state.
Derived from results/head_xf/head_xf.py (same batches, basis, tau, theta0, GN and statistics); only the direction set
changes: tail = {j : 0 < tau_j < theta0/9}, tau_j out of sample on [n_basis, n_basis + n_tau). A fixed sub-sample of
<= n_sub tail directions (evenly spaced in eigen-index) is reported beside the whole tail.
Per direction also saved (<out>.npz, all d directions): in-sample eigenvalue tau_in, out-of-sample tau, the applied
gain y_j = v_j' Y v_j of polon's metric at the run's delta (1e-4) and at delta = 1e-8 (polon_d8: same U, K), and
n_j, s2_j on every batch set. b per side is logged right after the noise pass (B_TAIL lines), before the GN products.
Statistics as head_xf: p_b = x_b v_j, gbar = mean_b p_b, sig = |gbar|^2, tau' = mean_b |p_b|^2,
n_j = (tau' - sig) n/(n-1), s2_j = sig - n_j/n; b = sum s2 / sum n pooled over the direction set.
m_j = kappa_j / (tau_j / c_T), kappa_j = sum_k <(G D_k) v_j, D_k v_j> / sum_k |D_k v_j|^2 (exact GN, eval contexts);
pooled m = sum_j a_j kappa_j / sum_j a_j tau_j/c_T, a_j = noise-step energy along j (v5_head_xf convention).
# SPLIT: basis [0,n_basis); tau, tail selection, Delta samples [n_basis, n_basis+n_tau); b cross-fit [n_basis+n_tau, +n_b); GN eval contexts disjoint (asserted)
usage: python tail_xf.py <ckpt> <out_prefix> --modules attn|mlp [--layers 5,11] [--n_k 12] [--max_pairs N]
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
ap.add_argument("--n_sub", type=int, default=64, help="tail directions per side in the fixed sub-sample")
ap.add_argument("--eval_batches", type=int, default=3)
ap.add_argument("--max_pairs", type=int, default=0)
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

metrics, qd = {}, {}
for i in range(len(names)):
    st = ps[i]
    for s in "AB":
        q = st["Q" if s == "A" else "P"].to("cuda", torch.float32)
        d = q.shape[0]
        U = dq8(st[f"lrUq_{s}"], st[f"lrUs_{s}"], d).cuda()
        K = st[f"lrK_{s}"].cuda().float()
        metrics[(i, s)] = Metric(rdinv(q, delta), U, K)
        qd[(i, s)] = q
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

basis, tr_in, evs, yy = {}, {}, {}, {}
for key in sel:
    M = Mb[key] / NB0
    ev, V = torch.linalg.eigh(M)
    basis[key] = V.flip(1).float()
    evs[key] = ev.flip(0).cpu().numpy()
    tr_in[key] = M.trace().item()
    Mb[key] = None
    Vt = basis[key].T.contiguous()                                   # rows = basis vectors
    m4 = metrics[key]
    m8 = Metric(rdinv(qd[key], 1e-8), m4.U, m4.lam)
    yy[key] = ((m4.Y(Vt) * Vt).sum(1).double().cpu().numpy(), (m8.Y(Vt) * Vt).sum(1).double().cpu().numpy())
    del Vt
log("bases and gains done")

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


# s_p per pair and θ₀ (p1_gate); tail and its fixed sub-sample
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
        tail = np.where((tau > 0) & (tau < th0 / 9))[0]
        sub = tail[np.unique(np.round(np.linspace(0, len(tail) - 1, min(a.n_sub, len(tail)))).astype(int))] \
            if len(tail) else tail
        side[key] = {"name": n, "module": n.split(".")[-1], "side": s, "d": d, "s_p": s_p, "theta0": th0,
                     "trace_in": tr_in[key], "n_tail": int(len(tail)), "n_sub": int(len(sub))}
        sel_idx[key] = (tail, sub)

# ── per-side tail b, logged and saved before the GN products ──
npz = {}
for key in sel:
    pre = f"{key[0]}{key[1]}|"
    tl, sb = sel_idx[key]
    tau_, _, _ = stats(key, "tau")
    npz[pre + "tau"] = tau_
    npz[pre + "tau_in"] = evs[key]
    npz[pre + "y_polon"] = yy[key][0]
    npz[pre + "y_d8"] = yy[key][1]
    npz[pre + "tail"] = tl
    npz[pre + "sub"] = sb
    npz[pre + "sc"] = np.array([side[key]["theta0"], side[key]["s_p"], side[key]["d"], side[key]["trace_in"], r, eta])
    parts = []
    for k in SETS:
        _, nj, s2 = stats(key, k)
        npz[pre + "n_" + k] = nj
        npz[pre + "s2_" + k] = s2
        bt = s2[tl].sum() / nj[tl].sum() if len(tl) else float("nan")
        bs = s2[sb].sum() / nj[sb].sum() if len(sb) else float("nan")
        parts.append(f"{k} {bt:.3e}/{bs:.3e}")
    log(f"B_TAIL {key[0]}{key[1]} {side[key]['module']} n_tail {len(tl)}/{side[key]['d']}: b all/sub | " + " | ".join(parts))
np.savez_compressed(a.out + ".npz", **npz)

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

    # ── summary (rewritten after every sample) ──
    per = {}
    for key in sel:
        tail, sub = sel_idx[key]
        tau, _, _ = stats(key, "tau")
        e_ = acc_a[key].cpu().numpy()
        km = (acc_m[key] / acc_a[key]).cpu().numpy()
        m = km * cT / np.maximum(tau, 1e-300)
        Ak = np.array(acc_a_k[key]); Mk = np.array(acc_m_k[key])
        h = len(Ak) // 2
        m1 = Mk[:h].sum(0) / Ak[:h].sum(0) * cT / tau if h else np.full_like(m, np.nan)
        m2 = Mk[h:].sum(0) / Ak[h:].sum(0) * cT / tau if h else np.full_like(m, np.nan)
        rec = dict(side[key])
        rec.update({"sub_idx": sub.tolist(), "tau_sub": tau[sub].tolist(), "m_sub": m[sub].tolist(),
                    "m_sub_h1": m1[sub].tolist(), "m_sub_h2": m2[sub].tolist(), "kappa_sub": km[sub].tolist(),
                    "step_energy_sub": e_[sub].tolist(), "y_polon_sub": yy[key][0][sub].tolist(),
                    "y_d8_sub": yy[key][1][sub].tolist()})
        for k in SETS:
            _, nj, s2 = stats(key, k)
            rec[f"b_{k}"] = float(s2[tail].sum() / nj[tail].sum()) if len(tail) else float("nan")
            rec[f"s2_{k}"] = float(s2[tail].sum()); rec[f"n_{k}"] = float(nj[tail].sum())
            rec[f"bsub_{k}"] = float(s2[sub].sum() / nj[sub].sum()) if len(sub) else float("nan")
            rec[f"s2sub_{k}"] = float(s2[sub].sum()); rec[f"nsub_{k}"] = float(nj[sub].sum())
        if len(tail):
            rec["m_tail_pooled"] = float((e_[tail] * km[tail]).sum() / (e_[tail] * tau[tail] / cT).sum())
            rec["m_tail_med"] = float(np.median(m[tail]))
            rec["m_tail_neg_frac"] = float((m[tail] <= 0).mean())
            rec["m_sub_pooled"] = float((e_[sub] * km[sub]).sum() / (e_[sub] * tau[sub] / cT).sum())
            rec["m_sub_med"] = float(np.median(m[sub]))
            if h:
                rec["m_sub_pooled_h1"] = float((Mk[:h].sum(0)[sub]).sum() / (Ak[:h].sum(0)[sub] * tau[sub] / cT).sum())
                rec["m_sub_pooled_h2"] = float((Mk[h:].sum(0)[sub]).sum() / (Ak[h:].sum(0)[sub] * tau[sub] / cT).sum())
        per[f"{key[0]}{key[1]}"] = rec
    json.dump({"ckpt": a.ckpt, "step": step, "lr": lr, "eta": eta, "c_T": cT, "nu": msf.NU, "n_k_done": kb + 1,
               "args": vars(a), "sets": SETS, "per_side": per}, open(a.out + ".json", "w"), indent=1)
    if kb == 0 or kb == a.n_k - 1:
        for kk, v in per.items():
            log(f"  {kk} {v['module']}: n_tail {v['n_tail']} m_tail pooled {v.get('m_tail_pooled', float('nan')):.2f} "
                f"med {v.get('m_tail_med', float('nan')):.2f} neg {v.get('m_tail_neg_frac', float('nan')):.2f} | sub "
                f"pooled {v.get('m_sub_pooled', float('nan')):.2f} (halves {v.get('m_sub_pooled_h1', float('nan')):.2f}, "
                f"{v.get('m_sub_pooled_h2', float('nan')):.2f}) med {v.get('m_sub_med', float('nan')):.2f} | "
                f"b_tail in {v['b_in']:.3e} tau {v['b_tau']:.3e} xf {v['b_xf']:.3e} "
                f"(halves {v['b_xf1']:.3e}, {v['b_xf2']:.3e}) sub xf {v['bsub_xf']:.3e}")
log("TAIL_XF_OK")

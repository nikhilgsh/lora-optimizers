"""theta0 audit P1: per-direction curvature κ_j against the gradient second moment τ_j at τ ≈ θ₀, on a polon state.

Per sampled side s (rows x: A is r x d_in, Bᵀ is r x d_out):
  T_s = E_b[x_bᵀ x_b] of the B16 noise-batch gradient rows (rows summed, uncentered: the scorer's T, SideMoments).
  Eigenvectors v_j from batches [0, n_basis); τ_j = v_jᵀ T v_j from held-out batches [n_basis, n_basis + n_tau).
  θ₀ = (r/N_tok) √(ν tr T / (ln d + γ)) / S,  S = s_p T_run / (2 η),  tr T = the measured raw trace (= r Σq up to the
  EMA; both logged), s_p = the side's merged-Fro step norm of polon's polar step on its own momentum m.
  Δ = polon's noise step (linR form of polon's applied metric Y = Dinv X² Dinv, merged-Fro magnitude, lr η), as
  kappa_sigma.py with the candidate's rule replaced by polon's.
  marginal κ_j = Σ_b ⟨(GΔ)_s v_j, Δ_s v_j⟩ / Σ_b ‖Δ_s v_j‖²    (whole-network GN, cross-side terms included)
  own κ_j      = Σ_b ε_j ⟨(GΔ')_s v_j, Δ_s v_j⟩ / Σ_b ‖Δ_s v_j‖², Δ'_s = Σ_j ε_{s,j} (Δ_s v_j) v_jᵀ on the selected
                 directions of the selected sides, zero elsewhere, ε iid ±1: E_ε = (Δ_s v_j v_jᵀ)ᵀ G_ss (Δ_s v_j v_jᵀ),
                 the own-side diagonal Rayleigh quotient (cross-direction and cross-side terms cancel in expectation).
  Fisher: τ_j/κ_j = c_T = r/N_tok. Reported: (τ_j/κ_j)/(r/N_tok).
usage: python p1_gate.py <ckpt> <out_prefix> [--n_k 12] [--n_sign 2] ...
"""
import argparse
import json
import math
import re
import shlex
import time

import numpy as np
import torch

from lora_playground import metric_score_full as msf
from lora_playground.applied_metric import Checkpoint, rdinv
from lora_playground.checkpoint import read_checkpoint
from lora_playground.metric_score import LoraLLMNet, Metric, Scorer
from lora_playground.optim import merged_fro_step

torch.backends.cuda.matmul.allow_tf32 = False
f64 = torch.float64
GAMMA = 0.5772156649
N_TOK = 23456
T_RUN = 9000

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("out")
ap.add_argument("--layers", default="2,8,14")
ap.add_argument("--n_basis", type=int, default=48)
ap.add_argument("--n_tau", type=int, default=48)
ap.add_argument("--n_k", type=int, default=12)
ap.add_argument("--n_sign", type=int, default=2)
ap.add_argument("--n_band", type=int, default=16)
ap.add_argument("--n_ctx", type=int, default=8)
ap.add_argument("--n_exact", type=int, default=3)
ap.add_argument("--n_exact_samples", type=int, default=2)
ap.add_argument("--eval_batches", type=int, default=3)
a = ap.parse_args()
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

# ── polon's applied metric from its own state ──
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


def dq8(qt, sc, d):
    k = qt.shape[-1]
    return (qt.reshape(-1, 64, k).float() * sc.float()[:, None, :]).reshape(-1, k)[:d]


net = LoraLLMNet(a.ckpt, n_batches=a.eval_batches, n_noise=a.n_basis + a.n_tau)
names = net.names
r = net.fac[names[0]][1].shape[0]
metrics, uorth = {}, []
for i in range(len(names)):
    st = ps[i]
    for s in "AB":
        q = st["Q" if s == "A" else "P"].to("cuda", torch.float32)
        d = q.shape[0]
        U = dq8(st[f"lrUq_{s}"], st[f"lrUs_{s}"], d).cuda()
        K = st[f"lrK_{s}"].cuda().float()
        uorth.append((U.T @ U - torch.eye(U.shape[1], device="cuda")).abs().max().item())
        metrics[(i, s)] = Metric(rdinv(q, delta), U, K)
log(f"polon metric built on {len(metrics)} sides; max |UᵀU - I| = {max(uorth):.3e}")

# stratified sides: every module type, both sides, at the given layers
layers = [int(x) for x in a.layers.split(",")]
sel = [(i, s) for i, n in enumerate(names) if int(re.search(r"layers\.(\d+)", n).group(1)) in layers for s in "AB"]
mod = {key: names[key[0]].split(".")[-1] for key in sel}
log(f"{len(sel)} sides selected: layers {layers}")

# ── pass over noise batches: ḡ and R̄ (scorer, all batches), side moments (basis half / τ half) ──
sc = Scorer(net, {"polon": metrics}, lr_eff, kinds=("linR",), rules=["polon"])
Mb = {key: None for key in sel}
grads_tau = {}
for b in range(a.n_basis + a.n_tau):
    gb = net.noise_grad(b)
    sc.accumulate(b, gb)
    if b < a.n_basis:
        for (i, s) in sel:
            x = sc.side_rows(gb, names[i])[s].double()
            Mb[(i, s)] = x.T @ x if Mb[(i, s)] is None else Mb[(i, s)].addmm_(x.T, x)
    else:
        grads_tau[b] = {n: (gb[n][0].cpu(), gb[n][1].cpu()) for n in {names[i] for i, _ in sel}}
    if b % 16 == 15:
        log(f"noise batch {b + 1}")
sc.finalize()
basis, side_info = {}, {}
for key in sel:
    M = Mb[key] / a.n_basis
    ev, V = torch.linalg.eigh(M)
    ev, V = ev.flip(0), V.flip(1)
    basis[key] = (V, ev, M.trace().item(), M.diagonal().max().item())
del Mb
# out-of-sample τ along all eigenvectors (held-out batches)
tau = {key: torch.zeros(basis[key][0].shape[1], dtype=f64, device="cuda") for key in sel}
trT_oos = {key: 0.0 for key in sel}
for b, gb in grads_tau.items():
    for (i, s) in sel:
        x = Scorer.side_rows({names[i]: (gb[names[i]][0].cuda(), gb[names[i]][1].cuda())}, names[i])[s].double()
        tau[(i, s)] += ((x @ basis[(i, s)][0]) ** 2).sum(0) / a.n_tau
        trT_oos[(i, s)] += (x * x).sum().item() / a.n_tau
del grads_tau

# ── s_p per pair: polon's polar step on its own momentum, merged-Fro at lr η ──
s_pair = {}
for i in sorted({i for i, _ in sel}):
    n = names[i]
    B, A = net.fac[n]
    mA, mB = ps[i]["m_A"].cuda().float(), ps[i]["m_B"].cuda().float()
    WA = sc.direction("polon", "polar", i, "A", mA)
    WBt = sc.direction("polon", "polar", i, "B", mB.T)
    _, _, s_, _ = merged_fro_step(A[None], B[None], WA[None], WBt.T[None], lr_eff)
    s_pair[i] = float(s_.reshape(-1)[0])

# θ₀ and the direction set per side
cT = r / N_TOK
dirs = {}
for key in sel:
    i, s = key
    V, ev, tr_in, dmax = basis[key]
    d = V.shape[0]
    t = tau[key].cpu().numpy()
    trq = r * ps[i]["Q" if s == "A" else "P"].double().sum().item()
    S = s_pair[i] * T_RUN / (2 * eta)
    th0 = cT / S * math.sqrt(msf.NU * tr_in / (math.log(d) + GAMMA))
    band = np.where((t >= th0 / 2) & (t <= 2 * th0))[0]
    if len(band) > a.n_band:
        band = band[np.round(np.linspace(0, len(band) - 1, a.n_band)).astype(int)]
    ctx = np.unique(np.round(np.geomspace(1, d, a.n_ctx)).astype(int) - 1)
    ctx = np.setdiff1d(ctx, band)
    idx = np.concatenate([band, ctx]).astype(int)
    dirs[key] = (idx, len(band))
    side_info[key] = {"module": mod[key], "side": s, "d": d, "trace_in": tr_in, "trace_oos": trT_oos[key],
                      "r_sum_q": trq, "s_p": s_pair[i], "S": S, "theta0": th0,
                      "theta0_over_floor": th0 / (delta * dmax),
                      "k_star": int((t > th0).sum()), "n_band_total": int(((t >= th0 / 2) & (t <= 2 * th0)).sum()),
                      "n_band": int(len(band))}
log("θ₀ per side: median θ₀ " + f"{np.median([v['theta0'] for v in side_info.values()]):.3e}; k* median "
    f"{np.median([v['k_star'] for v in side_info.values()]):.0f}; trace_in / r Σq median "
    f"{np.median([v['trace_in'] / v['r_sum_q'] for v in side_info.values()]):.3f}; trace_in / trace_oos median "
    f"{np.median([v['trace_in'] / v['trace_oos'] for v in side_info.values()]):.3f}; sides with band dirs "
    f"{sum(v['n_band'] > 0 for v in side_info.values())}/{len(sel)}")
Vs = {key: basis[key][0][:, torch.as_tensor(dirs[key][0], device="cuda")].float() for key in sel}
tau_sel = {key: tau[key][torch.as_tensor(dirs[key][0], device="cuda")].cpu().numpy() for key in sel}
del basis

# ── κ samples ──
zero = {n: (torch.zeros_like(net.fac[n][0]), torch.zeros_like(net.fac[n][1])) for n in names}
acc_a = {key: np.zeros((a.n_k, len(dirs[key][0]))) for key in sel}
acc_m = {key: np.zeros((a.n_k, len(dirs[key][0]))) for key in sel}
acc_o = {key: np.zeros((a.n_k, a.n_sign, len(dirs[key][0]))) for key in sel}
exact = []
ex_num = {key: np.zeros((a.n_k, len(dirs[key][0]))) for key in sel}
ex_mask = {key: np.zeros((a.n_k, len(dirs[key][0])), bool) for key in sel}
gen = torch.Generator(device="cpu").manual_seed(11)
for kb in range(a.n_k):
    b = a.n_basis + kb                                   # held-out noise batches (not in the basis)
    D, _ = sc.step(sc.zeta(net.noise_grad(b)), "polon", "linR")
    snorm = math.sqrt(msf._dot(D, D, names))
    GD = msf.gn_lin(net, D, snorm)
    proj = {}
    for (i, s) in sel:
        n = names[i]
        V = Vs[(i, s)]
        pD = sc.side_rows(D, n)[s].double() @ V.double()            # r x m: Δ_s v_j
        pG = sc.side_rows(GD, n)[s].double() @ V.double()
        acc_a[(i, s)][kb] = (pD * pD).sum(0).cpu().numpy()
        acc_m[(i, s)][kb] = (pD * pG).sum(0).cpu().numpy()
        proj[(i, s)] = pD
    for js in range(a.n_sign):                           # sign estimator on the band directions only
        eps = {key: (torch.randint(0, 2, (Vs[key].shape[1],), generator=gen) * 2 - 1).double().cuda() for key in sel}
        for key in sel:
            eps[key][dirs[key][1]:] = 0.0
        Dp = {n: (zero[n][0].clone(), zero[n][1].clone()) for n in names}
        for (i, s) in sel:
            n = names[i]
            rows = ((proj[(i, s)] * eps[(i, s)]) @ Vs[(i, s)].double().T).float()   # r x d
            Dp[n] = (Dp[n][0], rows) if s == "A" else (rows.T.contiguous(), Dp[n][1])
        nrm = math.sqrt(msf._dot(Dp, Dp, names))
        GDp = msf.gn_lin(net, Dp, nrm)
        for (i, s) in sel:
            pG = sc.side_rows(GDp, names[i])[s].double() @ Vs[(i, s)].double()
            acc_o[(i, s)][kb, js] = ((proj[(i, s)] * pG).sum(0) * eps[(i, s)]).cpu().numpy()
        del Dp, GDp
    if kb < a.n_exact_samples:                           # exact own Rayleigh quotient, forward only (net.gn)
        for key in sel:
            i, s = key
            n = names[i]
            nb_ = dirs[key][1]
            if nb_ == 0:
                continue
            js_ = np.unique(np.round(np.linspace(0, nb_ - 1, min(a.n_exact, nb_))).astype(int))
            for j in js_:
                Dp = {nn: (zero[nn][0].clone(), zero[nn][1].clone()) for nn in names}
                rows = (proj[key][:, j:j + 1] @ Vs[key][:, j:j + 1].double().T).float()
                Dp[n] = (Dp[n][0], rows) if s == "A" else (rows.T.contiguous(), Dp[n][1])
                nrm = math.sqrt(msf._dot(Dp, Dp, names))
                g = net.gn(msf._scale(snorm / nrm, Dp, names)) / snorm ** 2      # Rayleigh quotient at the step norm
                ex_num[key][kb, j] = g * acc_a[key][kb, j]
                ex_mask[key][kb, j] = True
                del Dp
        log(f"exact own Rayleigh quotients done for sample {kb + 1}")
    del D, GD, proj
    log(f"kappa sample {kb + 1}/{a.n_k}")

# ── summary ──
per_side, out = {}, {"ckpt": a.ckpt, "step": step, "lr": lr, "eta": eta, "N_tok": N_TOK, "r": r, "c_T": cT,
                     "exact": exact, "args": vars(a)}
for key in sel:
    A_ = acc_a[key].sum(0)
    km = acc_m[key].sum(0) / A_
    ko = acc_o[key].mean(1).sum(0) / A_
    # split halves over κ samples (own): stability of the estimator
    h = a.n_k // 2
    ko1 = acc_o[key][:h].mean(1).sum(0) / acc_a[key][:h].sum(0)
    ko2 = acc_o[key][h:].mean(1).sum(0) / acc_a[key][h:].sum(0)
    nb = dirs[key][1]
    t = tau_sel[key]
    m_ = ex_mask[key].any(0)
    kx = np.where(m_, (ex_num[key] * ex_mask[key]).sum(0) / np.maximum((acc_a[key] * ex_mask[key]).sum(0), 1e-300),
                  np.nan)
    rec = dict(side_info[key])
    rec.update({"idx": dirs[key][0].tolist(), "tau": t.tolist(), "kappa_marg": km.tolist(), "kappa_own": ko.tolist(),
                "kappa_own_exact": kx.tolist(), "kappa_own_h1": ko1.tolist(), "kappa_own_h2": ko2.tolist()})
    if nb:
        tb = t[:nb]
        rec["ratio_marg_band_med"] = float(np.median(tb / km[:nb]) / cT)
        rec["ratio_own_band_med"] = float(np.median(tb / ko[:nb]) / cT)
        # pooled over the band (less noisy): Σ τ_j a_j / Σ κ_j a_j, a_j = step energy along j
        aw = A_[:nb]
        rec["ratio_own_band_pooled"] = float((tb * aw).sum() / (ko[:nb] * aw).sum() / cT)
        rec["ratio_marg_band_pooled"] = float((tb * aw).sum() / (km[:nb] * aw).sum() / cT)
        ok = np.isfinite(kx[:nb])
        rec["ratio_exact_band_med"] = float(np.median(tb[ok] / kx[:nb][ok]) / cT) if ok.any() else float("nan")
        rec["ratio_exact_band_pooled"] = (float((tb[ok] * aw[ok]).sum() / (kx[:nb][ok] * aw[ok]).sum() / cT)
                                          if ok.any() else float("nan"))
        rec["exact_over_est_band"] = (float(np.median(kx[:nb][ok] / ko[:nb][ok])) if ok.any() else float("nan"))
        rec["marg_over_exact_band"] = (float(np.median(km[:nb][ok] / kx[:nb][ok])) if ok.any() else float("nan"))
        rec["frac_own_neg_band"] = float((ko[:nb] <= 0).mean())
        rec["own_halves_corr_band"] = float(np.corrcoef(ko1[:nb], ko2[:nb])[0, 1]) if nb > 2 else float("nan")
    per_side[f"{key[0]}{key[1]}"] = rec
out["per_side"] = per_side
json.dump(out, open(a.out + ".json", "w"), indent=1)


def q(xs):
    xs = np.asarray([x for x in xs if np.isfinite(x)])
    return (f"{np.median(xs):.3f} [{np.quantile(xs, .25):.3f}, {np.quantile(xs, .75):.3f}] n={len(xs)}"
            if len(xs) else "n=0")


log(f"(τ/κ)/(r/N_tok) on directions with τ within 2x of θ₀; per-side median, then median [IQR] over sides")
for m in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "ALL"]:
    rs = [v for v in per_side.values() if (m == "ALL" or v["module"] == m) and v["n_band"] > 0]
    log(f"  {m:9s} OWN EXACT {q([v['ratio_exact_band_med'] for v in rs])} | exact pooled "
        f"{q([v['ratio_exact_band_pooled'] for v in rs])} | marg/exact κ {q([v['marg_over_exact_band'] for v in rs])}")
    log(f"  {m:9s} own sign-est {q([v['ratio_own_band_med'] for v in rs])} | own pooled "
        f"{q([v['ratio_own_band_pooled'] for v in rs])} | marginal {q([v['ratio_marg_band_med'] for v in rs])} | "
        f"marg pooled {q([v['ratio_marg_band_pooled'] for v in rs])}")
rs = [v for v in per_side.values() if v["n_band"] > 0]
log(f"own κ ≤ 0 share in band, median over sides {np.median([v['frac_own_neg_band'] for v in rs]):.2f}; split-half "
    f"corr of own κ_j in band, median {np.nanmedian([v['own_halves_corr_band'] for v in rs]):.2f}")
log("P1_GATE_OK")

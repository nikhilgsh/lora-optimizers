"""theta coupling: which curvature governs the NOISE cost of polon's step near θ₀ — own-side or whole-network?

Setup (basis, τ, θ₀, band directions, polon's linR metric) is p1_gate.py's (results/theta0_gate/), unchanged.
Steps: Δ_b = sc.step(g_b, polon, linR) on the RAW minibatch gradient g_b (merged-Fro magnitude, lr η).
  Δ̄ = mean_b Δ_b over all n_basis + n_tau + n_xi noise batches;  ξ_b = Δ_b - Δ̄ on the n_xi held-out κ batches.
(p1_gate.py instead stepped the centered gradient ζ_b = g_b - ḡ; the cosine between ξ_b and step(ζ_b) is logged.)
Per sampled side s, band direction j (τ_j within 2× of θ₀), G = whole-network fp32 GN on the eval set:
  κ^ξ_marg,j = Σ_b ⟨(G ξ_b)_s v_j, ξ_b,s v_j⟩ / Σ_b ‖ξ_b,s v_j‖²
  κ^ξ_own,j  = Σ_b E_ε ε_j ⟨(G ξ'_b)_s v_j, ξ_b,s v_j⟩ / Σ_b ‖ξ_b,s v_j‖²,  ξ' = Σ ε (ξ_s v_j) v_jᵀ on the band dirs
               of the selected sides (p1_gate's sign estimator of the own-side diagonal Rayleigh quotient)
  κ^coh_marg,j = ⟨(G Δ̄)_s v_j, Δ̄_s v_j⟩ / ‖Δ̄_s v_j‖²   (and κ^coh_own,j by the same sign estimator)
Whole network (all 224 sides): noise cost N_tot = E_b ξ_bᵀ G ξ_b; side-block-diagonal part
  N_diag = E_b Σ_s ξ_b,sᵀ G_ss ξ_b,s, estimated by E_ε Σ_s ε_s ⟨(G ξ''_b)_s, ξ_b,s⟩ with ξ'' = side-signed ξ.
  cross-side share = 1 - N_diag / N_tot.
usage: python coupling.py <ckpt> <out_prefix> --layers 5,11 [--n_xi 32] ...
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
from lora_playground.applied_metric import rdinv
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
ap.add_argument("--layers", default="5,11")
ap.add_argument("--n_basis", type=int, default=48)
ap.add_argument("--n_tau", type=int, default=48)
ap.add_argument("--n_xi", type=int, default=32)
ap.add_argument("--n_sign", type=int, default=2)
ap.add_argument("--n_sign_blk", type=int, default=2)
ap.add_argument("--n_band", type=int, default=16)
ap.add_argument("--n_ctx", type=int, default=8)
ap.add_argument("--eval_batches", type=int, default=3)
ap.add_argument("--seed", type=int, default=11)
ap.add_argument("--n_mean", type=int, default=512)
ap.add_argument("--bands", default="0.11111111:0.33333333,0.33333333:3,3:9")
a = ap.parse_args()
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
BANDS = [tuple(float(x) for x in b.split(":")) for b in a.bands.split(",")]
N_ALL = a.n_basis + a.n_tau + a.n_xi

# ── polon's applied metric from its own state (p1_gate.py) ──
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


net = LoraLLMNet(a.ckpt, n_batches=a.eval_batches, n_noise=N_ALL)
names = net.names
r = net.fac[names[0]][1].shape[0]
metrics = {}
for i in range(len(names)):
    st = ps[i]
    for s in "AB":
        q = st["Q" if s == "A" else "P"].to("cuda", torch.float32)
        d = q.shape[0]
        U = dq8(st[f"lrUq_{s}"], st[f"lrUs_{s}"], d).cuda()
        K = st[f"lrK_{s}"].cuda().float()
        metrics[(i, s)] = Metric(rdinv(q, delta), U, K)
log(f"polon metric built on {len(metrics)} sides")

layers = [int(x) for x in a.layers.split(",")]
sel = [(i, s) for i, n in enumerate(names) if int(re.search(r"layers\.(\d+)", n).group(1)) in layers for s in "AB"]
mod = {key: names[key[0]].split(".")[-1] for key in sel}
log(f"{len(sel)} sides selected: layers {layers}")

# ── pass 1 (p1_gate.py): ḡ, R̄ over basis + τ batches; side moments (basis half) and τ (held-out half) ──
sc = Scorer(net, {"polon": metrics}, lr_eff, kinds=("linR",), rules=["polon"])
Mb = {key: None for key in sel}
tau = None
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
basis = {}
for key in sel:
    M = Mb[key] / a.n_basis
    ev, V = torch.linalg.eigh(M)
    ev, V = ev.flip(0), V.flip(1)
    basis[key] = (V, ev, M.trace().item(), M.diagonal().max().item())
del Mb
tau = {key: torch.zeros(basis[key][0].shape[1], dtype=f64, device="cuda") for key in sel}
for b, gb in grads_tau.items():
    for (i, s) in sel:
        x = Scorer.side_rows({names[i]: (gb[names[i]][0].cuda(), gb[names[i]][1].cuda())}, names[i])[s].double()
        tau[(i, s)] += ((x @ basis[(i, s)][0]) ** 2).sum(0) / a.n_tau
del grads_tau

s_pair = {}
for i in sorted({i for i, _ in sel}):
    n = names[i]
    B, A = net.fac[n]
    mA, mB = ps[i]["m_A"].cuda().float(), ps[i]["m_B"].cuda().float()
    WA = sc.direction("polon", "polar", i, "A", mA)
    WBt = sc.direction("polon", "polar", i, "B", mB.T)
    _, _, s_, _ = merged_fro_step(A[None], B[None], WA[None], WBt.T[None], lr_eff)
    s_pair[i] = float(s_.reshape(-1)[0])

cT = r / N_TOK
dirs, side_info = {}, {}
for key in sel:
    i, s = key
    V, ev, tr_in, dmax = basis[key]
    d = V.shape[0]
    t = tau[key].cpu().numpy()
    S = s_pair[i] * T_RUN / (2 * eta)
    th0 = cT / S * math.sqrt(msf.NU * tr_in / (math.log(d) + GAMMA))
    sel_b, lab, tot_b = [], [], []
    for k, (lo, hi) in enumerate(BANDS):
        band = np.where((t >= lo * th0) & (t < hi * th0))[0]
        tot_b.append(int(len(band)))
        if len(band) > a.n_band:
            band = band[np.round(np.linspace(0, len(band) - 1, a.n_band)).astype(int)]
        sel_b.append(band)
        lab += [k] * len(band)
    idx = np.concatenate(sel_b).astype(int)
    dirs[key] = (idx, len(idx), np.array(lab, int))
    side_info[key] = {"module": mod[key], "side": s, "d": d, "theta0": th0, "n_band": int(len(idx)),
                      "n_band_total": tot_b, "n_per_band": [int(len(x)) for x in sel_b]}
log(f"θ₀ median {np.median([v['theta0'] for v in side_info.values()]):.3e}; sides with band dirs "
    f"{sum(v['n_band'] > 0 for v in side_info.values())}/{len(sel)}")
Vs = {key: basis[key][0][:, torch.as_tensor(dirs[key][0], device="cuda")].double() for key in sel}
tau_sel = {key: tau[key][torch.as_tensor(dirs[key][0], device="cuda")].cpu().numpy() for key in sel}
del basis

# ── pass 2: mean step Δ̄ over all N_ALL batches ──
zero = lambda: {n: (torch.zeros_like(net.fac[n][0]), torch.zeros_like(net.fac[n][1])) for n in names}
Dh = [zero(), zero()]                                  # half sums (even / odd batches): split-half coherent
snorms = []
NM = a.n_mean


def _extra_batches():
    """Minibatches beyond net.noise_batches, streamed (a seed-5 loader, same data and collator as LoraLLMNet):
    preloading 512 noise batches holds each microbatch's 4D packing mask and exceeds host memory."""
    from datasets import load_from_disk
    from torch.utils.data import DataLoader

    from lora_playground.data import PackingCollator
    ds = load_from_disk("/mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32/train")
    it = iter(DataLoader(ds, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(5), drop_last=True,
                         collate_fn=PackingCollator(seq_length=2048, mask_dtype=torch.float32)))
    while True:
        yield [next(it) for _ in range(net.accum)]


extra = _extra_batches()
for b in range(NM):
    g_ = net.noise_grad(b) if b < len(net.noise_batches) else net.grad(next(extra))
    D, _ = sc.step(g_, "polon", "linR")
    del g_
    for n in names:
        Dh[b % 2][n][0].add_(D[n][0])
        Dh[b % 2][n][1].add_(D[n][1])
    snorms.append(math.sqrt(msf._dot(D, D, names)))
    del D
    if b % 64 == 63:
        log(f"mean-step pass {b + 1}/{NM}")
nh = [len(range(0, NM, 2)), len(range(1, NM, 2))]
Dbar = {n: ((Dh[0][n][0] + Dh[1][n][0]) / NM, (Dh[0][n][1] + Dh[1][n][1]) / NM) for n in names}
Dh = [msf._scale(1.0 / nh[k], Dh[k], names) for k in (0, 1)]
snorm = float(np.median(snorms))                       # physical step norm for the GN central difference
dbar_norm = math.sqrt(msf._dot(Dbar, Dbar, names))
e2 = float(np.mean(np.square(snorms)))
mu2 = msf._dot(Dh[0], Dh[1], names)                    # unbiased ‖E Δ‖²
log(f"‖Δ_b‖ median {snorm:.4e}; ‖Δ̄‖ {dbar_norm:.4e}; N‖Δ̄‖²/E‖Δ_b‖² {NM * dbar_norm ** 2 / e2:.2f} "
    f"(≈1 if Δ̄ is noise-dominated); unbiased ‖EΔ‖²/E‖Δ_b‖² {mu2 / e2:.3e}")

gen = torch.Generator(device="cpu").manual_seed(a.seed)


def side_proj(X):
    return {(i, s): sc.side_rows(X, names[i])[s].double() @ Vs[(i, s)] for (i, s) in sel}   # r x m: X_s v_j


def own_sign(proj, proj2=None):
    """Per (side, dir): mean over n_sign of ε_j ⟨(G X')_s v_j, Y_s v_j⟩, X' = Σ_band ε (X_s v_j) v_jᵀ, Y = X
    (or the independent half proj2: the split-half cross estimate)."""
    proj2 = proj if proj2 is None else proj2
    out = {key: np.zeros(len(dirs[key][0])) for key in sel}
    for _ in range(a.n_sign):
        eps = {key: (torch.randint(0, 2, (Vs[key].shape[1],), generator=gen) * 2 - 1).double().cuda() for key in sel}
        for key in sel:
            eps[key][dirs[key][1]:] = 0.0
        Dp = zero()
        for (i, s) in sel:
            n = names[i]
            rows = ((proj[(i, s)] * eps[(i, s)]) @ Vs[(i, s)].T).float()
            Dp[n] = (Dp[n][0], rows) if s == "A" else (rows.T.contiguous(), Dp[n][1])
        GDp = msf.gn_lin(net, Dp, snorm)
        pG = side_proj(GDp)
        for key in sel:
            out[key] += ((proj2[key] * pG[key]).sum(0) * eps[key]).cpu().numpy() / a.n_sign
        del Dp, GDp
    return out


def side_dot(X, Y):
    return {(i, s): (sc.side_rows(X, n)[s].double() * sc.side_rows(Y, n)[s].double()).sum().item()
            for i, n in enumerate(names) for s in "AB"}


# ── coherent, split-half (unbiased for the mean step μ = EΔ): numerators/denominators symmetrized over halves ──
G1, G2 = msf.gn_lin(net, Dh[0], snorm), msf.gn_lin(net, Dh[1], snorm)
p1, p2, q1, q2 = side_proj(Dh[0]), side_proj(Dh[1]), side_proj(G1), side_proj(G2)
coh_a = {key: (p1[key] * p2[key]).sum(0).cpu().numpy() for key in sel}
coh_m = {key: 0.5 * ((p1[key] * q2[key]).sum(0) + (p2[key] * q1[key]).sum(0)).cpu().numpy() for key in sel}
o12, o21 = own_sign(p1, p2), own_sign(p2, p1)
coh_o = {key: 0.5 * (o12[key] + o21[key]) for key in sel}
coh_tot = 0.5 * (msf._dot(Dh[0], G2, names) + msf._dot(Dh[1], G1, names))
del G1, G2, p1, p2, q1, q2, Dh
log(f"coherent (split-half) done: μᵀGμ {coh_tot:.4e}")

# ── noise batches ──
acc_a = {key: np.zeros((a.n_xi, len(dirs[key][0]))) for key in sel}
acc_m = {key: np.zeros((a.n_xi, len(dirs[key][0]))) for key in sel}
acc_o = {key: np.zeros((a.n_xi, len(dirs[key][0]))) for key in sel}
tot, diag, diag_side, cos_zeta = [], [], [], []
allsides = [(i, s) for i in range(len(names)) for s in "AB"]
out = {"ckpt": a.ckpt, "step": step, "args": vars(a), "snorm": snorm, "dbar_norm": dbar_norm,
       "coh_tot": coh_tot, "N_all": N_ALL}


def summarize(nb):
    def q(xs):
        xs = np.asarray([x for x in xs if np.isfinite(x)])
        return (f"{np.median(xs):.2f} [{np.quantile(xs, .25):.2f}, {np.quantile(xs, .75):.2f}] n={len(xs)}"
                if len(xs) else "n=0")
    per = {}
    h = nb // 2
    for key in sel:
        lab = dirs[key][2]
        A_ = acc_a[key][:nb].sum(0)
        mx, ox = acc_m[key][:nb].sum(0), acc_o[key][:nb].sum(0)
        o1, o2 = acc_o[key][:h].sum(0) / acc_a[key][:h].sum(0), acc_o[key][h:nb].sum(0) / acc_a[key][h:nb].sum(0)
        rec = dict(side_info[key])
        rec.update({"idx": dirs[key][0].tolist(), "band": lab.tolist(), "tau": tau_sel[key].tolist(),
                    "kxi_marg": (mx / A_).tolist(), "kxi_own": (ox / A_).tolist(), "xi_energy": A_.tolist(),
                    "coh_m": coh_m[key].tolist(), "coh_o": coh_o[key].tolist(), "coh_a": coh_a[key].tolist()})
        for k in range(len(BANDS)):
            w = lab == k
            if not w.any():
                continue
            rec[f"b{k}"] = {"chi_n_med": float(np.median(mx[w] / ox[w])), "chi_n_pooled": float(mx[w].sum() / ox[w].sum()),
                            "chi_s_pooled": float(coh_m[key][w].sum() / coh_o[key][w].sum()),
                            "own_neg_frac": float((ox[w] <= 0).mean()),
                            "own_halves_corr": float(np.corrcoef(o1[w], o2[w])[0, 1]) if w.sum() > 2 else float("nan"),
                            "coh_over_noise_energy": float(coh_a[key][w].sum() / (A_[w].sum() / nb))}
        per[f"{key[0]}{key[1]}"] = rec
    res = {"per_side": per, "n_batches": nb, "noise_tot": tot[:nb], "cos_xi_stepzeta_med": float(np.median(cos_zeta[:nb]))}
    lines = [f"── summary after {nb} noise batches (band k: τ/θ₀ in {BANDS}) ──",
             "χ_n = κξ_marg/κξ_own (per-side median over band dirs | pooled Σ/Σ); χ_s = κcoh_marg/κcoh_own (pooled, "
             "split-half); median [IQR] over sides"]
    for k in range(len(BANDS)):
        for m_ in ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "ALL"]:
            rs = [v[f"b{k}"] for v in per.values() if (m_ == "ALL" or v["module"] == m_) and f"b{k}" in v]
            lines.append(f"  band{k} {m_:9s} χ_n {q([v['chi_n_med'] for v in rs])} | χ_n pooled "
                         f"{q([v['chi_n_pooled'] for v in rs])} | χ_s pooled {q([v['chi_s_pooled'] for v in rs])}")
        rs = [v[f"b{k}"] for v in per.values() if f"b{k}" in v]
        if rs:
            lines.append(f"  band{k} own κξ≤0 share {np.median([v['own_neg_frac'] for v in rs]):.2f}; split-half corr "
                         f"{np.nanmedian([v['own_halves_corr'] for v in rs]):.2f}; coh/noise energy per batch "
                         f"{np.median([v['coh_over_noise_energy'] for v in rs]):.4f}")
    lines.append(f"  whole network: E ξᵀGξ {np.mean(tot[:nb]):.4e}; μᵀGμ / E ξᵀGξ {coh_tot / np.mean(tot[:nb]):.4f}; "
                 f"cos(ξ_b, step(ζ_b)) median {np.median(cos_zeta[:nb]):.3f}")
    for l_ in lines:
        log(l_)
    out.update(res)
    json.dump(out, open(a.out + ".json", "w"), indent=1)


for kb in range(a.n_xi):
    tb = time.time()
    b = a.n_basis + a.n_tau + kb
    gb = net.noise_grad(b)
    D, _ = sc.step(gb, "polon", "linR")
    Dz, _ = sc.step(sc.zeta(gb), "polon", "linR")
    del gb
    xi = {n: (D[n][0] - Dbar[n][0], D[n][1] - Dbar[n][1]) for n in names}
    cos_zeta.append(msf._dot(xi, Dz, names) / math.sqrt(msf._dot(xi, xi, names) * msf._dot(Dz, Dz, names)))
    del D, Dz
    Gx = msf.gn_lin(net, xi, snorm)
    tot.append(msf._dot(xi, Gx, names))
    px, pg = side_proj(xi), side_proj(Gx)
    for key in sel:
        acc_a[key][kb] = (px[key] ** 2).sum(0).cpu().numpy()
        acc_m[key][kb] = (px[key] * pg[key]).sum(0).cpu().numpy()
    del Gx, pg
    ow = own_sign(px)
    for key in sel:
        acc_o[key][kb] = ow[key]
    # side-block diagonal of ξᵀGξ over all sides: random side signs
    dg = 0.0
    for _ in range(a.n_sign_blk):
        e = {k: float(torch.randint(0, 2, (1,), generator=gen).item() * 2 - 1) for k in allsides}
        xs = {n: (e[(i, "B")] * xi[n][0], e[(i, "A")] * xi[n][1]) for i, n in enumerate(names)}
        Gs = msf.gn_lin(net, xs, snorm)
        sd = side_dot(xi, Gs)
        dg += sum(e[k] * sd[k] for k in allsides) / a.n_sign_blk
        del xs, Gs
    diag.append(dg)
    del xi, px
    log(f"noise batch {kb + 1}/{a.n_xi} ({time.time() - tb:.0f}s): ξᵀGξ {tot[-1]:.4e} "
        f"cos(ξ, step ζ) {cos_zeta[-1]:.3f}")
    if kb + 1 in (2, 8, 16, 24) or kb + 1 == a.n_xi:
        summarize(kb + 1)
log("COUPLING_OK")

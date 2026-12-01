"""Link L6 ("one basis"): is the own-side Gauss-Newton block diagonal in the eigenbasis of the side's T?

Setup (polon metric, side selection, T basis from batches [0, n_basis), out-of-sample τ from [n_basis, n_basis+n_tau),
s_p, θ₀) is results/theta0_gate/p1_gate.py's, unchanged. θ_fam is docs/notes/theta_derivation.md (9) on the side's
out-of-sample spectrum with χ = 1, σ̄ = 4e-4 (Z = 1.5 T_run σ̄), K = 2S/(c_T √ν).

One noise step Δ = sc.step(ζ_b, polon, linR) on held-out batch b = n_basis + n_tau (p1_gate's step). Per side s and
per sampled band direction j (τ_j ∈ [θ_fam/9, 9 θ_fam], indices spread uniformly over the band):
  Δ_j := (Δ_s v_j) v_jᵀ  (r x d, zero on every other side)
  column j of the own block in T's basis:  H_ij = ⟨(G Δ_j)_s v_i, Δ_s v_i⟩  for ALL i = 1..d   (one GN product)
  r-agnostic leak:                         P_ij = ‖(G Δ_j)_s v_i‖                                 (same product)
G = whole-network fp32 GN on the eval set (msf.gn_lin, central difference at the direction's own norm); reading only
side s's rows gives G_ss Δ_j, the own-side block. Saved per side: H columns, leak columns, ‖Δ_s v_i‖² for all i, τ.
usage: python l6_offdiag.py <ckpt> <out_prefix> --layers 5 --modules q_proj,k_proj [--m 12]
"""
import argparse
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
SIGMA = 4e-4

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("out")
ap.add_argument("--layers", default="5")
ap.add_argument("--modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
ap.add_argument("--n_basis", type=int, default=48)
ap.add_argument("--n_tau", type=int, default=48)
ap.add_argument("--m", type=int, default=12)
ap.add_argument("--eval_batches", type=int, default=3)
ap.add_argument("--norm_mult", type=float, default=1.0)
a = ap.parse_args()
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


# ── θ_fam, theta_derivation.md (9) ──
def phi(z):
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    sm = z < 1e-3
    out[sm] = 1 - 3 * z[sm] / 5 + 3 * z[sm] ** 2 / 14
    zl = z[~sm]
    from scipy.special import erf
    out[~sm] = 3 * (math.sqrt(math.pi) * erf(np.sqrt(zl)) / (4 * zl ** 1.5) - np.exp(-zl) / (2 * zl))
    return out


def fam_F(th, tau, K, Z):
    w = tau / (tau + th)
    zeta = K / np.sqrt((tau / (tau + th) ** 2).sum())
    z = zeta * w
    return float((np.exp(-z) + z ** 2 * phi(z) / (2 * Z)).sum())


def theta_fam(tau, K, Z):
    from scipy.optimize import minimize_scalar
    tau = tau[tau > 0]
    lg = np.linspace(math.log(tau.min()) - 14, math.log(tau.max()) + 14, 400)
    F = np.array([fam_F(math.exp(x), tau, K, Z) for x in lg])
    k = int(F.argmin())
    if k == 0:
        return 0.0
    r = minimize_scalar(lambda x: fam_F(math.exp(x), tau, K, Z), bracket=(lg[k - 1], lg[k], lg[min(k + 1, 399)]))
    return math.exp(r.x)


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


net = LoraLLMNet(a.ckpt, n_batches=a.eval_batches, n_noise=a.n_basis + a.n_tau + 1)
names = net.names
r = net.fac[names[0]][1].shape[0]
metrics = {}
for i in range(len(names)):
    st = ps[i]
    for s in "AB":
        q = st["Q" if s == "A" else "P"].to("cuda", torch.float32)
        d = q.shape[0]
        U = dq8(st[f"lrUq_{s}"], st[f"lrUs_{s}"], d).cuda()
        metrics[(i, s)] = Metric(rdinv(q, delta), U, st[f"lrK_{s}"].cuda().float())
log(f"polon metric built on {len(metrics)} sides")

layers = [int(x) for x in a.layers.split(",")]
mods = a.modules.split(",")
sel = [(i, s) for i, n in enumerate(names) if int(re.search(r"layers\.(\d+)", n).group(1)) in layers
       and n.split(".")[-1] in mods for s in "AB"]
log(f"{len(sel)} sides selected: layers {layers} modules {mods}")

# ── noise pass: ḡ, R̄ (scorer), T basis, out-of-sample τ ──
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
basis = {}
for key in sel:
    ev, V = torch.linalg.eigh(Mb[key] / a.n_basis)
    basis[key] = (V.flip(1).contiguous(), ev.flip(0), (Mb[key] / a.n_basis).trace().item(),
                  (Mb[key] / a.n_basis).diagonal().max().item())
del Mb
tau = {key: torch.zeros(basis[key][0].shape[1], dtype=f64, device="cuda") for key in sel}
for b, gb in grads_tau.items():
    for (i, s) in sel:
        x = Scorer.side_rows({names[i]: (gb[names[i]][0].cuda(), gb[names[i]][1].cuda())}, names[i])[s].double()
        tau[(i, s)] += ((x @ basis[(i, s)][0]) ** 2).sum(0) / a.n_tau
del grads_tau

# ── s_p, θ₀, θ_fam, band ──
s_pair = {}
for i in sorted({i for i, _ in sel}):
    n = names[i]
    B, A = net.fac[n]
    WA = sc.direction("polon", "polar", i, "A", ps[i]["m_A"].cuda().float())
    WBt = sc.direction("polon", "polar", i, "B", ps[i]["m_B"].cuda().float().T)
    _, _, s_, _ = merged_fro_step(A[None], B[None], WA[None], WBt.T[None], lr_eff)
    s_pair[i] = float(s_.reshape(-1)[0])
cT = r / N_TOK
Z = 1.5 * T_RUN * SIGMA
info, band_idx = {}, {}
for key in sel:
    i, s = key
    V, ev, tr_in, dmax = basis[key]
    d = V.shape[0]
    t = tau[key].cpu().numpy()
    S = s_pair[i] * T_RUN / (2 * eta)
    th0 = cT / S * math.sqrt(msf.NU * tr_in / (math.log(d) + GAMMA))
    K = 2 * S / (cT * math.sqrt(msf.NU))
    thf = theta_fam(t, K, Z)
    thb = thf if thf > 0 else th0
    band = np.where((t >= thb / 9) & (t <= 9 * thb))[0]
    pick = band[np.unique(np.round(np.linspace(0, len(band) - 1, min(a.m, len(band)))).astype(int))]
    band_idx[key] = pick
    info[key] = {"module": names[i].split(".")[-1], "layer": int(re.search(r"layers\.(\d+)", names[i]).group(1)),
                 "side": s, "d": d, "trace_in": tr_in, "s_p": s_pair[i], "S": S, "c_T": cT, "K": K, "Z": Z,
                 "theta0": th0, "theta_fam": thf, "theta_band": thb, "floor": delta * dmax,
                 "band": band, "pick": pick, "tau": t}
    log(f"  side {names[i]}|{s}: d {d} θ₀ {th0:.3e} θ_fam {thf:.3e} band {len(band)} dirs, picked {len(pick)}")

# ── one noise step, then one own-block GN column per picked direction ──
b = a.n_basis + a.n_tau
D, _ = sc.step(sc.zeta(net.noise_grad(b)), "polon", "linR")
snorm = math.sqrt(msf._dot(D, D, names))
log(f"step ‖Δ‖ {snorm:.4e}")
zero = {n: (torch.zeros_like(net.fac[n][0]), torch.zeros_like(net.fac[n][1])) for n in names}
out = {"ckpt": a.ckpt, "step": step, "lr": lr, "eta": eta, "N_tok": N_TOK, "r": r, "args": vars(a), "sides": {}}
tcall = []
for key in sel:
    i, s = key
    n = names[i]
    V = basis[key][0]
    Ds = sc.side_rows(D, n)[s].double()                   # r x d
    DV = Ds @ V                                           # r x d: Δ_s v_i
    dnorm2 = (DV * DV).sum(0)
    Hc, Pc = [], []
    rep = None
    for jj, j in enumerate(info[key]["pick"]):
        Dp = {nn: (zero[nn][0].clone(), zero[nn][1].clone()) for nn in names}
        rows = (DV[:, j:j + 1] @ V[:, j:j + 1].T).float()
        Dp[n] = (Dp[n][0], rows) if s == "A" else (rows.T.contiguous(), Dp[n][1])
        tc = time.time()
        GD = msf.gn_lin(net, Dp, snorm * a.norm_mult)   # central difference at the full step norm (fp32 headroom)
        torch.cuda.synchronize()
        tcall.append(time.time() - tc)
        PV = sc.side_rows(GD, n)[s].double() @ V           # r x d: (G Δ_j)_s v_i
        Hc.append((PV * DV).sum(0).cpu())
        Pc.append(PV.norm(dim=0).cpu())
        if jj == 0:                                         # repeat at half the norm: numerical noise floor
            GD2 = msf.gn_lin(net, Dp, 0.5 * snorm * a.norm_mult)
            rep = ((sc.side_rows(GD2, n)[s].double() @ V) * DV).sum(0).cpu()
            del GD2
        del Dp, GD, PV
    rec = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info[key].items()}
    rec.update({"H_cols": torch.stack(Hc).numpy(), "leak_cols": torch.stack(Pc).numpy(),
                "dnorm2": dnorm2.cpu().numpy(), "H_rep_col0": rep.numpy()})
    out["sides"][f"{i}{s}"] = rec
    Hjj = np.array([rec["H_cols"][k, j] for k, j in enumerate(info[key]["pick"])])
    sub = rec["H_cols"][:, info[key]["pick"]]
    rho = sub / np.sqrt(np.abs(np.outer(Hjj, Hjj)))
    off = rho[~np.eye(len(Hjj), dtype=bool)]
    h0, j0 = rec["H_cols"][0], info[key]["pick"][0]
    msk = np.ones(len(h0), bool); msk[j0] = False
    nf = np.linalg.norm((h0 - rep.numpy())[msk]) / np.linalg.norm(h0[msk])
    asy = np.abs(sub - sub.T)[~np.eye(len(Hjj), dtype=bool)].sum() / (np.abs(sub) + np.abs(sub.T))[~np.eye(len(Hjj), dtype=bool)].sum()
    log(f"  side {n}|{s}: repeat-at-half-norm off-diag rel diff {nf:.3f}, block asym {asy:.3f}, diag rel diff "
        f"{abs(h0[j0] - rep.numpy()[j0]) / abs(h0[j0]):.2e}")
    log(f"  side {n}|{s}: {len(Hjj)} columns, mean call {np.mean(tcall[-len(Hjj):]):.1f}s; picked-block max |ρ| "
        f"{np.abs(off).max() if len(off) else float('nan'):.3f}; κ_jj c_T/τ_j median "
        f"{np.median(Hjj / dnorm2.cpu().numpy()[info[key]['pick']] * cT / info[key]['tau'][info[key]['pick']]):.3f}")
    torch.save(out, a.out + ".pt")
log(f"GN call median {np.median(tcall):.1f}s over {len(tcall)}")
log("L6_OK")

"""Cross-check of the GN quotient paths on the theta0_gate setup (same ckpt, basis, steps, eval set as p1_gate.py).

For 3 sides of results/theta0_gate/s4500_L5_11.json (35A, 35B, 83A) and all of the gate's band directions j (its idx),
with the gate's steps D_kb = step(ζ_b), b = n_basis + kb, kb ∈ {0, 1}, and Δ_j = (D_kb,s v_j) v_jᵀ:
  exact  R_j = Δ_jᵀ G Δ_j / ‖Δ_j‖² from nlalib NetworkGN.quad_forms (JVP only), params = that side's factor
  cd     the same from metric_score's central difference net.gn at ‖Δ‖ = ‖D‖ (p1_gate's "exact own" convention)
κ_j = Σ_kb R_j ‖Δ_j‖² / Σ_kb ‖Δ_j‖² as in p1_gate. Reported: exact/cd per direction, κ_exact / gate kappa_own_exact
(gate's cd, its 3 directions), κ_exact / gate kappa_own (sign estimator through msf.gn_lin), and τ match.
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
ap.add_argument("--m", type=int, default=32)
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

import json

from nlalib.curvature import curvature_operator

from lora_playground.precond_sharpness import _hf_forward, split_contexts

G = json.load(open("/mnt/home/nghosh/lora/results/theta0_gate/s4500_L5_11.json"))["per_side"]
want = {"35A", "35B", "83A"}
wrap = msf._FactorLoRA(net)
ctx, masks = split_contexts(net.eval_batches, 10 ** 9, net.dev)
Ds = {}
for kb in (0, 1):
    D, _ = sc.step(sc.zeta(net.noise_grad(a.n_basis + kb)), "polon", "linR")
    Ds[kb] = (D, math.sqrt(msf._dot(D, D, names)))
res = {}
for key in sel:
    i, s = key
    if f"{i}{s}" not in want:
        continue
    gs = G[f"{i}{s}"]
    nb = gs["n_band"]
    idx = np.asarray(gs["idx"][:nb], int)
    n = names[i]
    V = basis[key][0]
    t = tau[key].cpu().numpy()[idx]
    op = curvature_operator("gn", wrap, ctx, None, chunk=1, params={f"{s}.{i}"}, forward=_hf_forward, mask=masks)
    for nn in names:
        net.mods[nn].weight.requires_grad_(True)
    Rx = np.zeros((2, nb)); Rc = np.zeros((2, nb)); W = np.zeros((2, nb))
    for kb in (0, 1):
        D, snorm = Ds[kb]
        DV = sc.side_rows(D, n)[s].double() @ V[:, torch.as_tensor(idx, device="cuda")]
        dirs = []
        for k, j in enumerate(idx):
            rows = (DV[:, k:k + 1] @ V[:, j:j + 1].T).float()
            dirs.append(rows if s == "A" else rows.T.contiguous())
            W[kb, k] = float((DV[:, k] ** 2).sum())
        qf = op.quad_forms([u.reshape(-1) for u in dirs], batched=False)
        Rx[kb] = 2 * qf / W[kb]
        for nn in names:
            net.mods[nn].weight.requires_grad_(True)
        for k, u in enumerate(dirs):
            Dp = {nn: (torch.zeros_like(net.fac[nn][0]), torch.zeros_like(net.fac[nn][1])) for nn in names}
            Dp[n] = (Dp[n][0], u) if s == "A" else (u, Dp[n][1])
            nrm = math.sqrt(msf._dot(Dp, Dp, names))
            Rc[kb, k] = net.gn(msf._scale(snorm / nrm, Dp, names)) / snorm ** 2
        log(f"  {i}{s} kb {kb}: exact/cd median {np.median(Rx[kb] / Rc[kb]):.4f}")
    kx = (Rx * W).sum(0) / W.sum(0)
    kc = (Rc * W).sum(0) / W.sum(0)
    kg_ex = np.asarray(gs["kappa_own_exact"][:nb], float)
    kg_se = np.asarray(gs["kappa_own"][:nb], float)
    tg = np.asarray(gs["tau"][:nb], float)
    ok = np.isfinite(kg_ex)
    r = {"exact_over_cd_dir": (Rx / Rc).ravel().tolist(), "kx_over_gate_exact": (kx[ok] / kg_ex[ok]).tolist(),
         "kc_over_gate_exact": (kc[ok] / kg_ex[ok]).tolist(), "kx_over_gate_signest": (kx / kg_se).tolist(),
         "tau_match": (t / tg).tolist()}
    res[f"{i}{s}"] = r
    iq = lambda x: f"{np.median(x):.4f} [{np.quantile(x, .25):.4f}, {np.quantile(x, .75):.4f}] n={len(x)}"
    log(f"  {i}{s} {gs['module']}|{s}: exact/cd {iq(r['exact_over_cd_dir'])}; κ_exact/gate κ_own_exact "
        f"{iq(r['kx_over_gate_exact'])}; κ_cd(here)/gate κ_own_exact {iq(r['kc_over_gate_exact'])}; κ_exact/gate "
        f"sign-est κ_own {iq(r['kx_over_gate_signest'])}; τ here/gate {iq(r['tau_match'])}")
    json.dump(res, open(a.out + ".json", "w"), indent=1)
allv = lambda k: np.concatenate([np.asarray(v[k]) for v in res.values()])
for k in ("exact_over_cd_dir", "kx_over_gate_exact", "kx_over_gate_signest"):
    x = allv(k)
    log(f"ALL {k}: median {np.median(x):.4f} IQR [{np.quantile(x, .25):.4f}, {np.quantile(x, .75):.4f}] n={len(x)}")
log("GATECHECK_OK")

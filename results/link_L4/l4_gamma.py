"""Link L4 (Lin) of the θ derivation: polon's polar noise step against its linearization, per T-eigendirection.

Per selected side s (rows: A is r x d_in, Bᵀ is r x d_out), with the gate's batches (results/theta0_gate/p1_gate.py):
  T_s = E_b[x_bᵀ x_b] from noise batches [0, n_basis) -> eigenvectors v_j; τ_j = v_jᵀ T v_j on [n_basis, n).
  ḡ = mean of all n batch gradients; ζ_b = g_b - ḡ; momentum input x_b = ḡ + a ζ_b, a = √(ν - 1/n)
  (the stationary EMA-Nesterov input, metric_score_full.nl_score).
  Real step  Δ_b = -merged_fro(F(x_b)), F(x) = msign(x S) Sᵀ (polon's polar direction, Y = S Sᵀ its applied metric).
  Linearization  L_b = R̄^-1/2 (a ζ_b) Y   (= (τC_r)^-1/2 m Y up to a scalar; the scorer's linR direction).
  Noise step ξ_b = Δ̃_b - mean_{b'≠b} Δ̃_b' (Δ̃ = -Δ, leave-one-out mean), ξlin_b likewise from L_b.
  Variant ξg_b = Δ̃_b - Δ̃(ḡ) (the brief's literal F(m_b) - F(mean m)).
  Per direction j, sums over b and rows:
    Γ_j  = Σ⟨ξ v_j, ξlin v_j⟩ / Σ‖ξlin v_j‖²            regression gain of the real noise step on the linear one
    Γ_E  = ‖ξ‖ / ‖ξlin‖ over the whole side              the uniform part (cancels in the merged-Fro norm)
    χ_j  = Γ_j / Γ_E                                     the non-uniform part, the per-direction χ inside the rule
    amp_j = √(Σ‖ξ v_j‖² / Σ‖ξlin v_j‖²) / Γ_E,  R²_j = Σ⟨ξ,ξlin⟩² / (Σ‖ξ‖² Σ‖ξlin‖²) on v_j
    g_j  = Σ⟨ξ v_j, a ζ v_j⟩ / Σ‖a ζ v_j‖²               per-row gain of the real step from momentum input to step
  (DC): relaxation per step at peak lr ζ_j = g_j κ_j / η, κ_j = τ_j / (c_T ρ_s) (Fisher, ρ_s the side's in-band
  measured (τ/κ)/c_T from the gate json, own-exact pooled), against 1 - β = 0.1.
usage: python l4_gamma.py <ckpt> <out_prefix> --modules attn|mlp [--layers 2,5,8,11,14]
"""
import argparse
import glob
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
BETA = 0.9
MODS = {"attn": ("q_proj", "k_proj", "v_proj", "o_proj"), "mlp": ("gate_proj", "up_proj", "down_proj")}

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("out")
ap.add_argument("--modules", choices=list(MODS), required=True)
ap.add_argument("--layers", default="2,5,8,11,14")
ap.add_argument("--n_basis", type=int, default=48)
ap.add_argument("--n_tau", type=int, default=48)
ap.add_argument("--max_pairs", type=int, default=0, help="process only the first N pairs (timing)")
ap.add_argument("--gate_glob", default="/mnt/home/nghosh/lora/results/theta0_gate/s4500_*.json")
a = ap.parse_args()
t0 = time.time()
log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)

# ── gate json: θ₀ and the in-band τ/κ ratio per side ──
gate = {}
for f in sorted(glob.glob(a.gate_glob)):
    d = json.load(open(f))
    assert d["ckpt"].rstrip("/") == a.ckpt.rstrip("/"), (d["ckpt"], a.ckpt)
    for k, v in d["per_side"].items():
        gate[k] = v
log(f"gate sides loaded: {len(gate)}")

# ── polon's applied metric from its own state (as p1_gate.py) ──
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
log(f"ckpt step {step} lr {lr} eta {eta:.3f} delta {delta}")


def dq8(qt, sc_, d):
    k = qt.shape[-1]
    return (qt.reshape(-1, 64, k).float() * sc_.float()[:, None, :]).reshape(-1, k)[:d]


n_all = a.n_basis + a.n_tau
net = LoraLLMNet(a.ckpt, n_batches=1, n_noise=n_all)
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
layers = [int(x) for x in a.layers.split(",")]
pairs = [i for i, n in enumerate(names) if int(re.search(r"layers\.(\d+)", n).group(1)) in layers
         and n.split(".")[-1] in MODS[a.modules]]
if a.max_pairs:
    pairs = pairs[:a.max_pairs]
sel = [(i, s) for i in pairs for s in "AB"]
log(f"{len(pairs)} pairs / {len(sel)} sides selected ({a.modules}, layers {layers})")

# ── gradient pass: ḡ, R̄ (scorer, all n), T (basis half), held-out rows kept on CPU ──
sc = Scorer(net, {"polon": metrics}, lr_eff, kinds=("linR",), rules=["polon"])
Mb = {key: None for key in sel}
held = {}
for b in range(n_all):
    gb = net.noise_grad(b)
    sc.accumulate(b, gb)
    if b < a.n_basis:
        for (i, s) in sel:
            x = sc.side_rows(gb, names[i])[s].double()
            Mb[(i, s)] = x.T @ x if Mb[(i, s)] is None else Mb[(i, s)].addmm_(x.T, x)
    else:
        held[b] = {names[i]: (gb[names[i]][0].cpu(), gb[names[i]][1].cpu()) for i in pairs}
    if b % 16 == 15:
        log(f"noise batch {b + 1}/{n_all}")
sc.finalize()
amp_in = math.sqrt(msf.NU - 1.0 / n_all)
cT = r / N_TOK
log(f"ν = {msf.NU:.4f}, input noise amplitude a = {amp_in:.4f}, c_T = {cT:.4e}")

# s_p per pair (θ₀ recompute, a check against the gate json)
s_pair = {}
for i in pairs:
    n = names[i]
    B, A = net.fac[n]
    WA = sc.direction("polon", "polar", i, "A", ps[i]["m_A"].cuda().float())
    WBt = sc.direction("polon", "polar", i, "B", ps[i]["m_B"].cuda().float().T)
    _, _, s_, _ = merged_fro_step(A[None], B[None], WA[None], WBt.T[None], lr_eff)
    s_pair[i] = float(s_.reshape(-1)[0])

SUMS = ("XL", "LL", "XX", "XZ", "ZZ", "LZ", "GL", "GG")
res, arrays = {}, {}
nb_h = a.n_tau
for i in pairs:
    tp = time.time()
    n = names[i]
    B, A = net.fac[n]
    # basis per side
    basis = {}
    for s in "AB":
        M = Mb[(i, s)] / a.n_basis
        ev, V = torch.linalg.eigh(M)
        basis[s] = (V.flip(1).float(), M.trace().item(), M.diagonal().max().item())
        Mb[(i, s)] = None
    gbar_rows = sc.side_rows(sc.gbar, n)

    def real_step(rows):                       # Δ̃ = -Δ = +s · unit polar directions, per side rows
        WA = sc.direction("polon", "polar", i, "A", rows["A"])
        WBt = sc.direction("polon", "polar", i, "B", rows["B"])
        dA, dB, _, _ = merged_fro_step(A[None], B[None], WA[None], WBt.T[None], lr_eff)
        return {"A": -dA[0].float(), "B": -dB[0].float().T}

    Dg = real_step(gbar_rows)
    Dst = {s: [] for s in "AB"}
    Lst = {s: [] for s in "AB"}
    Zst = {s: [] for s in "AB"}
    for b, gh in held.items():
        gb = {n: (gh[n][0].cuda(), gh[n][1].cuda())}
        rows = sc.side_rows(gb, n)
        z = {s: amp_in * (rows[s] - gbar_rows[s]) for s in "AB"}
        D = real_step({s: gbar_rows[s] + z[s] for s in "AB"})
        for s in "AB":
            Dst[s].append(D[s])
            Lst[s].append(sc.direction("polon", "linR", i, s, z[s]).float())
            Zst[s].append(z[s].float())
    for s in "AB":
        key = (i, s)
        V, tr_in, dmax = basis[s]
        d = V.shape[0]
        Ds, Ls, Zs = torch.stack(Dst[s]), torch.stack(Lst[s]), torch.stack(Zst[s])
        Dsum, Lsum = Ds.sum(0), Ls.sum(0)
        acc = {k: torch.zeros(d, dtype=f64, device="cuda") for k in SUMS}
        tau = torch.zeros(d, dtype=f64, device="cuda")
        for bb in range(nb_h):
            xi = Ds[bb] - (Dsum - Ds[bb]) / (nb_h - 1)
            xl = Ls[bb] - (Lsum - Ls[bb]) / (nb_h - 1)
            xg = Ds[bb] - Dg[s]
            pX, pL, pZ, pG = xi @ V, xl @ V, Zs[bb] @ V, xg @ V
            for k, (u, w) in {"XL": (pX, pL), "LL": (pL, pL), "XX": (pX, pX), "XZ": (pX, pZ), "ZZ": (pZ, pZ),
                              "LZ": (pL, pZ), "GL": (pG, pL), "GG": (pG, pG)}.items():
                acc[k] += (u.double() * w.double()).sum(0)
            xr = (Zs[bb] / amp_in + gbar_rows[s].float()) @ V            # raw batch rows g_b -> τ_j
            tau += (xr.double() ** 2).sum(0) / nb_h
        acc = {k: v.cpu().numpy() for k, v in acc.items()}
        t = tau.cpu().numpy()
        trq = r * ps[i]["Q" if s == "A" else "P"].double().sum().item()
        S = s_pair[i] * T_RUN / (2 * eta)
        th0_re = cT / S * math.sqrt(msf.NU * tr_in / (math.log(d) + GAMMA))
        g = gate.get(f"{i}{s}")
        th0 = g["theta0"] if g else th0_re
        rho = g.get("ratio_exact_band_pooled", float("nan")) if g else float("nan")
        GE = math.sqrt(acc["XX"].sum() / acc["LL"].sum())
        GEg = math.sqrt(acc["GG"].sum() / acc["LL"].sum())
        res[f"{i}{s}"] = {"name": n, "module": n.split(".")[-1], "side": s, "d": d, "theta0": th0,
                          "theta0_recomputed": th0_re, "rho_inband": rho, "s_p": s_pair[i], "Gamma_E": GE,
                          "Gamma_E_gbar": GEg, "trace_in": tr_in}
        arrays[f"{i}{s}_tau"] = t
        for k, v in acc.items():
            arrays[f"{i}{s}_{k}"] = v
        log(f"  {n} {s}: d {d} θ₀ {th0:.3e} (recomputed {th0_re:.3e}) Γ_E {GE:.4g} Γ_E(ḡ-ref) {GEg:.4g} "
            f"ρ {rho:.3f}")
        del Ds, Ls, Zs
    log(f"pair {n} done in {time.time() - tp:.1f}s")
    json.dump({"ckpt": a.ckpt, "step": step, "lr": lr, "eta": eta, "c_T": cT, "nu": msf.NU, "a": amp_in,
               "args": vars(a), "per_side": res}, open(a.out + ".json", "w"), indent=1)
    np.savez(a.out + ".npz", **arrays)
log("L4_GAMMA_OK")

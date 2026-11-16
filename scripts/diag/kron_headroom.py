"""How much does the DIAGONAL Kronecker fit of the weight-gradient moment lose?

PoLoRA models the weight-gradient second moment Σ̄ = E[vec(G) vec(G)ᵀ] of each
adapted weight matrix W (d_out x d_in) as Q ⊗ P, with P (d_out) and Q (d_in)
DIAGONAL, and observes it only through the factor gradients
g_A = s Bᵀ G (r x d_in) and g_B = s G Aᵀ (d_out x r), s = alpha / r
(`app:matnormal` eq:ours-klcoupling; `optim.py` kl_coupled branch):

    Q = (1/r) E[diag(g_Aᵀ C_B⁻¹ g_A)],  C_B = Bᵀ P B
    P = (1/r) E[diag(g_B C_A⁻¹ g_Bᵀ)],  C_A = A Q Aᵀ

This script freezes one checkpoint (A, B fixed), samples N_fit + N_eval
minibatch gradients G of the BASE weights of a few layers, fits Kronecker models
to the fit set, and scores each by held-out Gaussian NLL under N(0, Q ⊗ P) --
the log-det (KL) objective the method fits P, Q with. Differences in held-out
NLL are differences in KL(Σ̄ ‖ Q ⊗ P) up to a shared constant. Models:

  identity    P = I, Q = I                       (no curvature; reference)
  diag_trained  the P, Q diagonals the optimizer actually carried at the ckpt
  diag_obs    diagonal, coupled fixed point on g_A, g_B     (the method, batch)
  dense_obs   dense d x d, same fixed point on g_A, g_B     (separates loss (a))
  diag_full   diagonal matrix-normal MLE on the full G
  dense_full  dense matrix-normal MLE on the full G          (headroom ceiling)

diag_obs -> dense_obs isolates what the diagonal restriction loses;
dense_obs -> dense_full what observing Σ̄ only through g_A, g_B loses.

Every model is damped the way the optimizer damps (`_rdinv` variant "A"):
X̃ = X / λ_max(X) + δ I, and the NLL is taken at the optimal overall scale
(Kronecker scale is unidentifiable and the method normalizes it away):

    nll = ½ [ (log det P̃)/d_out + (log det Q̃)/d_in
              + log( mean_s tr(P̃⁻¹ G_s Q̃⁻¹ G_sᵀ) / (d_out d_in) ) ]   (nats / entry, + const)
"""
import argparse
import json
import math
import os
import re
import subprocess
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

from lora_playground.checkpoint import load_optimizer_payload
from lora_playground.data import PackingCollator
from lora_playground.spectral import lambda_max_power_iter_psd_batched
from lora_playground.training_kernel import build_peft_model
from lora_playground.utils import collect_lora_pairs_named


def ckpt_cfg(ckpt):
    cmd = json.load(open(os.path.join(ckpt, "meta.json")))["cfg_snapshot"]["command"]
    get = lambda k: re.search(rf"--{k} (\S+)", cmd).group(1)
    return dict(command=cmd, model_name=get("model_name"), data_dir=get("data_dir"),
                lora_r=int(get("lora_r")), lora_alpha=int(get("lora_alpha")),
                max_seq_length=int(get("max_seq_length")),
                batch_size=int(get("batch_size")), grad_accum_steps=int(get("grad_accum_steps")),
                precond_delta=float(get("precond_delta")))


# ── damping / Kronecker algebra (fp32, GPU) ─────────────────────────────────

def damp(X, delta):
    """X / λ_max(X) + δ I (dense) or x / max(x) + δ (diagonal vector)."""
    if X.dim() == 1:
        return X / X.max().clamp_min(1e-30) + delta
    lam, _ = lambda_max_power_iter_psd_batched(X, n_iters=30)
    Xs = 0.5 * (X + X.T) / lam.clamp_min(1e-30)
    return Xs + delta * torch.eye(X.shape[0], device=X.device)


class Factor:
    """A damped PD factor with logdet and left/right whitening."""

    def __init__(self, Xt):
        self.X = Xt
        self.diag = Xt.dim() == 1
        if self.diag:
            self.logdet = Xt.log().sum()
        else:
            self.L = torch.linalg.cholesky(Xt)
            self.logdet = 2 * self.L.diagonal().log().sum()

    def whiten_rows(self, G):
        """X^{-1/2}-style whitening of G's ROWS (X is d_out): returns W with
        ‖W‖² = tr(Gᵀ X⁻¹ G) contributions."""
        if self.diag:
            return G * self.X.rsqrt().unsqueeze(-1)
        return torch.linalg.solve_triangular(self.L, G, upper=False)

    def whiten_cols(self, G):
        if self.diag:
            return G * self.X.rsqrt()
        return torch.linalg.solve_triangular(self.L, G.mT, upper=False).mT

    def inv(self):
        if self.diag:
            return 1.0 / self.X
        return torch.cholesky_inverse(self.L)


def nll(Pf, Qf, Gs):
    d_out, d_in = Gs.shape[1], Gs.shape[2]
    tr = torch.stack([Qf.whiten_cols(Pf.whiten_rows(G)).square().sum() for G in Gs]).mean()
    return 0.5 * (Pf.logdet / d_out + Qf.logdet / d_in + torch.log(tr / (d_out * d_in))).item()


def outer_sum(Ms, Minv, side, diag):
    """side='left':  Σ_s M_s Minv M_sᵀ;  side='right': Σ_s M_sᵀ Minv M_s.
    Minv is a matrix or a diagonal vector. diag=True returns only the diagonal."""
    acc = None
    for M in Ms:
        if side == "right":
            M = M.T
        MW = M * Minv if Minv.dim() == 1 else M @ Minv
        term = (MW * M).sum(1) if diag else MW @ M.T
        acc = term if acc is None else acc + term
    return acc


def fit_full(Gs, delta, diag, iters):
    """Flip-flop matrix-normal MLE on full G samples (damped inside the loop)."""
    N, d_out, d_in = Gs.shape
    dev = Gs.device
    P = torch.ones(d_out, device=dev) if diag else torch.eye(d_out, device=dev)
    Q = torch.ones(d_in, device=dev) if diag else torch.eye(d_in, device=dev)
    for _ in range(iters):
        Qi = Factor(damp(Q, delta)).inv()
        P = outer_sum(Gs, Qi, "left", diag) / (N * d_in)
        Pi = Factor(damp(P, delta)).inv()
        Q = outer_sum(Gs, Pi, "right", diag) / (N * d_out)
    return P, Q


def fit_obs(gAs, gBs, A, B, delta, diag, iters):
    """Coupled fixed point through the factor gradients only (the method's
    estimator, run to convergence on a fixed batch instead of as an EMA)."""
    N, r, d_in = gAs.shape
    d_out = gBs.shape[1]
    dev = gAs.device
    P = torch.ones(d_out, device=dev) if diag else torch.eye(d_out, device=dev)
    Q = torch.ones(d_in, device=dev) if diag else torch.eye(d_in, device=dev)
    for _ in range(iters):
        Pt, Qt = damp(P, delta), damp(Q, delta)
        C_B = B.T @ ((Pt.unsqueeze(1) * B) if diag else Pt @ B)
        C_A = ((A * Qt) if diag else A @ Qt) @ A.T
        CBi = Factor(damp(C_B, delta)).inv()
        CAi = Factor(damp(C_A, delta)).inv()
        Q = outer_sum(gAs, CBi, "right", diag) / (N * r)
        P = outer_sum(gBs, CAi, "left", diag) / (N * r)
    return P, Q


# ── one side structured, other side held at a diagonal (mu / rank-k models) ──
#
# With the other side's damped factor X̃ fixed, the NLL depends on the free side
# Y only through the side moment
#     S_Q = (1/(N d_out)) Σ_s G_sᵀ P̃⁻¹ G_s      (Y = Q, d_in side)
#     S_P = (1/(N d_in))  Σ_s G_s Q̃⁻¹ G_sᵀ      (Y = P, d_out side)
# and nll = ½[logdet X̃/d_x + logdet Ỹ/d_y + log(tr(Ỹ⁻¹ S)/d_y)], identical to
# nll() on the samples. diag(S) is the diagonal MLE of Y given X̃; S itself
# the dense one (the side's ceiling with the other side diagonal).

def side_moment(Gs, X_other, side):
    """X_other: damped diagonal factor (vector) of the OTHER side."""
    N, d_out, d_in = Gs.shape
    if side == "Q":
        return outer_sum(Gs, 1.0 / X_other, "right", False) / (N * d_out)
    return outer_sum(Gs, 1.0 / X_other, "left", False) / (N * d_in)


def nll_side(ld_other_per, Yt, S):
    """ld_other_per = logdet(X̃_other)/d_other; Yt damped (vector or matrix)."""
    d = S.shape[0]
    if Yt.dim() == 1:
        ld, tr = Yt.log().sum(), (S.diagonal() / Yt).sum()
    else:
        L = torch.linalg.cholesky(Yt)
        ld, tr = 2 * L.diagonal().log().sum(), (torch.cholesky_inverse(L) * S).sum()
    return 0.5 * (ld_other_per + ld / d + torch.log(tr / d)).item()


def rank1_model(D, u, kappa):
    """D^{1/2}(I + (κ-1) u uᵀ) D^{1/2}, u unit in D-whitened coordinates."""
    h = D.sqrt()
    M = torch.eye(D.shape[0], device=D.device) + (kappa - 1.0) * torch.outer(u, u)
    return h.unsqueeze(1) * M * h.unsqueeze(0)


def fit_kappa(D, u, S_fit, ld_other, delta, lo=-4.0, hi=14.0, iters=40):
    """Golden-section search of log κ on the fit-set NLL (damped)."""
    f = lambda t: nll_side(ld_other, damp(rank1_model(D, u, math.exp(t)), delta), S_fit)
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return math.exp((a + b) / 2)


def side_variants(S_fit, S_eval, ld_other, delta, ks=(1, 4, 16, 64), mu=None):
    """Models of one side Y given the other side fixed (diagonal), all damped:
      diag      diag(S_fit)                         (diagonal MLE given the other side)
      dense     S_fit                               (dense MLE given the other side; ceiling)
      rk{k}     D^{1/2}(I + V_k(Λ_k/σ² - I)V_kᵀ)D^{1/2}: V_k the top-k eigvecs of the D-whitened
                W = D^{-1/2} S_fit D^{-1/2} (D = diag S_fit), Λ_k their eigenvalues, σ² the mean of
                the rest (the MLE for fixed V_k, complement left at the diagonal). Not
                structure_kl.lowrank: that sets the complement at the geometric mean of the
                eigenvalues, KL-optimal against a known dense truth, and with a sampled S_fit the
                small sampled eigenvalues drag it down and the held-out NLL gets worse than diag.
      top1      diag(S_fit) + rank-1 along the top whitened eigvec, κ fit (1-D, fit NLL)
      mu        diag(S_fit) + rank-1 along u = D^{-1/2}μ/‖·‖, κ fit (1-D, fit NLL)
    Returns (nll dict {name: (fit, eval)}, geometry dict)."""
    D = S_fit.diagonal().clamp_min(1e-30)
    d = D.numel()
    models = {"diag": D, "dense": S_fit}
    s = D.rsqrt()
    W = s.unsqueeze(1) * S_fit * s.unsqueeze(0)
    lam, V = torch.linalg.eigh(0.5 * (W + W.T))  # ascending; tr W = d
    h = D.sqrt()
    for k in ks:
        Vk, lk = V[:, -k:], lam[-k:]
        sig2 = (lam.sum() - lk.sum()) / (d - k)
        M = torch.eye(d, device=D.device) + (Vk * (lk / sig2 - 1)) @ Vk.T
        models[f"rk{k}"] = h.unsqueeze(1) * M * h.unsqueeze(0)
    u_top = V[:, -1]
    geo = dict(top_whitened_eig=float(lam[-1]), top4_whitened_eig_share=float(lam[-4:].sum() / d))
    k_top = fit_kappa(D, u_top, S_fit, ld_other, delta)
    models["top1"] = rank1_model(D, u_top, k_top)
    geo["kappa_top1"] = k_top
    if mu is not None:
        u_mu = mu * s
        u_mu = u_mu / u_mu.norm()
        k_mu = fit_kappa(D, u_mu, S_fit, ld_other, delta)
        models["mu"] = rank1_model(D, u_mu, k_mu)
        geo.update(kappa_mu=k_mu, cos2_mu_top=float((u_mu @ u_top) ** 2),
                   # u_muᵀ W u_mu (W has mean eigenvalue 1)
                   rayleigh_mu=float(u_mu @ W @ u_mu))
    out = {}
    for name, Y in models.items():
        Yt = damp(Y, delta)
        out[name] = (nll_side(ld_other, Yt, S_fit), nll_side(ld_other, Yt, S_eval))
    return out, geo


# ── gradient collection ─────────────────────────────────────────────────────

def collect(model, targets, dl_iter, n, accum, dev):
    """n minibatch gradients per target, each the mean over `accum`
    microbatches (the training step's gradient). Stored fp32 on CPU."""
    out = {name: [] for name in targets}
    bufs = {name: torch.zeros_like(t["W"], dtype=torch.float32) for name, t in targets.items()}
    for s in range(n):
        for b in bufs.values():
            b.zero_()
        for _ in range(accum):
            batch = {k: v.to(dev, non_blocking=True) for k, v in next(dl_iter).items()}
            loss = model(**batch).loss / accum
            loss.backward()
            for name, t in targets.items():
                bufs[name].add_(t["W"].grad.float())
                t["W"].grad = None
        for name in targets:
            out[name].append(bufs[name].cpu().clone())
        if s == 0 or (s + 1) % 8 == 0:
            print(json.dumps({"event": "collect", "sample": s + 1, "of": n}), flush=True)
    return {k: torch.stack(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="a ckpt_step<N> directory")
    ap.add_argument("--layers", default="3,14,25")
    ap.add_argument("--modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    ap.add_argument("--n_fit", type=int, default=64)
    ap.add_argument("--n_eval", type=int, default=32)
    ap.add_argument("--micro_batch", type=int, default=None,
                    help="sequences per forward; default = the run's batch_size. The "
                         "minibatch is always batch_size * grad_accum_steps sequences.")
    ap.add_argument("--deltas", default=None, help="comma list; default = run's precond_delta,1e-3,1e-2")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--data_offset", type=int, default=5_000_000,
                    help="first packed row of the contiguous block used. The run drew its "
                         "rows shuffled over the whole set, so overlap is small, not zero.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = ckpt_cfg(a.ckpt)
    deltas = ([float(x) for x in a.deltas.split(",")] if a.deltas
              else sorted({cfg["precond_delta"], 1e-3, 1e-2}))
    dev = torch.device("cuda")
    torch.manual_seed(0)

    peft = build_peft_model(
        model_name=cfg["model_name"], training_mode="lora", target_modules="all-linear",
        lora_r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0,
        dtype=torch.bfloat16, attn_implementation="sdpa", use_liger=False,
        liger_flce=False, gradient_checkpointing=False, compile_mode=None,
        device=dev, world_size=1, local_rank=0)
    bare, model = peft.bare_model, peft.train_model
    bare.load_adapter(os.path.join(a.ckpt, "adapter"), adapter_name="default", is_trainable=False)
    bare.set_adapter("default")
    model.train()
    for p in bare.parameters():
        p.requires_grad_(False)

    # pair index -> trained diagonal P, Q (optimizer.pair_state is keyed by the
    # collect_lora_pairs order).
    pair_state = load_optimizer_payload(a.ckpt)["pair_state"]
    named = collect_lora_pairs_named(bare, "default")
    layers = [int(x) for x in a.layers.split(",")]
    mods = a.modules.split(",")
    targets = {}
    for i, (A, B, name) in enumerate(named):
        m = re.search(r"layers\.(\d+)\..*?(\w+_proj)\[", name)
        if not m or int(m.group(1)) not in layers or m.group(2) not in mods:
            continue
        mod = bare.get_submodule(name.split("[")[0])
        W = mod.base_layer.weight
        W.requires_grad_(True)
        st = pair_state[i]
        # Pre-rename checkpoints spell P, Q as D_out, D_in
        # (CurvatureWhitenLoRA.PAIR_STATE_ALIASES).
        P_tr = st["P"] if "P" in st else st["D_out"]
        Q_tr = st["Q"] if "Q" in st else st["D_in"]
        assert P_tr.shape == (B.shape[0],) and Q_tr.shape == (A.shape[1],), name
        targets[name] = dict(W=W, A=A.detach().float(), B=B.detach().float(),
                             s=float(mod.scaling["default"]),
                             P_tr=P_tr.float(), Q_tr=Q_tr.float())
    assert len(targets) == len(layers) * len(mods), (len(targets), list(targets)[:3])
    print(json.dumps({"event": "targets", "n": len(targets), "ckpt": a.ckpt}), flush=True)

    mb = a.micro_batch or cfg["batch_size"]
    seqs = cfg["batch_size"] * cfg["grad_accum_steps"]
    assert seqs % mb == 0
    accum = seqs // mb
    ds = load_from_disk(os.path.join(cfg["data_dir"], "train"))
    n_rows = (a.n_fit + a.n_eval) * seqs
    start = min(a.data_offset, len(ds) - n_rows)
    ds = ds.select(range(start, start + n_rows))
    dl = DataLoader(ds, batch_size=mb, shuffle=False, num_workers=2,
                    collate_fn=PackingCollator(seq_length=cfg["max_seq_length"],
                                               mask_dtype=torch.bfloat16))
    it = iter(dl)
    t0 = time.time()
    G_fit = collect(model, targets, it, a.n_fit, accum, dev)
    G_eval = collect(model, targets, it, a.n_eval, accum, dev)
    t_collect = time.time() - t0
    for t in targets.values():
        t["W"].requires_grad_(False)
    del model, bare, peft
    torch.cuda.empty_cache()

    results = []
    for name, t in targets.items():
        Gf = G_fit[name].to(dev)
        Ge = G_eval[name].to(dev)
        A, B, s = t["A"].to(dev), t["B"].to(dev), t["s"]
        gA = s * torch.einsum("or,noi->nri", B, Gf)
        gB = s * torch.einsum("noi,ri->nor", Gf, A)
        d_out, d_in = Gf.shape[1:]
        for delta in deltas:
            fits = {
                "identity": (torch.ones(d_out, device=dev), torch.ones(d_in, device=dev)),
                "diag_trained": (t["P_tr"].to(dev), t["Q_tr"].to(dev)),
                "diag_obs": fit_obs(gA, gB, A, B, delta, True, a.iters),
                "dense_obs": fit_obs(gA, gB, A, B, delta, False, a.iters),
                "diag_full": fit_full(Gf, delta, True, a.iters),
                "dense_full": fit_full(Gf, delta, False, a.iters),
            }
            row = dict(module=name, d_out=d_out, d_in=d_in, delta=delta)
            for k, (P, Q) in fits.items():
                Pf, Qf = Factor(damp(P, delta)), Factor(damp(Q, delta))
                row[f"{k}_fit"] = nll(Pf, Qf, Gf)
                row[f"{k}_eval"] = nll(Pf, Qf, Ge)
            results.append(row)
            print(json.dumps(row), flush=True)
        del Gf, Ge, gA, gB
        torch.cuda.empty_cache()

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), ckpt_cfg=cfg, git_commit=commit, micro_batch=mb, accum=accum,
                   seconds_collect=t_collect, results=results), open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "out": a.out, "seconds_collect": t_collect}), flush=True)


if __name__ == "__main__":
    main()

"""Which LoRA step rule gives the largest expected one-step loss decrease under gradient noise and Gauss-Newton curvature?

QUANTITY. For a step rule R mapping a factor gradient draw g (one B128 step's (g_A, g_B) per pair) to a merged unit
step Δ_R(g) = (dA, dB) per pair (merged_fro_step at lr 1: ||scale (B dA + dB A)||_F = 1 per pair, optim.py:1544-1577,
the recipe's --cw_merged_fro magnitude), the best-scale decrease
    D(R) = (E_g<Ḡ, Δ_R(g)>)² / (2 E_g[Δ_R(g)ᵀ H Δ_R(g)])
is the loss decrease of the step η* Δ_R at the optimal global scale η* = -E<Ḡ,Δ>/E[ΔᵀHΔ] in the local quadratic model.
  Ḡ   true mean factor gradient: the B128 mean from the dside_kl_fit accumulators (1536 microbatches = 48 B128 draws,
      rows 300000-306143), disjoint from the draws g (rows from --draw_offset) and from the curvature contexts
  H   exact Gauss-Newton of the token-mean CE in factor coordinates: ΔᵀHΔ = mean_t J_tΔᵀ(diag p_t - p_t p_tᵀ)J_tΔ,
      J_tΔ by forward-mode JVP (torch.func.jvp) of the logits along the LoRA perturbation (B dA + dB A) x, injected as a
      tangent at each lora_B output (hook_jvp_quads; checked against a parameter-tangent JVP in --smoke)
  pair: one pair's Δ (other pairs 0). global: all selected pairs at once with ONE scale (lr is global), cross-pair curvature in.
Expectations: numerator over all draws; denominator over the first --n_h draws, each on its own --ctx_per_draw
contexts (so draws and contexts are sampled jointly). Bootstrap over draws (paired across rules) for CIs.

RULES (pre-magnitude directions W_A (r x d_in), W_B (d_out x r), then merged_fro_step). Symbols: M = the fed gradient
(single draw g, or the momentum input m̂ = β(βm + (1-β)g) + (1-β)g of --cw_nesterov, optim.py:3770-3778); Nyström d-side
metric Q̂ = D_A^1/2 R_A D_A^1/2 (A side), P̂ likewise (B), R = I + U(K-I)Uᵀ (metric_vs_truth.used_state);
x·F_A = (x D_A^-1/2) R_A^-1/2 the optimizer's whitener (optim.py:3898-3903, 3925-3928: diag then _lowrank_isqrt);
C_B = Bᵀ P̂ B, C_A = A Q̂ Aᵀ, C^-1/2 with eigenvalue floor δ λ_max (product r slots, rside_snr.recon_pair).
  recipe      W_A = msign(M F_A) F_Aᵀ                       one-sided precond (optim.py:2014-2027)
  rwhite      W_A = C_B^-1/2 msign(C_B^-1/2 M F_A) F_Aᵀ       precond product (r side whitened)
  diag        recipe with U = 0 (D only: the diagonal one-sided metric, PoLoRA-type)
  nom_rwhite  W_A = C_B^-1/2 M Q̂^-1/2                        no msign, Shampoo-style −1/2 both sides (optim.py:1961-1968)
  nom_rwhite_f  C_B^-1/2 M F_A                               same with the optimizer's whitener F_A for Q̂^-1/2
  nom_rid     W_A = M Q̂^-1/2                                 no msign, d side only
  nom_rid_f   M F_A
  gate_pre    W_A = msign(Γ_B M F_A) F_Aᵀ                     r-side SNR gate before msign
  gate_post   W_A = Γ_B msign(M F_A) F_Aᵀ                     r-side SNR gate after msign (the gated analogue of rwhite's
                                                              outer C_B^-1/2)
  muon        W_A = msign(M)                                  identity both sides
  B side mirrored (W_B = F_Bᵀ msign(F_B M) etc., r factors on the right).
Γ_B = E diag(γ) Eᵀ, E = eigenvectors of C_B, γ_j = (SNR_j/(1+SNR_j))^1/2, SNR_j = per-draw SNR of e_jᵀ(g_A F_A)
(rside_snr.snr_batch), cross-fitted: draws of one half are gated with the SNR of the other half. Γ_A likewise (C_A).

Usage (GPU): python scripts/diag/step_rule_efficiency.py --ckpt <ckpt_stepN> --acc <a.pt>,<b.pt> --out <json>
             python scripts/diag/step_rule_efficiency.py --summarize results/step_rule_efficiency
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers

from nlalib.polar import msign  # noqa: E402
from nlalib.spd import damped_inv_power  # noqa: E402

RULES = ["recipe", "rwhite", "diag", "nom_rwhite", "nom_rwhite_f", "nom_rid", "nom_rid_f", "gate_pre", "gate_post",
         "muon"]
BRIEF = {"recipe": "1", "rwhite": "2", "diag": "3", "nom_rwhite": "4", "nom_rwhite_f": "4f", "nom_rid": "5",
         "nom_rid_f": "5f", "gate_pre": "6a", "gate_post": "6b", "muon": "7"}


def log(**kw):
    print(json.dumps(kw), flush=True)


# ── step rules (CPU-testable) ──────────────────────────────────────────────────────────────────────────────────────

class SideOps:
    """Per-pair operators. A side: q = D_A^-1/2 (d_in), U_A (d_in x k), kA = K^-1/2 - 1, Qh = Q̂^-1/2 (dense, or None);
    B side mirrored; CBh = C_B^-1/2, CAh = C_A^-1/2 (r x r); EB, EA their eigenvectors; GB, GA gates (r x r or None)."""

    def __init__(self, A, B, sA, sB, delta, sym=True):
        DA, UA, KA = sA
        DB, UB, KB = sB
        self.qA, self.pB = DA.rsqrt(), DB.rsqrt()
        self.UA, self.kA = (UA, KA.rsqrt() - 1) if UA is not None else (None, None)
        self.UB, self.kB = (UB, KB.rsqrt() - 1) if UB is not None else (None, None)
        Ph = metric_half(DB, UB, KB, B, right=False)       # P̂^1/2-type factor: Bᵀ P̂ B = (D^1/2 B)ᵀ R (D^1/2 B)
        Qh_ = metric_half(DA, UA, KA, A, right=True)
        self.CBh = damped_inv_power(Ph, 0.5, delta, relative_to="max")
        self.CAh = damped_inv_power(Qh_, 0.5, delta, relative_to="max")
        self.EB = torch.linalg.eigh(Ph.double())[1].to(A.dtype)
        self.EA = torch.linalg.eigh(Qh_.double())[1].to(A.dtype)
        self.Qh = damped_inv_power(dense_metric(DA, UA, KA), 0.5, 0.0, relative_to="max") if sym else None
        self.Ph = damped_inv_power(dense_metric(DB, UB, KB), 0.5, 0.0, relative_to="max") if sym else None
        self.GB = self.GA = None

    def RA(self, x):            # x R_A^-1/2   (x: r x d_in)
        return x if self.UA is None else x + ((x @ self.UA) * self.kA) @ self.UA.T

    def LB(self, x):            # R_B^-1/2 x   (x: d_out x r)
        return x if self.UB is None else x + self.UB @ ((self.UB.T @ x) * self.kB.unsqueeze(1))

    def zA(self, M):            # M F_A
        return self.RA(M * self.qA)

    def zB(self, M):            # F_B M
        return self.LB(M * self.pB.unsqueeze(1))

    def set_gates(self, gB, gA):
        self.GB = (self.EB * gB) @ self.EB.T
        self.GA = (self.EA * gA) @ self.EA.T


def dense_metric(D, U, K):
    s = D.sqrt()
    R = torch.eye(D.shape[0], dtype=D.dtype, device=D.device)
    if U is not None:
        R = R + (U * (K - 1.0)) @ U.T
    return s.unsqueeze(1) * R * s.unsqueeze(0)


def metric_half(D, U, K, X, right):
    """X Q̂ Xᵀ (right: X = A, r x d) or Xᵀ P̂ X (X = B, d x r) for Q̂/P̂ = D^1/2 (I + U(K-I)Uᵀ) D^1/2, no dense d x d."""
    Y = (X * D.sqrt()) if right else (X * D.sqrt().unsqueeze(1)).T          # r x d
    G = Y @ Y.T
    if U is not None:
        V = Y @ U
        G = G + (V * (K - 1.0)) @ V.T
    return 0.5 * (G + G.T)


def direction(rule, o, MA, MB):
    """Pre-magnitude directions (W_A, W_B) of `rule` (module docstring) for inputs MA (r x d_in), MB (d_out x r)."""
    pB = o.pB.unsqueeze(1)
    if rule == "recipe":
        return o.RA(msign(o.zA(MA))) * o.qA, o.LB(msign(o.zB(MB))) * pB
    if rule == "rwhite":
        return (o.RA(o.CBh @ msign(o.zA(o.CBh @ MA))) * o.qA,
                o.LB(msign(o.zB(MB @ o.CAh)) @ o.CAh) * pB)
    if rule == "diag":
        return msign(MA * o.qA) * o.qA, (msign(MB * pB)) * pB
    if rule == "nom_rwhite":
        return (o.CBh @ MA) @ o.Qh, o.Ph @ (MB @ o.CAh)
    if rule == "nom_rwhite_f":
        return o.zA(o.CBh @ MA), o.zB(MB @ o.CAh)
    if rule == "nom_rid":
        return MA @ o.Qh, o.Ph @ MB
    if rule == "nom_rid_f":
        return o.zA(MA), o.zB(MB)
    if rule == "gate_pre":
        return o.RA(msign(o.zA(o.GB @ MA))) * o.qA, o.LB(msign(o.zB(MB @ o.GA))) * pB
    if rule == "gate_post":
        return o.RA(o.GB @ msign(o.zA(MA))) * o.qA, o.LB(msign(o.zB(MB)) @ o.GA) * pB
    if rule == "muon":
        return msign(MA), msign(MB)
    raise ValueError(rule)


def unit_step(A, B, WA, WB, scale, lora_plus):
    """merged_fro_step at lr 1: (dA, dB) with ||scale (B dA + dB A)||_F = 1 (unless the cancellation floor binds)."""
    from lora_playground.optim import merged_fro_step
    dA, dB, s, hit = merged_fro_step(A[None], B[None], WA[None], WB[None], 1.0, scale, lora_plus)
    return dA[0], dB[0], bool(hit[0])


def snr_gate(P):
    """γ_j = (SNR_j / (1 + SNR_j))^1/2 from K draws P (K x r x d) of r direction rows (rside_snr.snr_batch), SNR<0 -> 0."""
    from rside_snr import snr_batch
    snr = snr_batch(P.double())[0].clamp_min(0)
    return (snr / (1 + snr)).sqrt().to(P.dtype), snr


def best_scale(num, den):
    """D = (mean num)² / (2 mean den) with η* = -mean num / mean den; num, den: (..., n) per-draw values."""
    n, d = num.mean(-1), den.mean(-1)
    return n * n / (2 * d), -n / d


# ── JVP of the GN form along LoRA perturbations (batched tangents via hooks) ─────────────────────────────────────

class TangentHooks:
    """Forward hooks that add t_b · scale · (B dA_b x + dB_b A x) to each adapted module's LoRA branch for batch element b
    (lora_B output; peft multiplies it by `scaling`, so the hook adds (B dA + dB A) x and peft applies the scale).
    `self.plan[i] = (batch_idx (n,), dA (n, r, d_in), dB (n, d_out, r))`; `self.t` = the jvp input (Kb,)."""

    def __init__(self, mods):                       # mods: {pair i: (lora_A Linear, lora_B Linear)}
        self.plan, self.t, self.x = {}, None, {}
        self.handles = []
        for i, (mA, mB) in mods.items():
            self.handles.append(mA.register_forward_hook(self._fa(i)))
            self.handles.append(mB.register_forward_hook(self._fb(i)))

    def _fa(self, i):
        def f(m, inp, out):
            if i in self.plan:
                self.x[i] = inp[0]
        return f

    def _fb(self, i):
        def f(m, inp, out):
            if i not in self.plan:
                return None
            bi, dA, dB = self.plan[i]
            x, z = self.x.pop(i)[bi], inp[0][bi]            # x: n x T x d_in, z = A x: n x T x r
            B = m.weight
            delta = torch.bmm(x, dA.transpose(1, 2).to(x.dtype)) @ B.T.to(x.dtype) \
                + torch.bmm(z, dB.transpose(1, 2).to(z.dtype))
            delta = self.t[bi].view(-1, 1, 1).to(delta.dtype) * delta
            return out.index_add(0, bi, delta)
        return f

    def remove(self):
        for h in self.handles:
            h.remove()


def gn_quad_tokens(h, dh, W, mask):
    """Σ over masked positions of dzᵀ(diag p - p pᵀ)dz, z = h Wᵀ (fp32), per batch element. h, dh: (Kb, T, H);
    mask: (Kb, T) bool (positions whose next token is supervised)."""
    out = []
    for b in range(h.shape[0]):
        hb, db = h[b][mask[b]].float(), dh[b][mask[b]].float()
        acc = torch.zeros((), dtype=torch.float64, device=h.device)
        for s in range(0, hb.shape[0], 1024):
            z = hb[s:s + 1024] @ W.T
            dz = db[s:s + 1024] @ W.T
            p = torch.softmax(z, -1)
            c = dz - (p * dz).sum(-1, keepdim=True)
            acc += (p * c * c).sum().double()
            del z, dz, p, c
        out.append(acc)
    return torch.stack(out)


def hook_jvp_quads(causal, hooks, ctx, elems, W):
    """elems: list of (ctx index c, {pair i: (dA, dB)}). Returns (quad sums (n,), token counts (n,))."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    dev = W.device
    cidx = torch.tensor([c for c, _ in elems], device=dev)
    ids = ctx["input_ids"][cidx]
    pos = ctx["position_ids"][cidx]
    am = ctx["attention_mask"][cidx]
    lab = ctx["labels"][cidx]
    mask = torch.zeros_like(lab, dtype=torch.bool)
    mask[:, :-1] = lab[:, 1:] != -100
    plan = {}
    for b, (_, st) in enumerate(elems):
        for i, (dA, dB) in st.items():
            plan.setdefault(i, ([], [], []))
            plan[i][0].append(b); plan[i][1].append(dA); plan[i][2].append(dB)
    hooks.plan = {i: (torch.tensor(v[0], device=dev), torch.stack(v[1]), torch.stack(v[2])) for i, v in plan.items()}

    def f(t):
        hooks.t = t
        with sdpa_kernel(SDPBackend.MATH):
            return causal.model(input_ids=ids, position_ids=pos, attention_mask=am).last_hidden_state

    t0 = torch.zeros(len(elems), device=dev, dtype=torch.float32)
    with torch.no_grad():
        h, dh = torch.func.jvp(f, (t0,), (torch.ones_like(t0),))
    hooks.plan, hooks.t, hooks.x = {}, None, {}
    q = gn_quad_tokens(h, dh, W, mask)
    return q, mask.sum(1).double()


# ── GPU pass ───────────────────────────────────────────────────────────────────────────────────────────────────────

def load_gbar(acc_files, idx, dev):
    """Ḡ per pair: accum · Σ_i g_i / M over the accumulators' microbatches (g_i = 1/accum of a microbatch mean)."""
    pays = [torch.load(f, weights_only=False, mmap=True) for f in acc_files]
    M = sum(p["meta"]["M"] for p in pays)
    accum = pays[0]["meta"]["accum"]
    out = {}
    for i in idx:
        SA = sum(p["acc"][f"{i}|SA{h}"].float() for p in pays for h in (0, 1))
        SB = sum(p["acc"][f"{i}|SB{h}"].float() for p in pays for h in (0, 1))
        out[i] = (accum * SA / M).to(dev), (accum * SB / M).to(dev)
    meta = dict(M=M, accum=accum, step=pays[0]["meta"]["step"], data_start=[p["meta"]["data_start"] for p in pays])
    used = {k: v for k, v in pays[0]["used"].items()}
    return out, meta, used


def gpu_pass(a):
    from datasets import load_from_disk
    from torch.utils.data import DataLoader

    from metric_vs_truth import _NoStep, run_args, used_state
    from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
    from lora_playground.data import PackingCollator
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer
    from lora_playground.training_kernel import run_one_train_step
    from lora_playground.utils import collect_lora_pairs_named

    t0 = time.time()
    dev = torch.device("cuda")
    ra, cmd = run_args(a.ckpt)
    assert ra.precond == "one-sided" and ra.cw_merged_fro and ra.cw_nesterov, (ra.precond, ra.cw_merged_fro)
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare, model = peft.bare_model, peft.train_model
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    named = collect_lora_pairs_named(bare, "default")
    assert len(named) == len(opt.pairs) and all(n[0] is p[0] for n, p in zip(named, opt.pairs))
    layers = [int(x) for x in a.layers.split(",")]
    idx, names = [], {}
    for i, (_, _, name) in enumerate(named):
        m = re.search(r"layers\.(\d+)\..*?(\w+_proj)", name)
        if m and int(m.group(1)) in layers and m.group(2) in a.modules.split(","):
            idx.append(i); names[i] = (int(m.group(1)), m.group(2))
    ck = read_checkpoint(a.ckpt)
    apply_checkpoint(ck, bare_model=bare, optimizer=opt)
    step_T = int(opt.pair_state[0]["step"])
    used = used_state(opt, idx)
    scale, lora_plus, beta1 = float(opt.cw_merged_lora_scale), float(opt.lora_plus_multiplier), float(ra.beta1)
    delta = float(opt.delta)
    gbar, gmeta, used_acc = load_gbar(a.acc.split(","), idx, dev)
    assert gmeta["step"] == step_T, (gmeta["step"], step_T)
    used_match = max((used_acc[f"{i}|{s}"][0].float() - used[(i, s)][0]).abs().max().item() for i in idx for s in "AB")
    assert used_match < 1e-6, used_match
    AB = {i: (opt.pairs[i][0].detach().float(), opt.pairs[i][1].detach().float()) for i in idx}
    ops = {}
    for i in idx:
        sA = tuple(None if x is None else x.to(dev).float() for x in used[(i, "A")][:3])
        sB = tuple(None if x is None else x.to(dev).float() for x in used[(i, "B")][:3])
        ops[i] = {"nys": SideOps(*AB[i], sA, sB, delta, sym=True),
                  "diag": SideOps(*AB[i], (sA[0], None, None), (sB[0], None, None), delta, sym=False)}
    mom = {i: (used[(i, "A")][4].to(dev).float(), used[(i, "B")][4].to(dev).float()) for i in idx}
    log(event="loaded", step=step_T, used_match=used_match, scale=scale, lora_plus=lora_plus, beta1=beta1, delta=delta,
        gbar_M=gmeta["M"], sec=round(time.time() - t0, 1))

    # ---- gradient draws (B128, production accumulation, no clip; the clip factor is recorded and applied below)
    accum, rows_per = ra.grad_accum_steps, ra.batch_size * ra.grad_accum_steps
    ds = load_from_disk(os.path.join(ra.data_dir, "train"))
    n_rows = a.n_draws * rows_per
    assert a.draw_offset + n_rows <= a.ctx_offset and a.ctx_offset + 4096 <= len(ds) and a.draw_offset >= 306144 + 64 * 128
    coll = PackingCollator(seq_length=ra.max_seq_length, mask_dtype=torch.bfloat16)
    dl = DataLoader(ds.select(range(a.draw_offset, a.draw_offset + n_rows)), batch_size=ra.batch_size, shuffle=False,
                    num_workers=2, drop_last=True, collate_fn=coll)
    it = iter(dl)
    lora_all = [p for A, B in opt.pairs for p in (A, B)]
    nostep = _NoStep(lora_all)
    G = {i: ([], []) for i in idx}
    clipf, gnorms = [], []
    model.train()
    td = time.time()
    real = None
    for n in range(a.n_draws):
        _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=accum, max_grad_norm=None, device=dev)
        with torch.no_grad():
            gn = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(p.grad.float()) for p in lora_all])).item()
            c = min(1.0, ra.max_grad_norm / (gn + 1e-6)) if ra.max_grad_norm and ra.max_grad_norm > 0 else 1.0
            gnorms.append(gn); clipf.append(c)
            for i in idx:
                G[i][0].append(opt.pairs[i][0].grad.detach().float().clone())
                G[i][1].append(opt.pairs[i][1].grad.detach().float().clone())
        if n == 0:
            real = realized_steps(a, ra, opt, ck, bare, peft, eff, svd_rank, idx, build_optimizer_from_args,
                                  apply_checkpoint)
        if n == 0 or (n + 1) % 8 == 0:
            log(event="draw", n=n + 1, gnorm=gn, sec=round(time.time() - td, 1))
    model.zero_grad(set_to_none=True)
    G = {i: (torch.stack(G[i][0]), torch.stack(G[i][1])) for i in idx}
    clipf = torch.tensor(clipf, device=dev)
    N = a.n_draws
    # sanity: Ḡ against the mean of the fresh draws, relative to the draw noise
    gsan = {}
    for i in idx:
        gA, gB = G[i]
        mean = torch.cat([gA.mean(0).flatten(), gB.mean(0).flatten()])
        gb = torch.cat([x.flatten() for x in gbar[i]])
        noise2 = (torch.cat([gA.flatten(1), gB.flatten(1)], 1) - mean).square().sum(1).mean().item() / N
        gsan[i] = dict(cos=(mean @ gb / (mean.norm() * gb.norm())).item(), rel_diff=((mean - gb).norm() / gb.norm()).item(),
                       rel_noise_of_mean=(noise2 ** 0.5) / gb.norm().item())

    # ---- gates: cross-fitted SNR per r direction (basis = eigvecs of C_B / C_A) on the recipe's whitened gradient
    halves = (torch.arange(N, device=dev) % 2 == 0, torch.arange(N, device=dev) % 2 == 1)
    gates, snr_rec = {}, {}
    for i in idx:
        o = ops[i]["nys"]
        PA = torch.stack([o.EB.T @ o.zA(g) for g in G[i][0]])                       # N x r x d_in
        PB = torch.stack([(o.zB(g) @ o.EA).T for g in G[i][1]])                     # N x r x d_out
        gates[i] = []
        for h in range(2):
            fit = halves[1 - h]
            gB_, sB_ = snr_gate(PA[fit])
            gA_, sA_ = snr_gate(PB[fit])
            gates[i].append((gB_, gA_))
            if h == 0:
                snr_rec[i] = dict(A_med=sB_.median().item(), A_top8=sB_.sort(descending=True)[0][:8].mean().item(),
                                  A_frac_pos=(sB_ > 0).float().mean().item(), B_med=sA_.median().item(),
                                  B_top8=sA_.sort(descending=True)[0][:8].mean().item(),
                                  gate_A_med=gB_.median().item(), gate_B_med=gA_.median().item())
        del PA, PB

    # ---- unit steps, numerators; keep the steps of the first n_h draws for the curvature pass
    variants = ["single", "momentum"]
    num = {v: {r: torch.zeros(len(idx), N, device=dev, dtype=torch.float64) for r in RULES} for v in variants}
    hits = {v: {r: 0 for r in RULES} for v in variants}
    keep = {v: {r: [dict() for _ in range(a.n_h)] for r in RULES} for v in variants}
    cos_real = {}
    for j, i in enumerate(idx):
        A, B = AB[i]
        GA, GB = gbar[i]
        for n in range(N):
            gA, gB = clipf[n] * G[i][0][n], clipf[n] * G[i][1][n]
            inputs = {"single": (gA, gB),
                      "momentum": (beta1 * (beta1 * mom[i][0] + (1 - beta1) * gA) + (1 - beta1) * gA,
                                   beta1 * (beta1 * mom[i][1] + (1 - beta1) * gB) + (1 - beta1) * gB)}
            h = n % 2
            for v, (MA, MB) in inputs.items():
                for r in RULES:
                    o = ops[i]["diag" if r == "diag" else "nys"]
                    if r.startswith("gate"):
                        o.set_gates(*gates[i][h])
                    WA, WB = direction(r, o, MA, MB)
                    dA, dB, hit = unit_step(A, B, WA, WB, scale, lora_plus)
                    hits[v][r] += hit
                    num[v][r][j, n] = (GA * dA).sum().double() + (GB * dB).sum().double()
                    if n < a.n_h:
                        keep[v][r][n][i] = (dA.to(torch.bfloat16), dB.to(torch.bfloat16))
                    if n == 0 and v == "momentum" and r in ("recipe", "rwhite") and real is not None:
                        rA, rB = real[r][i]
                        cos_real.setdefault(r, {})[i] = (
                            ((rA * dA).sum() + (rB * dB).sum()) / (torch.cat([rA.flatten(), rB.flatten()]).norm()
                                                                   * torch.cat([dA.flatten(), dB.flatten()]).norm())
                        ).item()
    log(event="numerators", sec=round(time.time() - t0, 1),
        recipe_single_mean=num["single"]["recipe"].sum(0).mean().item(), cos_real=cos_real)
    del G

    # ---- curvature: exact GN by JVP for each (variant, rule, draw < n_h) x {each pair, global} on that draw's contexts
    model.eval()
    causal = bare.get_base_model() if hasattr(bare, "get_base_model") else bare
    W = causal.lm_head.weight.detach().float()
    rows = list(range(a.ctx_offset, a.ctx_offset + a.n_h * a.ctx_per_draw))
    ctx = coll([ds[k] for k in rows])
    ctx = {k: v.to(dev) for k, v in ctx.items()}
    mods = {}
    for i in idx:
        mA, mB = None, None
        for mname, mod in bare.named_modules():
            if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}) and mod.lora_A["default"].weight is opt.pairs[i][0]:
                mA, mB = mod.lora_A["default"], mod.lora_B["default"]
                assert abs(mod.scaling["default"] - scale) < 1e-12, (mod.scaling, scale)
                break
        assert mA is not None
        mods[i] = (mA, mB)
    hooks = TangentHooks(mods)
    if a.smoke:
        smoke_jvp(a, causal, bare, hooks, ctx, keep, W, idx, opt, dev)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    quad = {}
    for phase, prules in enumerate(PHASES):
        elems = []          # (variant, rule, draw n, target: pair i or "global", ctx index)
        for v in variants:
            for r in prules:
                for n in range(a.n_h):
                    for tgt in idx + ["global"]:
                        for c in range(a.ctx_per_draw):
                            elems.append((v, r, n, tgt, n * a.ctx_per_draw + c))
        jvp_phase(a, causal, hooks, ctx, keep, W, elems, quad)
        done = [r for ph in PHASES[:phase + 1] for r in ph]
        den = {}
        for v in variants:
            for r in done:
                for tgt in idx + ["global"]:
                    vals = []
                    for n in range(a.n_h):
                        qs = [quad[(v, r, n, tgt, n * a.ctx_per_draw + c)] for c in range(a.ctx_per_draw)]
                        vals.append(sum(x[0] for x in qs) / sum(x[1] for x in qs))
                    den[f"{v}|{r}|{tgt}"] = vals
        out = dict(args=vars(a), step=step_T, idx=idx, names={str(i): names[i] for i in idx}, git_commit=commit,
                   run_command=cmd, gmeta=gmeta, lr=ra.lr, clip_factors=clipf.tolist(), gnorms=gnorms,
                   gbar_sanity=gsan, snr=snr_rec, cos_real=cos_real, merged_floor_hits=hits, rules=done,
                   num={f"{v}|{r}": num[v][r].tolist() for v in variants for r in RULES}, den=den,
                   ctx_rows=[rows[0], rows[-1]], sec=time.time() - t0,
                   peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        log(event="phase_done", phase=phase, rules=done, out=a.out, sec=round(time.time() - t0, 1))
    hooks.remove()


PHASES = [["recipe", "rwhite", "diag"], ["nom_rwhite", "nom_rwhite_f", "nom_rid", "nom_rid_f", "gate_pre", "gate_post",
                                         "muon"]]


def jvp_phase(a, causal, hooks, ctx, keep, W, elems, quad):
    tq = time.time()
    for s in range(0, len(elems), a.kb):
        chunk = elems[s:s + a.kb]
        spec = []
        for v, r, n, tgt, c in chunk:
            st = keep[v][r][n]
            spec.append((c, st if tgt == "global" else {tgt: st[tgt]}))
        q, ntok = hook_jvp_quads(causal, hooks, ctx, spec, W)
        for e, qq, nt in zip(chunk, q.tolist(), ntok.tolist()):
            quad[e] = (qq, nt)
        if s == 0 or (s // a.kb) % 20 == 0:
            log(event="jvp", done=s + len(chunk), of=len(elems), sec=round(time.time() - tq, 1),
                eta_min=round((time.time() - tq) / (s + len(chunk)) * (len(elems) - s - len(chunk)) / 60, 1),
                peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))


def realized_steps(a, ra, opt, ck, bare, peft, eff, svd_rank, idx, build_opt, apply_ckpt):
    """The optimizer's own step (momentum + nesterov, polar_express) from the checkpoint fed the current .grad, for
    precond one-sided (recipe) and product (rwhite); params and state restored. Returns {rule: {i: (dA, dB)}} scaled
    to unit merged norm (lr / lr)."""
    import copy
    plist = [p for A, B in opt.pairs for p in (A, B)]
    g = [p.grad.detach().clone() for p in plist]
    theta = [p.detach().clone() for p in plist]
    out = {}
    for r, prec in (("recipe", "one-sided"), ("rwhite", "product")):
        if prec == "one-sided":
            o = opt
        else:
            ra2 = copy.copy(ra); ra2.precond = prec
            o, _ = build_opt(ra2, bare, eff, peft.dense_targets, svd_rank)
            apply_ckpt(ck, bare_model=bare, optimizer=o)
        for p, gg in zip(plist, g):
            p.grad = gg.clone()
        if ra.max_grad_norm and ra.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(plist, ra.max_grad_norm)
        for gr in o.param_groups:
            gr["lr"] = ra.lr
            if "weight_decay" in gr:
                gr["weight_decay"] = 0.0
        o.step()
        with torch.no_grad():
            out[r] = {i: ((o.pairs[i][0].float() - theta[2 * i].float()) / ra.lr,
                          (o.pairs[i][1].float() - theta[2 * i + 1].float()) / ra.lr) for i in idx}
            for p, t in zip(plist, theta):
                p.copy_(t)
        if prec != "one-sided":
            del o
    apply_ckpt(ck, bare_model=bare, optimizer=opt)            # restore the recipe optimizer's state
    for p, gg in zip(plist, g):
        p.grad = gg
    return out


def smoke_jvp(a, causal, bare, hooks, ctx, keep, W, idx, opt, dev):
    """Hook-tangent JVP vs a parameter-tangent JVP (torch.func.jvp over the pair's A, B) for one pair, one context; and
    the same tangent twice in one batch (batch-independence)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    i = idx[0]
    dA, dB = keep["single"]["recipe"][0][i]
    q, nt = hook_jvp_quads(causal, hooks, ctx, [(0, {i: (dA, dB)}), (0, {i: (dA, dB)}), (1, {})], W)
    pname = {id(p): nm for nm, p in bare.named_parameters()}
    A, B = opt.pairs[i]
    keys = [pname[id(A)], pname[id(B)]]
    c = {k: v[:1] for k, v in ctx.items()}
    mask = torch.zeros_like(c["labels"], dtype=torch.bool)
    mask[:, :-1] = c["labels"][:, 1:] != -100

    def f(pA, pB):
        with sdpa_kernel(SDPBackend.MATH):
            return torch.func.functional_call(bare, dict(zip(keys, (pA, pB))), args=(), kwargs=dict(
                input_ids=c["input_ids"], position_ids=c["position_ids"], attention_mask=c["attention_mask"]),
                strict=False).logits
    with torch.no_grad():
        lg, dz = torch.func.jvp(f, (A.detach(), B.detach()), (dA.to(A.dtype), dB.to(B.dtype)))
    p = torch.softmax(lg[0][mask[0]].float(), -1)
    d = dz[0][mask[0]].float()
    cc = d - (p * d).sum(-1, keepdim=True)
    ref = (p * cc * cc).sum().item()
    log(event="smoke_jvp", hook=q.tolist(), ref=ref, rel=abs(q[0].item() - ref) / ref, zero_tangent=q[2].item(),
        ntok=nt.tolist())
    assert abs(q[0].item() - ref) / ref < 0.05 and abs(q[0] - q[1]).item() / ref < 1e-3 and q[2].item() == 0.0


# ── summary ────────────────────────────────────────────────────────────────────────────────────────────────────────

def analyze(R, n_boot=2000, seed=0):
    """Per variant: D(rule)/D(recipe) global and per pair, with bootstrap CIs over draws (paired across rules)."""
    g = torch.Generator().manual_seed(seed)
    idx = R["idx"]
    N = len(R["num"]["single|recipe"][0])
    n_h = len(R["den"][f"single|recipe|global"])
    res = {}
    RULES_ = R.get("rules", RULES)
    for v in ("single", "momentum"):
        numg = {r: torch.tensor(R["num"][f"{v}|{r}"]).sum(0) for r in RULES_}              # (N,)
        nump = {r: torch.tensor(R["num"][f"{v}|{r}"]) for r in RULES_}                     # (P, N)
        deng = {r: torch.tensor(R["den"][f"{v}|{r}|global"]) for r in RULES_}              # (n_h,)
        denp = {r: torch.stack([torch.tensor(R["den"][f"{v}|{r}|{i}"]) for i in idx]) for r in RULES_}
        Dg = {r: best_scale(numg[r], deng[r]) for r in RULES_}
        Dp = {r: best_scale(nump[r], denp[r]) for r in RULES_}
        bi = torch.randint(0, N, (n_boot, N), generator=g)
        bh = torch.randint(0, n_h, (n_boot, n_h), generator=g)
        boot_g = {r: best_scale(numg[r][bi], deng[r][bh])[0] for r in RULES_}
        boot_p = {r: best_scale(nump[r][:, bi].permute(1, 0, 2), denp[r][:, bh].permute(1, 0, 2))[0] for r in RULES_}
        out = {}
        for r in RULES_:
            rg = boot_g[r] / boot_g["recipe"]
            rp = boot_p[r] / boot_p["recipe"]
            out[r] = dict(
                Dg=Dg[r][0].item(), eta=Dg[r][1].item(), ratio_g=(Dg[r][0] / Dg["recipe"][0]).item(),
                ci_g=[rg.quantile(0.025).item(), rg.quantile(0.975).item()],
                p_g_gt1=(rg > 1).float().mean().item(),
                num_mean=numg[r].mean().item(), num_cv=(numg[r].std() / numg[r].mean().abs()).item(),
                den_mean=deng[r].mean().item(), den_relse=(deng[r].std() / deng[r].mean() / n_h ** 0.5).item(),
                ratio_p=(Dp[r][0] / Dp["recipe"][0]).tolist(),
                ci_p=[[rp[:, k].quantile(0.025).item(), rp[:, k].quantile(0.975).item()] for k in range(len(idx))],
                sum_pairs_ratio=(Dp[r][0].sum() / Dp["recipe"][0].sum()).item(),
                den_relse_p=(denp[r].std(1) / denp[r].mean(1) / n_h ** 0.5).tolist())
        res[v] = out
    return res


def summarize(d):
    files = sorted(glob.glob(os.path.join(d, "step[0-9]*.json")), key=lambda f: int(re.findall(r"\d+", f)[-1]))
    L = []
    w = L.append
    w("DEFINITIONS. D(R) = (E_g<Ḡ,Δ_R(g)>)² / (2 E_g[Δ_R(g)ᵀHΔ_R(g)]): loss decrease (nats, token-mean CE) of rule R's "
      "step at its optimal global scale η* = -E<Ḡ,Δ>/E[ΔᵀHΔ]; Δ_R(g) = per-pair unit merged step (merged_fro_step, "
      "||B dA + dB A||_F = 1 per pair, all pairs at once for 'global'); g = one B128 gradient (single) or the "
      "nesterov momentum input β(βm+(1-β)g)+(1-β)g from the checkpoint's m (momentum); Ḡ = B128 mean over 1536 "
      "held-out microbatches; H = exact GN (JVP) on held-out contexts. ratio = D(R)/D(recipe); CI = 95% bootstrap over "
      "draws (paired). Layers and modules per the step header (args.layers, args.modules). Script scripts/diag/step_rule_efficiency.py.")
    w("RULES (brief number: name): 1 recipe = msign, Nyström d side, r identity | 2 rwhite = + r side C^-1/2 (product) | "
      "3 diag = msign, diagonal D only | 4 nom_rwhite = no msign, C_B^-1/2 M Q̂^-1/2 (symmetric) | 4f = same with the "
      "optimizer's whitener F = D^-1/2 R^-1/2 | 5 nom_rid = no msign, M Q̂^-1/2 | 5f = M F | 6a gate_pre = msign(Γ M F)Fᵀ | "
      "6b gate_post = Γ msign(M F) Fᵀ, Γ = E diag((SNR/(1+SNR))^1/2) Eᵀ in C's eigenbasis, cross-fitted | 7 muon = msign(M).")
    for f in files:
        R = json.load(open(f))
        A = analyze(R)
        w("")
        w(f"== step {R['step']} (layers {R['args']['layers']}, modules {R['args']['modules']}; lr {R['lr']}; draws {len(R['clip_factors'])} B128, n_h {R['args']['n_h']} x "
          f"{R['args']['ctx_per_draw']} ctx for H; git {R['git_commit'][:8]}; {R['sec']/60:.0f} min)")
        cr = R["cos_real"]
        w("  sanity: cos(own step, optimizer's realized momentum step) recipe min "
          f"{min(cr['recipe'].values()):.4f}, rwhite min {min(cr['rwhite'].values()):.4f}; "
          f"Ḡ vs fresh-draw mean: median cos {sorted(x['cos'] for x in R['gbar_sanity'].values())[len(R['idx'])//2]:.3f} "
          f"(rel noise of the mean {sorted(x['rel_noise_of_mean'] for x in R['gbar_sanity'].values())[len(R['idx'])//2]:.3f}); "
          f"clip factor min {min(R['clip_factors']):.3f}; merged floor hits {sum(sum(h.values()) for h in R['merged_floor_hits'].values())}")
        for v in ("single", "momentum"):
            w(f"  [{v}] GLOBAL (one scale over all pairs)")
            w(f"  {'#':>3} {'rule':>13} | {'ratio':>6} {'95% CI':>15} {'P>1':>5} | {'D (nats)':>9} {'η*':>7} | "
              f"{'E<Ḡ,Δ>':>10} {'cv':>5} | {'E ΔHΔ':>9} {'relSE':>6} | {'Σpair ratio':>11}")
            for r in R.get("rules", RULES):
                x = A[v][r]
                w(f"  {BRIEF[r]:>3} {r:>13} | {x['ratio_g']:6.3f} [{x['ci_g'][0]:6.3f},{x['ci_g'][1]:6.3f}] "
                  f"{x['p_g_gt1']:5.2f} | {x['Dg']:9.3e} {x['eta']:7.3f} | {x['num_mean']:10.3e} {x['num_cv']:5.2f} | "
                  f"{x['den_mean']:9.3e} {x['den_relse']:6.3f} | {x['sum_pairs_ratio']:11.3f}")
            w(f"  [{v}] PER PAIR ratio D(R)/D(recipe) (each pair at its own optimal scale)")
            hdr = " ".join(f"{R['names'][str(i)][0]:>2}{R['names'][str(i)][1][:-5]:>5}" for i in R["idx"])
            w(f"  {'rule':>13} | {hdr}")
            for r in R.get("rules", RULES):
                w(f"  {r:>13} | " + " ".join(f"{z:7.3f}" for z in A[v][r]["ratio_p"]))
            w(f"  {'max relSE H':>13} | " + " ".join(
                f"{max(A[v][r]['den_relse_p'][k] for r in R.get('rules', RULES)):7.3f}" for k in range(len(R["idx"]))))
        w("  r-side SNR (per B128 draw, C eigenbasis, whitened gradient) per pair: median A / top-8 A | median B / top-8 B "
          "| median gate A / B")
        for i in R["idx"]:
            s = R["snr"][str(i)]
            w(f"    {R['names'][str(i)][0]:>2} {R['names'][str(i)][1]:>9}: {s['A_med']:.3g} / {s['A_top8']:.3g} | "
              f"{s['B_med']:.3g} / {s['B_top8']:.3g} | {s['gate_A_med']:.3f} / {s['gate_B_med']:.3f}")
    notes = os.path.join(d, "notes.txt")
    if os.path.exists(notes):
        L += ["", "NOTES", open(notes).read()]
    open(os.path.join(d, "summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--acc", help="comma list of dside_kl_fit accumulator files of this checkpoint (for Ḡ)")
    ap.add_argument("--layers", default="3,11")
    ap.add_argument("--modules", default="q_proj,v_proj,o_proj,down_proj")
    ap.add_argument("--n_draws", type=int, default=24)
    ap.add_argument("--n_h", type=int, default=4, help="draws whose steps get the exact-GN denominator")
    ap.add_argument("--ctx_per_draw", type=int, default=2)
    ap.add_argument("--kb", type=int, default=16, help="tangent-context elements per JVP batch")
    ap.add_argument("--draw_offset", type=int, default=400_000)
    ap.add_argument("--ctx_offset", type=int, default=500_000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--summarize", default="")
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    gpu_pass(a)


if __name__ == "__main__":
    main()

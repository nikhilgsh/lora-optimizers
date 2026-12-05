"""up_B (LoRA B of up_proj, output side d = 8192): target-conditioned factorization (task c) and KL-fitted constrained
Hadamard / Isserlis models (tasks a, a′). Builds on scripts/diag/mlp_wide_structure.py (same rows, truth, scoring).

Notation (per token t, layer L): δ = ∂L/∂(down_proj output) (2048), a = W_dᵀ δ (8192; W_d = W_down incl. its LoRA
delta), φ = SiLU(gate_proj(x)), δu = ∂L/∂u = a ⊙ φ. d2 = E[δu δuᵀ]; c_u = K ⊙ Φ with K = W_dᵀ S_δ W_d, S_δ = E[δδᵀ],
Φ = E[φφᵀ] (the independence factorization of d2).

Subcommands
  gather_groups  (GPU) task (c): over the fit rows (320000-323071, = depth blocks d0-d2 = the ladder rows) with hooks
                 on the MLP of the selected layers, accumulate per token group g: Σ δu δuᵀ, Σ φφᵀ (8192²), Σ δδᵀ
                 (2048²), n_g. Two groupings:
                   tgt: the token's target id (labels[t+1]): the 63 most frequent targets over the fit rows, 'other'
                        supervised targets, and 'masked' (no target);
                   lgt: the top-4 logit directions of δ: v_j = top-4 eigenvectors of the logit-space covariance
                        W̃ S_δ W̃ᵀ (W̃ = lm_head · diag(final-norm weight), S_δ from one pilot draw at rows 330000+),
                        mapped back to δ space (w_j = W̃ᵀ v_j); token group = argmax_j |w_jᵀδ|/sd_j with its sign (8
                        groups) plus 'zero' for δ = 0.
                 Then scores in the same process (writes json): per group KL(d̃2_g ‖ K_g ⊙ Φ_g) (in-sample
                 factorization error), pooled KL(d̃2 ‖ K ⊙ Φ), the group mixture Σ π_g K_g ⊙ Φ_g against d̃2 and
                 held-out against T̃_score (depth blocks d3-d5, D/R choice on T̃_fit as score_ladder).
  klfit          task (a)/(a′), held-out fold 0: constrained families fitted by KL on T̃_fit (depth d0-d2), scored on
                 T̃_score (d3-d5):
                   had_r{r}[_slr]: M = K(S) ⊙ B,  B = Diag(b) + U Uᵀ (U: d x r), K(S) = W_dᵀ S W_d, S full 2048²
                                   or diag + rank 256 (_slr).  ≡ Diag(b ⊙ diag K) + Σ_j D_{u_j} K D_{u_j}.
                   iss_r{r}_c{diag|k}: + the Isserlis terms of jointly Gaussian (a, φ): r rᵀ + R ⊙ Rᵀ − 2 m mᵀ with
                                   R = μ_a μ_φᵀ + C, r = diag R, m = μ_a ⊙ μ_φ, C diagonal or rank k (≤ 4).
                 Init = moments (S = S_δ, U = top-r eigenpairs of Φ, b = diag(Φ − UUᵀ), C from the cross moment
                 E[aφᵀ] − μ_a μ_φᵀ), diagonal-calibrated to diag T̃_fit if that is better (a member of the family);
                 then L-BFGS steps on the best-scale KL(T̃_fit ‖ M) (nlalib.spd.gaussian_kl_best_scale_grad, chained
                 by autograd through M(θ)). Held-out KL at steps 0/1/3/10/30, and + rank-256 correction (u_).
                 cond{C}_r{r}: gate-pattern conditional model Σ_c K(S_c) ⊙ (Diag(b_c) + U_c U_cᵀ) over the φ-kmeans
                 clusters of the depth_gphi gathers (C = 8, or 4 merged), KL-refined the same way.
                 Status: built and CPU-tested (gradient vs finite differences, planted recovery); NOT run to results
                 (stopped by scope change). Why B is constrained: with dense B the family K ⊙ B reaches any T ≻ 0
                 (A = vvᵀ, B = D_v⁻¹ T D_v⁻¹), so a KL fit only reproduces T̃_fit. The Isserlis variants (iss_*) equal the
                 independent model on up_B (cross terms ~1e-5 of ‖A⊙B‖, measured separately), so they add nothing.
  tables         results/mlp_klfit/summary.txt from the json files.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from mlp_wide_structure import _depth_T, _mm, base_plus_rank, corr_cal, whiten_curve  # noqa: E402
from structure_kl import damp, logdet  # noqa: E402

from nlalib.spd import gaussian_kl_best_scale_grad  # noqa: E402

G_DIR = "/mnt/ceph/users/nghosh/mlp_wide_structure"
OUT = "results/mlp_klfit"


def kl_bs(Q, S, ldQ):
    """min_c KL(N(0,Q) ‖ N(0,cS)), nats (inf if S is not PD)."""
    from head_tail import kl_best_scale
    try:
        return kl_best_scale(Q, S, ldQ)
    except torch.linalg.LinAlgError:
        return float("inf")


def best_DR(Tf, ldf, X, delta):
    """The better (on Tf) of the truth-diagonal calibration D and the damped raw model R (score_ladder's rule)."""
    X = 0.5 * (X + X.T)
    cand = {"D": corr_cal(X, Tf.diagonal()), "R": damp(X, delta)}
    kk = {h: kl_bs(Tf, M, ldf) for h, M in cand.items()}
    h = min(kk, key=kk.get)
    return cand[h], h, kk[h]


# ── task (c): target-conditioned factorization ─────────────────────────────────

def group_ids_target(tgt, top):
    """top: (63,) most frequent target ids. Group k < 63 = top[k]; 63 = other supervised; 64 = masked (-100)."""
    g = torch.full_like(tgt, 63)
    hit = tgt[:, None] == top[None, :]
    has = hit.any(1)
    g[has] = hit[has].float().argmax(1)
    g[tgt < 0] = 64
    return g


def group_ids_logit(delta, Wdir, sd):
    """argmax_j |w_jᵀδ|/sd_j with its sign -> 2j (+) / 2j+1 (−); δ = 0 -> 2·k."""
    p = (delta @ Wdir.T) / sd[None, :]
    j = p.abs().argmax(1)
    neg = p.gather(1, j[:, None]).squeeze(1) < 0
    g = 2 * j + neg.long()
    g[delta.abs().amax(1) == 0] = 2 * Wdir.shape[0]
    return g


def accumulate_groups(acc, gid, du, phi, d_, n_groups):
    """acc: UU (G, d, d), PP (G, d, d), SD (G, p, p), n (G,) — add each group's outer products (CPU-testable)."""
    for c in range(n_groups):
        sel = gid == c
        k = int(sel.sum())
        if k == 0:
            continue
        a_, b_, e_ = du[sel], phi[sel], d_[sel]
        acc["UU"][c].add_(_mm(a_.T, a_)); acc["PP"][c].add_(_mm(b_.T, b_)); acc["SD"][c].add_(_mm(e_.T, e_))
        acc["n"][c] += k


def cmd_gather_groups(a):
    import torch.nn.functional as F

    from dside_kl_fit import draw_loader, load_frozen
    from metric_vs_truth import _NoStep
    from lora_playground.training_kernel import run_one_train_step

    t0 = time.time()
    dev = torch.device("cuda")
    layers = [int(x) for x in a.layers.split(",")]
    fz = load_frozen(a.ckpt, layers, dev)
    ra, bare, model, opt = fz["ra"], fz["bare"], fz["model"], fz["opt"]
    del fz["ck"]
    mods = dict(bare.named_modules())
    wrap = lambda L, m: next(v for k, v in mods.items() if k.endswith(f"layers.{L}.mlp.{m}"))
    pair_of = {id(A): (A, B) for A, B in opt.pairs}
    lm = next(v for k, v in mods.items() if k.endswith("lm_head"))
    nrm = next(v for k, v in mods.items() if k.endswith("model.norm"))
    Wt = lm.weight.detach().float() * nrm.weight.detach().float()[None, :]          # vocab x 2048
    Wd = {}
    for L in layers:
        dn = wrap(L, "down_proj")
        A2, B2 = pair_of[id(dn.lora_A["default"].weight)]
        Wd[L] = dn.base_layer.weight.detach().float() + float(dn.scaling["default"]) * (B2.detach().float()
                                                                                         @ A2.detach().float())
    # target-frequency pre-pass over the fit rows (labels only)
    dl, start = draw_loader(ra, a.n_draws, a.data_offset)
    cnt = torch.zeros(Wt.shape[0], dtype=torch.long)
    for b in dl:
        t = b["labels"][:, 1:].reshape(-1)
        t = t[t >= 0]
        cnt += torch.bincount(t, minlength=cnt.numel())
    top = cnt.argsort(descending=True)[:63]
    tot = cnt.sum().item()
    print(json.dumps({"event": "targets", "top_frac": (cnt[top].sum() / tot).item(), "sup_tokens": tot,
                      "sec": time.time() - t0}), flush=True)
    top_d = top.to(dev)

    st = {L: {} for L in layers}
    cur = {}
    lora = [p for A_, B_ in opt.pairs for p in (A_, B_)]
    nostep = _NoStep(lora)

    def pre(m, args, kwargs):
        lab = kwargs["labels"]
        tg = torch.full_like(lab, -100)
        tg[:, :-1] = lab[:, 1:]
        cur["tgt"] = tg.reshape(-1)

    handles = [model.register_forward_pre_hook(pre, with_kwargs=True)]
    mode = {"m": "pilot"}
    pil = {L: torch.zeros(2048, 2048, device=dev) for L in layers}
    acc, dirs = {}, {}
    NT, NL = 65, 9

    for L in layers:
        g, u, dn = wrap(L, "gate_proj"), wrap(L, "up_proj"), wrap(L, "down_proj")

        def fg(m, inp, out, L=L):
            st[L]["phi"] = F.silu(out.detach().reshape(-1, out.shape[-1]).float())

        def fd(m, inp, out, L=L):
            def bd(gr, L=L):
                st[L]["delta"] = gr.detach().reshape(-1, gr.shape[-1]).float()
            out.register_hook(bd)

        def fu(m, inp, out, L=L):
            def bu(gr, L=L):
                d_ = st[L]["delta"]
                if mode["m"] == "pilot":
                    pil[L].add_(_mm(d_.T, d_))
                    return
                du = gr.detach().reshape(-1, gr.shape[-1]).float()
                phi = st[L]["phi"]
                if L == layers[0] and "chk" not in cur:                      # exact identity δu = φ ⊙ (W_dᵀ δ)
                    cur["chk"] = ((du - phi * _mm(d_, Wd[L])).norm() / du.norm()).item()
                accumulate_groups(acc[L]["tgt"], group_ids_target(cur["tgt"], top_d), du, phi, d_, NT)
                accumulate_groups(acc[L]["lgt"], group_ids_logit(d_, *dirs[L]), du, phi, d_, NL)
            out.register_hook(bu)
        handles += [g.register_forward_hook(fg), dn.register_forward_hook(fd), u.register_forward_hook(fu)]

    model.train()
    pdl, _ = draw_loader(ra, 1, a.pilot_offset)
    it = iter(pdl)
    run_one_train_step(model, nostep, it, pdl, grad_accum_steps=ra.grad_accum_steps, max_grad_norm=None, device=dev)
    for L in layers:                       # logit directions from the pilot S_δ
        S = (pil[L] / pil[L].diagonal().mean()).double()
        Wt64 = Wt.double()
        Gm = Wt64.T @ Wt64                                                       # 2048²
        ev, Vs = torch.linalg.eigh(S)
        Sh = (Vs * ev.clamp_min(0).sqrt()) @ Vs.T
        lam, Y = torch.linalg.eigh(Sh @ Gm @ Sh)
        Y = Y[:, -4:].flip(1)
        W4 = (Gm @ Sh @ Y).T                                                     # 4 x 2048: w_j = W̃ᵀ v_j (unnormalized)
        sd = (W4 @ S @ W4.T).diagonal().sqrt()
        dirs[L] = (W4.float(), sd.float())
        acc[L] = {k: dict(UU=torch.zeros(n, 8192, 8192, device=dev), PP=torch.zeros(n, 8192, 8192, device=dev),
                          SD=torch.zeros(n, 2048, 2048, device=dev), n=[0] * n) for k, n in (("tgt", NT), ("lgt", NL))}
    del pil
    mode["m"] = "gather"
    dl, start = draw_loader(ra, a.n_draws, a.data_offset)
    it = iter(dl)
    for n in range(a.n_draws):
        _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=None, device=dev)
        if n == 0:
            print(json.dumps({"event": "check", "du_identity_rel": cur.get("chk")}), flush=True)
            assert cur["chk"] < 2e-2, cur["chk"]
        if (n + 1) % 4 == 0:
            print(json.dumps({"event": "draw", "n": n + 1, "sec": time.time() - t0}), flush=True)
    for h in handles:
        h.remove()
    del model, bare, opt
    torch.cuda.empty_cache()
    meta = dict(data_start=start, n_draws=a.n_draws, top_targets=top.tolist(), top_counts=cnt[top].tolist(),
                sup_tokens=tot, du_identity_rel=cur.get("chk"), delta=float(ra.precond_delta), ckpt=a.ckpt)
    small = {L: {k: dict(n=acc[L][k]["n"], SD=acc[L][k]["SD"].cpu()) for k in acc[L]} for L in layers}
    small_dirs = {L: [x.cpu() for x in dirs[L]] for L in layers}
    os.makedirs(os.path.dirname(a.small_out), exist_ok=True)
    torch.save(dict(meta=meta, groups=small, dirs=small_dirs), a.small_out)
    rows = [score_groups(L, acc[L], Wd[L].double(), meta, dev, t0) for L in layers]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), meta=meta, rows=rows), open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "sec": time.time() - t0}), flush=True)


def score_groups(L, accL, Wd, meta, dev, t0, nmin=20000):
    delta = meta["delta"]
    fit = [torch.load(f"{G_DIR}/depth_d{i}_step1125.pt", weights_only=False, mmap=True) for i in (0, 1, 2)]
    sco = [torch.load(f"{G_DIR}/depth_d{i}_step1125.pt", weights_only=False, mmap=True) for i in (3, 4, 5)]
    assert fit[0]["meta"]["data_start"] == meta["data_start"]
    Tf = damp(_depth_T(fit, L, dev)[0], delta)
    Ts = damp(_depth_T(sco, L, dev)[0], delta)
    ldf, lds = logdet(Tf), logdet(Ts)
    row = dict(layer=L, kinds={})
    pooled = None
    for kind, A in accL.items():
        n = torch.tensor(A["n"], dtype=torch.float64)
        N = n.sum().item()
        if pooled is None:                                   # pooled d2, K ⊙ Φ (identical for both kinds)
            UU = sum(A["UU"][c].double() for c in range(len(n))) / N
            PP = sum(A["PP"][c].double() for c in range(len(n))) / N
            SD = sum(A["SD"][c].double() for c in range(len(n))) / N
            d2 = damp(0.5 * (UU + UU.T), delta)
            ld2 = logdet(d2)
            cu = (Wd.T @ SD @ Wd) * PP
            Mc, hc, _ = best_DR(d2, ld2, cu, delta)
            Mf, hf, _ = best_DR(Tf, ldf, cu, delta)
            Md2, _, _ = best_DR(Tf, ldf, UU, delta)
            pooled = dict(N=N, kl_insample_cu=kl_bs(d2, Mc, ld2), how=hc, ho_cu=kl_bs(Ts, Mf, lds),
                          ho_d2=kl_bs(Ts, Md2, lds), ho_Tfit=kl_bs(Ts, Tf, lds))
            del UU, PP, SD, Mc, Mf, Md2
        mix = torch.zeros(8192, 8192, dtype=torch.float64, device=dev)
        per = []
        for c in range(len(n)):
            if n[c] == 0:
                continue
            Kc = Wd.T @ (A["SD"][c].double() / n[c]) @ Wd
            Pc = A["PP"][c].double() / n[c]
            Mg = Kc * Pc
            mix += (n[c] / N) * Mg
            if n[c] >= nmin and A["UU"][c].abs().max() > 0:
                Dg = A["UU"][c].double() / n[c]
                Dt = damp(0.5 * (Dg + Dg.T), delta)
                ldg = logdet(Dt)
                Mx, h, k = best_DR(Dt, ldg, Mg, delta)
                # pooled K ⊙ Φ as the model of this group's d2: does the group's own factorization beat it?
                Mp, _, kp = best_DR(Dt, ldg, cu, delta)
                per.append(dict(g=c, n=n[c].item(), kl=k, how=h, kl_pooled_model=kp))
            del Kc, Pc, Mg
        Mm, hm, kin = best_DR(d2, ld2, mix, delta)
        Mmf, hmf, _ = best_DR(Tf, ldf, mix, delta)
        _, lam, V, Lc = whiten_curve(Tf, Mmf, (256,))
        u_mix = base_plus_rank(lam, V, Lc, 256)
        del lam, V, Lc
        w = sum(p["n"] for p in per)
        row["kinds"][kind] = dict(n=[x.item() for x in n], groups=per, mix_insample=kin, mix_how=hm,
                                  mix_ho=kl_bs(Ts, Mmf, lds), u_mix_ho=kl_bs(Ts, u_mix, lds),
                                  wmean_group_kl=sum(p["n"] * p["kl"] for p in per) / max(w, 1),
                                  wmean_group_kl_pooled_model=sum(p["n"] * p["kl_pooled_model"] for p in per) / max(w, 1),
                                  covered_frac=w / N)
        print(json.dumps({"L": L, "kind": kind, "pooled": pooled, "mix_in": round(kin, 1),
                          "mix_ho": round(row["kinds"][kind]["mix_ho"], 1),
                          "wmean_g": round(row["kinds"][kind]["wmean_group_kl"], 1),
                          "wmean_g_pooledmodel": round(row["kinds"][kind]["wmean_group_kl_pooled_model"], 1),
                          "sec": round(time.time() - t0)}), flush=True)
        del mix, Mm, Mmf, u_mix
        torch.cuda.empty_cache()
    row["pooled"] = pooled
    return row


# ── tasks (a), (a′): KL-fitted constrained Hadamard / Isserlis families ─────────

class Family(torch.nn.Module):
    """M(θ) = K(S) ⊙ (Diag(b) + U Uᵀ) [+ Isserlis terms], K(S) = Wᵀ S W (W: p x d).
    S = L0 Y Yᵀ L0ᵀ (full; Y lower-triangular, init I) or Diag(s) + V Vᵀ (slr). b = b0 ⊙ exp(β). U = U0 + σ_U ΔU.
    Isserlis: R = μ_a μ_bᵀ + C, C = Diag(c) or P Qᵀ; adds r rᵀ + R ⊙ Rᵀ − 2 m mᵀ (r = diag R, m = μ_a ⊙ μ_b).
    The diagonal scale vector exp(γ) multiplies M on both sides (D M D; with C = 0 this is absorbed by b, U)."""

    def __init__(self, W, S0, U0, b0, slr=0, iss=None, ck=None):
        super().__init__()
        U0, b0, S0 = U0.contiguous(), b0.contiguous(), S0.contiguous()
        self.W = W
        self.slr = slr
        if slr:
            ev, V = torch.linalg.eigh(S0)
            ev, V = ev.flip(0), V.flip(1)
            s0 = (S0.diagonal() - (V[:, :slr] ** 2 * ev[:slr]).sum(1)).clamp_min(1e-3 * S0.diagonal().mean())
            self.register_buffer("s0", s0)
            self.ls = torch.nn.Parameter(torch.zeros_like(s0))
            self.V = torch.nn.Parameter((V[:, :slr] * ev[:slr].clamp_min(0).sqrt()).contiguous())
        else:
            self.register_buffer("L0", torch.linalg.cholesky(S0))
            self.Y = torch.nn.Parameter(torch.eye(S0.shape[0], dtype=S0.dtype, device=S0.device))
        self.register_buffer("b0", b0)
        self.beta = torch.nn.Parameter(torch.zeros_like(b0))
        self.register_buffer("U0", U0)
        self.sU = U0.square().mean().sqrt().item() if U0.numel() else 1.0
        self.dU = torch.nn.Parameter(torch.zeros_like(U0))
        self.gam = torch.nn.Parameter(torch.zeros_like(b0))
        self.iss = iss
        if iss is not None:
            ma, mb, C0 = iss
            self.register_buffer("ma", ma); self.register_buffer("mb", mb)
            if ck == "diag":
                self.c = torch.nn.Parameter(C0.diagonal().clone().contiguous())
                self.sc = self.c.abs().mean().item() + 1e-30
                self.c.data /= self.sc
            else:
                Uc, sv, Vt = torch.linalg.svd(C0, full_matrices=False)
                k = int(ck)
                self.P = torch.nn.Parameter((Uc[:, :k] * sv[:k].sqrt()).contiguous())
                self.Q = torch.nn.Parameter((Vt[:k].T * sv[:k].sqrt()).contiguous())
            self.ck = ck

    def S(self):
        if self.slr:
            return torch.diag(self.s0 * self.ls.exp()) + self.V @ self.V.T
        Yl = torch.tril(self.Y)
        F = self.L0 @ Yl
        return F @ F.T

    def forward(self):
        K = self.W.T @ self.S() @ self.W
        U = self.U0 + self.sU * self.dU
        M = K * (U @ U.T) + torch.diag(K.diagonal() * self.b0 * self.beta.exp())
        if self.iss is not None:
            if self.ck == "diag":
                R = self.ma[:, None] * self.mb[None, :] + torch.diag(self.sc * self.c)
            else:
                R = self.ma[:, None] * self.mb[None, :] + self.P @ self.Q.T
            r, m = R.diagonal(), self.ma * self.mb
            M = M + r[:, None] * r[None, :] + R * R.T - 2 * m[:, None] * m[None, :]
        g = self.gam.exp()
        M = g[:, None] * M * g[None, :]
        return 0.5 * (M + M.T)

    def n_stored(self):
        p, d = self.W.shape
        n = (p * (p + 1) // 2 if not self.slr else p + self.slr * p) + d + self.U0.numel() + d
        if self.iss is not None:
            n += 2 * d + (d if self.ck == "diag" else 2 * d * int(self.ck))
        return n


class CondFamily(torch.nn.Module):
    """Gate-pattern conditional model M = D_γ [Σ_c K(S_c) ⊙ (Diag(b_c) + U_c U_cᵀ)] D_γ, one Family per cluster c (π_c
    folded into S_c), shared diagonal scale γ."""

    def __init__(self, W, S0s, U0s, b0s, slr=0):
        super().__init__()
        self.parts = torch.nn.ModuleList(Family(W, S0, U0, b0, slr=slr) for S0, U0, b0 in zip(S0s, U0s, b0s))
        for f in self.parts:
            f.gam.requires_grad_(False)
        self.gam = torch.nn.Parameter(torch.zeros_like(b0s[0]))

    def forward(self):
        M = sum(f() for f in self.parts)
        g = self.gam.exp()
        return g[:, None] * M * g[None, :]

    def n_stored(self):
        return sum(f.n_stored() - f.b0.numel() for f in self.parts) + self.gam.numel()


def moment_init(Phi, r):
    lam, V = torch.linalg.eigh(Phi)
    lam, V = lam.flip(0), V.flip(1)
    U0 = V[:, :r] * lam[:r].clamp_min(0).sqrt()
    b0 = (Phi.diagonal() - (U0 ** 2).sum(1)).clamp_min(1e-3 * Phi.diagonal().mean())
    return U0, b0


def fit_family(fam, Tf, ldf, steps_report=(0, 1, 3, 10, 30), lr=1.0, log=None):
    """L-BFGS (strong Wolfe) on the best-scale KL(Tf ‖ M(θ)); returns {step: (kl_fit, M detached)} at the steps."""
    params = [p for p in fam.parameters() if p.requires_grad]
    opt = torch.optim.LBFGS(params, lr=lr, max_iter=1, history_size=10, line_search_fn="strong_wolfe")
    state = {"bad": 0}

    def closure():
        opt.zero_grad()
        M = fam()
        try:
            k, G = gaussian_kl_best_scale_grad(Tf, M.detach(), ldf)
        except torch.linalg.LinAlgError:
            state["bad"] += 1
            # not PD: a large finite value with zero gradient makes the line search back off
            return torch.tensor(1e12, dtype=M.dtype, device=M.device)
        M.backward(G)
        for p_ in params:
            if p_.grad is not None and not p_.grad.is_contiguous():
                p_.grad = p_.grad.contiguous()
        return torch.tensor(k, dtype=M.dtype, device=M.device)

    out = {}
    with torch.no_grad():
        M0 = fam()
    out[0] = (gaussian_kl_best_scale_grad(Tf, M0, ldf)[0], M0)
    for s in range(1, max(steps_report) + 1):
        opt.step(closure)
        if s in steps_report:
            with torch.no_grad():
                M = fam()
            out[s] = (gaussian_kl_best_scale_grad(Tf, M, ldf)[0], M)
            if log:
                log(s, out[s][0])
    return out, state["bad"]


def init_calibrate(fam, Tf, ldf):
    """Diagonal calibration inside the family: γ = ½ log(diag Tf / diag M0) if it lowers the fit KL."""
    with torch.no_grad():
        M0 = fam()
        k0 = kl_bs(Tf, M0, ldf)
        fam.gam.copy_(0.5 * (Tf.diagonal() / M0.diagonal().clamp_min(1e-300)).log())
        k1 = kl_bs(Tf, fam(), ldf)
        if not k1 < k0:
            fam.gam.zero_()
    return "D" if k1 < k0 else "R"


GPHI = [f"{G_DIR}/depth_gphi{i}_step1125.pt" for i in (0, 1, 2)]


def cond_family(L, C, r, slr, Wd, dev):
    """Clusters = the kmeans_pilot φ-pattern centroids (8; C = 4 merges them by the pilot's map4), statistics from the
    depth_gphi gathers on the fit rows: S_c = Σ_{t∈c} ‖z‖² δδᵀ / n (π_c folded in), Φ_c = E_c[φφᵀ] -> rank r + diag."""
    GB = [torch.load(f, weights_only=False, mmap=True) for f in GPHI]
    cz = torch.load(f"{G_DIR}/kmeans_pilot_step1125.pt", weights_only=False)["cent"]
    n = sum(b["acc"][f"{L}|n"] for b in GB)
    nc = [sum(b["acc"][f"{L}|n{c}"] for b in GB) for c in range(8)]
    mp = cz[f"{L}|phi|map4"].tolist() if C == 4 else list(range(8))
    S0s, U0s, b0s = [], [], []
    for q in range(C):
        mem = [c for c in range(8) if mp[c] == q]
        nn = sum(nc[c] for c in mem)
        if not mem or nn == 0:
            continue
        S = sum(sum(b["acc"][f"{L}|Kw{c}"].to(dev).double() for b in GB) for c in mem) / n
        Ph = sum(sum(b["acc"][f"{L}|Phi{c}"].to(dev).double() for b in GB) for c in mem) / nn
        S = 0.5 * (S + S.T) + 1e-8 * torch.eye(S.shape[0], dtype=S.dtype, device=dev) * S.diagonal().mean()
        U0, b0 = moment_init(0.5 * (Ph + Ph.T), r)
        S0s.append(S); U0s.append(U0); b0s.append(b0)
        del Ph
    return CondFamily(Wd, S0s, U0s, b0s, slr=slr).to(dev)


def run_fit(fam, how, Tf, ldf, Ts, lds, steps, L, fn, t0):
    tf = time.time()
    res, bad = fit_family(fam, Tf, ldf, steps,
                          log=lambda s_, k: print(json.dumps({"L": L, "fam": fn, "step": s_, "kl_fit": round(k, 1),
                                                              "sec": round(time.time() - t0)}), flush=True))
    ho, ho_u = {}, {}
    for s_, (kf, M) in res.items():
        ho[s_] = kl_bs(Ts, M, lds)
        if s_ in (0, 10, steps[-1]):
            _, lam, V, Lc = whiten_curve(Tf, M, (256,))
            ho_u[s_] = kl_bs(Ts, base_plus_rank(lam, V, Lc, 256), lds)
            del lam, V, Lc
    return dict(how=how, kl_fit={s_: v[0] for s_, v in res.items()}, kl_ho=ho, kl_ho_u=ho_u, bad_evals=bad,
                sec=time.time() - tf)


def cmd_klfit(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    LB = [torch.load(f"{G_DIR}/depth_l{i}_step1125.pt", weights_only=False, mmap=True) for i in (0, 1, 2)]
    DB = [torch.load(f"{G_DIR}/depth_d{i}_step1125.pt", weights_only=False, mmap=True) for i in range(6)]
    IB = [torch.load(f"{G_DIR}/depth_iss{i}_step1125.pt", weights_only=False, mmap=True) for i in (0, 1, 2)] \
        if a.iss else []
    w0 = next(b for b in DB if b["extra"])["extra"]
    ls = {b["meta"]["data_start"] for b in LB}
    assert ls == {b["meta"]["data_start"] for b in DB[:3]}
    assert not IB or ls == {b["meta"]["data_start"] for b in IB}
    delta = DB[0]["meta"]["delta"]
    from metric_vs_truth import used_dense
    lad = {}
    for f in glob.glob("results/mlp_wide_structure/ladder_*.json"):
        for r_ in json.load(open(f))["rows"]:
            if r_["side"] == "up_B":
                lad[r_["layer"]] = r_["kl"]
    fams = [x for x in a.families.split(",") if x]
    steps = tuple(int(x) for x in a.steps.split(","))
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        gl = lambda k: sum(b["acc"][f"{L}|{k}"].to(dev).double() for b in LB)
        n = sum(b["acc"][f"{L}|n"] for b in LB)
        Wd = w0[f"{L}|W_down"].to(dev).double()                      # 2048 x 8192
        Sd, Phi = gl("Sd") / n, gl("PP") / n
        Sd, Phi = 0.5 * (Sd + Sd.T), 0.5 * (Phi + Phi.T)
        Tf = damp(_depth_T(DB[:3], L, dev)[0], delta)
        Ts = damp(_depth_T(DB[3:], L, dev)[0], delta)
        ldf, lds = logdet(Tf), logdet(Ts)
        nys = used_dense(*(x.to(dev).double() for x in w0[f"{L}|used_up_proj_B"]))
        row = dict(layer=L, ref=dict(nys=kl_bs(Ts, nys, lds), Tfit=kl_bs(Ts, Tf, lds),
                                     **{k: lad.get(L, {}).get(k) for k in ("d2", "c_u", "u_c")}, lad_nys=lad.get(L, {}).get("nys")), fam={})
        if IB:
            ni = sum(b["acc"][f"{L}|n"] for b in IB)
            gi = lambda k: sum(b["acc"][f"{L}|{k}"].to(dev).double() for b in IB) / ni
            R, ma, mb = gi("R"), gi("ma"), gi("mphi")
            C0 = R - ma[:, None] * mb[None, :]
            del R
        for fn in fams:
            # had_r{r}[_slr] | iss_r{r}_c{diag|k}[_slr] | cond{C}_r{r}[_slr]
            parts = fn.split("_")
            if parts[0].startswith("cond"):
                fam = cond_family(L, int(parts[0][4:]), int(parts[1][1:]), 256 if parts[-1] == "slr" else 0, Wd, dev)
                how = init_calibrate(fam, Tf, ldf)
                row["fam"][fn] = run_fit(fam, how, Tf, ldf, Ts, lds, steps, L, fn, t0)
                row["fam"][fn]["n_stored"] = fam.n_stored()
                print(json.dumps({"L": L, "fam": fn, "ho": row["fam"][fn]["kl_ho"], "ho_u": row["fam"][fn]["kl_ho_u"],
                                  "nys": round(row["ref"]["nys"], 1), "sec": round(time.time() - t0)}), flush=True)
                del fam
                torch.cuda.empty_cache()
                continue
            r = int(parts[1][1:])
            slr = 256 if parts[-1] == "slr" else 0
            iss = None
            ck = None
            if parts[0] == "iss":
                ck = parts[2][1:]
                iss = (ma, mb, C0)
            U0, b0 = moment_init(Phi, r)
            fam = Family(Wd, Sd, U0, b0, slr=slr, iss=iss, ck=ck).to(dev)
            how = init_calibrate(fam, Tf, ldf)
            tf = time.time()
            res, bad = fit_family(fam, Tf, ldf, steps,
                                  log=lambda s, k: print(json.dumps({"L": L, "fam": fn, "step": s, "kl_fit": round(k, 1),
                                                                     "sec": round(time.time() - t0)}), flush=True))
            ho, ho_u = {}, {}
            for s, (kf, M) in res.items():
                ho[s] = kl_bs(Ts, M, lds)
                if s in (0, steps[-1]) or s == 10:
                    _, lam, V, Lc = whiten_curve(Tf, M, (256,))
                    ho_u[s] = kl_bs(Ts, base_plus_rank(lam, V, Lc, 256), lds)
                    del lam, V, Lc
            row["fam"][fn] = dict(how=how, kl_fit={s: v[0] for s, v in res.items()}, kl_ho=ho, kl_ho_u=ho_u,
                                  n_stored=fam.n_stored(), bad_evals=bad, sec=time.time() - tf)
            print(json.dumps({"L": L, "fam": fn, "how": how, "ho": {s: round(v, 1) for s, v in ho.items()},
                              "ho_u": {s: round(v, 1) for s, v in ho_u.items()}, "nys": round(row["ref"]["nys"], 1),
                              "sec": round(time.time() - t0)}), flush=True)
            del fam, res
            torch.cuda.empty_cache()
        rows.append(row)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "sec": time.time() - t0}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gather_groups")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--layers", default="3,15")
    p.add_argument("--n_draws", type=int, default=24)
    p.add_argument("--data_offset", type=int, default=320_000)
    p.add_argument("--pilot_offset", type=int, default=330_000)
    p.add_argument("--small_out", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("klfit")
    p.add_argument("--layers", required=True)
    p.add_argument("--families", default="had_r1,had_r2,had_r4,had_r4_slr")
    p.add_argument("--steps", default="0,1,3,10,30")
    p.add_argument("--iss", action="store_true")
    p.add_argument("--out", required=True)
    p = sub.add_parser("tables")
    p.add_argument("--dir", default=OUT)
    a = ap.parse_args()
    {"gather_groups": cmd_gather_groups, "klfit": cmd_klfit, "tables": lambda a: tables(a.dir)}[a.cmd](a)


def tables(d):
    lines = []
    w = lines.append
    w(__doc__.strip())
    w("")
    w("Scoring (all tables): KL = min_c KL(T̃‖cM), nats; T̃ = damped (T/λ_max + 1e-4 I). Held-out = statistics and fits "
      "on rows 320000-323071 (depth blocks d0-d2, = the ladder rows), scored against T̃_score of rows 323072-326143 "
      "(d3-d5); one fold. nys = the checkpoint's Nystrom metric. d2, c_u, Tfit as TABLE L of "
      "results/mlp_wide_structure/summary.txt (d2 = E[δu δuᵀ] token-exact, c_u = E[aaᵀ] ⊙ E[φφᵀ], Tfit = fit-half truth "
      "= the held-out floor). gap = (c_u − KL)/(c_u − d2): fraction of the independence gap closed.")
    w("")
    G = sorted((r for f in glob.glob(os.path.join(d, "groups_*.json")) for r in json.load(open(f))["rows"]),
               key=lambda r: r["layer"])
    if G:
        w("TABLE C (task c, up_B; groupings: tgt = target id, top-63 + other + masked; lgt = sign/argmax of the top-4 "
          "logit directions of δ, 8 + zero). In-sample against d̃2 on the same rows: cu = KL(d̃2‖K⊙Φ) pooled; mix = "
          "KL(d̃2‖Σ_g π_g K_g⊙Φ_g); grp_own = token-weighted mean over groups with n_g ≥ 20000 of KL(d̃2_g‖K_g⊙Φ_g); "
          "grp_pool = the same groups modelled by the pooled K⊙Φ. Held-out vs T̃_score: ho_cu, ho_mix, u_mix (+ rank-256), "
          "ho_d2, Tfit.")
        w(f"{'L':>3} {'kind':>4} | {'cu':>7} {'mix':>7} {'mix/cu':>6} | {'grp_own':>7} {'grp_pool':>8} {'cover':>5} | "
          f"{'ho_cu':>7} {'ho_mix':>7} {'u_mix':>7} {'ho_d2':>7} {'Tfit':>7}")
        for r in G:
            p = r["pooled"]
            for k, v in r["kinds"].items():
                w(f"{r['layer']:>3} {k:>4} | {p['kl_insample_cu']:7.1f} {v['mix_insample']:7.1f} "
                  f"{v['mix_insample'] / p['kl_insample_cu']:6.2f} | {v['wmean_group_kl']:7.1f} "
                  f"{v['wmean_group_kl_pooled_model']:8.1f} {v['covered_frac']:5.2f} | {p['ho_cu']:7.1f} {v['mix_ho']:7.1f} "
                  f"{v['u_mix_ho']:7.1f} {p['ho_d2']:7.1f} {p['ho_Tfit']:7.1f}")
        w("")
    K = sorted((r for f in glob.glob(os.path.join(d, "klfit_*.json")) for r in json.load(open(f))["rows"]),
               key=lambda r: r["layer"])
    if K:
        fams = sorted({f for r in K for f in r["fam"]}, key=lambda x: (x.startswith("iss"), x))
        w("TABLE A (tasks a / a′, up_B, held-out KL by L-BFGS step; u = + rank-256 correction fit on T̃_fit). Families: "
          "had_r{r} = K(S)⊙(Diag(b)+UUᵀ), U rank r, S full 2048²; _slr = S diag + rank 256; iss_r{r}_c{diag|k} = + "
          "Isserlis cross terms with C diagonal / rank k. stored = numbers kept per side (S, b, U, scale, [μ_a, μ_φ, C]).")
        for f in fams:
            have = [r for r in K if f in r["fam"]]
            st = sorted({int(s) for r in have for s in r["fam"][f]["kl_ho"]})
            su = sorted({int(s) for r in have for s in r["fam"][f]["kl_ho_u"]})
            w(f"-- {f}  (stored {have[0]['fam'][f]['n_stored'] / 1e6:.2f}M; init how per layer: "
              + "".join(r["fam"][f]["how"] for r in have) + ")")
            w(f"{'L':>3} | {'nys':>7} {'Tfit':>7} {'d2':>7} {'c_u':>7} | " + " ".join(f"{'s' + str(s):>7}" for s in st)
              + " | " + " ".join(f"{'u' + str(s):>7}" for s in su) + f" | {'gap@last':>8} {'best/nys':>8}")
            for r in have:
                F_, ref = r["fam"][f], r["ref"]
                ho = {int(k): v for k, v in F_["kl_ho"].items()}
                hu = {int(k): v for k, v in F_["kl_ho_u"].items()}
                last = ho[st[-1]]
                gap = (ref["c_u"] - last) / (ref["c_u"] - ref["d2"]) if ref.get("c_u") else float("nan")
                best = min(list(ho.values()) + list(hu.values()))
                w(f"{r['layer']:>3} | {ref['nys']:7.1f} {ref['Tfit']:7.1f} {ref.get('d2') or float('nan'):7.1f} "
                  f"{ref.get('c_u') or float('nan'):7.1f} | " + " ".join(f"{ho.get(s, float('nan')):7.1f}" for s in st)
                  + " | " + " ".join(f"{hu.get(s, float('nan')):7.1f}" for s in su) + f" | {gap:8.2f} {best / ref['nys']:8.2f}")
            tn = sum(r["ref"]["nys"] for r in have)
            col = lambda key, s: [r["fam"][f][key].get(str(s), r["fam"][f][key].get(s)) for r in have]
            w("sum/nys: " + " ".join(f"s{s} {sum(col('kl_ho', s)) / tn:.3f}" for s in st) + " | "
              + " ".join(f"u{s} {sum(col('kl_ho_u', s)) / tn:.3f}" for s in su))
            w("worst/nys: " + " ".join(f"s{s} {max(v / r['ref']['nys'] for v, r in zip(col('kl_ho', s), have)):.2f}"
                                       for s in st) + " | "
              + " ".join(f"u{s} {max(v / r['ref']['nys'] for v, r in zip(col('kl_ho_u', s), have)):.2f}" for s in su)
              + f"   (layers: {len(have)}; nys sum {tn:.0f})")
            w("")
    notes = os.path.join(d, "notes.txt")
    if os.path.exists(notes):
        w("NOTES")
        w(open(notes).read().strip())
    open(os.path.join(d, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

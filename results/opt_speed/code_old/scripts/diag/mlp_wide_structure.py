"""What structure does the true d-side factor T have on the 8192-wide MLP sides (up_B, down_A, gate_B)?

Subcommands
  rank     from the dside_kl_fit accumulators alone: the base + rank-k oracle curve KL(T̃ ‖ diag T̃ + rank k) for every
           side of the selected layers (one eigh per side, nlalib.spd.whitened_lowrank_kl_curve), and the spectrum of
           R = D^-1/2 T̃ D^-1/2 (D = diag T̃): effective rank, KL-mass k50/k90, log-log slope.
  gather   (GPU) one pass over a row block of the dside_kl_fit draw stream with hooks on the MLP of each selected
           layer, accumulating per token (t over all positions; s = LoRA scale = 1 here, dropout 0):
             x_t   input of gate/up (2048)          φ_t = SiLU(gate_proj(x_t)) (8192, gate incl. its LoRA)
             u_t   up_proj(x_t) (8192, incl. LoRA)  h_t = φ_t ⊙ u_t = down_proj input
             δ_t   ∂L/∂(down_proj output) (2048)    δu_t = ∂L/∂u_t = φ_t ⊙ (W_dᵀ δ_t)   (W_d = W_down + s B_d A_d)
             wu_t  = ‖A_up x_t‖²  (up_B's per-token weight: g_B,up = Σ_t δu_t (A_up x_t)ᵀ)
             wd_t  = ‖e_t‖², e_t = ∂L/∂(A_down h_t) = s B_dᵀ δ_t  (down_A's: g_A,down = Σ_t e_t h_tᵀ)
           sums PP = Σ φφᵀ, PPwu = Σ wu φφᵀ, PPwd = Σ wd φφᵀ, UUw = Σ wu δu δuᵀ (8192²); Sd = Σ δδᵀ, Sdw = Σ wu δδᵀ,
           Sx = Σ xxᵀ, Sxw = Σ wd xxᵀ (2048²); plus W_up, W_down base and effective (incl. s B A).
           Checks (first draw): the exact identity δu = φ ⊙ (W_dᵀ δ); hook sums Σ δu zᵀ, Σ e hᵀ against B_up.grad,
           A_down.grad; Sx against dside_kl_fit's Sx of the same rows (score).
  score    structured models of T̃ (up_B, down_A), KL at best scale and step 1 − cos (dside_step_err).

T, T̃ exactly as scripts/diag/dside_kl_fit.py (ustat_T of the merged microbatch accumulators, damp(T, δ)).

Usage: python scripts/diag/mlp_wide_structure.py rank --acc /a.pt,/b.pt --kl_json results/dside_kl_fit/step1125.json
                                                      --out results/mlp_wide_structure/rank_curve.json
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
from dside_kl_fit import ustat_T  # noqa: E402
from structure_kl import damp  # noqa: E402

from nlalib.spd import effective_rank, whitened_lowrank_kl_curve  # noqa: E402

SHORT = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o", "gate_proj": "gate", "up_proj": "up",
         "down_proj": "down"}
RANKS = (0, 64, 128, 256, 512, 1024, 2048, 4096)


def load_acc(paths):
    """mmap-load the per-block accumulator payloads (dside_kl_fit gpu_pass) of one checkpoint."""
    pays = [torch.load(p, weights_only=False, mmap=True) for p in paths.split(",")]
    for p in pays[1:]:
        assert p["meta"]["step"] == pays[0]["meta"]["step"] and p["meta"]["data_start"] != pays[0]["meta"]["data_start"]
    meta = dict(pays[0]["meta"])
    meta["M"] = sum(p["meta"]["M"] for p in pays)
    meta["tokens_per_module"] = sum(p["meta"]["tokens_per_module"] for p in pays)
    return pays, meta


def truth(pays, meta, i, s, dev):
    """Undamped T (float64, dev) of pair i side s from the merged blocks: dside_kl_fit.score's ustat_T."""
    get = lambda k: sum(p["acc"][f"{i}|{k}"].to(dev).double() for p in pays)
    H = get(f"H{s}0") + get(f"H{s}1")
    S = get(f"S{s}0") + get(f"S{s}1")
    if s == "B":
        S = S.T
    return ustat_T(H, S, meta["M"], meta["accum"], meta["lora_r"])


def spectrum_stats(lam):
    """lam: eigenvalues of R = D^-1/2 T̃ D^-1/2. erank; k holding 50/90% of the KL mass f = l-1-log l (l = lam / geo
    mean); log-log slope of the sorted spectrum over ranks 16..256 and 256..2048 (power-law exponent of the head / body)."""
    lam = lam.double().sort(descending=True).values
    ln = lam / lam.log().mean().exp()
    f = ln - 1 - ln.log()
    cf = torch.cumsum(f.sort(descending=True).values, 0) / f.sum()
    out = dict(erank=effective_rank(lam).item(), k50=int((cf < 0.5).sum()) + 1, k90=int((cf < 0.9).sum()) + 1,
               frac_mass_above1=(f[ln > 1].sum() / f.sum()).item(), lam_max_over_gm=ln[0].item(),
               lam_min_over_gm=ln[-1].item())
    for lo, hi in ((16, 256), (256, 2048)):
        if hi <= lam.numel():
            x = torch.arange(lo, hi + 1, dtype=lam.dtype, device=lam.device).log()
            y = lam[lo - 1:hi].log()
            out[f"slope_{lo}_{hi}"] = (((x - x.mean()) * (y - y.mean())).sum() / (x - x.mean()).square().sum()).item()
    idx = sorted({min(lam.numel(), int(round(v))) for v in torch.logspace(0, math.log10(lam.numel()), 40).tolist()})
    out["lam_sampled"] = {i: ln[i - 1].item() for i in idx}
    return out


def _mm(a, b):
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return a @ b
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev


BIG = ("PP", "PPwu", "PPwd", "UUw")
SMALL = ("Sd", "Sdw", "Sx", "Sxw")


def accumulate(acc, phi, x, wu, wd, delta, du):
    """Add one microbatch's per-token outer products (all float32, tokens on rows) into acc (CPU-testable)."""
    acc["PP"].add_(_mm(phi.T, phi))
    acc["PPwu"].add_(_mm((phi * wu[:, None]).T, phi))
    acc["PPwd"].add_(_mm((phi * wd[:, None]).T, phi))
    acc["UUw"].add_(_mm((du * wu[:, None]).T, du))
    acc["Sd"].add_(_mm(delta.T, delta))
    acc["Sdw"].add_(_mm((delta * wu[:, None]).T, delta))
    acc["Sx"].add_(_mm(x.T, x))
    acc["Sxw"].add_(_mm((x * wd[:, None]).T, x))
    acc["ntok"] += x.shape[0]


def cmd_gather(a):
    import torch.nn.functional as F

    from dside_kl_fit import draw_loader, load_frozen
    from metric_vs_truth import _NoStep
    from lora_playground.training_kernel import run_one_train_step

    t0 = time.time()
    dev = torch.device("cuda")
    layers = [int(x) for x in a.layers.split(",")]
    fz = load_frozen(a.ckpt, layers, dev)
    ra, bare, model, opt = fz["ra"], fz["bare"], fz["model"], fz["opt"]
    step_T = int(opt.pair_state[0]["step"])
    del fz["ck"]
    mods = dict(bare.named_modules())
    wrap = lambda L, m: next(v for k, v in mods.items() if k.endswith(f"layers.{L}.mlp.{m}"))
    pair_of = {id(A): (A, B) for A, B in opt.pairs}
    acc, st, W, chk = {}, {}, {}, {}
    handles = []
    for L in layers:
        g, u, dn = wrap(L, "gate_proj"), wrap(L, "up_proj"), wrap(L, "down_proj")
        assert ra.lora_dropout == 0.0
        sc = {m: float(w.scaling["default"]) for m, w in (("up", u), ("down", dn))}
        for m, w in (("up", u), ("down", dn)):
            A, B = pair_of[id(w.lora_A["default"].weight)]
            base = w.base_layer.weight.detach().float()
            W[f"{L}|W_{m}_base"] = base.cpu()
            W[f"{L}|W_{m}"] = (base + sc[m] * (B.detach().float() @ A.detach().float())).cpu()
            chk[f"{L}|{m}_delta_rel"] = ((W[f"{L}|W_{m}"] - W[f"{L}|W_{m}_base"]).norm() / base.norm().cpu()).item()
        d_model, d_ff = W[f"{L}|W_down"].shape          # Llama-3.2-1B 2048 x 8192, Qwen2.5-1.5B 1536 x 8960
        acc[L] = {k: torch.zeros(d_ff, d_ff, device=dev) for k in BIG}
        acc[L].update({k: torch.zeros(d_model, d_model, device=dev) for k in SMALL})
        acc[L]["ntok"] = 0
        acc[L]["gB_up"] = torch.zeros(d_ff, ra.lora_r, device=dev)
        acc[L]["gA_down"] = torch.zeros(ra.lora_r, d_ff, device=dev)
        st[L] = {"first": True}
        Wd = W[f"{L}|W_down"].to(dev)

        def fg(m, inp, out, L=L):
            st[L]["phi"] = F.silu(out.detach().reshape(-1, out.shape[-1]).float())

        def fu(m, inp, out, L=L, Wd=Wd):
            st[L]["x"] = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            st[L]["u"] = out.detach().reshape(-1, out.shape[-1]).float() if st[L]["first"] else None

            def bu(gr, L=L, Wd=Wd):
                S = st[L]
                du = gr.detach().reshape(-1, gr.shape[-1]).float()
                accumulate(acc[L], S["phi"], S["x"], S["wu"], S["wd"], S["delta"], du)
                if S["first"]:
                    pred = S["phi"] * _mm(S["delta"], Wd)
                    chk[f"{L}|du_identity_rel"] = max(chk.get(f"{L}|du_identity_rel", 0.0),
                                                      ((pred - du).norm() / du.norm()).item())
                    acc[L]["gB_up"].add_(_mm(du.T, S["z"]))
                    acc[L]["gA_down"].add_(_mm(S["e"].T, S["phi"] * S["u"]))
            out.register_hook(bu)

        def fuA(m, inp, out, L=L):
            z = out.detach().reshape(-1, out.shape[-1]).float()
            st[L]["wu"] = z.square().sum(1)
            st[L]["z"] = z if st[L]["first"] else None

        def fd(m, inp, out, L=L):
            def bd(gr, L=L):
                st[L]["delta"] = gr.detach().reshape(-1, gr.shape[-1]).float()
            out.register_hook(bd)

        def fdA(m, inp, out, L=L):
            def bdA(gr, L=L):
                e = gr.detach().reshape(-1, gr.shape[-1]).float()
                st[L]["wd"] = e.square().sum(1)
                st[L]["e"] = e if st[L]["first"] else None
            out.register_hook(bdA)
        handles += [g.register_forward_hook(fg), u.register_forward_hook(fu),
                    u.lora_A["default"].register_forward_hook(fuA), dn.register_forward_hook(fd),
                    dn.lora_A["default"].register_forward_hook(fdA)]
    lora = [p for A, B in opt.pairs for p in (A, B)]
    nostep = _NoStep(lora)
    dl, start = draw_loader(ra, a.n_draws, a.data_offset)
    it = iter(dl)
    model.train()
    for n in range(a.n_draws):
        _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=None, device=dev)
        if n == 0:
            for L in layers:
                st[L]["first"] = False
                (Au, Bu), (Ad, Bd) = (pair_of[id(wrap(L, m).lora_A["default"].weight)] for m in ("up_proj", "down_proj"))
                chk[f"{L}|hook_gB_up_rel"] = ((acc[L]["gB_up"] - Bu.grad.float()).norm() / Bu.grad.float().norm()).item()
                chk[f"{L}|hook_gA_down_rel"] = ((acc[L]["gA_down"] - Ad.grad.float()).norm()
                                                / Ad.grad.float().norm()).item()
            print(json.dumps({"event": "checks", **chk, "sec": time.time() - t0}), flush=True)
            assert all(v < 2e-2 for k, v in chk.items() if "hook" in k or "identity" in k), chk
        if (n + 1) % 4 == 0:
            print(json.dumps({"event": "draw", "n": n + 1, "sec": time.time() - t0}), flush=True)
    for hd in handles:
        hd.remove()
    meta = dict(step=step_T, n_draws=a.n_draws, data_start=start, rows=a.n_draws * ra.batch_size * ra.grad_accum_steps,
                ntok={L: acc[L]["ntok"] for L in layers}, checks=chk, ckpt=a.ckpt, layers=layers)
    pay = dict(meta=meta, W=W, acc={f"{L}|{k}": acc[L][k].cpu() for L in layers for k in BIG + SMALL})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(pay, a.out)
    print(json.dumps({"event": "done", "out": a.out, "sec": time.time() - t0}), flush=True)


# ── structured models (CPU-testable) ───────────────────────────────────────────

def corr_cal(P, dT, eps=1e-4):
    """D_T^1/2 (corr(P) + eps I)/(1 + eps) D_T^1/2: P supplies only the correlation structure, the diagonal is T's."""
    q = P.diagonal().clamp_min(1e-300).rsqrt()
    C = q[:, None] * P * q[None, :]
    C = (C + eps * torch.eye(P.shape[0], dtype=P.dtype, device=P.device)) / (1 + eps)
    h = dT.sqrt()
    return h[:, None] * C * h[None, :]


def lr_diag_fit(Tt, P, ldT, grid=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5), floor=0.01):
    """Known-structure part + diagonal completion: M(c) = c P' + diag(max(diag T̃ - c diag P', floor diag T̃)),
    P' = P scaled to median(diag P'/diag T̃) = 1; best c on the grid by KL at the best overall scale."""
    from head_tail import kl_best_scale
    dT = Tt.diagonal()
    Pn = P * (dT / P.diagonal().clamp_min(1e-300)).median()
    best = (float("inf"), None, None)
    for c in grid:
        M = c * Pn + torch.diag((dT - c * Pn.diagonal()).clamp_min(floor * dT))
        try:
            k = kl_best_scale(Tt, M, ldT)
        except torch.linalg.LinAlgError:
            continue
        if k < best[0]:
            best = (k, c, M)
    return best


def whiten_curve(Tt, B, ks):
    """Eigenvalues of L^-1 T̃ L^-ᵀ (B = L Lᵀ) -> base B + rank-k oracle KL for each k (nlalib), plus the eigenpairs."""
    Lc = torch.linalg.cholesky(0.5 * (B + B.T))
    Y = torch.linalg.solve_triangular(Lc, Tt, upper=False)
    Wt = torch.linalg.solve_triangular(Lc, Y.T, upper=False)
    lam, V = torch.linalg.eigh(0.5 * (Wt + Wt.T))
    return whitened_lowrank_kl_curve(lam, ks), lam, V, Lc


def base_plus_rank(lam, V, Lc, k):
    """The explicit base + rank-k model g Lc (I + V_k (l_k - 1) V_kᵀ) Lcᵀ behind whitened_lowrank_kl_curve's k."""
    g = lam.log().mean().exp()
    ln = lam / g
    idx = torch.argsort(ln - 1 - ln.log(), descending=True)[:k]
    Vk = V[:, idx]
    Mw = torch.eye(lam.numel(), dtype=lam.dtype, device=lam.device) + (Vk * (ln[idx] - 1)) @ Vk.T
    return g * Lc @ Mw @ Lc.T


def swiglu_models(W, S_w, S_u, PP, PPw, Wb, side):
    """Structured candidates for T (side 'B' = up_B: d = W_down's input width, K = Wᵀ S Wᵀ-form with W (2048 x 8192);
    side 'A' = down_A: W = W_up (8192 x 2048), K = W S Wᵀ). S_w / S_u: weighted / unweighted 2048² second moments,
    PP = E[φφᵀ], PPw = E[w φφᵀ], Wb = base weight (no LoRA delta)."""
    proj = (lambda M, S: M.T @ S @ M) if side == "B" else (lambda M, S: M @ S @ M.T)
    K = proj(W, S_w)
    dphi = PP.diagonal().sqrt()
    return {"a": K, "b": dphi[:, None] * K * dphi[None, :], "c": K * PP, "c_alt": proj(W, S_u) * PPw,
            "c_base": proj(Wb, S_w) * PP}


SIDES = (("up_proj", "B"), ("down_proj", "A"))
KS = (0, 256, 512, 1024)


def truth_block(p, i, s, dev):
    """Undamped T of one dside_kl_fit data block alone (its own M)."""
    m = p["meta"]
    get = lambda k: p["acc"][f"{i}|{k}"].to(dev).double()
    H, S = get(f"H{s}0") + get(f"H{s}1"), get(f"S{s}0") + get(f"S{s}1")
    return ustat_T(H, S.T if s == "B" else S, m["M"], m["accum"], m["lora_r"])


LRD_GRID = (0.1, 0.3, 0.5, 0.7, 1.0, 1.5)
DFIT_BOX = 30.0             # KL-optimal diagonal: d / d_matched bounded to [1/30, 30]
PHI_RANKS = (1, 4, 16, 64)


def hadamard_compressed(W, S, S_reuse, Phi, side, ms):
    """K ⊙ Φ_m with Φ_m = Σ_{j≤m} λ_j v_j v_jᵀ + diag(Φ − that) (top-m eigenpairs of Φ = E[φφᵀ] plus its diagonal):
    K ⊙ Φ_m = Σ_j λ_j D_{v_j} K D_{v_j} + diag(diag K ⊙ r). Stored: m·d (+ d) for Φ_m, plus S (or nothing extra when
    S is reused). Returns {c_m{m}: ..., c_m{m}_reuse: ...} for K from S and from S_reuse."""
    proj = (lambda S2: W.T @ S2 @ W) if side == "B" else (lambda S2: W @ S2 @ W.T)
    lam, V = torch.linalg.eigh(0.5 * (Phi + Phi.T))
    lam, V = lam.flip(0), V.flip(1)
    out = {}
    for tag, K in (("", proj(S)), ("_reuse", proj(S_reuse))):
        acc, low = torch.zeros_like(K), torch.zeros_like(Phi.diagonal())
        n = Phi.shape[0]
        for j in range(min(max(ms), n)):
            v = V[:, j]
            acc += lam[j] * (v[:, None] * K * v[None, :])
            low += lam[j] * v.square()
            for m in ms:
                if min(m, n) == j + 1:
                    r = (Phi.diagonal() - low).clamp_min(0)
                    out[f"c_m{m}{tag}"] = acc + torch.diag(K.diagonal() * r)
    return out


def fit_models(Tt, ldT, st, W, Wb, side, used, reuse_used, raw=True):
    """Every candidate metric fitted with Tt (= T̃ of the FIT rows) and gather statistics st of the fit rows:
    st = dict(PP, PPw, S_w, S_u, Dtok, reuse_T). Diagonals (D / L variants, diagT, orc_k) come from Tt. Returns
    {name: M}, {name: how}, {name: kl on Tt (in-sample to the fit rows)}."""
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    from structure_kl import lowrank

    dT, dev = Tt.diagonal(), Tt.device
    P = swiglu_models(W, st["S_w"], st["S_u"], st["PP"], st["PPw"], Wb, side)
    P["d"] = st["Dtok"]
    dphi = st["PP"].diagonal().sqrt()
    bform = lambda S2: dphi[:, None] * (W.T @ S2 @ W if side == "B" else W @ S2 @ W.T) * dphi[None, :]
    Sw = st["S_w"]
    P["b_lr"] = bform(lowrank(Sw + 1e-8 * Sw.diagonal().mean() * torch.eye(Sw.shape[0], dtype=Sw.dtype, device=dev),
                              256))
    P["b_reuse_nys"] = bform(used_dense(*reuse_used))
    P["b_reuse_T"] = bform(st["reuse_T"])
    P.update(hadamard_compressed(W, Sw, used_dense(*reuse_used), st["PP"], side, PHI_RANKS))
    proj = (lambda S2: W.T @ S2 @ W) if side == "B" else (lambda S2: W @ S2 @ W.T)
    eyeS = 1e-8 * Sw.diagonal().mean() * torch.eye(Sw.shape[0], dtype=Sw.dtype, device=dev)
    for k in (64, 256):                       # (K-lr): full Hadamard with S as its own diag + rank-k fit
        P[f"c_Slr{k}"] = proj(lowrank(Sw + eyeS, k)) * st["PP"]
    if st.get("Phi_kernel") is not None:      # (kernel): Φ from the Gaussian pre-activation model
        Klr = proj(lowrank(Sw + eyeS, 256))
        P["c_kernel"] = proj(Sw) * st["Phi_kernel"]
        P["c_kernel_reuse"] = proj(used_dense(*reuse_used)) * st["Phi_kernel"]
        P["c_kernel_xlr"] = proj(Sw) * st["Phi_kernel_xlr"]          # S_x -> diag + rank 256
        P["c_kernel_xnys"] = proj(Sw) * st["Phi_kernel_xnys"]        # S_x -> stored up_A Nystrom (rescaled)
        P["c_Slr256_m16"] = Klr * phi_compressed(st["PP"], 16)       # compact S_δ x compact empirical Φ
        P["c_Slr256_kxlr"] = Klr * st["Phi_kernel_xlr"]              # compact S_δ x kernel from compact S_x
        P["c_reuse_kxnys"] = proj(used_dense(*reuse_used)) * st["Phi_kernel_xnys"]   # stored factors + μ_x only
    M, how, klfit = {}, {}, {}
    for n, X in P.items():
        X = 0.5 * (X + X.T)
        cand = {"D": corr_cal(X, dT)}
        if n.startswith(("a", "b")):
            k_l, c_l, Ml = lr_diag_fit(Tt, X, ldT, grid=LRD_GRID)
            cand[f"L{c_l}"] = Ml
        if raw and not n.startswith(("a", "b")):
            cand["R"] = damp(X, 1e-4)
        ks = {}
        for h, Mx in cand.items():
            try:
                ks[h] = kl_best_scale(Tt, Mx, ldT) if not h.startswith("L") else k_l
            except torch.linalg.LinAlgError:          # candidate not PD (e.g. raw P with a negative eigenvalue)
                ks[h] = float("inf")
                print(json.dumps({"event": "not_pd", "model": n, "variant": h}), flush=True)
        h = min(ks, key=ks.get)
        if not math.isfinite(ks[h]):
            print(json.dumps({"event": "model_skipped_not_pd", "model": n}), flush=True)
            continue
        M[n], how[n], klfit[n] = cand[h], h, ks[h]
    M["diagT"] = torch.diag(dT)
    M["orc256"], M["orc1024"] = lowrank(Tt, 256), lowrank(Tt, 1024)
    M["nys"] = used_dense(*used)
    cv, lam, V, Lc = whiten_curve(Tt, M["c"], (256,))
    M["e"] = base_plus_rank(lam, V, Lc, 256)
    return M, how, klfit


def cmd_score(a):
    from dside_step_err import cos, msign, psd_pow
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    from structure_kl import logdet, lowrank

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    pays, meta = load_acc(a.acc)
    gps = [torch.load(f, weights_only=False, mmap=True) for f in a.gather.split(",")]
    gps.sort(key=lambda g: g["meta"]["data_start"])
    pays.sort(key=lambda p: p["meta"]["data_start"])
    starts = [g["meta"]["data_start"] for g in gps]
    rows_g = gps[0]["meta"]["rows"]
    # held-out folds: gather block entirely inside one dside block -> scored against the other dside block
    span = lambda p: (p["meta"]["data_start"], p["meta"]["data_start"] + p["meta"]["N"] * p["meta"]["rows_per_draw"])
    folds = []
    for gi, g in enumerate(gps):
        for pi, p in enumerate(pays):
            lo, hi = span(p)
            if lo <= g["meta"]["data_start"] and g["meta"]["data_start"] + rows_g <= hi:
                folds.append((gi, pi, 1 - pi))
    assert len({f[1] for f in folds}) == 2, folds
    folds = [next(f for f in folds if f[1] == 0), next(f for f in folds if f[1] == 1)]
    ref = {(r["pair"], r["side"]): r for r in json.load(open(a.kl_json))["rows"]}
    pair = {(L, mod): int(i) for i, (L, mod) in meta["names"].items()}
    gs = torch.load(a.gate_stats, weights_only=False) if a.gate_stats else None
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        Wt = {k: gps[0]["W"][f"{L}|{k}"].to(dev).double() for k in ("W_up", "W_down", "W_up_base", "W_down_base")}

        def stats(gsel, psel, i, s):
            N = sum(gps[g]["meta"]["ntok"][L] for g in gsel)
            gsum = lambda k: sum(gps[g]["acc"][f"{L}|{k}"].to(dev).double() for g in gsel) / N
            ntp = sum(pays[q]["meta"]["tokens_per_module"] for q in psel)
            j, s2 = (pair[(L, "down_proj")], "B") if s == "B" else (pair[(L, "up_proj")], "A")
            rT = sum(truth_block(pays[q], j, s2, dev) for q in psel) / len(psel)
            if s == "B":
                st = dict(PP=gsum("PP"), PPw=gsum("PPwu"), S_w=gsum("Sdw"), S_u=gsum("Sd"), Dtok=gsum("UUw"))
            else:
                st = dict(PP=gsum("PP"), PPw=gsum("PPwd"), S_w=gsum("Sxw"), S_u=gsum("Sx"),
                          Dtok=sum(pays[q]["acc"][f"{i}|Sw"].to(dev).double() for q in psel) / ntp)
            st["reuse_T"] = rT
            if gs is not None and s == "B":
                mu_g, Sig_g = gate_gaussian(gs, L, gsum("Sx"), dev)
                st["Phi_kernel"] = silu_kernel(mu_g.float(), Sig_g.float()).double()
                Sx2 = gsum("Sx")
                Sx_lr = lowrank(Sx2 + 1e-8 * Sx2.diagonal().mean() * torch.eye(Sx2.shape[0], dtype=Sx2.dtype, device=dev),
                                256)
                st["Phi_kernel_xlr"] = silu_kernel(*(v.float() for v in gate_gaussian(gs, L, Sx_lr, dev))).double()
                ua = tuple(x.to(dev).double() for x in pays[0]["used"][f"{pair[(L, 'up_proj')]}|A"])
                Snys = used_dense(*ua)
                mx = gs["mom"][f"{L}|x"].to(dev) / gs["mom"][f"{L}|n"]
                trc = Sx2.diagonal().mean() - mx.square().mean()                  # one stored scalar: tr Cov_x / n
                Cnys = Snys * (trc / Snys.diagonal().mean())                      # stored metric as the covariance
                st["Phi_kernel_xnys"] = silu_kernel(*(v.float() for v in gate_gaussian(gs, L, None, dev, Cnys))).double()
                st["kernel_vs_emp"] = ((st["Phi_kernel"] - st["PP"]).norm() / st["PP"].norm()).item()
                if len(gsel) == len(gps):
                    st["kernel_mc"] = silu_kernel_mc_check(mu_g.float(), Sig_g.float(), st["Phi_kernel"].float())
                    kurt, mstd = gate_kurtosis(gs, L)
                    q = torch.tensor([0.1, 0.5, 0.9], dtype=kurt.dtype)
                    st["gate_kurt_q"] = kurt.quantile(q).tolist()
                    st["gate_mean_over_sd_q"] = mstd.quantile(q).tolist()
            reuse_used = tuple(x.to(dev).double() for x in pays[0]["used"][f"{j}|{s2}"])
            return st, reuse_used, N

        iu = pair[(L, "up_proj")]
        Nall = sum(g["meta"]["ntok"][L] for g in gps)
        Sx_ref = sum(p["acc"][f"{iu}|Sx"].to(dev).double() for p in pays) / meta["tokens_per_module"]
        Sx_g = sum(g["acc"][f"{L}|Sx"].to(dev).double() for g in gps) / Nall
        sx_rel = ((Sx_g - Sx_ref).norm() / Sx_ref.norm()).item()
        for mod, s in SIDES:
            if a.only and f"{L}{mod[:2]}" not in a.only.split(","):
                continue
            i = pair[(L, mod)]
            W, Wb = (Wt["W_down"], Wt["W_down_base"]) if s == "B" else (Wt["W_up"], Wt["W_up_base"])
            used = tuple(None if x is None else x.to(dev).double() for x in pays[0]["used"][f"{i}|{s}"])
            # held-out
            ho = {}
            fsel = folds if a.fold < 0 else [folds[a.fold]]
            for gi, pf, ps in (fsel if a.part in ("all", "ho") else []):
                Tf = damp(truth_block(pays[pf], i, s, dev), meta["delta"])
                Ts = damp(truth_block(pays[ps], i, s, dev), meta["delta"])
                st, ru, _ = stats([gi], [pf], i, s)
                Mf, how_f, _ = fit_models(Tf, logdet(Tf), st, W, Wb, s, used, ru, raw=True)
                ldS = logdet(Ts)
                for n, Mx in Mf.items():
                    ho.setdefault(n, []).append(kl_best_scale(Ts, Mx, ldS))
                ho.setdefault("self_fit_half", []).append(kl_best_scale(Ts, Tf, ldS))
                print(json.dumps({"fold": [gi, pf, ps], "L": L, "mod": mod, **{k: round(v[-1], 1) for k, v in ho.items()},
                                  "sec": round(time.time() - t0, 1)}), flush=True)
                del Tf, Ts, Mf, st
            base = dict(pair=i, layer=L, module=mod, side=s, d=used[0].shape[0], data_starts=starts, folds=folds,
                        kl_ref_nys=ref[(i, s)]["kl_nys"], kl_diagT=ref[(i, s)]["kl_diagT"], split_kl=ref[(i, s)]["split_kl"])
            if a.part == "ho":
                base["kl_ho"], base["kl_ho_folds"] = {n: sum(v) / len(v) for n, v in ho.items()}, ho
                rows.append(base)
                print(json.dumps({"L": L, "mod": mod, "ho": {k: round(v, 1) for k, v in base["kl_ho"].items()},
                                  "sec": round(time.time() - t0, 1)}), flush=True)
                continue
            # in-sample (all rows)
            T = truth(pays, meta, i, s, dev)
            Tt = damp(T, meta["delta"])
            ldT = logdet(Tt)
            st, ru, N = stats(list(range(len(gps))), list(range(len(pays))), i, s)
            Mi, how, _ = fit_models(Tt, ldT, st, W, Wb, s, used, ru)
            kl_in = {n: kl_best_scale(Tt, Mx, ldT) for n, Mx in Mi.items()}
            row = dict(pair=i, layer=L, module=mod, side=s, d=T.shape[0], N_tok=N, data_starts=starts, folds=folds,
                       sx_same_rows_rel=sx_rel, kl_ref_nys=ref[(i, s)]["kl_nys"], kl_diagT=ref[(i, s)]["kl_diagT"],
                       split_kl=ref[(i, s)]["split_kl"], how=how, kl_in=kl_in,
                       **({"kl_ho": {n: sum(v) / len(v) for n, v in ho.items()}, "kl_ho_folds": ho} if ho else {}),
                       w_delta_rel={m: gps[0]["meta"]["checks"][f"{L}|{m}_delta_rel"] for m in ("up", "down")},
                       **{k: st[k] for k in ("kernel_vs_emp", "kernel_mc", "gate_kurt_q", "gate_mean_over_sd_q")
                          if k in st})
            row["curve"], row["resid_spec"] = {}, {}
            for n in ("c", "d", "a"):
                cv, lam, V, Lc = whiten_curve(Tt, Mi[n], KS)
                row["curve"][n] = cv
                row["resid_spec"][n] = {k: v for k, v in spectrum_stats(lam).items() if k != "lam_sampled"}
                del lam, V, Lc
            row["check_e_rel"] = abs(kl_in["e"] - row["curve"]["c"][256]) / max(row["curve"]["c"][256], 1e-9)
            S_ = sum(p["acc"][f"{i}|S{s}0"].to(dev).double() + p["acc"][f"{i}|S{s}1"].to(dev).double() for p in pays)
            Gbar = meta["accum"] * S_ / meta["M"]
            ap = (lambda G, W_: G @ W_) if s == "A" else (lambda G, W_: W_ @ G)
            pol = (lambda G, W_: msign(G @ W_) @ W_) if s == "A" else (lambda G, W_: W_ @ msign(W_ @ G))
            WT = psd_pow(Tt, -0.5)
            row["step"] = {}
            for n in ("nys", "diagT", "orc256", "orc1024", "a", "b", "b_lr", "b_reuse_nys", "c", "d", "e"):
                Wm = psd_pow(Mi[n], -0.5)
                row["step"][n] = {"1mcos": 1 - cos(ap(Gbar, Wm), ap(Gbar, WT)),
                                  "1mcos_polar": 1 - cos(pol(Gbar, Wm), pol(Gbar, WT))}
            row["sec"] = round(time.time() - t0, 1)
            rows.append(row)
            print(json.dumps({"L": L, "mod": mod, "in": {k: round(v, 1) for k, v in kl_in.items()},
                              "how": how,
                              "sx_rel": sx_rel, "chk_e": row["check_e_rel"], "sec": row["sec"]}), flush=True)
            del T, Tt, Mi, WT
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), gather_meta=[g["meta"] for g in gps], rows=rows), open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "rows": len(rows), "sec": time.time() - t0}), flush=True)


def phi_compressed(Phi, m):
    """Φ_m = top-m eigenpairs of Φ + the diagonal remainder (the Φ_m of hadamard_compressed), dense."""
    lam, V = torch.linalg.eigh(0.5 * (Phi + Phi.T))
    Vm, lm = V[:, -m:], lam[-m:]
    low = (Vm * lm) @ Vm.T
    return low + torch.diag((Phi.diagonal() - low.diagonal()).clamp_min(0))


def silu_kernel(mu, Sig, n=12, tile=256):
    """Φ_ij = E[SiLU(g_i) SiLU(g_j)] for g ~ N(mu, Sig) (d-dim; only the bivariate marginals enter), by 2-D
    Gauss-Hermite quadrature with n x n nodes, vectorized over (tile x d) blocks: g_i = mu_i + s_i z1,
    g_j = mu_j + s_j (ρ z1 + sqrt(1-ρ²) z2), z1, z2 iid N(0,1). Exact for ρ = ±1 too (diagonal)."""
    import numpy as np
    x, w = np.polynomial.hermite_e.hermegauss(n)           # probabilists' nodes, weight exp(-x²/2)
    x = torch.tensor(x, dtype=mu.dtype, device=mu.device)
    w = torch.tensor(w / w.sum(), dtype=mu.dtype, device=mu.device)
    f = lambda z: z * torch.sigmoid(z)
    sd = Sig.diagonal().clamp_min(1e-30).sqrt()
    d = mu.numel()
    out = torch.empty(d, d, dtype=mu.dtype, device=mu.device)
    fa_all = f(mu[:, None] + sd[:, None] * x[None, :])      # (d, n): f(g_i) at node k
    for i0 in range(0, d, tile):
        i1 = min(d, i0 + tile)
        rho = (Sig[i0:i1] / (sd[i0:i1, None] * sd[None, :])).clamp(-1, 1)          # (t, d)
        c = (1 - rho.square()).clamp_min(0).sqrt()
        # b[t, j, k, l] = mu_j + s_j (ρ x_k + c x_l)
        b = mu[None, :, None, None] + sd[None, :, None, None] * (rho[..., None, None] * x[None, None, :, None]
                                                                  + c[..., None, None] * x[None, None, None, :])
        inner = (f(b) * w[None, None, None, :]).sum(-1)                               # (t, d, n_k)
        out[i0:i1] = (inner * (fa_all[i0:i1, None, :] * w[None, None, :])).sum(-1)
        del b, inner
    return 0.5 * (out + out.T)


def silu_kernel_mc_check(mu, Sig, Phi, n_pairs=1000, n_mc=200_000, seed=0):
    """Per-entry relative error of silu_kernel against Monte Carlo under the same Gaussian, on random pairs
    (half off-diagonal random, plus the diagonal pairs among them). Returns median / max |rel err| and MC s.e."""
    g = torch.Generator(device=mu.device).manual_seed(seed)
    d = mu.numel()
    I = torch.randint(0, d, (n_pairs,), generator=g, device=mu.device)
    J = torch.randint(0, d, (n_pairs,), generator=g, device=mu.device)
    J[: n_pairs // 10] = I[: n_pairs // 10]
    sd = Sig.diagonal().sqrt()
    rho = (Sig[I, J] / (sd[I] * sd[J])).clamp(-1, 1)
    z1 = torch.randn(n_pairs, n_mc, generator=g, device=mu.device, dtype=mu.dtype)
    z2 = torch.randn(n_pairs, n_mc, generator=g, device=mu.device, dtype=mu.dtype)
    a = mu[I, None] + sd[I, None] * z1
    b = mu[J, None] + sd[J, None] * (rho[:, None] * z1 + (1 - rho[:, None] ** 2).clamp_min(0).sqrt() * z2)
    prod = (a * torch.sigmoid(a)) * (b * torch.sigmoid(b))
    mc, se = prod.mean(1), prod.std(1) / n_mc ** 0.5
    q = Phi[I, J]
    rel = (q - mc).abs() / mc.abs().clamp_min(1e-30)
    return dict(med_rel=rel.median().item(), max_rel=rel.max().item(), med_mc_rel_se=(se / mc.abs()).median().item(),
                max_abs_over_se=((q - mc).abs() / se).max().item())


def cmd_gate_stats(a):
    """Forward/backward pass (dside draw stream, rows disjoint from the truth) recording per layer: W_gate,eff, Σx,
    and per-channel Σg^k (k = 1..4) of the gate pre-activation g = gate_proj(x) for the kernel model and kurtosis."""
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
    acc, W, handles = {}, {}, []
    for L in layers:
        g = wrap(L, "gate_proj")
        A, B = pair_of[id(g.lora_A["default"].weight)]
        base = g.base_layer.weight.detach().float()
        W[f"{L}|W_gate"] = (base + float(g.scaling["default"]) * (B.detach().float() @ A.detach().float())).cpu()
        W[f"{L}|W_gate_delta_rel"] = ((W[f"{L}|W_gate"] - base.cpu()).norm() / base.norm().cpu()).item()
        acc[L] = dict(x=torch.zeros(base.shape[1], device=dev, dtype=torch.float64), n=0,
                      **{f"g{k}": torch.zeros(base.shape[0], device=dev, dtype=torch.float64) for k in (1, 2, 3, 4)})

        def fg(m, inp, out, L=L):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).double()
            gg = out.detach().reshape(-1, out.shape[-1]).double()
            acc[L]["x"] += x.sum(0)
            acc[L]["n"] += x.shape[0]
            for k in (1, 2, 3, 4):
                acc[L][f"g{k}"] += gg.pow(k).sum(0)
        handles.append(g.register_forward_hook(fg))
    lora = [p for A, B in opt.pairs for p in (A, B)]
    nostep = _NoStep(lora)
    dl, start = draw_loader(ra, a.n_draws, a.data_offset)
    it = iter(dl)
    model.train()
    for _ in range(a.n_draws):
        _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=None, device=dev)
    for hd in handles:
        hd.remove()
    out = dict(meta=dict(data_start=start, n_draws=a.n_draws, layers=layers, ckpt=a.ckpt), W=W,
               mom={f"{L}|{k}": (v.cpu() if torch.is_tensor(v) else v) for L in layers for k, v in acc[L].items()})
    torch.save(out, a.out)
    print(json.dumps({"event": "done", "out": a.out, "sec": time.time() - t0,
                      "delta_rel": {L: W[f"{L}|W_gate_delta_rel"] for L in layers}}), flush=True)


def gate_gaussian(gs, L, Sx_second, dev, cov=None):
    """μ_g, Σ_g of g = W_gate x from E[x] (gate_stats rows) and E[xxᵀ] (fit rows): Σ_g = W (E[xxᵀ] − μμᵀ) Wᵀ, or
    W cov Wᵀ when a covariance stand-in is passed (then Sx_second is unused)."""
    Wg = gs["W"][f"{L}|W_gate"].to(dev).double()
    n = gs["mom"][f"{L}|n"]
    mx = gs["mom"][f"{L}|x"].to(dev) / n
    C = Sx_second - mx[:, None] * mx[None, :] if cov is None else cov
    return Wg @ mx, Wg @ C @ Wg.T


def gate_kurtosis(gs, L):
    """Excess kurtosis of g per channel from the raw moments."""
    n = gs["mom"][f"{L}|n"]
    m1, m2, m3, m4 = (gs["mom"][f"{L}|g{k}"] / n for k in (1, 2, 3, 4))
    var = m2 - m1 ** 2
    c4 = m4 - 4 * m1 * m3 + 6 * m1 ** 2 * m2 - 3 * m1 ** 4
    return c4 / var ** 2 - 3, m1 / var.sqrt()


# ── depth sweep (all layers, up_B) and the down_A joint kernel ─────────────────

DEPTH_DOWN = (3, 11)


def cmd_gather_depth(a):
    """One pass over a row block hooking every layer's MLP: up_B truth accumulators (H = Σ_mb g_B g_Bᵀ, S = Σ_mb g_B,
    g_B = Σ_t δu_t z_tᵀ per microbatch, as dside_kl_fit's lora_B hook) and the SwiGLU statistics PP = Σ φφᵀ,
    Sdw = Σ ‖z‖² δδᵀ, Sx = Σ xxᵀ, mx = Σ x; at DEPTH_DOWN layers also down_A's weighted x moments Sxwd = Σ ‖e‖² xxᵀ,
    mxwd = Σ ‖e‖² x, swd = Σ ‖e‖². Block 0 (--save_w) also stores W_gate/W_up/W_down (eff.) and the stored
    Nystrom metrics of up_B, down_B, up_A."""
    import torch.nn.functional as F

    from dside_kl_fit import draw_loader, load_frozen
    from metric_vs_truth import _NoStep, used_state
    from lora_playground.training_kernel import run_one_train_step

    t0 = time.time()
    dev = torch.device("cuda")
    layers = list(range(a.n_layers))
    fz = load_frozen(a.ckpt, layers, dev)
    ra, bare, model, opt, names = fz["ra"], fz["bare"], fz["model"], fz["opt"], fz["names"]
    step_T = int(opt.pair_state[0]["step"])
    del fz["ck"]
    mods = dict(bare.named_modules())
    wrap = lambda L, m: next(v for k, v in mods.items() if k.endswith(f"layers.{L}.mlp.{m}"))
    pair_of = {id(A): (A, B) for A, B in opt.pairs}
    pidx = {(L, mod): i for i, (L, mod, _) in names.items()}
    acc, st, extra, handles = {}, {}, {}, []
    r = ra.lora_r
    GC, GB, Wdg = {}, {}, {}
    if a.groups:
        cz = torch.load(a.groups, weights_only=False)["cent"]
        for L in layers:
            GC[L] = cz[f"{L}|{a.gkind}|cent8"].to(dev).float()
            if a.gkind == "a":
                GB[L] = cz[f"{L}|a|basis"].to(dev).float()
                dn_ = wrap(L, "down_proj")
                A_, B_ = pair_of[id(dn_.lora_A["default"].weight)]
                Wdg[L] = dn_.base_layer.weight.detach().float() + float(dn_.scaling["default"]) * (
                    B_.detach().float() @ A_.detach().float())
    for L in layers:
        g, u, dn = wrap(L, "gate_proj"), wrap(L, "up_proj"), wrap(L, "down_proj")
        acc[L] = dict(H=torch.zeros(8192, 8192, device=dev), S=torch.zeros(8192, r, device=dev),
                      PP=torch.zeros(8192, 8192, device=dev), Sdw=torch.zeros(2048, 2048, device=dev),
                      Sx=torch.zeros(2048, 2048, device=dev), mx=torch.zeros(2048, device=dev, dtype=torch.float64),
                      n=0, M=0)
        if a.only_uuw:
            acc[L] = dict(UUw=torch.zeros(8192, 8192, device=dev), nu=0, M=0, S=acc[L]["S"])
        if a.isserlis:
            acc[L] = dict(R=torch.zeros(8192, 8192, device=dev), ma=torch.zeros(8192, device=dev, dtype=torch.float64),
                          mphi=torch.zeros(8192, device=dev, dtype=torch.float64), n=0, M=0,
                          S=torch.zeros(8192, r, device=dev))
            if L in DEPTH_DOWN:
                acc[L].update(Ru=torch.zeros(8192, 8192, device=dev),
                              mu=torch.zeros(8192, device=dev, dtype=torch.float64))
            dn_ = wrap(L, "down_proj")
            A2, B2 = pair_of[id(dn_.lora_A["default"].weight)]
            Wdg[L] = dn_.base_layer.weight.detach().float() + float(dn_.scaling["default"]) * (
                B2.detach().float() @ A2.detach().float())
        if a.groups:
            acc[L] = {**{f"Phi{c_}": torch.zeros(8192, 8192, device=dev) for c_ in range(8)},
                      **{f"Kw{c_}": torch.zeros(2048, 2048, device=dev) for c_ in range(8)},
                      **{f"n{c_}": 0 for c_ in range(8)}, "n": 0, "M": 0, "S": torch.zeros(8192, r, device=dev)}
        if a.ladder:
            big = ["UUw", "UU", "PP", "PPw"] + [f"Phi{c_}" for c_ in range(4)]
            if L in DEPTH_DOWN:
                big += ["HHw", "HH", "PPwd"]
            acc[L] = {k: torch.zeros(8192, 8192, device=dev) for k in big}
            acc[L].update({k: torch.zeros(2048, 2048, device=dev) for k in ["Sdw", "Sd"] + [f"Kw{c_}" for c_ in range(4)]})
            acc[L].update(sw=0.0, n=0, M=0, swd=0.0, S=torch.zeros(8192, r, device=dev),
                          **{f"n{c_}": 0 for c_ in range(4)},
                          **{f"{p_}_{nm}": 0.0 for p_ in ("m", "m2") for nm in ("dn2", "gm", "gs2", "wu")},
                          **{f"x_dn2_{nm}": 0.0 for nm in ("gm", "gs2", "wu")})
        if L in DEPTH_DOWN and not a.only_uuw:
            acc[L].update(Sxwd=torch.zeros(2048, 2048, device=dev), mxwd=torch.zeros(2048, device=dev,
                          dtype=torch.float64), swd=0.0)
        st[L] = {}

        def fg(m, inp, out, L=L):
            st[L]["phi"] = F.silu(out.detach().reshape(-1, out.shape[-1]).float())

        def fu(m, inp, out, L=L):
            if a.isserlis:
                st[L]["u"] = out.detach().reshape(-1, out.shape[-1]).float()

                def bis(gr, L=L):
                    S_, A_ = st[L], acc[L]
                    phi, d_ = S_["phi"], S_["delta"]
                    av = _mm(d_, Wdg[L])
                    A_["R"].add_(_mm(av.T, phi)); A_["ma"] += av.double().sum(0); A_["mphi"] += phi.double().sum(0)
                    A_["n"] += phi.shape[0]
                    if L in DEPTH_DOWN:
                        uu = S_["u"]
                        A_["Ru"].add_(_mm(uu.T, phi)); A_["mu"] += uu.double().sum(0)
                out.register_hook(bis)
                return
            if a.groups:
                def bgp(gr, L=L):
                    S_, A_ = st[L], acc[L]
                    phi, d_, wu = S_["phi"], S_["delta"], S_["wu"]
                    if a.gkind == "phi":
                        z = phi / phi.norm(dim=1, keepdim=True).clamp_min(1e-30)
                    else:
                        z = _mm(_mm(d_, Wdg[L]), GB[L])
                        z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-30)
                    lab = (z @ GC[L].T).argmax(1)
                    for c_ in range(GC[L].shape[0]):
                        sel = lab == c_
                        if sel.any():
                            ph, dd, ww = phi[sel], d_[sel], wu[sel]
                            A_[f"Phi{c_}"].add_(_mm(ph.T, ph)); A_[f"Kw{c_}"].add_(_mm((dd * ww[:, None]).T, dd))
                            A_[f"n{c_}"] += int(sel.sum().item())
                    A_["n"] += phi.shape[0]
                out.register_hook(bgp)
                return
            if a.ladder:
                st[L]["u"] = out.detach().reshape(-1, out.shape[-1]).float()

                def bl(gr, L=L):
                    S_, A_ = st[L], acc[L]
                    du = gr.detach().reshape(-1, gr.shape[-1]).float()
                    wu, phi, d_ = S_["wu"], S_["phi"], S_["delta"]
                    A_["UUw"].add_(_mm((du * wu[:, None]).T, du)); A_["UU"].add_(_mm(du.T, du))
                    A_["PP"].add_(_mm(phi.T, phi)); A_["PPw"].add_(_mm((phi * wu[:, None]).T, phi))
                    A_["Sdw"].add_(_mm((d_ * wu[:, None]).T, d_)); A_["Sd"].add_(_mm(d_.T, d_))
                    A_["sw"] += wu.double().sum().item(); A_["n"] += du.shape[0]
                    dn2 = d_.square().sum(1)
                    if "q" not in A_:                       # group thresholds: quartiles of ‖δ_t‖² on the first microbatch
                        A_["q"] = torch.quantile(dn2[: 8192], torch.tensor([0.25, 0.5, 0.75], device=dev))
                    grp = torch.bucketize(dn2, A_["q"])
                    for c_ in range(4):
                        sel = grp == c_
                        if sel.any():
                            ph, dd, ww = phi[sel], d_[sel], wu[sel]
                            A_[f"Phi{c_}"].add_(_mm(ph.T, ph)); A_[f"Kw{c_}"].add_(_mm((dd * ww[:, None]).T, dd))
                            A_[f"n{c_}"] += int(sel.sum().item())
                    if L in DEPTH_DOWN:
                        wd, h_ = S_["wd"], phi * S_["u"]
                        A_["HHw"].add_(_mm((h_ * wd[:, None]).T, h_)); A_["HH"].add_(_mm(h_.T, h_))
                        A_["PPwd"].add_(_mm((phi * wd[:, None]).T, phi)); A_["swd"] += wd.double().sum().item()
                    # correlation diagnostics: ‖δ‖² against gate statistics, per token
                    gm, gs2 = phi.mean(1), phi.square().mean(1)
                    for nm, v in (("dn2", dn2), ("gm", gm), ("gs2", gs2), ("wu", wu)):
                        A_[f"m_{nm}"] += v.double().sum().item(); A_[f"m2_{nm}"] += v.double().square().sum().item()
                    for nm, v in (("gm", gm), ("gs2", gs2), ("wu", wu)):
                        A_[f"x_dn2_{nm}"] += (dn2.double() * v.double()).sum().item()
                out.register_hook(bl)
                return
            if a.only_uuw:
                def bu1(gr, L=L):
                    du = gr.detach().reshape(-1, gr.shape[-1]).float()
                    acc[L]["UUw"].add_(_mm((du * st[L]["wu"][:, None]).T, du))
                    acc[L]["nu"] += du.shape[0]
                out.register_hook(bu1)
                return
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            st[L]["x"] = x
            A_ = acc[L]
            A_["Sx"].add_(_mm(x.T, x)); A_["mx"] += x.double().sum(0); A_["n"] += x.shape[0]
            A_["PP"].add_(_mm(st[L]["phi"].T, st[L]["phi"]))

            def bu(gr, L=L):
                S_ = st[L]
                du = gr.detach().reshape(-1, gr.shape[-1]).float()
                gB = _mm(du.T, S_["z"])
                A_ = acc[L]
                A_["H"].add_(_mm(gB, gB.T)); A_["S"].add_(gB); A_["M"] += 1
                d_ = S_["delta"]
                A_["Sdw"].add_(_mm((d_ * S_["wu"][:, None]).T, d_))
                if L in DEPTH_DOWN:
                    wd = S_["wd"]
                    A_["Sxwd"].add_(_mm((S_["x"] * wd[:, None]).T, S_["x"]))
                    A_["mxwd"] += (S_["x"] * wd[:, None]).double().sum(0)
                    A_["swd"] += wd.double().sum().item()
            out.register_hook(bu)

        def fuA(m, inp, out, L=L):
            z = out.detach().reshape(-1, out.shape[-1]).float()
            st[L]["z"], st[L]["wu"] = z, z.square().sum(1)

        def fd(m, inp, out, L=L):
            def bd(gr, L=L):
                st[L]["delta"] = gr.detach().reshape(-1, gr.shape[-1]).float()
            out.register_hook(bd)

        def fdA(m, inp, out, L=L):
            def bdA(gr, L=L):
                st[L]["wd"] = gr.detach().reshape(-1, gr.shape[-1]).float().square().sum(1)
            out.register_hook(bdA)
        handles += [u.register_forward_hook(fu), u.lora_A["default"].register_forward_hook(fuA)]
        if not a.only_uuw:
            handles += [g.register_forward_hook(fg), dn.register_forward_hook(fd)]
        if L in DEPTH_DOWN and not (a.only_uuw or a.groups or a.isserlis):
            handles.append(dn.lora_A["default"].register_forward_hook(fdA))
        if a.save_w:
            for m, w in (("gate", g), ("up", u), ("down", dn)):
                A_, B_ = pair_of[id(w.lora_A["default"].weight)]
                extra[f"{L}|W_{m}"] = (w.base_layer.weight.detach().float() + float(w.scaling["default"])
                                       * (B_.detach().float() @ A_.detach().float())).cpu()
    if a.save_w:
        idx = sorted(pidx[(L, m)] for L in layers for m in ("up_proj", "down_proj"))
        us = used_state(opt, idx)
        for L in layers:
            for m, s in (("up_proj", "B"), ("down_proj", "B"), ("up_proj", "A")):
                extra[f"{L}|used_{m}_{s}"] = tuple(us[(pidx[(L, m)], s)][:3])
    lora = [p for A_, B_ in opt.pairs for p in (A_, B_)]
    nostep = _NoStep(lora)
    dl, start = draw_loader(ra, a.n_draws, a.data_offset)
    it = iter(dl)
    model.train()
    chk = None
    for n in range(a.n_draws):
        _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=None, device=dev)
        if n == 0 and not (a.only_uuw or a.ladder or a.groups or a.isserlis):          # hook sum of g_B must equal B_up.grad (layer 0 and the last layer)
            chk = {}
            for L in (0, layers[-1]):
                _, Bu = pair_of[id(wrap(L, "up_proj").lora_A["default"].weight)]
                chk[L] = ((acc[L]["S"] - Bu.grad.float()).norm() / Bu.grad.float().norm()).item()
            print(json.dumps({"event": "check", "hook_gB_rel": chk, "sec": time.time() - t0}), flush=True)
            assert all(v < 1e-3 for v in chk.values()), chk
        if (n + 1) % 2 == 0:
            print(json.dumps({"event": "draw", "n": n + 1, "sec": time.time() - t0}), flush=True)
    for hd in handles:
        hd.remove()
    meta = dict(step=step_T, n_draws=a.n_draws, data_start=start, accum=ra.grad_accum_steps, lora_r=r,
                delta=float(ra.precond_delta), hook_gB_rel=chk, ckpt=a.ckpt, layers=layers)
    pay = dict(meta=meta, extra=extra,
               acc={f"{L}|{k}": (v.cpu() if torch.is_tensor(v) else v) for L in layers for k, v in acc[L].items()})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    torch.save(pay, a.out)
    print(json.dumps({"event": "done", "out": a.out, "sec": time.time() - t0}), flush=True)


def silu_joint_kernel(mu_g, mu_u, Sgg, Sug, Suu, n=12, tile=128, fn=None):
    """E[h_i h_j], h = SiLU(g) ⊙ u, (g, u) jointly Gaussian (means mu_g, mu_u; Cov(g,g) = Sgg, Cov(u,g) = Sug with
    Sug[i, j] = Cov(u_i, g_j), Cov(u,u) = Suu). Per pair: g_i = μ_i + s_i z1, g_j = μ_j + s_j(ρ z1 + c z2) (z1, z2 iid
    N(0,1), c = sqrt(1-ρ²)); u given (z1, z2) is Gaussian with mean μ_u + α z1 + β z2 (α, β = Cov(u, z1), Cov(u, z2))
    and covariance Suu - ααᵀ - ββᵀ, so E[h_i h_j] = E_z[f(g_i) f(g_j) (m_i m_j + C_ij)], evaluated by n x n
    Gauss-Hermite nodes, vectorized over (tile x d) blocks. On the diagonal (c = 0) β = 0. fn replaces SiLU (e.g.
    silu_prime for gate_B's Ψ = E[(u ⊙ SiLU'(g))(·)ᵀ])."""
    import numpy as np
    x, w = np.polynomial.hermite_e.hermegauss(n)
    x = torch.tensor(x, dtype=mu_g.dtype, device=mu_g.device)
    w = torch.tensor(w / w.sum(), dtype=mu_g.dtype, device=mu_g.device)
    f = fn if fn is not None else (lambda z: z * torch.sigmoid(z))
    sd = Sgg.diagonal().clamp_min(1e-30).sqrt()
    d = mu_g.numel()
    out = torch.empty(d, d, dtype=mu_g.dtype, device=mu_g.device)
    X1, X2 = x[:, None], x[None, :]                         # node grids (k, l)
    W2 = w[:, None] * w[None, :]
    for i0 in range(0, d, tile):
        i1 = min(d, i0 + tile)
        I = slice(i0, i1)
        rho = (Sgg[I] / (sd[I, None] * sd[None, :])).clamp(-1, 1)                     # (t, d)
        c = (1 - rho.square()).clamp_min(0).sqrt()
        live = c > 1e-6
        cs = torch.where(live, c, torch.ones_like(c))
        a_i = Sug[I, I].diagonal()[:, None] / sd[I, None]                               # α_i = Cov(u_i, g_i)/s_i  (t,1)
        b_i = torch.where(live, (Sug[I, :] / sd[None, :] - rho * a_i) / cs, torch.zeros_like(c))   # β_i (t, d)
        a_j = Sug[:, I].T / sd[I, None]                                                  # α_j = Cov(u_j, g_i)/s_i (t,d)
        b_j = torch.where(live, (Sug.diagonal()[None, :] / sd[None, :] - rho * a_j) / cs, torch.zeros_like(c))
        Cij = Suu[I] - a_i * a_j - b_i * b_j
        gi = mu_g[I, None, None, None] + sd[I, None, None, None] * X1[None, None]        # (t,1,n,1)
        gj = mu_g[None, :, None, None] + sd[None, :, None, None] * (rho[..., None, None] * X1 + c[..., None, None] * X2)
        mi = mu_u[I, None, None, None] + a_i[..., None, None] * X1 + b_i[..., None, None] * X2
        mj = mu_u[None, :, None, None] + a_j[..., None, None] * X1 + b_j[..., None, None] * X2
        val = f(gi) * f(gj) * (mi * mj + Cij[..., None, None])
        out[I] = (val * W2).sum((-2, -1))
        del gi, gj, mi, mj, val
    return 0.5 * (out + out.T)


def joint_kernel_mc_check(mu_g, mu_u, Sgg, Sug, Suu, Kh, n_pairs=1000, n_mc=100_000, seed=0):
    """silu_joint_kernel against Monte Carlo of the 4-d Gaussian (g_i, g_j, u_i, u_j), random pairs (10% diagonal)."""
    gen = torch.Generator(device=mu_g.device).manual_seed(seed)
    d = mu_g.numel()
    I = torch.randint(0, d, (n_pairs,), generator=gen, device=mu_g.device)
    J = torch.randint(0, d, (n_pairs,), generator=gen, device=mu_g.device)
    J[: n_pairs // 10] = I[: n_pairs // 10]
    ids = torch.stack([I, J], 1)
    mean = torch.cat([mu_g[ids], mu_u[ids]], 1)                                           # (p, 4)
    C = torch.empty(n_pairs, 4, 4, dtype=mu_g.dtype, device=mu_g.device)
    for p_, (A_, B_) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        a_, b_ = ids[:, A_], ids[:, B_]
        C[:, A_, B_] = Sgg[a_, b_]
        C[:, 2 + A_, 2 + B_] = Suu[a_, b_]
        C[:, 2 + A_, B_] = Sug[a_, b_]
        C[:, B_, 2 + A_] = Sug[a_, b_]
    eye = torch.eye(4, dtype=C.dtype, device=C.device)
    Lc = torch.linalg.cholesky(C + 1e-6 * C.diagonal(dim1=1, dim2=2).mean(1)[:, None, None] * eye)
    z = torch.randn(n_pairs, n_mc, 4, generator=gen, device=mu_g.device, dtype=mu_g.dtype)
    s = mean[:, None, :] + z @ Lc.mT
    f = lambda q: q * torch.sigmoid(q)
    prod = f(s[..., 0]) * s[..., 2] * f(s[..., 1]) * s[..., 3]
    mc, se = prod.mean(1), prod.std(1) / n_mc ** 0.5
    q = Kh[I, J]
    return dict(med_abs_over_se=((q - mc).abs() / se).median().item(),
                max_abs_over_se=((q - mc).abs() / se).max().item(),
                med_rel=((q - mc).abs() / mc.abs().clamp_min(1e-30)).median().item())


def _depth_T(blocks, L, dev):
    """Undamped up_B truth T of layer L from a list of gather_depth payloads (ustat_T of their pooled H, S)."""
    H = sum(b["acc"][f"{L}|H"].to(dev).double() for b in blocks)
    S = sum(b["acc"][f"{L}|S"].to(dev).double() for b in blocks)
    m0 = blocks[0]["meta"]
    M = sum(b["acc"][f"{L}|M"] for b in blocks)
    return ustat_T(H, S.T, M, m0["accum"], m0["lora_r"]), S, M


def cmd_score_depth(a):
    """Held-out up_B models per layer: fit on one half of the gather_depth blocks, score on the other (and swap).
    Models: nys (checkpoint), orc256 (fit-half truth), c = K ⊙ Φ, c_m1, c_m1_reuse (S_δ := stored down_B metric),
    c_kernel_xnys (Φ from the Gaussian kernel on the stored up_A metric, rescaled to tr Cov_x). Plus the step check:
    1 − cos of M^-½ Ḡ against T̃^-½ Ḡ (lin) and of the polar direction W msign(W Ḡ) (pol), Ḡ and T̃ of the SCORE half."""
    from dside_step_err import cos, msign, psd_pow
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    from structure_kl import logdet, lowrank

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    B = sorted((torch.load(f, weights_only=False, mmap=True) for f in a.gather.split(",")),
               key=lambda b: b["meta"]["data_start"])
    w0 = next(b for b in B if b["extra"])["extra"]
    h = len(B) // 2
    halves = [B[:h], B[h:]]
    delta = B[0]["meta"]["delta"]
    ad = None
    if a.adapter:                     # LoRA factors -> base W = W_eff - BA (alpha/r = 1 in this run)
        from peft.utils import load_peft_weights
        ad = load_peft_weights(a.adapter, device="cpu")
    UU = [torch.load(f, weights_only=False, mmap=True) for f in a.uuw.split(",")] if a.uuw else []
    uu_starts = {b["meta"]["data_start"] for b in UU}
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        Wd, Wg = w0[f"{L}|W_down"].to(dev).double(), w0[f"{L}|W_gate"].to(dev).double()
        extra_row = {}
        if ad is not None:
            pre = f"base_model.model.model.layers.{L}.mlp."
            BA = {m: ad[pre + f"{m}_proj.lora_B.weight"].double() @ ad[pre + f"{m}_proj.lora_A.weight"].double()
                  for m in ("up", "down", "gate")}
            Wd_base = Wd - BA["down"].to(dev)
            extra_row["delta_rel"] = {m: (BA[m].norm() / (w0[f"{L}|W_{m}"].double() - BA[m]).norm()).item()
                                      for m in ("up", "down", "gate")}
        nys = used_dense(*(x.to(dev).double() for x in w0[f"{L}|used_up_proj_B"]))
        Sreuse = used_dense(*(x.to(dev).double() for x in w0[f"{L}|used_down_proj_B"]))
        SupA = used_dense(*(x.to(dev).double() for x in w0[f"{L}|used_up_proj_A"]))
        res = {}
        for fi, (fit, sco) in enumerate(((halves[0], halves[1]), (halves[1], halves[0]))):
            Tf, _, _ = _depth_T(fit, L, dev)
            Ts, Ss, Ms = _depth_T(sco, L, dev)
            Tf, Ts = damp(Tf, delta), damp(Ts, delta)
            ldf, lds = logdet(Tf), logdet(Ts)
            N = sum(b["acc"][f"{L}|n"] for b in fit)
            g = lambda k: sum(b["acc"][f"{L}|{k}"].to(dev).double() for b in fit) / N
            PP, Sdw, Sx = g("PP"), g("Sdw"), g("Sx")
            mx = sum(b["acc"][f"{L}|mx"].to(dev) for b in fit) / N
            trc = Sx.diagonal().mean() - mx.square().mean()
            Cn = SupA * (trc / SupA.diagonal().mean())
            Phik = silu_kernel((Wg @ mx).float(), (Wg @ Cn @ Wg.T).float()).double()
            K = Wd.T @ Sdw @ Wd
            hc = hadamard_compressed(Wd, Sdw, Sreuse, PP, "B", (1,))
            P = {"c": K * PP, "c_m1": hc["c_m1"], "c_m1_reuse": hc["c_m1_reuse"], "c_kernel_xnys": K * Phik}
            M = {"nys": nys, "orc256": lowrank(Tf, 256), "diagT": torch.diag(Tf.diagonal())}
            if ad is not None:
                P["c_base"] = (Wd_base.T @ Sdw @ Wd_base) * PP
            fit_starts = {b["meta"]["data_start"] for b in fit}
            if UU and fit_starts == uu_starts:          # token-exact (d) on exactly the fit rows
                P["d"] = sum(b["acc"][f"{L}|UUw"].to(dev).double() for b in UU) / sum(b["acc"][f"{L}|nu"] for b in UU)
            for n_, X in P.items():
                X = 0.5 * (X + X.T)
                cand = {"D": corr_cal(X, Tf.diagonal()), "R": damp(X, delta)}
                kk = {}
                for hh, Mx in cand.items():
                    try:
                        kk[hh] = kl_best_scale(Tf, Mx, ldf)
                    except torch.linalg.LinAlgError:
                        kk[hh] = float("inf")
                M[n_] = cand[min(kk, key=kk.get)]
            if a.dfit:         # KL-optimal diagonal rescaling D P D of each structured shape (nlalib), fit half
                from nlalib.spd import gaussian_kl_diag_rescale
                for n_ in ("c", "c_m1_reuse", "c_kernel_xnys"):
                    X = 0.5 * (P[n_] + P[n_].T)
                    X = X + 1e-6 * X.diagonal().mean() * torch.eye(X.shape[0], dtype=X.dtype, device=dev)
                    dd, _ = gaussian_kl_diag_rescale(Tf, X, max_ratio=DFIT_BOX)
                    M[f"dfit_{n_}"] = dd[:, None] * X * dd[None, :]
                    try:
                        _, lam, V, Lc = whiten_curve(Tf, M[f"dfit_{n_}"], (256,))
                        M[f"u_dfit_{n_}"] = base_plus_rank(lam, V, Lc, 256)
                        del lam, V, Lc
                    except (AssertionError, torch.linalg.LinAlgError):
                        print(json.dumps({"event": "u_dfit_failed", "model": n_}), flush=True)
            if a.uniform:      # structured base + rank-256 KL-mass correction in base-whitened coords, fit half
                for n_ in ("c_kernel_xnys", "c_m1_reuse"):
                    _, lam, V, Lc = whiten_curve(Tf, M[n_], (256,))
                    M[f"u_{n_}"] = base_plus_rank(lam, V, Lc, 256)
                    del lam, V, Lc
            kl = {n_: kl_best_scale(Ts, Mx, lds) for n_, Mx in M.items()}
            kl["Tfit"] = kl_best_scale(Ts, Tf, lds)
            Gbar = B[0]["meta"]["accum"] * Ss / Ms                              # d_out x r, score half
            WT = psd_pow(Ts, -0.5)
            step = {}
            for n_, Mx in ({} if a.no_step else M).items():
                Wm = psd_pow(Mx, -0.5)
                step[n_] = {"lin": 1 - cos(Wm @ Gbar, WT @ Gbar),
                            "pol": 1 - cos(Wm @ msign(Wm @ Gbar), WT @ msign(WT @ Gbar))}
            res[fi] = dict(kl=kl, step=step)
            print(json.dumps({"L": L, "fold": fi, "kl": {k: round(v, 1) for k, v in kl.items()},
                              "pol": {k: round(v["pol"], 4) for k, v in step.items()},
                              "sec": round(time.time() - t0, 1)}), flush=True)
            del Tf, Ts, M, P, PP, K, Phik
            torch.cuda.empty_cache()
        avg = lambda f: {k: sum(f(res[i], k) for i in res) / len(res) for k in res[0]["kl"]}
        common = set.intersection(*(set(r_["kl"]) for r_ in res.values()))
        rows.append(dict(layer=L, kl_ho={k: sum(r_["kl"][k] for r_ in res.values()) / len(res) for k in common},
                         kl_fold={i: r_["kl"] for i, r_ in res.items()}, folds=res, **extra_row))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), meta=[b["meta"] for b in B], rows=rows), open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "rows": len(rows), "sec": time.time() - t0}), flush=True)


def cmd_score_down_joint(a):
    """down_A at DEPTH_DOWN layers: Gaussian joint kernel E[w h hᵀ] from gather_depth statistics (rows disjoint from
    the dside_kl_fit truth, so held-out), with x ~ N(μ_w, C_w) the ‖e‖²-weighted moments (the estimator's per-token
    weight: g_A = Σ_t e_t h_tᵀ). Also the unweighted-x version, top-m + diag compressions, and c = (W_u S_w W_uᵀ) ⊙ Φ
    from the same rows, against the checkpoint Nystrom metric."""
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    from structure_kl import logdet, lowrank

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    B = [torch.load(f, weights_only=False, mmap=True) for f in a.gather.split(",")]
    w0 = next(b for b in B if b["extra"])["extra"]
    pays, meta = load_acc(a.acc)
    pair = {(L, mod): int(i) for i, (L, mod) in meta["names"].items()}
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        i = pair[(L, "down_proj")]
        Tt = damp(truth(pays, meta, i, "A", dev), meta["delta"])
        ldT = logdet(Tt)
        D, U, K_ = (x.to(dev).double() for x in pays[0]["used"][f"{i}|A"])
        Wg, Wu = w0[f"{L}|W_gate"].to(dev).double(), w0[f"{L}|W_up"].to(dev).double()
        N = sum(b["acc"][f"{L}|n"] for b in B)
        g = lambda k: sum(b["acc"][f"{L}|{k}"].to(dev).double() for b in B)
        sw = sum(b["acc"][f"{L}|swd"] for b in B)
        PP, Sx, mx = g("PP") / N, g("Sx") / N, g("mx") / N
        Sxw, mxw = g("Sxwd") / sw, g("mxwd") / sw
        out = {}
        M = {"nys": used_dense(D, U, K_), "orc256_insample": lowrank(Tt, 256)}
        M["c"] = (Wu @ (g("Sxwd") / N) @ Wu.T) * PP
        for tag, (mu, S2) in (("w", (mxw, Sxw)), ("u", (mx, Sx))):
            C = S2 - mu[:, None] * mu[None, :]
            tk = time.time()
            Kh = silu_joint_kernel((Wg @ mu).float(), (Wu @ mu).float(), (Wg @ C @ Wg.T).float(),
                                   (Wu @ C @ Wg.T).float(), (Wu @ C @ Wu.T).float()).double()
            out[f"kernel_sec_{tag}"] = time.time() - tk
            if tag == "w":
                out["mc"] = joint_kernel_mc_check((Wg @ mu).float(), (Wu @ mu).float(), (Wg @ C @ Wg.T).float(),
                                                  (Wu @ C @ Wg.T).float(), (Wu @ C @ Wu.T).float(), Kh.float())
                for m in (1, 16, 64):
                    M[f"jk_m{m}"] = phi_compressed(Kh, m)
                Clr = lowrank(S2 + 1e-8 * S2.diagonal().mean() * torch.eye(2048, dtype=S2.dtype, device=dev), 256) \
                    - mu[:, None] * mu[None, :]
                M["jk_xlr"] = silu_joint_kernel((Wg @ mu).float(), (Wu @ mu).float(), (Wg @ Clr @ Wg.T).float(),
                                                (Wu @ Clr @ Wg.T).float(), (Wu @ Clr @ Wu.T).float()).double()
            M[f"jk_{tag}"] = Kh
        kl, how = {}, {}
        for n_, X in M.items():
            X = 0.5 * (X + X.T)
            cand = {"as_is": X} if n_ in ("nys", "orc256_insample") else {"D": corr_cal(X, Tt.diagonal()),
                                                                          "R": damp(X, meta["delta"])}
            kk = {}
            for hh, Mx in cand.items():
                try:
                    kk[hh] = kl_best_scale(Tt, Mx, ldT)
                except torch.linalg.LinAlgError:
                    kk[hh] = float("inf")
            how[n_] = min(kk, key=kk.get)
            kl[n_] = kk[how[n_]]
        rows.append(dict(layer=L, kl=kl, how=how, **out))
        print(json.dumps({"L": L, "kl": {k: round(v, 1) for k, v in kl.items()}, "how": how, "mc": out["mc"],
                          "sec": round(time.time() - t0, 1)}), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


def silu_prime(z):
    s = torch.sigmoid(z)
    return s * (1 + z * (1 - s))


def cmd_gather_gate(a):
    """gate_B at the selected layers, accumulated separately for even / odd B128 draws (disjoint rows -> the two
    held-out halves): truth H = Σ_mb g_B g_Bᵀ, S = Σ_mb g_B (g_B = Σ_t δg_t z_tᵀ, δg = ∂L/∂(gate output), z = A_gate x),
    Ψ = Σ ψψᵀ with ψ = u ⊙ SiLU'(g) (so δg = ψ ⊙ (W_dᵀ δ) exactly), Sdw = Σ ‖z‖² δδᵀ, Sx = Σ xxᵀ, mx = Σ x."""
    import torch.nn.functional as F

    from dside_kl_fit import draw_loader, load_frozen
    from metric_vs_truth import _NoStep, used_state
    from lora_playground.training_kernel import run_one_train_step

    t0 = time.time()
    dev = torch.device("cuda")
    layers = [int(x) for x in a.layers.split(",")]
    fz = load_frozen(a.ckpt, layers, dev)
    ra, bare, model, opt, names = fz["ra"], fz["bare"], fz["model"], fz["opt"], fz["names"]
    del fz["ck"]
    mods = dict(bare.named_modules())
    wrap = lambda L, m: next(v for k, v in mods.items() if k.endswith(f"layers.{L}.mlp.{m}"))
    pair_of = {id(A): (A, B) for A, B in opt.pairs}
    pidx = {(L, mod): i for i, (L, mod, _) in names.items()}
    r = ra.lora_r
    par = [0]
    acc, st, extra, handles, chk = {}, {}, {}, [], {}
    for L in layers:
        g, u, dn = wrap(L, "gate_proj"), wrap(L, "up_proj"), wrap(L, "down_proj")
        if a.ladder:
            acc[L] = {0: dict(**{k: torch.zeros(8192, 8192, device=dev) for k in ("UUw", "UU", "Psi", "Psiw")},
                              **{k: torch.zeros(2048, 2048, device=dev) for k in ("Sdw", "Sd")}, sw=0.0, n=0, M=0,
                              dep={})}
        else:
            acc[L] = {h: dict(H=torch.zeros(8192, 8192, device=dev), S=torch.zeros(8192, r, device=dev),
                              Psi=torch.zeros(8192, 8192, device=dev), Sdw=torch.zeros(2048, 2048, device=dev),
                              Sx=torch.zeros(2048, 2048, device=dev),
                              mx=torch.zeros(2048, device=dev, dtype=torch.float64), n=0, M=0) for h in (0, 1)}
        st[L] = {}

        def fg(m, inp, out, L=L):
            g_ = out.detach().reshape(-1, out.shape[-1]).float()
            st[L]["gp"] = silu_prime(g_)
            if a.ladder:
                st[L]["phi"] = F.silu(g_)

                def bgl(gr, L=L):
                    S_, A_ = st[L], acc[L][0]
                    dg = gr.detach().reshape(-1, gr.shape[-1]).float()
                    w_, d_, psi = S_["w"], S_["delta"], S_["u"] * S_["gp"]
                    A_["UUw"].add_(_mm((dg * w_[:, None]).T, dg)); A_["UU"].add_(_mm(dg.T, dg))
                    A_["Psi"].add_(_mm(psi.T, psi)); A_["Psiw"].add_(_mm((psi * w_[:, None]).T, psi))
                    A_["Sdw"].add_(_mm((d_ * w_[:, None]).T, d_)); A_["Sd"].add_(_mm(d_.T, d_))
                    A_["sw"] += w_.double().sum().item(); A_["n"] += dg.shape[0]
                    av = _mm(d_, extra[f"{L}|W_down"].to(dev))          # a = W_dᵀ δ per token (rows)
                    for nm, (x1, x2) in (("up", (av, S_["phi"])), ("gate", (av, psi)), ("down", (S_["u"], S_["phi"]))):
                        dep = A_["dep"].setdefault(nm, {})
                        q1, q2 = x1.square(), x2.square()
                        n1, n2 = q1.sum(1).double(), q2.sum(1).double()
                        for k_, v_ in (("t1", n1), ("t2", n2), ("t11", n1 * n1), ("t22", n2 * n2), ("t12", n1 * n2)):
                            dep[k_] = dep.get(k_, 0.0) + v_.sum().item()
                        for k_, v_ in (("c1", q1), ("c2", q2), ("c11", q1 * q1), ("c22", q2 * q2), ("c12", q1 * q2)):
                            dep[k_] = dep.get(k_, 0) + v_.double().sum(0)
                        dep["n"] = dep.get("n", 0) + x1.shape[0]
                out.register_hook(bgl)
                return

            def bg(gr, L=L):
                S_ = st[L]
                dg = gr.detach().reshape(-1, gr.shape[-1]).float()
                gB = _mm(dg.T, S_["z"])
                A_ = acc[L][par[0]]
                A_["H"].add_(_mm(gB, gB.T)); A_["S"].add_(gB); A_["M"] += 1
                psi = S_["u"] * S_["gp"]
                A_["Psi"].add_(_mm(psi.T, psi))
                d_ = S_["delta"]
                A_["Sdw"].add_(_mm((d_ * S_["w"][:, None]).T, d_))
                if "dg_rel" not in chk.get(L, {}):
                    Wd = extra[f"{L}|W_down"].to(dev)
                    chk.setdefault(L, {})["dg_rel"] = ((psi * _mm(d_, Wd) - dg).norm() / dg.norm()).item()
            out.register_hook(bg)

        def fgA(m, inp, out, L=L):
            z = out.detach().reshape(-1, out.shape[-1]).float()
            st[L]["z"], st[L]["w"] = z, z.square().sum(1)

        def fu(m, inp, out, L=L):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            st[L]["u"] = out.detach().reshape(-1, out.shape[-1]).float()
            if a.ladder:
                return
            A_ = acc[L][par[0]]
            A_["Sx"].add_(_mm(x.T, x)); A_["mx"] += x.double().sum(0); A_["n"] += x.shape[0]

        def fd(m, inp, out, L=L):
            def bd(gr, L=L):
                st[L]["delta"] = gr.detach().reshape(-1, gr.shape[-1]).float()
            out.register_hook(bd)
        handles += [g.register_forward_hook(fg), g.lora_A["default"].register_forward_hook(fgA),
                    u.register_forward_hook(fu), dn.register_forward_hook(fd)]
        for m, w in (("gate", g), ("up", u), ("down", dn)):
            A_, B_ = pair_of[id(w.lora_A["default"].weight)]
            extra[f"{L}|W_{m}"] = (w.base_layer.weight.detach().float() + float(w.scaling["default"])
                                   * (B_.detach().float() @ A_.detach().float())).cpu()
    idx = sorted(pidx[(L, m)] for L in layers for m in ("gate_proj", "down_proj"))
    us = used_state(opt, idx)
    for L in layers:
        for m in ("gate_proj", "down_proj"):
            extra[f"{L}|used_{m}_B"] = tuple(us[(pidx[(L, m)], "B")][:3])
    lora = [p for A_, B_ in opt.pairs for p in (A_, B_)]
    nostep = _NoStep(lora)
    dl, start = draw_loader(ra, a.n_draws, a.data_offset)
    it = iter(dl)
    model.train()
    for n in range(a.n_draws):
        par[0] = n % 2
        if a.ladder and n % 2 == 1:          # ladder: even draws only (the parity-0 truth half's rows)
            for _ in range(ra.grad_accum_steps):
                next(it)
            continue
        _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=None, device=dev)
        if n == 0 and not a.ladder:
            for L in layers:
                _, Bg = pair_of[id(wrap(L, "gate_proj").lora_A["default"].weight)]
                chk[L]["hook_gB_rel"] = ((acc[L][0]["S"] - Bg.grad.float()).norm() / Bg.grad.float().norm()).item()
            print(json.dumps({"event": "check", "chk": chk, "sec": time.time() - t0}), flush=True)
            assert all(v["hook_gB_rel"] < 1e-3 and v["dg_rel"] < 2e-2 for v in chk.values()), chk
        if (n + 1) % 8 == 0:
            print(json.dumps({"event": "draw", "n": n + 1, "sec": time.time() - t0}), flush=True)
    for hd in handles:
        hd.remove()
    meta = dict(n_draws=a.n_draws, data_start=start, accum=ra.grad_accum_steps, lora_r=r,
                delta=float(ra.precond_delta), checks=chk, ckpt=a.ckpt, layers=layers)
    cpu = lambda v: (v.cpu() if torch.is_tensor(v) else
                     {k2: cpu(v2) for k2, v2 in v.items()} if isinstance(v, dict) else v)
    pay = dict(meta=meta, extra=extra, acc={f"{L}|{h}|{k}": cpu(v)
                                            for L in layers for h in acc[L] for k, v in acc[L][h].items()})
    torch.save(pay, a.out)
    print(json.dumps({"event": "done", "out": a.out, "sec": time.time() - t0}), flush=True)


def cmd_score_gate(a):
    """Held-out gate_B: fit on even draws of every block, score on odd (and swap). Models: nys (checkpoint), orc256,
    diagT, c = K ⊙ Ψ (K = W_dᵀ S_δ,w W_d), Ψ rank-1 + diag, rank-1 with S_δ := stored down_B metric, and the kernel
    Ψ_k = E[(u ⊙ SiLU'(g))(·)ᵀ] under the joint Gaussian (g, u) = (W_g x, W_u x), x ~ N(mean, cov) of the fit rows."""
    from dside_step_err import cos, msign, psd_pow
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    from structure_kl import logdet, lowrank

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    B = [torch.load(f, weights_only=False, mmap=True) for f in a.gather.split(",")]
    m0 = B[0]["meta"]
    ex = B[0]["extra"]
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        get = lambda h, k: sum(b["acc"][f"{L}|{h}|{k}"].to(dev).double() if torch.is_tensor(b["acc"][f"{L}|{h}|{k}"])
                               else b["acc"][f"{L}|{h}|{k}"] for b in B)
        T = {}
        for h in (0, 1):
            T[h] = damp(ustat_T(get(h, "H"), get(h, "S").T, get(h, "M"), m0["accum"], m0["lora_r"]), m0["delta"])
        Wd, Wg, Wu = (ex[f"{L}|W_{m}"].to(dev).double() for m in ("down", "gate", "up"))
        nys = used_dense(*(x.to(dev).double() for x in ex[f"{L}|used_gate_proj_B"]))
        Sre = used_dense(*(x.to(dev).double() for x in ex[f"{L}|used_down_proj_B"]))
        res = {}
        for fh in (0, 1):
            Tf, Ts = T[fh], T[1 - fh]
            ldf, lds = logdet(Tf), logdet(Ts)
            N = get(fh, "n")
            Psi, Sdw, Sx, mx = get(fh, "Psi") / N, get(fh, "Sdw") / N, get(fh, "Sx") / N, get(fh, "mx") / N
            C = Sx - mx[:, None] * mx[None, :]
            tk = time.time()
            Psik = silu_joint_kernel((Wg @ mx).float(), (Wu @ mx).float(), (Wg @ C @ Wg.T).float(),
                                     (Wu @ C @ Wg.T).float(), (Wu @ C @ Wu.T).float(), fn=silu_prime).double()
            ksec = time.time() - tk
            K = Wd.T @ Sdw @ Wd
            hc = hadamard_compressed(Wd, Sdw, Sre, Psi, "B", (1, 16))
            P = {"c": K * Psi, "c_m1": hc["c_m1"], "c_m16": hc["c_m16"], "c_m1_reuse": hc["c_m1_reuse"],
                 "c_kernel": K * Psik}
            M = {"nys": nys, "orc256": lowrank(Tf, 256), "diagT": torch.diag(Tf.diagonal())}
            for n_, X in P.items():
                X = 0.5 * (X + X.T)
                cand = {"D": corr_cal(X, Tf.diagonal()), "R": damp(X, m0["delta"])}
                kk = {}
                for hh, Mx in cand.items():
                    try:
                        kk[hh] = kl_best_scale(Tf, Mx, ldf)
                    except torch.linalg.LinAlgError:
                        kk[hh] = float("inf")
                M[n_] = cand[min(kk, key=kk.get)]
            kl = {n_: kl_best_scale(Ts, Mx, lds) for n_, Mx in M.items()}
            kl["Tfit"] = kl_best_scale(Ts, Tf, lds)
            Ss = get(1 - fh, "S")
            Gbar = m0["accum"] * Ss / get(1 - fh, "M")
            WT = psd_pow(Ts, -0.5)
            step = {}
            for n_, Mx in M.items():
                Wm = psd_pow(Mx, -0.5)
                step[n_] = {"lin": 1 - cos(Wm @ Gbar, WT @ Gbar),
                            "pol": 1 - cos(Wm @ msign(Wm @ Gbar), WT @ msign(WT @ Gbar))}
            res[fh] = dict(kl=kl, step=step, kernel_vs_emp=((Psik - Psi).norm() / Psi.norm()).item(), kernel_sec=ksec)
            print(json.dumps({"L": L, "fold": fh, "kl": {k: round(v, 1) for k, v in kl.items()},
                              "kernel_vs_emp": res[fh]["kernel_vs_emp"], "sec": round(time.time() - t0, 1)}), flush=True)
        rows.append(dict(layer=L, M_half=[get(h, "M") for h in (0, 1)],
                         kl_ho={k: sum(res[i]["kl"][k] for i in res) / 2 for k in res[0]["kl"]}, folds=res))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), meta=[b["meta"] for b in B], rows=rows), open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "sec": time.time() - t0}), flush=True)


def depth_tables(d):
    """Text tables for the depth sweep (depth_*.json), the down_A joint kernel (down_joint.json) and gate_B
    (gate.json), whichever exist."""
    import glob
    L_ = []
    w = L_.append
    rows = sorted((r for f in glob.glob(os.path.join(d, "depth_s*.json")) for r in json.load(open(f))["rows"]),
                  key=lambda r: r["layer"])
    ms = ["nys", "orc256", "diagT", "c", "c_m1", "c_m1_reuse", "c_kernel_xnys"]
    if rows:
        w("TABLE D1 (depth sweep, up_B, step 1125, held-out). KL(T̃_score‖M) nats, mean of 2 folds over 6 row blocks "
          "(rows 320000-326143, 8 B128 draws each; fit = 3 blocks, score = the other 3). Models fitted on the fit half "
          "(c = K ⊙ E[φφᵀ]; c_m1 = rank-1 Φ + diag; c_m1_reuse = c_m1 with S_δ := stored down_B Nystrom metric; "
          "c_kernel_xnys = K ⊙ Φ_kernel, Φ_kernel from the Gaussian pre-activation on the stored up_A metric). "
          "Tfit = fit-half truth as metric (noise floor). ratio = KL / KL(nys).")
        w(f"{'L':>3} | " + " ".join(f"{m:>13}" for m in ms + ["Tfit"]) + " | " + " ".join(f"{m:>13}" for m in ms[3:]))
        for r in rows:
            k = r["kl_ho"]
            w(f"{r['layer']:>3} | " + " ".join(f"{k[m]:13.1f}" for m in ms + ["Tfit"]) + " | "
              + " ".join(f"{k[m] / k['nys']:13.2f}" for m in ms[3:]))
        tot = {m: sum(r["kl_ho"][m] for r in rows) for m in ms + ["Tfit"]}
        w(f"{'sum':>3} | " + " ".join(f"{tot[m]:13.0f}" for m in ms + ["Tfit"]) + " | "
          + " ".join(f"{tot[m] / tot['nys']:13.2f}" for m in ms[3:]))
        best = {r["layer"]: min(ms[3:], key=lambda m: r["kl_ho"][m]) for r in rows}
        tb = sum(min(r["kl_ho"]["nys"], r["kl_ho"][best[r["layer"]]]) for r in rows)
        w(f"  per-layer best of (nys, structured): sum {tb:.0f} = {tb / tot['nys']:.2f} x nys; removable above the "
          f"floor: nys - Tfit = {tot['nys'] - tot['Tfit']:.0f}")
        w("")
        w("TABLE D2 (step check, same folds). 1 − cos between the d-side step with M and with T̃_score on the score-half "
          "B128 mean gradient Ḡ: lin = M^-½ Ḡ; pol = M^-½ msign(M^-½ Ḡ) (the recipe's one-sided d-side polar direction; "
          "the merged-rule Frobenius normalization cancels in the cosine). Mean of 2 folds.")
        w(f"{'L':>3} {'':>4} | " + " ".join(f"{m:>13}" for m in ms))
        for r in rows:
            for kk in ("lin", "pol"):
                v = {m: sum(f["step"][m][kk] for f in r["folds"].values()) / len(r["folds"]) for m in ms}
                w(f"{r['layer']:>3} {kk:>4} | " + " ".join(f"{v[m]:13.4f}" for m in ms))
        w("")
    fj = os.path.join(d, "down_joint.json")
    if os.path.exists(fj):
        R = json.load(open(fj))["rows"]
        cols = ["nys", "orc256_insample", "c", "jk_w", "jk_u", "jk_m1", "jk_m16", "jk_m64", "jk_xlr"]
        w("TABLE J (down_A joint Gaussian kernel, step 1125). KL(T̃‖M) vs the dside_kl_fit truth (rows 300000-306143); "
          "model statistics from the depth-gather rows 320000-326143 (held-out). jk_w = E[h hᵀ] with h = SiLU(W_g x) ⊙ "
          "(W_u x), x ~ N(μ_w, C_w) the ‖e‖²-weighted moments (the estimator's per-token weight); jk_u = unweighted x; "
          "jk_m{m} = jk_w compressed to top-m eigenpairs + diag; jk_xlr = jk_w with S_x as diag + rank 256 (inf = not "
          "PD); c = (W_u S_x,w W_uᵀ) ⊙ E[φφᵀ]; orc256 is in-sample (oracle).")
        w(f"{'L':>3} | " + " ".join(f"{c:>15}" for c in cols) + " | MC check (1000 pairs): med/max |err|/se, med rel")
        for r in R:
            w(f"{r['layer']:>3} | " + " ".join(f"{r['kl'][c]:15.1f}" for c in cols)
              + f" | {r['mc']['med_abs_over_se']:.2f} / {r['mc']['max_abs_over_se']:.2f}, {r['mc']['med_rel']:.3f}")
        w("")
    ur = sorted((r for f in glob.glob(os.path.join(d, "uniform_*.json")) for r in json.load(open(f))["rows"]),
                key=lambda r: r["layer"])
    if ur:
        um = ["nys", "c_kernel_xnys", "c_m1_reuse", "u_c_kernel_xnys", "u_c_m1_reuse", "c", "c_base"]
        w("TABLE U (uniform rules, up_B, held-out, same folds as D1). u_<m> = base m + rank-256 KL-mass correction "
          "fit on the fit-half truth in base-whitened coordinates (the deterministic limit of the recipe's Nystrom "
          "sketch); c_base = c with the base W_down (no LoRA delta). Ratios to nys; delta = ‖BA‖/‖W_base‖.")
        w(f"{'L':>3} | {'nys':>8} | " + " ".join(f"{m:>15}" for m in um[1:]) + f" | {'Tfit/nys':>8} | delta up/down/gate")
        for r in ur:
            k = r["kl_ho"]
            dl = r.get("delta_rel", {})
            w(f"{r['layer']:>3} | {k['nys']:8.1f} | " + " ".join(f"{k[m] / k['nys']:15.2f}" for m in um[1:])
              + f" | {k['Tfit'] / k['nys']:8.2f} | " + "/".join(f"{dl.get(m, float('nan')):.2f}" for m in ("up", "down", "gate")))
        tot = {m: sum(r["kl_ho"][m] for r in ur) for m in um + ["Tfit"]}
        w(f"{'sum':>3} | {tot['nys']:8.0f} | " + " ".join(f"{tot[m] / tot['nys']:15.2f}" for m in um[1:])
          + f" | {tot['Tfit'] / tot['nys']:8.2f} |")
        worst = {m: max(r["kl_ho"][m] / r["kl_ho"]["nys"] for r in ur) for m in um[1:]}
        w("  worst layer ratio: " + ", ".join(f"{m} {v:.2f}" for m, v in worst.items()))
        w("")
    lr = sorted((r for f in glob.glob(os.path.join(d, "ladder_*.json")) for r in json.load(open(f))["rows"]),
                key=lambda r: (r["side"], r["layer"]))
    if lr:
        lm = ["nys", "Tfit", "d1", "d2", "d3", "c", "c_u", "mix2", "mix4", "u_c", "u_d3", "u_mix2", "u_mix4"]
        w("TABLE L (assumption ladder, up_B, held-out fold 0: statistics on rows 320000-323071, scored on depth blocks "
          "d3-d5). Rungs: Tfit = truth (cross-token terms incl.); d1 = E[w δu δuᵀ] (drop cross-token; w = ‖A_up x‖², "
          "the token-diagonal weight of T_B); d2 = E[δu δuᵀ] (w -> mean); d3 = E[w aaᵀ] ⊙ E[w φφᵀ]/E[w] (weighted "
          "factorization, a = W_dᵀδ); c = E[w aaᵀ] ⊙ E[φφᵀ]; c_u = E[aaᵀ] ⊙ E[φφᵀ]; mix2/mix4 = Σ_c π_c E_c[w aaᵀ] ⊙ "
          "E_c[φφᵀ] over 2/4 quantile groups of ‖δ_t‖²; u_* = that base + rank-256 correction. KL, nats; corr = "
          "token-level corr(‖δ‖², ·) with gm = mean_i φ_i, gs2 = mean_i φ_i², w.")
        w(f"{'L':>3} | " + " ".join(f"{m:>8}" for m in lm) + " | corr(‖δ‖²: gm, gs2, w) | delta down")
        for r in lr:
            if r["side"] != "up_B":
                continue
            k = r["kl"]
            c_ = r["corr_dn2"]
            w(f"{r['layer']:>3} | " + " ".join(f"{k.get(m, float('nan')):8.1f}" for m in lm)
              + f" | {c_['gm']:6.3f} {c_['gs2']:6.3f} {c_['wu']:6.3f} | {r.get('delta_rel_down', float('nan')):.2f}")
        ups = [r for r in lr if r["side"] == "up_B"]
        if ups:
            tot = {m: sum(r["kl"][m] for r in ups) for m in lm}
            w(f"{'sum':>3} | " + " ".join(f"{tot[m]:8.0f}" for m in lm))
            w(f"{'/ny':>3} | " + " ".join(f"{tot[m] / tot['nys']:8.2f}" for m in lm))
            worst = {m: max(r["kl"][m] / r["kl"]["nys"] for r in ups) for m in lm[2:]}
            w("  worst layer ratio to nys: " + ", ".join(f"{m} {v:.2f}" for m, v in worst.items()))
        dn = [r for r in lr if r["side"] == "down_A"]
        if dn:
            dm = ["nys", "d1", "d2", "d3", "c", "c_u"]
            w("  down_A ladder (raw models, rows 320000-323071 vs the dside truth on rows 300000-306143): d1 = E[w hhᵀ] "
              "(w = ‖e‖² = ‖B_dᵀδ‖²), d2 = E[hhᵀ], d3 = (W_u E[w xxᵀ] W_uᵀ) ⊙ E[w φφᵀ]/E[w], c = (W_u E[w xxᵀ] W_uᵀ) "
              "⊙ E[φφᵀ], c_u unweighted.")
            for r in dn:
                w(f"{r['layer']:>3} | " + " ".join(f"{m} {r['kl'][m]:8.1f}" for m in dm))
        w("")
    fr = sorted((r for f in glob.glob(os.path.join(d, "dfit_*.json")) for r in json.load(open(f))["rows"]),
                key=lambda r: r["layer"])
    if fr:
        fm = ["c", "dfit_c", "u_dfit_c", "c_m1_reuse", "dfit_c_m1_reuse", "u_dfit_c_m1_reuse", "c_kernel_xnys",
              "dfit_c_kernel_xnys", "u_dfit_c_kernel_xnys"]
        w("TABLE F (KL-optimal diagonal, up_B, held-out, 2 folds). dfit_<m> = D P D with D the KL-optimal diagonal for "
          "the fit-half truth (nlalib.spd.gaussian_kl_diag_rescale: symmetric balancing of P^-1 ⊙ T); u_ = + rank-256 "
          "correction. <m> alone = the truth-diagonal calibration (D variant) or raw, as before. Ratios to nys.")
        w(f"{'L':>3} | {'nys':>8} | " + " ".join(f"{m:>11}" for m in fm))
        for r in fr:
            k = r["kl_ho"]
            w(f"{r['layer']:>3} | {k['nys']:8.1f} | " + " ".join(f"{k.get(m, float('nan')) / k['nys']:11.2f}" for m in fm))
        tn = sum(r["kl_ho"]["nys"] for r in fr)
        w(f"{'sum':>3} | {tn:8.0f} | " + " ".join(f"{sum(r['kl_ho'].get(m, float('nan')) for r in fr) / tn:11.2f}" for m in fm))
        w("  worst layer: " + ", ".join(f"{m} {max(r['kl_ho'].get(m, float('nan')) / r['kl_ho']['nys'] for r in fr):.2f}" for m in fm))
        w("")
    ir = [r for f in glob.glob(os.path.join(d, "iss_*.json")) for r in json.load(open(f))["rows"]]
    if ir:
        w("TABLE I (Isserlis weak-dependence model, held-out fold 0). E[(a⊙b)(a⊙b)ᵀ] = A⊙B + r rᵀ + R⊙Rᵀ − 2 m mᵀ for "
          "jointly Gaussian (a, b): A = E[aaᵀ], B = E[bbᵀ], R = E[abᵀ] raw, r = diag R, m = E[a]⊙E[b]; up_B (a, b) = "
          "(W_dᵀδ, φ), down_A (u, φ). iss_full uses the full cross-covariance C = R − E[a]E[b]ᵀ, iss_diag only diag C, "
          "iss_lowrank its top-64 singular part; u_ = + rank-256 correction. gap = fraction of the c_u → d2 "
          "factorization gap closed (ladder). Stored: full A, B, R = 2048² + 2·8192²; diag: 2048² + 8192² + 3·8192.")
        for r in sorted(ir, key=lambda r: (r["side"], r["layer"])):
            k, ref = r["kl"], r["ref"]
            gp = r.get("gap_closed", {})
            w(f"{r['layer']:>3} {r['side']:>6} | nys {ref.get('nys') or float('nan'):7.1f} d2 {ref.get('d2') or float('nan'):7.1f} "
              f"c_u {ref.get('c_u') or float('nan'):7.1f} | " + " ".join(f"{m} {v:7.1f}" for m, v in k.items())
              + (" | gap " + " ".join(f"{m}={v:.2f}" for m, v in gp.items()) if gp else ""))
        ups = [r for r in ir if r["side"] == "up_B" and r["ref"].get("nys")]
        if ups:
            tn = sum(r["ref"]["nys"] for r in ups)
            ks = [m for m in ups[0]["kl"]]
            w("  up_B sum / nys: " + ", ".join(f"{m} {sum(r['kl'][m] for r in ups) / tn:.2f}" for m in ks))
            w("  up_B worst layer / nys: " + ", ".join(f"{m} {max(r['kl'][m] / r['ref']['nys'] for r in ups):.2f}" for m in ks))
        w("")
    glr = sorted((r for f in glob.glob(os.path.join(d, "gate_ladder_L*.json")) for r in json.load(open(f))["rows"]),
                 key=lambda r: r["layer"])
    if glr:
        w("TABLE GL (gate_B assumption ladder, held-out: per-token statistics from even draws of the gate rows, truth "
          "half = odd draws). Rungs as TABLE L with a = W_dᵀδ, ψ = u ⊙ SiLU'(g), w = ‖A_gate x‖². DEP = dependence: "
          "token = corr_t(‖x1‖², ‖x2‖²); chan = 10/50/90% over channels of corr_t(x1_i², x2_i²); up (a, φ), gate "
          "(a, ψ), down (u, φ).")
        gm_ = ["nys", "Tfit", "d1", "d2", "d3", "c", "c_u"]
        w(f"{'L':>3} | " + " ".join(f"{m:>8}" for m in gm_))
        for r in glr:
            w(f"{r['layer']:>3} | " + " ".join(f"{r['kl'][m]:8.1f}" for m in gm_))
        for r in glr:
            for nm, v in r["dep"].items():
                w(f"  DEP L{r['layer']} {nm:>4}: token {v['token']:6.3f}, chan {v['chan_q10']:6.3f} / {v['chan_med']:6.3f}"
                  f" / {v['chan_q90']:6.3f}")
        w("")
    gm_rows = {}
    for f in glob.glob(os.path.join(d, "groups*.json")):
        for r in json.load(open(f))["rows"]:
            gm_rows.setdefault(r["layer"], {"layer": r["layer"], "kl": {}})["kl"].update(r["kl"])
    grr = [gm_rows[k] for k in sorted(gm_rows)]
    dep_rows = [{"layer": r["layer"], "kl": {k: v for k, v in r["kl"].items() if "dep_" in k}} for r in grr]
    dep_rows = [r for r in dep_rows if r["kl"]]
    if grr:
        keys = set.intersection(*(set(r["kl"]) for r in grr)) - {k for r in dep_rows for k in r["kl"]}
        for r in grr:
            r["kl"] = {k: r["kl"][k] for k in sorted(keys)}
    if grr and lr:
        lad = {r["layer"]: r["kl"] for r in lr if r["side"] == "up_B"}
        gm2 = [k for k in grr[0]["kl"]]
        w("TABLE K (mixtures over token groups, up_B, held-out fold 0 as TABLE L). Groups from spherical k-means "
          "(C = 8) on a pilot draw (rows 330000+, disjoint): kind phi = gate pattern φ_t, kind a = a_t = W_dᵀδ_t in its "
          "top-32 PC coordinates; C = 4 merges the 8 centroids (coarser than a fresh 4-means). Model Σ_c π_c "
          "E_c[w aaᵀ] ⊙ E_c[φφᵀ]; u_ = + rank-256 correction. Ratios to nys; stored per side: C x (2048² + 8192²) "
          "for the dense per-group Φ_c (C = 8: 570M numbers), or C x (2048² + (m+1)·8192) if each Φ_c is compressed.")
        w(f"{'L':>3} | {'nys':>8} | " + " ".join(f"{m:>12}" for m in gm2) + f" | {'u_mix4(δ)':>9}")
        for r in grr:
            k, n_ = r["kl"], lad[r["layer"]]["nys"]
            w(f"{r['layer']:>3} | {n_:8.1f} | " + " ".join(f"{k[m] / n_:12.2f}" for m in gm2)
              + f" | {lad[r['layer']]['u_mix4'] / n_:9.2f}")
        tn = sum(lad[r["layer"]]["nys"] for r in grr)
        w(f"{'sum':>3} | {tn:8.0f} | " + " ".join(f"{sum(r['kl'][m] for r in grr) / tn:12.2f}" for m in gm2))
        w("  worst layer: " + ", ".join(f"{m} {max(r['kl'][m] / lad[r['layer']]['nys'] for r in grr):.2f}" for m in gm2))
        w("")
    if dep_rows and lr:
        lad = {r["layer"]: r["kl"] for r in lr if r["side"] == "up_B"}
        dm = ["dep_pg8_phi", "u_dep_pg8_phi", "dep_pg4_phi", "u_dep_pg4_phi", "u_dep_sh8_phi", "u_dep_sh4_phi",
              "u_dep_re8_phi", "u_dep_re4_phi"]
        w("TABLE KD (deployable gate-pattern mixtures, up_B, held-out fold 0). Groups = φ k-means (C = 8, or 4 merged); "
          "each Φ_c compressed to rank-1 + diag. pg = per-group S_δ: Σ_c (W_dᵀ S_c W_d) ⊙ Φ_c,1; sh = shared S_δ: "
          "(W_dᵀ S_δ W_d) ⊙ Σ_c π_c Φ_c,1 (a single Hadamard); re = S_δ := stored down_B Nystrom metric; u_ = + rank-256 "
          "correction. Ratios to nys. Extra stored numbers per side: pg C·(2048² + 2·8192) (C = 8: 33.7M; C = 4: 16.8M); "
          "sh 2048² + 2C·8192 (C = 8: 4.33M); re 2C·8192 (C = 8: 0.13M; C = 4: 66k); plus C centroids (C·8192) to "
          "assign tokens.")
        w(f"{'L':>3} | {'nys':>8} | " + " ".join(f"{m:>14}" for m in dm))
        for r in dep_rows:
            n_ = lad[r["layer"]]["nys"]
            w(f"{r['layer']:>3} | {n_:8.1f} | " + " ".join(f"{r['kl'].get(m, float('nan')) / n_:14.2f}" for m in dm))
        tn = sum(lad[r["layer"]]["nys"] for r in dep_rows)
        w(f"{'sum':>3} | {tn:8.0f} | " + " ".join(f"{sum(r['kl'].get(m, float('nan')) for r in dep_rows) / tn:14.2f}" for m in dm))
        w("  worst layer: " + ", ".join(f"{m} {max(r['kl'].get(m, float('nan')) / lad[r['layer']]['nys'] for r in dep_rows):.2f}"
                                       for m in dm))
        w("")
    fgs = sorted(glob.glob(os.path.join(d, "gate_L*.json")))
    if fgs:
        R = sorted((r for f in fgs for r in json.load(open(f))["rows"]), key=lambda r: r["layer"])
        cols = ["nys", "orc256", "diagT", "c", "c_m1", "c_m16", "c_m1_reuse", "c_kernel", "Tfit"]
        w("TABLE G (gate_B, step 1125, held-out). Truth from 264 B128 draws on rows 340000-373791 split by draw "
          "parity (M per half listed); fit on one parity, score on the other, mean of 2 folds. Ψ = E[(u ⊙ SiLU'(g))"
          "(·)ᵀ] (δg = ψ ⊙ W_dᵀδ exactly); c = K ⊙ Ψ with K = W_dᵀ S_δ,w W_d; c_m{m} = Ψ top-m + diag; c_m1_reuse "
          "= S_δ := stored down_B metric; c_kernel = K ⊙ Ψ_kernel (joint Gaussian (g, u), SiLU').")
        w(f"{'L':>3} {'M/half':>12} | " + " ".join(f"{c:>11}" for c in cols) + " | ratios to nys")
        for r in R:
            k = r["kl_ho"]
            w(f"{r['layer']:>3} {str(r['M_half']):>12} | " + " ".join(f"{k[c]:11.1f}" for c in cols) + " | "
              + " ".join(f"{c}={k[c] / k['nys']:.2f}" for c in cols[1:-1]))
            for kk in ("lin", "pol"):
                v = {m: sum(f["step"][m][kk] for f in r["folds"].values()) / 2 for m in cols[:-1]}
                w(f"{'':>3} {'step ' + kk:>12} | " + " ".join(f"{v[c]:11.4f}" for c in cols[:-1]))
        w("")
    return L_


def cmd_score_ladder(a):
    """Assumption ladder, held-out (fold 0): statistics from the --ladder gather on rows 320000-323071 (= depth blocks
    d0-d2), scored against T̃ of depth blocks d3-d5 (up_B) or the dside_kl_fit truth (down_A, rows 300000-306143).
    up_B (B side of up_proj, one-sided T_B = E[g_B g_Bᵀ]/r, g_B = Σ_t δu_t z_tᵀ, so T_B = Σ_{t,t'} (z_t·z_t') δu_t δu_t'ᵀ
    + cross-microbatch terms; the token-diagonal part weights token t by w_t = ‖z_t‖² = ‖A_up x_t‖²):
      Tfit  truth on the fit rows (cross-token terms included)            [rung 0]
      d1    E[w δu δuᵀ]                 drop cross-token terms
      d2    E[δu δuᵀ]                   w_t -> its mean
      d3    E[w a aᵀ] ⊙ E[w φφᵀ] / E[w] factor with weighted statistics, a = W_dᵀ δ
      c     E[w a aᵀ] ⊙ E[φφᵀ]          (the earlier model c)
      c_u   E[a aᵀ] ⊙ E[φφᵀ]            fully unweighted factorization
      mix2 / mix4  Σ_c π_c E_c[w a aᵀ] ⊙ E_c[φφᵀ], token groups = quantile bins of ‖δ_t‖² (thresholds from the first
            microbatch of each block)
      u_<m> base m + rank-256 KL-mass correction fit on Tfit in base-whitened coordinates
    Models choose D (truth-diagonal calibrated) or R (raw) on Tfit; KL against T̃_score."""
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    from structure_kl import logdet

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    LB = [torch.load(f, weights_only=False, mmap=True) for f in a.ladder.split(",")]
    DB = sorted((torch.load(f, weights_only=False, mmap=True) for f in a.gather.split(",")),
                key=lambda b: b["meta"]["data_start"])
    w0 = next(b for b in DB if b["extra"])["extra"]
    lstarts = {b["meta"]["data_start"] for b in LB}
    fit = [b for b in DB if b["meta"]["data_start"] in lstarts]
    sco = [b for b in DB if b["meta"]["data_start"] not in lstarts]
    assert len(fit) == len(LB) and sco, (lstarts, [b["meta"]["data_start"] for b in DB])
    delta = DB[0]["meta"]["delta"]
    ad = None
    if a.adapter:
        from peft.utils import load_peft_weights
        ad = load_peft_weights(a.adapter, device="cpu")
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        s1 = lambda k: sum(b["acc"][f"{L}|{k}"] for b in LB)
        g = lambda k: sum(b["acc"][f"{L}|{k}"].to(dev).double() for b in LB)
        n, sw = s1("n"), s1("sw")
        Wd = w0[f"{L}|W_down"].to(dev).double()
        Tf = damp(_depth_T(fit, L, dev)[0], delta)
        Ts = damp(_depth_T(sco, L, dev)[0], delta)
        ldf, lds = logdet(Tf), logdet(Ts)
        Kw, Ku = Wd.T @ (g("Sdw") / n) @ Wd, Wd.T @ (g("Sd") / n) @ Wd
        PP, PPw = g("PP") / n, g("PPw") / n
        P = {"d1": g("UUw") / n, "d2": g("UU") / n, "d3": Kw * PPw / (sw / n), "c": Kw * PP, "c_u": Ku * PP}
        nc = [s1(f"n{c_}") for c_ in range(4)]
        Kc = [Wd.T @ (g(f"Kw{c_}") / n) @ Wd for c_ in range(4)]
        Phc = [g(f"Phi{c_}") / max(nc[c_], 1) for c_ in range(4)]
        P["mix4"] = sum(Kc[c_] * Phc[c_] for c_ in range(4))
        P["mix2"] = sum((Kc[2 * j] + Kc[2 * j + 1]) * ((Phc[2 * j] * nc[2 * j] + Phc[2 * j + 1] * nc[2 * j + 1])
                                                       / (nc[2 * j] + nc[2 * j + 1])) for j in range(2))
        M = {"nys": used_dense(*(x.to(dev).double() for x in w0[f"{L}|used_up_proj_B"]))}
        how = {}
        for nm, X in P.items():
            X = 0.5 * (X + X.T)
            cand = {"D": corr_cal(X, Tf.diagonal()), "R": damp(X, delta)}
            kk = {}
            for hh, Mx in cand.items():
                try:
                    kk[hh] = kl_best_scale(Tf, Mx, ldf)
                except torch.linalg.LinAlgError:
                    kk[hh] = float("inf")
            how[nm] = min(kk, key=kk.get)
            M[nm] = cand[how[nm]]
        for nm in ("d3", "mix2", "mix4", "c"):
            _, lam, V, Lc = whiten_curve(Tf, M[nm], (256,))
            M[f"u_{nm}"] = base_plus_rank(lam, V, Lc, 256)
            del lam, V, Lc
        kl = {nm: kl_best_scale(Ts, Mx, lds) for nm, Mx in M.items()}
        kl["Tfit"] = kl_best_scale(Ts, Tf, lds)
        mom = lambda k: s1(k) / n
        corr = {}
        for nm in ("gm", "gs2", "wu"):
            cov = mom(f"x_dn2_{nm}") - mom("m_dn2") * mom(f"m_{nm}")
            corr[nm] = cov / math.sqrt(max(mom("m2_dn2") - mom("m_dn2") ** 2, 1e-300)
                                       * max(mom(f"m2_{nm}") - mom(f"m_{nm}") ** 2, 1e-300))
        row = dict(layer=L, side="up_B", kl=kl, how=how, corr_dn2=corr, group_frac=[c_ / n for c_ in nc])
        if ad is not None:
            pre = f"base_model.model.model.layers.{L}.mlp."
            for m in ("up", "down", "gate"):
                BA = ad[pre + f"{m}_proj.lora_B.weight"].double() @ ad[pre + f"{m}_proj.lora_A.weight"].double()
                row[f"delta_rel_{m}"] = (BA.norm() / (w0[f"{L}|W_{m}"].double() - BA).norm()).item()
        rows.append(row)
        print(json.dumps({"L": L, "kl": {k: round(v, 1) for k, v in kl.items()}, "how": how,
                          "corr": {k: round(v, 3) for k, v in corr.items()}, "sec": round(time.time() - t0, 1)}),
              flush=True)
        del Tf, Ts, M, P, Kc, Phc
        torch.cuda.empty_cache()
        if L in DEPTH_DOWN and a.acc:
            pays, meta = load_acc(a.acc)
            i = {(LL, mod): int(k) for k, (LL, mod) in meta["names"].items()}[(L, "down_proj")]
            Tt = damp(truth(pays, meta, i, "A", dev), meta["delta"])
            ldT = logdet(Tt)
            Wu = w0[f"{L}|W_up"].to(dev).double()
            swd = s1("swd")
            Sxwd = sum(b["acc"][f"{L}|Sxwd"].to(dev).double() for b in fit) / sum(b["acc"][f"{L}|swd"] for b in fit)
            Sx = sum(b["acc"][f"{L}|Sx"].to(dev).double() for b in fit) / sum(b["acc"][f"{L}|n"] for b in fit)
            Pd = {"d1": g("HHw") / swd, "d2": g("HH") / n, "d3": (Wu @ Sxwd @ Wu.T) * (g("PPwd") / swd),
                  "c": (Wu @ Sxwd @ Wu.T) * PP, "c_u": (Wu @ Sx @ Wu.T) * PP}
            D, U, K_ = (x.to(dev).double() for x in pays[0]["used"][f"{i}|A"])
            kd = {"nys": kl_best_scale(Tt, used_dense(D, U, K_), ldT)}
            for nm, X in Pd.items():         # raw only: no fit-half truth for down_A on these rows
                try:
                    kd[nm] = kl_best_scale(Tt, damp(0.5 * (X + X.T), meta["delta"]), ldT)
                except torch.linalg.LinAlgError:
                    kd[nm] = float("inf")
            rows.append(dict(layer=L, side="down_A", kl=kd))
            print(json.dumps({"L": L, "down_A": {k: round(v, 1) for k, v in kd.items()},
                              "sec": round(time.time() - t0, 1)}), flush=True)
            del Tt, Pd
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "sec": time.time() - t0}), flush=True)


def _dep_corr(dep):
    """Token-level corr(‖x1‖², ‖x2‖²) and the median / 10-90% channelwise corr(x1_i², x2_i²) from gathered sums."""
    n = dep["n"]
    m = {k: dep[k] / n for k in dep if k != "n"}
    tok = (m["t12"] - m["t1"] * m["t2"]) / math.sqrt(max(m["t11"] - m["t1"] ** 2, 1e-300)
                                                       * max(m["t22"] - m["t2"] ** 2, 1e-300))
    ch = (m["c12"] - m["c1"] * m["c2"]) / ((m["c11"] - m["c1"] ** 2).clamp_min(1e-300)
                                           * (m["c22"] - m["c2"] ** 2).clamp_min(1e-300)).sqrt()
    q = ch.quantile(torch.tensor([0.1, 0.5, 0.9], dtype=ch.dtype))
    return dict(token=tok, chan_q10=q[0].item(), chan_med=q[1].item(), chan_q90=q[2].item())


def cmd_score_gate_ladder(a):
    """gate_B assumption ladder (held-out: statistics from even draws, scored against the odd-draw truth half):
    Tfit = even-half truth; d1 = E[w δg δgᵀ] (w = ‖A_gate x‖²); d2 = E[δg δgᵀ]; d3 = E[w aaᵀ] ⊙ E[w ψψᵀ]/E[w];
    c = E[w aaᵀ] ⊙ E[ψψᵀ]; c_u = E[aaᵀ] ⊙ E[ψψᵀ]; a = W_dᵀδ, ψ = u ⊙ SiLU'(g). Plus dependence measures for
    up (a, φ), gate (a, ψ), down (u, φ)."""
    from head_tail import kl_best_scale
    from metric_vs_truth import used_dense
    from structure_kl import logdet

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    GB = [torch.load(f, weights_only=False, mmap=True) for f in a.gather.split(",")]
    LB = [torch.load(f, weights_only=False, mmap=True) for f in a.ladder.split(",")]
    m0, ex = GB[0]["meta"], GB[0]["extra"]
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        get = lambda h, k: sum(b["acc"][f"{L}|{h}|{k}"].to(dev).double() if torch.is_tensor(b["acc"][f"{L}|{h}|{k}"])
                               else b["acc"][f"{L}|{h}|{k}"] for b in GB)
        T = {h: damp(ustat_T(get(h, "H"), get(h, "S").T, get(h, "M"), m0["accum"], m0["lora_r"]), m0["delta"])
             for h in (0, 1)}
        Tf, Ts = T[0], T[1]
        ldf, lds = logdet(Tf), logdet(Ts)
        g = lambda k: sum(b["acc"][f"{L}|0|{k}"].to(dev).double() for b in LB)
        s1 = lambda k: sum(b["acc"][f"{L}|0|{k}"] for b in LB)
        n, sw = s1("n"), s1("sw")
        Wd = ex[f"{L}|W_down"].to(dev).double()
        Kw, Ku = Wd.T @ (g("Sdw") / n) @ Wd, Wd.T @ (g("Sd") / n) @ Wd
        Psi, Psiw = g("Psi") / n, g("Psiw") / n
        P = {"d1": g("UUw") / n, "d2": g("UU") / n, "d3": Kw * Psiw / (sw / n), "c": Kw * Psi, "c_u": Ku * Psi}
        M = {"nys": used_dense(*(x.to(dev).double() for x in ex[f"{L}|used_gate_proj_B"]))}
        how = {}
        for nm, X in P.items():
            X = 0.5 * (X + X.T)
            cand = {"D": corr_cal(X, Tf.diagonal()), "R": damp(X, m0["delta"])}
            kk = {}
            for hh, Mx in cand.items():
                try:
                    kk[hh] = kl_best_scale(Tf, Mx, ldf)
                except torch.linalg.LinAlgError:
                    kk[hh] = float("inf")
            how[nm] = min(kk, key=kk.get)
            M[nm] = cand[how[nm]]
        kl = {nm: kl_best_scale(Ts, Mx, lds) for nm, Mx in M.items()}
        kl["Tfit"] = kl_best_scale(Ts, Tf, lds)
        dep = {}
        for nm in ("up", "gate", "down"):
            tot = {}
            for b in LB:
                for k_, v_ in b["acc"][f"{L}|0|dep"][nm].items():
                    tot[k_] = tot.get(k_, 0) + (v_.double() if torch.is_tensor(v_) else v_)
            dep[nm] = _dep_corr(tot)
        rows.append(dict(layer=L, kl=kl, how=how, dep=dep, n_tok=n))
        print(json.dumps({"L": L, "kl": {k: round(v, 1) for k, v in kl.items()}, "how": how,
                          "dep": {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in dep.items()},
                          "sec": round(time.time() - t0, 1)}), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


def spherical_kmeans(X, C, iters=30, seed=0):
    """Cosine k-means on the rows of X (n x d): unit-normalize, k-means++-style init by farthest sampling, assign by
    max cosine, centroid = normalized mean. Returns (C x d) unit centroids and the assignment."""
    g = torch.Generator(device=X.device).manual_seed(seed)
    Z = X / X.norm(dim=1, keepdim=True).clamp_min(1e-30)
    cent = Z[torch.randint(0, Z.shape[0], (1,), generator=g, device=X.device)]
    while cent.shape[0] < C:
        dmin = (1 - Z @ cent.T).min(1).values.clamp_min(0)
        cent = torch.cat([cent, Z[torch.multinomial(dmin + 1e-12, 1, generator=g)]])
    for _ in range(iters):
        lab = (Z @ cent.T).argmax(1)
        new = torch.zeros_like(cent).index_add_(0, lab, Z)
        empty = new.norm(dim=1) < 1e-12
        new[empty] = cent[empty]
        cent = new / new.norm(dim=1, keepdim=True)
    return cent, (Z @ cent.T).argmax(1)


def merge_centroids(cent, counts, C):
    """Coarsen C' centroids to C groups by weighted spherical k-means on the centroids; returns the map C' -> C."""
    rep = torch.repeat_interleave(cent, counts.clamp_min(1).long().clamp_max(50), dim=0)
    c2, _ = spherical_kmeans(rep, C, seed=1)
    return (cent @ c2.T).argmax(1)


def cmd_kmeans_pilot(a):
    """Pilot draw (rows disjoint from the fit and score rows): per layer, a subsample of φ_t and of a_t = W_dᵀ δ_t;
    spherical k-means (C = 8) on φ, and on a projected to its top-32 principal directions; the C = 4 grouping merges
    the 8 centroids. Saves centroids (and the a-PC basis) for gather_depth --groups."""
    import torch.nn.functional as F

    from dside_kl_fit import draw_loader, load_frozen
    from metric_vs_truth import _NoStep
    from lora_playground.training_kernel import run_one_train_step

    dev = torch.device("cuda")
    layers = list(range(a.n_layers))
    fz = load_frozen(a.ckpt, layers, dev)
    ra, bare, model, opt = fz["ra"], fz["bare"], fz["model"], fz["opt"]
    del fz["ck"]
    mods = dict(bare.named_modules())
    wrap = lambda L, m: next(v for k, v in mods.items() if k.endswith(f"layers.{L}.mlp.{m}"))
    pair_of = {id(A): (A, B) for A, B in opt.pairs}
    Wd = {}
    for L in layers:
        dn = wrap(L, "down_proj")
        A_, B_ = pair_of[id(dn.lora_A["default"].weight)]
        Wd[L] = dn.base_layer.weight.detach().float() + float(dn.scaling["default"]) * (B_.detach().float() @ A_.detach().float())
    samp = {L: {"phi": [], "a": []} for L in layers}
    st, handles = {L: {} for L in layers}, []
    for L in layers:
        def fg(m, inp, out, L=L):
            st[L]["phi"] = F.silu(out.detach().reshape(-1, out.shape[-1]).float())[:: a.stride]

        def fd(m, inp, out, L=L):
            def bd(gr, L=L):
                d_ = gr.detach().reshape(-1, gr.shape[-1]).float()[:: a.stride]
                samp[L]["a"].append((d_ @ Wd[L]).cpu())
                samp[L]["phi"].append(st[L]["phi"].cpu())
            out.register_hook(bd)
        handles += [wrap(L, "gate_proj").register_forward_hook(fg), wrap(L, "down_proj").register_forward_hook(fd)]
    lora = [p for A_, B_ in opt.pairs for p in (A_, B_)]
    dl, _ = draw_loader(ra, 1, a.data_offset)
    it = iter(dl)
    model.train()
    run_one_train_step(model, _NoStep(lora), it, dl, grad_accum_steps=ra.grad_accum_steps, max_grad_norm=None,
                       device=dev)
    for hd in handles:
        hd.remove()
    out = {}
    for L in layers:
        phi = torch.cat(samp[L]["phi"]).to(dev)
        av = torch.cat(samp[L]["a"]).to(dev)
        cp, lp = spherical_kmeans(phi, 8)
        _, _, Vt = torch.linalg.svd(av - av.mean(0), full_matrices=False)
        B32 = Vt[:32].T
        ca, la = spherical_kmeans(av @ B32, 8)
        for kind, cent, lab in (("phi", cp, lp), ("a", ca, la)):
            cnt = torch.bincount(lab, minlength=8)
            out[f"{L}|{kind}|cent8"] = cent.cpu()
            out[f"{L}|{kind}|map4"] = merge_centroids(cent, cnt, 4).cpu()
            out[f"{L}|{kind}|frac8"] = (cnt.float() / cnt.sum()).cpu()
        out[f"{L}|a|basis"] = B32.cpu()
        print(json.dumps({"L": L, "n_tok": phi.shape[0], "frac_phi": [round(v, 3) for v in out[f"{L}|phi|frac8"].tolist()],
                          "frac_a": [round(v, 3) for v in out[f"{L}|a|frac8"].tolist()]}), flush=True)
    torch.save(dict(meta=dict(data_offset=a.data_offset, stride=a.stride, ckpt=a.ckpt), cent=out), a.out)


def cmd_score_groups(a):
    """Held-out mixtures of Hadamards over token groups (fold 0 as score_ladder): groups from kmeans_pilot centroids
    of φ_t (kind phi) or of a_t = W_dᵀδ_t in its top-32 PC coordinates (kind a); C = 8, and C = 4 by merging the 8
    centroids (map4). Model Σ_c π_c E_c[w aaᵀ] ⊙ E_c[φφᵀ]; u_ = + rank-256 KL-mass correction on Tfit."""
    from head_tail import kl_best_scale
    from structure_kl import logdet

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    DB = sorted((torch.load(f, weights_only=False, mmap=True) for f in a.gather.split(",")),
                key=lambda b: b["meta"]["data_start"])
    w0 = next(b for b in DB if b["extra"])["extra"]
    cz = torch.load(a.pilot, weights_only=False)["cent"]
    kinds = {}
    for spec in a.groups.split(";"):
        kind, files = spec.split("=")
        kinds[kind] = [torch.load(f, weights_only=False, mmap=True) for f in files.split(",")]
    gstarts = {b["meta"]["data_start"] for b in next(iter(kinds.values()))}
    fit = [b for b in DB if b["meta"]["data_start"] in gstarts]
    sco = [b for b in DB if b["meta"]["data_start"] not in gstarts]
    delta = DB[0]["meta"]["delta"]
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        Wd = w0[f"{L}|W_down"].to(dev).double()
        Tf = damp(_depth_T(fit, L, dev)[0], delta)
        Ts = damp(_depth_T(sco, L, dev)[0], delta)
        ldf, lds = logdet(Tf), logdet(Ts)
        kl, how, frac = {}, {}, {}
        for kind, GBk in kinds.items():
            n = sum(b["acc"][f"{L}|n"] for b in GBk)
            nc = [sum(b["acc"][f"{L}|n{c_}"] for b in GBk) for c_ in range(8)]
            Kc = [Wd.T @ (sum(b["acc"][f"{L}|Kw{c_}"].to(dev).double() for b in GBk) / n) @ Wd for c_ in range(8)]
            Pc = [sum(b["acc"][f"{L}|Phi{c_}"].to(dev).double() for b in GBk) for c_ in range(8)]
            mp = cz[f"{L}|{kind}|map4"].tolist()
            if a.deploy:
                # deployable: each Φ_c compressed to rank-1 + diag; S_δ per group, shared, or the stored down_B metric
                from metric_vs_truth import used_dense
                mp = cz[f"{L}|{kind}|map4"].tolist()
                Ksh = sum(Kc)                                         # Σ_c Σ_{t∈c} w aaᵀ / n = shared K
                Kre = Wd.T @ used_dense(*(x.to(dev).double() for x in w0[f"{L}|used_down_proj_B"])) @ Wd
                P = {}
                for C_, grp in ((8, [[c_] for c_ in range(8)]),
                                (4, [[c_ for c_ in range(8) if mp[c_] == q] for q in range(4)])):
                    grp = [g_ for g_ in grp if g_ and sum(nc[c_] for c_ in g_) > 0]
                    Phm = [phi_compressed(sum(Pc[c_] for c_ in g_) / sum(nc[c_] for c_ in g_), 1) for g_ in grp]
                    pis = [sum(nc[c_] for c_ in g_) / n for g_ in grp]
                    Phbar = sum(p_ * F_ for p_, F_ in zip(pis, Phm))
                    P[f"dep_pg{C_}_{kind}"] = sum(sum(Kc[c_] for c_ in g_) * F_ for g_, F_ in zip(grp, Phm))
                    P[f"dep_sh{C_}_{kind}"] = Ksh * Phbar
                    P[f"dep_re{C_}_{kind}"] = Kre * Phbar
                    del Phm, Phbar
            else:
                P = {f"mix8_{kind}": sum(Kc[c_] * Pc[c_] / max(nc[c_], 1) for c_ in range(8))}
            m4 = 0
            for gq in range(4):
                mem = [c_ for c_ in range(8) if mp[c_] == gq]
                if mem:
                    nn = sum(nc[c_] for c_ in mem)
                    m4 = m4 + sum(Kc[c_] for c_ in mem) * (sum(Pc[c_] for c_ in mem) / max(nn, 1))
            if not a.deploy:
                P[f"mix4_{kind}"] = m4
            frac[kind] = [c_ / n for c_ in nc]
            del Kc, Pc
            for nm, X in P.items():
                X = 0.5 * (X + X.T)
                cand = {"D": corr_cal(X, Tf.diagonal()), "R": damp(X, delta)}
                kk = {}
                for hh, Mx in cand.items():
                    try:
                        kk[hh] = kl_best_scale(Tf, Mx, ldf)
                    except torch.linalg.LinAlgError:
                        kk[hh] = float("inf")
                how[nm] = min(kk, key=kk.get)
                Mb = cand[how[nm]]
                kl[nm] = kl_best_scale(Ts, Mb, lds)
                _, lam, V, Lc = whiten_curve(Tf, Mb, (256,))
                kl[f"u_{nm}"] = kl_best_scale(Ts, base_plus_rank(lam, V, Lc, 256), lds)
                del lam, V, Lc, cand, Mb
            del P
            torch.cuda.empty_cache()
        rows.append(dict(layer=L, kl=kl, how=how, frac=frac))
        print(json.dumps({"L": L, "kl": {k: round(v, 1) for k, v in kl.items()}, "sec": round(time.time() - t0, 1)}),
              flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


def isserlis_hadamard(A, B, R, ma, mb, mode="full", k=64):
    """E[(a ⊙ b)(a ⊙ b)ᵀ] for (a, b) jointly Gaussian, from raw second moments A = E[aaᵀ], B = E[bbᵀ], R = E[abᵀ] and
    means ma, mb (Isserlis with means): A ⊙ B + r rᵀ + R ⊙ Rᵀ - 2 m mᵀ, r = diag R, m = ma ⊙ mb. mode 'diag' keeps
    only the diagonal of the cross-covariance C = R - ma mbᵀ, 'lowrank' its top-k singular part."""
    if mode != "full":
        C = R - ma[:, None] * mb[None, :]
        if mode == "diag":
            C = torch.diag(C.diagonal())
        else:
            U, sv, Vt = torch.linalg.svd(C, full_matrices=False)
            C = (U[:, :k] * sv[:k]) @ Vt[:k]
        R = ma[:, None] * mb[None, :] + C
    r, m = R.diagonal(), ma * mb
    return A * B + r[:, None] * r[None, :] + R * R.T - 2 * m[:, None] * m[None, :]


def cmd_score_iss(a):
    """Held-out Isserlis models (fold 0 rows as score_ladder): up_B with (a, b) = (W_dᵀδ, φ), A = W_dᵀ E[δδᵀ] W_d and
    B = E[φφᵀ] from the ladder gather, R = E[a φᵀ] and means from the --isserlis gather; target rung d2 = E[δu δuᵀ].
    down_A (DEPTH_DOWN) with (a, b) = (u, φ), A = W_u E[xxᵀ] W_uᵀ (depth gather, same rows), raw-scored against the
    dside truth. Reports KL and the fraction of the c_u -> d2 gap closed (from the ladder json)."""
    from head_tail import kl_best_scale
    from structure_kl import logdet

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    LB = [torch.load(f, weights_only=False, mmap=True) for f in a.ladder.split(",")]
    IB = [torch.load(f, weights_only=False, mmap=True) for f in a.iss.split(",")]
    DB = sorted((torch.load(f, weights_only=False, mmap=True) for f in a.gather.split(",")),
                key=lambda b: b["meta"]["data_start"])
    w0 = next(b for b in DB if b["extra"])["extra"]
    lstarts = {b["meta"]["data_start"] for b in LB}
    assert lstarts == {b["meta"]["data_start"] for b in IB}
    fit = [b for b in DB if b["meta"]["data_start"] in lstarts]
    sco = [b for b in DB if b["meta"]["data_start"] not in lstarts]
    delta = DB[0]["meta"]["delta"]
    lad = {}
    for f in glob.glob(os.path.join(a.ladder_dir, "ladder_*.json")):
        for r in json.load(open(f))["rows"]:
            lad[(r["layer"], r["side"])] = r["kl"]
    rows = []
    for L in [int(x) for x in a.layers.split(",")]:
        gl = lambda k: sum(b["acc"][f"{L}|{k}"].to(dev).double() for b in LB)
        gi = lambda k: sum(b["acc"][f"{L}|{k}"].to(dev).double() for b in IB)
        n = sum(b["acc"][f"{L}|n"] for b in LB)
        ni = sum(b["acc"][f"{L}|n"] for b in IB)
        Wd = w0[f"{L}|W_down"].to(dev).double()
        A = Wd.T @ (gl("Sd") / n) @ Wd
        B = gl("PP") / n
        R, ma, mb = gi("R") / ni, gi("ma") / ni, gi("mphi") / ni
        Tf = damp(_depth_T(fit, L, dev)[0], delta)
        Ts = damp(_depth_T(sco, L, dev)[0], delta)
        ldf, lds = logdet(Tf), logdet(Ts)
        P = {f"iss_{md}": isserlis_hadamard(A, B, R, ma, mb, md) for md in ("full", "diag", "lowrank")}
        kl, how = {}, {}
        for nm, X in P.items():
            X = 0.5 * (X + X.T)
            cand = {"D": corr_cal(X, Tf.diagonal()), "R": damp(X, delta)}
            kk = {}
            for hh, Mx in cand.items():
                try:
                    kk[hh] = kl_best_scale(Tf, Mx, ldf)
                except torch.linalg.LinAlgError:
                    kk[hh] = float("inf")
            how[nm] = min(kk, key=kk.get)
            if not math.isfinite(kk[how[nm]]):
                kl[nm] = float("inf"); continue
            Mb = cand[how[nm]]
            kl[nm] = kl_best_scale(Ts, Mb, lds)
            _, lam, V, Lc = whiten_curve(Tf, Mb, (256,))
            kl[f"u_{nm}"] = kl_best_scale(Ts, base_plus_rank(lam, V, Lc, 256), lds)
            del lam, V, Lc
        ref = lad.get((L, "up_B"), {})
        gap = {nm: (ref["c_u"] - v) / (ref["c_u"] - ref["d2"]) for nm, v in kl.items()
               if ref and nm.startswith("iss") and math.isfinite(v)}
        cross = (R - ma[:, None] * mb[None, :])
        rows.append(dict(layer=L, side="up_B", kl=kl, how=how, gap_closed=gap,
                         ref={k: ref.get(k) for k in ("nys", "d2", "c_u", "Tfit")},
                         crosscov_rel=(cross.norm() / R.norm()).item()))
        print(json.dumps({"L": L, "kl": {k: round(v, 1) for k, v in kl.items()}, "gap": {k: round(v, 3) for k, v in gap.items()},
                          "sec": round(time.time() - t0, 1)}), flush=True)
        del P, Tf, Ts, A, B, R
        torch.cuda.empty_cache()
        if L in DEPTH_DOWN and a.acc:
            pays, meta = load_acc(a.acc)
            i = {(LL, mod): int(k) for k, (LL, mod) in meta["names"].items()}[(L, "down_proj")]
            Tt = damp(truth(pays, meta, i, "A", dev), meta["delta"])
            ldT = logdet(Tt)
            Wu = w0[f"{L}|W_up"].to(dev).double()
            Sx = sum(b["acc"][f"{L}|Sx"].to(dev).double() for b in fit) / sum(b["acc"][f"{L}|n"] for b in fit)
            Au, Ru, mu = Wu @ Sx @ Wu.T, gi("Ru") / ni, gi("mu") / ni
            Bp = gl("PP") / n
            kd = {}
            for md in ("full", "diag", "lowrank"):
                X = isserlis_hadamard(Au, Bp, Ru, mu, gi("mphi") / ni, md)
                try:
                    kd[f"iss_{md}"] = kl_best_scale(Tt, damp(0.5 * (X + X.T), meta["delta"]), ldT)
                except torch.linalg.LinAlgError:
                    kd[f"iss_{md}"] = float("inf")
            refd = lad.get((L, "down_A"), {})
            rows.append(dict(layer=L, side="down_A", kl=kd, ref={k: refd.get(k) for k in ("nys", "d2", "c_u")}))
            print(json.dumps({"L": L, "down_A": {k: round(v, 1) for k, v in kd.items()}}), flush=True)
            del Tt
            torch.cuda.empty_cache()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), rows=rows), open(a.out, "w"), indent=1)


def cmd_rank(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pays, meta = load_acc(a.acc)
    ref = {(r["pair"], r["side"]): r for r in json.load(open(a.kl_json))["rows"]} if a.kl_json else {}
    rows = []
    t0 = time.time()
    for i, (L, mod) in sorted(meta["names"].items(), key=lambda x: int(x[0])):
        i = int(i)
        for s in "AB":
            Tt = damp(truth(pays, meta, i, s, dev), meta["delta"])
            q = Tt.diagonal().rsqrt()
            lam = torch.linalg.eigvalsh(q[:, None] * Tt * q[None, :])
            d = Tt.shape[0]
            ks = [k for k in RANKS if k < d] + [d]
            curve = whitened_lowrank_kl_curve(lam, ks)
            row = dict(pair=i, layer=L, module=mod, side=s, d=d, kl_rank={k: curve[k] for k in ks})
            row["spec"] = spectrum_stats(lam)
            r0 = ref.get((i, s))
            if r0 is not None:
                row["kl_nys"] = r0["kl_nys"]
                # reproduction check of dside_kl_fit's columns: k = 0 is the scaled diagonal, k = 256 the orc256 oracle
                row["check_diag_rel"] = abs(curve[0] - r0["kl_diagT"]) / r0["kl_diagT"]
                if 256 in curve:
                    row["check_orc256_rel"] = abs(curve[256] - r0["kl_orc256"]) / max(r0["kl_orc256"], 1e-9)
            rows.append(row)
            print(json.dumps(dict(pair=i, L=L, mod=SHORT[mod], s=s, d=d, nys=row.get("kl_nys"),
                                  **{f"k{k}": round(v, 2) for k, v in curve.items()},
                                  chk=[round(row.get("check_diag_rel", -1), 8), round(row.get("check_orc256_rel", -1), 8)],
                                  sec=round(time.time() - t0, 1))), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), meta={k: v for k, v in meta.items() if k not in ("gnorms", "names")}, rows=rows),
              open(a.out, "w"), indent=1)
    bad = [r for r in rows if r.get("check_diag_rel", 0) > 1e-4 or r.get("check_orc256_rel", 0) > 1e-4]
    print(json.dumps({"event": "done", "rows": len(rows), "repro_fail": len(bad), "sec": time.time() - t0}))


def rank_table(path):
    """Per-layer leftover KL at the rank-k oracles and Nystrom; share on the 8192-wide sides."""
    R = json.load(open(path))["rows"]
    L = []
    w = L.append
    w("TABLE R1. Leftover KL(T̃‖M) (nats) of the diag + rank-k oracle per side (KL-mass eigen-corrections of "
      "D^-1/2 T̃ D^-1/2 set exactly), k = 0 is diag T̃; nys = the checkpoint's Nystrom metric (k = 256).")
    ks = [k for k in RANKS]
    w(f"{'L':>3} {'mod':>5} {'s':>2} {'d':>5} | {'nys':>7} | " + " ".join(f"{'k'+str(k):>7}" for k in ks)
      + f" | {'k50':>5} {'k90':>5} {'erank':>7}")
    for x in R:
        kr = {int(k): v for k, v in x["kl_rank"].items()}
        w(f"{x['layer']:>3} {SHORT[x['module']]:>5} {x['side']:>2} {x['d']:>5} | {x.get('kl_nys', float('nan')):7.1f} | "
          + " ".join(f"{kr.get(k, 0.0):7.1f}" for k in ks)
          + f" | {x['spec']['k50']:>5} {x['spec']['k90']:>5} {x['spec']['erank']:7.1f}")
    w("")
    w("TABLE R2. Per-layer totals over the 14 sides (nats) and the share held by the three 8192-wide sides "
      "(gate_B, up_B, down_A).")
    cols = ["nys", 0, 256, 512, 1024, 2048]
    w(f"{'L':>3} | " + " ".join(f"{('k'+str(c)) if c != 'nys' else 'nys':>8}" for c in cols) + " | "
      + " ".join(f"{('w'+str(c)) if c != 'nys' else 'w_nys':>7}" for c in cols))
    for Lyr in sorted({x["layer"] for x in R}):
        xs = [x for x in R if x["layer"] == Lyr]
        val = lambda x, c: x["kl_nys"] if c == "nys" else {int(k): v for k, v in x["kl_rank"].items()}.get(c, 0.0)
        tot = {c: sum(val(x, c) for x in xs) for c in cols}
        wide = {c: sum(val(x, c) for x in xs if x["d"] == 8192) for c in cols}
        w(f"{Lyr:>3} | " + " ".join(f"{tot[c]:8.0f}" for c in cols) + " | "
          + " ".join(f"{wide[c] / tot[c]:7.2f}" for c in cols))
    return L


COST = {"diag": "d", "nys": "d + 256d", "orc256": "d + 256d", "orc512": "d + 512d", "orc1024": "d + 1024d",
        "a": "2048² + d", "b": "2048² + 2d", "c": "2048² + d² (E[φφᵀ]) + d", "d": "d² (per-token)",
        "e": "c + 256d"}


def summarize(d):
    import glob
    parts = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "score_*.json")))]
    sc = dict(gather_meta=parts[0]["gather_meta"])
    rk = {(r["layer"], r["module"], r["side"]): r for r in json.load(open(os.path.join(d, "rank_curve.json")))["rows"]}
    merged = {}
    for p in parts:
        for r in p["rows"]:
            m = merged.setdefault((r["layer"], r["module"]), {})
            fo = {k: list(v) for k, v in m.get("kl_ho_folds", {}).items()}
            for k, v in r.get("kl_ho_folds", {}).items():
                fo.setdefault(k, []).extend(v)
            m.update(r)
            if fo:
                m["kl_ho_folds"] = fo
                m["kl_ho"] = {k: sum(v) / len(v) for k, v in fo.items()}
    R = sorted(merged.values(), key=lambda r: (r["layer"], r["module"] != "up_proj"))
    L = []
    w = L.append
    w("DEFINITIONS (scripts/diag/mlp_wide_structure.py; truth and scoring exactly as scripts/diag/dside_kl_fit.py).")
    w("  T = the one-sided d-side truth at ckpt 1125 of mfro_lowrank_wsd50_onesided_k256 task_1 (B128, lr 0.20): "
      "up_B: T_B = E[g_B g_Bᵀ]/r (8192², output side), down_A: T_A = E[g_Aᵀ g_A]/r (8192², input side), g = B128 "
      "factor gradient, from 1536 microbatches (results/dside_kl_fit). T̃ = T/λ_max + 1e-4 I. KL = KL(T̃‖M) at M's best "
      "scale, nats. Noise: split/4 = (split-half symmetric KL)/4 ≈ the full estimate's own KL from the population.")
    w("  Per token t (s = α/r = 1, dropout 0): x = MLP input (2048), φ = SiLU(gate_proj(x)) (8192), u = up_proj(x), "
      "h = φ ⊙ u (down input), δ = ∂L/∂(down output) (2048), W_d = W_down + B_d A_d, W_u = W_up + B_u A_u (LoRA "
      "delta included; ‖BA‖/‖W‖ listed). Exact algebra: δu = ∂L/∂u = φ ⊙ (W_dᵀδ) (checked per token on GPU), "
      "g_B,up = Σ_t δu_t z_tᵀ with z_t = A_u x_t; g_A,down = Σ_t e_t h_tᵀ with e_t = B_dᵀ δ_t. Per-token weights: "
      "up_B w_t = ‖z_t‖², down_A w_t = ‖e_t‖² (what the cross-token-free part of T weights by).")
    w("  Statistics on the SAME 6144 rows (3 blocks x 2048 rows; Sx matches dside_kl_fit's to the listed rel. err.): "
      "S_w = E[w v vᵀ] (v = δ for up_B, x for down_A, 2048²), S = E[v vᵀ], Φ = E[φφᵀ] (8192²), Φ_w = E[w φφᵀ].")
    w("  Structured models, K = W_dᵀ S_w W_d (up_B) or W_u S_w W_uᵀ (down_A), rank ≤ 2048:")
    w("    (a) K + diagonal completion;  (b) D_Φ^½ K D_Φ^½ + diagonal completion (D_Φ = diag Φ);  (c) K ⊙ Φ "
      "(independence of the gate from the rest);  c_alt = (W S Wᵀ-form, unweighted) ⊙ Φ_w;  c_base = (c) with the base "
      "W (no LoRA delta);  (d) token-exact E[w δu δuᵀ] (up_B) / E[w h hᵀ] (down_A): (c) without the independence "
      "assumption, i.e. T with the cross-token terms dropped;  (e) (c) + rank-256 KL-mass correction (oracle, "
      "fit in (c)-whitened coordinates); d+256 likewise on (d).")
    w("  Each model is scored three ways and the best kept (letter in 'how'): raw = damp(P) as is; D = diag(T̃)^½ "
      "corr(P) diag(T̃)^½ (P supplies correlations only, diagonal from the truth); L = c·P + diag completion "
      "max(diag T̃ − c·diag P, 0.01 diag T̃), c on a grid. orc_k = diag T̃ + top-k KL-mass eigen-corrections "
      "(dside_kl_fit). nys = the checkpoint's applied Nystrom metric (k = 256).")
    w("  Step error: 1 − cos between the step with M^-½ and with T̃^-½ on the B128 mean gradient Ḡ (lin) and on the "
      "polar recipe direction (pol), as scripts/diag/dside_step_err.py.")
    w("  VERDICT RULE (stated before the numbers): a structured model is 'promising' if KL ≤ KL(nys)/2 at the same "
      "or lower estimation cost (numbers stored per side: nys d + 256d ≈ 2.1M; (a)/(b) 2048² + d ≈ 4.2M; (c) also "
      "needs Φ, d² = 67M unless Φ itself compresses).")
    w("")
    short = {"up_proj": "up", "down_proj": "down"}
    cols = ["diagT", "nys", "orc256", "orc1024", "a", "b", "b_lr", "b_reuse_nys", "b_reuse_T", "c_m1", "c_m4",
            "c_m16", "c_m64", "c_m1_reuse", "c_m16_reuse", "c_m64_reuse", "c_Slr64", "c_Slr256", "c", "c_alt",
            "c_base", "d", "e"]
    w("TABLE 1 (HEADLINE, held-out). KL(T̃_score‖M), nats, mean of the two folds: M's statistics AND its diagonal "
      "(and orc_k, diagT) from the fit rows, T̃_score from disjoint rows (fold 1: gather rows 300000-302047 + truth "
      "block 300000-303071 fit, truth block 303072-306143 scored; fold 2 the reverse with gather rows 304096-306143). "
      "nys = the checkpoint metric (out of sample on both). Tfit = KL(T̃_score‖T̃_fit), the fit-half truth itself as a "
      "metric: the held-out noise floor of this score.")
    w(f"{'L':>3} {'side':>7} | " + " ".join(f"{c:>8}" for c in cols + ["Tfit"]))
    for x in R:
        v = dict(x["kl_ho"])
        w(f"{x['layer']:>3} {short[x['module']] + '_' + x['side']:>7} | "
          + " ".join(f"{v.get(c, float('nan')):8.1f}" for c in cols) + f" {v['self_fit_half']:8.1f}")
    w("  ratio to nys (held-out):")
    for x in R:
        v = x["kl_ho"]
        w(f"{x['layer']:>3} {short[x['module']] + '_' + x['side']:>7} | "
          + " ".join(f"{v.get(c, float('nan')) / v['nys']:8.2f}" for c in cols))
    w("")
    w("TABLE 1i (secondary, in-sample). Same models fitted on all 6144 rows and scored against the full-M T̃ (the "
      "dside_kl_fit truth; nys and diagT reproduce its columns). orc512/orc2048 from rank_curve.json. how = variant "
      "kept per model (D = truth-diagonal calibrated correlation, L<c> = c·P + diag completion, R = damped raw).")
    ci = ["diagT", "nys", "orc256", "orc512", "orc1024", "orc2048"] + cols[4:] + ["split/4"]
    w(f"{'L':>3} {'side':>7} | " + " ".join(f"{c:>8}" for c in ci))
    for x in R:
        rr = {int(k): v for k, v in rk[(x["layer"], x["module"], x["side"])]["kl_rank"].items()}
        v = dict(x["kl_in"], orc512=rr[512], orc2048=rr[2048], **{"split/4": x["split_kl"] / 4})
        w(f"{x['layer']:>3} {short[x['module']] + '_' + x['side']:>7} | "
          + " ".join(f"{v.get(c, float('nan')):8.1f}" for c in ci))
    for x in R:
        w(f"  how L{x['layer']} {short[x['module']]}_{x['side']}: " + ", ".join(f"{k}={h}" for k, h in x["how"].items()))
    w("")
    w("TABLE 1b. Stored numbers per 8192-wide side beyond the recipe's existing state (memory budget). Recipe now: "
      "nys d + 256d = 2.11M per side; the pair's AdamW-size state 2·r(d_in + d_out) = 5.2M. b: S (2048² = 4.19M) + "
      "D_Φ + completion (2d = 16k); b_lr: S as diag + rank 256 (0.53M) + 2d; b_reuse_nys: 2d (S = the Nystrom metric "
      "already stored for up_A (down_A) / down_B (up_B)); b_reuse_T: 2d with that side's exact truth; c: 4.19M + "
      "E[φφᵀ] (d² = 67M); d: d² (67M); a: 4.19M + d. c_m{m} = K ⊙ Φ_m, Φ_m = top-m eigenpairs of Φ + its "
      "diagonal: S (4.19M) + (m+1)d; c_m{m}_reuse: K from the stored Nystrom metric of down_B / up_A, (m+1)d + d only "
      "(m = 1: 16k, m = 16: 0.14M, m = 64: 0.54M).")
    w("")
    w("TABLE 5 (PRACTICAL, up_B; held-out KL from TABLE 1). Stored numbers per 8192-wide side beyond what the "
      "recipe keeps (W_gate, W_down are model weights; every D-calibrated model also keeps diag T, d = 8192, as "
      "Nystrom keeps D); n = 2048. Apply = cost of M^-½ per step: closed form for Nystrom; 'dense' = form the 8192² "
      "matrix and eigendecompose per refresh (~5.5e11 flop), then 67M flop per vector; 'm K' = a factored matvec of "
      "m K-products (one K-product: W, S, Wᵀ ≈ 71M flop), inverse square root by an iterative method (tens of "
      "matvecs). S_δ, S_x = 2048² second moments; Φ_m = top-m eigenpairs of E[φφᵀ] + diag.")
    prac = [("nys", "S_δ-free: D + U(256) + K", "d + 256d = 2.11M", "closed form, O(256 d)"),
            ("c", "S_δ, full E[φφᵀ]", "n² + d² = 71.3M", "dense"),
            ("c_Slr256", "S_δ diag+r256, full E[φφᵀ]", "0.53M + 67.1M", "dense"),
            ("c_m1", "S_δ, Φ_1", "n² + 2d = 4.21M", "1 K + diag"),
            ("c_m16", "S_δ, Φ_16", "n² + 17d = 4.33M", "16 K + diag"),
            ("c_m1_reuse", "stored down_B nys, Φ_1", "2d = 16k", "1 K + diag"),
            ("c_m16_reuse", "stored down_B nys, Φ_16", "17d = 0.14M", "16 K + diag"),
            ("c_Slr256_m16", "S_δ diag+r256, Φ_16", "0.53M + 17d = 0.67M", "16 K + diag"),
            ("c_kernel", "S_δ, kernel(S_x, μ_x)", "2n² + n = 8.39M", "dense"),
            ("c_kernel_xlr", "S_δ, kernel(S_x diag+r256)", "n² + 0.53M + n = 4.72M", "dense"),
            ("c_kernel_xnys", "S_δ, kernel(stored up_A nys)", "n² + n + 1 = 4.20M", "dense"),
            ("c_Slr256_kxlr", "S_δ diag+r256, kernel(S_x diag+r256)", "1.05M + n = 1.06M", "dense"),
            ("c_reuse_kxnys", "stored down_B nys, kernel(stored up_A nys)", "n + 2 = 2050", "dense"),
            ("b_reuse_nys", "stored down_B nys, D_Φ", "2d = 16k", "1 K + diag")]
    ub = [x for x in R if x["module"] == "up_proj"]
    w(f"{'model':>14} | " + " ".join(f"{'L' + str(x['layer']) + ' KL':>9} {'/nys':>5}" for x in ub)
      + f" | {'stored (extra)':>24} | {'apply':>22} | built from")
    for n, what, cost, app in prac:
        vals = " ".join(f"{x['kl_ho'].get(n, float('nan')):9.1f} {x['kl_ho'].get(n, float('nan')) / x['kl_ho']['nys']:5.2f}"
                        for x in ub)
        w(f"{n:>14} | {vals} | {cost:>24} | {app:>22} | {what}")
    w("")
    w("TABLE 2. Rank curves on top of the structured bases (KL, nats): base + rank-k oracle corrections, k = 0/256/"
      "512/1024; diag row = the plain orc_k for comparison.")
    w(f"{'L':>3} {'side':>7} {'base':>5} | " + " ".join(f"{'k'+str(k):>8}" for k in KS))
    for x in R:
        rr = {int(k): v for k, v in rk[(x["layer"], x["module"], x["side"])]["kl_rank"].items()}
        nm = short[x["module"]] + "_" + x["side"]
        w(f"{x['layer']:>3} {nm:>7} {'diag':>5} | " + " ".join(f"{rr[k]:8.1f}" for k in KS))
        for n in ("a", "c", "d"):
            cv = {int(k): v for k, v in x["curve"][n].items()}
            w(f"{x['layer']:>3} {nm:>7} {n:>5} | " + " ".join(f"{cv[k]:8.1f}" for k in KS))
    w("")
    w("TABLE 3. Spectrum of R = D^-½ T̃ D^-½ (D = diag T̃; from rank_curve.json) and of T̃ whitened by the (c) / (d) "
      "bases. erank = exp entropy; k50/k90 = directions holding 50/90% of the KL mass f = l − 1 − log l; slope = "
      "log-log slope of the sorted eigenvalues over ranks 16-256 / 256-2048; max/gm = λ_max over the geometric mean.")
    w(f"{'L':>3} {'side':>7} {'whiten':>6} | {'erank':>7} {'k50':>5} {'k90':>5} {'slope16-256':>11} {'slope256-2k':>11} "
      f"{'max/gm':>8}")
    for x in R:
        nm = short[x["module"]] + "_" + x["side"]
        sp = rk[(x["layer"], x["module"], x["side"])]["spec"]
        for tag, q in (("diag", sp), ("c", x["resid_spec"]["c"]), ("d", x["resid_spec"]["d"])):
            w(f"{x['layer']:>3} {nm:>7} {tag:>6} | {q['erank']:7.1f} {q['k50']:>5} {q['k90']:>5} "
              f"{q.get('slope_16_256', float('nan')):11.3f} {q.get('slope_256_2048', float('nan')):11.3f} "
              f"{q['lam_max_over_gm']:8.1f}")
    w("")
    w("TABLE 4. Step error 1 − cos vs the truth step (lin = linear M^-½ on Ḡ; pol = polar recipe direction).")
    ms = ["nys", "diagT", "orc256", "orc1024", "a", "b", "b_lr", "b_reuse_nys", "c", "d", "e"]
    w(f"{'L':>3} {'side':>7} {'':>4} | " + " ".join(f"{m:>11}" for m in ms))
    for x in R:
        nm = short[x["module"]] + "_" + x["side"]
        for key, tag in (("1mcos", "lin"), ("1mcos_polar", "pol")):
            w(f"{x['layer']:>3} {nm:>7} {tag:>4} | " + " ".join(f"{x['step'][m][key]:11.4f}" for m in ms))
    w("")
    w("CHECKS. per side: Sx same-rows rel err, (e) explicit-model vs curve KL rel err, ‖BA‖/‖W‖ for W_up / W_down, "
      "fold indices (gather block, fit truth block, scored truth block).")
    for x in R:
        w(f"  L{x['layer']} {short[x['module']]}_{x['side']}: sx_rel {x['sx_same_rows_rel']:.1e}, e_rel "
          f"{x['check_e_rel']:.1e}, delta_rel up {x['w_delta_rel']['up']:.3f} down {x['w_delta_rel']['down']:.3f}, "
          f"tokens {x['N_tok']}, folds {x['folds']}")
    for x in R:
        if "kernel_mc" in x:
            w(f"  L{x['layer']} gate kernel: GH vs Monte Carlo (1000 pairs, same Gaussian) "
              + ", ".join(f"{k} {v:.2e}" for k, v in x["kernel_mc"].items())
              + f"; ‖Φ_kernel − Φ_emp‖/‖Φ_emp‖ = {x['kernel_vs_emp']:.3f}; excess kurtosis of g, 10/50/90% over "
              f"channels {', '.join(f'{v:.2f}' for v in x['gate_kurt_q'])}; mean/sd of g "
              f"{', '.join(f'{v:.2f}' for v in x['gate_mean_over_sd_q'])}")
    for g in sc["gather_meta"]:
        w(f"  block start {g['data_start']}: rows {g['rows']}, checks " + ", ".join(
            f"{k} {v:.1e}" for k, v in g["checks"].items() if "delta" not in k))
    L += [""] + depth_tables(d)
    notes = os.path.join(d, "notes.txt")
    if os.path.exists(notes):
        L += ["", "NOTES", open(notes).read()]
    w("")
    L += rank_table(os.path.join(d, "rank_curve.json"))
    open(os.path.join(d, "summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rank")
    p.add_argument("--acc", required=True)
    p.add_argument("--kl_json", default="")
    p.add_argument("--out", required=True)
    p = sub.add_parser("gather")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--layers", default="3,11")
    p.add_argument("--n_draws", type=int, default=16)
    p.add_argument("--data_offset", type=int, default=300_000)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score")
    p.add_argument("--acc", required=True)
    p.add_argument("--gather", required=True)
    p.add_argument("--kl_json", required=True)
    p.add_argument("--layers", default="3,11")
    p.add_argument("--only", default="", help="e.g. 3up,11do")
    p.add_argument("--part", default="all", choices=["all", "ho", "in"])
    p.add_argument("--gate_stats", default="")
    p.add_argument("--fold", type=int, default=-1, help="held-out: only this fold (0/1); -1 = both")
    p.add_argument("--out", required=True)
    p = sub.add_parser("gate_stats")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--layers", default="3,11")
    p.add_argument("--n_draws", type=int, default=1)
    p.add_argument("--data_offset", type=int, default=310_000)
    p.add_argument("--out", required=True)
    p = sub.add_parser("gather_depth")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n_layers", type=int, default=16)
    p.add_argument("--n_draws", type=int, default=8)
    p.add_argument("--data_offset", type=int, default=320_000)
    p.add_argument("--save_w", action="store_true")
    p.add_argument("--only_uuw", action="store_true", help="accumulate only Σ ‖z‖² δu δuᵀ per layer")
    p.add_argument("--ladder", action="store_true", help="assumption-ladder statistics (see cmd_score_ladder)")
    p.add_argument("--groups", default="", help="kmeans_pilot file: per-group Σ w δδᵀ and Σ φφᵀ (C = 8)")
    p.add_argument("--gkind", default="phi", choices=["phi", "a"])
    p.add_argument("--isserlis", action="store_true", help="cross moments E[a φᵀ], E[u φᵀ] and means")
    p.add_argument("--out", required=True)
    p = sub.add_parser("score_depth")
    p.add_argument("--gather", required=True)
    p.add_argument("--adapter", default="")
    p.add_argument("--uuw", default="")
    p.add_argument("--uniform", action="store_true")
    p.add_argument("--dfit", action="store_true", help="add KL-optimal diagonal rescalings D P D (+ rank-256)")
    p.add_argument("--no_step", action="store_true")
    p.add_argument("--layers", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score_down_joint")
    p.add_argument("--gather", required=True)
    p.add_argument("--acc", required=True)
    p.add_argument("--layers", default="3,11")
    p.add_argument("--out", required=True)
    p = sub.add_parser("gather_gate")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--layers", default="3,11")
    p.add_argument("--n_draws", type=int, default=88)
    p.add_argument("--data_offset", type=int, default=340_000)
    p.add_argument("--ladder", action="store_true", help="per-token ladder statistics on even draws only")
    p.add_argument("--out", required=True)
    p = sub.add_parser("score_gate")
    p.add_argument("--gather", required=True)
    p.add_argument("--layers", default="3,11")
    p.add_argument("--out", required=True)
    p = sub.add_parser("depth_tables")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("score_ladder")
    p.add_argument("--ladder", required=True)
    p.add_argument("--gather", required=True)
    p.add_argument("--acc", default="")
    p.add_argument("--adapter", default="")
    p.add_argument("--layers", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score_gate_ladder")
    p.add_argument("--gather", required=True)
    p.add_argument("--ladder", required=True)
    p.add_argument("--layers", default="3,11")
    p.add_argument("--out", required=True)
    p = sub.add_parser("kmeans_pilot")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--n_layers", type=int, default=16)
    p.add_argument("--data_offset", type=int, default=330_000)
    p.add_argument("--stride", type=int, default=16, help="token subsample stride per microbatch")
    p.add_argument("--out", required=True)
    p = sub.add_parser("score_groups")
    p.add_argument("--gather", required=True)
    p.add_argument("--pilot", required=True)
    p.add_argument("--groups", required=True, help="kind=f1,f2,f3;kind2=...")
    p.add_argument("--deploy", action="store_true", help="rank-1 + diag Φ_c; per-group / shared / reused S_δ")
    p.add_argument("--layers", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("score_iss")
    p.add_argument("--ladder", required=True)
    p.add_argument("--iss", required=True)
    p.add_argument("--gather", required=True)
    p.add_argument("--ladder_dir", default="results/mlp_wide_structure")
    p.add_argument("--acc", default="")
    p.add_argument("--layers", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("summarize")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("rank_table")
    p.add_argument("--json", required=True)
    a = ap.parse_args()
    if a.cmd == "rank":
        cmd_rank(a)
    elif a.cmd == "gather":
        cmd_gather(a)
    elif a.cmd == "score":
        cmd_score(a)
    elif a.cmd == "gate_stats":
        cmd_gate_stats(a)
    elif a.cmd == "gather_depth":
        cmd_gather_depth(a)
    elif a.cmd == "score_depth":
        cmd_score_depth(a)
    elif a.cmd == "score_down_joint":
        cmd_score_down_joint(a)
    elif a.cmd == "gather_gate":
        cmd_gather_gate(a)
    elif a.cmd == "score_gate":
        cmd_score_gate(a)
    elif a.cmd == "depth_tables":
        print("\n".join(depth_tables(a.dir)))
    elif a.cmd == "score_ladder":
        cmd_score_ladder(a)
    elif a.cmd == "score_gate_ladder":
        cmd_score_gate_ladder(a)
    elif a.cmd == "kmeans_pilot":
        cmd_kmeans_pilot(a)
    elif a.cmd == "score_groups":
        cmd_score_groups(a)
    elif a.cmd == "score_iss":
        cmd_score_iss(a)
    elif a.cmd == "summarize":
        summarize(a.dir)
    elif a.cmd == "rank_table":
        print("\n".join(rank_table(a.json)))


if __name__ == "__main__":
    main()

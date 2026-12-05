"""Does the diagonal-vs-dense gap in Q ⊗ P change the UPDATE, and where is it?

Companion to kron_headroom.py (same checkpoint handling, same fits, same
held-out NLL). Two measurements at one frozen checkpoint, on the base weights
of a few layers:

1. STRUCTURE (held-out NLL, nats / gradient entry, same objective as
   kron_headroom.py). Models between diagonal and dense:
     mixed_Pdense / mixed_Qdense   one side dense, the other diagonal (joint MLE)
     lowrank_k   diag + rank-k:  P_k = D^{1/2} (I + V_k (Λ_k - I) V_kᵀ) D^{1/2},
                 where D is the diagonal fit and (Λ, V) the eigenpairs of the
                 dense fit whitened by D, M = D^{-1/2} P_dense D^{-1/2}; the k
                 kept are the ones with the largest per-direction KL
                 f(λ) = λ - 1 - log λ (after rescaling M to unit geometric mean,
                 since the Kronecker scale is free).
     block128    the dense fit masked to 128-wide diagonal blocks (Qwen2.5-1.5B
                 head_dim = 128; for MLP sides it is just a generic block size)
   Built for both pairs (diag_full -> dense_full) and (diag_obs -> dense_obs).

2. ONE STEP. From the checkpoint's momentum m_A, m_B and one fresh minibatch
   gradient g, the Nesterov look-ahead M̂ = β(βm + (1-β)g) + (1-β)g, and for
   each (P̃, Q̃) variant (scripts/measure_metric_slots.py, Alg 1)
       D_A = C_B^{-1/2} msign(C_B^{-1/2} M̂_A Q̃^{-1/2}) Q̃^{-1/2},  C_B = Bᵀ P̃ B
       D_B = P̃^{-1/2} msign(P̃^{-1/2} M̂_B C_A^{-1/2}) C_A^{-1/2},  C_A = A Q̃ Aᵀ
   each rescaled to spectral norm 1. The step A -= c·lr·D_A, B -= c·lr·D_B is
   applied to the selected modules only (all others untouched), and held-out
   loss is line-searched over c. This compares DIRECTIONS: the magnitude rule
   and the merged-update bound are deliberately replaced by a shared scale.
   Also reported per variant: the first-order decrease ⟨Ḡ_eval, ΔW⟩ with
   ΔW = s(D_B A + B D_A), Ḡ_eval the held-out mean gradient, and the cosine of
   each module's ΔW against the trained-diagonal variant's.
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

from kron_headroom import Factor, ckpt_cfg, collect, damp, fit_obs, nll, outer_sum
from lora_playground.data import PackingCollator
from lora_playground.spectral import sigma_max_power_iter
from lora_playground.training_kernel import build_peft_model
from lora_playground.utils import collect_lora_pairs_named


def fit_full_mixed(Gs, delta, diagP, diagQ, iters):
    """Flip-flop matrix-normal MLE with each side independently diagonal or dense."""
    N, d_out, d_in = Gs.shape
    dev = Gs.device
    P = torch.ones(d_out, device=dev) if diagP else torch.eye(d_out, device=dev)
    Q = torch.ones(d_in, device=dev) if diagQ else torch.eye(d_in, device=dev)
    for _ in range(iters):
        P = outer_sum(Gs, Factor(damp(Q, delta)).inv(), "left", diagP) / (N * d_in)
        Q = outer_sum(Gs, Factor(damp(P, delta)).inv(), "right", diagQ) / (N * d_out)
    return P, Q


def lowrank_family(Dt, Mt, ks):
    """Damped diagonal Dt (vector) + dense damped target Mt -> {k: diag+rank-k matrix},
    plus the share of the one-factor KL(Mt ‖ Dt) each k captures."""
    s = Dt.rsqrt()
    M = s.unsqueeze(1) * Mt * s.unsqueeze(0)
    lam, V = torch.linalg.eigh(0.5 * (M + M.T))
    lam = lam.clamp_min(1e-12)
    g = lam.log().mean().exp()
    lam_n = lam / g
    f = lam_n - 1 - lam_n.log()
    order = torch.argsort(f, descending=True)
    out, share = {}, {}
    half = Dt.sqrt()
    for k in ks:
        if k > Dt.numel():
            continue
        idx = order[:k]
        Vk = V[:, idx]
        Mk = torch.eye(Dt.numel(), device=Dt.device) + (Vk * (lam_n[idx] - 1)) @ Vk.T
        out[k] = g * half.unsqueeze(1) * Mk * half.unsqueeze(0)
        share[k] = (f[idx].sum() / f.sum()).item()
    return out, share


def block_mask(X, b):
    n = X.shape[0]
    idx = torch.arange(n, device=X.device) // b
    return X * (idx.unsqueeze(0) == idx.unsqueeze(1))


def as_factor(X, delta):
    """Factor for an already-built PD matrix/vector (lowrank/block are built from
    damped pieces; renormalize + damp the same way for a like-for-like score)."""
    return Factor(damp(X, delta))


def inv_sqrt(X, delta):
    """Damped inverse square root; X is a vector (diagonal) or a dense PD matrix."""
    Xt = damp(X, delta)
    if Xt.dim() == 1:
        return Xt.rsqrt(), Xt
    lam, V = torch.linalg.eigh(Xt)
    return (V * lam.clamp_min(1e-30).rsqrt()) @ V.T, Xt


def rr_inv_sqrt(C, delta):
    lam, V = torch.linalg.eigh(0.5 * (C + C.T))
    lam = lam.clamp_min(0) + delta * lam.max()
    return (V * lam.rsqrt()) @ V.T


def msign(Z):
    U, _, Vh = torch.linalg.svd(Z, full_matrices=False)
    return U @ Vh


def rmul(M, X):
    return M * X if X.dim() == 1 else M @ X


def lmul(X, M):
    return X.unsqueeze(1) * M if X.dim() == 1 else X @ M


def directions(A, B, MA, MB, P, Q, delta):
    Qis, Qt = inv_sqrt(Q, delta)
    Pis, Pt = inv_sqrt(P, delta)
    C_B = B.T @ lmul(Pt, B)
    C_A = rmul(A, Qt) @ A.T
    CBh = rr_inv_sqrt(C_B, delta)
    CAh = rr_inv_sqrt(C_A, delta)
    DA = CBh @ rmul(msign(CBh @ rmul(MA, Qis)), Qis)
    DB = lmul(Pis, msign(lmul(Pis, MB) @ CAh)) @ CAh
    DA = DA / sigma_max_power_iter(DA, n_iters=30)[0]
    DB = DB / sigma_max_power_iter(DB, n_iters=30)[0]
    return DA, DB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--layers", default="3,14,25")
    ap.add_argument("--modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    ap.add_argument("--n_fit", type=int, default=64)
    ap.add_argument("--n_eval", type=int, default=32)
    ap.add_argument("--n_loss", type=int, default=12, help="held-out minibatches for the line search")
    ap.add_argument("--scales", default="1,2,4,8", help="c grid; step = c * lr per factor")
    ap.add_argument("--ks", default="1,4,16,64,256")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--micro_batch", type=int, default=None)
    ap.add_argument("--data_offset", type=int, default=5_000_000)
    ap.add_argument("--basis_ckpt", default=None,
                    help="checkpoint whose dense fits supply a STALE eigenbasis U for the "
                         "rotdiag_* variants (diagonal refit at --ckpt in that basis)")
    ap.add_argument("--n_basis", type=int, default=32)
    ap.add_argument("--only_rot", action="store_true",
                    help="skip mixed/lowrank/block structure fits and lowrank step variants")
    ap.add_argument("--fp32_eval", action="store_true",
                    help="cast the model to fp32 for the line search: in bf16 the loss "
                         "along a direction jitters at ~1e-5, the size of the effects measured")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    cfg = ckpt_cfg(a.ckpt)
    cmd = cfg["command"]
    lr = float(re.search(r"--lr (\S+)", cmd).group(1))
    beta1 = float(re.search(r"--beta1 (\S+)", cmd).group(1))
    assert "--cw_nesterov" in cmd
    delta = cfg["precond_delta"]
    ks = [int(x) for x in a.ks.split(",")]
    scales = [float(x) for x in a.scales.split(",")]
    dev = torch.device("cuda")
    torch.manual_seed(0)

    peft = build_peft_model(
        model_name=cfg["model_name"], training_mode="lora", target_modules="all-linear",
        lora_r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0.0,
        dtype=torch.bfloat16, attn_implementation="sdpa", use_liger=False,
        liger_flce=False, gradient_checkpointing=False, compile_mode=None,
        device=dev, world_size=1, local_rank=0)
    bare, model = peft.bare_model, peft.train_model
    model.train()
    layers = [int(x) for x in a.layers.split(",")]
    mods = a.modules.split(",")

    def selected():
        for i, (A, B, name) in enumerate(collect_lora_pairs_named(bare, "default")):
            m = re.search(r"layers\.(\d+)\..*?(\w+_proj)\[", name)
            if m and int(m.group(1)) in layers and m.group(2) in mods:
                yield i, A, B, name, bare.get_submodule(name.split("[")[0])

    mb = a.micro_batch or cfg["batch_size"]
    seqs = cfg["batch_size"] * cfg["grad_accum_steps"]
    accum = seqs // mb
    ds = load_from_disk(os.path.join(cfg["data_dir"], "train"))
    n_basis = a.n_basis if a.basis_ckpt else 0
    n_rows = (n_basis + a.n_fit + a.n_eval + a.n_loss) * seqs
    start = min(a.data_offset, len(ds) - n_rows)
    ds = ds.select(range(start, start + n_rows))
    dl = DataLoader(ds, batch_size=mb, shuffle=False, num_workers=2,
                    collate_fn=PackingCollator(seq_length=cfg["max_seq_length"],
                                               mask_dtype=torch.bfloat16))
    it = iter(dl)

    # Stale eigenbases: dense fits at --basis_ckpt, eigendecomposed, kept on CPU.
    bases = {}
    if a.basis_ckpt:
        bare.load_adapter(os.path.join(a.basis_ckpt, "adapter"), adapter_name="default",
                          is_trainable=False)
        bare.set_adapter("default")
        for p in bare.parameters():
            p.requires_grad_(False)
        btg = {}
        for i, A, B, name, mod in selected():
            mod.base_layer.weight.requires_grad_(True)
            btg[name] = dict(W=mod.base_layer.weight, A=A.detach().float().clone(),
                             B=B.detach().float().clone(), s=float(mod.scaling["default"]))
        Gb = collect(model, btg, it, n_basis, accum, dev)
        for name, t in btg.items():
            t["W"].requires_grad_(False)
            G = Gb.pop(name).to(dev)
            A, B, s = t["A"].to(dev), t["B"].to(dev), t["s"]
            gA = s * torch.einsum("or,noi->nri", B, G)
            gB = s * torch.einsum("noi,ri->nor", G, A)
            out = {}
            for src, (P, Q) in (("full", fit_full_mixed(G, delta, False, False, a.iters)),
                                ("obs", fit_obs(gA, gB, A, B, delta, False, a.iters))):
                out[src] = tuple(torch.linalg.eigh(damp(X, delta))[1].cpu() for X in (P, Q))
            bases[name] = out
            del G, gA, gB
            torch.cuda.empty_cache()
        print(json.dumps({"event": "bases", "n": len(bases), "basis_ckpt": a.basis_ckpt}), flush=True)

    bare.load_adapter(os.path.join(a.ckpt, "adapter"), adapter_name="default", is_trainable=False)
    bare.set_adapter("default")
    for p in bare.parameters():
        p.requires_grad_(False)

    pair_state = torch.load(os.path.join(a.ckpt, "optimizer.pt"), map_location="cpu",
                            weights_only=False)["pair_state"]
    targets = {}
    for i, A, B, name, mod in selected():
        W = mod.base_layer.weight
        W.requires_grad_(True)
        st = pair_state[i]
        P_tr = st["P"] if "P" in st else st["D_out"]
        Q_tr = st["Q"] if "Q" in st else st["D_in"]
        assert P_tr.shape == (B.shape[0],) and Q_tr.shape == (A.shape[1],), name
        assert st["m_A"].shape == A.shape and st["m_B"].shape == B.shape, name
        # fp32 adapters for the selected modules: a c*lr step on a bf16 factor
        # would be quantized away (PEFT casts the input to the adapter dtype).
        mod.lora_A["default"].float()
        mod.lora_B["default"].float()
        targets[name] = dict(W=W, A_param=A, B_param=B, A=A.detach().float().clone(),
                             B=B.detach().float().clone(), s=float(mod.scaling["default"]),
                             P_tr=P_tr.float(), Q_tr=Q_tr.float(),
                             m_A=st["m_A"].float(), m_B=st["m_B"].float())
    assert len(targets) == len(layers) * len(mods)
    adapter_dtype = next(iter(targets.values()))["A_param"].dtype
    print(json.dumps({"event": "targets", "n": len(targets), "adapter_dtype": str(adapter_dtype),
                      "lr": lr, "beta1": beta1, "delta": delta}), flush=True)

    t0 = time.time()
    G_fit = collect(model, targets, it, a.n_fit, accum, dev)
    G_eval = collect(model, targets, it, a.n_eval, accum, dev)
    loss_batches = [next(it) for _ in range(a.n_loss * accum)]
    for t in targets.values():
        t["W"].requires_grad_(False)
    t_collect = time.time() - t0

    # ── per module: fits, structure NLL, step directions ────────────────────
    # (variant name, fit key, damping used when forming the step). Dense fits
    # are also stepped at a heavier damping: at delta=1e-4 the step can be
    # dominated by poorly estimated small-eigenvalue directions.
    heavy = 1e-2
    VSPEC = [("identity", "identity", delta), ("diag_trained", "diag_trained", delta),
             ("diag_obs", "diag_obs", delta), ("dense_obs", "dense_obs", delta),
             ("dense_full", "dense_full", delta),
             (f"dense_obs_d{heavy:g}", "dense_obs", heavy),
             (f"dense_full_d{heavy:g}", "dense_full", heavy)] + \
            ([] if a.only_rot else [(f"lowrank{k}_obs", f"lowrank{k}_obs", delta) for k in ks]) + \
            ([(f"rotdiag_{src}_stale", f"rotdiag_{src}_stale", delta) for src in ("full", "obs")]
             if a.basis_ckpt else [])
    VARIANTS = [v for v, _, _ in VSPEC]
    struct_rows, dirs = [], {v: {} for v in VARIANTS}
    for name, t in targets.items():
        Gf, Ge = G_fit[name].to(dev), G_eval[name].to(dev)
        A, B, s = t["A"].to(dev), t["B"].to(dev), t["s"]
        gA = s * torch.einsum("or,noi->nri", B, Gf)
        gB = s * torch.einsum("noi,ri->nor", Gf, A)
        d_out, d_in = Gf.shape[1:]
        fits = {
            "identity": (torch.ones(d_out, device=dev), torch.ones(d_in, device=dev)),
            "diag_trained": (t["P_tr"].to(dev), t["Q_tr"].to(dev)),
            "diag_obs": fit_obs(gA, gB, A, B, delta, True, a.iters),
            "dense_obs": fit_obs(gA, gB, A, B, delta, False, a.iters),
            "diag_full": fit_full_mixed(Gf, delta, True, True, a.iters),
            "dense_full": fit_full_mixed(Gf, delta, False, False, a.iters),
        }
        if not a.only_rot:
            fits["mixed_Pdense"] = fit_full_mixed(Gf, delta, False, True, a.iters)
            fits["mixed_Qdense"] = fit_full_mixed(Gf, delta, True, False, a.iters)
        if a.basis_ckpt:
            # Diagonal MLE in the stale basis = diagonal fit on rotated statistics:
            # full: G' = U_Pᵀ G U_Q;  obs: B' = U_Pᵀ B, A' = A U_Q, g' rotated alike
            # (C_B = BᵀPB = B'ᵀ diag(p) B' when P = U_P diag(p) U_Pᵀ).
            for src in ("full", "obs"):
                UP, UQ = (x.to(dev) for x in bases[name][src])
                if src == "full":
                    p, q = fit_full_mixed(UP.T @ Gf @ UQ, delta, True, True, a.iters)
                else:
                    p, q = fit_obs(gA @ UQ, UP.T @ gB, A @ UQ, UP.T @ B, delta, True, a.iters)
                fits[f"rotdiag_{src}_stale"] = ((UP * p) @ UP.T, (UQ * q) @ UQ.T)
        row = dict(module=name, d_out=d_out, d_in=d_in)
        for src in (() if a.only_rot else ("full", "obs")):
            Dp, Dq = (damp(x, delta) for x in fits[f"diag_{src}"])
            Mp, Mq = (damp(x, delta) for x in fits[f"dense_{src}"])
            lrP, shP = lowrank_family(Dp, Mp, ks)
            lrQ, shQ = lowrank_family(Dq, Mq, ks)
            for k in ks:
                Pk = lrP.get(k, Mp)
                Qk = lrQ.get(k, Mq)
                fits[f"lowrank{k}_{src}"] = (Pk, Qk)
                row[f"klshare_P_k{k}_{src}"] = shP.get(k, 1.0)
                row[f"klshare_Q_k{k}_{src}"] = shQ.get(k, 1.0)
            fits[f"block{a.block}_{src}"] = (block_mask(Mp, a.block), block_mask(Mq, a.block))
        for k, (P, Q) in fits.items():
            row[k] = nll(as_factor(P, delta), as_factor(Q, delta), Ge)
        struct_rows.append(row)
        print(json.dumps({"event": "struct", **{k: (round(v, 4) if isinstance(v, float) else v)
                                                 for k, v in row.items()}}), flush=True)

        # step directions (first fit sample is the "fresh" gradient)
        g_A, g_B = gA[0], gB[0]
        mA = beta1 * t["m_A"].to(dev) + (1 - beta1) * g_A
        mB = beta1 * t["m_B"].to(dev) + (1 - beta1) * g_B
        MA = beta1 * mA + (1 - beta1) * g_A
        MB = beta1 * mB + (1 - beta1) * g_B
        Gbar = Ge.mean(0)
        for v, fk, dv in VSPEC:
            P, Q = fits[fk]
            DA, DB = directions(A, B, MA, MB, P, Q, dv)
            dW = s * (DB @ A + B @ DA)
            dirs[v][name] = dict(DA=DA.cpu(), DB=DB.cpu(),
                                 first_order=(Gbar * dW).sum().item(), dW=dW.cpu())
        ref = dirs["diag_trained"][name]["dW"].to(dev)
        for v in VARIANTS:
            dW = dirs[v][name].pop("dW").to(dev)
            dirs[v][name]["cos_vs_diag_trained"] = (
                (dW * ref).sum() / (dW.norm() * ref.norm()).clamp_min(1e-30)).item()
        del Gf, Ge, gA, gB, fits
        torch.cuda.empty_cache()

    # ── line search on held-out loss, selected modules moved together ─────
    @torch.no_grad()
    def heldout_loss():
        tot = 0.0
        for b in loss_batches:
            batch = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            tot += model(**batch).loss.float().item()
        return tot / len(loss_batches)

    @torch.no_grad()
    def set_step(v, c):
        for name, t in targets.items():
            d = dirs[v][name]
            t["A_param"].copy_((t["A"].to(dev) - c * lr * d["DA"].to(dev)).to(t["A_param"].dtype))
            t["B_param"].copy_((t["B"].to(dev) - c * lr * d["DB"].to(dev)).to(t["B_param"].dtype))

    if a.fp32_eval:
        model.float()
        loss_batches = [{k: (v.float() if v.is_floating_point() else v) for k, v in b.items()}
                        for b in loss_batches]
    set_step("identity", 0.0)
    L0 = heldout_loss()
    L0_repeat = heldout_loss()
    step_rows = []
    for v in VARIANTS:
        curve = {}
        for c in scales:
            set_step(v, c)
            curve[c] = heldout_loss() - L0
        best_c = min(curve, key=curve.get)
        # curvature-aware summary: least-squares quadratic dL(c) = -a c + b c^2
        # through the origin; predicted best decrease -a^2/(4b) at c* = a/(2b).
        cs = torch.tensor(list(curve), dtype=torch.float64)
        ys = torch.tensor(list(curve.values()), dtype=torch.float64)
        X = torch.stack([-cs, cs ** 2], 1)
        qa, qb = torch.linalg.lstsq(X, ys.unsqueeze(1)).solution.squeeze(1).tolist()
        quad = dict(a=qa, b=qb, c_star=(qa / (2 * qb) if qb > 0 else None),
                    dL_star=(-qa * qa / (4 * qb) if qb > 0 else None))
        step_rows.append(dict(
            variant=v, best_c=best_c, best_dL=curve[best_c], curve=curve, quad=quad,
            first_order=sum(d["first_order"] for d in dirs[v].values()),
            mean_cos_vs_diag_trained=sum(d["cos_vs_diag_trained"] for d in dirs[v].values()) / len(targets)))
        print(json.dumps({"event": "step", **{k: v2 for k, v2 in step_rows[-1].items() if k != "curve"},
                          "curve": {str(k): round(x, 6) for k, x in curve.items()}}), flush=True)
    set_step("identity", 0.0)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    per_module = {v: {n: {k: x for k, x in d.items() if k not in ("DA", "DB")}
                      for n, d in dirs[v].items()} for v in VARIANTS}
    json.dump(dict(args=vars(a), ckpt_cfg=cfg, git_commit=commit, lr=lr, beta1=beta1, delta=delta,
                   adapter_dtype=str(adapter_dtype), L0=L0, L0_repeat=L0_repeat,
                   seconds_collect=t_collect, structure=struct_rows, step=step_rows,
                   per_module=per_module), open(a.out, "w"), indent=1)
    print(json.dumps({"event": "done", "out": a.out, "L0": L0, "L0_repeat": L0_repeat}), flush=True)


if __name__ == "__main__":
    main()

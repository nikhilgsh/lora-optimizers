"""Near-null split of the production step of the one-sided Nystrom d-side recipe at one frozen checkpoint.

Optimizer: kl-lowrank-polar-lora, --precond one-sided (LowRankCurvatureWhitenLoRA). Per LoRA factor the step is
    A (r x d_in):  W_A = msign(M S) Sᵀ,  S Sᵀ = R⁻¹;   B mirrored on the left;
    R = D^1/2 (I + U'(K'-1)U'ᵀ) D^1/2,  D = q/q_max + δ  (δ = --precond_delta, the deployed floor),
then the merged Frobenius magnitude rule (one per-pair scale s = lr / ||scale (B dA + dB A)||_F).

The step Δ of every factor is the optimizer's OWN update, at the lr the run's scheduler gives the next step, factors
in fp32: --grad fresh (default) runs the run's next training step (train.py's resumed stream set_seed(seed + step),
its grad_accum and clip, the real opt.step); --grad zero steps with zero factor gradients (the direction from the
stored momentum alone; momentum and the diagonal EMAs only rescale, which the msign and the max-normalised D ignore).
Check: an independent rebuild W = (M̂ R⁻¹ M̂ᵀ)^-1/2 M̂ R⁻¹ (A; B mirrored) from the step's momentum M̂ (cw_nesterov:
β M_new + (1 - β) g_clipped) and the pre-step metric read off the optimizer (applied_dside_factors +
metric_vs_truth.applied_form; the diagonal EMA is updated after the direction) has cos(W, -Δ) per factor.
Sanity: the full step on ALL pairs at t in --joint_t lowers the held-out loss.

Per block (layer, module, side) the factor's step Δ (t_run = 1: θ(t) = θ0 + t Δ on that factor only, everything else
at the checkpoint) is split by R's eigendirections: Δ_null = the part in directions with λ < --null_rel · λ_max(R)
(A: Δ V_n V_nᵀ; B: V_n V_nᵀ Δ), Δ_rest = Δ - Δ_null. For part p in {full, null, rest}:
    g1_p = -<ḡ, Δ_p>          ḡ = gradient of the held-out token-mean CE (eval split, fp32, TF32 off); halves = even /
                              odd docs
    h_p  = Δ_pᵀ G Δ_p         G = token-mean softmax-CE Gauss-Newton over --n_ctx eval docs (fp32 JVP, math SDPA);
                              h_full = h_null + h_rest + 2 h_cross
    t*_p = g1_p / h_p         (quadratic-model optimal step in units of the run's step; overshoot at t_run = 1 iff
                              t*_p < 1/2)
    dL_p = L(θ0 + Δ_p) - L(θ0)   held-out, all eval docs, fp32; SE per doc (ratio estimator) and split half
Verdict per block (written to summary.txt): ISSUE iff the null part overshoots -- t*_null < 1/2 and
(dL_null > 2 SE or dL_full - dL_rest > 2 SE) -- while the rest does not (t*_rest >= 1/2 or dL_rest <= 0).

Usage: python scripts/diag/dside_ridge_onestep.py --ckpt <ckpt_stepN> [--blocks 15:down_proj:A,...] --out_dir <dir>
       python scripts/diag/dside_ridge_onestep.py summarize results/dside_ridge_onestep <dir1>/rows.jsonl ...
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers (not a package)
from dside_kl_fit import load_frozen  # noqa: E402
from metric_vs_truth import applied_form  # noqa: E402

from lora_playground.branch_curvature import make_logits_fn  # noqa: E402
from lora_playground.cond_decomp import gn_terms  # noqa: E402

REPO = "/mnt/home/nghosh/lora"


def log(d):
    print(json.dumps(d), flush=True)


def doc_tensors(ex, S):
    ids = list(ex["input_ids"])[:S]
    lab = list(ids)
    pl = min(int(ex.get("prompt_len", 0)), len(ids))
    for j in range(pl):
        lab[j] = -100
    return ids, lab


def make_batches(docs, budget, dev):
    """docs: list of (doc_idx, ids, labels). Sorted by length, packed into right-padded batches of <= budget padded
    tokens. No attention mask: padding is trailing, so causal attention leaves every real token unchanged."""
    order = sorted(docs, key=lambda x: len(x[1]))
    out, cur = [], []
    for d in order:
        if cur and (len(cur) + 1) * len(d[1]) > budget:
            out.append(cur)
            cur = []
        cur.append(d)
    if cur:
        out.append(cur)
    batches = []
    for b in out:
        T = max(len(x[1]) for x in b)
        ids = torch.zeros(len(b), T, dtype=torch.long)
        lab = torch.full((len(b), T), -100, dtype=torch.long)
        for j, (_, i_, l_) in enumerate(b):
            ids[j, :len(i_)] = torch.tensor(i_)
            lab[j, :len(l_)] = torch.tensor(l_)
        batches.append(dict(idx=[x[0] for x in b], input_ids=ids.to(dev), labels=lab.to(dev),
                            position_ids=torch.arange(T, device=dev).unsqueeze(0).expand(len(b), T).contiguous()))
    return batches


def doc_ce(model, bt):
    """per-doc CE sums (fp64) of a batch; the graph is kept if grad is enabled."""
    lg = model(input_ids=bt["input_ids"], position_ids=bt["position_ids"]).logits[:, :-1].float()
    y = bt["labels"][:, 1:]
    ce = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), ignore_index=-100,
                                           reduction="none").view(y.shape)
    return ce.sum(1)


def summarize_files(paths, out):
    """Merge rows.jsonl shards into one rows.jsonl + summary.txt (per-block table and verdict)."""
    metas, rows = [], []
    for p in paths:
        for ln in open(p):
            d = json.loads(ln)
            (metas if "meta" in d else rows).append(d.get("meta", d))
    rows.sort(key=lambda r: (r["layer"], r["module"], r["side"]))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "rows.jsonl"), "w") as fh:
        for m in metas:
            fh.write(json.dumps({"meta": m}) + "\n")
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    m0 = metas[0]
    f = lambda x: "  None" if x is None else f"{x:7.3g}"
    L = [f"dside_ridge_onestep: {m0['ckpt']} step {m0['step']}, lr {m0['lr']}, δ = {m0['delta']}, grad = {m0['grad']}",
         f"held-out: {m0['n_docs']} eval docs ({m0['ntok']} tokens), fp32; GN on {m0['n_ctx']} docs; "
         f"near-null = λ(R) < {m0['null_rel']}·λ_max",
         "t = 1 is the run's step on that factor alone; g1 = -<ḡ, Δ_part> (> 0 lowers loss); h = GN form; "
         "t* = g1/h (overshoot at t = 1 iff t* < 1/2); dL in nats, ± per-doc SE",
         "ISSUE iff t*_null < 1/2 and (dL_null > 2SE or dL_full - dL_rest > 2SE) and the rest does not overshoot "
         "(t*_rest >= 1/2 or dL_rest <= 0); SE = max(per-doc, split-half)"]
    for m in metas:
        if m.get("joint_all_pairs"):
            L.append(f"full step on all pairs (shard {m['args'].get('blocks') or 'all'}): " + ", ".join(
                f"t={t}: dL={v['dL']:.3e}±{max(v['se'], v['se_split']):.1e}" for t, v in m["joint_all_pairs"].items()))
    L.append(f"min cos(rebuild, step) = {min(r['cos_rebuild'] for r in rows):.6f}")
    L.append("")
    L.append(f"{'blk':>16} {'nullE':>6} {'g1_null':>9} {'g1_rest':>9} {'h_null':>9} {'h_rest':>9} {'t*_full':>7} "
             f"{'t*_null':>7} {'t*_rest':>7} {'dL_full':>10} {'dL_rest':>10} {'dL_null':>10} {'full-rest':>10} {'SE(f-r)':>8} verdict")
    for r in rows:
        se = max(r["dL_full_minus_rest_se"], r["dL_full_minus_rest_se_split"])
        L.append(f"{str(r['layer']) + ' ' + r['module'] + ' ' + r['side']:>16} {r['null_energy']:6.3f} "
                 f"{r['g1_null']:9.2e} {r['g1_rest']:9.2e} {r['h_null']:9.2e} {r['h_rest']:9.2e} "
                 f"{f(r['tstar_full'])} {f(r['tstar_null'])} {f(r['tstar_rest'])} "
                 f"{r['dL_full']:10.2e} {r['dL_rest']:10.2e} {r['dL_null']:10.2e} {r['dL_full_minus_rest']:10.2e} "
                 f"{se:8.1e} {'ISSUE' if r['issue'] else ('null-overshoot' if r['null_overshoot'] else 'ok')}")
    iss = [f"{r['layer']} {r['module']} {r['side']}" for r in rows if r["issue"]]
    L += ["", f"blocks with ISSUE: {len(iss)} / {len(rows)}: {', '.join(iss) if iss else 'none'}"]
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        return summarize_files(sys.argv[3:], sys.argv[2])
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--layers", default="3,11,15")
    ap.add_argument("--n_docs", type=int, default=0, help="eval docs used (0 = all)")
    ap.add_argument("--n_ctx", type=int, default=32, help="eval docs for the GN forms")
    ap.add_argument("--null_rel", type=float, default=1e-4, help="near-null: λ < null_rel · λ_max(R)")
    ap.add_argument("--tok_eval", type=int, default=16384, help="padded tokens per forward batch (loss)")
    ap.add_argument("--tok_grad", type=int, default=8192, help="padded tokens per backward batch (ḡ)")
    ap.add_argument("--blocks", default="", help="comma list layer:module:side to restrict (default all)")
    ap.add_argument("--skip_loss", action="store_true", help="timing / check run: no loss evaluations")
    ap.add_argument("--grad", default="fresh", choices=["fresh", "zero"],
                    help="fresh: the run's next training step (its batch gradient, clip, real opt.step); zero: zero "
                         "factor gradients (the direction from the stored momentum alone)")
    ap.add_argument("--joint_t", default="0.5,1", help="full step on ALL pairs at these t (sanity: loss decreases)")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    os.makedirs(a.out_dir, exist_ok=True)

    layers = [int(x) for x in a.layers.split(",")]
    fz = load_frozen(a.ckpt, layers, dev)
    ra, bare, model, opt, idx, names = (fz[k] for k in ("ra", "bare", "model", "opt", "idx", "names"))
    del fz["ck"]
    step_T = int(opt.pair_state[0]["step"])
    assert ra.lowrank_floor_ref == "diag_max" and float(ra.lowrank_dside_power) == 1.0 and opt.precond == "one-sided"
    assert opt.cw_merged_fro and not opt._lf_on and opt.rdinv_variant == "A" and opt.rdinv_delta is None
    delta = float(opt.delta)
    from lora_playground.train import hold_power_lambda, load_datasets
    assert ra.lr_scheduler_type == "hold_power"
    lam = hold_power_lambda(step_T, max_steps=ra.max_steps, hold_frac=ra.hold_frac, decay_power=ra.decay_power,
                            warmup_steps=ra.warmup_steps)
    lr = ra.lr * lam
    for g in opt.param_groups:
        g["lr"] = lr
    blocks = [(i, s) for i in idx for s in "AB"]
    if a.blocks:
        want = {tuple(x.split(":")) for x in a.blocks.split(",")}
        blocks = [(i, s) for i, s in blocks if (str(names[i][0]), names[i][1], s) in want]
    pdt = {str(p.dtype) for A, B in opt.pairs for p in (A, B)}
    log({"event": "loaded", "step": step_T, "lr": lr, "lr_lambda": lam, "delta": delta, "factor_dtype": sorted(pdt),
         "n_blocks": len(blocks), "sec": round(time.time() - t0)})

    # ── metric and momentum of each block, read before the step ──
    met, mom = {}, {}
    for i, s in blocks:
        D, U, K = opt.applied_dside_factors(i, s)
        mom[(i, s)] = opt.pair_state[i][f"m_{s}"].detach().double().clone()
        met[(i, s)] = (D.to(dev).double(), None if U is None else [x.to(dev) for x in applied_form(U.to(dev), K.to(dev))])
    opt._lr_cache = {}
    nref0 = {k: v["nref"].clone() for k, v in opt._lr_store.items()}

    # ── the optimizer's own step (fp32 factors) ──
    with torch.no_grad():
        for A, B in opt.pairs:
            A.data = A.data.float()
            B.data = B.data.float()
        P0 = [(A.detach().clone(), B.detach().clone()) for A, B in opt.pairs]
    gclip = {}
    if a.grad == "zero":
        with torch.no_grad():
            for A, B in opt.pairs:
                A.grad = torch.zeros_like(A)
                B.grad = torch.zeros_like(B)
        opt.step()
        gnorm = 0.0
    else:
        # the run's next step: train.py's resumed stream (set_seed(seed + step), shuffled train loader), its
        # grad_accum, clip and the real opt.step (delta_likelihood._preq_via_step's recipe)
        from transformers import set_seed
        from lora_playground.train import build_loaders, load_datasets as _ld
        from lora_playground.training_kernel import run_one_train_step
        ra.data_dir = os.path.join(REPO, ra.data_dir) if not os.path.isabs(ra.data_dir) else ra.data_dir
        tok, tr_ds, ev_ds, _ = _ld(ra)
        set_seed(ra.seed + step_T)
        loader, _, _ = build_loaders(ra, tr_ds, ev_ds, tok, device=dev, use_bf16=True, world_size=1, rank=0)
        model.train()

        def grab():
            with torch.no_grad():
                for k in blocks:
                    gclip[k] = opt.pairs[k[0]][0 if k[1] == "A" else 1].grad.detach().double().clone()
                gclip["norm"] = torch.linalg.vector_norm(torch.stack(
                    [torch.linalg.vector_norm(p.grad.float()) for A, B in opt.pairs for p in (A, B)])).item()
        _, _, _, ns = run_one_train_step(model, opt, iter(loader), loader, grad_accum_steps=ra.grad_accum_steps,
                                         max_grad_norm=ra.max_grad_norm, device=dev, pre_step_callback=grab)
        gnorm = ns.get("grad_l2")
        del loader, tr_ds, ev_ds
    with torch.no_grad():
        step = {}
        for i, s in blocks:
            p = opt.pairs[i][0 if s == "A" else 1]
            step[(i, s)] = (p.detach() - P0[i][0 if s == "A" else 1]).clone()
            if a.grad == "fresh":      # the step's M̂ = β M_new + (1 - β) g (cw_nesterov), for the rebuild check
                mom[(i, s)] = (opt.beta1 * opt.pair_state[i][f"m_{s}"].detach().double()
                               + (1 - opt.beta1) * gclip[(i, s)]).cpu()
        step_all = [(A.detach() - A0, B.detach() - B0) for (A, B), (A0, B0) in zip(opt.pairs, P0)]
        for (A, B), (A0, B0) in zip(opt.pairs, P0):
            A.copy_(A0)
            B.copy_(B0)
            A.grad = B.grad = None
    del gclip
    assert all(torch.equal(nref0[k], v["nref"]) for k, v in opt._lr_store.items()), "a refresh ran inside the step"
    log({"event": "stepped", "grad": a.grad, "grad_l2_preclip": gnorm, "sec": round(time.time() - t0)})

    # ── eigen-split + independent rebuild check ──
    rows = {}
    proj = {}
    for i, s in blocks:
        D, UK = met[(i, s)]
        d = D.shape[0]
        R = torch.diag(D) if UK is None else (D.sqrt()[:, None] * (torch.eye(d, device=dev, dtype=torch.float64)
                                               + (UK[0] * (UK[1] - 1.0)) @ UK[0].T) * D.sqrt()[None, :])
        lam_, V = torch.linalg.eigh(0.5 * (R + R.T))
        lmax = lam_.max()
        nul = lam_ < a.null_rel * lmax
        Vn = V[:, nul]
        M = mom[(i, s)].to(dev)
        Dl = step[(i, s)].double()
        Rinv = (V / lam_.clamp_min(1e-300)) @ V.T
        if s == "A":
            Y = M @ Rinv
            C = Y @ M.T
        else:
            Y = Rinv @ M
            C = M.T @ Y
        cl, cv = torch.linalg.eigh(0.5 * (C + C.T))
        Ci = (cv * cl.clamp_min(cl.max() * 1e-14).rsqrt()) @ cv.T
        Wr = Ci @ Y if s == "A" else Y @ Ci
        cos_rebuild = (-(Wr * Dl).sum() / (Wr.norm() * Dl.norm())).item()
        Dn = (Dl @ Vn) @ Vn.T if s == "A" else Vn @ (Vn.T @ Dl)
        proj[(i, s)] = dict(full=Dl.float(), null=Dn.float(), rest=(Dl - Dn).float())
        rows[(i, s)] = dict(layer=names[i][0], module=names[i][1], side=s, pair=i, d=d, n_null=int(nul.sum()),
                            lam_min_rel=(lam_.min() / lmax).item(), null_energy=(Dn.norm() ** 2 / Dl.norm() ** 2).item(),
                            step_fro=Dl.norm().item(), cos_rebuild=cos_rebuild)
        del R, V, Rinv, Y
    del met, mom
    torch.cuda.empty_cache()
    log({"event": "split", "cos_rebuild_min": min(r["cos_rebuild"] for r in rows.values()),
         "sec": round(time.time() - t0)})

    # ── eval docs ──
    ra.data_dir = os.path.join(REPO, ra.data_dir) if not os.path.isabs(ra.data_dir) else ra.data_dir
    _, _, ev, _ = load_datasets(ra)
    nd = len(ev) if a.n_docs <= 0 else min(a.n_docs, len(ev))
    docs = [(j, *doc_tensors(ev[j], ra.max_seq_length)) for j in range(nd)]
    ntok_doc = torch.tensor([sum(1 for x in l_[1:] if x != -100) for _, _, l_ in docs], dtype=torch.float64)
    half = [torch.arange(nd) % 2 == h for h in (0, 1)]
    eval_b = make_batches(docs, a.tok_eval, dev)
    bare.float()
    model.eval()
    log({"event": "data", "n_docs": nd, "ntok": int(ntok_doc.sum()), "n_batches": len(eval_b),
         "sec": round(time.time() - t0)})

    # ── ḡ on the eval docs, per half ──
    fac = {(i, s): opt.pairs[i][0 if s == "A" else 1] for i, s in blocks}
    for p in fac.values():
        p.requires_grad_(True)
        p.grad = None
    gbar = {}
    for h in (0, 1):
        sub = [docs[j] for j in range(nd) if half[h][j]]
        Nh = ntok_doc[half[h]].sum().item()
        for bt in make_batches(sub, a.tok_grad, dev):
            (doc_ce(model, bt).sum() / Nh).backward()
        for k, p in fac.items():
            gbar.setdefault(k, []).append(p.grad.detach().double().clone())
            p.grad = None
        log({"event": "gbar_half", "h": h, "sec": round(time.time() - t0)})
    for p in fac.values():
        p.requires_grad_(False)
    w_h = [ntok_doc[half[h]].sum().item() / ntok_doc.sum().item() for h in (0, 1)]
    for k, r in rows.items():
        for part in ("full", "null", "rest"):
            g_h = [-(gbar[k][h] * proj[k][part].double()).sum().item() for h in (0, 1)]
            r[f"g1_{part}"] = w_h[0] * g_h[0] + w_h[1] * g_h[1]
            r[f"g1_{part}_halves"] = g_h
    del gbar

    # ── GN forms on the first n_ctx eval docs ──
    pname = {id(p): n_ for n_, p in bare.named_parameters()}
    ctx = [dict(input_ids=torch.tensor([i_], device=dev), labels=torch.tensor([l_], device=dev),
                position_ids=torch.arange(len(i_), device=dev).unsqueeze(0)) for _, i_, l_ in docs[:a.n_ctx]]
    ntok_ctx = sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx)
    hc = len(ctx) // 2
    with torch.no_grad():
        for k in blocks:
            p = fac[k]
            terms = []
            for c in ctx:
                f = make_logits_fn(bare, [pname[id(p)]], c)
                lg, dzn = torch.func.jvp(f, (p.detach(),), (proj[k]["null"],))
                _, dzr = torch.func.jvp(f, (p.detach(),), (proj[k]["rest"],))
                terms.append([x.item() for x in gn_terms(lg, dzn, dzr)])
                del lg, dzn, dzr
            T = torch.tensor(terms, dtype=torch.float64)
            hn, hr, hx = (T.sum(0) / ntok_ctx).tolist()
            full_c = T[:, 0] + T[:, 1] + 2 * T[:, 2]
            tk = torch.tensor([int((c["labels"][:, 1:] != -100).sum()) for c in ctx], dtype=torch.float64)
            r = rows[k]
            r.update(h_null=hn, h_rest=hr, h_cross=hx, h_full=hn + hr + 2 * hx,
                     h_full_halves=[(full_c[:hc].sum() / tk[:hc].sum()).item(),
                                    (full_c[hc:].sum() / tk[hc:].sum()).item()])
            for part in ("full", "null", "rest"):
                hp = r[f"h_{part}"]
                r[f"tstar_{part}"] = r[f"g1_{part}"] / hp if hp > 0 else None
                r[f"pred_dL1_{part}"] = -r[f"g1_{part}"] + 0.5 * hp       # quadratic model at t_run = 1
        log({"event": "gn", "sec": round(time.time() - t0)})

    # ── held-out loss at t_run ──
    @torch.no_grad()
    def doc_losses():
        out = torch.zeros(nd, dtype=torch.float64)
        for bt in eval_b:
            out[torch.tensor(bt["idx"])] = doc_ce(model, bt).double().cpu()
        return out

    def summarize(x):
        """x: per-doc CE-sum differences -> (token-mean dL, per-doc SE, split-half SE, halves)."""
        N = ntok_doc.sum()
        m = (x.sum() / N).item()
        se = ((x - m * ntok_doc).pow(2).sum().sqrt() / N).item()
        hs = [(x[half[h]].sum() / ntok_doc[half[h]].sum()).item() for h in (0, 1)]
        return m, se, abs(hs[0] - hs[1]) / 2, hs

    if not a.skip_loss:
        tl = time.time()
        L0d = doc_losses()
        L0d2 = doc_losses()
        L0 = (L0d.sum() / ntok_doc.sum()).item()
        log({"event": "L0", "L0": L0, "repeat_maxdiff": (L0d - L0d2).abs().max().item(),
             "sec_per_eval": round(time.time() - tl, 1) / 2})
        joint = {}
        with torch.no_grad():
            for t in [float(x) for x in a.joint_t.split(",") if x]:
                for (A, B), (A0, B0), (dA, dB) in zip(opt.pairs, P0, step_all):
                    A.copy_(A0 + t * dA)
                    B.copy_(B0 + t * dB)
                m, se, sesh, hs = summarize(doc_losses() - L0d)
                joint[str(t)] = dict(dL=m, se=se, se_split=sesh, halves=hs)
                for (A, B), (A0, B0) in zip(opt.pairs, P0):
                    A.copy_(A0)
                    B.copy_(B0)
            log({"event": "joint_all_pairs", "dL": joint, "sec": round(time.time() - t0)})
        with torch.no_grad():
            for n_, k in enumerate(blocks):
                p = fac[k]
                p0 = p.detach().clone()
                xs = {}
                for part in ("full", "rest", "null"):
                    p.copy_(p0 + proj[k][part])
                    xs[part] = doc_losses() - L0d
                    m, se, sesh, hs = summarize(xs[part])
                    rows[k].update({f"dL_{part}": m, f"dL_{part}_se": se, f"dL_{part}_se_split": sesh,
                                    f"dL_{part}_halves": hs})
                p.copy_(p0)
                m, se, sesh, _ = summarize(xs["full"] - xs["rest"])
                rows[k].update(dL_full_minus_rest=m, dL_full_minus_rest_se=se, dL_full_minus_rest_se_split=sesh)
                log({"event": "block", **{kk: v for kk, v in rows[k].items() if not kk.endswith("halves")},
                     "sec": round(time.time() - t0)})
        for r in rows.values():
            r["L0"] = L0

    # ── verdict ──
    def se2(r, key):
        return 2 * max(r[f"{key}_se"], r[f"{key}_se_split"])
    for r in rows.values():
        if a.skip_loss:
            continue
        tn, tr_ = r["tstar_null"], r["tstar_rest"]
        null_over = (tn is not None and tn < 0.5) and (r["dL_null"] > se2(r, "dL_null")
                                                         or r["dL_full_minus_rest"] > se2(r, "dL_full_minus_rest"))
        rest_ok = (tr_ is None or tr_ >= 0.5) or r["dL_rest"] <= 0
        r["issue"] = bool(null_over and rest_ok)
        r["null_overshoot"] = bool(null_over)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "scripts/diag/dside_ridge_onestep.py"],
                           capture_output=True, text=True).stdout.strip()
    meta = dict(ckpt=a.ckpt, step=step_T, lr=lr, delta=delta, grad=a.grad, grad_l2_preclip=gnorm,
                joint_all_pairs=None if a.skip_loss else joint, null_rel=a.null_rel, n_docs=nd,
                ntok=int(ntok_doc.sum()), n_ctx=a.n_ctx, ntok_ctx=ntok_ctx, args=vars(a), git_commit=commit,
                source_dirty=bool(dirty), sec=round(time.time() - t0))
    with open(os.path.join(a.out_dir, "rows.jsonl"), "w") as fh:
        fh.write(json.dumps({"meta": meta}) + "\n")
        for r in rows.values():
            fh.write(json.dumps(r) + "\n")
    log({"event": "done", **meta})


if __name__ == "__main__":
    main()

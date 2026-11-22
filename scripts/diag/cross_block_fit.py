"""Do cross-module OUTPUT-side (B factor, long side) metrics fit the gradient second moment better than separate ones?

TRUTH. As scripts/diag/dside_kl_fit.py's T_B (one-sided estimator target, C = I): for a GROUP of modules of one layer
whose B factors share the r columns, stack the factor gradients along the output dim,
    g = [g_B,m1; g_B,m2; ...]  (Σ d_out x r),     T = E[g gᵀ]/r  (B128 step gradient, frozen checkpoint),
estimated from M microbatch gradients by dside_kl_fit.ustat_T; damped T̃ = T/λ_max + δI over the stacked matrix.
Groups: qkv = q, k, v (2048 + 512 + 512 = 3072) and gu = gate, up (8192 + 8192 = 16384), layers 3 and 11.

METRICS M (KL(T̃‖M) at the best scale; block-diagonal metrics get a free scale PER BLOCK, closed form
nlalib.spd.gaussian_kl_block_scaled, since the recipe's per-module rule fixes each module's step norm):
  sep        blockdiag(T̃_bb): the exact separate truths (oracle-separate, the best any per-module metric can do)
  sep_nys    blockdiag(nys_b): the checkpoint's separate Nystrom metrics (what the recipe applies)
  sep_orc    blockdiag(orc256(T̃_bb)): separate diag + rank-256 oracles
  diag       diag(T̃)
  orc{k}     stacked diag + rank-k fit to T̃ (structure_kl.lowrank): what a fused Nystrom could reach
  ch2        (gu) sep plus diag(T̃_gu) in the cross block (per-channel 2 x 2), cross term shrunk by s if needed for SPD
  ch2d       (gu) diag(T̃) plus diag(T̃_gu) cross (per-channel 2 x 2 on top of the diagonal); compare to diag
  gqa        (qkv) sep plus the cross blocks restricted to each GQA group (q heads 4j..4j+3, k head j, v head j)
cross_gain(M) = 1 - KL(T̃‖M)/KL(T̃‖sep).

STEP MEASURES (as dside_step_err): Δ_M = M^-1/2 Ḡ (Ḡ = stacked B128 mean gradient), 1-cos(Δ_M, Δ_T̃); polar_stk =
W msign(W Ḡ) over the stacked matrix (a fused rule), polar_blk = per-module msign of the blocks of W Ḡ (the recipe's
per-module rule with the metric W), each against the same rule with W = T̃^-1/2.

NOISE: split halves (even / odd microbatch) T̃0, T̃1: split_kl = symmetric KL(T̃0, T̃1); and the cross information
I = KL(T̃‖sep) on each half vs the full M: under 1/M noise bias, I_debiased = 2 I(M) - mean I(M/2).

HEADS (--heads, separate table): per module q, k, v (dside_kl_fit's per-module T_B, damped per module), row→head map
from the model config; energy share ‖R - blockdiag_h R‖_F² / ‖R‖_F², R = D^-1/2 T̃ D^-1/2, and KL(T̃‖blockdiag_h T̃)
against KL(T̃‖diag T̃) and KL(T̃‖nys).

Usage: python scripts/diag/cross_block_fit.py --ckpt <ckpt> --acc_out <ceph .pt> --out results/cross_block_fit/stepN.json
       python scripts/diag/cross_block_fit.py --ckpt <ckpt> --acc_in <ceph .pt> --out ...   (rescore only)
       python scripts/diag/cross_block_fit.py --heads 1125=/a.pt,/b.pt --out results/cross_block_fit/heads1125.json
       python scripts/diag/cross_block_fit.py --summarize results/cross_block_fit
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
from dside_kl_fit import merge, mm32, ustat_T  # noqa: E402
from dside_step_err import cos, psd_pow  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402
from metric_vs_truth import _NoStep, run_args, used_dense, used_state  # noqa: E402
from structure_kl import damp, logdet, lowrank  # noqa: E402

from nlalib.polar import msign  # noqa: E402
from nlalib.spd import gaussian_kl_block_scaled, max_pd_step  # noqa: E402

GROUPS = {"qkv": ("q_proj", "k_proj", "v_proj"), "gu": ("gate_proj", "up_proj")}
HEAD_KS = (32, 64, 256)  # ranks of the head-block + low-rank oracle
SHRINK = 0.95          # cross term scaled to SHRINK x the PD boundary when the full term is not PD


# ── scoring (CPU-testable) ─────────────────────────────────────────────────────

def blocks_of(X, sizes):
    o, out = 0, []
    for d in sizes:
        out.append(X[o:o + d, o:o + d])
        o += d
    return out


def offdiag(X, sizes):
    return X - torch.block_diag(*blocks_of(X, sizes))


def with_cross(A, C):
    """A + s C, s = 1 if PD else SHRINK x the PD boundary; returns (matrix, s)."""
    smax = max_pd_step(A, C)
    s = 1.0 if smax > 1.0 else SHRINK * smax
    return A + s * C, s


def gqa_mask(sizes, head_dim, n_rep):
    """Cross-block mask (stacked q, k, v): q head h ↔ kv head h // n_rep, k head j ↔ v head j; within-module blocks 0."""
    dq, dk, dv = sizes
    hq = torch.arange(dq) // head_dim // n_rep          # kv group of each q row
    hk = torch.arange(dk) // head_dim
    hv = torch.arange(dv) // head_dim
    g = torch.cat([hq, hk, hv])
    mod = torch.cat([torch.zeros(dq), torch.ones(dk), 2 * torch.ones(dv)]).long()
    return (g[:, None] == g[None, :]) & (mod[:, None] != mod[None, :])


def block_scaled_metric(blocks, Tt):
    """blockdiag(c_b S_b) at the KL-optimal per-block scales (for the step measures)."""
    o, out = 0, []
    for S in blocks:
        d = S.shape[0]
        c = torch.linalg.solve(S, Tt[o:o + d, o:o + d]).diagonal().sum() / d
        out.append(c * S)
        o += d
    return torch.block_diag(*out)


def step_measures(Tt, Gbar, sizes, mets):
    """1-cos of M^-1/2 Ḡ and of the stacked / per-block polar steps against T̃'s, per metric."""
    WT = psd_pow(Tt, -0.5)

    def pol_blk(W):
        X = W @ Gbar
        return W @ torch.cat([msign(b) for b in torch.split(X, list(sizes), 0)], 0)
    ref = (WT @ Gbar, WT @ msign(WT @ Gbar), pol_blk(WT))
    out = {}
    for n, M in mets.items():
        W = psd_pow(M, -0.5)
        out[n] = dict(lin=1 - cos(W @ Gbar, ref[0]), polar_stk=1 - cos(W @ msign(W @ Gbar), ref[1]),
                      polar_blk=1 - cos(pol_blk(W), ref[2]))
    return out


def score_group(T, sizes, delta, nys=None, ks=(256,), kind="", T0=None, T1=None, Gbar=None, head_dim=64, n_rep=4):
    """T: undamped float64 stacked truth; nys: list of (D, U, K) per block (or None). Returns a dict of KL / gains."""
    Tt = damp(T, delta)
    ldT = logdet(Tt)
    B = blocks_of(Tt, sizes)
    kl = {"self": kl_best_scale(Tt, Tt, ldT), "sep": gaussian_kl_block_scaled(Tt, B, sizes, ldT),
          "diag": kl_best_scale(Tt, torch.diag(Tt.diagonal()), ldT),
          "sep_orc": None}
    OB = [lowrank(b, 256) for b in B]
    kl["sep_orc"] = gaussian_kl_block_scaled(Tt, OB, sizes, ldT)
    mets = {"T": Tt, "sep": torch.block_diag(*B), "diag": torch.diag(Tt.diagonal()), "sep_orc": block_scaled_metric(OB, Tt)}
    if nys is not None:
        NB = [used_dense(*x) for x in nys]
        kl["sep_nys"] = gaussian_kl_block_scaled(Tt, NB, sizes, ldT)
        mets["sep_nys"] = block_scaled_metric(NB, Tt)
    for k in ks:
        mets[f"orc{k}"] = lowrank(Tt, k)
        kl[f"orc{k}"] = kl_best_scale(Tt, mets[f"orc{k}"], ldT)
    shrink = {}
    if kind == "gu":
        d = sizes[0]
        c = torch.diagonal(Tt[:d, d:])
        C = torch.zeros_like(Tt)
        C[torch.arange(d), d + torch.arange(d)] = c
        C = C + C.T
        mets["ch2"], shrink["ch2"] = with_cross(mets["sep"], C)
        mets["ch2d"], shrink["ch2d"] = with_cross(mets["diag"], C)
        kl["ch2"] = kl_best_scale(Tt, mets["ch2"], ldT)
        kl["ch2d"] = kl_best_scale(Tt, mets["ch2d"], ldT)
        rho = c / (Tt.diagonal()[:d] * Tt.diagonal()[d:]).sqrt()
        extra = dict(chan_corr_absmed=rho.abs().median().item(), chan_corr_abs90=rho.abs().quantile(0.9).item())
    elif kind == "qkv":
        mask = gqa_mask(sizes, head_dim, n_rep).to(Tt.device)
        mets["gqa"], shrink["gqa"] = with_cross(mets["sep"], offdiag(Tt, sizes) * mask)
        kl["gqa"] = kl_best_scale(Tt, mets["gqa"], ldT)
        R = Tt / (Tt.diagonal()[:, None] * Tt.diagonal()[None, :]).sqrt()
        Ro = offdiag(R, sizes)
        extra = dict(cross_energy=(Ro.square().sum() / R.square().sum()).item(),
                     cross_energy_in_gqa=((Ro * mask).square().sum() / Ro.square().sum()).item())
    else:
        extra = {}
    out = dict(d=Tt.shape[0], sizes=list(sizes), kl=kl, shrink=shrink, **extra)
    out["cross_gain"] = {n: (1 - v / kl["sep"]) if kl["sep"] > 0 else float("nan") for n, v in kl.items()
                         if n not in ("self", "sep")}
    if Gbar is not None:
        out["stepm"] = step_measures(Tt, Gbar, sizes, {n: m for n, m in mets.items() if n != "T"})
    if T0 is not None:
        A0, A1 = damp(T0, delta), damp(T1, delta)
        l0, l1 = logdet(A0), logdet(A1)
        out["split_kl"] = 0.5 * (kl_best_scale(A0, A1, l1) + kl_best_scale(A1, A0, l0))
        out["sep_half"] = [gaussian_kl_block_scaled(A, blocks_of(A, sizes), sizes, l) for A, l in ((A0, l0), (A1, l1))]
        out["sep_debiased"] = 2 * kl["sep"] - sum(out["sep_half"]) / 2
        out["orc_half"] = {f"orc{k}": [kl_best_scale(A, lowrank(A, k), l) for A, l in ((A0, l0), (A1, l1))] for k in ks}
    return out


def head_scores(T, delta, head_dim, nys=None, halves=None):
    """Per-module output-side T (undamped float64): head-block-diagonal fit vs diag and full."""
    Tt = damp(T, delta)
    ldT = logdet(Tt)
    d = Tt.shape[0]
    nh = d // head_dim
    assert nh * head_dim == d, (d, head_dim)
    hb = blocks_of(Tt, [head_dim] * nh)
    R = Tt / (Tt.diagonal()[:, None] * Tt.diagonal()[None, :]).sqrt()
    Ro = offdiag(R, [head_dim] * nh)
    out = dict(d=d, heads=nh, cross_head_energy=(Ro.square().sum() / R.square().sum()).item(),
               cross_head_energy_offdiag=(Ro.square().sum() / (R - torch.diag(R.diagonal())).square().sum()).item(),
               kl_head=gaussian_kl_block_scaled(Tt, hb, [head_dim] * nh, ldT),
               kl_head_1scale=kl_best_scale(Tt, torch.block_diag(*hb), ldT),
               kl_diag=kl_best_scale(Tt, torch.diag(Tt.diagonal()), ldT),
               kl_orc256=kl_best_scale(Tt, lowrank(Tt, 256), ldT))
    # head-block base + rank-k correction in head-block-whitened coordinates (structure_kl.lowrank with base)
    hp = [psd_pow(b, 0.5) for b in hb]
    base = (torch.block_diag(*hp), torch.block_diag(*[psd_pow(b, -0.5) for b in hb]))
    for k in HEAD_KS:
        out[f"kl_head_r{k}"] = kl_best_scale(Tt, lowrank(Tt, k, base), ldT)
    if nys is not None:
        out["kl_nys"] = kl_best_scale(Tt, used_dense(*nys), ldT)
    out["closed_head"] = 1 - out["kl_head_1scale"] / out["kl_diag"]
    if halves is not None:     # 1/M noise bias of KL(T̃‖blockdiag_h): halves (M/2) vs full M
        kh = []
        for X in halves:
            Xt = damp(X, delta)
            kh.append(gaussian_kl_block_scaled(Xt, blocks_of(Xt, [head_dim] * nh), [head_dim] * nh, logdet(Xt)))
        out["kl_head_half"] = kh
        out["kl_head_debiased"] = 2 * out["kl_head"] - sum(kh) / 2
    return out


# ── GPU pass ───────────────────────────────────────────────────────────────────

def gpu_pass(a, t0, spec=None, keep_gram=0, tap=None, keep_store=False, draw_cb=None):
    """Gather stacked factor-gradient second moments. spec: {group name: [(layer, module, side), ...]} (side "B": the
    member contributes g_B (d_out x r); side "A": g_Aᵀ (d_in x r)); default = GROUPS' B sides at a.layers, keyed
    "L|g". keep_gram > 0: also store each member's per-microbatch Gram K[i, i'] = <g_i, g_i'> over the first keep_gram
    microbatches (bf16 store, fp32 product), for rotation-invariant dependence measures (cross_layer_fit.rv).
    tap(i, side, z, e): called per member and microbatch with the token-level input z of the lora_A / lora_B Linear and
    the gradient e at its output (fp32, tokens x features), for token-level statistics (cross_layer_structure);
    tap.bind({(i, side): (group, layer, module)}), if defined, is called once before the pass.
    keep_store (with keep_gram): also return the per-microbatch stacked gradients pay["store"][group] (GPU, bf16,
    keep_gram x Σd x r; never saved) and the members' factors pay["factors"][i] = (A, B) (fp32).
    draw_cb(n, opt, used): called after each B128 draw n while .grad holds that draw's gradient (opt.pairs index
    order; used = used_state of the spec members); its last return value is pay["draw_cb"] (teon_static)."""
    from datasets import load_from_disk
    from torch.utils.data import DataLoader

    from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
    from lora_playground.data import PackingCollator
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer
    from lora_playground.training_kernel import run_one_train_step
    from lora_playground.utils import collect_lora_pairs_named

    dev = torch.device("cuda")
    assert not (keep_store and getattr(a, "acc_out", "")), "keep_store payloads are GPU-only, never saved"
    ra, cmd = run_args(a.ckpt)
    assert ra.precond == "one-sided" and not ra.cw_center_stats, (ra.precond, ra.cw_center_stats)
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare, model = peft.bare_model, peft.train_model
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    named = collect_lora_pairs_named(bare, "default")
    assert all(n[0] is p[0] for n, p in zip(named, opt.pairs)) and len(named) == len(opt.pairs)
    if spec is None:
        spec = {f"{L}|{g}": [(L, m, "B") for m in mods] for L in [int(x) for x in a.layers.split(",")]
                for g, mods in GROUPS.items()}
    where = {}
    for i, (_, _, name) in enumerate(named):
        m = re.search(r"layers\.(\d+)\..*?(\w+_proj)", name)
        if m:
            where[(int(m.group(1)), m.group(2))] = i
    groups = {gk: [(where[(L, mod)], side) for L, mod, side in mem] for gk, mem in spec.items()}
    if tap is not None and hasattr(tap, "bind"):      # tap learns which (pair index, side) is which spec member
        tap.bind({(where[(L, mod)], side): (gk, L, mod) for gk, mem in spec.items() for L, mod, side in mem})
    ck = read_checkpoint(a.ckpt)
    apply_checkpoint(ck, bare_model=bare, optimizer=opt)
    del ck
    step_T = int(opt.pair_state[0]["step"])
    idx = sorted({i for v in groups.values() for i, _ in v})
    used = used_state(opt, idx)
    cfg = bare.config
    heads = dict(head_dim=getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads),
                 num_heads=cfg.num_attention_heads, num_kv_heads=cfg.num_key_value_heads)
    print(json.dumps({"event": "loaded", "step": step_T, "heads": heads, "sec": time.time() - t0}), flush=True)

    accum, rows_per = ra.grad_accum_steps, ra.batch_size * ra.grad_accum_steps
    ds = load_from_disk(os.path.join(ra.data_dir, "train"))
    n_rows = a.n_draws * rows_per
    start = min(a.data_offset, len(ds) - n_rows)
    ds = ds.select(range(start, start + n_rows))
    dl = DataLoader(ds, batch_size=ra.batch_size, shuffle=False, num_workers=2, drop_last=True,
                    collate_fn=PackingCollator(seq_length=ra.max_seq_length, mask_dtype=torch.bfloat16))
    it = iter(dl)
    model.train()

    # Per-microbatch member gradients from hooks: lora_B: z_t = A x_t (input), δ_t = ∂L/∂(B z_t), g_B,i = Σ_t δ_t z_tᵀ
    # (d_out x r); lora_A: x_t (input), e_t = ∂L/∂(A x_t), g_A,iᵀ = Σ_t x_t e_tᵀ (d_in x r). A group's stacked g_i is
    # formed once all its members' gradients of the same microbatch have arrived.
    by_w = {id(m.weight): m for m in bare.modules() if isinstance(m, torch.nn.Linear)}
    acc, buf, cnt, member, store = {}, {}, {}, {}, {}
    pdim = lambda i, s: opt.pairs[i][1].shape[0] if s == "B" else opt.pairs[i][0].shape[1]
    for gk, mem in groups.items():
        d = sum(pdim(i, s) for i, s in mem)
        r = opt.pairs[mem[0][0]][1].shape[1]
        for h in (0, 1):
            acc[(gk, f"H{h}")] = torch.zeros(d, d, device=dev)
            acc[(gk, f"S{h}")] = torch.zeros(d, r, device=dev)
        if keep_gram:
            store[gk] = torch.empty(keep_gram, d, r, device=dev, dtype=torch.bfloat16)
        buf[gk], cnt[gk] = {}, 0
        for j, key in enumerate(mem):
            assert key not in member, (key, "member in two groups")
            member[key] = (gk, j)

    def arrive(key, G):
        gk, j = member[key]
        assert j not in buf[gk], (gk, j, "member arrived twice in one microbatch")
        buf[gk][j] = G
        if len(buf[gk]) == len(groups[gk]):
            G = torch.cat([buf[gk][jj] for jj in range(len(groups[gk]))], 0)
            h = cnt[gk] % 2
            acc[(gk, f"H{h}")].add_(mm32(G, G.T))
            acc[(gk, f"S{h}")].add_(G)
            if keep_gram and cnt[gk] < keep_gram:
                store[gk][cnt[gk]].copy_(G)
            cnt[gk] += 1
            buf[gk] = {}

    handles = []
    for i, side in member:
        mod = by_w[id(opt.pairs[i][1 if side == "B" else 0])]   # the lora_B / lora_A Linear

        def fwd(m, inp, out, i=i, side=side):
            z = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            if out.requires_grad:
                def bwd(g, z=z, i=i, side=side):
                    e = g.detach().reshape(-1, g.shape[-1]).float()
                    if tap is not None:
                        tap(i, side, z, e)
                    arrive((i, side), mm32(e.T, z) if side == "B" else mm32(z.T, e))
                out.register_hook(bwd)
        handles.append(mod.register_forward_hook(fwd))

    lora = [p for A, B in opt.pairs for p in (A, B)]
    nostep = _NoStep(lora)
    hook_relerr = None
    for n in range(a.n_draws):
        _, _, it, _ = run_one_train_step(model, nostep, it, dl, grad_accum_steps=accum, max_grad_norm=None, device=dev)
        if draw_cb is not None:
            cb_out = draw_cb(n, opt, used)
        if n == 0:
            with torch.no_grad():
                errs = []
                for gk, mem in groups.items():
                    S = acc[(gk, "S0")] + acc[(gk, "S1")]
                    G = torch.cat([opt.pairs[i][1].grad.float() if s == "B" else opt.pairs[i][0].grad.float().T
                                   for i, s in mem], 0)
                    errs.append(((S - G).norm() / G.norm()).item())
                hook_relerr = max(errs)
                assert hook_relerr < 1e-3, hook_relerr
        if n == 0 or (n + 1) % 4 == 0:
            print(json.dumps({"event": "draw", "n": n + 1, "hook_relerr": hook_relerr, "sec": time.time() - t0}),
                  flush=True)
    for hd in handles:
        hd.remove()
    ms = set(cnt.values())
    assert len(ms) == 1, cnt
    meta = dict(step=step_T, N=a.n_draws, M=ms.pop(), accum=accum, hook_relerr=hook_relerr, data_start=start,
                delta=float(ra.precond_delta), lora_r=ra.lora_r, command=cmd, heads=heads,
                groups={gk: [i for i, _ in mem] for gk, mem in groups.items()},
                members={gk: [[L, mod, side, i, pdim(i, side)] for (L, mod, side), (i, _) in zip(spec[gk], groups[gk])]
                         for gk in groups})
    pay = dict(meta=meta, acc={f"{gk}|{k}": v.cpu() for (gk, k), v in acc.items()},
               draw_cb=cb_out if draw_cb is not None else None,
               used={f"{i}|{s}": tuple(used[(i, s)][:3]) for i, s in member})
    if keep_gram:      # per-member Gram over the stored microbatches: K_m = X_m X_mᵀ, X_m = vec of the member's rows
        n_keep = min(keep_gram, meta["M"])
        pay["gram"] = {}
        for gk, mem in groups.items():
            o = 0
            for L, mod, side, i, d in meta["members"][gk]:
                X = store[gk][:n_keep, o:o + d].reshape(n_keep, -1).float()
                pay["gram"][f"{gk}|{L}|{mod}|{side}"] = mm32(X, X.T).cpu()
                o += d
                del X
        meta["n_gram"] = n_keep
        if keep_store:
            pay["store"] = {gk: store[gk][:n_keep] for gk in groups}
            pay["factors"] = {i: (opt.pairs[i][0].detach().float().clone(), opt.pairs[i][1].detach().float().clone())
                              for i, _ in member}
        else:
            store.clear()
    if a.acc_out:
        os.makedirs(os.path.dirname(a.acc_out), exist_ok=True)
        torch.save(pay, a.acc_out)
    del model, bare, peft, opt
    torch.cuda.empty_cache()
    return pay


def check_against(pay, ref_files, dev):
    """Diagonal blocks of the stacked H must reproduce dside_kl_fit's per-module HB on the same data rows."""
    ref = merge([torch.load(f, weights_only=False, mmap=True) for f in ref_files.split(",")])
    worst = 0.0
    for key, ids in pay["meta"]["groups"].items():
        for h in (0, 1):
            H = pay["acc"][f"{key}|H{h}"].to(dev)
            o = 0
            for i in ids:
                R = ref["acc"][f"{i}|HB{h}"].to(dev).float()
                d = R.shape[0]
                worst = max(worst, ((H[o:o + d, o:o + d] - R).norm() / R.norm()).item())
                o += d
    return worst


def score(pay, a, t0):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = pay["meta"]
    M, accum, r, delta = meta["M"], meta["accum"], meta["lora_r"], meta["delta"]
    m0, m1 = (M + 1) // 2, M // 2
    hd = meta["heads"]
    rows = []
    relerr = check_against(pay, a.check_ref, dev) if a.check_ref else None
    print(json.dumps({"event": "check", "diag_block_vs_dside_relerr": relerr}), flush=True)
    for key, ids in sorted(meta["groups"].items(), key=lambda x: (x[0].split("|")[1], int(x[0].split("|")[0]))):
        L, g = key.split("|")
        if (a.groups and g not in a.groups.split(",")) or int(L) not in [int(x) for x in a.layers.split(",")]:
            continue
        tq = time.time()
        get = lambda k: pay["acc"][f"{key}|{k}"].to(dev).double()
        H0, H1, S0, S1 = get("H0"), get("H1"), get("S0").T, get("S1").T
        T0, T1 = ustat_T(H0, S0, m0, accum, r), ustat_T(H1, S1, m1, accum, r)
        T = ustat_T(H0 + H1, S0 + S1, M, accum, r)
        Gbar = accum * (S0 + S1).T / M
        del H0, H1
        nys = [tuple(None if x is None else x.to(dev).double() for x in pay["used"][f"{i}|B"]) for i in ids]
        sizes = [x[0].shape[0] for x in nys]
        ks = (256, 768) if g == "qkv" else (256, 512)
        row = dict(layer=int(L), group=g, step=meta["step"], M=M)
        row.update(score_group(T, sizes, delta, nys, ks, g, T0 if not a.no_split else None, T1, Gbar,
                               head_dim=hd["head_dim"], n_rep=hd["num_heads"] // hd["num_kv_heads"]))
        row["sec"] = round(time.time() - tq, 1)
        rows.append(row)
        print(json.dumps(row), flush=True)
        del T, T0, T1
        torch.cuda.empty_cache()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), meta={k: v for k, v in meta.items()}, diag_block_relerr=relerr, git_commit=commit,
                   seconds=time.time() - t0, rows=rows), open(a.out, "w"), indent=1)


def heads_pass(a):
    """Head block-diagonality of per-module q, k, v output-side truths from dside_kl_fit accumulators."""
    from transformers import AutoConfig
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    step, files = a.heads.split("=", 1)
    pay = merge([torch.load(f, weights_only=False, mmap=True) for f in files.split(",")])
    meta = pay["meta"]
    cmd = meta["command"]
    model_name = re.search(r"--model_name[ =](\S+)", cmd).group(1)
    cfg = AutoConfig.from_pretrained(model_name)
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    nq, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    M, accum, r, delta = meta["M"], meta["accum"], meta["lora_r"], meta["delta"]
    rows = []
    for i, (L, mod) in sorted(((int(k), v) for k, v in meta["names"].items())):
        # output side of q, k, v (rows of B: head-major, HF view(.., n_heads, head_dim)); input side of o (columns of A:
        # the concatenated head outputs, HF attn_output.transpose(1, 2).reshape(.., n_heads * head_dim))
        side = {"q_proj": "B", "k_proj": "B", "v_proj": "B", "o_proj": "A"}.get(mod)
        if side is None:
            continue
        get = lambda k: pay["acc"][f"{i}|{k}"].to(dev).double()
        tr = (lambda X: X.T) if side == "B" else (lambda X: X)
        T = ustat_T(get(f"H{side}0") + get(f"H{side}1"), tr(get(f"S{side}0") + get(f"S{side}1")), M, accum, r)
        halves = [ustat_T(get(f"H{side}{h}"), tr(get(f"S{side}{h}")), (M + 1 - h) // 2, accum, r) for h in (0, 1)]
        nh_cfg = nkv if mod in ("k_proj", "v_proj") else nq
        assert T.shape[0] == nh_cfg * head_dim, (mod, T.shape, nh_cfg, head_dim)
        D, U, K = (None if x is None else x.to(dev).double() for x in pay["used"][f"{i}|{side}"])
        row = dict(step=meta["step"], layer=L, module=mod, side=side, head_dim=head_dim, num_heads=nq,
                   num_kv_heads=nkv, **head_scores(T, delta, head_dim, (D, U, K), halves))
        rows.append(row)
        print(json.dumps(row), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), model=model_name, rows=rows), open(a.out, "w"), indent=1)


# ── summary ────────────────────────────────────────────────────────────────────

def summarize(d):
    L = []
    w = L.append
    w("DEFINITIONS (scripts/diag/cross_block_fit.py). Stacked output-side truth T = E[g gᵀ]/r, g = [g_B of each module "
      "in the group] (Σd_out x r), the B128 factor gradient at the frozen checkpoint (dside_kl_fit.ustat_T over M "
      "microbatches; one-sided C = I); T̃ = T/λ_max + δI (δ = 1e-4) over the stacked matrix. KL = KL(T̃‖M) at M's best "
      "scale, per-block scales free for block-diagonal M (nlalib.spd.gaussian_kl_block_scaled). Metrics: sep = "
      "blockdiag of the exact per-module blocks of T̃ (oracle-separate); sep_nys = blockdiag of the checkpoint's "
      "per-module Nystrom metrics (recipe); sep_orc = blockdiag of per-module diag+rank-256 oracles; diag = diag T̃; "
      "orc{k} = stacked diag + rank-k (structure_kl.lowrank); ch2 = sep + diagonal of the gate-up cross block "
      "(per-channel 2x2), ch2d = diag + the same cross diagonal; gqa = sep + q/k/v cross blocks kept only within each "
      "GQA group (q heads 4j..4j+3 with kv head j). Cross terms shrunk to 0.95 x the PD boundary when not PD (shrink s, "
      "1 = untouched). cross_gain(M) = 1 - KL(M)/KL(sep). Step: 1-cos of M^-1/2 Ḡ vs T̃^-1/2 Ḡ (lin), and of the "
      "polar step W msign(WḠ) over the stack (stk) or per module block (blk). Noise: split = symmetric KL between "
      "even/odd-microbatch halves; sep_db = 2 KL_M(sep) - KL_(M/2)(sep) (1/M bias removed).")
    w("Thresholds stated up front: cross_gain < 0.1 -> cross-block structure carries little; > 0.3 -> worth building.")
    w("Run: mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b128 task_1 (lr 0.20), Llama-3.2-1B r256 OpenMath.")
    files = sorted(glob.glob(os.path.join(d, "step[0-9]*.json")), key=lambda f: int(re.findall(r"\d+", f)[-1]))
    R = [json.load(open(f)) for f in files]
    for r in R:
        m = r["meta"]
        w(f"  step {m['step']}: M = {m['M']} microbatches ({m['N']} B128, rows from {m['data_start']}), hook-sum vs .grad "
          f"{m['hook_relerr']:.1e}, diagonal blocks vs dside_kl_fit HB {r['diag_block_relerr']}, git {r['git_commit'][:8]}")
    w("")
    w("TABLE 1. KL(T̃‖M) in nats per group x layer.")
    cols = ["sep", "sep_nys", "sep_orc", "diag", "orc256", "orc512", "orc768", "ch2", "ch2d", "gqa"]
    w(f"{'step':>5} {'grp':>4} {'L':>3} {'d':>6} | " + " ".join(f"{c:>8}" for c in cols)
      + f" | {'split':>7} {'sep_db':>8} {'shrink':>14}")
    for r in R:
        for x in r["rows"]:
            k = x["kl"]
            w(f"{x['step']:>5} {x['group']:>4} {x['layer']:>3} {x['d']:>6} | "
              + " ".join(f"{k[c]:8.1f}" if c in k else f"{'-':>8}" for c in cols)
              + f" | {x.get('split_kl', float('nan')):7.1f} {x.get('sep_debiased', float('nan')):8.1f} "
              + " ".join(f"{n}={v:.2f}" for n, v in x["shrink"].items()))
    w("")
    w("TABLE 2 (HEADLINE). cross_gain = 1 - KL(M)/KL(sep); step columns: 1-cos(M) / 1-cos(sep) ratio -> gain = 1 - ratio.")
    w(f"{'step':>5} {'grp':>4} {'L':>3} | {'M':>7} {'KL gain':>8} | {'lin gain':>8} {'stk gain':>8} {'blk gain':>8} | "
      f"{'1-cos lin M / sep':>19} {'1-cos blk M / sep':>19}")
    for r in R:
        for x in r["rows"]:
            st_ = x.get("step")
            ms = [m for m in ("orc256", "orc512", "orc768", "ch2", "gqa", "sep_nys", "sep_orc", "diag") if m in x["kl"]]
            sm = x.get("stepm")
            for m in ms:
                ok = sm is not None and m in sm
                g = lambda q: 1 - sm[m][q] / sm["sep"][q] if ok else float("nan")
                tail = (f"{sm[m]['lin']:.2e} / {sm['sep']['lin']:.2e}  {sm[m]['polar_blk']:.2e} / "
                        f"{sm['sep']['polar_blk']:.2e}" if ok else "")
                w(f"{st_:>5} {x['group']:>4} {x['layer']:>3} | {m:>7} {x['cross_gain'][m]:8.3f} | {g('lin'):8.3f} "
                  f"{g('polar_stk'):8.3f} {g('polar_blk'):8.3f} | {tail}")
    w("")
    w("TABLE 3 (noise). split/KL(sep) = noise floor of the cross information; sep_db/sep = share of KL(sep) left after "
      "removing the 1/M bias; orc halves = KL(orc_k) on each half (M/2) vs full M; gu per-channel |corr(g_i, u_i)| median/90%; "
      "qkv cross energy share of the normalized off-diagonal blocks, and the share of it inside GQA groups.")
    for r in R:
        for x in r["rows"]:
            oh = " ".join(f"{k}: {v[0]:.1f}/{v[1]:.1f}->{x['kl'][k]:.1f}" for k, v in x.get("orc_half", {}).items())
            ex = (f"chan|corr| {x['chan_corr_absmed']:.3f}/{x['chan_corr_abs90']:.3f}" if x["group"] == "gu" else
                  f"cross_energy {x['cross_energy']:.3f} in_gqa {x['cross_energy_in_gqa']:.3f}")
            w(f"{x['step']:>5} {x['group']:>4} {x['layer']:>3} | split/sep {x.get('split_kl', float('nan')) / x['kl']['sep']:.3f} "
              f"sep_db/sep {x.get('sep_debiased', float('nan')) / x['kl']['sep']:.3f} | {oh} | {ex}")
    w("")
    hf = sorted(glob.glob(os.path.join(d, "heads*.json")))
    for f in hf:
        H = json.load(open(f))
        x0 = H["rows"][0]
        w(f"TABLE 4 (heads, per module, step {x0['step']}). {H['model']}: head_dim {x0['head_dim']}, "
          f"{x0['num_heads']} q heads, {x0['num_kv_heads']} kv heads (model config); rows of B ordered head-major "
          "(HF view(.., n_heads, head_dim)). T̃ = dside_kl_fit's per-module T_B damped per module. "
          "E_x = ‖R - blockdiag_h R‖_F²/‖R‖_F², R = D^-1/2 T̃ D^-1/2 (E_x off = same over the off-diagonal of R only); "
          "KL head = KL(T̃‖blockdiag_h T̃) at one scale (head-block oracle, 64·d numbers); KL orc = diag + rank-256 oracle (structure_kl.lowrank, 256·d numbers); closed_head = 1 - KL head/KL diag; closed_nys likewise for nys; "
          "full T closes 1 by definition.")
        w(f"{'L':>3} {'mod':>4} {'d':>5} {'h':>3} | {'E_x':>6} {'E_x off':>8} | {'KL diag':>8} {'KL head':>8} {'KL nys':>8} {'KL orc':>8} | "
          f"{'cl_head':>7} {'cl_nys':>7} {'cl_orc':>7} | {'KLhead M/2':>11} {'KLhead db':>9} {'cl_head db':>10}")
        for x in H["rows"]:
            w(f"{x['layer']:>3} {x['module'][0] + x.get('side', 'B'):>4} {x['d']:>5} {x['heads']:>3} | {x['cross_head_energy']:6.3f} "
              f"{x['cross_head_energy_offdiag']:8.3f} | {x['kl_diag']:8.1f} {x['kl_head_1scale']:8.1f} {x['kl_nys']:8.1f} {x['kl_orc256']:8.1f} | "
              f"{x['closed_head']:7.3f} {1 - x['kl_nys'] / x['kl_diag']:7.3f} {1 - x['kl_orc256'] / x['kl_diag']:7.3f} | "
              f"{sum(x['kl_head_half']) / 2:11.1f} {x['kl_head_debiased']:9.1f} "
              f"{1 - x['kl_head_debiased'] / x['kl_diag']:10.3f}")
        w("")
        w("TABLE 4b (same matrices). KL(T̃‖M) in nats for metrics of increasing size; params/row = numbers stored per "
          "row of B: diag 1, head-block 64 (= head_dim), diag+rank-k k+1, head-block+rank-k 64+k. head+r{k} = "
          "blockdiag_h(T̃)^1/2 (I + rank-k KL correction) blockdiag_h(T̃)^1/2 (structure_kl.lowrank with that base).")
        w(f"{'L':>3} {'mod':>4} | {'diag(1)':>8} {'head(64)':>9} {'orc256(257)':>12} | "
          + " ".join(f"{'head+r'+str(k)+'('+str(64 + k)+')':>16}" for k in HEAD_KS))
        for x in H["rows"]:
            w(f"{x['layer']:>3} {x['module'][0] + x.get('side', 'B'):>4} | {x['kl_diag']:8.1f} {x['kl_head_1scale']:9.1f} {x['kl_orc256']:12.1f} | "
              + " ".join(f"{x.get('kl_head_r' + str(k), float('nan')):16.1f}" for k in HEAD_KS))
        w("")
    notes = os.path.join(d, "notes.txt")
    if os.path.exists(notes):
        L += ["NOTES", open(notes).read()]
    open(os.path.join(d, "summary.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--layers", default="3,11")
    ap.add_argument("--n_draws", type=int, default=48)
    ap.add_argument("--data_offset", type=int, default=300_000)
    ap.add_argument("--acc_out", default="")
    ap.add_argument("--acc_in", default="")
    ap.add_argument("--check_ref", default="", help="dside_kl_fit accumulators on the same rows (comma list)")
    ap.add_argument("--groups", default="", help="score only these groups (qkv,gu)")
    ap.add_argument("--no_split", action="store_true")
    ap.add_argument("--no_score", action="store_true")
    ap.add_argument("--heads", default="", help="step=/a.pt,/b.pt: per-module head table from dside_kl_fit accumulators")
    ap.add_argument("--out")
    ap.add_argument("--summarize", default="")
    a = ap.parse_args()
    if a.summarize:
        return summarize(a.summarize)
    if a.heads:
        return heads_pass(a)
    t0 = time.time()
    pay = torch.load(a.acc_in, weights_only=False, mmap=True) if a.acc_in else gpu_pass(a, t0)
    if not a.no_score:
        score(pay, a, t0)


if __name__ == "__main__":
    main()

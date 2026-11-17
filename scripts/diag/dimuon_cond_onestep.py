"""One-step quadratic decomposition of DiMuon's diagonal conditioning vs factorwise Muon at one frozen state.

At a checkpoint, from the stored per-factor momentum M only (no fresh gradient), build for every LoRA pair the factor
directions of lora_playground/cond_decomp.py (muon, L_only, R_only, d_only, r_only, dimuon; each factor unit
Frobenius, Polar Express from the vendored DiMuon). With --fresh_dirs, also the optimizer's actual step for some of
them (<dir>@new: conditioners from the stored M, polar of the conditioned beta M + (1 - beta) g with g one fresh,
clipped production-batch gradient). Two pair weightings for the joint (all-pairs) step:
  opt   every factor unit Frobenius (DiMuon's per-factor normalisation; the global scale is free)
  pair  each pair rescaled to merged Frobenius norm ||s (B D_A + D_B A)||_F = 1
and the joint step is then rescaled to total merged Frobenius norm 1 (sum over pairs), so g1 = alignment a and
h = curvature c directly.

Measured (cond_decomp docstring for the algebra):
  g1 = <ḡ, Δ> from factor gradients of the held-out mean loss over --n_g batches (two halves kept for split-half),
  b  = s <ḡ_W, D_B D_A> from the dense base-weight gradients (the factor-path bilinear term),
  h  = Δᵀ G Δ, G the token-mean Gauss-Newton matrix over --n_ctx held-out sequences (fp32 JVP, TF32 off, math SDPA),
  outlier split: per factor the top 1% d-side coordinates by momentum energy (A: columns, B: rows); g1 and h of the
      step restricted to outlier coordinates vs the rest, plus the GN cross term (h = h_oo + h_bb + 2 h_ob),
  per pair: a_i, c_i, g1_i²/(2 h_i) with h_i from --n_ctx_pair sequences (tangent on that pair only),
  line search: held-out loss along A - t w D_A, B - t w D_B on --n_loss batches (fp32, TF32 off) at
      t = t* x {grid}, t* = g1/(h + 2b); the factor gradients of those same batches are also collected so the
      quadratic prediction can be compared on the batches the line search uses.
"""
import argparse
import gc
import json
import os
import re
import subprocess
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

from lora_playground.branch_curvature import make_logits_fn
from lora_playground.checkpoint import load_optimizer_payload
from lora_playground.cond_decomp import (DIRECTIONS, bilinear, factor_direction, first_order, gn_terms, kfac_tilde,
                                         kl_fit, _damped_pow,
                                         snr_per_coord,
                                         merged_inner, outlier_index, r_side_direction, r_side_ops, side_direction,
                                         two_side_direction,
                                         split_outlier, sym_pow)
from lora_playground.data import PackingCollator
from lora_playground.training_kernel import build_peft_model
from lora_playground.utils import collect_lora_pairs_named

# K-FAC d-side directions: (dense?, a, b) in A: D = msign(M S̃^-a) S̃^-b, B: D = S̃^-b msign(S̃^-a M); r side free
KDIRS = {"diagK_q": (False, 0.25, 0.25), "denseK_q": (True, 0.25, 0.25), "diagK_h": (False, 0.5, 0.5),
         "denseK_h": (True, 0.5, 0.5), "toner": (True, 0.5, 0.125)}
# SNR-weighted d-side directions (noise test only): name -> (basis, a, b, fmode, B). A: D = msign(G Pa) Pb, B mirrored,
# eig basis (S̃ = V diag λ Vᵀ): Pa = V λ^-a Vᵀ (identity if a = 0), Pb = V diag(λ^-b f) Vᵀ; coord basis: diagonal with
# λ = diag S̃. f = s/(1+s), s = cond_decomp.snr_per_coord from the WEIGHT draws (--snr_draws_file), scaled by B/16;
# fmode "one": f = 1; "shuf": f permuted across directions within the module (seeded per pair and side).
SNRDIRS = {}
for _b, (_basis, _a, _bb) in {"snrE_q": ("eig", 0.25, 0.25), "snrE_h": ("eig", 0.5, 0.5), "wiener": ("eig", 0.0, 1.0),
                              "snrD_q": ("coord", 0.25, 0.25), "snrD_h": ("coord", 0.5, 0.5)}.items():
    SNRDIRS[_b] = (_basis, _a, _bb, "snr", 16)
    SNRDIRS[_b + "_shuf"] = (_basis, _a, _bb, "shuf", 16)
    for _B in (64, 128):
        SNRDIRS[f"{_b}_B{_B}"] = (_basis, _a, _bb, "snr", _B)
SNRDIRS["wiener_f1"] = ("eig", 0.0, 1.0, "one", 16)
RDIRS = ("r_colnorm", "r_diagK", "r_gram", "r_scalar")   # DiMuon d side + an r-side operator (cond_decomp.r_side_ops)
IN_GROUP = {"q_proj": "attn", "k_proj": "attn", "v_proj": "attn", "o_proj": "o", "gate_proj": "mlp", "up_proj": "mlp",
            "down_proj": "down"}


def log(d):
    print(json.dumps(d), flush=True)


def ckpt_cfg(ckpt):
    cmd = json.load(open(os.path.join(ckpt, "meta.json")))["cfg_snapshot"]["command"]
    get = lambda k: re.search(rf"--{k} (\S+)", cmd).group(1)
    return dict(command=cmd, model_name=get("model_name"), data_dir=get("data_dir"), optimizer=get("optimizer"),
                lora_r=int(get("lora_r")), lora_alpha=int(get("lora_alpha")), max_seq_length=int(get("max_seq_length")),
                batch_size=int(get("batch_size")), grad_accum_steps=int(get("grad_accum_steps")), lr=float(get("lr")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n_g", type=int, default=64, help="held-out batches (of batch_size*grad_accum seqs) for ḡ")
    ap.add_argument("--n_loss", type=int, default=4, help="held-out batches for the line search")
    ap.add_argument("--n_ctx", type=int, default=16, help="held-out sequences for the joint GN forms")
    ap.add_argument("--n_ctx_pair", type=int, default=4, help="sequences for the per-pair GN forms (0 = skip)")
    ap.add_argument("--pair_limit", type=int, default=0, help="per-pair GN on the first N pairs only (0 = all)")
    ap.add_argument("--grid", default="0.25,0.5,1,1.5,2,3", help="line-search t / t*")
    ap.add_argument("--directions", default=",".join(DIRECTIONS))
    ap.add_argument("--fresh_dirs", default="muon,d_only,dimuon",
                    help="also these directions as the optimizer's actual step: conditioners from the stored M, polar of "
                         "the conditioned beta M + (1 - beta) g, g one fresh clipped batch gradient (named <dir>@new); "
                         "joint terms and line search only")
    ap.add_argument("--max_grad_norm", type=float, default=1.0, help="train.py's clip, applied to the fresh gradient")
    ap.add_argument("--precision", default="fp32", help="Polar Express working precision")
    ap.add_argument("--outlier_frac", type=float, default=0.01)
    ap.add_argument("--micro_batch", type=int, default=None)
    ap.add_argument("--data_offset", type=int, default=5_000_000)
    ap.add_argument("--norms", default="opt,pair", help="joint pair weightings to run")
    ap.add_argument("--kfac_n", type=int, default=64, help="held-out sequences for the K-FAC S_in, S_out")
    ap.add_argument("--noise_dirs", default="", help="directions for the noise-component curvature test")
    ap.add_argument("--noise_draws", type=int, default=16, help="fresh production-batch gradients for the noise test")
    ap.add_argument("--noise_ctx", type=int, default=8, help="sequences (first of the joint contexts) for noise GN")
    ap.add_argument("--prep", default="", choices=["", "g", "kfac", "draws", "snrstats", "gbatches", "dstats", "wgrads", "klfit", "klfitc",
                             "seqstats"],
                    help="compute one shared input, save it under --shared, and exit")
    ap.add_argument("--shared", default=None, help="dir of shared inputs (g.pt, draws.pt, kfac/); loaded, not recomputed")
    ap.add_argument("--draws_file", default="draws.pt", help="noise-test (evaluation) draws under --shared")
    ap.add_argument("--snr_draws_file", default="draws.pt", help="draws used ONLY to estimate SNR weights")
    ap.add_argument("--fhat_draws_file", default="draws.pt", help="draws used ONLY to estimate the rs_fh* r-side Grams "
                    "(must differ from --draws_file)")
    ap.add_argument("--draw_batch", type=int, default=16, help="prep draws: sequences per draw (production 16)")
    ap.add_argument("--draw_range", default="0:16", help="prep draws: draw indices lo:hi within the block (split a block)")
    ap.add_argument("--draws_block", type=int, default=1, help="prep draws: 1 = rows just before start, 2 = the next "
                    "16-batch block before the K-FAC rows (disjoint)")
    ap.add_argument("--snr_N", type=int, default=1024, help="prep snrstats: total weight draws (block before all others)")
    ap.add_argument("--snr_part", type=int, default=0)
    ap.add_argument("--snr_parts", type=int, default=8)
    ap.add_argument("--snr_stats", default=None, help="dir of snrstats part files: SNR weights from their sufficient "
                    "statistics instead of --snr_draws_file")
    ap.add_argument("--gram_split", action="store_true", help="Gram mode: also the outlier/bulk Grams H_oo, H_bb, H_ob")
    ap.add_argument("--dstats", default="dstats.pt", help="file under --shared with the diagonal d-side statistics")
    ap.add_argument("--noise_gram", action="store_true", help="noise test via per-draw GN / Euclid Grams and per-batch "
                    "g1 (gbatch.pt) so the summary can bootstrap over draws and ḡ batches")
    ap.add_argument("--kfac_labels", default="sampled", choices=["sampled", "true"],
                    help="prep kfac: output-gradient labels (sampled = Fisher/GN factor, true = empirical)")
    ap.add_argument("--kfac_subdir", default="kfac", help="prep kfac: where the eigendecompositions go (under --shared)")
    ap.add_argument("--wg_range", default="0:16", help="prep wgrads: batch indices lo:hi of the 64-batch weight-gradient block")
    ap.add_argument("--kl_layers", default="0:16", help="prep klfit: layer range lo:hi")
    ap.add_argument("--kfac_layers", default="0:1000", help="prep kfac: layer range lo:hi (split to bound memory)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    cfg = ckpt_cfg(a.ckpt)
    dirs_k = [k for k in a.directions.split(",") if k]
    norms = a.norms.split(",")
    noise_k = [k for k in a.noise_dirs.split(",") if k]
    kfac_needed = [k for k in dict.fromkeys(dirs_k + noise_k)
                   if k in KDIRS or k in SNRDIRS or k.startswith("ds_") or k.startswith(("rs_", "pl_", "cx_"))]
    assert not [k for k in dirs_k if k in SNRDIRS], "SNR directions are noise-test only"
    grid = [float(x) for x in a.grid.split(",")]
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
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
    for p in bare.parameters():
        p.requires_grad_(False)
    names = [n for _, _, n in collect_lora_pairs_named(bare, "default")]
    mods = [bare.get_submodule(n.split("[")[0]) for n in names]
    for m in mods:   # fp32 adapters: a t*D step on a bf16 factor would be quantized away
        m.lora_A["default"].float()
        m.lora_B["default"].float()
    trip = collect_lora_pairs_named(bare, "default")
    pairs = [(A, B) for A, B, _ in trip]
    n = len(pairs)
    scal = [float(m.scaling["default"]) for m in mods]
    Ws = [m.base_layer.weight for m in mods]
    A0 = [A.detach().clone() for A, _ in pairs]
    B0 = [B.detach().clone() for _, B in pairs]

    # momentum: DimuonSplit params = [A_0, B_0, A_1, B_1, ...] in collect_lora_pairs order
    payload = load_optimizer_payload(a.ckpt)
    st = payload["pytorch_state"]["state"]
    assert len(st) == 2 * n, (len(st), n)
    MA = [st[2 * i]["momentum"].to(dev).float() for i in range(n)]
    MB = [st[2 * i + 1]["momentum"].to(dev).float() for i in range(n)]
    for i in range(n):
        assert MA[i].shape == A0[i].shape and MB[i].shape == B0[i].shape, names[i]
    step_ckpt = st[0].get("step")
    # top-1% d-side coordinates by momentum energy (needed by the oc_* directions before the main direction pass)
    idxA = [outlier_index(MA[i], "A", a.outlier_frac) for i in range(n)]
    idxB = [outlier_index(MB[i], "B", a.outlier_frac) for i in range(n)]
    del payload, st
    log({"event": "loaded", "n_pairs": n, "optimizer": cfg["optimizer"], "step": step_ckpt, "sec": time.time() - t0})

    # ── data: disjoint held-out slices (train split beyond what the run consumed, as kron_onestep.py) ──
    mb = a.micro_batch or cfg["batch_size"]
    seqs = cfg["batch_size"] * cfg["grad_accum_steps"]
    accum = seqs // mb
    ds = load_from_disk(os.path.join(cfg["data_dir"], "train"))
    fresh_k = [k for k in a.fresh_dirs.split(",") if k]
    n_fresh = 1 if fresh_k else 0
    n_rows = (a.n_g + a.n_loss + 1) * seqs + a.n_ctx + a.n_ctx_pair
    # anchor the slice on a fixed footprint (fresh batch always reserved, up to 64 per-pair rows), so runs that differ
    # only in --fresh_dirs / --n_ctx_pair / --directions see identical g, line-search and context data
    assert a.n_ctx_pair <= 64
    start = min(a.data_offset, len(ds) - ((a.n_g + a.n_loss + 1) * seqs + a.n_ctx + 64))
    ds_full = ds
    KF_ROWS, DRAW_ROWS = 64, 16 * seqs          # fixed reservations before `start` (same data for every shard)
    assert a.kfac_n <= KF_ROWS and a.noise_draws * seqs <= DRAW_ROWS and a.noise_ctx <= a.n_ctx
    ds = ds.select(range(start, start + n_rows))
    coll = PackingCollator(seq_length=cfg["max_seq_length"], mask_dtype=torch.bfloat16)
    # num_workers=0: hundreds of micro-batches are held at once, and worker-shared tensors exhaust the fd limit
    it = iter(DataLoader(ds, batch_size=mb, shuffle=False, num_workers=0, collate_fn=coll))
    g_batches = [[next(it) for _ in range(accum)] for _ in range(a.n_g)]
    loss_batches = [[next(it) for _ in range(accum)] for _ in range(a.n_loss)]
    fresh_batches = [[next(it) for _ in range(accum)] for _ in range(n_fresh)]
    rest = ds.select(range((a.n_g + a.n_loss + 1) * seqs, (a.n_g + a.n_loss + 1) * seqs + a.n_ctx + a.n_ctx_pair))
    ctx_all = [{k: v.to(dev) for k, v in coll([rest[j]]).items()} for j in range(len(rest))]
    ctx, ctx_pair = ctx_all[:a.n_ctx], ctx_all[a.n_ctx:]
    ntok = sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx)
    ntok_pair = sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx_pair)

    # ── K-FAC statistics (bf16 base, fp32 adapters, sampled labels, loss-token positions only) ──
    lay = []
    for nm_ in names:
        mm = re.search(r"layers\.(\d+)\..*?(\w+_proj)\[", nm_)
        lay.append((int(mm.group(1)), mm.group(2)))
    in_key = [(L, IN_GROUP[t]) for L, t in lay]
    Sin, Sout, kf_tok = {}, [None] * n, 0
    if a.prep == "kfac":
        lo, hi = (int(x) for x in a.kfac_layers.split(":"))
        sel = [i for i in range(n) if lo <= lay[i][0] < hi]
        owner = {}
        for i in sel:
            owner.setdefault(in_key[i], i)
        state = {}

        def hook(mod, inp, out, i):
            m_ = state["mask"]
            if owner[in_key[i]] == i:
                x = inp[0][0][m_].detach().float()   # detached: else S carries autograd history
                Sin[in_key[i]] = x.T @ x if in_key[i] not in Sin else Sin[in_key[i]].add_(x.T @ x)
            if out.requires_grad:
                def ghook(g, i=i):
                    d_ = g[0][m_].detach().float()
                    Sout[i] = d_.T @ d_ if Sout[i] is None else Sout[i].add_(d_.T @ d_)
                out.register_hook(ghook)
        hs = [mods[i].register_forward_hook(lambda mod, inp, out, i=i: hook(mod, inp, out, i)) for i in sel]
        for A, B in pairs:
            A.requires_grad_(True); B.requires_grad_(True)
        gen = torch.Generator(device=dev).manual_seed(1234)
        kf_rows = ds_full.select(range(start - DRAW_ROWS - KF_ROWS, start - DRAW_ROWS - KF_ROWS + a.kfac_n))
        for j in range(len(kf_rows)):
            c = {k: v.to(dev) for k, v in coll([kf_rows[j]]).items()}
            mpos = torch.zeros(c["labels"].shape[1], dtype=torch.bool, device=dev)
            mpos[:-1] = c["labels"][0, 1:] != -100
            state["mask"] = mpos
            lg = model(**{k: v for k, v in c.items() if k != "labels"}).logits[0][mpos].float()
            if j == 0:
                log({"event": "mem_fwd", "gb": torch.cuda.max_memory_allocated() / 2 ** 30,
                     "now": torch.cuda.memory_allocated() / 2 ** 30, "shapes": {k: list(v.shape) for k, v in c.items()}})
            yh = (torch.multinomial(torch.softmax(lg.detach(), -1), 1, generator=gen).squeeze(1)
                  if a.kfac_labels == "sampled" else c["labels"][0, 1:][mpos[:-1]])
            torch.nn.functional.cross_entropy(lg, yh, reduction="sum").backward()
            kf_tok += int(mpos.sum())
            if j in (0, 1):
                log({"event": "mem_bwd", "j": j, "gb": torch.cuda.max_memory_allocated() / 2 ** 30,
                     "now": torch.cuda.memory_allocated() / 2 ** 30})
            for A, B in pairs:
                A.grad = B.grad = None
            del lg, yh
            gc.collect()
        for h_ in hs:
            h_.remove()
        for A, B in pairs:
            A.requires_grad_(False); B.requires_grad_(False)
        log({"event": "kfac_stats", "n_seq": a.kfac_n, "ntok": kf_tok, "sec": time.time() - t0})
        os.makedirs(os.path.join(a.shared, a.kfac_subdir), exist_ok=True)

        def save_eig(S, fn):
            St = kfac_tilde(S)
            try:
                lam, V = torch.linalg.eigh(St)
            except torch.linalg.LinAlgError:
                lam, V = (x.float() for x in torch.linalg.eigh(St.double()))
            torch.save(dict(lam=lam.cpu(), V=V.contiguous().cpu(), diag=St.diagonal().contiguous().cpu(), start=start,
                            ntok=kf_tok),
                       os.path.join(a.shared, a.kfac_subdir, fn))
        for ik in list(Sin):
            save_eig(Sin.pop(ik), f"in_{ik[0]}_{ik[1]}.pt")
        for i in sel:
            save_eig(Sout[i], f"out_{i}.pt")
            Sout[i] = None
        log({"event": "prep_done", "part": "kfac", "sec": time.time() - t0})
        return

    # ── noise draws: K fresh production-batch factor gradients (momentum off), kept on CPU ──
    model.train()
    draws = []
    if a.prep == "draws":
        # blocks: 1 just before start; 2 before the K-FAC rows; 3 (16 draws x 64 seqs) and 4 (16 x 128) before the
        # 1024-draw snrstats block
        snr_base = start - 2 * DRAW_ROWS - KF_ROWS - 1024 * seqs
        d0 = {1: start - DRAW_ROWS, 2: start - 2 * DRAW_ROWS - KF_ROWS, 3: snr_base - 16 * 64,
              4: snr_base - 16 * 64 - 16 * 128}[a.draws_block]
        assert a.draws_block <= 2 or a.draw_batch == {3: 64, 4: 128}[a.draws_block]
        lo_, hi_ = (int(x) for x in a.draw_range.split(":"))
        drows = ds_full.select(range(d0 + lo_ * a.draw_batch, d0 + hi_ * a.draw_batch))
        accum_d = a.draw_batch // mb
        dit = iter(DataLoader(drows, batch_size=mb, shuffle=False, num_workers=0, collate_fn=coll))
        for A, B in pairs:
            A.requires_grad_(True); B.requires_grad_(True)
        for kd in range(hi_ - lo_):
            gA = [torch.zeros_like(x) for x in A0]
            gB = [torch.zeros_like(x) for x in B0]
            for _ in range(accum_d):
                mbt = next(dit)
                (model(**{k: v.to(dev) for k, v in mbt.items()}).loss / accum_d).backward()
                for i, (A, B) in enumerate(pairs):
                    gA[i].add_(A.grad); gB[i].add_(B.grad)
                    A.grad = B.grad = None
            draws.append(([x.cpu() for x in gA], [x.cpu() for x in gB]))
        for A, B in pairs:
            A.requires_grad_(False); B.requires_grad_(False)
        log({"event": "noise_draws", "K": len(draws), "sec": time.time() - t0})
        torch.save(dict(draws=draws, start=start, block=a.draws_block, draw_batch=a.draw_batch, draw_range=a.draw_range),
                   os.path.join(a.shared, a.draws_file))
        log({"event": "prep_done", "part": "draws", "sec": time.time() - t0})
        return
    if a.prep == "snrstats":
        # weight draws: block of snr_N production batches before every other reserved block; this part takes draws
        # [N j/P, N (j+1)/P). Streams per-direction sufficient statistics per draw parity (global draw index % 2):
        # S1 = Σ g (raw factor gradient), S2c = Σ ||g_j||² per coordinate, S2e = Σ ||(g V)_i||² per S̃ eigendirection.
        nper = a.snr_N // a.snr_parts
        base = start - 2 * DRAW_ROWS - KF_ROWS - a.snr_N * seqs
        assert base >= 0
        j0 = a.snr_part * nper
        rows_ = ds_full.select(range(base + j0 * seqs, base + (j0 + nper) * seqs))
        sit = iter(DataLoader(rows_, batch_size=mb, shuffle=False, num_workers=0, collate_fn=coll))
        Vin, Vout = {}, []
        for i in range(n):
            ik = in_key[i]
            if ik not in Vin:
                Vin[ik] = torch.load(os.path.join(a.shared, "kfac", f"in_{ik[0]}_{ik[1]}.pt"))["V"].to(dev)
            Vout.append(torch.load(os.path.join(a.shared, "kfac", f"out_{i}.pt"))["V"].to(dev))
        log({"event": "snrstats_eigs", "gpu_gb": torch.cuda.memory_allocated() / 2 ** 30, "sec": time.time() - t0})
        st_ = {p_: dict(n=0, S1A=[torch.zeros_like(x) for x in A0], S1B=[torch.zeros_like(x) for x in B0],
                        S2cA=[torch.zeros(x.shape[1], device=dev) for x in A0],
                        S2cB=[torch.zeros(x.shape[0], device=dev) for x in B0],
                        S2eA=[torch.zeros(x.shape[1], device=dev) for x in A0],
                        S2eB=[torch.zeros(x.shape[0], device=dev) for x in B0]) for p_ in (0, 1)}
        for A, B in pairs:
            A.requires_grad_(True); B.requires_grad_(True)
        for kd in range(nper):
            for _ in range(accum):
                (model(**{k: v.to(dev) for k, v in next(sit).items()}).loss / accum).backward()
            P_ = st_[(j0 + kd) % 2]
            P_["n"] += 1
            with torch.no_grad():
                for i, (A, B) in enumerate(pairs):
                    gA, gB = A.grad.float(), B.grad.float()
                    P_["S1A"][i].add_(gA); P_["S1B"][i].add_(gB)
                    P_["S2cA"][i].add_(gA.pow(2).sum(0)); P_["S2cB"][i].add_(gB.pow(2).sum(1))
                    P_["S2eA"][i].add_((gA @ Vin[in_key[i]]).pow(2).sum(0))
                    P_["S2eB"][i].add_((Vout[i].T @ gB).pow(2).sum(1))
                    A.grad = B.grad = None
            if kd % 16 == 0:
                log({"event": "snrstats", "draw": kd, "of": nper, "sec": time.time() - t0})
        os.makedirs(os.path.join(a.shared, "snrstats"), exist_ok=True)
        torch.save(dict(start=start, base=base, part=a.snr_part, parts=a.snr_parts, N=a.snr_N,
                        stats={p_: {k: (v if k == "n" else [x.cpu() for x in v]) for k, v in P_.items()}
                               for p_, P_ in st_.items()}),
                   os.path.join(a.shared, "snrstats", f"part_{a.snr_part}.pt"))
        log({"event": "prep_done", "part": "snrstats", "sec": time.time() - t0})
        return
    if a.prep in ("wgrads", "klfit", "klfitc"):
        # block 5: 64 production batches of dense base-weight gradients for the KL (Q ⊗ P) fit, before block 4
        wg_base = start - 2 * DRAW_ROWS - KF_ROWS - 1024 * seqs - 16 * 64 - 16 * 128 - 64 * seqs
        wdir = os.path.join(a.shared, "wg")
        if a.prep == "wgrads":
            lo_, hi_ = (int(x) for x in a.wg_range.split(":"))
            rows_ = ds_full.select(range(wg_base + lo_ * seqs, wg_base + hi_ * seqs))
            wit = iter(DataLoader(rows_, batch_size=mb, shuffle=False, num_workers=0, collate_fn=coll))
            for W in Ws:
                W.requires_grad_(True)
            acc_ = [[] for _ in range(n)]
            for b_ in range(hi_ - lo_):
                gW = [torch.zeros(W.shape, dtype=torch.float32, device=dev) for W in Ws]
                for _ in range(accum):
                    (model(**{k: v.to(dev) for k, v in next(wit).items()}).loss / accum).backward()
                    for i, W in enumerate(Ws):
                        gW[i].add_(W.grad.float())
                        W.grad = None
                for i in range(n):
                    acc_[i].append(gW[i].to(torch.bfloat16).cpu())
                del gW
                log({"event": "wgrads", "batch": lo_ + b_, "sec": time.time() - t0})
            os.makedirs(wdir, exist_ok=True)
            for L in sorted({l_ for l_, _ in lay}):
                idx = [i for i in range(n) if lay[i][0] == L]
                torch.save(dict(start=start, range=a.wg_range, mods={i: torch.stack(acc_[i]) for i in idx}),
                           os.path.join(wdir, f"L{L}_{lo_}_{hi_}.pt"))
            log({"event": "prep_done", "part": "wgrads", "sec": time.time() - t0})
            return
        lo_, hi_ = (int(x) for x in a.kl_layers.split(":"))
        if a.prep == "klfitc":
            # mean-term test: diagonal KL fit to the CENTERED weight-gradient samples (mean over the 64 wg/ samples
            # subtracted), plus per-coordinate second-moment marginals: mgu = mean_s Σ_other G_s², mgc = the same of the
            # centered samples (mgu - mgc = the mean gradient's energy per coordinate)
            os.makedirs(os.path.join(a.shared, "kl_c"), exist_ok=True)
            for L in range(lo_, hi_):
                files = sorted(f for f in os.listdir(wdir) if f.startswith(f"L{L}_"))
                parts_ = [torch.load(os.path.join(wdir, f)) for f in files]
                assert all(p_["start"] == start for p_ in parts_)
                for i in sorted(parts_[0]["mods"]):
                    Gs = torch.cat([p_["mods"][i] for p_ in parts_]).to(dev).float()
                    N_ = Gs.shape[0]
                    mgu = {"out": Gs.pow(2).sum((0, 2)) / N_, "in": Gs.pow(2).sum((0, 1)) / N_}
                    Gs.sub_(Gs.mean(0, keepdim=True))
                    mgc = {"out": Gs.pow(2).sum((0, 2)) / N_, "in": Gs.pow(2).sum((0, 1)) / N_}
                    pv, qv, rel_v = kl_fit(Gs, diag=True)
                    for side, xv in (("out", pv), ("in", qv)):
                        torch.save(dict(start=start, diag_fit=xv.cpu(), mgu=mgu[side].cpu(), mgc=mgc[side].cpu(), N=N_),
                                   os.path.join(a.shared, "kl_c", f"{side}_{i}.pt"))
                    del Gs
                    torch.cuda.empty_cache()
                del parts_
                log({"event": "klfitc_layer", "L": L, "sec": time.time() - t0})
            log({"event": "prep_done", "part": "klfitc", "sec": time.time() - t0})
            return
        os.makedirs(os.path.join(a.shared, "kl"), exist_ok=True)
        fits = []
        for L in range(lo_, hi_):
            files = sorted(f for f in os.listdir(wdir) if f.startswith(f"L{L}_"))
            parts_ = [torch.load(os.path.join(wdir, f)) for f in files]
            assert all(p_["start"] == start for p_ in parts_)
            for i in sorted(parts_[0]["mods"]):
                Gs = torch.cat([p_["mods"][i] for p_ in parts_]).to(dev).float()
                Pd, Qd, rel_d = kl_fit(Gs, diag=False)
                pv, qv, rel_v = kl_fit(Gs, diag=True)
                for side, X, xv in (("out", Pd, pv), ("in", Qd, qv)):
                    lam, V = torch.linalg.eigh(0.5 * (X + X.T))
                    torch.save(dict(start=start, lam_raw=lam.clamp_min(0).cpu(), V=V.contiguous().cpu(), diag_fit=xv.cpu(),
                                    N=int(Gs.shape[0])), os.path.join(a.shared, "kl", f"{side}_{i}.pt"))
                fits.append(dict(i=i, N=int(Gs.shape[0]), rel_dense=rel_d, rel_diag=rel_v))
                del Gs, Pd, Qd
                torch.cuda.empty_cache()
            log({"event": "klfit_layer", "L": L, "fits": fits[-7:], "sec": time.time() - t0})
        log({"event": "prep_done", "part": "klfit", "sec": time.time() - t0})
        return
    if a.prep == "seqstats":
        # cross-token test: per-SEQUENCE factor gradients over the K-FAC sequences (loss-token positions, summed CE),
        # labels sampled from the model (as dstats / K-FAC, same generator) and true labels. Per pair and label type:
        # S1 = Σ_s G_s (factor gradient), S2 = Σ_s per-coordinate energy (A: column norms² over r, d_in; B: row norms²,
        # d_out) -- A: Σ_s Σ_k (Σ_t (Bᵀδ_t)_k x_tj)², the per-token sxw plus the t ≠ t' cross terms.
        for A, B in pairs:
            A.requires_grad_(True); B.requires_grad_(True)
        SQ = {lt: dict(n=0, S1A=[torch.zeros_like(x).float() for x in A0], S1B=[torch.zeros_like(x).float() for x in B0],
                       S2A=[torch.zeros(x.shape[1], device=dev) for x in A0],
                       S2B=[torch.zeros(x.shape[0], device=dev) for x in B0]) for lt in ("s", "t")}
        gen = torch.Generator(device=dev).manual_seed(1234)          # the K-FAC / dstats prep's labels
        kf_rows = ds_full.select(range(start - DRAW_ROWS - KF_ROWS, start - DRAW_ROWS - KF_ROWS + a.kfac_n))
        for j in range(len(kf_rows)):
            c = {k: v.to(dev) for k, v in coll([kf_rows[j]]).items()}
            mpos = torch.zeros(c["labels"].shape[1], dtype=torch.bool, device=dev)
            mpos[:-1] = c["labels"][0, 1:] != -100
            ytrue = c["labels"][0, 1:][mpos[:-1]]
            for lt in ("s", "t"):
                lg = model(**{k: v for k, v in c.items() if k != "labels"}).logits[0][mpos].float()
                y = (torch.multinomial(torch.softmax(lg.detach(), -1), 1, generator=gen).squeeze(1) if lt == "s"
                     else ytrue)
                torch.nn.functional.cross_entropy(lg, y, reduction="sum").backward()
                P_ = SQ[lt]
                P_["n"] += 1
                with torch.no_grad():
                    for i, (A, B) in enumerate(pairs):
                        gA, gB = A.grad.float(), B.grad.float()
                        P_["S1A"][i].add_(gA); P_["S1B"][i].add_(gB)
                        P_["S2A"][i].add_(gA.pow(2).sum(0)); P_["S2B"][i].add_(gB.pow(2).sum(1))
                        A.grad = B.grad = None
                del lg, y
            if j % 16 == 0:
                log({"event": "seqstats", "seq": j, "sec": time.time() - t0})
        torch.save(dict(start=start, **{lt: {k: (v if k == "n" else [x.cpu() for x in v]) for k, v in P_.items()}
                                        for lt, P_ in SQ.items()}), os.path.join(a.shared, "seqstats.pt"))
        log({"event": "prep_done", "part": "seqstats", "sec": time.time() - t0})
        return
    if a.prep == "dstats":
        # diagonal d-side statistics over the K-FAC sequences / sampled labels / loss-token positions:
        # A side (d_in): sx2 = Σ_t x_tj², sxw = Σ_t ||Bᵀ δ_t||² x_tj²;  B side (d_out): sd2 = Σ_t δ_ti², sdw = Σ_t ||A x_t||² δ_ti²
        D_ = {k: [None] * n for k in ("sx2", "sxw", "sd2", "sdw")}
        state = {}
        B0f = [x.float() for x in B0]
        A0f = [x.float() for x in A0]

        def acc(k, i, v):
            D_[k][i] = v if D_[k][i] is None else D_[k][i].add_(v)

        def fh(mod, inp, out, i):
            m_ = state["mask"]
            x = inp[0][0][m_].detach().float()
            if out.requires_grad:
                def gh(g, i=i, x=x):
                    d_ = g[0][m_].detach().float()
                    wA = (d_ @ B0f[i]).pow(2).sum(1)
                    wB = (x @ A0f[i].T).pow(2).sum(1)
                    acc("sx2", i, x.pow(2).sum(0)); acc("sxw", i, (wA[:, None] * x.pow(2)).sum(0))
                    acc("sd2", i, d_.pow(2).sum(0)); acc("sdw", i, (wB[:, None] * d_.pow(2)).sum(0))
                out.register_hook(gh)
        hs = [mods[i].register_forward_hook(lambda mod, inp, out, i=i: fh(mod, inp, out, i)) for i in range(n)]
        for A, B in pairs:
            A.requires_grad_(True); B.requires_grad_(True)
        gen = torch.Generator(device=dev).manual_seed(1234)          # the K-FAC prep's labels
        kf_rows = ds_full.select(range(start - DRAW_ROWS - KF_ROWS, start - DRAW_ROWS - KF_ROWS + a.kfac_n))
        for j in range(len(kf_rows)):
            c = {k: v.to(dev) for k, v in coll([kf_rows[j]]).items()}
            mpos = torch.zeros(c["labels"].shape[1], dtype=torch.bool, device=dev)
            mpos[:-1] = c["labels"][0, 1:] != -100
            state["mask"] = mpos
            lg = model(**{k: v for k, v in c.items() if k != "labels"}).logits[0][mpos].float()
            yh = torch.multinomial(torch.softmax(lg.detach(), -1), 1, generator=gen).squeeze(1)
            torch.nn.functional.cross_entropy(lg, yh, reduction="sum").backward()
            for A, B in pairs:
                A.grad = B.grad = None
            del lg, yh
            gc.collect()
        for h_ in hs:
            h_.remove()
        torch.save(dict(start=start, **{k: [x.cpu() for x in v] for k, v in D_.items()}), os.path.join(a.shared, "dstats.pt"))
        log({"event": "prep_done", "part": "dstats", "sec": time.time() - t0})
        return
    if a.prep == "gbatches":
        # per-batch factor gradients of the 64 held-out ḡ batches (bf16), for bootstrapping over ḡ batches
        for A, B in pairs:
            A.requires_grad_(True); B.requires_grad_(True)
        gb = []
        for bt in g_batches:
            gA = [torch.zeros_like(x) for x in A0]
            gB = [torch.zeros_like(x) for x in B0]
            for mbt in bt:
                (model(**{k: v.to(dev) for k, v in mbt.items()}).loss / accum).backward()
                for i, (A, B) in enumerate(pairs):
                    gA[i].add_(A.grad); gB[i].add_(B.grad)
                    A.grad = B.grad = None
            gb.append(([x.to(torch.bfloat16).cpu() for x in gA], [x.to(torch.bfloat16).cpu() for x in gB]))
        torch.save(dict(start=start, n_g=a.n_g, gb=gb), os.path.join(a.shared, "gbatch.pt"))
        log({"event": "prep_done", "part": "gbatches", "sec": time.time() - t0})
        return
    if noise_k:
        draws = []
        for fn_ in a.draws_file.split(","):          # several files = consecutive draw ranges of one block
            dd = torch.load(os.path.join(a.shared, fn_))
            assert dd["start"] == start
            draws += dd["draws"]
        draws = draws[:a.noise_draws]
        log({"event": "loaded_draws", "K": len(draws), "file": a.draws_file, "sec": time.time() - t0})
    wdraws = []
    sstat = None
    if a.snr_stats and [k for k in noise_k if k in SNRDIRS and SNRDIRS[k][3] != "one"]:
        parts_ = [torch.load(os.path.join(a.snr_stats, f)) for f in sorted(os.listdir(a.snr_stats)) if f.endswith(".pt")]
        assert all(p_["start"] == start and p_["N"] == parts_[0]["N"] for p_ in parts_)
        # parts may come at different granularity (8ths, 16ths); their draw ranges must not overlap
        rng_ = sorted((p_["part"] * p_["N"] // p_["parts"], (p_["part"] + 1) * p_["N"] // p_["parts"]) for p_ in parts_)
        assert all(r1[1] <= r2[0] for r1, r2 in zip(rng_, rng_[1:])), rng_
        sstat = {}
        for par in (0, 1):
            sstat[par] = {k: (sum(p_["stats"][par][k] for p_ in parts_) if k == "n" else
                              [sum(p_["stats"][par][k][i] for p_ in parts_) for i in range(n)])
                          for k in parts_[0]["stats"][par]}
        del parts_
        log({"event": "loaded_snr_stats", "n": [sstat[0]["n"], sstat[1]["n"]], "ranges": rng_, "sec": time.time() - t0})

    def s_from_stats(i, side, basis, V, par=None):
        """bias-corrected per-draw SNR per direction from the streamed sums (both parities, or one)"""
        ps = (0, 1) if par is None else (par,)
        N_ = sum(sstat[p_]["n"] for p_ in ps)
        S1 = sum(sstat[p_]["S1" + side][i] for p_ in ps).to(dev)
        S2 = sum(sstat[p_][("S2e" if basis == "eig" else "S2c") + side][i] for p_ in ps).to(dev)
        m = S1 / N_
        if basis == "eig":
            m = m @ V if side == "A" else V.T @ m
        m2 = m.pow(2).sum(0 if side == "A" else 1)
        v = (S2 - N_ * m2) / (N_ - 1)
        return (m2 - v / N_).clamp_min(0) / v.clamp_min(1e-30)
    snr_rel = []
    if sstat is None and [k for k in noise_k if k in SNRDIRS and SNRDIRS[k][3] != "one"]:
        assert a.snr_draws_file != a.draws_file, "SNR weights must come from draws disjoint from the evaluation draws"
        wd = torch.load(os.path.join(a.shared, a.snr_draws_file))
        assert wd["start"] == start
        wdraws = wd["draws"]
        log({"event": "loaded_snr_draws", "K": len(wdraws), "file": a.snr_draws_file, "sec": time.time() - t0})
    snr_log = {k: [] for k in noise_k if k in SNRDIRS}
    fdraws, fhat_cos = None, []
    seqst = None
    if [k for k in dict.fromkeys(dirs_k + noise_k) if k.startswith("ds_sq")]:
        seqst = torch.load(os.path.join(a.shared, "seqstats.pt"))
        assert seqst["start"] == start
    if [k for k in dict.fromkeys(dirs_k + noise_k) if k.startswith("rs_fh")]:
        assert a.fhat_draws_file not in a.draws_file.split(","), "F̂ draws must be disjoint from the evaluation draws"
        fd = torch.load(os.path.join(a.shared, a.fhat_draws_file))
        assert fd["start"] == start
        fdraws = fd["draws"]
        del fd
        log({"event": "loaded_fhat_draws", "K": len(fdraws), "file": a.fhat_draws_file, "sec": time.time() - t0})
    # ── directions that need the d-side statistics, for the stored M and (noise test) for each draw ──
    def pair_unit(i, dA, dB):
        """rescale pair i's factor step to merged Frobenius norm 1"""
        nn_ = merged_inner(A0[i], B0[i], scal[i], dA, dB, dA, dB) ** 0.5
        if nn_ == 0:                     # both factors' SNR weights all zero: the pair takes no step
            return dA * 0, dB * 0
        return dA / nn_, dB / nn_

    D = {}
    NZ = {k: [([None] * n, [None] * n) for _ in draws] for k in noise_k}
    eig_cache = {}

    def eig(fn):
        e = torch.load(os.path.join(a.shared, "kfac", fn))
        assert e["start"] == start
        return e["lam"].to(dev).clamp_min(1e-6), e["V"].to(dev), e["diag"].to(dev)

    _grad_was = torch.is_grad_enabled()
    torch.set_grad_enabled(False)      # nothing here needs autograd; with it on, d x d operators stayed alive per pair
    for i in range(n):
        if not kfac_needed:
            break
        ik = in_key[i]
        if ik not in eig_cache:
            eig_cache = {kk: v for kk, v in eig_cache.items() if kk[0] == ik[0]}   # keep this layer only
            eig_cache[ik] = eig(f"in_{ik[0]}_{ik[1]}.pt")
        ein, eout = eig_cache[ik], eig(f"out_{i}.pt")
        scache = {}

        def svec(basis, side, V):
            """per-coordinate SNR of pair i's factor `side` from the weight draws (eig basis V or coordinates)"""
            key = (basis, side)
            if key not in scache and sstat is not None:
                scache[key] = s_from_stats(i, side, basis, V)
                se, so = s_from_stats(i, side, basis, V, 0), s_from_stats(i, side, basis, V, 1)
                re_, ro_ = torch.argsort(torch.argsort(se)).double(), torch.argsort(torch.argsort(so)).double()
                re_, ro_ = re_ - re_.mean(), ro_ - ro_.mean()
                snr_rel.append(dict(i=i, side=side, basis=basis, d=int(se.numel()),
                                    spearman_even_odd=((re_ * ro_).sum() / (re_.norm() * ro_.norm())).item(),
                                    frac_zero=(scache[key] == 0).float().mean().item()))
            if key not in scache:
                Gs = torch.stack([(wd_[0] if side == "A" else wd_[1])[i] for wd_ in wdraws]).to(dev)
                scache[key] = snr_per_coord(Gs, side, V if basis == "eig" else None)
                del Gs
            return scache[key]
        def raw_eig(stat, side):
            """(λ_raw ≥ 0, V, diag) of a d-side statistic for pair i; side 'in' (d_in) or 'out' (d_out). kfs/kfe:
            K-FAC sampled/empirical (λ_raw = λ(S̃) - 1e-4 ∝ λ(S)); kl: the dense KL fit (diag = the diagonal KL fit)."""
            if stat in ("klc", "mgu", "mgc", "kfmn"):
                # diagonal-only statistics for the mean-term test (prep klfitc); λ, V unused (struct must be diag)
                e = torch.load(os.path.join(a.shared, "kl_c", f"{side}_{i}.pt"))
                assert e["start"] == start
                if stat == "kfmn":
                    # per-token K-FAC diagonal (sampled labels) rescaled to the centered marginal's trace (the noise
                    # part), plus the mean gradient's per-coordinate energy mgu - mgc
                    fn = f"in_{in_key[i][0]}_{in_key[i][1]}.pt" if side == "in" else f"out_{i}.pt"
                    ek = torch.load(os.path.join(a.shared, "kfac", fn))
                    kd = (ek["diag"].to(dev) - 1e-4).clamp_min(0)
                    mgc, mgu = e["mgc"].to(dev), e["mgu"].to(dev)
                    return None, None, kd * (mgc.sum() / kd.sum().clamp_min(1e-30)) + (mgu - mgc).clamp_min(0)
                return None, None, e[{"klc": "diag_fit", "mgu": "mgu", "mgc": "mgc"}[stat]].to(dev)
            if stat in ("sqs", "sqsc", "sqt", "sqtc"):
                # per-sequence factor-gradient energy (prep seqstats); s/t = sampled/true labels, c = centered over seqs
                e = seqst[stat[2]]
                sd = "A" if side == "in" else "B"
                N_ = e["n"]
                S2 = e["S2" + sd][i].to(dev)
                if stat.endswith("c"):
                    m_ = e["S1" + sd][i].to(dev) / N_
                    S2 = S2 - N_ * m_.pow(2).sum(0 if sd == "A" else 1)
                return None, None, (S2 / N_).clamp_min(0)
            if stat == "kl":
                e = torch.load(os.path.join(a.shared, "kl", f"{side}_{i}.pt"))
                assert e["start"] == start
                return e["lam_raw"].to(dev), e["V"].to(dev), e["diag_fit"].to(dev)
            sub = "kfac" if stat == "kfs" else "kfac_emp"
            fn = f"in_{in_key[i][0]}_{in_key[i][1]}.pt" if side == "in" else f"out_{i}.pt"
            e = torch.load(os.path.join(a.shared, sub, fn))
            assert e["start"] == start
            return (e["lam"].to(dev) - 1e-4).clamp_min(0), e["V"].to(dev), (e["diag"].to(dev) - 1e-4).clamp_min(0)

        def maxrel(x):
            return x / x.max().clamp_min(1e-30) + 1e-4
        for kind in kfac_needed:
            ops = []
            rside = None
            if kind.startswith("ds_"):
                # ds_<kfs|kfe|kl>_<diag|dense>_<q|h>: d side only, max-relative damping, a = b = 1/4 or 1/2
                _, stat, struct, pw = kind.split("_")
                pw = 0.25 if pw == "q" else 0.5
                for side in ("in", "out"):
                    lr, V, dg = raw_eig(stat, side)
                    assert struct == "diag" or V is not None, kind
                    if struct == "dense":
                        lt = maxrel(lr)
                        Pm = (V * lt.pow(-pw)) @ V.T
                        ops.append((Pm, Pm))
                    else:
                        v = maxrel(dg).pow(-pw)
                        ops.append((v, v))
                    del V
            elif kind in ("pl_full", "pl_r"):
                # PoLoRA's kl-diag-polar-lora direction (optim.py: Q_isqrt = _rdinv(Q) 2185/3043, Q_dmp 3045,
                # C_B = Bᵀ diag(P_dmp) B 3071, C_A = A diag(Q_dmp) Aᵀ 3075, C^-1/2 = gram_ns_inv_sqrt(eps_relative=True)
                # 3192, z_A = C_B^-1/2 M̂ Q^-1/2 3367, W_A = C_B^-1/2 msign(z_A) Q^-1/2 3405), with P, Q = the KL
                # diagonal fit. pl_full: both sides; pl_r: PoLoRA's r side + DiMuon's d side.
                _, _, p_raw = raw_eig("kl", "out")
                _, _, q_raw = raw_eig("kl", "in")
                p_dmp, q_dmp = maxrel(p_raw), maxrel(q_raw)
                A_, B_ = A0[i].float(), B0[i].float()
                CB = (B_.T * p_dmp) @ B_
                CA = (A_ * q_dmp) @ A_.T
                PrA, PrB = _damped_pow(CB, -0.5), _damped_pow(CA, -0.5)
                if kind == "pl_full":
                    PdA, PdB = q_dmp.rsqrt(), p_dmp.rsqrt()
                else:
                    PdA = (MA[i].pow(2).sum(0) / MA[i].pow(2).sum(0).max().clamp_min(1e-30) + 1e-4).pow(-0.25)
                    PdB = (MB[i].pow(2).sum(1) / MB[i].pow(2).sum(1).max().clamp_min(1e-30) + 1e-4).pow(-0.25)
                twos = (PrA, PrB, PdA, PdB)
            elif kind.startswith("cx_"):
                # cx_<d>_<r>: BOTH sides conditioned (two_side_direction, X = the stored M or a draw). d side:
                # D{q,h} = dense KL fit (as ds_kl_dense_*), g{q,h} = diagonal KL fit (ds_kl_diag_*), dm = DiMuon's
                # momentum-energy ¼ (d_only / pl_r); r side: D{q,h} = rs_klD_* (Bᵀ S_KL,out B, A S_KL,in Aᵀ).
                _, dsp, rsp = kind.split("_")
                pwr = {"q": 0.25, "h": 0.5}
                A_, B_ = A0[i].float(), B0[i].float()
                Pd = []
                for side, Mx, ax in (("in", MA[i], 0), ("out", MB[i], 1)):
                    if dsp == "dm":
                        en = Mx.pow(2).sum(ax)
                        Pd.append((en / en.max().clamp_min(1e-30) + 1e-4).pow(-0.25))
                        continue
                    lr, V, dg = raw_eig("kl", side)
                    if dsp[0] == "D":
                        Pd.append((V * maxrel(lr).pow(-pwr[dsp[1]])) @ V.T)
                    else:
                        assert dsp[0] == "g"
                        Pd.append(maxrel(dg).pow(-pwr[dsp[1]]))
                    del V
                assert rsp[0] == "D"
                lo_, Vo, _ = raw_eig("kl", "out")
                BV = B_.T @ Vo
                del Vo
                li_, Vi, _ = raw_eig("kl", "in")
                AV = A_ @ Vi
                del Vi
                FA, FB = (BV * lo_) @ BV.T, (AV * li_) @ AV.T
                twos = (_damped_pow(FA, -pwr[rsp[1]]), _damped_pow(FB, -pwr[rsp[1]]), Pd[0], Pd[1])
            elif kind.startswith("rs_"):
                # rs_<dm|kfd|kfdg|kld|klD>_<q|h>: DiMuon d side (d_only) + an r-side operator, max-relative damping
                _, stat, pw = kind.split("_")
                pw = 0.25 if pw == "q" else 0.5
                A_, B_ = A0[i].float(), B0[i].float()
                if stat == "dm":
                    FA = MA[i].pow(2).sum(1)
                    FB = MB[i].pow(2).sum(0)
                elif stat in ("fhq", "fhi", "fhm"):
                    # cheap r-side estimators that never form the d x d S (PoLoRA precond="factorwise",
                    # optim.py 1904-1910 / 3530-3533: P_A <- EMA (1/d_in) G_A Q^-1 G_Aᵀ, Q_B <- EMA (1/d_out) G_Bᵀ P^-1 G_B).
                    # Under Σ̄ ≈ Q⊗S, E[G_A Q^-1 G_Aᵀ] = d_in Bᵀ S B. fhq: mean over the --fhat_draws_file draws, Q, P =
                    # damped KL diagonal fits; fhi: Q = P = I; fhm: stored momentum M_A Q^-1 M_Aᵀ, M_Bᵀ P^-1 M_B.
                    _, _, p_raw = raw_eig("kl", "out")
                    _, _, q_raw = raw_eig("kl", "in")
                    qi, pi_ = maxrel(q_raw).reciprocal(), maxrel(p_raw).reciprocal()
                    if stat == "fhi":
                        qi, pi_ = torch.ones_like(qi), torch.ones_like(pi_)
                    if stat == "fhm":
                        srcs = [(MA[i], MB[i])]
                    else:
                        srcs = [(gA_[i].to(dev).float(), gB_[i].to(dev).float()) for gA_, gB_ in fdraws]
                    FA = sum((gA_ * qi) @ gA_.T for gA_, _ in srcs) / len(srcs)
                    FB = sum(gB_.T @ (gB_ * pi_[:, None]) for _, gB_ in srcs) / len(srcs)
                    del srcs
                    # Frobenius cosine against the rs_klD factor (Bᵀ S_KL B, A S_in,KL Aᵀ)
                    lo_, Vo, _ = raw_eig("kl", "out")
                    BV = B_.T @ Vo
                    del Vo
                    li_, Vi, _ = raw_eig("kl", "in")
                    AV = A_ @ Vi
                    del Vi
                    KA, KB = (BV * lo_) @ BV.T, (AV * li_) @ AV.T
                    cos = lambda X, Y: ((X * Y).sum() / (X.norm() * Y.norm()).clamp_min(1e-30)).item()
                    fhat_cos.append(dict(i=i, stat=stat, cos_A=cos(FA, KA), cos_B=cos(FB, KB),
                                         cos_A_diag=cos(FA.diagonal(), KA.diagonal()),
                                         cos_B_diag=cos(FB.diagonal(), KB.diagonal())))
                elif stat == "bb":                                         # ladder L4: isotropic middle
                    FA, FB = B_.T @ B_, A_ @ A_.T
                elif stat.startswith("klr"):
                    # rs_klr<k>_<q|h>: r side Bᵀ Ŝ B / A Q̂ Aᵀ with Ŝ, Q̂ = diagonal + rank-k approximations of the
                    # cached DENSE KL fits, built as kl-lowrank-polar-lora's metric (optim.py LowRankCurvatureWhitenLoRA
                    # docstring 4098-4127): Ŝ = D^1/2 (I + U (K - I) Uᵀ) D^1/2, D = the diagonal KL fit (rescaled to
                    # tr D = tr S so the whitened spectrum sits around 1), U, K = the k eigenpairs of R = D^-1/2 S D^-1/2
                    # with the largest KL mass λ - 1 - log λ. Exact (from the eigendecomposition of R), not Nyström.
                    kk = int(stat[3:])
                    Fs = []
                    for side, X in (("out", B_), ("in", A_)):
                        lam_, V_, dg_ = raw_eig("kl", side)
                        S_ = (V_ * lam_) @ V_.T
                        del V_
                        D_ = dg_.clamp_min(1e-30)
                        D_ = D_ * (lam_.sum() / D_.sum())
                        dh = D_.rsqrt()
                        R_ = dh[:, None] * S_ * dh[None, :]
                        del S_
                        lr_, Ur = torch.linalg.eigh(0.5 * (R_ + R_.T))
                        del R_
                        lr_ = lr_.clamp_min(1e-12)
                        top = torch.argsort(lr_ - 1 - lr_.log(), descending=True)[:min(kk, lr_.numel())]
                        U_, K_ = Ur[:, top], lr_[top]
                        del Ur
                        Xs = X * D_.sqrt()[:, None] if side == "out" else X * D_.sqrt()[None, :]   # B̃ = D^1/2 B, Ã = A D^1/2
                        if side == "out":
                            XU = U_.T @ Xs                                    # k x r
                            Fs.append(Xs.T @ Xs + (XU.T * (K_ - 1)) @ XU)      # Bᵀ Ŝ B
                        else:
                            XU = Xs @ U_                                      # r x k
                            Fs.append(Xs @ Xs.T + (XU * (K_ - 1)) @ XU.T)      # A Q̂ Aᵀ
                        del U_
                    FA, FB = Fs
                elif stat in ("kfe", "kfm"):
                    # ladder L1 (kfe): Bᵀ S_out B with TRUE-label δ (empirical K-FAC), dense middle;
                    # ladder L2 (kfm): Bᵀ diag(S_out) B, sampled labels (diagonal middle)
                    lo_, Vo, do_ = raw_eig("kfe" if stat == "kfe" else "kfs", "out")
                    li_, Vi, di_ = raw_eig("kfe" if stat == "kfe" else "kfs", "in")
                    if stat == "kfe":
                        BV, AV = B_.T @ Vo, A_ @ Vi
                        FA, FB = (BV * lo_) @ BV.T, (AV * li_) @ AV.T
                    else:
                        FA, FB = (B_.T * do_) @ B_, (A_ * di_) @ A_.T
                    del Vo, Vi
                else:
                    src = "kfs" if stat.startswith("kf") else "kl"
                    lo_, Vo, do_ = raw_eig(src, "out")
                    li_, Vi, di_ = raw_eig(src, "in")
                    if stat in ("kfd", "kfdg", "klD", "kfr"):
                        BV, AV = B_.T @ Vo, A_ @ Vi
                        FA, FB = (BV * lo_) @ BV.T, (AV * li_) @ AV.T      # Bᵀ S_out B, A S_in Aᵀ (r x r)
                        if stat == "kfdg":
                            FA, FB = FA.diagonal().clone(), FB.diagonal().clone()
                        if stat == "kfr":     # same spectrum, seeded random orthonormal eigenbasis (control)
                            rot = []
                            for sd, F_ in enumerate((FA, FB)):
                                ev = torch.linalg.eigvalsh(0.5 * (F_ + F_.T).double()).float()
                                gq = torch.Generator(device="cpu").manual_seed(7919 * i + sd)
                                Qr, _ = torch.linalg.qr(torch.randn(F_.shape[0], F_.shape[0], generator=gq))
                                Qr = Qr.to(dev)
                                rot.append((Qr * ev) @ Qr.T)
                            FA, FB = rot
                    else:                                                  # kld: KL diagonal fit
                        FA, FB = (B_.T * do_) @ B_, (A_ * di_) @ A_.T
                    del Vo, Vi
                rside = (_damped_pow(FA, -pw), _damped_pow(FB, -pw))
            elif kind in KDIRS:
                dense, pa, pb = KDIRS[kind]
                for lam, V, dg in (ein, eout):
                    if dense:
                        ops.append((sym_pow(lam, V, -pa), sym_pow(lam, V, -pb)))
                    else:
                        ops.append((dg.pow(-pa), dg.pow(-pb)))
            else:
                basis, pa, pb, fmode, Bsz = SNRDIRS[kind]
                fstat = []
                for side, (lam, V, dg) in zip("AB", (ein, eout)):
                    if fmode == "one":
                        f = torch.ones_like(lam)
                    else:
                        sv = svec(basis, side, V) * (Bsz / 16)
                        f = sv / (1 + sv)
                        if fmode == "shuf":
                            gsh = torch.Generator(device="cpu").manual_seed(1000 * i + (side == "B"))
                            f = f[torch.randperm(f.numel(), generator=gsh).to(dev)]
                    fstat.append(dict(side=side, f_mean=f.mean().item(), f_zero=(f == 0).float().mean().item()))
                    if basis == "eig":
                        Pa = sym_pow(lam, V, -pa) if pa > 0 else torch.ones_like(lam)
                        Pb = (V * (lam.pow(-pb) * f)) @ V.T
                    else:
                        Pa = dg.pow(-pa)
                        Pb = dg.pow(-pb) * f
                    ops.append((Pa, Pb))
                snr_log[kind].append(fstat)
            if kind in ("pl_full", "pl_r") or kind.startswith("cx_"):
                PrA, PrB, PdA, PdB = twos
                mk = lambda X, side: two_side_direction(MA[i] if (X is None and side == "A") else
                                                        (MB[i] if X is None else X), side,
                                                        PrA if side == "A" else PrB, PdA if side == "A" else PdB,
                                                        a.precision)
            elif rside is not None:
                PrA, PrB = rside
                mk = lambda X, side: r_side_direction(MA[i] if side == "A" else MB[i], side, PrA if side == "A" else PrB,
                                                      precision=a.precision, M_inner=X)
            else:
                (PaA, PbA), (PaB, PbB) = ops
                mk = lambda X, side: side_direction(X, side, PaA if side == "A" else PaB, PbA if side == "A" else PbB,
                                                    a.precision)
            if kind in dirs_k:
                D.setdefault(kind, ([None] * n, [None] * n))
                D[kind][0][i] = mk(MA[i] if (rside is None and not kind.startswith(("pl_", "cx_"))) else None, "A")
                D[kind][1][i] = mk(MB[i] if (rside is None and not kind.startswith(("pl_", "cx_"))) else None, "B")
            if kind in noise_k:
                for kd, (gA, gB) in enumerate(draws):
                    dA, dB = pair_unit(i, mk(gA[i].to(dev), "A"), mk(gB[i].to(dev), "B"))
                    NZ[kind][kd][0][i], NZ[kind][kd][1][i] = dA.cpu(), dB.cpu()
            del ops, mk
            rside = None
        del eout
        gc.collect()      # the per-pair d x d operators were otherwise kept alive (12 x 8192² at layer 2 in a smoke)
        if i % 16 == 0 or i < 8:
            log({"event": "kfac_dirs", "i": i, "gpu_gb": torch.cuda.memory_allocated() / 2 ** 30, "sec": time.time() - t0})
        if os.environ.get("CENSUS") and i == 16:
            big = sorted(((o.numel() * o.element_size() / 2 ** 20, tuple(o.shape)) for o in gc.get_objects()
                          if torch.is_tensor(o) and o.is_cuda), reverse=True)[:25]
            log({"event": "census", "big": big})
            t8 = [o for o in gc.get_objects() if torch.is_tensor(o) and o.is_cuda and o.numel() == 8192 * 8192]
            for o in t8[:3]:
                log({"event": "referrers", "r": [type(r).__name__ + ":" + (str(list(r.keys())[:6]) if isinstance(r, dict) else str(len(r)) if isinstance(r, (list, tuple)) else "") for r in gc.get_referrers(o)][:8]})
                for r in gc.get_referrers(o):
                    if isinstance(r, list) and len(r) == 3:
                        log({"event": "ref3", "items": [type(x).__name__ + str(tuple(getattr(x, "shape", ()))) for x in r],
                             "up": [type(q).__name__ + ":" + str(getattr(q, "f_code", "")) [:120] for q in gc.get_referrers(r)][:6]})
    del eig_cache
    torch.set_grad_enabled(_grad_was)
    rops = {k: [r_side_ops(k, A0[i], B0[i], MA[i], MB[i]) for i in range(n)]
            for k in dict.fromkeys(dirs_k + noise_k) if k in RDIRS}

    dst = None
    if [k for k in dirs_k + noise_k if k.startswith("sd_x") or k.startswith("sd_w")]:
        dst = torch.load(os.path.join(a.shared, a.dstats))
        assert dst["start"] == start

    def dvec(kind, i, side):
        """(stat vector, damping mode, power) of a diagonal d-side kind: dp_<p> (momentum energy, max-relative) or
        sd_<e|x2|xw>_<max|mean> (power 1/4)"""
        if kind in ("oc_out", "oc_bulk"):
            # DiMuon's d-side conditioner (momentum energy, max-relative, power 1/4) on the top-1% coordinates only
            # (oc_out) or on all others only (oc_bulk); the excluded coordinates get 1 (= the value at e = max)
            v = MA[i].pow(2).sum(0) if side == "A" else MB[i].pow(2).sum(1)
            r_ = (v / v.max().clamp_min(1e-30) + 1e-4).pow(-0.25)
            m_ = torch.zeros_like(r_, dtype=torch.bool)
            m_[idxA[i] if side == "A" else idxB[i]] = True
            return torch.where(m_ if kind == "oc_bulk" else ~m_, torch.ones_like(r_), r_)
        if kind.startswith("dp_"):
            stat, damp, pw = "e", "max", float(kind[3:])
        else:
            _, stat, damp = kind.split("_")
            pw = 0.25
        if stat == "e":
            v = MA[i].pow(2).sum(0) if side == "A" else MB[i].pow(2).sum(1)
        else:
            key = {("x2", "A"): "sx2", ("x2", "B"): "sd2", ("xw", "A"): "sxw", ("xw", "B"): "sdw"}[(stat, side)]
            v = dst[key][i].to(dev)
        ref = v.max() if damp == "max" else v.mean()
        return (v / ref.clamp_min(1e-30) + 1e-4).pow(-pw)

    def mdir(kind, i, XA, XB):
        """(D_A, D_B) of a momentum-family or r-side direction, conditioners from the stored M, inner X."""
        if kind.startswith("dp_") or kind.startswith("sd_") or kind in ("oc_out", "oc_bulk"):
            XA_ = MA[i] if XA is None else XA
            XB_ = MB[i] if XB is None else XB
            pA, pB = dvec(kind, i, "A"), dvec(kind, i, "B")
            return side_direction(XA_, "A", pA, pA, a.precision), side_direction(XB_, "B", pB, pB, a.precision)
        if kind in RDIRS:
            PA, PB = rops[kind][i]
            return (r_side_direction(MA[i], "A", PA, precision=a.precision, M_inner=XA),
                    r_side_direction(MB[i], "B", PB, precision=a.precision, M_inner=XB))
        return (factor_direction(MA[i], kind, "A", a.precision, M_inner=XA),
                factor_direction(MB[i], kind, "B", a.precision, M_inner=XB))
    for kind in noise_k:
        if kind in KDIRS or kind in SNRDIRS or kind.startswith(("ds_", "rs_", "pl_", "cx_")):
            continue
        for kd, (gA, gB) in enumerate(draws):
            for i in range(n):
                dA, dB = pair_unit(i, *mdir(kind, i, gA[i].to(dev), gB[i].to(dev)))
                NZ[kind][kd][0][i], NZ[kind][kd][1][i] = dA.cpu(), dB.cpu()
    del draws, fdraws
    torch.cuda.empty_cache()

    # ── gradients: factor (fp32 adapters) + dense base weights, per group, mean over batches of the batch loss ──
    model.train()
    dense_g = a.shared is None
    for (A, B), W in zip(pairs, Ws):
        for p in ((A, B, W) if dense_g else (A, B)):
            p.requires_grad_(True)

    def grads(batches):
        gA = [torch.zeros_like(x) for x in A0]
        gB = [torch.zeros_like(x) for x in B0]
        gW = [torch.zeros(W.shape, dtype=torch.float32, device=dev) if dense_g else None for W in Ws]
        for bt in batches:
            for mbt in bt:
                loss = model(**{k: v.to(dev, non_blocking=True) for k, v in mbt.items()}).loss / (accum * len(batches))
                loss.backward()
                for i, ((A, B), W) in enumerate(zip(pairs, Ws)):
                    gA[i].add_(A.grad)
                    gB[i].add_(B.grad)
                    if dense_g:
                        gW[i].add_(W.grad.float())
                    A.grad = B.grad = W.grad = None
        return gA, gB, gW

    h1 = a.n_g // 2
    if a.shared is not None and a.prep != "g":
        gd = torch.load(os.path.join(a.shared, "g.pt"))
        assert gd["start"] == start and gd["n_g"] == a.n_g and gd["n_loss"] == a.n_loss
        G = {k: ([x.to(dev) for x in gd[k][0]], [x.to(dev) for x in gd[k][1]], [None] * n) for k in ("h1", "h2", "ls")}
        del gd
        log({"event": "loaded_g", "sec": time.time() - t0})
    else:
        G = {"h1": grads(g_batches[:h1])}
        log({"event": "grads", "group": "h1", "sec": time.time() - t0})
        G["h2"] = grads(g_batches[h1:])
        G["ls"] = grads(loss_batches)
    if a.prep == "g":
        torch.save(dict(start=start, n_g=a.n_g, n_loss=a.n_loss,
                        **{k: ([x.cpu() for x in G[k][0]], [x.cpu() for x in G[k][1]]) for k in ("h1", "h2", "ls")}),
                   os.path.join(a.shared, "g.pt"))
        log({"event": "prep_done", "part": "g", "sec": time.time() - t0})
        return
    if fresh_k:
        gfA, gfB, _ = grads(fresh_batches)
        gnorm = sum((x.double() ** 2).sum() for x in gfA + gfB).sqrt().item()
        clip = min(1.0, a.max_grad_norm / gnorm) if a.max_grad_norm > 0 else 1.0
    log({"event": "grads", "group": "h2+ls", "sec": time.time() - t0})
    for (A, B), W in zip(pairs, Ws):
        for p in (A, B, W):
            p.requires_grad_(False)
            p.grad = None
    G["all"] = tuple([None if x is None else 0.5 * (x + y) for x, y in zip(G["h1"][j], G["h2"][j])] for j in range(3))
    torch.cuda.empty_cache()

    # ── directions, outlier splits, per-pair cheap terms ──
    idxA = [outlier_index(MA[i], "A", a.outlier_frac) for i in range(n)]
    idxB = [outlier_index(MB[i], "B", a.outlier_frac) for i in range(n)]
    for k in dirs_k:
        if k not in KDIRS and not k.startswith(("ds_", "rs_", "pl_", "cx_")):
            dd = [mdir(k, i, None, None) for i in range(n)]
            D[k] = ([x[0] for x in dd], [x[1] for x in dd])
    beta1 = 0.9     # Dimuon / DimuonSplit default; neither run passes a beta1
    assert "--beta1" not in cfg["command"]
    for k in fresh_k:
        D[k + "@new"] = (
            [factor_direction(MA[i], k, "A", a.precision, M_inner=beta1 * MA[i] + (1 - beta1) * clip * gfA[i])
             for i in range(n)],
            [factor_direction(MB[i], k, "B", a.precision, M_inner=beta1 * MB[i] + (1 - beta1) * clip * gfB[i])
             for i in range(n)])
    if fresh_k:
        del gfA, gfB
    dirs_pp = list(dirs_k)                       # per-pair GN only for the stored-momentum directions
    dirs_k = dirs_k + [k + "@new" for k in fresh_k]
    del MA, MB
    torch.cuda.empty_cache()
    per_pair = {k: [] for k in dirs_k}
    for k in dirs_k:
        DA, DB = D[k]
        for i in range(n):
            s = scal[i]
            oA, bA = split_outlier(DA[i], idxA[i], "A")
            oB, bB = split_outlier(DB[i], idxB[i], "B")
            row = dict(name=names[i], n2=merged_inner(A0[i], B0[i], s, DA[i], DB[i], DA[i], DB[i]),
                       n2_A=merged_inner(A0[i], B0[i], s, DA[i], 0 * DB[i], DA[i], 0 * DB[i]),
                       n2_B=merged_inner(A0[i], B0[i], s, 0 * DA[i], DB[i], 0 * DA[i], DB[i]),
                       n2_out=merged_inner(A0[i], B0[i], s, oA, oB, oA, oB),
                       n2_bulk=merged_inner(A0[i], B0[i], s, bA, bB, bA, bB))
            for grp in ("all", "h1", "h2", "ls"):
                gA, gB, gW = (G[grp][j][i] for j in range(3))
                sfx = "" if grp == "all" else "_" + grp
                row["g1" + sfx] = first_order(gA, gB, DA[i], DB[i])
                row["b" + sfx] = bilinear(gW, s, DA[i], DB[i]) if gW is not None else 0.0   # shared: not collected
                if grp == "all":
                    row["g1_out"] = first_order(gA, gB, oA, oB)
                    row["g1_bulk"] = first_order(gA, gB, bA, bB)
                    row["g1_dense_check"] = ((gW.double() * (s * (B0[i] @ DA[i] + DB[i] @ A0[i])).double()).sum().item()
                                             if gW is not None else None)
            per_pair[k].append(row)
    log({"event": "cheap_terms", "sec": time.time() - t0})
    del G["h1"], G["h2"]
    for grp in ("all", "ls"):    # dense gradients no longer needed
        G[grp] = G[grp][:2]
    torch.cuda.empty_cache()

    # joint weights w_i per (direction, norm): pair scale then global merged norm 1
    W8 = {}
    for k in dirs_k:
        for nm in norms:
            kap = [1.0 if nm == "opt" else r["n2"] ** -0.5 for r in per_pair[k]]
            tot = sum(kk * kk * r["n2"] for kk, r in zip(kap, per_pair[k]))
            W8[k, nm] = [kk / tot ** 0.5 for kk in kap]

    # ── GN forms (fp32 model) ──
    bare.float()
    pname = {id(p): nm_ for nm_, p in bare.named_parameters()}
    params = [p for pr in pairs for p in pr]
    keys = [pname[id(p)] for p in params]
    prim = [p.detach() for p in params]

    def joint_tangent(k, w, part):
        DA, DB = D[k]
        out = []
        for i in range(n):
            ta, tb = DA[i], DB[i]
            if part != "full":
                oA, bA = split_outlier(ta, idxA[i], "A")
                oB, bB = split_outlier(tb, idxB[i], "B")
                ta, tb = (oA, oB) if part == "out" else (bA, bB)
            out += [w[i] * ta, w[i] * tb]
        return out

    joint = {}
    tj = time.time()
    with torch.no_grad():
        for k in dirs_k:
            for nm in norms:
                hs = []
                for c in ctx:
                    f = make_logits_fn(bare, keys, c)
                    lg, dzo = torch.func.jvp(f, tuple(prim), tuple(joint_tangent(k, W8[k, nm], "out")))
                    _, dzb = torch.func.jvp(f, tuple(prim), tuple(joint_tangent(k, W8[k, nm], "bulk")))
                    hs.append([x.item() for x in gn_terms(lg, dzo, dzb)])
                    del lg, dzo, dzb
                hs_t = torch.tensor(hs, dtype=torch.float64)
                tok = torch.tensor([int((c["labels"][:, 1:] != -100).sum()) for c in ctx], dtype=torch.float64)
                hoo, hbb, hob = (hs_t.sum(0) / ntok).tolist()
                full = hs_t[:, 0] + hs_t[:, 1] + 2 * hs_t[:, 2]
                half = len(ctx) // 2
                joint[k, nm] = dict(h=hoo + hbb + 2 * hob, h_oo=hoo, h_bb=hbb, h_ob=hob,
                                    h_ctx_half1=(full[:half].sum() / tok[:half].sum()).item() if half else None,
                                    h_ctx_half2=(full[half:].sum() / tok[half:].sum()).item() if half else None)
                log({"event": "joint_gn", "dir": k, "norm": nm, **joint[k, nm], "sec": time.time() - t0})
    sec_joint = time.time() - tj

    # ── noise test: Δ_k = dir(g_k) per pair at merged norm 1, joint /sqrt(n); Δ̄ = mean, ξ_k = Δ_k - Δ̄ ──
    noise = {}
    gbarA, gbarB = G["all"][0], G["all"][1]
    nctx = ctx[:a.noise_ctx]
    ntok_n = sum(int((c["labels"][:, 1:] != -100).sum()) for c in nctx)
    jn = n ** -0.5
    gb_all = None
    if a.noise_gram and noise_k:
        gbd = torch.load(os.path.join(a.shared, "gbatch.pt"))
        assert gbd["start"] == start and gbd["n_g"] == a.n_g
        gb_all = gbd["gb"]
        del gbd
        log({"event": "loaded_gbatch", "nb": len(gb_all), "sec": time.time() - t0})
    for kind in (noise_k if a.noise_gram else []):
        # Grams over the K evaluation draws (joint draw Δ_k = per-pair unit / sqrt(n)):
        #   E_kl = <Δ_k, Δ_l> (merged Frobenius), H_kl = Δ_kᵀ G Δ_l (token-mean GN on noise_ctx sequences),
        #   Gb_bk = <g_b, Δ_k> for each of the n_g held-out batch gradients g_b (ḡ = mean_b g_b).
        tn = time.time()
        K = len(NZ[kind])
        E = torch.zeros(K, K, dtype=torch.float64)
        Gb = torch.zeros(len(gb_all), K, dtype=torch.float64)
        for i in range(n):
            XA = torch.stack([NZ[kind][kd][0][i] for kd in range(K)]).to(dev).double() * jn
            XB = torch.stack([NZ[kind][kd][1][i] for kd in range(K)]).to(dev).double() * jn
            A_, B_, s_ = A0[i].double(), B0[i].double(), scal[i]
            UA = torch.einsum("or,kri->koi", B_, XA)            # B dA_k   (d_out x d_in each; streamed per pair)
            UA = UA + torch.einsum("kor,ri->koi", XB, A_)        # + dB_k A
            U = (s_ * UA).reshape(K, -1)
            E += (U @ U.T).cpu()
            del UA, U
            gA = torch.stack([g_[0][i] for g_ in gb_all]).to(dev).double()
            gB = torch.stack([g_[1][i] for g_ in gb_all]).to(dev).double()
            Gb += (gA.reshape(len(gb_all), -1) @ XA.reshape(K, -1).T + gB.reshape(len(gb_all), -1) @ XB.reshape(K, -1).T).cpu()
            del XA, XB, gA, gB
        H = torch.zeros(K, K, dtype=torch.float64)
        Hs = {k_: torch.zeros(K, K, dtype=torch.float64) for k_ in ("oo", "bb", "ob")}
        parts_k = ("out", "bulk") if a.gram_split else ("full",)

        def tangent(kd, part):
            tang = []
            for i in range(n):
                tA, tB = NZ[kind][kd][0][i].to(dev) * jn, NZ[kind][kd][1][i].to(dev) * jn
                if part != "full":
                    oA, bA = split_outlier(tA, idxA[i], "A")
                    oB, bB = split_outlier(tB, idxB[i], "B")
                    tA, tB = (oA, oB) if part == "out" else (bA, bB)
                tang += [tA, tB]
            return tang
        with torch.no_grad():
            for c in nctx:
                f = make_logits_fn(bare, keys, c)
                cs, p_ = {pt: [] for pt in parts_k}, None
                for kd in range(K):
                    for pt in parts_k:
                        lg, dz = torch.func.jvp(f, tuple(prim), tuple(tangent(kd, pt)))
                        if p_ is None:
                            p_ = torch.softmax(lg.float(), -1)
                        dz = dz.float()
                        cs[pt].append((dz - (p_ * dz).sum(-1, keepdim=True)).to(torch.bfloat16))
                        del lg, dz
                C = {pt: torch.stack(cs[pt]) for pt in parts_k}
                del cs
                for t0_ in range(0, p_.shape[0], 128):
                    pt_ = p_[t0_:t0_ + 128]
                    Ct = {pt: C[pt][:, t0_:t0_ + 128].float() for pt in parts_k}
                    if a.gram_split:
                        o_, b_ = Ct["out"], Ct["bulk"]
                        Hs["oo"] += torch.einsum("ktv,ltv->kl", o_ * pt_, o_).double().cpu()
                        Hs["bb"] += torch.einsum("ktv,ltv->kl", b_ * pt_, b_).double().cpu()
                        Hs["ob"] += torch.einsum("ktv,ltv->kl", o_ * pt_, b_).double().cpu()
                    else:
                        H += torch.einsum("ktv,ltv->kl", Ct["full"] * pt_, Ct["full"]).double().cpu()
                    del Ct
                del C, p_
        if a.gram_split:
            H = Hs["oo"] + Hs["bb"] + Hs["ob"] + Hs["ob"].T
        H /= ntok_n
        noise[kind] = dict(K=K, ntok=ntok_n, E=E.tolist(), H=H.tolist(), Gb=Gb.tolist(), sec=time.time() - tn, gram=True,
                           **({f"H_{k_}": (v / ntok_n).tolist() for k_, v in Hs.items()} if a.gram_split else {}))
        log({"event": "noise_gram", "dir": kind, "sec": time.time() - tn})
        json.dump(dict(partial=True, args=vars(a), noise=noise, snr_rel=snr_rel), open(a.out + ".partial", "w"))
        torch.cuda.empty_cache()
    for kind in ([] if a.noise_gram else noise_k):
        tn = time.time()
        K = len(NZ[kind])
        mA = [sum(NZ[kind][kd][0][i] for kd in range(K)).to(dev) * (jn / K) for i in range(n)]
        mB = [sum(NZ[kind][kd][1][i] for kd in range(K)).to(dev) * (jn / K) for i in range(n)]

        def parts(tA, tB):
            o, b_ = [], []
            for i in range(n):
                oA, bA = split_outlier(tA[i], idxA[i], "A")
                oB, bB = split_outlier(tB[i], idxB[i], "B")
                o += [oA, oB]
                b_ += [bA, bB]
            return o, b_

        def norms2(tA, tB):
            tot = out = 0.0
            for i in range(n):
                tot += merged_inner(A0[i], B0[i], scal[i], tA[i], tB[i], tA[i], tB[i])
                oA, _ = split_outlier(tA[i], idxA[i], "A")
                oB, _ = split_outlier(tB[i], idxB[i], "B")
                out += merged_inner(A0[i], B0[i], scal[i], oA, oB, oA, oB)
            return tot, out

        def xi(kd):
            return ([NZ[kind][kd][0][i].to(dev) * jn - mA[i] for i in range(n)],
                    [NZ[kind][kd][1][i].to(dev) * jn - mB[i] for i in range(n)])

        g1 = sum(first_order(gbarA[i], gbarB[i], mA[i], mB[i]) for i in range(n))
        g1_draws = [sum(first_order(gbarA[i], gbarB[i], NZ[kind][kd][0][i].to(dev) * jn, NZ[kind][kd][1][i].to(dev) * jn)
                        for i in range(n)) for kd in range(K)]
        nbar2, nbar2_out = norms2(mA, mB)
        nd2 = [norms2([NZ[kind][kd][0][i].to(dev) * jn for i in range(n)],
                      [NZ[kind][kd][1][i].to(dev) * jn for i in range(n)])[0] for kd in range(K)]
        nxi = [norms2(*xi(kd)) for kd in range(K)]
        hm = torch.zeros(3, dtype=torch.float64)
        hx = torch.zeros(K, 3, dtype=torch.float64)
        with torch.no_grad():
            for c in nctx:
                f = make_logits_fn(bare, keys, c)
                o, b_ = parts(mA, mB)
                lg, dzo = torch.func.jvp(f, tuple(prim), tuple(o))
                _, dzb = torch.func.jvp(f, tuple(prim), tuple(b_))
                hm += torch.tensor([x.item() for x in gn_terms(lg, dzo, dzb)])
                del dzo, dzb
                for kd in range(K):
                    o, b_ = parts(*xi(kd))
                    _, dzo = torch.func.jvp(f, tuple(prim), tuple(o))
                    _, dzb = torch.func.jvp(f, tuple(prim), tuple(b_))
                    hx[kd] += torch.tensor([x.item() for x in gn_terms(lg, dzo, dzb)])
                    del dzo, dzb
                del lg
        hm /= ntok_n
        hx /= ntok_n
        hfull_x = hx[:, 0] + hx[:, 1] + 2 * hx[:, 2]
        h_bar = (hm[0] + hm[1] + 2 * hm[2]).item()
        h_noise = (hfull_x.sum() / (K - 1)).item()                   # E ξᵀHξ for one draw (unbiased)
        half = K // 2
        h_noise_halves = [(hfull_x[:half].mean() * K / (K - 1)).item(), (hfull_x[half:].mean() * K / (K - 1)).item()]
        xi2 = sum(x[0] for x in nxi) / (K - 1)
        xi2_out = sum(x[1] for x in nxi) / (K - 1)
        mu2 = nbar2 - xi2 / K
        h_sig = h_bar - h_noise / K
        htot = h_sig + h_noise
        en2 = sum(nd2) / K
        rec = dict(K=K, ntok=ntok_n, g1=g1, g1_draw_sd=float(torch.tensor(g1_draws).std()),
                   mean_draw_norm2=en2, mean_norm2_raw=nbar2, signal_fraction=mu2 / en2,
                   xi_norm2=xi2, xi_norm2_out_share=xi2_out / xi2, mean_norm2_out=nbar2_out,
                   h_bar_raw=h_bar, h_signal=h_sig, h_noise=h_noise, h_noise_halves=h_noise_halves,
                   h_signal_shares=dict(oo=(hm[0] / h_bar).item(), bb=(hm[1] / h_bar).item(), two_ob=(2 * hm[2] / h_bar).item()),
                   h_noise_shares=dict(oo=(hx[:, 0].sum() / hfull_x.sum()).item(), bb=(hx[:, 1].sum() / hfull_x.sum()).item(),
                                       two_ob=(2 * hx[:, 2].sum() / hfull_x.sum()).item()),
                   c_noise=h_noise / xi2, c_signal=h_sig / mu2 if mu2 > 0 else None,
                   eta_star=g1 / htot, dL_star=-g1 * g1 / (2 * htot),
                   eta_star_signal_only=g1 / h_sig if h_sig > 0 else None, sec=time.time() - tn)
        noise[kind] = rec
        log({"event": "noise", "dir": kind, **rec})
        del mA, mB
        torch.cuda.empty_cache()

    # per-pair GN (tangent on one pair; c_i is invariant to the pair weighting)
    tp = time.time()
    npair = n if a.pair_limit <= 0 else min(n, a.pair_limit)
    if ctx_pair:
        with torch.no_grad():
            for i in range(npair):
                A, B = pairs[i]
                kk = [pname[id(A)], pname[id(B)]]
                fs = [make_logits_fn(bare, kk, c) for c in ctx_pair]
                for k in dirs_pp:
                    DA, DB = D[k]
                    h = 0.0
                    for f in fs:
                        lg, dz = torch.func.jvp(f, (A.detach(), B.detach()), (DA[i], DB[i]))
                        h += gn_terms(lg, dz).item()
                        del lg, dz
                    per_pair[k][i]["h"] = h / ntok_pair
                if i % 16 == 0:
                    log({"event": "pair_gn", "i": i, "sec": time.time() - t0})
    sec_pair = time.time() - tp

    # ── line search (whole model fp32, TF32 off: in bf16 the loss along a direction jitters at ~1e-4, the size of
    #    the decreases measured; same batch-mean-of-micro-batch-mean loss the gradients were taken of) ──
    model.eval()
    fp = lambda v: v.to(dev).float() if torch.is_floating_point(v) else v.to(dev)
    loss_batches = [[{kk: fp(v) for kk, v in mbt.items()} for mbt in bt] for bt in loss_batches]

    @torch.no_grad()
    def heldout_loss():
        tot = 0.0
        for bt in loss_batches:
            for mbt in bt:
                tot += model(**mbt).loss.float().item()
        return tot / (len(loss_batches) * accum)

    @torch.no_grad()
    def set_step(k, w, t):
        for i, (A, B) in enumerate(pairs):
            if k is None:
                A.copy_(A0[i]); B.copy_(B0[i])
            else:
                A.copy_(A0[i] - t * w[i] * D[k][0][i])
                B.copy_(B0[i] - t * w[i] * D[k][1][i])

    set_step(None, None, 0)
    # no line-search directions (noise-only shard): skip the three 64-sequence held-out evaluations
    L0 = heldout_loss() if dirs_k else None
    L0_repeat = heldout_loss() if dirs_k else None
    tl = time.time()
    rows = []
    for k in dirs_k:
        for nm in norms:
            w = W8[k, nm]
            pp = per_pair[k]
            sq = lambda key: sum(wi * r[key] for wi, r in zip(w, pp))
            sq2 = lambda key: sum(wi * wi * r[key] for wi, r in zip(w, pp))
            J = joint[k, nm]
            g1, b, h = sq("g1"), sq2("b"), J["h"]
            heff = h + 2 * b
            tstar = g1 / heff if heff > 0 else g1 / h
            curve = {}
            for m_ in grid:
                set_step(k, w, m_ * tstar)
                curve[m_ * tstar] = heldout_loss() - L0
            set_step(None, None, 0)
            ts = torch.tensor(list(curve), dtype=torch.float64)
            ys = torch.tensor(list(curve.values()), dtype=torch.float64)
            qa, qb = torch.linalg.lstsq(torch.stack([-ts, ts ** 2], 1), ys.unsqueeze(1)).solution.squeeze(1).tolist()
            best_t = min(curve, key=curve.get)
            g1_ls, b_ls = sq("g1_ls"), sq2("b_ls")
            row = dict(direction=k, norm=nm, g1=g1, a=g1, c=h, b=b, h_eff=heff,
                       pred_gn=g1 * g1 / (2 * h), pred_eff=(g1 * g1 / (2 * heff) if heff > 0 else None), t_star=tstar,
                       g1_h1=sq("g1_h1"), g1_h2=sq("g1_h2"), b_h1=sq2("b_h1"), b_h2=sq2("b_h2"),
                       g1_ls=g1_ls, b_ls=b_ls,
                       pred_ls_eff=(g1_ls * g1_ls / (2 * (h + 2 * b_ls)) if h + 2 * b_ls > 0 else None),
                       g1_out=sq("g1_out"), g1_bulk=sq("g1_bulk"),
                       n2_out=sq2("n2_out"), n2_bulk=sq2("n2_bulk"),
                       n2_A=sq2("n2_A"), n2_B=sq2("n2_B"),
                       ls_curve={str(t): v for t, v in curve.items()},
                       ls_pred_curve={str(t): -g1_ls * t + (b_ls + h / 2) * t * t for t in curve},
                       ls_best_t=best_t, ls_best_dL=curve[best_t],
                       ls_quadfit=dict(slope=qa, curv2=2 * qb, t_star=(qa / (2 * qb) if qb > 0 else None),
                                       dL_star=(-qa * qa / (4 * qb) if qb > 0 else None)),
                       **{kk: v for kk, v in J.items() if kk != "h"})
            row["share_g1_out"] = row["g1_out"] / g1
            row["share_n2_out"] = row["n2_out"]
            row["share_h_oo"] = J["h_oo"] / h
            row["share_h_bb"] = J["h_bb"] / h
            row["share_h_2ob"] = 2 * J["h_ob"] / h
            rows.append(row)
            log({"event": "direction", **{kk: v for kk, v in row.items() if "curve" not in kk},
                 "sec": time.time() - t0})
    sec_ls = time.time() - tl
    L0_end = heldout_loss() if dirs_k else None

    for k in dirs_k:   # per-pair derived
        for r in per_pair[k]:
            r["a"] = r["g1"] / r["n2"] ** 0.5
            if "h" in r:
                r["c"] = r["h"] / r["n2"]
                # g1², h and b all scale with the pair's squared step size, so these are weighting-invariant
                r["pred_gn"] = r["g1"] ** 2 / (2 * r["h"]) if r["h"] > 0 else None
                heff = r["h"] + 2 * r["b"]
                r["pred_eff"] = r["g1"] ** 2 / (2 * heff) if heff > 0 else None
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "lora_playground/cond_decomp.py",
                            "scripts/diag/dimuon_cond_onestep.py"], capture_output=True, text=True).stdout.strip()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(args=vars(a), ckpt_cfg=cfg, ckpt_step=step_ckpt, noise=noise, snr_f=snr_log, snr_rel=snr_rel, fhat_cos=fhat_cos, kfac_ntok=kf_tok, data_start=start,
                   fresh=(dict(grad_norm=gnorm, clip=clip, beta1=beta1) if fresh_k else None), git_commit=commit, source_dirty=bool(dirty),
                   n_pairs=n, ntok_ctx=ntok, ntok_ctx_pair=ntok_pair, L0=L0, L0_repeat=L0_repeat, L0_end=L0_end,
                   sec=dict(total=time.time() - t0, joint_gn=sec_joint, pair_gn=sec_pair, line_search=sec_ls),
                   joint=rows, per_pair=per_pair), open(a.out, "w"), indent=1)
    log({"event": "done", "out": a.out, "L0": L0, "L0_repeat": L0_repeat, "L0_end": L0_end, "sec": time.time() - t0})


if __name__ == "__main__":
    main()

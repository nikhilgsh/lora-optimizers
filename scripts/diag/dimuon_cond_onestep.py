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
from lora_playground.cond_decomp import (DIRECTIONS, bilinear, factor_direction, first_order, gn_terms, merged_inner,
                                         outlier_index, split_outlier)
from lora_playground.data import PackingCollator
from lora_playground.training_kernel import build_peft_model
from lora_playground.utils import collect_lora_pairs_named

NORMS = ("opt", "pair")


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
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    cfg = ckpt_cfg(a.ckpt)
    dirs_k = a.directions.split(",")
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

    # ── gradients: factor (fp32 adapters) + dense base weights, per group, mean over batches of the batch loss ──
    model.train()
    for (A, B), W in zip(pairs, Ws):
        for p in (A, B, W):
            p.requires_grad_(True)

    def grads(batches):
        gA = [torch.zeros_like(x) for x in A0]
        gB = [torch.zeros_like(x) for x in B0]
        gW = [torch.zeros(W.shape, dtype=torch.float32, device=dev) for W in Ws]
        for bt in batches:
            for mbt in bt:
                loss = model(**{k: v.to(dev, non_blocking=True) for k, v in mbt.items()}).loss / (accum * len(batches))
                loss.backward()
                for i, ((A, B), W) in enumerate(zip(pairs, Ws)):
                    gA[i].add_(A.grad)
                    gB[i].add_(B.grad)
                    gW[i].add_(W.grad.float())
                    A.grad = B.grad = W.grad = None
        return gA, gB, gW

    h1 = a.n_g // 2
    G = {"h1": grads(g_batches[:h1])}
    log({"event": "grads", "group": "h1", "sec": time.time() - t0})
    G["h2"] = grads(g_batches[h1:])
    G["ls"] = grads(loss_batches)
    if fresh_k:
        gfA, gfB, _ = grads(fresh_batches)
        gnorm = sum((x.double() ** 2).sum() for x in gfA + gfB).sqrt().item()
        clip = min(1.0, a.max_grad_norm / gnorm) if a.max_grad_norm > 0 else 1.0
    log({"event": "grads", "group": "h2+ls", "sec": time.time() - t0})
    for (A, B), W in zip(pairs, Ws):
        for p in (A, B, W):
            p.requires_grad_(False)
            p.grad = None
    G["all"] = tuple([0.5 * (x + y) for x, y in zip(G["h1"][j], G["h2"][j])] for j in range(3))
    torch.cuda.empty_cache()

    # ── directions, outlier splits, per-pair cheap terms ──
    idxA = [outlier_index(MA[i], "A", a.outlier_frac) for i in range(n)]
    idxB = [outlier_index(MB[i], "B", a.outlier_frac) for i in range(n)]
    D = {k: ([factor_direction(MA[i], k, "A", a.precision) for i in range(n)],
             [factor_direction(MB[i], k, "B", a.precision) for i in range(n)]) for k in dirs_k}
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
                row["b" + sfx] = bilinear(gW, s, DA[i], DB[i])
                if grp == "all":
                    row["g1_out"] = first_order(gA, gB, oA, oB)
                    row["g1_bulk"] = first_order(gA, gB, bA, bB)
                    row["g1_dense_check"] = (gW.double() * (s * (B0[i] @ DA[i] + DB[i] @ A0[i])).double()).sum().item()
            per_pair[k].append(row)
    log({"event": "cheap_terms", "sec": time.time() - t0})
    del G["h1"], G["h2"]
    for grp in ("all", "ls"):    # dense gradients no longer needed
        G[grp] = G[grp][:2]
    torch.cuda.empty_cache()

    # joint weights w_i per (direction, norm): pair scale then global merged norm 1
    W8 = {}
    for k in dirs_k:
        for nm in NORMS:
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
            for nm in NORMS:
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
    L0 = heldout_loss()
    L0_repeat = heldout_loss()
    tl = time.time()
    rows = []
    for k in dirs_k:
        for nm in NORMS:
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
    L0_end = heldout_loss()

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
    json.dump(dict(args=vars(a), ckpt_cfg=cfg, ckpt_step=step_ckpt,
                   fresh=(dict(grad_norm=gnorm, clip=clip, beta1=beta1) if fresh_k else None), git_commit=commit, source_dirty=bool(dirty),
                   n_pairs=n, ntok_ctx=ntok, ntok_ctx_pair=ntok_pair, L0=L0, L0_repeat=L0_repeat, L0_end=L0_end,
                   sec=dict(total=time.time() - t0, joint_gn=sec_joint, pair_gn=sec_pair, line_search=sec_ls),
                   joint=rows, per_pair=per_pair), open(a.out, "w"), indent=1)
    log({"event": "done", "out": a.out, "L0": L0, "L0_repeat": L0_repeat, "L0_end": L0_end, "sec": time.time() - t0})


if __name__ == "__main__":
    main()

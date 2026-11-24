"""Per-pair step equivalence of the recipe optimizer's performance options on a production checkpoint.

Loads a kl-lowrank-polar-lora checkpoint through the production optimizer (build_optimizer_from_args +
apply_checkpoint), takes one gradient of `--n_micro` microbatches of held-out training rows, and for each variant
re-applies the checkpoint, sets the same gradient and calls optimizer.step() (eager). The applied step (dA, dB) of
every pair is captured at `_foreach_add_cast` (before the cast into the parameter dtype), together with the
sketch Ny after the step. Variants:
  ref           this tree's default
  apply|sketch|mfro|all   cw_lowp_gemms parts (set on the built optimizer; skipped on a tree without the option)
  notf32                  TF32 off for that variant (e.g. ref+notf32, fold+notf32: the exact-arithmetic arbiter)
  fold, mfrostate         cw_fold_apply, cw_mfro_gram_resync (state re-formed exactly at the step); '+'-joined
                          with lowp parts, e.g. fold+mfrostate+apply_fp16+sketch_fp16+mfro_fp16
Also records, per (group, side), the relative error of the bf16 sketch increment Zwᵀ[Zw U | Zw G] against fp32, and,
with --post_refresh, a second step after a forced refresh (so the sketch variant's Ny reaches the update).

Writes <out>.pt (per-variant per-pair dA, dB, Ny) and prints per-variant: min per-pair cosine of the concatenated
(dA, dB) against ref, max |‖d‖/‖d_ref‖ - 1|, max ‖d - d_ref‖/‖d_ref‖. `--compare other.pt` compares this
tree's ref against another tree's ref (bitwise check of the default path across code versions).

  python scripts/bench/perf_fixes_equiv.py --ckpt <ckpt_step562> --out results/timing/perf_equiv/after
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import time

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

import lora_playground.optim as optim_mod
from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
from lora_playground.data import PackingCollator

T0 = time.time()


def log(**d):
    d["sec"] = round(time.time() - T0, 1)
    print(json.dumps(d), flush=True)


def run_args(ckpt):
    from lora_playground.train import make_parser
    cmd = json.load(open(os.path.join(ckpt, "meta.json")))["cfg_snapshot"]["command"]
    a = make_parser().parse_args(shlex.split(cmd)[1:])
    a.compile = False
    a.checkpoint_dir = a.resume_from = None
    return a, cmd


def compare(ref, var):
    """Per pair: cosine of concatenated (dA, dB), |‖d‖/‖d_ref‖ - 1|, ‖d - d_ref‖/‖d_ref‖."""
    cos, nrm, err = [], [], []
    for (a0, b0), (a1, b1) in zip(ref, var):
        x = torch.cat([a0.flatten(), b0.flatten()]).double()
        y = torch.cat([a1.flatten(), b1.flatten()]).double()
        cos.append((x @ y / (x.norm() * y.norm()).clamp_min(1e-300)).item())
        nrm.append(abs((y.norm() / x.norm()).item() - 1.0))
        err.append(((y - x).norm() / x.norm()).item())
    return {"min_cos": min(cos), "max_norm_dev": max(nrm), "max_rel_err": max(err),
            "median_rel_err": sorted(err)[len(err) // 2], "bitwise": all(e == 0.0 for e in err)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_micro", type=int, default=8, help="microbatches (of the run's batch_size) in the gradient")
    ap.add_argument("--data_offset", type=int, default=300_000)
    ap.add_argument("--variants", default="ref,apply,sketch,mfro,all")
    ap.add_argument("--post_refresh", action="store_true")
    ap.add_argument("--ref_variant", default="ref", help="the variant every other one is compared against")
    ap.add_argument("--grads_file", default=None, help="load the gradient from here if it exists, else save it "
                    "(so two trees step on the SAME gradient: a re-run backward is not bitwise)")
    ap.add_argument("--operand_stats", action="store_true",
                    help="record max|x| and the fraction of 0 < |x| < 6.1e-5 (fp16 subnormal) of the fp16-candidate "
                         "GEMM operands (fold apply input a and its k-projection, sketch input Zw, merged_fro "
                         "operands A, B, dA, dB) during every variant's step; printed as event operand_stats")
    ap.add_argument("--compare", default=None, help="another tree's <out>.pt: compare the two refs")
    ap.add_argument("--gram_probe", action="store_true",
                    help="at every fold call (variant with 'fold'), the msign Gram z zᵀ = a R^-1 aᵀ formed four ways vs "
                         "fp64: from z in TF32 (production), from a as a aᵀ + P C2 Pᵀ in IEEE fp32 and in TF32, and the "
                         "cancellation ratio ‖a aᵀ‖_F / ‖z zᵀ‖_F; printed as event gram_probe per group side")
    a = ap.parse_args(argv)
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True          # production (train.py) setting
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    ra, cmd = run_args(a.ckpt)
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare = peft.bare_model
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    ck = read_checkpoint(a.ckpt, adapter_in_memory=True)
    apply_checkpoint(ck, bare_model=bare, optimizer=opt)
    has_opt = hasattr(opt, "cw_lowp_gemms")
    log(event="loaded", step=int(opt.pair_state[0]["step"]), pairs=len(opt.pairs), has_bf16_option=has_opt,
        param_dtype=str(opt.pairs[0][0].dtype))

    # ── one gradient (fixed for every variant) ──
    params = [p for A, B in opt.pairs for p in (A, B)]
    for p in bare.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    bare.train()
    ds = load_from_disk(os.path.join(ra.data_dir, "train"))
    rows = ds.select(range(a.data_offset, a.data_offset + a.n_micro * ra.batch_size))
    coll = PackingCollator(seq_length=ra.max_seq_length, mask_dtype=torch.bfloat16)
    for b in DataLoader(rows, batch_size=ra.batch_size, shuffle=False, num_workers=0, collate_fn=coll):
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            (bare(**b).loss / a.n_micro).backward()
    if a.grads_file and os.path.exists(a.grads_file):
        grads = [g.to(dev) for g in torch.load(a.grads_file)]
        log(event="grads_loaded", path=a.grads_file)
    else:
        grads = [p.grad.detach().clone() for p in params]
        if a.grads_file:
            torch.save([g.cpu() for g in grads], a.grads_file)
    log(event="grad", n_micro=a.n_micro, grad_l2=torch.stack([g.float().norm() for g in grads]).norm().item())

    captured = []
    orig_add = optim_mod._foreach_add_cast

    def rec_add(ps, d):
        captured.append(d.detach().float().clone())
        return orig_add(ps, d)

    optim_mod._foreach_add_cast = rec_add

    def one_step():
        captured.clear()
        for p, g in zip(params, grads):
            p.grad = g.clone()
        opt.step()
        torch.cuda.synchronize()
        # captured: [dA_group0, dB_group0, dA_group1, ...] in group order; map back to pairs
        out = [None] * len(opt.pairs)
        groups = {}
        for i, (A, B) in enumerate(opt.pairs):
            groups.setdefault((A.shape[1], B.shape[0]), []).append(i)
        assert len(captured) == 2 * len(groups), (len(captured), len(groups))
        for gi, idxs in enumerate(groups.values()):
            dA, dB = captured[2 * gi], captured[2 * gi + 1]
            for j, i in enumerate(idxs):
                out[i] = (dA[j].cpu(), dB[j].cpu())
        return out

    def ny_state():
        return {f"{k}": s["Ny"].float().cpu().clone() for k, s in getattr(opt, "_lr_store", {}).items()}

    stats = {}

    def rec_stat(name, x):
        x = x.detach().float()
        ax = x.abs()
        nz = (ax > 0).sum().clamp_min(1)
        st = stats.setdefault(name, {"amax": 0.0, "sub_frac": 0.0})
        st["amax"] = max(st["amax"], ax.amax().item())
        st["sub_frac"] = max(st["sub_frac"], (((ax > 0) & (ax < 6.1e-5)).sum() / nz).item())

    if a.operand_stats:
        LRc = optim_mod.LowRankCurvatureWhitenLoRA
        orig_isq2, orig_obs, orig_mfro = LRc._lowrank_isq2, LRc._lowrank_observe, optim_mod.merged_fro_step

        def isq2(lr, side, x):
            rec_stat(f"fold_a_{side}", x)
            U = lr[side][0]
            rec_stat(f"fold_aU_{side}", (x @ U) if side == "A" else (U.transpose(-2, -1) @ x))
            rec_stat(f"fold_aUC2_{side}", ((x @ U) @ lr[side + "_sq"]) if side == "A"
                else (lr[side + "_sq"] @ (U.transpose(-2, -1) @ x)))
            return orig_isq2(lr, side, x)

        def obs(self, idxs, gA, PAinv, gB, QBinv, cb, lr=None):
            r = gA.shape[1]
            for side, Z in (("A", gA / r ** 0.5), ("B", gB.transpose(-2, -1) / r ** 0.5)):
                rec_stat(f"sketch_Zw_{side}", Z * self._store(idxs, side)["Dw"].rsqrt().unsqueeze(1))
            return orig_obs(self, idxs, gA, PAinv, gB, QBinv, cb, lr)

        def mfro(A, B, WA, WB, lr, *args, **kw):
            rec_stat("mfro_A", A); rec_stat("mfro_B", B)
            rec_stat("mfro_dA", WA / WA.flatten(1).norm(dim=1).view(-1, 1, 1))
            rec_stat("mfro_dB", WB / WB.flatten(1).norm(dim=1).view(-1, 1, 1))
            return orig_mfro(A, B, WA, WB, lr, *args, **kw)
        LRc._lowrank_isq2, LRc._lowrank_observe, optim_mod.merged_fro_step = staticmethod(isq2), obs, mfro

    if a.gram_probe:
        LRp = optim_mod.LowRankCurvatureWhitenLoRA
        orig_zy = LRp._lowrank_zy

        def gram_forms(a_, U, kmh, C2, side):
            """(G_true fp64, dict of candidate Grams). A: a (n, r, d), right-applied; B: a (n, d, r), left-applied."""
            x = a_ if side == "A" else a_.transpose(-2, -1)                  # (n, r, d) either way
            xd, Ud, C2d = x.double(), U.double(), C2.double()
            Kd = kmh.double()
            Pd = xd @ Ud                                                      # (n, r, k)
            PCd = (Pd @ Kd) if Kd.dim() == 3 else Pd * Kd.unsqueeze(1)
            zd = xd + PCd @ Ud.transpose(-2, -1)
            Gt = zd @ zd.transpose(-2, -1)
            out = {}
            prev = torch.backends.cuda.matmul.allow_tf32
            for name, tf in (("z_tf32", True), ("a_ieee", False), ("a_tf32", True)):
                torch.backends.cuda.matmul.allow_tf32 = tf
                if name == "z_tf32":
                    P = x @ U
                    PC = (P @ kmh) if kmh.dim() == 3 else P * kmh.unsqueeze(1)
                    z = x + PC @ U.transpose(-2, -1)
                    out[name] = (z @ z.transpose(-2, -1)).double()
                else:
                    P = x @ U
                    out[name] = (x @ x.transpose(-2, -1) + (P @ C2) @ P.transpose(-2, -1)).double()
            torch.backends.cuda.matmul.allow_tf32 = prev
            ratio = ((xd @ xd.transpose(-2, -1)).flatten(1).norm(dim=1) / Gt.flatten(1).norm(dim=1))
            return Gt, out, ratio

        def zy_probe(lr, side, a_):
            U, _, kmh = lr[side]
            Gt, out, ratio = gram_forms(a_.float(), U.float(), kmh.float(), lr[side + "_sq"].float(), side)
            ev_t = torch.linalg.eigvalsh(Gt)
            rec = {"side": side, "n": int(a_.shape[0]), "cancel_ratio_max": ratio.max().item(),
                   "cancel_ratio_med": ratio.median().item(), "true_min_eig_rel": (ev_t[:, 0] / ev_t[:, -1]).min().item()}
            for k_, G in out.items():
                err = ((G - Gt).flatten(1).norm(dim=1) / Gt.flatten(1).norm(dim=1))
                ev = torch.linalg.eigvalsh(0.5 * (G + G.transpose(-2, -1)))
                rec[f"{k_}_relerr_max"] = err.max().item()
                rec[f"{k_}_min_eig_rel"] = (ev[:, 0] / ev[:, -1]).min().item()
            log(event="gram_probe", **rec)
            return orig_zy(lr, side, a_)
        LRp._lowrank_zy = staticmethod(zy_probe)

    res, rows_out = {}, {}
    for v in a.variants.split(","):
        if not v.startswith("ref") and not has_opt:
            continue
        apply_checkpoint(ck, bare_model=bare, optimizer=opt)
        opt._lr_cache = {}
        if has_opt:
            toks = set() if v == "ref" else set(v.split("+")) - {"ref"}
            # "notf32": every fp32 product of this variant in full fp32 (TF32 off): the arbiter between two
            # TF32 variants (which of them is closer to the exact step)
            torch.backends.cuda.matmul.allow_tf32 = "notf32" not in toks
            toks.discard("notf32")
            opt.msign_precision = "fp16" if "msign16" in toks else "fp32"      # msign iterations in fp16
            toks.discard("msign16")
            # "diag_<x>": LORA_F2_DIAG knobs of the fold_2pass path for this variant (e.g. diag_qa_tf32x3)
            dg = {x for x in toks if x.startswith("diag_")}
            os.environ["LORA_F2_DIAG"] = ",".join(x[5:] for x in sorted(dg))
            toks -= dg
            fold, mstate = "fold" in toks, "mfrostate" in toks
            if fold and not any("UtU" in st for st in opt._lr_store.values()):
                opt._fold_init(True)                    # validates the config and forms UᵀU
            opt._fold_on = fold
            opt.cw_mfro_gram_resync, opt._mfro_grams = (100 if mstate else 0), {}
            opt._lowp_parts = frozenset(toks - {"fold", "mfrostate"})
            # the kernel switches are decided at construction from cw_lowp_gemms; mirror that per variant
            from lora_playground.kernels import triton_dot_ok
            opt._fold_fused = "fold_fused" in toks and triton_dot_ok()
            opt._fold_zfree_kernel = "fold_zfree" in toks and triton_dot_ok()
        t = time.time()
        d1 = one_step()
        rec = {"d1": d1, "ny": ny_state(), "sec": time.time() - t}
        if a.post_refresh:
            opt._lowrank_refresh(force=True)
            rec["d2"] = one_step()
        res[v] = rec
        log(event="variant", v=v, sec=round(rec["sec"], 2))
    optim_mod._foreach_add_cast = orig_add
    if a.operand_stats:
        for k, v in sorted(stats.items()):
            log(event="operand_stats", name=k, **v)

    ref = res[a.ref_variant]
    for v, rec in res.items():
        if v == a.ref_variant:
            continue
        row = {"step1": compare(ref["d1"], rec["d1"])}
        if a.post_refresh:
            row["step2_after_refresh"] = compare(ref["d2"], rec["d2"])
        row["ny_rel_err_max"] = max(((rec["ny"][k] - ref["ny"][k]).norm() / ref["ny"][k].norm()).item()
                                    for k in ref["ny"])
        rows_out[v] = row
        log(event="equiv", v=v, **row)

    # ── bf16 sketch increment vs fp32, on this gradient (one-sided: Z = g / sqrt(r)) ──
    inc = {}
    if has_opt and opt.rr_est_identity:
        apply_checkpoint(ck, bare_model=bare, optimizer=opt)
        opt._lr_cache = {}
        groups = {}
        for i, (A, B) in enumerate(opt.pairs):
            groups.setdefault((A.shape[1], B.shape[0]), []).append(i)
        for idxs in groups.values():
            gA = torch.stack([grads[2 * i].float() for i in idxs])
            gB = torch.stack([grads[2 * i + 1].float() for i in idxs])
            r = gA.shape[1]
            for side, Z in (("A", gA / r ** 0.5), ("B", gB.transpose(-2, -1) / r ** 0.5)):
                s = opt._store(idxs, side)
                Zw = Z * s["Dw"].rsqrt().unsqueeze(1)
                U, G = opt._U(s), opt._G(s, idxs, side)
                f = Zw.transpose(-2, -1) @ torch.cat([Zw @ U, Zw @ G], -1)
                bf = torch.bfloat16
                Zl = Zw.to(bf)
                h = (Zl.transpose(-2, -1) @ torch.cat([Zl @ U.to(bf), Zl @ G.to(bf)], -1)).float()
                e = ((h - f).flatten(1).norm(dim=1) / f.flatten(1).norm(dim=1)).max().item()
                # the bf16 storage rounding Ny already pays every step, relative to Ny
                Ny = s["Ny"].float()
                Ny_new = Ny * opt.curvature_beta + (1 - opt.curvature_beta) * f
                st = ((Ny_new.to(bf).float() - Ny_new).flatten(1).norm(dim=1) / Ny_new.flatten(1).norm(dim=1)).max().item()
                inc_err_in_ny = (((1 - opt.curvature_beta) * (h - f)).flatten(1).norm(dim=1)
                                 / Ny_new.flatten(1).norm(dim=1)).max().item()
                inc[f"{tuple(idxs)[:2]}..{side}"] = {"inc_rel_err": e, "inc_err_rel_to_Ny": inc_err_in_ny,
                                                     "storage_rounding_rel_to_Ny": st}
        log(event="sketch_increment", **{"max_inc_rel_err": max(x["inc_rel_err"] for x in inc.values()),
                                         "max_inc_err_rel_to_Ny": max(x["inc_err_rel_to_Ny"] for x in inc.values()),
                                         "max_storage_rounding_rel_to_Ny": max(
                                             x["storage_rounding_rel_to_Ny"] for x in inc.values())})

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"ref_d1": ref["d1"], "ref_d2": ref.get("d2"), "ref_ny": ref["ny"]}, a.out + ".pt")
    summary = {"ckpt": a.ckpt, "command": cmd, "args": vars(a), "equiv": rows_out, "sketch_increment": inc}
    if a.compare:
        other = torch.load(a.compare, weights_only=False)
        summary["vs_other_ref_step1"] = compare(other["ref_d1"], ref["d1"])
        if other.get("ref_d2") is not None and ref.get("d2") is not None:
            summary["vs_other_ref_step2"] = compare(other["ref_d2"], ref["d2"])
        summary["vs_other_ny_rel_err_max"] = max(((ref["ny"][k] - other["ref_ny"][k]).norm()
                                                  / other["ref_ny"][k].norm()).item() for k in ref["ny"])
        log(event="vs_other", **{k: v for k, v in summary.items() if k.startswith("vs_other")})
    with open(a.out + ".json", "w") as fo:
        json.dump(summary, fo, indent=1, default=str)


if __name__ == "__main__":
    main()

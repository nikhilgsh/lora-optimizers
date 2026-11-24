"""Accuracy of the "wfree" algebra (the merged rule's self Gram W Wᵀ from pass-1 r x r / r x k quantities instead of W)
on the fold_2pass operands of a recipe step, in the optimizer warm worker:
    mu-worker run --dir <wt>/.optworker --wait --reload scripts.bench.wfree_check -- --micro scripts.bench.wfree_check
        [--ckpt <recipe ckpt dir>]
What W is (LowRankCurvatureWhitenLoRA._fold_2pass_W, rr_identity): per side, small-side orientation X = s_a a
(A: (n, r, d_in); B: aᵀ), V = P C2 with P = X U, Q = Q_total / s_a, D = the unwhiten diagonal (Q_w on A's columns,
P_w on B's rows), and pass 2 forms W = Q (X + V Uᵀ) diag(D) (the k-sized term from fp16 U, M = Q V).
Algebra:  W Wᵀ = Q Y Qᵀ,  Y = X D² Xᵀ + V (Uᵀ D² Xᵀ) + (X D² U) Vᵀ + V (Uᵀ D² U) Vᵀ  (D sits between, so the
D²-weighted products replace a aᵀ, a U, UᵀU). Compared against fp64 W Wᵀ from the same operands: (1) today's path, pass-2 W
then the TF32 mgram Gram; (2) the algebra with every product in plain fp32 (no TF32: its best case); (3) the algebra
with Y in fp64 and only Q Y Qᵀ in fp32 (the floor from the Q sandwich alone).
Reported per side: relative Frobenius error of W Wᵀ and of tr W Wᵀ = ||W||_F², Y_cancel = ||X D|| / ||(X + V Uᵀ) D||,
and amp = ||Q||_F ||Y_lin||_F / ||W||_F (Y_lin = (X + V Uᵀ) D), the error amplification of forming W Wᵀ through Q.
Harness mode: recipe_b16 synthetic state (lowrank grads). --ckpt: the checkpoint's run (its command, the fold_2pass
flags added) restored through the production optimizer, one production-batch gradient, one eager step."""
import argparse
import json
import os
import shlex

import torch

EXTRA = ("--cw_fold_apply --cw_lowp_gemms fold_fp16,fold_zfree,fold_rrestart,fold_2pass --cw_step_fuse mfro "
         "--msign_precision fp16k")


def _harness_steps(a, capture):
    from scripts.bench import optim_step_fast as OSF
    torch._dynamo.reset()
    m, opt, _ = OSF.build("recipe_b16", "--cw_mfro_gram_resync 100 --cw_stacked_state --lowrank_state fp32 "
                          "--lowrank_refresh_core ns " + EXTRA)
    opt._step_compiled = None                                                  # eager: capture pass-2 operands
    ps = list(m.parameters())
    g = torch.Generator(device="cuda").manual_seed(0)
    basis = [(torch.randn(p.shape[0], 32, device="cuda", generator=g),
              torch.randn(32, p.shape[1], device="cuda", generator=g)) for p in ps]
    scales = torch.arange(1, 33, device="cuda", dtype=torch.float32) ** -1.0
    for t in range(a.steps):
        for p, (L, R) in zip(ps, basis):
            c = torch.randn(32, device="cuda", generator=g) * scales
            gr = (L * c) @ R * (1e-3 / 32 ** 0.5) + 0.05 * torch.randn(p.shape, device="cuda", generator=g) * 1e-3
            if p.grad is None:
                p.grad = gr
            else:
                p.grad.copy_(gr)
        capture[0] = t == a.steps - 1
        opt.step()


def _ckpt_step(ckpt, a, capture):
    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
    from lora_playground.data import PackingCollator
    from lora_playground.train import (build_model, build_optimizer_from_args, make_parser,
                                       resolve_effective_optimizer)
    from lora_playground.utils import collect_lora_pairs_named
    cmd = json.load(open(os.path.join(ckpt, "meta.json")))["cfg_snapshot"]["command"]
    ra = make_parser().parse_args(shlex.split(cmd)[1:] + shlex.split(EXTRA))
    ra.compile = False
    ra.checkpoint_dir = ra.resume_from = None
    dev = torch.device("cuda")
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare = peft.bare_model
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    params = [p for A, B, _ in collect_lora_pairs_named(bare, "default") for p in (A, B)]
    ck = read_checkpoint(ckpt, adapter_in_memory=True)
    apply_checkpoint(ck, bare_model=bare, optimizer=opt)
    del ck
    bs = ra.batch_size * ra.grad_accum_steps
    accum = bs // a.micro_bs
    ddir = ra.data_dir if os.path.isabs(ra.data_dir) else os.path.join(a.data_root, ra.data_dir)
    rows = load_from_disk(os.path.join(ddir, "train")).select(range(a.data_offset, a.data_offset + bs))
    it = iter(DataLoader(rows, batch_size=a.micro_bs, shuffle=False, num_workers=0,
                         collate_fn=PackingCollator(seq_length=ra.max_seq_length, mask_dtype=torch.bfloat16)))
    for p in bare.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
        p.grad = None
    bare.train()
    for _ in range(accum):
        b = {k: v.to(dev) for k, v in next(it).items()}
        (bare(**b).loss / accum).backward()
    capture[0] = True
    with torch.no_grad():
        opt.step()
    capture[0] = False
    del peft, bare, opt
    torch.cuda.empty_cache()


def main(argv=None):
    from lora_playground.kernels import fold_2pass as F2
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--data_offset", type=int, default=300_000)
    ap.add_argument("--micro_bs", type=int, default=8)
    ap.add_argument("--data_root", default="/mnt/home/nghosh/lora", help="base of the run's relative data_dir")
    a = ap.parse_args(argv)
    cap = []
    orig = F2.pass2
    capture = [False]

    def spy(Q, X, V, U16, colscale=None, **kw):
        out = orig(Q, X, V, U16, colscale=colscale, **kw)
        if capture[0] and colscale is not None:
            cap.append((Q.clone(), X.clone(), V.clone(), U16.clone(), colscale.clone(), kw.get("left", False),
                        out.clone()))
        return out
    F2.pass2 = spy
    try:
        if a.ckpt:
            _ckpt_step(a.ckpt, a, capture)
        else:
            _harness_steps(a, capture)
        torch.cuda.synchronize()
    finally:
        F2.pass2 = orig
    rel = lambda x, y: ((x.double() - y).flatten(1).norm(dim=1) / y.flatten(1).norm(dim=1).clamp_min(1e-300))
    recs = []
    tf32 = torch.backends.cuda.matmul.allow_tf32
    for Q, X, V, U16, cs, left, out in cap:
        U = U16.float()
        Wk = out.transpose(-2, -1) if left else out                            # (n, r, d)
        D = cs.unsqueeze(1)
        Qd, Xd, Vd, Ud, Dd = Q.double(), X.double(), V.double(), U.double(), D.double()
        Ylin = (Xd + Vd @ Ud.transpose(-2, -1)) * Dd
        W64 = Qd @ Ylin
        G64 = W64 @ W64.transpose(-2, -1)
        tr64 = G64.diagonal(dim1=-2, dim2=-1).sum(-1)
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            Gk = F2.pass1(Wk, torch.zeros(Wk.shape[0], Wk.shape[-1], 128, device="cuda"), kernel=True,
                          precision="tf32", BM=128, num_warps=8)[0]
            D2 = D * D
            XD2 = X * D2
            XX = XD2 @ X.transpose(-2, -1)
            XU = XD2 @ U
            UU = (U * D2.transpose(-2, -1)).transpose(-2, -1) @ U
            Y32 = XX + V @ XU.transpose(-2, -1) + XU @ V.transpose(-2, -1) + V @ UU @ V.transpose(-2, -1)
            Ga = Q @ Y32 @ Q.transpose(-2, -1)
            Gf = Q @ (Ylin @ Ylin.transpose(-2, -1)).float() @ Q.transpose(-2, -1)
            torch.backends.cuda.matmul.allow_tf32 = True     # the five d-sized products in TF32, r x r part fp32
            XX, XU = XD2 @ X.transpose(-2, -1), XD2 @ U
            UU = (U * D2.transpose(-2, -1)).transpose(-2, -1) @ U
            torch.backends.cuda.matmul.allow_tf32 = False
            Yt = XX + V @ XU.transpose(-2, -1) + XU @ V.transpose(-2, -1) + V @ UU @ V.transpose(-2, -1)
            Gt = Q @ Yt @ Q.transpose(-2, -1)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        live = tr64 > 0
        trr = lambda G: ((G.double().diagonal(dim1=-2, dim2=-1).sum(-1) - tr64).abs() / tr64.clamp_min(1e-300))
        q = lambda v: {"max": v[live].max().item(), "median": v[live].median().item()}
        amp = Qd.flatten(1).norm(dim=1) * Ylin.flatten(1).norm(dim=1) / W64.flatten(1).norm(dim=1).clamp_min(1e-300)
        rec = {"left": left, "n": Q.shape[0], "d": X.shape[-1], "live": int(live.sum()),
               "today_mgram_G": q(rel(Gk, G64)), "today_mgram_tr": q(trr(Gk)),
               "wfree_fp32_G": q(rel(Ga, G64)), "wfree_fp32_tr": q(trr(Ga)),
               "wfree_Yexact_G": q(rel(Gf, G64)),
               "wfree_tf32_G": q(rel(Gt, G64)), "wfree_tf32_tr": q(trr(Gt)),
               "Y_cancel": q((Xd * Dd).flatten(1).norm(dim=1) / Ylin.flatten(1).norm(dim=1).clamp_min(1e-300)),
               "amp": q(amp)}
        print(json.dumps(rec), flush=True)
        recs.append(rec)
    return recs

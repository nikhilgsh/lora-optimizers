"""msign routine microbenchmark at Llama-3.2-1B r256 shapes: the recipe's Gram-space PolarExpress vs DiMuon's.

recipe : optim._polar_express_gram_multi(Xs, nsteps=8, dtype=fp32) (TF32 off inside), called as
         CurvatureWhitenLoRA._polar_pair calls it: one call per optimizer shape group (A.shape[1], B.shape[0]), with that
         group's A factors (n, r, d_in) and B factors (n, d_out, r) in one call, each Frobenius-normalized first.
         Groups: {q,o} 32 pairs, {k,v} 32, {gate,up} 32, {down} 16.
dimuon : third_party.dimuon._polar_express(z, precision="fp16") (its default; 5 fixed steps), called as Dimuon.step
         calls it: one call per equal-shape factor group across all A and B factors (fp32 input z, own normalization).
Timing: each routine's whole-step set of calls (all 224 factors), CUDA events, --warmup then --iters repeats; eager and
torch.compile (dynamic=True as enable_kernel_compile does, and dynamic=False). Inputs are synthetic Gaussian for timing
(cost is shape-only); the agreement check uses the step-562 checkpoint's real momenta, both raw (M) and the recipe's
whitened Z = M S_A / S_Bᵀ M_B: per factor cos(recipe(X), dimuon(X)) over the flattened outputs.

Usage: python scripts/bench/msign_recipe_vs_dimuon.py --out results/msign_bench/bench.json [--ckpt <ckpt_step562>]
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

import torch

import lora_playground.optim as O
from lora_playground.third_party import dimuon as DM

R = 256
D_MODEL, D_KV, D_FF, LAYERS = 2048, 512, 8192, 16
MODS = {"q_proj": (D_MODEL, D_MODEL), "k_proj": (D_MODEL, D_KV), "v_proj": (D_MODEL, D_KV), "o_proj": (D_MODEL, D_MODEL),
        "gate_proj": (D_MODEL, D_FF), "up_proj": (D_MODEL, D_FF), "down_proj": (D_FF, D_MODEL)}


def recipe_groups(As, Bs):
    """As[i] (r, d_in), Bs[i] (d_out, r) -> list of (stack A, stack B) per (d_in, d_out) group, pair order kept."""
    g = defaultdict(list)
    for i, (A, B) in enumerate(zip(As, Bs)):
        g[(A.shape[1], B.shape[0])].append(i)
    return [(torch.stack([As[i] for i in ix]), torch.stack([Bs[i] for i in ix])) for ix in g.values()], list(g.values())


def dimuon_groups(As, Bs):
    g = defaultdict(list)
    facs = [x for A, B in zip(As, Bs) for x in (A, B)]
    for k, x in enumerate(facs):
        g[tuple(x.shape)].append(k)
    return [torch.stack([facs[k] for k in ix]) for ix in g.values()], list(g.values())


def make_recipe(fn, eps=1e-7, nsteps=8):
    def run(groups):
        outs = []
        for zA, zB in groups:
            Xs = [Z / (Z.flatten(1).norm(dim=1).view(-1, 1, 1) + eps) for Z in (zA, zB)]
            outs.append(fn(Xs, nsteps=nsteps, dtype=torch.float32))
        return outs
    return run


def make_dimuon(fn, precision="fp16"):
    def run(groups):
        return [fn(z, precision) for z in groups]
    return run


def time_it(run, inp, warmup, iters):
    for _ in range(warmup):
        run(inp)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        run(inp)
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1))
    t = torch.tensor(ts)
    return dict(median_ms=t.median().item(), p10_ms=t.quantile(0.1).item(), p90_ms=t.quantile(0.9).item(), iters=iters)


def bench(As, Bs, warmup, iters, extras=False):
    rg, _ = recipe_groups(As, Bs)
    dg, _ = dimuon_groups(As, Bs)
    res = {}
    torch._dynamo.reset()
    cfgs = [("recipe", "eager", make_recipe(O._polar_express_gram_multi), rg),
            ("dimuon", "eager", make_dimuon(DM._polar_express), dg)]
    for dyn in (True, False):
        cfgs.append(("recipe", f"compile_dynamic={dyn}",
                     make_recipe(torch.compile(O._polar_express_gram_multi, dynamic=dyn, fullgraph=False)), rg))
        cfgs.append(("dimuon", f"compile_dynamic={dyn}",
                     make_dimuon(torch.compile(DM._polar_express, dynamic=dyn, fullgraph=False)), dg))
    if extras:     # attribution only: the recipe at DiMuon's step count, DiMuon's routine in fp32
        cfgs = [("recipe_ns5", "eager", make_recipe(O._polar_express_gram_multi, nsteps=5), rg),
                ("recipe_ns5", "compile_dynamic=False",
                 make_recipe(torch.compile(O._polar_express_gram_multi, dynamic=False), nsteps=5), rg),
                ("dimuon_fp32", "eager", make_dimuon(DM._polar_express, "fp32"), dg),
                ("dimuon_fp32", "compile_dynamic=False",
                 make_dimuon(torch.compile(DM._polar_express, dynamic=False), "fp32"), dg)]
    for name, mode, run, inp in cfgs:
        tc = time.time()
        run(inp)
        torch.cuda.synchronize()
        first = time.time() - tc
        r = time_it(run, inp, warmup, iters)
        r["first_call_s"] = round(first, 2)
        res[f"{name}/{mode}"] = r
        print(json.dumps({"cfg": f"{name}/{mode}", **r}), flush=True)
    return res, [len(x[0]) for x in rg], [tuple(x.shape) for x in dg]


def agreement(As, Bs, labels):
    """Per factor cos between recipe and DiMuon outputs (eager)."""
    rg, rix = recipe_groups(As, Bs)
    dg, dix = dimuon_groups(As, Bs)
    ro = make_recipe(O._polar_express_gram_multi)(rg)
    do = make_dimuon(DM._polar_express)(dg)
    rec = {}
    for (oA, oB), ix in zip(ro, rix):
        for j, i in enumerate(ix):
            rec[(i, "A")], rec[(i, "B")] = oA[j], oB[j]
    dmo = {}
    for o, ix in zip(do, dix):
        for j, k in enumerate(ix):
            dmo[(k // 2, "AB"[k % 2])] = o[j].float()
    out = []
    for (i, sd), X in rec.items():
        Y = dmo[(i, sd)]
        c = (X * Y).sum().div(X.norm() * Y.norm()).item()
        # orthogonality residual of each output on its small side
        def orth(Z):
            G = Z @ Z.T if Z.shape[0] <= Z.shape[1] else Z.T @ Z
            return (G - torch.eye(G.shape[0], device=G.device)).norm().item() / G.shape[0] ** 0.5
        out.append(dict(pair=i, layer=labels[i][0], module=labels[i][1], side=sd, cos=c,
                        orth_res_recipe=orth(X), orth_res_dimuon=orth(Y)))
    return out


def ckpt_inputs(ckpt):
    """Raw momenta and the recipe's whitened Z for every pair, from the checkpoint through the production optimizer."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "diag"))  # bootstrap
    from rside_msign_vs_gram import run_args
    import re
    from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer
    from lora_playground.utils import collect_lora_pairs_named
    dev = torch.device("cuda")
    ra, _ = run_args(ckpt)
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare = peft.bare_model
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    ck = read_checkpoint(ckpt, adapter_in_memory=True)
    apply_checkpoint(ck, bare_model=bare, optimizer=opt)
    del ck
    names = [nm for _, _, nm in collect_lora_pairs_named(bare, "default")]
    labels = []
    for nm in names:
        mm = re.search(r"layers\.(\d+)\..*?(\w+_proj)", nm)
        labels.append((int(mm.group(1)), mm.group(2)))
    S = opt.pair_state
    MA = [S[i]["m_A"].float() for i in range(len(names))]
    MB = [S[i]["m_B"].float() for i in range(len(names))]
    ZA, ZB = [None] * len(names), [None] * len(names)
    groups = defaultdict(list)
    for i, (A, B) in enumerate(opt.pairs):
        groups[(A.shape[1], B.shape[0])].append(i)
    with torch.no_grad():
        for idxs in groups.values():
            Q = torch.stack([S[i]["Q"] for i in idxs])
            P = torch.stack([S[i]["P"] for i in idxs])
            Qi = opt._rdinv_side(idxs, "A", Q, partner_trace=P.sum(dim=-1, keepdim=True))
            Pi = opt._rdinv_side(idxs, "B", P, partner_trace=Q.sum(dim=-1, keepdim=True))
            lr = opt._lowrank_group(idxs)
            zA = opt._lowrank_isqrt(lr, "A", torch.stack([MA[i] for i in idxs]) * Qi.unsqueeze(1))
            zB = opt._lowrank_isqrt(lr, "B", Pi.unsqueeze(-1) * torch.stack([MB[i] for i in idxs]))
            opt._lr_cache = {}
            for j, i in enumerate(idxs):
                ZA[i], ZB[i] = zA[j].clone(), zB[j].clone()
    del opt, peft, bare
    torch.cuda.empty_cache()
    return MA, MB, ZA, ZB, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--extras", action="store_true", help="time only the attribution variants (recipe ns5, DiMuon fp32)")
    a = ap.parse_args()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False     # production default outside the guard (train.py does not set it)
    g = torch.Generator(device=dev).manual_seed(0)
    labels = [(L, m) for L in range(LAYERS) for m in MODS]
    As = [torch.randn(R, MODS[m][0], device=dev, generator=g) for _, m in labels]
    Bs = [torch.randn(MODS[m][1], R, device=dev, generator=g) for _, m in labels]
    res = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, args=vars(a),
               git=os.popen("git rev-parse HEAD").read().strip())
    res["timing"], res["recipe_group_sizes"], res["dimuon_group_shapes"] = bench(As, Bs, a.warmup, a.iters, a.extras)
    del As, Bs
    if a.ckpt:
        MA, MB, ZA, ZB, lab = ckpt_inputs(a.ckpt)
        res["ckpt"] = a.ckpt
        res["agree_raw"] = agreement(MA, MB, lab)
        res["agree_whitened"] = agreement(ZA, ZB, lab)
        for k in ("agree_raw", "agree_whitened"):
            cs = torch.tensor([r["cos"] for r in res[k]])
            print(json.dumps(dict(event=k, min=cs.min().item(), median=cs.median().item(),
                                  n_below_0999=int((cs < 0.999).sum()))), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(dict(event="done", out=a.out)), flush=True)


if __name__ == "__main__":
    main()

"""AMUSE dominant / bulk ratios (arXiv 2605.22432, Def. 3.1-3.2) of the LLM's gradient, momentum and optimizer step.

Parameters θ = all LoRA factors A, B (flattened, d = 1.8e8 at r = 256 on Llama-3.2-1B). Curvature A = the exact
Gauss-Newton matrix of the token-mean CE on the 16 held-out 2048-token contexts of scripts/diag/sigma_curvature.py
(nlalib.curvature.NetworkGN: JVP + softmax-Hessian action + VJP, the full-softmax expectation of the sampled-label GN,
float32 model); optionally the true Hessian (double backward) on the same contexts. S_k = span of the top-k Ritz
vectors of one Lanczos pass with full reorthogonalisation (nlalib.lanczos_full; coefficients of every vector recorded
during the pass, lora_playground.dominant_bulk). r_dom(v) = |P_k v| / |v|.

Vectors at each checkpoint (state θ_t, optimizer state t):
  g        factor gradient of a fresh 128-row minibatch (true labels; train-split rows from --data_offset, unseen by
           runs of <= 2.3e5 rows), unclipped;
  m        the stored momentum (m_A, m_B; EMA of raw factor gradients);
  D_<arm>  realized optimizer step from the checkpoint state fed g (the run's clip, lr = the run's base lr, weight decay
           0; = sigma_curvature.part4), params and state restored afterwards. Arms: the run's optimizer as recorded, and
           with --alt_precond the same optimizer rebuilt with --precond <alt> on the same checkpoint state;
  Dseq_t   8 real consecutive optimizer steps from the checkpoint (run's optimizer, scheduler and batch size; next
           train rows), and gseq_t their pre-clip gradients. Consecutive cosines of the dominant parts P_k Dseq_t and
           of the bulk parts, against the FIXED S_k of θ_t (the 8 steps move θ by ~8 lr; S_k is not recomputed).
  v_pow    (--power_iters > 0) the power-iteration vector, for the Lanczos-vs-power sanity check (r_dom(v_pow) -> 1).

    python scripts/diag/amuse_rdom.py --ckpt label=/path/ckpt_stepN [...] --out_dir results/amuse_rdom
    python scripts/diag/amuse_rdom.py --summarize_only --out_dir results/amuse_rdom
"""
import argparse
import copy
import glob
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

from lora_playground import dominant_bulk as db

KS = (10, 30, 100)
N_TOP = 100


def log(**kw):
    print(json.dumps(kw), flush=True)


class _NoStep:
    """Stand-in optimizer for run_one_train_step: accumulate the production gradient, take no step."""

    def __init__(self, model):
        self.model = model

    def zero_grad(self, set_to_none=True):
        self.model.zero_grad(set_to_none=set_to_none)

    def step(self):
        pass


def momentum_by_id(opt, pairs):
    ps = getattr(opt, "pair_state", None)
    if ps and "m_A" in ps[0]:
        return {id(p): ps[i][k] for i, (A, B) in enumerate(pairs) for p, k in ((A, "m_A"), (B, "m_B"))}
    out = {}
    for A, B in pairs:
        for p in (A, B):
            st = opt.state[p]
            key = next(k for k in ("momentum", "momentum_buffer", "exp_avg") if k in st)
            out[id(p)] = st[key]
    return out


def setup_env(ckpt_specs, n_ctx):
    """Model (bf16, LoRA factors fp32), the 16 GN contexts and the train-row loader shared by every checkpoint."""
    from metric_vs_truth import run_args
    from sigma_curvature import build_contexts
    from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
    from lora_playground.data import PackingCollator
    from lora_playground.train import build_model, build_optimizer_from_args, build_scheduler, resolve_effective_optimizer
    from lora_playground.training_kernel import run_one_train_step
    from lora_playground.utils import collect_lora_pairs_named

    t0 = time.time()
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ckpts = [c.split("=", 1) for c in ckpt_specs]
    ra0, _ = run_args(ckpts[0][1])
    for lb, path in ckpts:
        ra, _ = run_args(path)
        for k in ("model_name", "lora_r", "lora_alpha", "data_dir", "max_seq_length", "lora_dropout"):
            assert getattr(ra, k) == getattr(ra0, k), (lb, k)
    peft, _, svd_rank = build_model(ra0, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare, model = peft.bare_model, peft.train_model
    named = collect_lora_pairs_named(bare, "default")
    pairs = [(A, B) for A, B, _ in named]
    pname = {id(p): n for n, p in bare.named_parameters()}
    lora_names = [pname[id(p)] for A, B in pairs for p in (A, B)]
    keep = set(lora_names)
    plist = [p for n, p in bare.named_parameters() if n in keep]        # the operator's flat order
    d = sum(p.numel() for p in plist)
    dtypes = {n: p.dtype for n, p in bare.named_parameters()}
    bdtypes = {n: b.dtype for n, b in bare.named_buffers()}
    pad = bare.config.pad_token_id if bare.config.pad_token_id is not None else 128001
    ctx, valid, ctx_docs = build_contexts(ra0.data_dir, ra0.max_seq_length, n_ctx, 0, pad, dev)
    ntok = int(sum(int((c["labels"][:, 1:] != -100).sum()) for c in ctx))
    log(event="setup", d=d, pairs=len(pairs), n_ctx=len(ctx), ctx_docs=ctx_docs, target_tokens=ntok,
        lora_dtype=str(plist[0].dtype), sec=round(time.time() - t0, 1))

    S = ra0.max_seq_length
    ds_all = load_from_disk(os.path.join(ra0.data_dir, "train"))

    def loader(start, rows, bs):
        ds = ds_all.select(range(start, start + rows))
        return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=2, drop_last=True,
                          collate_fn=PackingCollator(seq_length=S, mask_dtype=torch.bfloat16))

    def restore_dtypes():
        for n, p in bare.named_parameters():
            if p.dtype != dtypes[n]:
                p.data = p.data.to(dtypes[n])
        for n, b in bare.named_buffers():
            if b.dtype != bdtypes[n]:
                b.data = b.data.to(bdtypes[n])
        for p in plist:
            p.grad = None
            p.requires_grad_(True)

    return SimpleNamespace(dev=dev, peft=peft, bare=bare, model=model, pairs=pairs, lora_names=lora_names, plist=plist, d=d,
                           ctx=ctx, ctx_docs=ctx_docs, ntok=ntok, loader=loader, restore_dtypes=restore_dtypes,
                           svd_rank=svd_rank, ckpts=ckpts, t0=t0)


def checkpoint_vectors(env, path, a):
    """Flat fp32 vectors at one checkpoint (state restored afterwards): m, g, D_run, D_alt / D_<arm>, and the
    a.n_seq-step sequence gseq_t, Dseq_t. a: namespace with g_rows, data_offset, alt_precond, arm, n_seq, time_only
    (time_only: no vectors). Returns (V, labels, info)."""
    from metric_vs_truth import run_args
    from sigma_curvature import build_contexts
    from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
    from lora_playground.data import PackingCollator
    from lora_playground.train import build_model, build_optimizer_from_args, build_scheduler, resolve_effective_optimizer
    from lora_playground.training_kernel import run_one_train_step
    from lora_playground.utils import collect_lora_pairs_named
    dev, peft, bare, model, pairs, plist = env.dev, env.peft, env.bare, env.model, env.pairs, env.plist
    loader, svd_rank = env.loader, env.svd_rank
    env.restore_dtypes()
    ra, cmd = run_args(path)
    ck = read_checkpoint(path)
    step = int(ck["meta"]["step"])
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    sched = build_scheduler(ra, opt)
    apply_checkpoint(ck, bare_model=bare, optimizer=opt, scheduler=sched)
    assert all(x is y for (x, _), (y, _) in zip(opt.pairs, pairs)) if hasattr(opt, "pairs") else True
    theta0 = {id(p): p.detach().clone() for p in plist}
    V, labels = [], []
    lrs, seq_loss, clip, arms = [], [], None, {}
    if not a.time_only:

        def add(lbl, by_id):
            V.append(db.flatten(plist, by_id).to(dev))
            labels.append(lbl)
        add("m", {k: v.float() for k, v in momentum_by_id(opt, pairs).items()})

        # g: fresh 128-row gradient at θ_t (production accumulation, unclipped)
        model.train()
        bs = ra.batch_size
        dl = loader(a.data_offset, a.g_rows, bs)
        it = iter(dl)
        _, gtok, it, ns = run_one_train_step(model, _NoStep(model), it, dl, grad_accum_steps=a.g_rows // bs,
                                             max_grad_norm=None, device=dev)
        g = {id(p): p.grad.detach().float().clone() for p in plist}
        add("g", g)
        model.zero_grad(set_to_none=True)

        # D per arm: optimizer fed g from the checkpoint state (part4 recipe)
        def one_step(o):
            apply_checkpoint(ck, bare_model=bare, optimizer=o)
            for p in plist:
                p.grad = g[id(p)].to(p.dtype).clone()
            clip = (float(torch.nn.utils.clip_grad_norm_(plist, ra.max_grad_norm)) if ra.max_grad_norm > 0 else None)
            for gr in o.param_groups:
                gr["lr"] = ra.lr
                if "weight_decay" in gr:
                    gr["weight_decay"] = 0.0
            o.step()
            with torch.no_grad():
                D = {id(p): (p.detach().float() - theta0[id(p)].float()) for p in plist}
                for p in plist:
                    p.copy_(theta0[id(p)])
                    p.grad = None
            return D, clip
        arms = {"run": getattr(opt, "precond", None) or ra.optimizer}
        D, clip = one_step(opt)
        add("D_run", D)
        del D
        if a.alt_precond:
            ra2 = copy.copy(ra)
            ra2.precond = a.alt_precond
            opt2, _ = build_optimizer_from_args(ra2, bare, eff, peft.dense_targets, svd_rank)
            assert opt2.precond == a.alt_precond and type(opt2) is type(opt), (opt2.precond, type(opt2))
            D, _ = one_step(opt2)
            add("D_alt", D)
            arms["alt"] = a.alt_precond
            del D, opt2
            torch.cuda.empty_cache()
        for spec in a.arm:            # label:key=val,key=val  (run args overridden, same checkpoint state)
            lbl_, kv = spec.split(":", 1)
            ra3 = copy.copy(ra)
            for item in kv.split(","):
                k_, v_ = item.split("=", 1)
                assert hasattr(ra3, k_), k_
                setattr(ra3, k_, _parse(v_))
            opt3, _ = build_optimizer_from_args(ra3, bare, eff, peft.dense_targets, svd_rank)
            assert type(opt3) is type(opt), type(opt3)
            D, _ = one_step(opt3)
            add(f"D_{lbl_}", D)
            arms[lbl_] = kv
            del D, opt3
            torch.cuda.empty_cache()

        # 8 real steps from the checkpoint (run's optimizer + scheduler, run's batch size, next rows)
        apply_checkpoint(ck, bare_model=bare, optimizer=opt, scheduler=sched)
        rows = bs * ra.grad_accum_steps
        dl = loader(a.data_offset + a.g_rows, a.n_seq * rows, bs)
        it = iter(dl)
        lrs, seq_loss = [], []
        for t in range(a.n_seq):
            lrs.append(sched.get_last_lr()[0])
            cap = {}

            def grab():
                cap.update({id(p): p.grad.detach().float().clone() for p in plist})
            prev = {id(p): p.detach().float().clone() for p in plist}
            sl, stok, it, _ = run_one_train_step(model, opt, it, dl, grad_accum_steps=ra.grad_accum_steps,
                                                 max_grad_norm=ra.max_grad_norm, device=dev, pre_step_callback=grab)
            sched.step()
            seq_loss.append(sl / stok)
            add(f"gseq{t}", cap)
            add(f"Dseq{t}", {id(p): p.detach().float() - prev[id(p)] for p in plist})
            del prev, cap
        with torch.no_grad():
            for p in plist:
                p.copy_(theta0[id(p)])
                p.grad = None
    opt_name = type(opt).__name__
    del opt, sched, ck
    theta0 = g = None
    torch.cuda.empty_cache()
    return V, labels, dict(step=step, ra=ra, cmd=cmd, lrs=lrs, seq_loss=seq_loss, clip=clip, arms=arms, opt_name=opt_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=[], help="label=/path/to/ckpt_stepN (repeatable)")
    ap.add_argument("--alt_precond", default="", help="also take D from the run's optimizer rebuilt with this --precond")
    ap.add_argument("--arm", action="append", default=[], help="label:key=val[,key=val]: also take D_<label> from "
                    "the run's optimizer rebuilt with these run-arg overrides ('none' = None), same checkpoint state")
    ap.add_argument("--n_seq", type=int, default=8)
    ap.add_argument("--g_rows", type=int, default=128)
    ap.add_argument("--data_offset", type=int, default=300_000)
    ap.add_argument("--n_ctx", type=int, default=16)
    ap.add_argument("--lanczos", type=int, default=256)
    ap.add_argument("--gpu_rows", type=int, default=24)
    ap.add_argument("--kinds", default="gn", help="curvature operators, in order: gn, hessian (comma list)")
    ap.add_argument("--hessian_lanczos", type=int, default=0, help="0 = --lanczos")
    ap.add_argument("--power_iters", type=int, default=0)
    ap.add_argument("--gn_fused", action="store_true", help="nlalib fused JVP+VJP (more memory)")
    ap.add_argument("--time_only", action="store_true", help="stop after timing 2 GN and (if any) 1 Hessian product")
    ap.add_argument("--summarize_only", action="store_true")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    if a.summarize_only:
        return summarize(a.out_dir)
    from metric_vs_truth import run_args  # noqa: F401  (scripts/diag on sys.path)
    env = setup_env(a.ckpt, a.n_ctx)
    dev, bare, model, plist, d, ctx, ntok, lora_names = (env.dev, env.bare, env.model, env.plist, env.d, env.ctx,
                                                        env.ntok, env.lora_names)
    for lb, path in env.ckpts:
        tc = time.time()
        V, labels, info = checkpoint_vectors(env, path, a)
        step, ra, cmd, lrs, seq_loss, clip, arms, opt_name = (info[k] for k in (
            "step", "ra", "cmd", "lrs", "seq_loss", "clip", "arms", "opt_name"))
        log(event="vectors", ckpt=lb, step=step, n=len(V), lrs=lrs, seq_loss=seq_loss, clip_total_norm=clip,
            sec=round(time.time() - tc, 1))

        # curvature at θ_t, float32
        bare.float()
        model.eval()
        out = dict(ckpt=lb, path=path, step=step, optimizer=ra.optimizer, opt_class=opt_name, arms=arms,
                   command=cmd, d=d, n_ctx=len(ctx), target_tokens=ntok, lrs=lrs, seq_loss=seq_loss,
                   clip_total_norm=clip, base_lr=ra.lr)
        Vt = None
        kinds = a.kinds.split(",")
        assert set(kinds) <= {"gn", "hessian"}, kinds
        for kind in kinds:
            op = db.context_operator(kind, bare, ctx, lora_names)
            assert all(x is y for x, y in zip(op.plist, plist)) and op.d == d
            prod = ((lambda q: op.gn_into_grad(q, fused=a.gn_fused)) if kind == "gn"
                    else (lambda q: op.matvec_into_grad(q)))
            if a.time_only:
                q = torch.randn(d, device=dev)
                for i in range(2):
                    torch.cuda.synchronize(); tq = time.time()
                    prod(q)
                    torch.cuda.synchronize()
                    log(event="time_product", kind=kind, i=i, sec=round(time.time() - tq, 2),
                        peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
                del op
                torch.cuda.empty_cache()
                continue
            res = {}
            if Vt is None:
                Vt = torch.stack(V)
                V.clear()
            if kind == "gn" and a.power_iters > 0:
                from nlalib.power import lambda_max_symmetric_op
                tp = time.time()
                gen = torch.Generator(device=dev).manual_seed(7)
                lam_p, v_p = lambda_max_symmetric_op(lambda v: prod(v).clone(), torch.randn(d, device=dev, generator=gen),
                                                     n_iters=a.power_iters)
                Gv = prod(v_p).clone()
                rq = float(torch.dot(v_p, Gv) / torch.dot(v_p, v_p))
                res["power"] = dict(lam=lam_p, rq_final=rq, iters=a.power_iters,
                                    rel_resid=float((Gv - rq * v_p).norm() / (rq * v_p.norm())),
                                    sec=time.time() - tp)
                Vt = torch.cat([Vt, v_p.float()[None]])
                labels.append("v_pow")
                del Gv
                log(event="power", ckpt=lb, **res["power"])
            gram = sum((Vt[:, s_:s_ + (1 << 24)].double() @ Vt[:, s_:s_ + (1 << 24)].double().T)
                       for s_ in range(0, d, 1 << 24)).cpu().numpy()
            m = a.lanczos if kind == "gn" or a.hessian_lanczos <= 0 else a.hessian_lanczos
            lz = db.lanczos_with_coefficients(lambda q: prod(q), Vt, m, gpu_rows=a.gpu_rows, seed=0,
                                              log=lambda s: log(event="lanczos", kind=kind, ckpt=lb, msg=s))
            th, resid, _ = db.dominant_parts(lz, N_TOP)
            res.update(theta=th.tolist(), resid=resid.tolist(), lanczos_steps=lz["steps"], lanczos_sec=lz["seconds"],
                       products=op.products, beta_last=lz["beta_last"])
            rd = db.r_dom(lz, KS + (1,))
            res["r_dom"] = {str(k): dict(zip(labels, v.tolist())) for k, v in rd.items()}
            res["norm2"] = dict(zip(labels, lz["norm2"].tolist()))
            seq = [labels.index(f"Dseq{t}") for t in range(a.n_seq)]
            res["consec"] = {}
            for k in KS:
                _, _, Ak = db.dominant_parts(lz, k)
                cc = db.consecutive_cosines(Ak[:, seq], gram[np.ix_(seq, seq)])
                res["consec"][str(k)] = {kk: v.tolist() for kk, v in cc.items()}
            res["gram"] = gram.tolist()
            res["labels"] = list(labels)
            out[kind] = res
            log(event="lanczos_done", ckpt=lb, kind=kind, theta_top=th[:5].tolist(), steps=lz["steps"],
                sec=round(lz["seconds"], 1),
                r_dom10={l_: round(v, 4) for l_, v in res["r_dom"]["10"].items() if not l_.startswith(("gseq", "Dseq"))})
            del lz, op
            torch.cuda.empty_cache()
        if a.time_only:
            return
        V = Vt = None
        out["sec"] = time.time() - tc
        out["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
        json.dump(out, open(os.path.join(a.out_dir, f"amuse_{lb}_step{step}_{'_'.join(kinds)}.json"), "w"))
        log(event="ckpt_done", ckpt=lb, sec=round(out["sec"], 1))
    summarize(a.out_dir)


def _parse(v):
    if v.lower() == "none":
        return None
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


def _f(x, fmt="{:.4f}"):
    return fmt.format(x) if x is not None else "-"


def summarize(out_dir):
    merged = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "amuse_*.json"))):
        r = json.load(open(f))
        key = (r["ckpt"], r["step"])
        if key in merged:
            merged[key].update({k: v for k, v in r.items() if k in ("gn", "hessian")})
        else:
            merged[key] = r
    rows = [r for r in merged.values() if "gn" in r]
    rows.sort(key=lambda r: (r["path"].split("/ckpt_step")[0], r["step"]))
    if not rows:
        return
    d = rows[0]["d"]
    L = ["AMUSE dominant / bulk ratios (arXiv 2605.22432 Def. 3.1-3.2) on Llama-3.2-1B r256 LoRA factors "
         "(scripts/diag/amuse_rdom.py)",
         f"θ = all LoRA A, B flattened (d = {d}); curvature = exact Gauss-Newton of the token-mean CE on the 16 held-out "
         f"contexts of sigma_curvature.py ({rows[0]['target_tokens']} target tokens), fp32; S_k = top-k Ritz vectors of "
         "one Lanczos pass (full reorth, nlalib.lanczos_full).",
         "r_dom(v) = |P_k v| / |v|  (random direction: sqrt(k/d) = "
         + ", ".join(f"{np.sqrt(k / d):.1e} at k={k}" for k in KS) + ")",
         "g = fresh 128-row gradient (true labels, unclipped); m = stored momentum; D_run = the run's optimizer fed g "
         "(clip, base lr, wd 0); D_alt = same state, optimizer rebuilt with the alternative --precond.",
         "Dseq_t = 8 real consecutive steps (run's scheduler / batch); cos_dom = mean_t cos(P_k Dseq_t, P_k Dseq_t+1), "
         "cos_bulk = same for P_k⊥, cos_full = whole step; sgn = mean fraction of the k top coordinates keeping sign.",
         ""]

    def rd(r, lbl, k, kind="gn"):
        return r[kind]["r_dom"][str(k)].get(lbl)

    # Q1: trajectory and AMUSE prediction
    L.append("TABLE 1. r_dom of g, m, D_run per checkpoint (GN).  Columns: r_dom(g) | r_dom(m) | r_dom(D_run) at k = "
             "10 / 30 / 100; mean r_dom(gseq_t) over the 8 sequence gradients [min, max] at k = 30")
    L.append(f"  {'ckpt':34s} {'step':>5s} | " + " | ".join(f"{'g':>6s} {'m':>6s} {'D':>6s} (k={k})" for k in KS)
             + " | gseq k=30")
    for r in rows:
        cells = []
        for k in KS:
            cells.append(f"{_f(rd(r, 'g', k)):>6s} {_f(rd(r, 'm', k)):>6s} {_f(rd(r, 'D_run', k)):>6s}       ")
        gs = [v for l_, v in r["gn"]["r_dom"]["30"].items() if l_.startswith("gseq")]
        L.append(f"  {r['ckpt']:34s} {r['step']:5d} | " + " | ".join(cells)
                 + f" | {np.mean(gs):.4f} [{min(gs):.4f}, {max(gs):.4f}]")
    L.append("")
    # Q2: arms
    L.append("TABLE 2. Same checkpoint state, two directions: r_dom(D) for the run's optimizer (precond as run) and the "
             "rebuilt one (alt precond), GN, k = 10 / 30 / 100; cos(D_run, D_alt)")
    for r in rows:
        lab = r["gn"]["labels"]
        others = [l_ for l_ in lab if l_.startswith("D_") and l_ != "D_run"]
        if not others:
            continue
        G = np.asarray(r["gn"]["gram"])
        i = lab.index("D_run")
        for lbl in ["D_run"] + others:
            j = lab.index(lbl)
            c = G[i, j] / np.sqrt(G[i, i] * G[j, j])
            arm = lbl[2:]
            L.append(f"  {r['ckpt']:34s} {r['step']:5d} {arm:9s} {str(r['arms'][arm]):48s} | "
                     + " / ".join(_f(rd(r, lbl, k)) for k in KS) + (f" | cos(D_run, .) {c:+.4f}" if lbl != "D_run" else ""))
    L.append("")
    # Q3: oscillation
    L.append("TABLE 3. Consecutive cosines of the 8-step sequence (GN S_k of θ_t): cos_dom / cos_bulk / sgn at k = 10, "
             "30, 100; cos_full; lr of the steps")
    for r in rows:
        cc = r["gn"]["consec"]
        cells = [f"{np.mean(cc[str(k)]['dom']):+.3f} / {np.mean(cc[str(k)]['bulk']):+.3f} / "
                 f"{np.mean(cc[str(k)]['sign']):.2f}" for k in KS]
        L.append(f"  {r['ckpt']:34s} {r['step']:5d} | " + " | ".join(cells)
                 + f" | full {np.mean(cc['10']['full']):+.3f} | lr {r['lrs'][0]:.3g}")
    L.append("  per-t cos_dom at k=10: " + "; ".join(
        f"{r['step']}: " + " ".join(f"{x:+.2f}" for x in r["gn"]["consec"]["10"]["dom"]) for r in rows))
    L.append("")
    # Q4: eigenvalues
    L.append("TABLE 4. Top GN eigenvalues (Ritz values θ_i, largest first; rel. residual |Gy-θy|/θ_1 of θ_1, θ_10, "
             "θ_30, θ_100; Lanczos steps)")
    for r in rows:
        th, rs = np.asarray(r["gn"]["theta"]), np.asarray(r["gn"]["resid"])
        L.append(f"  {r['ckpt']} step {r['step']}: θ_1 {th[0]:.4g}, θ_10 {th[min(9, len(th) - 1)]:.4g}, θ_30 {th[min(29, len(th) - 1)]:.4g}, "
                 f"θ_100 {th[min(99, len(th) - 1)]:.4g}; θ_1/θ_10 {th[0] / th[min(9, len(th) - 1)]:.2f}; resid/θ_1 {rs[0] / th[0]:.1e}, "
                 f"{rs[min(9, len(rs) - 1)] / th[0]:.1e}, {rs[min(29, len(rs) - 1)] / th[0]:.1e}, {rs[min(99, len(rs) - 1)] / th[0]:.1e}; m = {r['gn']['lanczos_steps']}")
        L.append("    top-100: " + " ".join(f"{x:.4g}" for x in th))
    L.append("")
    # Q5: Hessian cross-check
    hr = [r for r in rows if "hessian" in r]
    if hr:
        L.append("TABLE 5. True Hessian (double backward) vs GN at the same checkpoint and contexts: top Ritz values, "
                 "r_dom at k = 10 / 30 / 100")
        for r in hr:
            th = np.asarray(r["hessian"]["theta"])
            L.append(f"  {r['ckpt']} step {r['step']}: H θ_1..5 " + " ".join(f"{x:.4g}" for x in th[:5])
                     + f"; θ_10 {th[min(9, len(th) - 1)]:.4g} θ_30 {th[min(29, len(th) - 1)]:.4g} θ_100 {th[min(99, len(th) - 1)]:.4g}; GN θ_1..5 "
                     + " ".join(f"{x:.4g}" for x in r["gn"]["theta"][:5]))
            for lbl in [l_ for l_ in r["hessian"]["labels"] if l_ in ("g", "m") or l_.startswith("D_")]:
                if lbl in r["hessian"]["labels"]:
                    L.append(f"    {lbl:6s} H " + " / ".join(_f(rd(r, lbl, k, "hessian")) for k in KS)
                             + "   GN " + " / ".join(_f(rd(r, lbl, k)) for k in KS))
            cc = r["hessian"]["consec"]
            L.append("    consecutive (H S_k): " + " | ".join(
                f"k={k} {np.mean(cc[str(k)]['dom']):+.3f} / {np.mean(cc[str(k)]['bulk']):+.3f}" for k in KS))
        L.append("")
    # sanity
    L.append("SANITY")
    for r in rows:
        if "power" in r["gn"]:
            pw = r["gn"]["power"]
            L.append(f"  {r['ckpt']} step {r['step']}: power iteration ({pw['iters']} it) RQ {pw['rq_final']:.5g} "
                     f"(rel resid {pw['rel_resid']:.2e}) vs Lanczos θ_1 {r['gn']['theta'][0]:.5g}: rel diff "
                     f"{abs(pw['rq_final'] - r['gn']['theta'][0]) / r['gn']['theta'][0]:.2e}; r_dom(v_pow) k=1 "
                     f"{rd(r, 'v_pow', 1):.4f}, k=10 {rd(r, 'v_pow', 10):.4f}")
    for r in rows:
        lab = r["gn"]["labels"]
        G = np.asarray(r["gn"]["gram"])
        i, j = lab.index("D_run"), lab.index("Dseq0")
        i2, j2 = lab.index("g"), lab.index("gseq0")
        L.append(f"  {r['ckpt']} step {r['step']}: cos(D_run, Dseq0) {G[i, j] / np.sqrt(G[i, i] * G[j, j]):+.4f} "
                 f"(same state, different 128 rows when batch = 128: g uses rows [off, off+128), Dseq0 the next); "
                 f"cos(g, gseq0) {G[i2, j2] / np.sqrt(G[i2, i2] * G[j2, j2]):+.4f}; {r['sec'] / 60:.1f} min, "
                 f"peak {r['peak_gb']:.1f} GB")
    txt = "\n".join(L)
    from amuse_curv_share import section       # curvature-share follow-up (results in <out_dir>/curv_share)
    txt += section(os.path.join(out_dir, "curv_share"))
    open(os.path.join(out_dir, "summary.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

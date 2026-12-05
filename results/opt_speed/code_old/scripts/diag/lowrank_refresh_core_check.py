"""Equivalence of the eigendecomposition-free Nystrom refresh core (--lowrank_refresh_core ns) and the eigh core on a
production optimizer state.

State: a kl-lowrank-polar-lora checkpoint loaded through the production optimizer (build_optimizer_from_args +
apply_checkpoint), once per core. Each copy runs one forced refresh (_lowrank_refresh(force=True)) and then one step
with zero gradients (the direction is then a function of the stored momentum and metric only). Per pair and side:
  op_cos   cos(z X_eigh, z X_ns), z = m D^-1/2 (A: r x d_in, m = m_A; B: mirrored on the left), X = R̂^-1/2 as the
           step applies it (_lowrank_isqrt): the applied d-side operator on the stored momentum;
  step_cos cos(ΔA_eigh, ΔA_ns) (ΔB likewise) of the optimizer's own step; step_rel ‖Δ_ns - Δ_eigh‖/‖Δ_eigh‖;
  null     near-null share ‖Δ P⊥‖²/‖Δ‖² at --null_layers, P⊥ = complement of span{v: λ_v >= c λ_max} of the eigh
           copy's realized dense metric (one reference metric for both steps; analysis-only eigh of the d x d metric).
Refresh wall (synchronized, median of 3 calls from the same reloaded state after one warm call) is printed per core;
it is a timing number only on the target card.

Usage: python scripts/diag/lowrank_refresh_core_check.py --ckpt <ckpt_stepN> --out <file.json>
"""
import argparse
import json
import os
import re
import shlex
import time

import torch

from lora_playground.checkpoint import apply_checkpoint, read_checkpoint
from lora_playground.utils import collect_lora_pairs_named

NULL_CUTS = (1e-5, 1e-4, 1e-3)


def run_args(ckpt, core):
    from lora_playground.train import make_parser
    cmd = json.load(open(os.path.join(ckpt, "meta.json")))["cfg_snapshot"]["command"]
    a = make_parser().parse_args(shlex.split(cmd)[1:])
    a.compile = False
    a.checkpoint_dir = a.resume_from = None
    a.lowrank_refresh_core = core
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--null_layers", default="3,11,15")
    ap.add_argument("--ns_iters", type=int, default=None, help="override NS_SUBSPACE_ITERS (sensitivity check)")
    a = ap.parse_args()
    if a.ns_iters is not None:
        from lora_playground.optim import LowRankCurvatureWhitenLoRA
        LowRankCurvatureWhitenLoRA.NS_SUBSPACE_ITERS = a.ns_iters
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer
    dev = torch.device("cuda")
    ra = run_args(a.ckpt, "eigh")
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare = peft.bare_model
    eff, _ = resolve_effective_optimizer(ra)
    trip = collect_lora_pairs_named(bare, "default")
    lay = [(int(m.group(1)), m.group(2)) for m in (re.search(r"layers\.(\d+)\..*?(\w+_proj)", nm) for _, _, nm in trip)]
    null_layers = {int(x) for x in a.null_layers.split(",")}
    res = {}
    for core in ("eigh", "ns"):
        opt, _ = build_optimizer_from_args(run_args(a.ckpt, core), bare, eff, peft.dense_targets, svd_rank)
        ck = read_checkpoint(a.ckpt, adapter_in_memory=True)
        apply_checkpoint(ck, bare_model=bare, optimizer=opt)
        del ck
        assert opt.lowrank_refresh_core == core
        step0 = int(opt.pair_state[0]["step"])
        walls = []
        for rep in range(4):            # call 0 warms kernels; calls 1-3 are timed, each from the reloaded state
            if rep >= 1:
                ck = read_checkpoint(a.ckpt, adapter_in_memory=True)
                apply_checkpoint(ck, bare_model=bare, optimizer=opt)
                del ck
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            opt._lowrank_refresh(force=True)
            torch.cuda.synchronize()
            if rep >= 1:
                walls.append(time.perf_counter() - t0)
        wall = sorted(walls)[1]
        print(json.dumps(dict(event="refresh", core=core, step=step0, wall_s_median=round(wall, 4),
                              wall_s=[round(w, 4) for w in walls])), flush=True)
        ops = {}
        with torch.no_grad():
            for idxs, _ in opt._lr_groups.items():
                lr = opt._lowrank_group(list(idxs))
                for j, i in enumerate(idxs):
                    st = opt.pair_state[i]
                    Q, P = st["Q"].float(), st["P"].float()
                    DA = opt._rdinv(Q.unsqueeze(0), partner_trace=P.sum(-1, keepdim=True).unsqueeze(0))[0]
                    DB = opt._rdinv(P.unsqueeze(0), partner_trace=Q.sum(-1, keepdim=True).unsqueeze(0))[0]
                    zA = st["m_A"].float() * DA.unsqueeze(0)
                    zB = DB.unsqueeze(-1) * st["m_B"].float()
                    sub = {s: tuple(t[j:j + 1] for t in lr[s]) for s in ("A", "B")}
                    ops[i] = (opt._lowrank_isqrt(sub, "A", zA.unsqueeze(0))[0].cpu(),
                              opt._lowrank_isqrt(sub, "B", zB.unsqueeze(0))[0].cpu())
                opt._lr_cache = {}
        params = [p for A, B in opt.pairs for p in (A, B)]
        with torch.no_grad():
            P0 = [p.detach().float().clone() for p in params]
            for p in params:
                p.grad = torch.zeros_like(p)
            for g in opt.param_groups:      # the checkpoint's schedule may sit at lr 0 (end of a decay); the direction is
                g["lr"] = 1e-3              # what is compared, so any fixed positive lr
            dmet = {}
            if core == "eigh":          # reference metrics BEFORE the step (the step read these)
                for i in range(len(opt.pairs)):
                    if lay[i][0] in null_layers:
                        for sd in ("A", "B"):
                            Mt = opt.realized_dside_metric(i, sd).to(dev).float()
                            lam, V = torch.linalg.eigh(0.5 * (Mt + Mt.T))
                            dmet[(i, sd)] = (lam.cpu(), V.cpu())
                            del Mt
                opt._lr_cache = {}
            opt.step()
            D = [(P0[t] - params[t].detach().float()).cpu() for t in range(len(params))]
        res[core] = dict(ops=ops, D=D, dmet=dmet, wall=wall)
        del opt
        torch.cuda.empty_cache()
    rows, null = [], []
    cos = lambda x, y: (x.flatten() @ y.flatten() / (x.norm() * y.norm()).clamp_min(1e-30)).item()
    E, N = res["eigh"], res["ns"]
    for i in range(len(trip)):
        for si, sd in ((0, "A"), (1, "B")):
            de, dn = E["D"][2 * i + si], N["D"][2 * i + si]
            rows.append(dict(pair=i, layer=lay[i][0], module=lay[i][1], side=sd,
                             op_cos=cos(E["ops"][i][si], N["ops"][i][si]),
                             step_cos=cos(de, dn), step_rel=((dn - de).norm() / de.norm().clamp_min(1e-30)).item()))
            if (i, sd) in E["dmet"]:
                lam, V = E["dmet"][(i, sd)]
                r = dict(pair=i, layer=lay[i][0], module=lay[i][1], side=sd)
                for c in NULL_CUTS:
                    Vs = V[:, lam >= c * lam[-1]]
                    for nm, dd in (("eigh", de), ("ns", dn)):
                        Xr = dd if sd == "A" else dd.T
                        r[f"{nm}_perp_{c:g}"] = (1 - (Xr @ Vs).square().sum() / Xr.square().sum()).item()
                null.append(r)
    summ = {k: dict(min=min(r[k] for r in rows), median=sorted(r[k] for r in rows)[len(rows) // 2])
            for k in ("op_cos", "step_cos")}
    summ["step_rel"] = dict(max=max(r["step_rel"] for r in rows), median=sorted(r["step_rel"] for r in rows)[len(rows) // 2])
    out = dict(ckpt=a.ckpt, refresh_wall_s={c: res[c]["wall"] for c in res}, gpu=torch.cuda.get_device_name(0),
               summary=summ, rows=rows, null=null)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(dict(event="summary", **summ, refresh_wall_s=out["refresh_wall_s"])), flush=True)
    for r in null:
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()

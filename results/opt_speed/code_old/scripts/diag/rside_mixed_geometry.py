"""Does the inner R⁻¹ of today's r-side geometry matter? Recipe step vs the 'mixed geometry' step, per pair.

State: a one-sided Nystrom recipe checkpoint (kl-lowrank-polar-lora, precond one-sided, cw_merged_fro), loaded through
the production optimizer exactly as scripts/diag/rside_msign_vs_gram.py does. Per pair, M_A = m_A (r x d_in), M_B = m_B
(d_out x r) the stored momentum; S_A the optimizer's own d-side operator (S_A S_Aᵀ = R_A⁻¹, applied as
_cw_apply_grouped does: D^-1/2 then the Nystrom isqrt), S_B mirrored. Directions:
    today   W_A = msign(M_A S_A) S_Aᵀ     = (M_A R_A⁻¹ M_Aᵀ)^-1/2 M_A R_A⁻¹    (the optimizer's _polar_pair)
    mixed   W_A = (M_A M_Aᵀ)^-1/2 M_A R_A⁻¹                                   (r-side Gram without the inner R⁻¹)
    B:      today W_B = S_B msign(S_Bᵀ M_B),   mixed W_B = R_B⁻¹ M_B (M_Bᵀ M_B)^-1/2.
(M Mᵀ)^-1/2: fp64 eigh of the r x r Gram, eigenvalues floored at --gram_floor · λ_max (κ(M Mᵀ) is reported).
Both go through merged_fro_step (unit-Frobenius factors, one per-pair s). Per pair and factor: cos(dX_mixed, dX_today),
‖dX_mixed − dX_today‖_F/‖dX_today‖_F, and the merged-update cos. Near-null share (pinv_probe.py's definition): M_d =
the realized dense d-side metric (realized_dside_metric), S = span{v : λ_v ≥ c λ_max}, share ‖dA P⊥‖²/‖dA‖²
(‖P⊥ dB‖²/‖dB‖² for B), c ∈ {1e-6, 1e-5, 1e-4, 1e-3}, at --null_layers, for both steps.
Check: today's reconstruction vs the optimizer's own step() from the stored state with zero gradient (cos ≈ 1).

Usage: python scripts/diag/rside_mixed_geometry.py --ckpt <ckpt_stepN> --out results/rside_mixed_geometry/s<N>.json
"""
import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from rside_msign_vs_gram import merged_inner, run_args  # noqa: E402

from lora_playground.checkpoint import apply_checkpoint, read_checkpoint  # noqa: E402
from lora_playground.optim import MERGED_FRO_FLOOR_FRAC, merged_fro_step  # noqa: E402
from lora_playground.utils import collect_lora_pairs_named  # noqa: E402

T0 = time.time()
NULL_CUTS = (1e-6, 1e-5, 1e-4, 1e-3)
MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def log(**d):
    d["sec"] = round(time.time() - T0, 1)
    print(json.dumps(d), flush=True)


def gram_isqrt(G, floor):
    """(n, r, r) PSD -> G^-1/2 (fp32) with eigenvalues floored at floor·λ_max, and κ = λ_max/λ_min (unfloored)."""
    lam, V = torch.linalg.eigh(0.5 * (G + G.transpose(-2, -1)).double())
    lf = torch.maximum(lam, floor * lam[..., -1:])
    kappa = lam[..., -1] / lam[..., 0].clamp_min(1e-300)
    return ((V * lf.rsqrt().unsqueeze(-2)) @ V.transpose(-2, -1)).float(), kappa


def qstats(xs):
    t = torch.tensor(xs, dtype=torch.float64)
    return dict(n=len(xs), p10=t.quantile(0.1).item(), median=t.median().item(), p90=t.quantile(0.9).item(),
                min=t.min().item())


def summarize(rows, null):
    def by(keyf):
        g = defaultdict(list)
        for r in rows:
            g[keyf(r)].append(r)
        out = {}
        for k in sorted(g, key=str):
            rs = g[k]
            out[str(k)] = {f: qstats([r[f] for r in rs]) for f in ("cos_A", "cos_B", "rel_A", "rel_B", "merged_cos")}
        return out
    s = dict(all=by(lambda r: "all"), module=by(lambda r: r["module"]),
             depth=by(lambda r: f"L{4 * (r['layer'] // 4)}-{4 * (r['layer'] // 4) + 3}"))
    nul = {}
    for side in ("A", "B"):
        for c in NULL_CUTS:
            for v in ("today", "mixed"):
                xs = [r[f"{v}_perp_{c:g}"] for r in null if r["side"] == side]
                if xs:
                    nul[f"{side}_{v}_{c:g}"] = qstats(xs)
            for m in MODULES:
                for v in ("today", "mixed"):
                    xs = [r[f"{v}_perp_{c:g}"] for r in null if r["side"] == side and r["module"] == m]
                    if xs:
                        nul[f"{side}_{m}_{v}_{c:g}"] = qstats(xs)
    s["null"] = nul
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--null_layers", default="all", help="'all' or comma list of layer indices")
    ap.add_argument("--gram_floor", type=float, default=1e-12, help="relative eigenvalue floor for (M Mᵀ)^-1/2")
    ap.add_argument("--no_check", action="store_true")
    a = ap.parse_args()
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    ra, cmd = run_args(a.ckpt)
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare = peft.bare_model
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    ck = read_checkpoint(a.ckpt, adapter_in_memory=True)
    apply_checkpoint(ck, bare_model=bare, optimizer=opt)
    del ck
    assert opt.precond == "one-sided" and opt.cw_merged_fro and opt.lowrank_rank > 0, (opt.precond,)
    assert not opt._hb_on and opt.msign == "full" and opt.polar_method == "polar_express"
    trip = collect_lora_pairs_named(bare, "default")
    names = [nm for _, _, nm in trip]
    n = len(trip)
    assert [id(A) for A, _ in opt.pairs] == [id(A) for A, _, _ in trip]
    lay = []
    for nm in names:
        mm = re.search(r"layers\.(\d+)\..*?(\w+_proj)", nm)
        lay.append((int(mm.group(1)), mm.group(2)))
    S = opt.pair_state
    step = int(S[0]["step"])
    log(event="loaded", ckpt=a.ckpt, step=step, pairs=n, optimizer=eff)

    groups = defaultdict(list)
    for i, (A, B) in enumerate(opt.pairs):
        groups[(A.shape[1], B.shape[0])].append(i)
    ops = {}
    with torch.no_grad():
        for idxs in groups.values():
            Q = torch.stack([S[i]["Q"] for i in idxs])
            P = torch.stack([S[i]["P"] for i in idxs])
            Qi = opt._rdinv_side(idxs, "A", Q, partner_trace=P.sum(dim=-1, keepdim=True))
            Pi = opt._rdinv_side(idxs, "B", P, partner_trace=Q.sum(dim=-1, keepdim=True))
            lr = opt._lowrank_group(idxs)
            lr = {k: tuple(t.clone() for t in v) for k, v in lr.items()}
            opt._lr_cache = {}
            ops[tuple(idxs)] = (Qi, Pi, lr)

    def fwdA(g, X):
        Qi, _, lr = ops[g]
        return opt._lowrank_isqrt(lr, "A", X * Qi.unsqueeze(1))

    def unA(g, Y):
        Qi, _, lr = ops[g]
        return opt._lowrank_isqrt(lr, "A", Y) * Qi.unsqueeze(1)

    def fwdB(g, X):
        _, Pi, lr = ops[g]
        return opt._lowrank_isqrt(lr, "B", Pi.unsqueeze(-1) * X)

    def unB(g, Y):
        _, Pi, lr = ops[g]
        return Pi.unsqueeze(-1) * opt._lowrank_isqrt(lr, "B", Y)

    nl = set(range(100)) if a.null_layers == "all" else {int(x) for x in a.null_layers.split(",")}
    rows, keep = [], {}
    with torch.no_grad():
        for g in ops:
            idx = list(g)
            Aw = torch.stack([opt.pairs[i][0].detach().float() for i in idx])
            Bw = torch.stack([opt.pairs[i][1].detach().float() for i in idx])
            MA = torch.stack([S[i]["m_A"] for i in idx]).float()
            MB = torch.stack([S[i]["m_B"] for i in idx]).float()
            zA, zB = fwdA(g, MA), fwdB(g, MB)
            pA, pB = opt._polar_pair(zA, zB)
            MRA, MRB = unA(g, zA), unB(g, zB)                        # M_A R_A⁻¹, R_B⁻¹ M_B
            GiA, kapA = gram_isqrt(MA @ MA.transpose(-2, -1), a.gram_floor)
            GiB, kapB = gram_isqrt(MB.transpose(-2, -1) @ MB, a.gram_floor)
            W = {"today": (unA(g, pA), unB(g, pB)), "mixed": (GiA @ MRA, MRB @ GiB)}
            D = {}
            for v, (WA, WB) in W.items():
                dA, dB, _, _ = merged_fro_step(Aw, Bw, WA, WB, 1.0, opt.cw_merged_lora_scale,
                                               opt.lora_plus_multiplier, MERGED_FRO_FLOOR_FRAC)
                D[v] = (-dA, -dB)
            mt = merged_inner(Aw, Bw, *D["today"], *D["today"])
            mv = merged_inner(Aw, Bw, *D["mixed"], *D["mixed"])
            mx = merged_inner(Aw, Bw, *D["mixed"], *D["today"])
            for j, i in enumerate(idx):
                row = dict(pair=i, layer=lay[i][0], module=lay[i][1],
                           kappa_MMt_A=kapA[j].item(), kappa_MMt_B=kapB[j].item(),
                           merged_cos=(mx[j] / (mv[j] * mt[j]).sqrt()).item())
                for si, sd in ((0, "A"), (1, "B")):
                    X, Y = D["mixed"][si][j], D["today"][si][j]
                    row[f"cos_{sd}"] = (X * Y).sum().div(X.norm() * Y.norm()).item()
                    row[f"rel_{sd}"] = ((X - Y).norm() / Y.norm()).item()
                rows.append(row)
                if lay[i][0] in nl:
                    keep[i] = {v: (D[v][0][j].cpu(), D[v][1][j].cpu()) for v in D}
    rows.sort(key=lambda r: r["pair"])
    log(event="directions_done", cos_A_min=min(r["cos_A"] for r in rows), cos_B_min=min(r["cos_B"] for r in rows))

    null = []
    for i in sorted(keep):
        for si, sd in ((0, "A"), (1, "B")):
            Mt = opt.realized_dside_metric(i, sd).to(dev).float()
            lam, V = torch.linalg.eigh(0.5 * (Mt + Mt.T))
            del Mt
            r = dict(pair=i, layer=lay[i][0], module=lay[i][1], side=sd, d=lam.shape[0])
            for c in NULL_CUTS:
                Vs = V[:, lam >= c * lam[-1]]
                r[f"dimS_{c:g}"] = Vs.shape[1]
                for v, X in keep[i].items():
                    Xr = X[si].to(dev).float()
                    Xr = Xr if sd == "A" else Xr.T                         # rows x d
                    r[f"{v}_perp_{c:g}"] = (1 - (Xr @ Vs).square().sum() / Xr.square().sum()).item()
            null.append(r)
            del V, lam
        torch.cuda.empty_cache()
    log(event="null_done", n=len(null))

    chk = None
    if not a.no_check:
        params = [p for A, B, _ in trip for p in (A, B)]
        with torch.no_grad():
            P0 = [p.detach().clone() for p in params]
            for p in params:
                p.grad = torch.zeros_like(p)
            opt.step()
            dmap = {(i, si): P0[2 * i + si].float() - params[2 * i + si].detach().float()
                    for i in range(n) for si in (0, 1)}
            cos_list = []
            for g in ops:
                idx = list(g)
                Aw = torch.stack([P0[2 * i].float() for i in idx])
                Bw = torch.stack([P0[2 * i + 1].float() for i in idx])
                MA = torch.stack([S[i]["m_A"] for i in idx]).float()   # post-step state: m <- b1 m (zero grad)
                MB = torch.stack([S[i]["m_B"] for i in idx]).float()
                pA, pB = opt._polar_pair(fwdA(g, MA), fwdB(g, MB))
                dA, dB, _, _ = merged_fro_step(Aw, Bw, unA(g, pA), unB(g, pB), 1.0, opt.cw_merged_lora_scale,
                                               opt.lora_plus_multiplier, MERGED_FRO_FLOOR_FRAC)
                for j, i in enumerate(idx):
                    for si, X in ((0, -dA[j]), (1, -dB[j])):
                        Y = dmap[(i, si)]
                        cos_list.append((X * Y).sum().div(X.norm() * Y.norm().clamp_min(1e-30)).item())
        chk = dict(min_cos=min(cos_list), median_cos=sorted(cos_list)[len(cos_list) // 2])
        log(event="check", **chk)

    summ = summarize(rows, null)
    res = dict(ckpt=a.ckpt, step=step, command=cmd, args=vars(a), summary=summ, pairs=rows, null=null, check=chk,
               git=os.popen("git rev-parse HEAD").read().strip())
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    log(event="done", out=a.out)


if __name__ == "__main__":
    main()

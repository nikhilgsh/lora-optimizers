"""Nystrom refresh (current) vs Gram-NS subspace iteration (proposed): optimizer-math microbench.

Recipe: LowRankCurvatureWhitenLoRA (kl-lowrank-polar-lora), k = 256, oversample 64 (l = 320),
LoRA r = 256, Llama-3.2-1B LoRA shapes (16 layers x q,k,v,o,gate,up,down = 112 pairs), production
flags from the recipe's config event (precond one-sided, cw_merged_fro, gram_ns, higham_iters 8,
polar_express ns 8, lowrank_state compact). Synthetic random LoRA params / gradients.

1. CURRENT: a real optimizer instance; after 3 steps (sketch fed) `_lowrank_refresh(force=True)`
   is timed (median of N reps, synced). Split: torch.linalg.eigh is wrapped (synced timers) during
   separate reps; the 1st / 2nd eigh call inside each `_refresh_members` are eigh#1 (F^T F) and
   eigh#2 (Kfull). The captured eigh inputs are re-timed as (a) a per-matrix loop, (a') the magma
   backend, (b) CPU fp64.
2. PROPOSED, per (shape group, side), batched: U = polar(Y) (Y: n x d x k) via
   _polar_express_gram_batched(nsteps=8); K = U^T Y; K^-1/2 via gram_ns_inv_sqrt(nsteps=8,
   eps=1e-4 relative). Eager and torch.compile(dynamic=True) (production --compile compiles both).
3. ACCURACY on synthetic SPD R (d = 2048, k = 256).

  python scripts/bench/refresh_vs_subspace_bench.py --out results/timing/raw/refresh_vs_subspace.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import torch
from torch import nn

import lora_playground.optim as om
from lora_playground.optim import LowRankCurvatureWhitenLoRA

# Production flags (logs/mfro_lowrank_lin0_onesided_k256_llama32_openmath_r256_b16 config event).
PROD = dict(lr=1.2e-1, betas=(0.9, 0.999), delta=1e-4, curvature_beta=0.99, ns_steps=8,
            polar_method="polar_express", cw_picard_iters=1, cw_nesterov=True,
            precond_method="gram_ns", higham_iters=8, kl_coupled=True, soap_v=False,
            diag_metric=True, use_polar=True, precond="one-sided", cw_merged_fro=True,
            cw_metric_init="1e-12",
            lowrank_rank=256, lowrank_oversample=64, lowrank_refresh_every=200,
            lowrank_live_spectrum=False, lowrank_stagger=1, lowrank_innovation="off",
            lowrank_state="compact")
NS = 8          # --muon_ns_steps 8 / --higham_iters 8
R_LORA, H, KV, FF, LAYERS = 256, 2048, 512, 8192, 16
MODULES = [("q", H, H), ("k", H, KV), ("v", H, KV), ("o", H, H),
           ("gate", H, FF), ("up", H, FF), ("down", FF, H)]


class Lora(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias=False)})


class FakeLlama(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.ModuleDict({n: Lora(di, do, R_LORA) for n, di, do in MODULES}) for _ in range(LAYERS))


def sync():
    torch.cuda.synchronize()


def bench(fn, reps, warmup=3):
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), ts


def build_opt(dev):
    torch.manual_seed(0)
    m = FakeLlama().to(dev)
    for p in m.parameters():
        nn.init.normal_(p, std=0.02)
    opt = LowRankCurvatureWhitenLoRA(m, **PROD)
    for t in range(3):
        for p in m.parameters():
            p.grad = torch.randn_like(p) * 1e-3
        opt.step()
    return m, opt


def current_refresh(opt, reps, out):
    step = int(opt.pair_state[0]["step"])
    groups = {}
    for (gkey, side), s in opt._lr_store.items():
        groups[f"{gkey[0]}x{gkey[1]}/{side}"] = (s["Ny"].shape[0], s["Ny"].shape[1], s["Ny"].shape[2])
    out["shape_groups"] = groups   # name -> (n pairs, d, l)
    # cold first call (the optimizer has never refreshed; production's step-200 refresh was its first)
    sync()
    t0 = time.perf_counter()
    opt._lowrank_refresh(step=step, force=True)
    sync()
    out["refresh_cold_first_call_s"] = time.perf_counter() - t0
    med, ts = bench(lambda: opt._lowrank_refresh(step=step, force=True), reps, warmup=2)
    out["refresh_total_s"] = med
    out["refresh_total_all_s"] = ts

    # split: wrap eigh with synced timers
    real_eigh = torch.linalg.eigh
    rec = {"calls": [], "inputs": {}}

    def eigh_timed(X, *a, **k):
        sync()
        t0 = time.perf_counter()
        r = real_eigh(X, *a, **k)
        sync()
        idx = len(rec["calls"]) % 2               # 2 eighs per _refresh_members call
        rec["calls"].append((idx, time.perf_counter() - t0, tuple(X.shape)))
        key = (idx, tuple(X.shape[:1]))
        if key not in rec["inputs"]:
            rec["inputs"][key] = X.detach().clone()
        return r

    torch.linalg.eigh = eigh_timed
    try:
        split_reps = max(3, reps // 4)
        per = []
        for _ in range(split_reps):
            rec["calls"].clear()
            sync()
            t0 = time.perf_counter()
            opt._lowrank_refresh(step=step, force=True)
            sync()
            tot = time.perf_counter() - t0
            e1 = sum(t for i, t, _ in rec["calls"] if i == 0)
            e2 = sum(t for i, t, _ in rec["calls"] if i == 1)
            per.append((tot, e1, e2))
    finally:
        torch.linalg.eigh = real_eigh
    out["split_reps"] = split_reps
    out["split_total_s"] = statistics.median(p[0] for p in per)
    out["eigh1_s"] = statistics.median(p[1] for p in per)
    out["eigh2_s"] = statistics.median(p[2] for p in per)
    out["n_eigh_calls_per_refresh"] = len(rec["calls"])
    out["eigh_batch_shapes"] = sorted({c[2] for c in rec["calls"]})

    # alternatives on the captured eigh inputs (one input per (eigh#, batch size); weight by the
    # number of (group, side) calls with that batch size)
    counts = {}
    for i, _, shp in rec["calls"][: out["n_eigh_calls_per_refresh"]]:
        counts[(i, shp[:1])] = counts.get((i, shp[:1]), 0) + 1
    alt = {"batched_default": 0.0, "loop_default": 0.0, "batched_magma": 0.0, "cpu_fp64": 0.0,
           "cpu_fp64_transfer": 0.0}
    alt_detail = {}
    for key, X in rec["inputs"].items():
        c = counts[key]
        Xs = 0.5 * (X + X.transpose(-2, -1))
        t_b, _ = bench(lambda: real_eigh(Xs), reps)
        t_l, _ = bench(lambda: [real_eigh(Xs[j]) for j in range(Xs.shape[0])], reps)
        prev = torch.backends.cuda.preferred_linalg_library()
        torch.backends.cuda.preferred_linalg_library("magma")
        try:
            t_m, _ = bench(lambda: real_eigh(Xs), reps)
        finally:
            torch.backends.cuda.preferred_linalg_library(prev)
        Xc = Xs.double().cpu()
        cpu_reps = 5
        t_c = statistics.median(_timed_cpu(lambda: real_eigh(Xc)) for _ in range(cpu_reps))
        t_x, _ = bench(lambda: real_eigh(Xs.double().cpu())[1].float().to(X.device), 3, warmup=1)
        alt_detail[f"eigh{key[0] + 1}_n{key[1][0]}"] = dict(
            count=c, batched=t_b, loop=t_l, magma=t_m, cpu_fp64=t_c, cpu_fp64_with_transfer=t_x)
        alt["batched_default"] += c * t_b
        alt["loop_default"] += c * t_l
        alt["batched_magma"] += c * t_m
        alt["cpu_fp64"] += c * t_c
        alt["cpu_fp64_transfer"] += c * t_x
    out["eigh_alternatives_total_s"] = alt
    out["eigh_alternatives_detail"] = alt_detail
    out["cpu_threads"] = torch.get_num_threads()


def _timed_cpu(fn):
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def subspace_update(Y, polar, isqrt):
    U = polar(Y, nsteps=NS)                                   # n x d x k
    K = U.transpose(-2, -1) @ Y                               # n x k x k
    Kh = isqrt(K, nsteps=NS, eps=PROD["delta"], eps_relative=True)
    return U, Kh


def proposed(groups, reps, dev, out):
    k = PROD["lowrank_rank"]
    torch.manual_seed(1)
    Ys = {}
    for name, (n, d, _ell) in groups.items():
        kk = min(k, d // 2)
        Ys[name] = torch.randn(n, d, kk, device=dev)
    res = {}
    for mode in ("eager", "compiled"):
        if mode == "eager":
            polar, isqrt = om._polar_express_gram_batched, om.gram_ns_inv_sqrt
        else:
            polar = torch.compile(om._polar_express_gram_batched, dynamic=True, fullgraph=False)
            isqrt = torch.compile(om.gram_ns_inv_sqrt, dynamic=True, fullgraph=False)
        parts = {}
        for name, Y in Ys.items():
            t_all, _ = bench(lambda: subspace_update(Y, polar, isqrt), reps, warmup=3)
            t_p, _ = bench(lambda: polar(Y, nsteps=NS), reps, warmup=3)
            U = polar(Y, nsteps=NS)
            t_k, _ = bench(lambda: U.transpose(-2, -1) @ Y, reps, warmup=3)
            K = U.transpose(-2, -1) @ Y
            t_i, _ = bench(lambda: isqrt(K, nsteps=NS, eps=PROD["delta"], eps_relative=True), reps, warmup=3)
            parts[name] = dict(total=t_all, polar=t_p, UtY=t_k, isqrt=t_i)

        def run_all():
            for Y in Ys.values():
                subspace_update(Y, polar, isqrt)
        t_tot, _ = bench(run_all, reps, warmup=2)
        res[mode] = dict(per_update_s=t_tot, groups=parts,
                         sum_polar=sum(p["polar"] for p in parts.values()),
                         sum_UtY=sum(p["UtY"] for p in parts.values()),
                         sum_isqrt=sum(p["isqrt"] for p in parts.values()))
    out["proposed"] = res


def accuracy(dev, out):
    torch.manual_seed(2)
    d, k = 2048, 256
    Qm, _ = torch.linalg.qr(torch.randn(d, d, device=dev, dtype=torch.float64))
    spectra = {
        "power_law_i^-1": 1.0 / torch.arange(1, d + 1, device=dev, dtype=torch.float64),
        "one_plus_exp(-i/64)*100": 1.0 + 100.0 * torch.exp(-torch.arange(d, device=dev, dtype=torch.float64) / 64),
    }
    acc = {}
    for name, lam in spectra.items():
        R = ((Qm * lam) @ Qm.T).float()
        Vk = Qm[:, :k].float()
        topk = lam[:k].sum().item()
        U = torch.linalg.qr(torch.randn(d, k, device=dev))[0]
        Uqr = U.clone()
        rows = []
        for it in range(1, 51):
            Y = R @ U
            U = om._polar_express_gram_batched(Y.unsqueeze(0), nsteps=NS).squeeze(0)
            Uqr = torch.linalg.qr(R @ Uqr)[0]
            if it in (1, 5, 10, 20, 30, 50):
                def stats(W):
                    Wo = torch.linalg.qr(W)[0]
                    cos = torch.linalg.svdvals(Vk.T @ Wo)
                    return dict(cos_min=cos.min().item(), cos_mean=cos.mean().item(),
                                energy=(torch.trace(Wo.T @ R @ Wo).item() / topk))
                orth = (U.T @ U - torch.eye(k, device=dev)).norm().item() / k ** 0.5
                rows.append(dict(it=it, gramns=stats(U), qr=stats(Uqr), orth_err_rms=orth))
        # K^-1/2 vs eigh on K = U^T R U at the final iterate
        Kmat = U.T @ (R @ U)
        Kmat = 0.5 * (Kmat + Kmat.T)
        Kh_ns = om.gram_ns_inv_sqrt(Kmat.unsqueeze(0), nsteps=NS, eps=PROD["delta"], eps_relative=True).squeeze(0)
        K64 = Kmat.double()
        lmax = torch.linalg.eigvalsh(K64)[-1]
        ev, V = torch.linalg.eigh(K64 + PROD["delta"] * lmax * torch.eye(k, device=dev, dtype=torch.float64))
        Kh_ref = (V * ev.rsqrt()) @ V.T
        rel = ((Kh_ns.double() - Kh_ref).norm() / Kh_ref.norm()).item()
        # also the K = U^T Y (non-symmetric before symmetrization) form used in the bench
        acc[name] = dict(iters=rows, isqrt_rel_fro_err=rel, K_cond=(ev[-1] / ev[0]).item())
    out["accuracy"] = acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()
    dev = torch.device("cuda")
    out = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "reps": args.reps,
           "prod_flags": {k: v for k, v in PROD.items() if not isinstance(v, tuple)}}
    _, opt = build_opt(dev)
    out["n_pairs"] = len(opt.pairs)
    current_refresh(opt, args.reps, out)
    print(json.dumps({k: out[k] for k in ("refresh_cold_first_call_s", "refresh_total_s", "eigh1_s", "eigh2_s", "split_total_s",
                                           "eigh_alternatives_total_s")}, indent=1), flush=True)
    del opt
    torch.cuda.empty_cache()
    proposed(out["shape_groups"], args.reps, dev, out)
    print(json.dumps({m: {k: v for k, v in r.items() if k != "groups"} for m, r in out["proposed"].items()},
                     indent=1), flush=True)
    accuracy(dev, out)
    print(json.dumps(out["accuracy"], indent=1), flush=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("VERDICT: bench complete,", args.out, flush=True)


if __name__ == "__main__":
    main()

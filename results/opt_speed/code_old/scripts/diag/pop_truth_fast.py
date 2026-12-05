"""Two-timescale basis inside polon's rank budget, scored AS DEPLOYED against the population metric T*(θ_t).

PREDICTION (the coordinator's hypothesis, written before running): the deployed-vs-zero-lag gap of polon's rank-256 part
(≈ .10 on up_proj.B / gate_proj.B, up to .2 on v_proj.B at step 200) sits in a handful of fast-rotating mean-part
directions; replacing the m weakest of polon's 256 directions by the top m of a short-memory gradient average recovers
most of it at m <= 16 and costs nothing on the q_proj sides.

SETTING: scripts/diag/pop_truth_early.py's (same replay, targets, coordinates of polon's live diagonal D_t, Jx).
  slow   polon as deployed at t: (U, K) of the last refresh before t (replayed sketch), R = I + U(K - 1)Uᵀ.
  fast   rows F (r x d) of a short-memory gradient average, in the running average's units, F = G D_t^-1/2 / sqrt(r q_max)
         (q_max = max of the Q / P EMA, so FᵀF is one term of the whitened running average q / q_max):
           mom    G = the optimizer's momentum after step t, read from the checkpoint (pair_state m_A, r x d_in; m_Bᵀ,
                  r x d_out; m <- β1 m + (1 - β1) g with β1 = 0.9, no bias correction: gradient units)
           avg<w> G = the mean of the captured rows of steps t-w+1 .. t (w = 4, 8, 16)
           new    G = the rows of step t (the gradient at θ_{t-1})
         top m right singular vectors V_m of F, ρ_i = their Rayleigh quotients in FᵀF.
  replace<m>  keep polon's 256 - m best pairs (KL score), add the fast top m orthogonalized against the kept ones and
              rotated so FᵀF is diagonal on them (ρ'_i): rank 256.   add<m>: all 256 slow pairs + the fast m: rank 256 + m.
  fast weights: _rq  K_i = max(ρ'_i, 1) (the Rayleigh quotient itself);   _1p  K_i = 1 + ρ'_i (level 1 + the fast
              average's own energy);   _hs  K_i = 1 + c ρ'_i with the single scale c best in hindsight (Jx against the
              truth; an upper bound for any scalar rule).  (The forward-estimate rule was not run.)
Fast part's own lag: ‖V_m(source)ᵀ V_m(μ)‖_F² / m against the top-m right singular vectors of the population mean rows
μ(θ_t) D_t^-1/2 (truth passes merged), with the pass-1-vs-pass-2 value of the same overlap as the ceiling, and the
share of those μ directions already inside polon's deployed span.

    python scripts/diag/pop_truth_fast.py --side 3.up_proj.B --out results/pop_truth_early/fast_3.up_proj.B.json
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
import pop_truth_early as P  # noqa: E402
from dmm_replay import Sim, due, parse  # noqa: E402
from dside_kl_fit import merge  # noqa: E402

from lora_playground.warm_sketch import kl_score, probe_columns  # noqa: E402

MS = (4, 8, 16, 32, 64)
CGRID = [0.0] + torch.logspace(-2, 2, 33).tolist()


def mean_rows(tdir, step, layer, mod, side, dev):
    """Rows of the population mean step gradient μ̂ (r x d) from pass 1, pass 2 and all blocks."""
    pays = {b: torch.load(os.path.join(tdir, f"acc{step}_{b}.pt"), map_location="cpu", weights_only=False, mmap=True)
            for b in ("1a", "1b", "2a", "2b")}
    i = [int(i_) for i_, nm in pays["1a"]["meta"]["names"].items() if tuple(nm) == (layer, mod)][0]
    pays = {b: dict(meta=p["meta"], used=p["used"],
                    acc={k: v for k, v in p["acc"].items() if k.startswith(f"{i}|S{side}")}) for b, p in pays.items()}
    out = {}
    for nm, bl in (("p1", ("1a", "1b")), ("p2", ("2a", "2b")), ("all", ("1a", "1b", "2a", "2b"))):
        mp = merge([pays[b] for b in bl])
        S = (mp["acc"][f"{i}|S{side}0"] + mp["acc"][f"{i}|S{side}1"]).to(dev).double()
        out[nm] = mp["meta"]["accum"] * (S if side == "A" else S.T) / mp["meta"]["M"]
    return out, i


def top_dirs(F, m):
    _, s, Vh = torch.linalg.svd(F, full_matrices=False)
    return Vh[:m].T, s[:m].square()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=P.ROWS)
    ap.add_argument("--truth", default=P.TRUTH)
    ap.add_argument("--ckpts", default=P.CKPTS)
    ap.add_argument("--est", default="/mnt/ceph/users/nghosh/dside_kl_fit/early_est_b16")
    ap.add_argument("--steps", default="100,200,300,400")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from lora_playground.checkpoint import load_optimizer_payload
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    t0 = time.time()
    layer, mod, side = a.side.split(".")
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, stride, every, warm = f["curvature_beta"], f["sketch_stride"], f["refresh_every"], f["refresh_warmup"]
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    p, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    steps = sorted(int(x) for x in a.steps.split(","))
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    sim = Sim(parse("rule=none"), d, k, p, torch.Generator(device=dev).manual_seed(a.seed + 1), dev, U0,
              probe_columns(d, p, gen, "rademacher", torch.float32, dev))
    W0 = torch.zeros(1, 1, device=dev)
    seen = False
    out = dict(side=a.side, d=d, k=k, steps=[])
    for t in range(1, steps[-1] + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        raw = raws[t - 1]
        if t % stride == 0:
            sim.observe(Z, cb ** stride)
            seen = True
        want = t in steps
        if want:
            Us, Ks = sim.U.clone(), sim.K.clone()          # deployed: the fit of the last refresh before t
        if due(t, every, warm) and seen:
            sim.refresh(raw, t, W0, 1.0, False)
        if not want:
            continue
        Dt = (raw / raw.max() + delta).to(P.DT)
        isq = Dt.rsqrt()
        T, _, meta = P.load_truth(a.truth, t, int(layer), mod, side, dev)
        tau = torch.tensor(meta["tau_full"], dtype=P.DT, device=dev)
        tg = P.Targets({nm: P.whiten(T[nm], tau, delta, isq) for nm in ("p1", "p2")})
        del T
        mu, pair = mean_rows(a.truth, t, int(layer), mod, side, dev)
        unit = 1.0 / math.sqrt(r * raw.max().item())
        src = {}
        ps = load_optimizer_payload(os.path.join(a.ckpts, f"ckpt_step{t}"))["pair_state"][pair]
        mom = ps["m_A"].float() if side == "A" else ps["m_B"].float().T
        assert mom.shape == (r, d), mom.shape
        src["mom"] = mom.to(dev, P.DT)
        for w in (4, 8, 16):
            src[f"avg{w}"] = rows[t - w:t].to(P.DT).mean(0)
        src["new"] = rows[t - 1].to(P.DT)
        # zero-lag references (not deployable): the mean of 16 / 128 batches all drawn AT θ_t (estimator-test batches,
        # independent of the truth passes): avg16's noise without its lag, and the mean part nearly noise-free
        est = os.path.join(a.est, f"step{t}", "batch_rows.pt")
        if os.path.exists(est):
            Gz = torch.load(est, map_location="cpu", weights_only=False, mmap=True)
            if a.side in Gz:
                src["zl16"] = Gz[a.side][:16].to(dev, P.DT).mean(0)
                src["zl128"] = Gz[a.side].to(dev, P.DT).mean(0)
            del Gz
        Us = torch.linalg.qr(Us.to(P.DT)).Q
        Ks = Ks.to(P.DT)
        order = torch.argsort(kl_score(Ks), descending=True)
        rec = dict(step=t, cand={}, lag={}, fast_rho={})
        bs = P.Basis(Us, tg)
        rec["cand"]["polon_dep"] = P.scores(*bs.lq(1.0, Ks.reciprocal()), d)["Jx"]
        del bs
        # lag of the fast sources against the population mean directions
        Vmu = {q: top_dirs(x * isq, max(MS))[0] for q, x in mu.items()}
        for m in MS:
            rec["lag"][f"ceiling_m{m}"] = ((Vmu["p1"][:, :m].T @ Vmu["p2"][:, :m]).square().sum() / m).item()
            rec["lag"][f"polon_span_m{m}"] = ((Us.T @ Vmu["all"][:, :m]).square().sum() / m).item()
        for nm, G in src.items():
            F = G * isq * unit
            V, rho = top_dirs(F, max(MS))
            rec["fast_rho"][nm] = rho[:8].tolist()
            for m in MS:
                rec["lag"][f"{nm}_m{m}"] = ((V[:, :m].T @ Vmu["all"][:, :m]).square().sum() / m).item()
                for mode in ("replace", "add"):
                    keep = order[:k - m] if mode == "replace" else order
                    Uk, Kk = Us[:, keep], Ks[keep]
                    Vp = V[:, :m] - Uk @ (Uk.T @ V[:, :m])
                    Vp = torch.linalg.qr(Vp).Q
                    FV = F @ Vp
                    ev, Q = torch.linalg.eigh(FV.T @ FV)
                    Vp, rp = Vp @ Q, ev.clamp_min(0)
                    bs = P.Basis(torch.cat([Uk, Vp], 1), tg)
                    sc = lambda kf: P.scores(*bs.lq(1.0, torch.cat([Kk.reciprocal(), kf.reciprocal()])), d)["Jx"]
                    tag = f"{nm}_{mode}{m}"
                    rec["cand"][tag + "_rq"] = sc(rp.clamp_min(1.0))
                    rec["cand"][tag + "_1p"] = sc(1.0 + rp)
                    best = min(((sc(1.0 + c * rp), c) for c in CGRID), key=lambda x: x[0])
                    rec["cand"][tag + "_hs"], rec["cand"][tag + "_hs_c"] = best
                    if mode == "replace" and nm == "mom":      # dropping the m weakest pairs alone (no fast part)
                        rec["cand"][f"drop{m}"] = sc(torch.ones_like(rp))
                    del bs
        rec["sec"] = round(time.time() - t0, 1)
        out["steps"].append(rec)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        c = rec["cand"]
        print(f"## {a.side} d={d} step {t}: polon deployed {c['polon_dep']:.3f}; drop m weakest "
              + " ".join(f"{c[f'drop{m}']:.3f}" for m in MS))
        for nm in src:
            print(f"  {nm:6s} replace rq " + " ".join(f"{c[f'{nm}_replace{m}_rq']:.3f}" for m in MS)
                  + " | 1p " + " ".join(f"{c[f'{nm}_replace{m}_1p']:.3f}" for m in MS)
                  + " | hs " + " ".join(f"{c[f'{nm}_replace{m}_hs']:.3f}" for m in MS)
                  + " | add hs " + " ".join(f"{c[f'{nm}_add{m}_hs']:.3f}" for m in MS)
                  + " | overlap with μ top-m " + " ".join(f"{rec['lag'][f'{nm}_m{m}']:.2f}" for m in MS), flush=True)
        print("  ceiling (pass 1 vs 2) " + " ".join(f"{rec['lag'][f'ceiling_m{m}']:.2f}" for m in MS)
              + " | μ top-m inside polon's span " + " ".join(f"{rec['lag'][f'polon_span_m{m}']:.2f}" for m in MS),
              flush=True)
        del tg
        torch.cuda.empty_cache()
    print(f"POP_FAST_OK {a.side} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

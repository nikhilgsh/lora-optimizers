"""Scoring of the frozen-checkpoint estimator test (statistics from scripts/diag/pop_truth_estimators.py gen; its
docstring derives E0 / E1 / E2) and the population split T* = M + covariance part.

score:  python scripts/diag/pop_truth_estimators_score.py score --dir <ceph dir> --step 200 --out <json>
        In the coordinates of polon's live damped diagonal D_t, J× (scripts/diag/pop_truth_early.py) against the
        two-pass population truth, T*_full and its mean part T*_msq = M (same τ*, δ):
        estimates of T* (E0, E0ema, E1w, E1p, E2w, E2p): dense (own diagonal), exact top-256 at polon's diagonal
        (K = λ; level 1 / best population level), own diagonal alone, Wishart-matched n_eff (batches);
        estimates of M: Ma (cross-step products of consecutive batches), Mm<β> (rows of an EMA of the batch rows),
        Mc (per batch G_bᵀG_b - V̂_b / B with per-sequence rows), Mp (ḡᵀḡ - Ŝ / (n B)): R = I + U λ Uᵀ on the estimate's
        top-256 (level 1 / best level) and dM = Diag(1 - diag L)₊ + L.
        cap = share of the population's cross-fitted top-256 energy inside the estimate's top-256 span (a basis score
        that no reweighting can change). Disjoint replicates at each n from the chunks; medians printed.
split:  python scripts/diag/pop_truth_estimators_score.py split --out <json>
        trace share of M = μᵀμ in T* at every checkpoint and side (micro-batch units: μᵀμ = accum² E[g_iᵀg_j]_(i≠j)); for
        --detail sides, at polon's diagonal: cross-form Frobenius share, effective ranks, overlap of T*'s top-256
        subspace with M's row space.
"""
import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
import pop_truth_early as P  # noqa: E402
from dmm_leftover import eig_desc  # noqa: E402
from dside_kl_fit import merge, ustat_T  # noqa: E402

SIDES = "3.up_proj.B,3.gate_proj.B,3.q_proj.A,3.q_proj.B,3.v_proj.B"
NS = (8, 16, 32, 64, 128)
ROWS = "/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16_400"
TRUTH = "/mnt/ceph/users/nghosh/dside_kl_fit/early_truth_b16"


def estimators(ch, n, m_mb, B, r):
    """ch: summed chunk statistics of n batches -> ({name: T̂}, {name: M̂}) (d x d, fp64)."""
    A0, Hm, Hs, S = (ch[x].double() for x in ("A0", "Hm", "Hs", "S"))
    gbar = S / n
    mean = gbar.T @ gbar
    out, mo = {"E0": A0 / n}, {}
    for nm, H, mu in (("E1", Hm, m_mb), ("E2", Hs, B)):
        Sv = mu * mu / (n * (mu - 1)) * (H - A0 / mu)        # Cov of the unit's own mean-loss gradient, within-batch
        out[nm + "w"] = mean + (1.0 - 1.0 / n) * Sv / mu
        out[nm + "p"] = ustat_T(H, S, n * mu, mu, 1)
        if nm == "E2":
            mo["Mc"] = A0 / n - Sv / mu
            mo["Mp"] = mean - Sv / (n * mu)
    sym = lambda v: 0.5 * (v + v.T) / r
    return {k: sym(v) for k, v in out.items()}, {k: sym(v) for k, v in mo.items()}


def m_estimators(G, r):
    """Estimates of M from the batch rows alone, G (n, r, d): Ma = mean of sym(G_uᵀG_{u+1}) over consecutive batches;
    Mm<β> = mᵀm, m the bias-corrected EMA of the batch rows at decay β (biased up by the noise of m; rank <= r)."""
    n = G.shape[0]
    G = G.double()
    X = torch.zeros(G.shape[2], G.shape[2], dtype=G.dtype, device=G.device)
    for u in range(n - 1):
        X.add_(G[u].T @ G[u + 1])
    out = {"Ma": 0.5 * (X + X.T) / (n - 1) / r}
    for beta in (0.9, 0.99):
        m = torch.zeros_like(G[0])
        for u in range(n):
            m.mul_(beta).add_(G[u], alpha=1.0 - beta)
        m = m / (1.0 - beta ** n)
        out[f"Mm{beta:g}"] = m.T @ m / r
    return out


def basis_scores(ctx, U, nvec):
    res = {}
    for part in ("full", "msq"):
        bs = P.Basis(U, ctx["tg"][part])
        sfx = "" if part == "full" else "_msq"
        res["top_l1" + sfx] = P.scores(*bs.lq(1.0, nvec), ctx["d"])["Jx"]
        w = bs.best_w(nvec, ("p1", "p2"), ("p1", "p2"))
        res["top_lp" + sfx] = P.scores(*bs.lq(w, nvec), ctx["d"])["Jx"] if w == w else float("nan")
        res["cap" + sfx] = 0.5 * (bs.Gd["p1"].sum().item() + bs.Gd["p2"].sum().item()) / ctx["cap_ref"][part]
        del bs
    return res


def score_full(ctx, Te):
    from lora_playground.warm_sketch import neff_frobenius
    tg, d, k = ctx["tg"]["full"], ctx["d"], ctx["k"]
    R = P.whiten(Te, Te.diagonal().amax(), ctx["delta"], ctx["isq"])
    inv, clamped = P.chol_inv(R)
    res = dict(dense=P.scores(*P.lq_dense(tg, inv), d)["Jx"], clamped=clamped)
    dg = R.diagonal()
    X = {i: C / dg.unsqueeze(1) for i, C in tg.C.items()}
    res["diag"] = P.scores({i: x.diagonal().sum().item() for i, x in X.items()},
                           {p: P.tr2(X[p[0]], X[p[1]]) for p in tg.pairs}, d)["Jx"]
    del X
    lam, V = eig_desc(R.float())
    res.update(basis_scores(ctx, V[:, :k].to(P.DT), lam[:k].to(P.DT).clamp_min(1e-8).reciprocal()))
    T = ctx["T"]
    ne, _, share = neff_frobenius(Te, T["p1"], T["p2"], 0.5 * (T["p1"] + T["p2"]))
    res.update(neff=ne, neff_truth_noise_share=share)
    return res


def score_mean(ctx, Me, tau0):
    """L = top-k positive part of D_t^-1/2 (M̂ / τ0) D_t^-1/2 = U λ Uᵀ (τ0 = max diag of the same batches' E0)."""
    d, k, isq = ctx["d"], ctx["k"], ctx["isq"]
    C = (Me / tau0) * isq.unsqueeze(1) * isq.unsqueeze(0)
    lam, V = eig_desc(C.float())
    U, lk = V[:, :k].to(P.DT), lam[:k].to(P.DT).clamp_min(0)
    del V
    res = basis_scores(ctx, U, (1.0 + lk).reciprocal())
    L = (U * lk) @ U.T
    R = L + torch.diag((1.0 - L.diagonal()).clamp_min(0.05))
    inv, _ = P.chol_inv(R)
    res["dM"] = P.scores(*P.lq_dense(ctx["tg"]["full"], inv), d)["Jx"]
    res["rank_pos"] = int((lam[:k] > 1e-6 * lam[0]).sum())
    return res


def print_side(spec, sd, step):
    rows, k = sd["rows"], sd["k"]

    def md(nm, n, key):
        v = sorted(x[key] for x in rows if x["est"] == nm and x["n"] == n and x.get(key) is not None and x[key] == x[key])
        return v[len(v) // 2] if v else float("nan")
    print(f"## {spec} d={sd['d']} step {step}: medians over disjoint replicates. Jx vs T*_full: dense | top{k} level 1 | "
          f"top{k} best level | diag ; cap ; Jx of top{k} (best level) vs T*_msq ; n_eff (batches)")
    for nm in ("E0", "E0ema", "E1w", "E1p", "E2w", "E2p"):
        for n in NS:
            if any(x["est"] == nm and x["n"] == n for x in rows):
                print(f"  {nm:6s} n={n:4d}: {md(nm, n, 'dense'):6.3f} | {md(nm, n, 'top_l1'):6.3f} | "
                      f"{md(nm, n, 'top_lp'):6.3f} | {md(nm, n, 'diag'):6.3f} ; cap {md(nm, n, 'cap'):5.3f} ; "
                      f"msq {md(nm, n, 'top_lp_msq'):6.3f} ; n_eff {md(nm, n, 'neff'):7.1f}", flush=True)
    print(f"  mean-part estimates: I + UλUᵀ level 1 | best level | dM vs T*_full ; cap (of T*_full) cap_msq (of M) ; "
          f"Jx (best level) vs T*_msq")
    for nm in ("Ma", "Mm0.9", "Mm0.99", "Mc", "Mp"):
        for n in NS:
            if any(x["est"] == nm and x["n"] == n for x in rows):
                print(f"  {nm:6s} n={n:4d}: {md(nm, n, 'top_l1'):6.3f} | {md(nm, n, 'top_lp'):6.3f} | dM "
                      f"{md(nm, n, 'dM'):6.3f} ; cap {md(nm, n, 'cap'):5.3f} cap_msq {md(nm, n, 'cap_msq'):5.3f} ; msq "
                      f"{md(nm, n, 'top_lp_msq'):6.3f}", flush=True)


def score(a):
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    meta_f = torch.load(os.path.join(a.dir, "meta.pt"), map_location="cpu", weights_only=False)
    meta = meta_f["meta"]
    assert meta["step"] == a.step
    n_chunks = len([f for f in os.listdir(a.dir) if f.startswith("chunk")])
    out = dict(step=a.step, dir=a.dir, sides={}, n_chunks=n_chunks, chunk=meta["chunk"], data_start=meta["data_start"],
               unit_relerr=meta["unit_relerr"])
    chunks = [torch.load(os.path.join(a.dir, f"chunk{j:02d}.pt"), map_location="cpu", weights_only=False, mmap=True)
              for j in range(n_chunks)]
    Gall = torch.load(os.path.join(a.dir, "batch_rows.pt"), map_location="cpu", weights_only=False, mmap=True)
    for spec in (a.sides.split(",") if a.sides else list(meta["sides"].values())):
        layer, mod, side = spec.split(".")
        f = torch.load(os.path.join(a.rows, f"rows_{spec}.pt"), map_location="cpu", weights_only=False, mmap=True)
        raw = f["raw"][a.step - 1].to(dev)
        delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
        k = max(min(f["rank"], raw.numel() - f["oversample"]), 1)
        d, r = raw.numel(), meta["lora_r"]
        isq = (raw / raw.max() + delta).to(P.DT).rsqrt()
        ctx = dict(isq=isq, delta=delta, k=k, d=d, tg={}, cap_ref={})
        for part in ("full", "msq"):
            T, _, tmeta = P.load_truth(a.truth, a.step, int(layer), mod, side, dev, part)
            tau = torch.tensor(tmeta["tau_full"], dtype=P.DT, device=dev)
            ctx["tg"][part] = P.Targets({nm: P.whiten(T[nm], tau, delta, isq) for nm in ("p1", "p2")})
            if part == "full":
                ctx["T"] = {x: T[x] for x in ("p1", "p2")}
            del T
            v = []                 # the population's own top-k energy, cross-fitted (basis of one pass, energy on the other)
            for x, y in (("p1", "p2"), ("p2", "p1")):
                _, V = eig_desc(ctx["tg"][part].C[x].float())
                Vk = V[:, :k].to(P.DT)
                v.append(((ctx["tg"][part].C[y] @ Vk) * Vk).sum().item())
                del V, Vk
            ctx["cap_ref"][part] = sum(v) / 2
        rows = []
        G = Gall[spec]
        if a.twin:
            # zero-lag twin of the training EMA at this step: the same weights (decay β per step at stride 2 over the
            # run's t // 2 sketch updates, at most the 128 batches generated), all batches drawn at θ_t
            nu = min(a.step // 2, G.shape[0])
            for beta in (0.98, 0.99, 0.995, 0.998):
                b = beta ** 2
                Te = torch.zeros(d, d, dtype=P.DT, device=dev)
                for j in range(nu):
                    Gj = G[j].to(dev).double()
                    Te.add_(Gj.T @ Gj, alpha=b ** j)
                rows.append(dict(est=f"twin{beta:g}", n=nu, rep=0, **score_full(ctx, Te / r)))
                x = rows[-1]
                print(f"  {spec} step {a.step} twin β={beta:g} ({nu} updates): dense {x['dense']:.3f} | top{k} level 1 "
                      f"{x['top_l1']:.3f} | best level {x['top_lp']:.3f} | cap {x['cap']:.3f}", flush=True)
            out["sides"][spec] = dict(d=d, k=k, rows=rows)
            json.dump(out, open(a.out, "w"), indent=1)
            continue
        for n in NS:
            per = n // meta["chunk"]
            for rep in range(min(n_chunks // per, a.max_reps)):
                ch = {x: sum(chunks[j][spec][x].to(dev).double() for j in range(rep * per, (rep + 1) * per))
                      for x in ("A0", "Hm", "Hs", "S")}
                Ts, Ms = estimators(ch, n, meta["accum"], meta["accum"] * meta["batch_size"], r)
                Ms.update(m_estimators(G[rep * n:(rep + 1) * n].to(dev), r))
                tau0 = Ts["E0"].diagonal().amax()
                del ch
                for nm in list(Ts):
                    rows.append(dict(est=nm, n=n, rep=rep, **score_full(ctx, Ts.pop(nm))))
                for nm in list(Ms):
                    rows.append(dict(est=nm, n=n, rep=rep, **score_mean(ctx, Ms.pop(nm), tau0)))
                torch.cuda.empty_cache()
        for n_e, mats in meta_f["ema"].items():
            rows.append(dict(est="E0ema", n=int(n_e), rep=0, **score_full(ctx, mats[spec].to(dev).double() / r)))
        out["sides"][spec] = dict(d=d, k=k, rows=rows, truth=tmeta, cap_ref=ctx["cap_ref"])
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        print_side(spec, out["sides"][spec], a.step)
        del ctx
        torch.cuda.empty_cache()
    print("POP_EST_OK", a.out, flush=True)


def split(a):
    from nlalib.spd import effective_rank

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out, det = [], []
    detail = set(a.detail.split(",")) if a.detail else set()
    for step in (int(x) for x in a.steps.split(",")):
        fs = [os.path.join(a.truth, f"acc{step}_{b}.pt") for b in ("1a", "1b", "2a", "2b")]
        if not all(os.path.exists(f) for f in fs):
            continue
        pays = [torch.load(f, map_location="cpu", weights_only=False, mmap=True) for f in fs]
        pay, p1, p2 = merge(pays), merge(pays[:2]), merge(pays[2:])
        meta = pay["meta"]
        M, accum, r = meta["M"], meta["accum"], meta["lora_r"]
        for i, (L, mod) in sorted(meta["names"].items(), key=lambda x: int(x[0])):
            for s in "AB":
                g = lambda k_: pay["acc"][f"{i}|{k_}"].to(dev).double()
                H, S = g(f"H{s}0") + g(f"H{s}1"), g(f"S{s}0") + g(f"S{s}1")
                if s == "B":
                    S = S.T
                trH, trSS = H.diagonal().sum().item(), S.square().sum().item()
                cross = (trSS - trH) / (M * (M - 1))                 # tr E[g_iᵀ g_j], i ≠ j
                tr_mean = accum * accum * cross                     # tr μᵀμ (step-gradient units)
                tr_T = accum * trH / M + accum * (accum - 1) * cross
                out.append(dict(step=step, layer=L, module=mod, side=s, d=H.shape[0], mean_share=tr_mean / tr_T, M=M))
                spec = f"{L}.{mod}.{s}"
                if spec not in detail:
                    continue
                f = torch.load(os.path.join(a.rows, f"rows_{spec}.pt"), map_location="cpu", weights_only=False, mmap=True)
                raw = f["raw"][step - 1].to(dev)
                delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
                isq = (raw / raw.max() + delta).to(P.DT).rsqrt()
                wh = lambda X: X * isq.unsqueeze(1) * isq.unsqueeze(0)
                Tw = {q: wh(P.truth_part(pp, int(i), s, dev, "full")) for q, pp in (("1", p1), ("2", p2), ("m", pay))}
                Mw = {q: wh(P.truth_part(pp, int(i), s, dev, "msq")) for q, pp in (("1", p1), ("2", p2))}
                mu = (accum * S / M) * isq / math.sqrt(r)             # rows of μ̂ D_t^-1/2 / √r: μ̂ᵀμ̂ ≈ whitened M
                sv = torch.linalg.svdvals(mu).square()
                Vm = torch.linalg.svd(mu, full_matrices=False).Vh.T   # d x r: M's row space
                lamT, VT = eig_desc(Tw["m"].float())
                Vk = VT[:, :256].to(P.DT)
                lamV = torch.linalg.eigvalsh(Tw["m"] - mu.T @ mu).clamp_min(0)
                det.append(dict(
                    step=step, side=spec, d=H.shape[0],
                    trace_share_w=(sv.sum() / Tw["m"].diagonal().sum()).item(),
                    fro_share_cross=math.sqrt(max(P.tr2(Mw["1"], Mw["2"]), 0.0) / P.tr2(Tw["1"], Tw["2"])),
                    erank_M=effective_rank(sv).item(), erank_cov=effective_rank(lamV).item(),
                    erank_T=effective_rank(lamT.double().clamp_min(0)).item(),
                    top256_in_Mrow=((Vk.T @ Vm).square().sum() / 256).item(),
                    M_energy_in_top256=((mu @ Vk).square().sum() / sv.sum()).item(),
                    top256_energy_from_M=((mu @ Vk).square().sum() / lamT[:256].double().sum()).item()))
                print(json.dumps(det[-1]), flush=True)
                del Tw, Mw, VT, Vk
        del pay, pays, p1, p2
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(trace=out, detail=det), open(a.out, "w"), indent=1)
    steps = sorted({x["step"] for x in out})
    print("trace share of the mean part μᵀμ in T* (unwhitened; mean of layers 3 and 11):")
    print(f"{'module':>10} {'s':>2} {'d':>5} " + " ".join(f"{'t=' + str(t):>8}" for t in steps))
    for mod in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        for s in "AB":
            xs = [x for x in out if x["module"] == mod and x["side"] == s]
            print(f"{mod:>10} {s:>2} {xs[0]['d']:>5} " + " ".join(
                f"{sum(x['mean_share'] for x in xs if x['step'] == t) / max(1, sum(1 for x in xs if x['step'] == t)):8.4f}"
                for t in steps))
    print("POP_SPLIT_OK", a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--dir", required=True)
    s.add_argument("--step", type=int, required=True)
    s.add_argument("--sides", default="")
    s.add_argument("--rows", default=ROWS)
    s.add_argument("--truth", default=TRUTH)
    s.add_argument("--max_reps", type=int, default=4)
    s.add_argument("--twin", action="store_true", help="only the zero-lag twins of the training EMA")
    s.add_argument("--out", required=True)
    p = sub.add_parser("split")
    p.add_argument("--truth", default=TRUTH)
    p.add_argument("--rows", default=ROWS)
    p.add_argument("--steps", default="100,200,300,400")
    p.add_argument("--detail", default=SIDES)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"score": score, "split": split}[a.cmd](a)


if __name__ == "__main__":
    main()

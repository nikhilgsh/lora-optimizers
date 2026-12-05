"""Is the mean part's diagonal a better preconditioner diagonal than diag(T*)? Cross-fitted, with causal estimators.

PREDICTION (before running): the lead from pop_truth_dimuon_diag.py (diag(M) beats diag(T*) as a diagonal-only metric
against T*_full on up_proj.B / gate_proj.B / q_proj.A) survives cross-fitting, because the J-optimal diagonal for a
matrix with a strong low-rank part is not its own diagonal: it must also pay for the off-diagonal mass, which sits on
the coordinates the mean rows load on. Cross-step products recover diag(M) only weakly (the mean oscillates).

All diagonals are Q̂ = D (no whitening by polon's diagonal is involved: a diagonal-only J depends on D alone),
    J(D; T) = 1 - Σ_j T_jj w_j / sqrt(d wᵀ(T∘T)w),  w = 1 / D,
cross form: the linear term on the mean of two independent truth blocks x, y and the quadratic term wᵀ(T_x∘T_y)w.
Targets T/τ* + δ I (τ* = max diag of the full pass mean, δ = 1e-4): full, and var (covariance part).
Truth-built diagonals are built on ONE pass and scored on the OTHER pass's two blocks; both directions averaged.
  family   D_c = (diag(cov) + c diag(M))₊ / max + δ,  c = 0, 1 (= diag T*), 4, 16, 64, inf (= diag M); best c on a grid
  Jopt     the J-optimal diagonal of the builder pass, w <- w ∘ a / (Hw) · (wᵀHw / aᵀw) (a = diag T̃, H = T̃∘T̃,
           300 iterations from w = 1 / a): the fixed point of max aᵀw / sqrt(wᵀHw) over w >= 0
  polon    q_t / max q_t + δ
Causal estimates of diag(M) from the captured rows g_u (r x d), per coordinate j (truth-independent; scored on both
block pairs):
  xa<β>    EMA_β over u of Σ_i g_u[i,j] g_{u-1}[i,j]                       (cross-step products; β = 0.9, 0.99)
  xb       EMA_0.99 over u of Σ_i m_{u-1}[i,j] g_u[i,j],  m the β1 = 0.9 momentum
  xc<W>    ((Σ_window g)² - Σ_window g²) summed over i, / (W (W - 1))        (U-statistic; W = 16, 64)
  each as D = max(est, 1e-3 max est) / max + δ ("alone") and as D = (q + c est₊ / r) / max + δ with polon's q standing
  in for diag(cov) + diag(M) ("q+c", c = 4, 16, 64).
Rank part: D^1/2 (I + U(K - 1)Uᵀ) D^1/2 with exact top-256 of the dense running average in D's coordinates (own
leftover level), D from pass 1, scored on pass 2's blocks.

    python scripts/diag/pop_truth_meandiag.py --side 3.up_proj.B --out results/pop_truth_early/meandiag_3.up_proj.B.json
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
from pop_truth_dimuon_diag import slope, spearman  # noqa: E402

CS = (0.0, 1.0, 4.0, 16.0, 64.0, float("inf"))
CGRID = [0.0] + torch.logspace(-1, 3, 25).tolist() + [float("inf")]


def fam(dV, dM, c, delta):
    x = (dM if c == float("inf") else dV + c * dM).clamp_min(0)
    return x / x.amax() + delta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=P.ROWS)
    ap.add_argument("--truth", default=P.TRUTH)
    ap.add_argument("--steps", default="100,200,300,400")
    ap.add_argument("--no_rank", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    layer, mod, side = a.side.split(".")
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, stride = f["curvature_beta"], f["sketch_stride"]
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    k = max(min(f["rank"], d - f["oversample"]), 1)
    steps = sorted(int(x) for x in a.steps.split(","))
    Td = torch.zeros(d, d, device=dev)
    mom = torch.zeros(r, d, device=dev, dtype=P.DT)
    xa = {b: torch.zeros(d, device=dev, dtype=P.DT) for b in (0.9, 0.99)}
    xb = torch.zeros(d, device=dev, dtype=P.DT)
    prev = None
    out = dict(side=a.side, d=d, steps=[])
    for t in range(1, steps[-1] + 1):
        G = rows[t - 1].to(P.DT)
        if prev is not None:
            c1 = (G * prev).sum(0)
            for b, x in xa.items():
                x.mul_(b).add_(c1, alpha=1.0 - b)
            xb.mul_(0.99).add_((mom * G).sum(0), alpha=0.01)
        mom.mul_(0.9).add_(G, alpha=0.1)
        prev = G
        if t % stride == 0:
            Z = rows[t - 1].float() / math.sqrt(r)
            Td.mul_(cb ** stride).addmm_(Z.T, Z, alpha=1.0 - cb ** stride)
        if t not in steps:
            continue
        raw = raws[t - 1].to(P.DT)
        Tf, _, meta = P.load_truth(a.truth, t, int(layer), mod, side, dev, "full")
        Tm, _, _ = P.load_truth(a.truth, t, int(layer), mod, side, dev, "msq")
        tau = meta["tau_full"]
        names = ("a1", "b1", "a2", "b2", "p1", "p2")
        dg = {p: {x: T[x].diagonal().clone() for x in names} for p, T in (("full", Tf), ("msq", Tm))}
        est = {"xa0.9": xa[0.9].clone(), "xa0.99": xa[0.99].clone(), "xb": xb.clone()}
        for W in (16, 64):
            w = rows[t - W:t].to(P.DT)
            est[f"xc{W}"] = (w.sum(0).square() - w.square().sum(0)).sum(0) / (W * (W - 1))
            del w
        rec = dict(step=t, J={"full": {}, "var": {}}, best_c={}, corr={}, neg={}, rank={}, opt={})
        acc = {}

        def add(part, nm, v):
            acc.setdefault((part, nm), []).append(v)
        for build, (x, y) in (("p1", ("a2", "b2")), ("p2", ("a1", "b1"))):
            dTb, dMb = dg["full"][build], dg["msq"][build]
            dVb = dTb - dMb
            for part in ("full", "var"):
                tx = Tf[x] if part == "full" else Tf[x] - Tm[x]
                ty = Tf[y] if part == "full" else Tf[y] - Tm[y]
                tx, ty = tx / tau, ty / tau
                tx = tx + delta * torch.eye(d, dtype=P.DT, device=dev)
                ty = ty + delta * torch.eye(d, dtype=P.DT, device=dev)
                H = tx * ty
                av = 0.5 * (tx.diagonal() + ty.diagonal())
                J = lambda D: 1.0 - ((av / D).sum() / torch.sqrt(d * ((1.0 / D) @ (H @ (1.0 / D))))).item()
                add(part, "polon", J(raw / raw.max() + delta))
                for c in CS:
                    add(part, f"c{c:g}", J(fam(dVb, dMb, c, delta)))
                best = min(((J(fam(dVb, dMb, c, delta)), c) for c in CGRID), key=lambda z: z[0])
                add(part, "c_best", best[0])
                acc.setdefault((part, "c_best_c"), []).append(best[1])
                # J-optimal diagonal of the builder pass
                tb = (Tf[build] if part == "full" else Tf[build] - Tm[build]) / tau
                tb = tb + delta * torch.eye(d, dtype=P.DT, device=dev)
                Hb, ab = tb * tb, tb.diagonal().clone()
                w = 1.0 / ab
                for _ in range(300):
                    Hw = Hb @ w
                    w = w * (ab / Hw.clamp_min(1e-300)) * ((w @ Hw) / (ab @ w))
                Dopt = 1.0 / w.clamp_min(1e-300)
                add(part, "Jopt", J(Dopt))
                if part == "full" and build == "p1":
                    lo = lambda v: v.clamp_min(1e-12 * v.max())
                    rec["opt"] = {tn: dict(spearman=spearman(Dopt, v), slope=slope(lo(v), Dopt))
                                  for tn, v in (("T", dTb), ("M", dMb.clamp_min(0)), ("V", dVb.clamp_min(0)))}
                    rec["opt"]["ratio_vs_M_spearman"] = spearman(Dopt / lo(dTb), dMb.clamp_min(0) / lo(dTb))
                del Hb, tb
                for nm, e in est.items():
                    add(part, nm, J(e.clamp_min(1e-3 * e.max()) / e.max() + delta))
                    for c in (4.0, 16.0, 64.0):
                        v = raw + c * e.clamp_min(0) / r
                        add(part, f"{nm}_q+{c:g}", J(v / v.max() + delta))
                del H, tx, ty
        for (part, nm), v in acc.items():
            if nm == "c_best_c":
                rec["best_c"][part] = v
            else:
                rec["J"][part][nm] = sum(v) / len(v)
        dT, dM = 0.5 * (dg["full"]["p1"] + dg["full"]["p2"]), 0.5 * (dg["msq"]["p1"] + dg["msq"]["p2"])
        dV = dT - dM
        top = dM >= torch.quantile(dM, 0.9)
        for nm, e in est.items():
            pos = e > 0
            rec["corr"][nm] = dict(
                M=dict(spearman=spearman(e, dM), slope=slope(dM[pos & (dM > 0)], e[pos & (dM > 0)])),
                V=dict(spearman=spearman(e, dV), slope=slope(dV[pos & (dV > 0)], e[pos & (dV > 0)])))
            rec["neg"][nm] = dict(frac=(~pos).double().mean().item(), frac_in_top10pct_M=(~pos)[top].double().mean().item(),
                                  neg_mass=(e.clamp_max(0).abs().sum() / e.abs().sum()).item())
        rec["corr"]["truth_M_p1_vs_p2"] = spearman(dg["msq"]["p1"], dg["msq"]["p2"])
        if not a.no_rank:
            tdg = Td.diagonal()
            dTb, dMb = dg["full"]["p1"], dg["msq"]["p1"]
            for nm, D in (("polon", raw / raw.max() + delta), ("c1", fam(dTb - dMb, dMb, 1.0, delta)),
                          ("c16", fam(dTb - dMb, dMb, 16.0, delta)), ("cinf", fam(dTb - dMb, dMb, float("inf"), delta))):
                isq = D.rsqrt()
                tg = P.Targets({x: P.whiten(Tf[x], torch.tensor(tau, dtype=P.DT, device=dev), delta, isq)
                                for x in ("a2", "b2")})
                Cs = P.whiten(Td.to(P.DT), tdg.amax().to(P.DT), delta, isq)
                lam, V = eig_desc(Cs.float())
                bs = P.Basis(V[:, :k].to(P.DT), tg)
                z = P.sample_level(lam, k)
                l, q = bs.lq(1.0 / z, lam[:k].to(P.DT).clamp_min(1e-8).reciprocal())
                rec["rank"][nm] = P.score_on(l, q, d, ("a2", "b2"))
                del bs, tg, V, Cs
        out["steps"].append(rec)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        for part in ("full", "var"):
            J = rec["J"][part]
            print(f"## {a.side} d={d} step {t} target {part}: polon {J['polon']:.3f} | c=0 {J['c0']:.3f} c=1 (diag T*) "
                  f"{J['c1']:.3f} c=4 {J['c4']:.3f} c=16 {J['c16']:.3f} c=64 {J['c64']:.3f} c=inf (diag M) "
                  f"{J['cinf']:.3f} | best c {rec['best_c'][part]} -> {J['c_best']:.3f} | J-optimal diagonal "
                  f"{J['Jopt']:.3f}")
            print("   causal alone: " + " ".join(f"{nm} {J[nm]:.3f}" for nm in est) + " | q+c (4/16/64): "
                  + " ".join(f"{nm} {J[nm + '_q+4']:.3f}/{J[nm + '_q+16']:.3f}/{J[nm + '_q+64']:.3f}" for nm in est),
                  flush=True)
        print("   J-optimal diagonal vs diag T / M / cov (ρ, slope): "
              + " ".join(f"{tn} {v['spearman']:.2f}/{v['slope']:.2f}" for tn, v in rec["opt"].items() if isinstance(v, dict))
              + f" | ρ(Dopt/diagT, diagM/diagT) {rec['opt']['ratio_vs_M_spearman']:.2f}")
        for nm in est:
            c, ng = rec["corr"][nm], rec["neg"][nm]
            print(f"   {nm:7s} vs M ρ {c['M']['spearman']:.2f} slope {c['M']['slope']:.2f} | vs cov ρ "
                  f"{c['V']['spearman']:.2f} slope {c['V']['slope']:.2f} | negative: {ng['frac']:.2f} of coordinates, "
                  f"{ng['frac_in_top10pct_M']:.2f} of the top-10% diag(M) ones, {ng['neg_mass']:.2f} of |mass|")
        print(f"   truth diag(M) pass 1 vs pass 2 ρ {rec['corr']['truth_M_p1_vs_p2']:.2f} | diag + exact top-256 "
              f"(own level): " + " ".join(f"{nm} {v:.3f}" for nm, v in rec["rank"].items()), flush=True)
        del Tf, Tm
        torch.cuda.empty_cache()
    print("MEANDIAG_OK", a.side, flush=True)


if __name__ == "__main__":
    main()

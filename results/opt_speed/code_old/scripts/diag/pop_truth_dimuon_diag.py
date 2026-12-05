"""What does an "instantaneous" diagonal like DiMuon's capture, against the population metric?

DiMuon (lora_playground/third_party/dimuon.py `_conditioner`, damping default 1e-4): per factor, with the PREVIOUS
momentum m (β1 = 0.9 EMA of the gradient), e_j = Σ_rows m_ij² per d-side coordinate, cond = (e / max e + damping)^-1/4,
step = left · polar(left · m_new · right) · right. In polon's convention (step = msign(M Q^-1/2) Q^-1/2) the d-side
factor is Q^-1/2 = cond, i.e. the metric the step realizes is Q = D_mom^1/2 with D_mom = e / max e + damping. Both are
scored: "mom" = D_mom (the diagonal of the squared short average, as a metric) and "mom_sqrt" = D_mom^1/2 (as applied).

Diagonal candidates D (Q̂ = D), each scored by the cross form Jx (scripts/diag/pop_truth_early.py) against T*_full,
T*_var (covariance part) and T*_msq (mean part), all damped as T/τ* + δ I with the full target's τ*:
  mom_ckpt[_sqrt]   from the checkpoint's momentum (pair_state m_A rows, or m_Bᵀ)
  mom<β>[_sqrt]     momentum recomputed from the captured rows at β1 = 0.9, 0.99, and 0 (the newest gradient alone)
  polon             q_t / max q_t + δ (running average of squares)
  popT, popM, popV  diag of the population T*, of its mean part M, of its covariance part (each / its max + δ; built
                    from the same passes they are scored on: the dependence is d numbers, bias not removed)
Correlations of log e (momentum energy) and of log q (polon) with log diag(T*), log diag(M), log diag(cov): Spearman
and least-squares log-log slope. Persistence: correlation of log e_t with log e_{t-1}, e_{t-5}, e_{t-20} (β1 = 0.9,
recomputed along the capture), and the same for polon's q.
Rank part: exact top-256 of the dense running average whitened by D (K = λ, level = its own leftover level), Jx of
D^1/2 (I + U(K - 1)Uᵀ) D^1/2 against T*_full, for D = polon, mom_ckpt, mom_ckpt_sqrt.

    python scripts/diag/pop_truth_dimuon_diag.py --side 3.up_proj.B --out results/pop_truth_early/dimuon_3.up_proj.B.json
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

DAMP = 1e-4          # Dimuon.__init__ default `damping`; equal to the run's δ
LAGS = (1, 5, 20)


def spearman(a, b):
    ra, rb = a.argsort().argsort().double(), b.argsort().argsort().double()
    return torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()


def slope(x, y):
    x, y = x.clamp_min(1e-300).log(), y.clamp_min(1e-300).log()
    x, y = x - x.mean(), y - y.mean()
    return ((x * y).sum() / (x * x).sum()).item()


def pcorr(a, b):
    return torch.corrcoef(torch.stack([a.clamp_min(1e-300).log(), b.clamp_min(1e-300).log()]))[0, 1].item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=P.ROWS)
    ap.add_argument("--truth", default=P.TRUTH)
    ap.add_argument("--ckpts", default=P.CKPTS)
    ap.add_argument("--steps", default="100,200,300,400")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from lora_playground.checkpoint import load_optimizer_payload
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
    mom = {b: torch.zeros(r, d, device=dev, dtype=P.DT) for b in (0.9, 0.99)}
    hist = {}                      # step -> log-able energies of the β1 = 0.9 momentum, for the persistence lags
    need = {t - L for t in steps for L in LAGS} | set(steps)
    out = dict(side=a.side, d=d, damping=DAMP, steps=[])
    en = lambda M: M.square().sum(0)
    dg = lambda e, dm=DAMP: e / e.amax() + dm
    for t in range(1, steps[-1] + 1):
        G = rows[t - 1].to(P.DT)
        for b, M in mom.items():
            M.mul_(b).add_(G, alpha=1.0 - b)
        if t % stride == 0:
            Z = rows[t - 1].float() / math.sqrt(r)
            Td.mul_(cb ** stride).addmm_(Z.T, Z, alpha=1.0 - cb ** stride)
        if t in need:
            hist[t] = en(mom[0.9]).clone()
        if t not in steps:
            continue
        raw = raws[t - 1].to(P.DT)
        Dp = raw / raw.max() + delta
        T = {p: P.load_truth(a.truth, t, int(layer), mod, side, dev, p) for p in ("full", "msq", "var")}
        meta = T["full"][2]
        tau = torch.tensor(meta["tau_full"], dtype=P.DT, device=dev)
        T = {p: {x: v[0][x] for x in ("p1", "p2")} for p, v in T.items()}
        dT, dM, dV = (0.5 * (T[p]["p1"] + T[p]["p2"]).diagonal().clone() for p in ("full", "msq", "var"))
        ps = load_optimizer_payload(os.path.join(a.ckpts, f"ckpt_step{t}"))["pair_state"][meta["pair"]]
        mck = (ps["m_A"].float() if side == "A" else ps["m_B"].float().T).to(dev, P.DT)
        e = {"mom_ckpt": en(mck), "mom0.9": en(mom[0.9]), "mom0.99": en(mom[0.99]), "mom0": en(G)}
        cand = {"polon": Dp, "popT": dg(dT, delta), "popM": dg(dM.clamp_min(0), delta), "popV": dg(dV.clamp_min(0), delta)}
        for nm, x in e.items():
            cand[nm] = dg(x)
            cand[nm + "_sqrt"] = dg(x).sqrt()
        rec = dict(step=t, J={}, corr={}, persist={}, rank={},
                   mom_ckpt_vs_rows=pcorr(e["mom_ckpt"], e["mom0.9"]))
        tgs = {}
        for nm, D in cand.items():
            isq = D.rsqrt()
            rec["J"][nm] = {}
            for p in ("full", "var", "msq"):
                tg = P.Targets({x: P.whiten(T[p][x], tau, delta, isq) for x in ("p1", "p2")})
                rec["J"][nm][p] = P.scores(dict(tg.tr), dict(tg.cc), d)["Jx"]
                if p == "full" and nm in ("polon", "mom_ckpt", "mom_ckpt_sqrt"):
                    tgs[nm] = tg
                del tg
        for nm, x in (("mom_ckpt", e["mom_ckpt"]), ("mom0", e["mom0"]), ("mom0.99", e["mom0.99"]), ("polon", raw)):
            rec["corr"][nm] = {tn: dict(spearman=spearman(x, y), slope=slope(y.clamp_min(1e-30 * y.max()), x))
                               for tn, y in (("T", dT), ("M", dM.clamp_min(0)), ("V", dV.clamp_min(0)))}
        for L in LAGS:
            rec["persist"][f"mom_lag{L}"] = pcorr(hist[t], hist[t - L])
            rec["persist"][f"polon_lag{L}"] = pcorr(raw, raws[t - L - 1].to(P.DT))
        # rank part: exact top-k of the running average in each diagonal's coordinates
        tdg = Td.diagonal()
        tau_e = tdg.amax()
        for nm, tg in tgs.items():
            isq = cand[nm].rsqrt()
            Cs = P.whiten(Td.to(P.DT), tau_e.to(P.DT), delta, isq)
            lam, V = eig_desc(Cs.float())
            bs = P.Basis(V[:, :k].to(P.DT), tg)
            lk = lam[:k].to(P.DT).clamp_min(1e-8)
            z = P.sample_level(lam, k)
            rec["rank"][nm] = dict(l1=P.scores(*bs.lq(1.0, lk.reciprocal()), d)["Jx"],
                                   ls=P.scores(*bs.lq(1.0 / z, lk.reciprocal()), d)["Jx"], z=z)
            del bs, V, Cs
        out["steps"].append(rec)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        J = rec["J"]
        print(f"## {a.side} d={d} step {t}  Jx full/var/msq (momentum from checkpoint vs rows: log-corr "
              f"{rec['mom_ckpt_vs_rows']:.3f})")
        for nm in ("polon", "mom_ckpt", "mom_ckpt_sqrt", "mom0.9", "mom0.99", "mom0.99_sqrt", "mom0", "mom0_sqrt",
                   "popT", "popM", "popV"):
            print(f"  {nm:14s} {J[nm]['full']:.3f} / {J[nm]['var']:.3f} / {J[nm]['msq']:.3f}", flush=True)
        for nm, c in rec["corr"].items():
            print(f"  corr {nm:9s} " + " ".join(f"{tn}: ρ {v['spearman']:.2f} slope {v['slope']:.2f}" for tn, v in c.items()))
        print("  persist " + " ".join(f"{k_} {v:.3f}" for k_, v in rec["persist"].items()))
        print("  rank256 (level 1 / own level) " + " | ".join(f"{nm} {v['l1']:.3f} / {v['ls']:.3f}"
                                                               for nm, v in rec["rank"].items()), flush=True)
        del T, tgs
        torch.cuda.empty_cache()
    print("DIMUON_DIAG_OK", a.side, flush=True)


if __name__ == "__main__":
    main()

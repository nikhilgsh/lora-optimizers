"""A step along log h without fitting the objective: move D until the leftover's per-coordinate second moment q is
proportional to its diagonal h.

Setting of scripts/diag/diag_directions.py (directions = exact top-k of the dense 0-2 average at D = D0 exp(θ p1),
p1 = centred log h at D0; level by the cone fit on the pair {0,1}|{2,3}; score J× on streams 4, 5).
For an invariant basis the partial derivative of L with respect to log D_j is 2 w (h_j - w q_j) (h = diag H,
q = diag H², H = P⊥ C P⊥), so the descent direction of log D_j is ∝ w q_j - h_j, i.e. along log(w q_j / h_j). If
q_j = c h_j^γ this is (γ - 1) log h_j + const: the direction is log h and its sign is sign(γ - 1). γ depends on D; the
component of the partial derivative along log h vanishes where the slope of log q on log h is 1. Rule: θ_γ = the root
of γ(θ) = 1 (searched from θ = 0 in the direction sign(γ(0) - 1)); the one-shot version is θ = γ(0) - 1.
γ estimators at each θ:
  exact      per-coordinate least squares of log q on log h, q = diag(sym H_a H_b), h = diag(H_a + H_b) / 2 (fit pair)
  binned     the same from 20 quantile bins of h (log of bin means): the form that survives noise
  est        deployable: the last 48 fit-stream updates; the first 24 give ĥᴬ (the binning variable only: noise in the
             regressor does not attenuate the slope), the last 24 give ĥᴮ and q̂ᴮ from consecutive pairs (different
             updates: unbiased for q); log of bin means of q̂ᴮ on log of bin means of ĥᴮ
Per step: γ(0) and its R², the roots, and the score at D0, at θ = γ(0) - 1, at each root, at the fit-pair argmin and at
the scoring-pair argmin (oracle).

    python scripts/diag/gamma_rule.py --side 3.up_proj.B --out results/gamma_rule/3.up_proj.B.json
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from consistent_alt import Dense, jfr  # noqa: E402
from diag_directions import win  # noqa: E402
from family_cross_optimum import NS, ROWS  # noqa: E402
from joint_family_ceiling import eig_desc  # noqa: E402
from lora_playground import metric_conditions as mc  # noqa: E402

PFIT = 3
GRID = [x / 4.0 for x in range(-12, 13)]
NB = 20


def slope(x, y):
    x, y = x.double() - x.double().mean(), y.double() - y.double().mean()
    s = (x @ y) / (x @ x).clamp_min(1e-30)
    return s.item(), (1.0 - (y - s * x).square().sum() / y.square().sum().clamp_min(1e-30)).item()


def binned(key, hv, qv):
    """Slope of log(bin mean q) on log(bin mean h) over NB quantile bins of `key`; bins with a non-positive mean dropped."""
    idx = key.argsort()
    hb = torch.stack([c.double().mean() for c in hv[idx].chunk(NB)])
    qb = torch.stack([c.double().mean() for c in qv[idx].chunk(NB)])
    ok = (hb > 0) & (qb > 0)
    if int(ok.sum()) < 5:
        return float("nan"), float("nan"), int(ok.sum())
    s, r2 = slope(hb[ok].log(), qb[ok].log())
    return s, r2, int(ok.sum())


def root(th, g):
    """The root of g(θ) - 1 nearest to 0 in the direction sign(g(0) - 1) (linear interpolation); None if there is none."""
    i0 = th.index(0.0)
    if not math.isfinite(g[i0]):
        return None
    sgn = 1 if g[i0] > 1 else -1
    i = i0
    while 0 <= i + sgn < len(th):
        a_, b_ = g[i] - 1.0, g[i + sgn] - 1.0
        if not math.isfinite(b_):
            return None
        if a_ == 0:
            return th[i]
        if a_ * b_ < 0:
            return th[i] + (th[i + sgn] - th[i]) * a_ / (a_ - b_)
        i += sgn
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="128,200,250")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows = f["rows"].to(dev)
    n, r, d = rows.shape
    cb = f["curvature_beta"]
    k = max(min(f["rank"], d - f["oversample"]), 1)
    b6 = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    edt = torch.float64 if d <= 2048 else torch.float32
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    one_k = torch.ones(k, dtype=torch.float64, device=dev)
    out = dict(side=a.side, d=d, k=k, grid=GRID, rows=[])

    def leftover(C, U):
        H = C - U @ (U.T @ C)
        return H - (H @ U) @ U.T

    for t in range(1, steps[-1] + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        T[t % NS].mul_(b6).addmm_(Z.T, Z, alpha=1.0 - b6)
        if t not in steps:
            continue
        ts = time.time()
        R = sum(T[:PFIT]) / PFIT
        tau = R.diagonal().amax()
        D0 = R.diagonal() / tau + 1e-8
        s0 = D0.rsqrt()

        def wh(Tx):
            C = (Tx / tau) * s0.unsqueeze(1) * s0.unsqueeze(0)
            C = 0.5 * (C + C.T)
            C.diagonal().add_(1e-8 * s0 * s0)
            return C

        Cp, Ca, Cb, C4, C5 = wh(R), wh((T[0] + T[1]) / 2), wh((T[2] + T[3]) / 2), wh(T[4]), wh(T[5])
        lam, V = eig_desc(Cp, edt)
        U0 = V[:, :k].float().contiguous()
        del V
        H0 = leftover(Cp, U0)
        h0 = H0.diagonal().clone()
        del H0
        p1 = win(h0.clamp_min(1e-6 * h0.mean()).log())
        us = [u for u in range(1, t + 1) if u % NS < PFIT][-48:]
        Z0 = torch.stack([rows[u - 1].float() / math.sqrt(r) for u in us]) * (tau * D0).rsqrt()
        om = torch.tensor([cb ** (t - u) for u in us], device=dev)
        half = len(us) // 2
        Uw = U0
        cur = dict(g_exact=[], g_exact_r2=[], g_binned=[], g_est=[], g_est_bins=[], fit=[], score=[])
        for th in GRID:
            se = (0.5 * (-th * p1)).exp()
            sc = se.unsqueeze(1) * se.unsqueeze(0)
            Cm = Cp * sc
            if k + 64 >= d:
                lm, Vm = eig_desc(Cm, edt)
                U, lk = Vm[:, :k].float().contiguous(), lm[:k].float()
            else:
                Om = torch.linalg.qr(torch.cat([Uw, torch.randn(d, 64, generator=gen, device=dev)], 1)).Q
                for _ in range(2):
                    Om = torch.linalg.qr(Cm @ Om).Q
                ev, W = torch.linalg.eigh((Om.T @ (Cm @ Om)).double())
                U, lk = (Om @ W[:, -k:].flip(1).float()).contiguous(), ev[-k:].flip(0).float()
            Uw = U
            fitp = Dense(Ca * sc, Cb * sc)
            fr = fitp.frame(U)
            w0, w = mc.solve_atoms(fr, [(1.0, -one_k), (0.0, 1.0 / lk.double())])
            if not bool(w0 > 0):
                w0, w = torch.tensor(1.0), 1.0 / lk.double() - 1.0
            w = w.clamp_min(-(1.0 - 1e-4) * float(w0))
            cur["fit"].append(jfr(fr, float(w0), w)[0])
            cur["score"].append(jfr(Dense(C4 * sc, C5 * sc).frame(U), float(w0), w)[0])
            Ha, Hb = leftover(fitp.Ca, U), leftover(fitp.Cb, U)
            qv, hv = (Ha * Hb).sum(1), 0.5 * (Ha.diagonal() + Hb.diagonal())
            del Ha, Hb
            ok = (qv > 0) & (hv > 0)
            ge, r2 = slope(hv[ok].log(), qv[ok].log())
            cur["g_exact"].append(ge)
            cur["g_exact_r2"].append(r2)
            cur["g_binned"].append(binned(hv, hv, qv)[0])
            # deployable estimate from the last 48 updates
            Zs = Z0 * se
            Zp = Zs - (Zs @ U) @ U.T                                              # rows with the basis projected out
            hA = sum(float(om[i]) * Zp[i].square().sum(0) for i in range(half)) / float(om[:half].sum())
            hB = sum(float(om[i]) * Zp[i].square().sum(0) for i in range(half, len(us))) / float(om[half:].sum())
            qB, pw = torch.zeros(d, device=dev), 0.0
            for i in range(half, len(us) - 1):
                G = Zp[i] @ Zp[i + 1].T
                wgt = float(om[i] * om[i + 1])
                qB += wgt * ((Zp[i].T @ G) * Zp[i + 1].T).sum(1)
                pw += wgt
            gb, _, nb = binned(hA, hB, qB / pw)
            cur["g_est"].append(gb)
            cur["g_est_bins"].append(nb)
            del Zs, Zp
        i0 = GRID.index(0.0)

        def at(th):
            if th is None:
                return None
            j = min(range(len(GRID)), key=lambda i: abs(GRID[i] - th))
            return dict(theta=th, grid=GRID[j], fit=cur["fit"][j], score=cur["score"][j])

        ifit = min(range(len(GRID)), key=lambda i: cur["fit"][i])
        iora = min(range(len(GRID)), key=lambda i: cur["score"][i])
        row = dict(step=t, curves=cur, gamma0=dict(exact=cur["g_exact"][i0], r2=cur["g_exact_r2"][i0], binned=cur["g_binned"][i0], est=cur["g_est"][i0]),
                   D0=at(0.0), one_shot_exact=at(max(-3.0, min(3.0, cur["g_exact"][i0] - 1.0))),
                   one_shot_est=at(max(-3.0, min(3.0, cur["g_est"][i0] - 1.0))) if math.isfinite(cur["g_est"][i0]) else None,
                   root_exact=at(root(GRID, cur["g_exact"])), root_binned=at(root(GRID, cur["g_binned"])), root_est=at(root(GRID, cur["g_est"])),
                   fitted=at(GRID[ifit]), oracle=at(GRID[iora]), s=time.time() - ts)
        out["rows"].append(row)
        fm = lambda x: "none" if x is None else f"θ {x['theta']:+.2f} -> {x['score']:.4f}"
        print(f"## {a.side} step {t}: γ(0) exact {row['gamma0']['exact']:.2f} (R² {row['gamma0']['r2']:.2f}) binned {row['gamma0']['binned']:.2f} est {row['gamma0']['est']:.2f} | "
              f"D0 {row['D0']['score']:.4f} | one-shot γ-1: exact {fm(row['one_shot_exact'])}, est {fm(row['one_shot_est'])} | root γ=1: exact {fm(row['root_exact'])}, "
              f"binned {fm(row['root_binned'])}, est {fm(row['root_est'])} | fitted {fm(row['fitted'])} | oracle {fm(row['oracle'])} [{row['s']:.0f}s]", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        del Cp, Ca, Cb, C4, C5, Z0
    out["total_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"GAMMA_RULE_OK {a.side} rows {len(out['rows'])} of {len(steps)} total {out['total_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

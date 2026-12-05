"""The derived block algorithm of lora_playground/metric_conditions.py on captured early-training rows, in the
6-stream cross yardstick of scripts/diag/dmm_pool.py.

Yardstick (as dmm_pool.py, p = 3): streams s = t mod 6, dense EMAs at decay β^6; polon's sketch runs on streams 0-2
(half of the steps); streams 4, 5 are never fitted on and score every metric with
J× = 1 - tr(X C̄) / sqrt(d tr(X C4 X C5)) in the coordinates D_p = diag(T̄ / τ + δ I), T̄ the mean EMA of streams 0-2.
Everything below is fitted from the rows of streams 0-2 only, whitened by D_p: Z̃_u = Z_u (τ D_p)^-1/2, target
A = s0 C* + δ / D_p (s0 = the total weight of the running average), weights ω_u = the average's own.
Window: at a refresh step ("fresh": the basis was just written from the same rows) the whole history; between
refreshes ("fwd") only the updates after the basis was written, which it does not depend on.
Blocks, on polon's basis U (its K = the spectrum the nested families are built on):
  level / shrink / weights   the nested families' normal equations (`solve_atoms`, `solve_weights`)
  selected                   the family with the lowest forward estimate Ĵ: each family is fitted on the even updates
                             of the window and Ĵ is formed on the odd ones (the smaller family unless a larger one is
                             strictly lower), then refitted on the whole window
  + diag n                   n steps D_j <- D_j (b_j / a_j)^α, a and b from the whole history (--diag_window), the
                             selected family refitted on its own window after each
  (basis block = polon's own refresh)
Residuals, scale-free (Ẽ = A / f - A Y A / q in place of E, see `residuals`), each relative to the size of its
linear term: level tr Ẽ; weights ‖diag UᵀẼU‖; diagonal ‖a / f - b / q‖; basis ‖(I - UUᵀ) Ẽ U W‖ -- estimated from the window ("est") and exact from the held-out pair, A -> C̄,
A Y A -> sym(C4 Y C5) ("ref"), for polon's Y and after each block.

    python scripts/diag/dmm_conditions.py --side 3.q_proj.A --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_cross import Cross  # noqa: E402
from dmm_debiased import jx_low  # noqa: E402
from dmm_heldout import metric, whiten  # noqa: E402
from dmm_leftover import eig_desc  # noqa: E402
from dmm_replay import Sim, due, parse  # noqa: E402
from lora_playground import metric_conditions as mc  # noqa: E402
from lora_playground.warm_sketch import probe_columns  # noqa: E402

ROWS = "/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16_400"
POOL = "/mnt/home/nghosh/lora/.claude/worktrees/agent-add123e3b0fd614ec/results/dmm_replay"
NS, PFIT = 6, 3
FAMS = ("level", "shrink", "weights")


def fit_family(fr, K, name):
    """(w0, w) of Y = w0 I + U diag(w) Uᵀ for one nested family; None when the level is not positive."""
    if name == "weights":
        w0, w = mc.solve_weights(fr)
    else:
        w0, w = mc.solve_atoms(fr, mc.nested_families(K.to(fr["H"].dtype))[name])
    return (w0, w) if bool(w0 > 0) else None


def to_k(w0, w):
    """K of Q̂ ∝ I + U (K - 1) Uᵀ; directions whose weight w0 + w_i is not positive are clamped (count returned)."""
    x = w0 + w
    bad = int((x <= 1e-6 * w0).sum())
    return (w0 / x.clamp_min(1e-6 * w0)).float(), bad


def residuals(t, Ah, U, w):
    """Scale-free residuals: Ẽ = A / f - A Y A / q (f = tr(Y A), q = tr(Y A Y A)); Ẽ = E / f at the least-squares
    scale f = q, and Ẽ does not depend on the scale of A or of Y (the references here differ in scale)."""
    f, q = t["f"], t["q"]
    trA = Ah.diagonal().sum()
    AU = Ah @ U
    sdiag = (U * AU).sum(0)
    PAUW = (AU - U @ (U.T @ AU)) * w
    lev = trA / f - (trA - t["level"]) / q
    wts = sdiag / f - (sdiag - t["weights"].diagonal()) / q
    dg = t["a"] / f - t["b"] / q
    bas = PAUW / f - (PAUW - t["basis"]) / q
    return dict(level=(lev / (trA / f)).item(), weights=(wts.norm() / (sdiag.norm() / f)).item(),
                diag=(dg.norm() / (t["a"].norm() / f)).item(),
                basis=(bas.norm() / ((AU * w).norm().clamp_min(1e-30) / f)).item())


def est_terms(ws, w0, U, w):
    t = ws.terms(w0, U, w)
    return residuals(t, ws.a_hat(), U, w), t


def ref_terms(C4, C5, w0, U, w):
    Y = mc.y_dense(w0, U, w)
    Cb = 0.5 * (C4 + C5)
    t = mc._pieces(Cb, mc.sym(C4 @ Y @ C5), Y, w0, U, torch.diag(w))
    return residuals(t, Cb, U, w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="128,200,250")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--diag_window", default="hist", choices=("hist", "same"),
                    help="rows the diagonal block reads: the whole history (default) or the families' window")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    Sim(parse("rule=none"), d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 1), dev, U0, G0)   # dmm_pool's
    sim = Sim(parse("rule=none"), d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 2), dev, U0, G0)  # p = 3
    last_obs, seen, fit_step = 0, False, None
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    pool = {}
    pj = os.path.join(POOL, f"pool_{a.side}.json")
    if os.path.exists(pj):
        pool = {x["step"]: x for x in json.load(open(pj))["rows"]}
    out = dict(side=a.side, d=d, k=k, r=r, alpha=a.alpha, rows=[])
    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s < PFIT:
            sim.observe(Z, cb ** (t - last_obs))
            last_obs = t
            seen = seen or bool(Z.abs().max() > 0)
        if due(t, every, warm) and seen:
            sim.refresh(raws[t - 1], t, T[0], 1.0, False)
            fit_step = t
        if t not in steps:
            continue
        Tb = sum(T[:PFIT]) / PFIT
        tau = Tb.diagonal().amax()
        Mp = metric(Tb, delta)
        Dp = Mp.diagonal().clone()
        C4, C5 = whiten(metric(T[4], delta), Dp), whiten(metric(T[5], delta), Dp)
        U, K = sim.U, sim.K
        row = dict(step=t, fit_step=fit_step, fresh=fit_step == t, J={}, res={}, info={})
        row["J"]["polon"] = Cross(C4, C5, U).J(1.0 / K, 1.0)[0]
        assert abs(row["J"]["polon"] - jx_low(C4, C5, U, K)) < 2e-4
        lam, V = eig_desc(whiten(Mp, Dp))
        row["J"]["top256"] = Cross(C4, C5, V[:, :k].contiguous()).J(1.0 / lam[:k], 1.0)[0]
        del V, Mp
        if t in pool:
            row["J"]["floor"], row["pool_polon3"] = pool[t]["floor_14"], pool[t].get("polon3")
        # the window: fit-stream updates (all of them at a fresh basis, else those after the basis was written)
        lo = 0 if row["fresh"] else fit_step
        us = [u for u in range(lo + 1, t + 1) if u % NS < PFIT]
        age = {st: 0 for st in range(PFIT)}
        wts = {}
        for u in range(t, 0, -1):
            if u % NS < PFIT:
                wts[u] = (1.0 - b) * b ** age[u % NS] / PFIT
                age[u % NS] += 1
        s0 = sum(wts.values())
        wz = (tau * Dp).rsqrt()
        Zw = torch.stack([rows[u - 1].float() / math.sqrt(r) for u in us]) * wz
        om = torch.tensor([wts[u] for u in us], device=dev)
        e = delta / Dp
        ws = mc.WindowStats(Zw, om, s0, e)
        row["info"].update(window="hist" if row["fresh"] else "fwd", n_upd=len(us), s0=s0)
        w_pol = (1.0 / K - 1.0)
        one = torch.tensor(1.0, device=dev)
        r_est, _ = est_terms(ws, one, U, w_pol)
        row["res"]["polon"] = dict(est=r_est, ref=ref_terms(C4, C5, one, U, w_pol))
        # nested families on the whole window, and the forward-estimate selection (even -> fit, odd -> Ĵ)
        fr = ws.frame(U)
        fr = {key: v.double() for key, v in fr.items()}
        ev, od = list(range(0, len(us), 2)), list(range(1, len(us), 2))
        ws_a = mc.WindowStats(Zw[ev], om[ev], s0, e)
        ws_b = mc.WindowStats(Zw[od], om[od], s0, e)
        fr_a = {key: v.double() for key, v in ws_a.frame(U).items()}
        jhat = {"polon": ws_b.terms(one, U, w_pol)["J"].item()}
        fits = {}
        for name in FAMS:
            sol = fit_family(fr, K, name)
            if sol is None:
                row["J"][name] = None
                continue
            Kf, bad = to_k(*sol)
            fits[name] = (sol[0].float(), sol[0].float() * (1.0 / Kf - 1.0), Kf)     # the clamped (positive) Y
            row["J"][name] = jx_low(C4, C5, U, Kf)
            row["info"][name + "_clamped"] = bad
            re_, _ = est_terms(ws, fits[name][0], U, fits[name][1])
            row["res"][name] = dict(est=re_, ref=ref_terms(C4, C5, fits[name][0], U, fits[name][1]))
            sa = fit_family(fr_a, K, name)
            if sa is not None:
                jhat[name] = ws_b.terms(sa[0].float(), U, sa[1].float())["J"].item()
        row["info"]["Jhat"] = jhat
        sel = "polon"
        for name in FAMS:                     # nested order: a larger family only if strictly lower
            if name in jhat and name in fits and jhat[name] < jhat[sel]:
                sel = name
        row["info"]["selected"] = sel
        row["J"]["selected"] = row["J"][sel]
        # diagonal block on the selected family (polon's Y when nothing was selected)
        w0c, wc = (one, w_pol) if sel == "polon" else fits[sel][:2]
        Kc = K if sel == "polon" else fits[sel][2]
        mult = torch.ones(d, device=dev)
        Zc, ec, wsc = Zw, e, ws
        hist = a.diag_window == "hist" and not row["fresh"]
        if hist:                              # the diagonal's own rows: every fit-stream update so far
            uh = [u for u in range(1, t + 1) if u % NS < PFIT]
            Zh = torch.stack([rows[u - 1].float() / math.sqrt(r) for u in uh]) * wz
            omh = torch.tensor([wts[u] for u in uh], device=dev)
            wsh = mc.WindowStats(Zh, omh, s0, e)
        for it in range(1, 5):
            re_, tt = est_terms(wsh if hist else wsc, w0c, U, wc)
            if it == 1:
                row["res"]["diag0"] = dict(est=re_, ref=ref_terms(C4, C5, w0c, U, wc))
            stepm = mc.diag_step(tt["a"], tt["b"], a.alpha)
            mult = mult * stepm
            Zc, ec = Zc * stepm.rsqrt(), ec / stepm
            wsc = mc.WindowStats(Zc, om, s0, ec)
            if hist:
                Zh = Zh * stepm.rsqrt()
                wsh = mc.WindowStats(Zh, omh, s0, ec)
            if sel != "polon":
                sol = fit_family({key: v.double() for key, v in wsc.frame(U).items()}, K, sel)
                if sol is not None:
                    Kc, _ = to_k(sol[0], sol[1])
                    w0c = sol[0].float()
                    wc = w0c * (1.0 / Kc - 1.0)
            if it in (1, 2, 4):
                row["J"][f"diag{it}"] = jx_low(C4, C5, U, Kc, mult)
                sm = mult.rsqrt()
                C4m, C5m = C4 * sm.unsqueeze(1) * sm.unsqueeze(0), C5 * sm.unsqueeze(1) * sm.unsqueeze(0)
                re_, _ = est_terms(wsh if hist else wsc, w0c, U, wc)
                row["res"][f"diag{it}"] = dict(est=re_, ref=ref_terms(C4m, C5m, w0c, U, wc))
                row["info"][f"diag{it}_logstd"] = mult.log().std().item()
                del C4m, C5m
        out["rows"].append(row)
        print(f"step {t} done at {time.time() - t0:.0f}s", flush=True)
        del C4, C5, Zw, Zc, ws, wsc, ws_a, ws_b
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    report(out)
    print(f"DMM_CONDITIONS_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


def report(out):
    F = lambda v: "    -" if v is None else f"{v:5.3f}"
    cols = ("polon", "level", "shrink", "weights", "selected", "diag1", "diag2", "diag4", "top256", "floor")
    print(f"## {out['side']} d={out['d']} k={out['k']}  J× on streams 4, 5 (α = {out['alpha']})")
    print("step window n_upd | " + " ".join(f"{c:>8s}" for c in cols) + " | selected (Ĵ: polon level shrink weights)")
    for x in out["rows"]:
        jh = x["info"]["Jhat"]
        print(f" {x['step']:4d} {x['info']['window']:5s} {x['info']['n_upd']:4d} | " + " ".join(f"{F(x['J'].get(c)):>8s}" for c in cols)
              + f" | {x['info']['selected']} (" + " ".join(F(jh.get(c)) for c in ("polon",) + FAMS) + ")")
    print("residuals est / ref: level | weights | diagonal | basis")
    for x in out["rows"]:
        for name, rr in x["res"].items():
            print(f" {x['step']:4d} {name:8s} | " + " | ".join(f"{rr['est'][c]:+.3f} / {rr['ref'][c]:+.3f}" for c in ("level", "weights", "diag", "basis")))


if __name__ == "__main__":
    main()

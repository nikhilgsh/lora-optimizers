"""Which direction should the d-side diagonal move along? The exact total derivative with the refit of the rank part
inside, its decomposition, and fitted steps along candidate directions.

Setting (as results/family_floor/p3): the directions of the rank part are the exact top-k eigenvectors of the dense
0-2 running average R (the data the algorithm has) in the member's coordinates D = D0 exp(Σ θ_i p_i), D0 = diag R / τ +
1e-8; weights K = the eigenvalues; level by the two-coefficient cone fit {P⊥, U Λ^-1 Uᵀ} (metric_conditions.solve_atoms)
on the pair of pooled streams {0,1}|{2,3} ("exact statistics"; streams 4, 5 only score). With a = -log(D / D0),
Ĉ_x = E^1/2 C_x E^1/2 and Y = w P⊥ + κ U Λ^-1 Uᵀ = f(Ĉ_p) (a spectral function of the whitened average):
    L(a) = d - 2 tr(Y Ĉ̄) + tr(Y Ĉ_a Y Ĉ_b),   E = Ĉ̄ - sym(Ĉ_a Y Ĉ_b)   ((w, κ) minimize L: no term through them)
    ∂L/∂a_m = 2 (b_m - a_m)                          [partial, U K fixed: a = diag(Y Ĉ̄), b = diag(sym Y Ĉ_a Y Ĉ_b)]
              - Σ_ij Ẽ_ij F_ij (λ_i + λ_j) V_mi V_mj   [refit: Ẽ = Vᵀ E V, F the divided differences of f (Daleckii-Krein):
                                                      -κ / (λ_i λ_j) inside the top k, (κ / λ_i - w) / (λ_i - λ_j) across, 0 below]
The descent direction of log D is v = ∂L/∂a (log D = log D0 - a). If the pair equals the matrix the basis is cut from
(in-sample, or the population), E commutes with Ĉ_p and the refit term is 0 on the top block and is carried only by
the cross block: the refit term measures how the SAMPLE eigenvectors react to D. For an invariant basis the partial
term is a = w h + κ l, b = w² q + κ² l (h = diag H, q = diag H², H = P⊥ C P⊥, l the basis loading): v ∝ w q_j - h_j.
Only q_j is a per-coordinate quadratic statistic; h, l and the raw diagonal are linear.

Per step: (1) v_part, v_refit, v_tot at D0 on the fit pair and on the scoring pair; finite-difference check along
log h; regressions on p1 = log h, p2 = log(1 - l), p3 = log D0; γ = the slope of log q on log h (q = h^γ would make
log h the fixed-point direction with sign(θ) = sign(γ - 1): h = w q at D ∝ ... see the report).
(2) fitted steps along direction sets (the refit inside the objective; the fit pair chooses θ, streams 4, 5 score):
  h | h+l | h+l+raw | vq (log(b/a) at D0, exact) | vq_est (the same from EMA-weighted consecutive pairs of streams 0-2
  updates) | h+vq | h+vq_est | vtot | pred (the projection of vq on span(p1, p2, p3)) | pred_est (of vq_est)
  and forward fits ("fwd": θ fitted on the rows of the interval since the previous refresh, basis and directions from
  the average as it stood at that refresh, first half of the pairs fits the level and the second half is the objective;
  the fitted θ is then applied to the current average's directions) for h, h+l, pred_est.

    python scripts/diag/diag_directions.py --side 3.down_proj.A --out results/diag_directions/3.down_proj.A.json
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from consistent_alt import Dense, Rows, jfr  # noqa: E402
from family_cross_optimum import NS, ROWS  # noqa: E402
from joint_family_ceiling import eig_desc  # noqa: E402
from lora_playground import metric_conditions as mc  # noqa: E402

PFIT = 3
GRID = [x / 4.0 for x in range(-12, 13)]
SETS = {"h": ["p1"], "h+l": ["p1", "p2"], "h+l+raw": ["p1", "p2", "p3"], "vq": ["vq"], "vq_est": ["vq_est"], "h+vq": ["p1", "vq"],
        "h+vq_est": ["p1", "vq_est"], "vtot": ["vtot"], "pred": ["pred"], "pred_est": ["pred_est"]}
FWD = ("h", "h+l", "pred_est")


def cen(v):
    return v - v.mean()


def win(v):
    """Centred and clamped to its [0.1%, 99.9%] quantiles: dead coordinates (h ~ 0) otherwise give a direction whose
    exponential overflows at |θ| ~ 1."""
    lo, hi = torch.quantile(v.double(), torch.tensor([0.001, 0.999], dtype=torch.float64, device=v.device)).tolist()
    return cen(v.clamp(lo, hi))


def unit(v, ref):
    v = win(v)
    return v * (ref.std() / v.std().clamp_min(1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="128,200,250")
    ap.add_argument("--prev", default="64,128,200", help="the refresh before each step (forward fits)")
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
    prev = dict(zip(steps, sorted(int(x) for x in a.prev.split(","))))
    edt = torch.float64 if d <= 2048 else torch.float32
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    one_k = torch.ones(k, dtype=torch.float64, device=dev)
    out = dict(side=a.side, d=d, k=k, rows=[])
    saved = {}

    def cone(fr, lam):
        w0, w = mc.solve_atoms(fr, [(1.0, -one_k), (0.0, 1.0 / lam.double())])
        if not bool(w0 > 0):
            return 1.0, (1.0 / lam.double() - 1.0)
        return float(w0), w.clamp_min(-(1.0 - 1e-4) * float(w0))

    def topk(Cm, Uw=None):
        """(U, λ_k): exact (Uw None) or 3 warm subspace-iteration passes with 64 extra columns + Rayleigh-Ritz."""
        if Uw is None or k + 64 >= d:
            lam, V = eig_desc(Cm, edt)
            return V[:, :k].float().contiguous(), lam[:k].float()
        Om = torch.linalg.qr(torch.cat([Uw, torch.randn(d, 64, generator=gen, device=dev)], 1)).Q
        for _ in range(2):
            Om = torch.linalg.qr(Cm @ Om).Q
        ev, W = torch.linalg.eigh((Om.T @ (Cm @ Om)).double())
        return (Om @ W[:, -k:].flip(1).float()).contiguous(), ev[-k:].flip(0).float()

    def build(t):
        """State at step t: the matrices in D0's coordinates, the exact top-k at D0 and every direction vector."""
        R = sum(T[:PFIT]) / PFIT
        tau = R.diagonal().amax()
        D0 = R.diagonal() / tau + 1e-8
        s0 = D0.rsqrt()

        def wh(Tx):
            C = (Tx / tau) * s0.unsqueeze(1) * s0.unsqueeze(0)
            C = 0.5 * (C + C.T)
            C.diagonal().add_(1e-8 * s0 * s0)
            return C

        st = dict(t=t, tau=tau, D0=D0, Cp=wh(R), Ca=wh((T[0] + T[1]) / 2), Cb=wh((T[2] + T[3]) / 2), C4=wh(T[4]), C5=wh(T[5]))
        lam, V = eig_desc(st["Cp"], edt)
        lam, V = lam.float(), V.float()
        U, lk = V[:, :k].contiguous(), lam[:k]
        st.update(U=U, lam=lk)
        X = st["Cp"] @ U
        h = (st["Cp"].diagonal() - 2.0 * (U * X).sum(1) + ((U @ (U.T @ X)) * U).sum(1)).clamp_min(1e-12)
        lev = U.square().sum(1)
        p1 = win(h.clamp_min(1e-6 * h.mean()).log())
        P = dict(p1=p1, p2=win((1.0 - lev).clamp_min(1e-6).log()), p3=win(D0.log()))
        fitp = Dense(st["Ca"], st["Cb"])
        w0, w = cone(fitp.frame(U), lk)
        wf = w.float()
        av, bv = fitp.ab(U, w0, wf)
        okq = (av > 0) & (bv > 0)
        vq = torch.where(okq, (bv.clamp_min(1e-30) / av.clamp_min(1e-30)).log(), torch.zeros_like(av))
        # the same multiplier from EMA-weighted consecutive pairs of the fit-stream updates (cross-step estimate)
        us = [u for u in range(1, t + 1) if u % NS < PFIT][-200:]
        Zw = torch.stack([rows[u - 1].float() / math.sqrt(r) for u in us]) * (tau * D0).rsqrt()
        om = torch.tensor([cb ** (t - u) for u in us], device=dev)
        ae, be = Rows(Zw, om, [(i, i + 1) for i in range(len(us) - 1)]).ab(U, w0, wf)
        del Zw
        oke = (ae > 0) & (be > 0)
        vqe = torch.where(oke, (be.clamp_min(1e-30) / ae.clamp_min(1e-30)).log(), torch.zeros_like(ae))
        Xr = torch.stack([P["p1"], P["p2"], P["p3"]], 1).double()

        def proj(v, ok):
            sol = torch.linalg.lstsq(Xr[ok], cen(v[ok]).double().unsqueeze(1)).solution.squeeze(1)
            fit = (Xr @ sol).float()
            r2 = 1.0 - ((cen(v[ok]).double() - Xr[ok] @ sol).square().sum() / cen(v[ok]).double().square().sum().clamp_min(1e-30)).item()
            return fit, sol.tolist(), r2

        pr, cpr, r2pr = proj(vq, okq)
        pre, cpre, r2pre = proj(vqe, oke)
        cc = lambda x, y: torch.corrcoef(torch.stack([cen(x).double(), cen(y).double()]))[0, 1].item()
        st["info"] = dict(vq_pred_coef=cpr, vq_pred_r2=r2pr, vq_est_pred_coef=cpre, vq_est_pred_r2=r2pre, corr_vq_est_vq=cc(vqe, vq),
                          corr_pred_est_pred=cc(pre, pr), vq_est_nonpositive=1.0 - oke.float().mean().item(), n_updates_est=len(us),
                          p_std=dict(p1=P["p1"].std().item(), p2=P["p2"].std().item(), p3=P["p3"].std().item()))
        # ---- total derivative at D0 (fit pair and scoring pair), Daleckii-Krein
        gdt = torch.float64 if d <= 2048 else torch.float32
        Vg, lg = V.to(gdt), lam.to(gdt)
        st["grad"] = {}
        for tag, (C1, C2) in (("fit", (st["Ca"], st["Cb"])), ("score", (st["C4"], st["C5"]))):
            pr_ = Dense(C1, C2)
            w0g, wg = cone(pr_.frame(U), lk)
            kap = float(((wg + w0g) * lk.double()).mean())
            a_, b_ = pr_.ab(U, w0g, wg.float())
            C1g, C2g, Ug = C1.to(gdt), C2.to(gdt), U.to(gdt)
            yv = wg.to(gdt)

            def cyc(A_, B_):                              # A Y B, Y = w0 I + U diag(w) Uᵀ
                return w0g * (A_ @ B_) + ((A_ @ Ug) * yv) @ (Ug.T @ B_)

            E = 0.5 * (C1g + C2g) - 0.5 * (cyc(C1g, C2g) + cyc(C2g, C1g))
            Et = Vg.T @ E @ Vg
            del E
            Fm = torch.zeros(d, d, dtype=gdt, device=dev)
            lt, lc = lg[:k], lg[k:]
            Fm[:k, :k] = -kap / (lt.unsqueeze(1) * lt.unsqueeze(0))
            gap = (lt.unsqueeze(1) - lc.unsqueeze(0)).clamp_min(1e-7 * lg[0])
            Fm[:k, k:] = (kap / lt.unsqueeze(1) - w0g) / gap
            Fm[k:, :k] = Fm[:k, k:].T
            Wm = Et * Fm * (lg.unsqueeze(1) + lg.unsqueeze(0))
            g_ref = -((Vg @ Wm) * Vg).sum(1).float()
            Wtop = Wm.clone()
            Wtop[:k, k:] = 0
            Wtop[k:, :k] = 0
            g_ref_top = -((Vg @ Wtop) * Vg).sum(1).float()
            del Et, Fm, Wm, Wtop
            g_part = 2.0 * (b_ - a_)
            g_tot = g_part + g_ref

            def reg(v):
                vc = cen(v).double()
                s1 = (P["p1"].double() @ vc) / (P["p1"].double() @ P["p1"].double())
                sol = torch.linalg.lstsq(Xr, vc.unsqueeze(1)).solution.squeeze(1)
                return dict(slope_logh=s1.item(), r2_logh=(1.0 - (vc - s1 * P["p1"].double()).square().sum() / vc.square().sum().clamp_min(1e-30)).item(),
                            coef3=sol.tolist(), r2_3=(1.0 - (vc - Xr @ sol).square().sum() / vc.square().sum().clamp_min(1e-30)).item(),
                            norm=vc.norm().item())

            st["grad"][tag] = dict(part=reg(g_part), refit=reg(g_ref), refit_top_block=reg(g_ref_top), total=reg(g_tot), w0=w0g, kappa=kap,
                                   cos_part_total=cc(g_part, g_tot), cos_refit_total=cc(g_ref, g_tot), cos_total_vq=cc(g_tot, vq))
            if tag == "fit":
                P["vtot"] = unit(g_tot, p1)
                st["g_fit_tot"] = g_tot
                # q, h of the leftover (cross form) and the power law q ~ h^γ
                Ha = C1 - U @ (U.T @ C1)
                Ha = Ha - (Ha @ U) @ U.T
                Hb = C2 - U @ (U.T @ C2)
                Hb = Hb - (Hb @ U) @ U.T
                qv = (Ha * Hb).sum(1)
                hv = 0.5 * (Ha.diagonal() + Hb.diagonal())
                okh = (qv > 0) & (hv > 0)
                lq, lh = cen(qv[okh].log()).double(), cen(hv[okh].log()).double()
                gam = (lh @ lq) / (lh @ lh)
                st["info"].update(gamma_q_vs_h=gam.item(), gamma_r2=(1.0 - (lq - gam * lh).square().sum() / lq.square().sum()).item(),
                                  q_nonpositive=1.0 - okh.float().mean().item(), w_level=w0g,
                                  corr_logwq_over_h_with_logh=cc(torch.where(okh, (qv.clamp_min(1e-30) / hv.clamp_min(1e-30)).log(), torch.zeros_like(qv)), p1))
                del Ha, Hb
        del Vg, V
        P.update(vq=unit(vq, p1), vq_est=unit(vqe, p1), pred=unit(pr, p1), pred_est=unit(pre, p1))
        st["P"] = P
        return st

    def evaluate(st, av, Uw=None):
        se = (0.5 * av).exp()
        sc = se.unsqueeze(1) * se.unsqueeze(0)
        U, lam = topk(st["Cp"] * sc, Uw)
        frf = Dense(st["Ca"] * sc, st["Cb"] * sc).frame(U)
        w0, w = cone(frf, lam)
        jf = jfr(frf, w0, w)[0]
        if not math.isfinite(jf) or jf < -1.0:               # a degenerate member: never the argmin
            return 1.0, 1.0, st["U"]
        return jf, jfr(Dense(st["C4"] * sc, st["C5"] * sc).frame(U), w0, w)[0], U

    def a_of(st, names, th):
        return -sum(float(x) * st["P"][nm] for x, nm in zip(th, names))

    def fit_exact(st, names):
        warm = {"U": st["U"]}
        cache = {}

        def obj(th):
            key = tuple(round(float(x), 4) for x in th)
            if key not in cache:
                jf, js, U = evaluate(st, a_of(st, names, th), warm["U"])
                warm["U"] = U
                cache[key] = (jf, js)
            return cache[key][0]

        best = min(GRID, key=lambda g: obj([g] + [0.0] * (len(names) - 1)))
        th = [best] + [0.0] * (len(names) - 1)
        if len(names) > 1:
            res = minimize(obj, np.array(th), method="Nelder-Mead", options=dict(maxiter=40 * len(names), xatol=0.03, fatol=1e-5,
                                                                                    initial_simplex=np.array([th] + [[th[j] + (0.5 if j == i else 0.0) for j in range(len(names))] for i in range(len(names))])))
            th = [float(x) for x in res.x]
        jf, js, _ = evaluate(st, a_of(st, names, th))                       # exact eigenvectors for the reported member
        oracle = min(cache.values(), key=lambda v: v[1])[1]
        return dict(theta=th, fit=jf, score=js, evals=len(cache), best_score_on_path=oracle)

    def fit_forward(sp, st, names):
        """θ fitted on the forward rows of (sp.t, st.t] with basis and directions of the average at sp.t; applied at st.t."""
        us = [u for u in range(sp["t"] + 1, st["t"] + 1) if u % NS < PFIT]
        Z0 = torch.stack([rows[u - 1].float() / math.sqrt(r) for u in us]) * (sp["tau"] * sp["D0"]).rsqrt()
        om = torch.tensor([cb ** (st["t"] - u) for u in us], device=dev)
        m = len(us)
        pa, pb = [(i, i + 1) for i in range(m // 2 - 1)], [(i, i + 1) for i in range(m // 2, m - 1)]
        warm = {"U": sp["U"]}
        cache = {}

        def obj(th):
            key = tuple(round(float(x), 4) for x in th)
            if key not in cache:
                av = a_of(sp, names, th)
                se = (0.5 * av).exp()
                U, lam = topk(sp["Cp"] * se.unsqueeze(1) * se.unsqueeze(0), warm["U"])
                warm["U"] = U
                Zs = Z0 * se
                w0, w = cone(Rows(Zs, om, pa).frame(U), lam)
                jv = jfr(Rows(Zs, om, pb).frame(U), w0, w)[0]
                cache[key] = jv if math.isfinite(jv) and jv > -1.0 else 1.0
            return cache[key]

        best = min(GRID, key=lambda g: obj([g] + [0.0] * (len(names) - 1)))
        th = [best] + [0.0] * (len(names) - 1)
        if len(names) > 1:
            res = minimize(obj, np.array(th), method="Nelder-Mead", options=dict(maxiter=30 * len(names), xatol=0.05, fatol=1e-5,
                                                                                    initial_simplex=np.array([th] + [[th[j] + (0.5 if j == i else 0.0) for j in range(len(names))] for i in range(len(names))])))
            th = [float(x) for x in res.x]
        jf, js, _ = evaluate(st, a_of(st, names, th))
        return dict(theta=th, Jhat=obj(th), Jhat_at_0=obj([0.0] * len(names)), score=js, n_updates=m, pairs=(len(pa), len(pb)))

    need = sorted(set(steps) | set(prev.values()))
    for t in range(1, steps[-1] + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        T[t % NS].mul_(b6).addmm_(Z.T, Z, alpha=1.0 - b6)
        if t not in need:
            continue
        ts = time.time()
        st = build(t)
        if t in steps:
            row = dict(step=t, info=st["info"], grad=st["grad"], sets={}, fwd={})
            j0f, j0s, _ = evaluate(st, torch.zeros(d, device=dev))
            row["polon_D0"] = dict(fit=j0f, score=j0s)
            # finite-difference check of the total derivative along log h (L_min = d (1 - (1 - J)²), refit inside)
            eps = 0.02
            Lm = lambda j: d * (1.0 - (1.0 - j) ** 2)
            jp, jm_ = evaluate(st, -eps * st["P"]["p1"])[0], evaluate(st, eps * st["P"]["p1"])[0]
            row["fd_check"] = dict(fd=(Lm(jp) - Lm(jm_)) / (2 * eps), analytic=(st["g_fit_tot"].double() @ (-st["P"]["p1"].double())).item())
            for nm, names in SETS.items():
                row["sets"][nm] = fit_exact(st, names)
                print(f"  step {t} {nm:10s} θ {[round(x, 2) for x in row['sets'][nm]['theta']]} fit {row['sets'][nm]['fit']:.4f} score {row['sets'][nm]['score']:.4f} "
                      f"({row['sets'][nm]['evals']} evals)", flush=True)
            sp = saved.get(prev[t])
            if sp is not None:
                for nm in FWD:
                    row["fwd"][nm] = fit_forward(sp, st, SETS[nm])
                    print(f"  step {t} fwd {nm:9s} θ {[round(x, 2) for x in row['fwd'][nm]['theta']]} Ĵ {row['fwd'][nm]['Jhat']:.4f} (at 0: {row['fwd'][nm]['Jhat_at_0']:.4f}) "
                          f"score {row['fwd'][nm]['score']:.4f}", flush=True)
            row["s"] = time.time() - ts
            out["rows"].append(row)
            g = st["grad"]["fit"]
            print(f"## {a.side} step {t}: D0 {j0s:.4f} | " + " | ".join(f"{nm} {v['score']:.4f}" for nm, v in row["sets"].items())
                  + f" || slope on log h: partial {g['part']['slope_logh']:+.3f} refit {g['refit']['slope_logh']:+.3f} total {g['total']['slope_logh']:+.3f} "
                  f"(R² {g['total']['r2_logh']:.2f}, 3 directions {g['total']['r2_3']:.2f}); fitted θ {row['sets']['h']['theta'][0]:+.2f}; γ {st['info']['gamma_q_vs_h']:.2f}; "
                  f"FD {row['fd_check']['fd']:+.3f} vs analytic {row['fd_check']['analytic']:+.3f} [{row['s']:.0f}s]", flush=True)
            os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
            json.dump(out, open(a.out, "w"), indent=1)
        if t in prev.values():
            saved = {t: {key: st[key] for key in ("t", "tau", "D0", "Cp", "U", "P")}}
        del st
    out["total_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"DIAG_DIRECTIONS_OK {a.side} rows {len(out['rows'])} of {len(steps)} total {out['total_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

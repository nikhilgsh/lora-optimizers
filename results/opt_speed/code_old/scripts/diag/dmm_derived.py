"""The derived d-side algorithm, block by block, on captured early-training rows in the 6-stream cross yardstick
(scripts/diag/dmm_pool.py: sketch on streams 0-2, J× on streams 4, 5, coordinates D_p of the fit streams' mean EMA).

Every fitted quantity reads FORWARD statistics only: rows of fit-stream updates that arrived after the basis it is
fitted for was written (lora_playground/metric_conditions.py `WindowStats`, products of different updates only).
Blocks, in the order they are applied at a refresh (each consumes what the previous one fixed):
  subspace   which k of the sketch's k + p Ritz pairs to retain. At a stationary point of the weights and the level
             L = (d - k) - S1² / S2 with S1, S2 the sums of the eigenvalues and their squares over the complement, so
             retain the k pairs whose removal maximizes S1² / S2. With the Ritz pairs sorted by λ, scan the windows
             [i, i + k), i = 0..p (i dropped from the top, p - i from the bottom): S1 = tr(P R P), S2 = tr((P R P)²)
             for P the projector off the retained pairs and R the running average itself (in-sample, as the Ritz
             pairs are; the replay reads R densely, an optimizer would use the sketch's Nyström form) ("scan");
             against KL mass ("kl", polon) and largest λ ("top"). Adding an eigenvalue λ to a complement with level
             z = S2 / S1 raises S1² / S2 iff λ < 2 S1 S2 / (S1² - S2) ≈ 2z, so the scan drops from the bottom unless
             the bottom Ritz values exceed about twice the complement's level.
  basis      polon's warm Nyström refresh of the sketch (a preconditioned descent step of the basis condition).
  level/shrink  the scale-closed nested families level = {P, U K⁻¹ Uᵀ} ⊂ shrink = {I, UUᵀ, U K⁻¹ Uᵀ} by their normal
             equations; polon's own Y, level or shrink chosen by the forward estimate (fit on the even updates of the
             window, Ĵ on the odd ones, a larger family only if strictly lower). A basis that was just written has no
             forward rows: it INHERITS the coefficients fitted for the previous basis over the closing interval
             (applied to its own K) until its own window holds --min_upd updates.
  diagonal   v = (D_old / D_new)^1/2. With Y fixed, L(v) = d - 2 vᵀ(Y∘A)v + tr(Y V A V Y V A V) is a quartic polynomial
             in v: along any direction p, f(t) = tr(Y A_t) is a quadratic and q(t) = tr(Y A_t Y A_t) a quartic in t whose
             coefficients are unbiased from the same blocks. Direction: the fixed point's in its scale-free form,
             p_j = ((a_j / f) / (b_j / q))^1/2 - 1 (0 where a_j or b_j is not positive); step: the exact minimizer of
             J(t) = 1 - f(t) / sqrt(d q(t)) on [0, t_max] (t_max keeps v > 0), which cannot increase J (the scale-free
             form matters: at a fixed scale of Y, L also falls by rescaling v uniformly on a window whose trace differs). p is formed on one third of the window's updates, the quartic on the second, and the
             step is kept only if J is strictly lower on the third (the step is one more nested model). The multiplier
             D_new / D_old = v⁻² was fitted for the deployed Y: a new basis starts at v = 1 and takes the previous
             multiplier back only if its own first forward window gives a strictly lower Ĵ with it.
Pipelines scored at --steps: polon (kl) | scan basis | + level/shrink | + diagonal | exact top-256 of the same rows |
the extrapolated reference of pool_<side>.json. At a fresh refresh also the hindsight fit of level / shrink on the new
basis with the held-out streams' own statistics (the test of the inheritance), and the basis after 1-3 further warm
refreshes on the same rows (dense EMA of the fit streams), polon on streams 0-3, and the largest-λ sketch refreshed
every 100 / 50 steps (from step refresh_every / 2 on) instead of every refresh_every.

    python scripts/diag/dmm_derived.py --side 3.up_proj.B --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_debiased import jx_low  # noqa: E402
from dmm_heldout import whiten  # noqa: E402
from dmm_leftover import eig_desc  # noqa: E402
from dmm_replay import due  # noqa: E402
from lora_playground import metric_conditions as mc  # noqa: E402
from lora_playground.warm_sketch import kl_score, probe_columns, refresh, reseed  # noqa: E402

ROWS = "/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16_400"
POOL = "/mnt/home/nghosh/lora/.claude/worktrees/agent-add123e3b0fd614ec/results/dmm_replay"
NS = 6


class Sketch:
    """polon's warm sketch on a set of streams, with the subspace rule `select` (kl | top | scan)."""

    def __init__(self, d, k, p, gen, dev, U0, G0, select):
        self.d, self.k, self.p, self.gen, self.select = d, k, p, gen, select
        self.U, self.K, self.G = U0.clone(), torch.ones(k, device=dev), G0.clone()
        self.Dw = torch.ones(d, device=dev)
        self.Om = torch.cat([self.U, self.G], 1)
        self.Ny = torch.zeros(d, k + p, device=dev)
        self.last, self.seen, self.fit_step, self.info = 0, False, None, {}

    def observe(self, Z, t, cb):
        b = cb ** (t - self.last)
        Zw = Z * self.Dw.rsqrt()
        self.Ny.mul_(b).add_(Zw.T @ (Zw @ self.Om), alpha=1.0 - b)
        self.last = t
        self.seen = self.seen or bool(Z.abs().max() > 0)

    def refresh(self, raw, t, t2=None):
        k, p, d = self.k, self.p, self.d
        rawc = raw.clamp_min(raw.max() * 1e-12 + 1e-30)
        Ua, la = refresh(self.Ny, self.Om, self.Dw, rawc, k + p, "top")          # all k + p Ritz pairs, λ descending
        if self.select == "kl":
            idx = torch.argsort(kl_score(la), descending=True)[:k]
        elif self.select == "top" or t2 is None:
            idx = torch.arange(k, device=la.device)
        else:
            R = t2                                                              # the running average, unit diagonal
            RU = R @ Ua
            G = (Ua.T @ RU).double()
            x2, g2, trR, trR2 = RU.double().square().sum(0), G.square(), float(d), R.double().square().sum().item()
            best = None
            for i in range(p + 1):                                              # retain [i, i + k): drop i from the top
                a_c = trR - G.diagonal()[i:i + k].sum().item()
                b_c = trR2 - 2.0 * x2[i:i + k].sum().item() + g2[i:i + k, i:i + k].sum().item()
                val = a_c * a_c / b_c
                if best is None or val > best[0]:
                    best = (val, i, a_c, b_c)
            idx = torch.arange(best[1], best[1] + k, device=la.device)
            self.info = dict(step=t, drop_top=best[1], z_rem=best[3] / best[2],
                             lam_k=la[k - 1].item(), lam_kp=la[k].item(), lam_last=la[-1].item())
        self.U, self.K, self.Dw = Ua[:, idx].contiguous(), la[idx].contiguous(), rawc
        self.G = probe_columns(d, p, self.gen, "rademacher", self.U.dtype, self.U.device)
        self.Om, self.Ny = reseed(self.U, self.K, self.G)
        self.fit_step = t


def frame64(ws, U):
    return {key: v.double() for key, v in ws.frame(U).items()}


def solve_c(fr, atoms):
    n = len(atoms)
    phi = torch.zeros(n, dtype=torch.float64, device=fr["H"].device)
    Psi = torch.zeros(n, n, dtype=torch.float64, device=fr["H"].device)
    for i, (ai, bi) in enumerate(atoms):
        phi[i] = ai * fr["t1"] + bi @ fr["s"]
        for j, (aj, bj) in enumerate(atoms):
            Psi[i, j] = ai * aj * fr["t2"] + ai * (bj @ fr["zeta"]) + aj * (bi @ fr["zeta"]) + bi @ fr["H"] @ bj
    return torch.linalg.lstsq(mc.sym(Psi), phi.unsqueeze(1)).solution.squeeze(1)


def apply_c(state, K):
    """(w0, w, K_f) of the family state (name, c) on a basis with spectrum K; polon's Y when state is None or the
    level is not positive. Weights w0 + w_i that are not positive are clamped (the positive cone's boundary)."""
    one = torch.ones((), device=K.device)
    if state is not None:
        atoms = mc.nested_families(K.double())[state[0]]
        w0 = sum(ci * ai for ci, (ai, _) in zip(state[1], atoms))
        w = sum(ci * bi for ci, (_, bi) in zip(state[1], atoms))
        if bool(w0 > 0):
            x = (w0 + w).clamp_min(1e-6 * w0)
            Kf = (w0 / x).float()
            return w0.float(), w0.float() * (1.0 / Kf - 1.0), Kf
    return one, 1.0 / K - 1.0, K


def fit_family(Zw, om, s0, e, U, K, log):
    """Forward-estimate selection among polon's Y, level and shrink; returns the family state (name, c) or None."""
    ev, od = list(range(0, Zw.shape[0], 2)), list(range(1, Zw.shape[0], 2))
    wa, wb = mc.WindowStats(Zw[ev], om[ev], s0, e), mc.WindowStats(Zw[od], om[od], s0, e)
    fa = frame64(wa, U)
    w0, w, _ = apply_c(None, K)
    jh = {"polon": wb.terms(w0, U, w)["J"].item()}
    sel = None
    for name in ("level", "shrink"):
        st = (name, solve_c(fa, mc.nested_families(K.double())[name]))
        w0, w, _ = apply_c(st, K)
        jh[name] = wb.terms(w0, U, w)["J"].item()
        if jh[name] < jh["polon" if sel is None else sel]:
            sel = name
    log["Jhat"], log["selected"] = jh, sel or "polon"
    if sel is None:
        return None
    return sel, solve_c(frame64(mc.WindowStats(Zw, om, s0, e), U), mc.nested_families(K.double())[sel])


def ratio_min(ts, fs, qs, d):
    """t -> f(t) = tr(Y A_t) is a quadratic and q(t) = tr(Y A_t Y A_t) a quartic in t (A_t = V_t A V_t, V_t = I + t
    diag p): both are recovered exactly from five points, and J(t) = 1 - f / sqrt(d q) is minimized on [0, ts[-1]].
    Returns (t*, J(0) - J(t*))."""
    t = np.asarray(ts, dtype=np.float64)
    cf, cq = np.polyfit(t, np.asarray(fs, dtype=np.float64), 2), np.polyfit(t, np.asarray(qs, dtype=np.float64), 4)
    grid = np.linspace(0.0, ts[-1], 401)
    fv, qv = np.polyval(cf, grid), np.polyval(cq, grid)
    val = np.where(qv > 0, 1.0 - fv / np.sqrt(d * np.maximum(qv, 1e-300)), np.inf)
    i = int(val.argmin())
    return float(grid[i]), float(val[0] - val[i])


def diag_steps(Zw, om, s0, e, U, K, state, n, log, lev=None, Dp=None):
    """n line-searched diagonal steps on the forward window; returns (v_total, state): the rows' multiplier
    v = (D_old / D_new)^1/2 and the family state refitted in the new coordinates."""
    m = Zw.shape[0]
    thirds = [list(range(i, m, 3)) for i in range(3)]
    vt = torch.ones(Zw.shape[2], device=Zw.device)
    steps = []
    for it in range(n):
        ha, hb, hc = thirds[it % 3], thirds[(it + 1) % 3], thirds[(it + 2) % 3]
        w0, w, _ = apply_c(state, K)
        tt = mc.WindowStats(Zw[ha] * vt, om[ha], s0, e * vt * vt).terms(w0, U, w)
        a, b = tt["a"] / tt["f"], tt["b"] / tt["q"]        # the scale-free condition a / f = b / q (dJ = 0)
        ok = (a > 0) & (b > 0)
        pdir = torch.where(ok, (a / b.clamp_min(1e-30)).clamp_min(0).sqrt() - 1.0, torch.zeros_like(a))
        tmax = min(2.0, 0.95 / max(-pdir.min().item(), 1e-9))
        ts = [tmax * x for x in (0.0, 0.25, 0.5, 0.75, 1.0)]
        fs, qs = [], []
        for tq in ts:
            vq = vt * (1.0 + tq * pdir)
            tb = mc.WindowStats(Zw[hb] * vq, om[hb], s0, e * vq * vq).terms(w0, U, w)
            fs.append(tb["f"].item())
            qs.append(tb["q"].item())
        tstar, drop = ratio_min(ts, fs, qs, Zw.shape[2])
        lr = torch.where(ok, (b / a.clamp_min(1e-30)).clamp_min(1e-30).log(), torch.zeros_like(a))
        rec = dict(t=tstar, tmax=tmax, drop=drop, a_nonpos=(a <= 0).float().mean().item(),
                   b_nonpos=(b <= 0).float().mean().item(),
                   q_logratio=[lr[ok].quantile(q).item() for q in (0.01, 0.05, 0.5, 0.95, 0.99)] if bool(ok.any()) else None)
        if lev is not None and bool(ok.any()):              # where the fixed-point direction is large
            big = lr.abs() >= lr.abs().quantile(0.95)
            rec.update(big_leverage=lev[big].mean().item() / lev.mean().item(),
                       big_logD=(Dp[big].log().mean() - Dp.log().mean()).item(),
                       big_a_share=(a[big].abs().sum() / a.abs().sum()).item())
        # acceptance on the third part (the step is one more nested model): keep it only if L is strictly lower there
        vn = vt * (1.0 + tstar * pdir)
        Lc0 = mc.WindowStats(Zw[hc] * vt, om[hc], s0, e * vt * vt).terms(w0, U, w)["J"].item()
        Lc1 = mc.WindowStats(Zw[hc] * vn, om[hc], s0, e * vn * vn).terms(w0, U, w)["J"].item()
        rec.update(accept=bool(tstar > 0 and Lc1 < Lc0), check_drop=Lc0 - Lc1)
        steps.append(rec)
        if not rec["accept"]:
            continue
        vt = vn
        if state is not None:
            ws = mc.WindowStats(Zw * vt, om, s0, e * vt * vt)
            state = (state[0], solve_c(frame64(ws, U), mc.nested_families(K.double())[state[0]]))
    log["diag"] = steps
    return vt, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="128,200,250,300")
    ap.add_argument("--n_diag", type=int, default=4)
    ap.add_argument("--min_upd", type=int, default=8)
    ap.add_argument("--delta", type=float, default=1e-8, help="the candidates' floor: D = q / max q + delta")
    ap.add_argument("--delta_t", type=float, default=1e-8, help="the ridge of the target the blocks are fitted to")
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
    delta = a.delta
    TARGETS = {"ridge": 1e-8, "damped": 1e-4}     # scoring targets M_s = T_s / τ + δ_t I (dmm_floor.py's convention)
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    mk = lambda sel, sd: Sketch(d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + sd), dev, U0, G0, sel)
    sims = {"kl": (mk("kl", 2), 3), "top": (mk("top", 2), 3), "scan": (mk("scan", 2), 3), "kl4": (mk("kl", 2), 4),
            "top100": (mk("top", 2), 3), "top50": (mk("top", 2), 3)}       # largest-λ, refreshed every 100 / 50 steps
    extra_every = {"top100": 100, "top50": 50}
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    pool = {}
    pj = os.path.join(POOL, f"pool_{a.side}.json")
    if os.path.exists(pj):
        pool = {x["step"]: x for x in json.load(open(pj))["rows"]}
    # the derived pipelines, both on the scan basis: families only, and families + diagonal
    pipes = {"fam": dict(state=None, v=torch.ones(d, device=dev), nd=0, cand=None),
             "full": dict(state=None, v=torch.ones(d, device=dev), nd=a.n_diag, cand=None)}
    out = dict(side=a.side, d=d, k=k, r=r, seed=a.seed, delta=a.delta, delta_t=a.delta_t, rows=[], events=[], scan=[])

    def weights(t):
        age, wts = {st: 0 for st in range(3)}, {}
        for u in range(t, 0, -1):
            if u % NS < 3:
                wts[u] = (1.0 - b) * b ** age[u % NS] / 3
                age[u % NS] += 1
        return wts

    def coords(t):
        Tb = sum(T[:3]) / 3
        return Tb, Tb.diagonal().amax(), Tb.diagonal() / Tb.diagonal().amax() + delta

    def target(Tm, tau, Dp, dt):
        M = mc.sym(Tm / tau)
        M.diagonal().add_(dt)
        return whiten(M, Dp)

    def event(t, tag):
        """Fit the families (and the diagonal) of each pipeline on the forward window of the scan basis."""
        sk = sims["scan"][0]
        us = [u for u in range((sk.fit_step or 0) + 1, t + 1) if u % NS < 3]
        if sk.fit_step is None or len(us) < a.min_upd:
            return
        Tb, tau, Dp = coords(t)
        wts = weights(t)
        s0 = sum(wts.values())
        om = torch.tensor([wts[u] for u in us], device=dev)
        Zr = torch.stack([rows[u - 1].float() / math.sqrt(r) for u in us]) * (tau * Dp).rsqrt()
        e = a.delta_t / Dp
        lev = sk.U.square().sum(1)
        for name, pp in pipes.items():
            log = dict(step=t, tag=tag, pipe=name, n_upd=len(us))
            if pp["cand"] is not None:       # the previous basis's multiplier: kept only if the forward estimate of
                w0, w, _ = apply_c(pp["state"], sk.K)      # this basis's (inherited) Y is strictly lower with it
                j1 = mc.WindowStats(Zr, om, s0, e).terms(w0, sk.U, w)["J"].item()
                vc = pp["cand"]
                jc = mc.WindowStats(Zr * vc, om, s0, e * vc * vc).terms(w0, sk.U, w)["J"].item()
                log["inherit_v"] = dict(J_one=j1, J_prev=jc, kept=bool(jc < j1))
                if jc < j1:
                    pp["v"] = vc
                pp["cand"] = None
            Zw, ew = Zr * pp["v"], e * pp["v"].square()
            pp["state"] = fit_family(Zw, om, s0, ew, sk.U, sk.K, log)
            if pp["nd"] and len(us) >= 3 * a.min_upd:        # each of the three parts holds min_upd updates
                vt, pp["state"] = diag_steps(Zw, om, s0, ew, sk.U, sk.K, pp["state"], pp["nd"], log, lev, Dp)
                pp["v"] = pp["v"] * vt
            log["v_logstd"] = pp["v"].log().std().item()
            log["c"] = None if pp["state"] is None else (pp["state"][0], pp["state"][1].tolist())
            out["events"].append(log)
        del Zr

    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        for sk, pf in sims.values():
            if s < pf:
                sk.observe(Z, t, cb)
        is_due = due(t, every, warm) and sims["kl"][0].seen
        fresh = False
        if is_due:
            event(t, "closing")                          # the closing interval's statistics, for the OLD basis
            t2 = None
            if sims["scan"][0].fit_step is not None:     # tr R² of the history in the new raw coordinates (basis-free)
                wts = weights(t)
                s0 = sum(wts.values())
                Tb = sum(T[:3]) / 3
                sc = (Tb.diagonal().clamp_min(1e-30)).rsqrt()
                Cu = whiten(Tb, Tb.diagonal().clamp_min(1e-30))
                t2 = Cu                                     # the SAMPLE's running average, as the Ritz pairs are
                del sc
            for key, (sk, pf) in sims.items():
                sk.refresh(raws[t - 1], t, t2)
        for key, ev_ in extra_every.items():             # the more frequent refreshes of the cadence variants
            if not is_due and t % ev_ == 0 and sims[key][0].seen and t >= every // 2:
                sims[key][0].refresh(raws[t - 1], t)
        if is_due:
            if sims["scan"][0].info:
                out["scan"].append(dict(sims["scan"][0].info))
            for pp in pipes.values():                    # the multiplier was fitted for the old basis's Y: the new
                if pp["nd"]:                             # basis starts at 1 and tests it on its first forward window
                    pp["cand"], pp["v"] = pp["v"], torch.ones(d, device=dev)
            fresh = True
        if t not in steps:
            continue
        if not fresh:
            event(t, "forward")
        Tb, tau, Dp = coords(t)
        Cp = target(Tb, tau, Dp, delta)
        row = dict(step=t, fresh=fresh, fit_step=sims["kl"][0].fit_step, J={}, Jd={})
        sk = sims["scan"][0]
        for tname, dt in (("damped", TARGETS["damped"]), ("ridge", TARGETS["ridge"])):     # ridge last: C4, C5 are reused
            C4, C5 = target(T[4], tau, Dp, dt), target(T[5], tau, Dp, dt)
            dst = row["J"] if tname == "ridge" else row["Jd"]
            for key in ("kl", "top", "scan", "kl4", "top100", "top50"):
                dst[key] = jx_low(C4, C5, sims[key][0].U, sims[key][0].K)
            for name, pp in pipes.items():
                _, _, Kf = apply_c(pp["state"], sk.K)
                dst[name] = jx_low(C4, C5, sk.U, Kf, pp["v"].pow(-2.0))
                row[name + "_family"] = None if pp["state"] is None else pp["state"][0]
            dst["diag_only"] = jx_low(C4, C5, sk.U, sk.K, pipes["full"]["v"].pow(-2.0))
            lam, V = eig_desc(Cp)
            dst["top256"] = jx_low(C4, C5, V[:, :k].contiguous(), lam[:k])
            del V
        # hindsight: level / shrink on this basis from the held-out pair's own statistics
        Ud = sk.U
        A4, A5 = C4 @ Ud, C5 @ Ud
        G4, G5 = (Ud.T @ A4).double(), (Ud.T @ A5).double()
        frr = dict(t1=0.5 * (C4.diagonal().sum() + C5.diagonal().sum()).double(), t2=(C4 * C5).sum().double(),
                   s=0.5 * (G4.diagonal() + G5.diagonal()), zeta=(A4 * A5).sum(0).double(), H=mc.sym(G4 * G5))
        for name in ("level", "shrink"):
            st = (name, solve_c(frr, mc.nested_families(sk.K.double())[name]))
            row["J"]["hind_" + name] = jx_low(C4, C5, Ud, apply_c(st, sk.K)[2])
        # the basis after 1-3 further warm refreshes on the same rows (dense EMA of the fit streams, no prior)
        Ui, Ki = sims["kl"][0].U, sims["kl"][0].K
        one = torch.ones(d, device=dev)
        for it in (1, 2, 3):
            Om = torch.cat([Ui, probe_columns(d, p_, gen, "rademacher", torch.float32, dev)], 1)
            Ui, Ki = refresh(Cp @ Om, Om, one, one, k, "kl")
            row["J"][f"warm{it}"] = jx_low(C4, C5, Ui, Ki)
        if t in pool:
            row["Jd"]["floor"] = pool[t]["floor_14"]       # dmm_pool's extrapolation (δ = 1e-4 throughout)
        out["rows"].append(row)
        print(f"step {t} done at {time.time() - t0:.0f}s", flush=True)
        del C4, C5, Cp
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    report(out)
    print(f"DMM_DERIVED_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


def report(out):
    F = lambda v: "    -" if v is None else f"{v:5.3f}"
    cols = ("kl", "top", "scan", "fam", "full", "diag_only", "hind_level", "hind_shrink", "warm1", "warm2", "warm3",
            "kl4", "top100", "top50", "top256", "floor")
    print(f"## {out['side']} d={out['d']} k={out['k']} seed={out['seed']} δ={out['delta']:g}  J× on streams 4, 5")
    for key, title in (("J", "target T / τ + 1e-8 I"), ("Jd", "target T / τ + 1e-4 I")):
        print(f"{title}: step | " + " ".join(f"{c:>11s}" for c in cols) + " | families (fam, full)")
        for x in out["rows"]:
            print(f" {x['step']:4d}{'f' if x['fresh'] else ' '}    | " + " ".join(f"{F(x[key].get(c)):>11s}" for c in cols)
                  + f" | {x['fam_family']}, {x['full_family']}")
    for ev in out["events"]:
        dg = ev.get("diag")
        print(f"  event {ev['step']:4d} {ev['tag']:8s} {ev['pipe']:4s} n={ev['n_upd']:3d} sel={ev['selected']:6s} Ĵ "
              + " ".join(f"{k_}={v:.3f}" for k_, v in ev["Jhat"].items())
              + ("" if not dg else " | t* " + " ".join(f"{s_['t']:.2f}" for s_ in dg) + " drop "
                 + " ".join(f"{s_['drop']:.2f}" for s_ in dg) + " acc " + "".join("Y" if s_["accept"] else "n" for s_ in dg) + f" a<=0 {dg[0]['a_nonpos']:.3f} b<=0 {dg[0]['b_nonpos']:.3f}"
                 + f" v_logstd {ev['v_logstd']:.3f}")
              + ("" if "inherit_v" not in ev else f" | prev v kept={ev['inherit_v']['kept']} ({ev['inherit_v']['J_prev']:.3f} vs {ev['inherit_v']['J_one']:.3f})"))
    for sc in out["scan"]:
        print(f"  scan {sc['step']:4d}: drop_top {sc['drop_top']} z_rem {sc['z_rem']:.2f} λ_k {sc['lam_k']:.2f} λ_k+1 {sc['lam_kp']:.2f} "
              f"λ_last {sc['lam_last']:.2f}")


if __name__ == "__main__":
    main()

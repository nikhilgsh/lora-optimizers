"""Diagnosis of the non-myopic fitted step along d1 = log h (scripts/diag/dmm_dirs.py, pipeline d1_nm): the whole curve
over θ instead of the selected point. Same replay, same sketch, same conventions as dmm_dirs.py.

For every refresh snapshot s (32 <= s) and every later analysis step t (the closing step of s's window, and the scoring
steps inside it), for θ on a grid of [-3, 3] in steps of 1/4, with the rank part refitted from the running average as
it stood at s in the coordinates D0 exp(θ d1) (dmm_dirs.refit_at):
  held-out   J× of the refit with the level / shrink family fitted on the whole forward window (what is deployed), on
             the stream pairs (4, 5), (3, 4), (3, 5) (stream 3 is used by nothing else: the spread of the three pairs is
             the cross form's own noise); the same on the pair (4, 5) restricted to the window's updates ("win": the
             held-out analogue of the forward target); with polon's Y; and with the family fitted on the pair itself
             ("best": the objective of dmm_dirs' d1_ceil)
  The same for polon's own sketch pair with no re-extraction ("sk": what dmm_dirs deploys while θ = 0).
  forward    the per-update pieces of Ĵ(θ) (t_u = tr(Y C_u), Q_uv = tr(Y C_u Y C_v), a_u = tr(Y C_u Y E)) for polon's Y,
             level and shrink fitted on the first third and on the even half of the window, so that Ĵ on any subset of
             updates, its delete-one-update jackknife and any split scheme are recomputed offline (dmm_dirs_rule.py)
At a fresh step t (a refresh that is also a scoring step) the new snapshot's curve is scored with the family state
inherited from the closing fit at the same θ (what dmm_dirs deploys at a fresh step).

    python scripts/diag/dmm_dirs_diag.py --side 3.down_proj.A --out <json> --pieces <pt>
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
from dmm_derived import NS, ROWS, Sketch, apply_c, fit_family, solve_c  # noqa: E402
from dmm_heldout import whiten  # noqa: E402
from dmm_residual import leftover_h, ref_frame, scale  # noqa: E402
from dmm_replay import due  # noqa: E402
from lora_playground import metric_conditions as mc  # noqa: E402
from lora_playground.warm_sketch import probe_columns, refresh  # noqa: E402

PAIRS = ((4, 5), (3, 4), (3, 5))


def pieces(Zs, U, w0, w, e):
    """Per-update pieces of the forward estimate for Y = w0 I + U diag(w) Uᵀ on the scaled rows Zs (m, r, d), ridge e."""
    m, r, d = Zs.shape
    Zf = Zs.reshape(m * r, d)
    Pf = Zf @ U
    X = (w0 * (Zf @ Zf.T) + (Pf * w) @ Pf.T).double()
    t = X.diagonal().reshape(m, r).sum(1)
    Q = X.square_().reshape(m, r, m, r).sum((1, 3))
    del X
    ZY = w0 * Zf + (Pf * w) @ U.T
    a = (ZY.square() * e).sum(1).double().reshape(m, r).sum(1)
    del ZY
    ed, wd, Ud = e.double(), torch.as_tensor(w, device=U.device).double(), U.double()
    w0d = float(w0)
    S1 = (Ud.square() * ed.unsqueeze(1)).sum(0)
    S2 = (Ud.square() * ed.square().unsqueeze(1)).sum(0)
    S = Ud.T @ (ed.unsqueeze(1) * Ud)
    trye = w0d * ed.sum() + wd @ S1
    tryeye = w0d ** 2 * ed.square().sum() + 2 * w0d * (wd @ S2) + (wd.unsqueeze(1) * S.square() * wd.unsqueeze(0)).sum()
    return dict(t=t.cpu(), Q=Q.cpu(), a=a.cpu(), trye=float(trye), tryeye=float(tryeye))


def jhat(pc, idx, om, s0, d):
    """Ĵ of the pieces pc on the updates idx (mc.WindowStats.terms(...)["J"] recomputed from per-update pieces)."""
    idx = torch.as_tensor(idx)
    o = om[idx].double()
    o = o / o.sum()
    c2 = 1.0 - o.square().sum()
    Q = pc["Q"][idx][:, idx]
    f = s0 * (o @ pc["t"][idx]) + pc["trye"]
    q = s0 ** 2 * (o @ Q @ o - (o.square() * Q.diagonal()).sum()) / c2 + 2 * s0 * (o @ pc["a"][idx]) + pc["tryeye"]
    return float(1.0 - f / (d * q).sqrt())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="128,200,250,300")
    ap.add_argument("--min_upd", type=int, default=8)
    ap.add_argument("--delta", type=float, default=1e-8)
    ap.add_argument("--delta_t", type=float, default=1e-8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid", default="-3,3,0.25")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check", action="store_true", help="assert the pieces reproduce mc.WindowStats.terms")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pieces", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    lo, hi, st_ = (float(x) for x in a.grid.split(","))
    grid = [round(float(x), 4) for x in np.arange(lo, hi + 1e-9, st_)]
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sk = Sketch(d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 2), dev, U0, G0, "top")
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    Tw = [torch.zeros(d, d, device=dev) for _ in range(NS)]          # the same averages restricted to the window
    nT, nW = [0] * NS, [0] * NS
    one = one_ = torch.ones(d, device=dev)
    snap, cache, closing_states = {}, {}, {}
    out = dict(side=a.side, d=d, k=k, seed=a.seed, grid=grid, records=[])
    pcs = {}
    basis_step = None

    def coords():
        Tb = sum(T[:3]) / 3
        tau = Tb.diagonal().amax()
        return Tb, tau, Tb.diagonal() / tau + a.delta

    def target(Tm, tau, Dp, dt):
        M = mc.sym(Tm / tau)
        M.diagonal().add_(dt)
        return whiten(M, Dp)

    def weights(t):
        age, wts = {st: 0 for st in range(3)}, {}
        for u in range(t, 0, -1):
            if u % NS < 3:
                wts[u] = (1.0 - b) * b ** age[u % NS] / 3
                age[u % NS] += 1
        return wts

    def refit_at(mv):
        Om = torch.cat([torch.linalg.qr(mv.sqrt().unsqueeze(1) * snap["U"]).Q,
                        probe_columns(d, p_, torch.Generator(device=dev).manual_seed(a.seed + 99), "rademacher",
                                      torch.float32, dev)], 1)
        Rm = scale(snap["R0"], mv.rsqrt())
        return refresh(Rm @ Om, Om, one, one, k, "top", cdiag=Rm.diagonal())

    def cand(th):
        if th not in cache:
            mv = torch.exp(snap["P"] * th)
            try:
                cache[th] = (mv,) + tuple(refit_at(mv))
            except torch.linalg.LinAlgError:
                cache[th] = None
        return cache[th]

    def heldout(t, tau, Dp):
        C = {i: target(T[i], tau, Dp, a.delta_t) for i in (3, 4, 5)}
        Cw = {}
        for i in (4, 5):
            if nW[i] > 0:
                Cw[i] = target(Tw[i] * ((1.0 - b ** nT[i]) / (1.0 - b ** nW[i])), tau, Dp, a.delta_t)
        return C, Cw

    def best45(C, mv, Uc, Kc):
        ms_ = mv.rsqrt()
        C4m, C5m = scale(C[4], ms_), scale(C[5], ms_)
        fr = ref_frame(C4m, C5m, Uc)
        js = {"polon": jx_low(C4m, C5m, Uc, Kc)}
        for fn_ in ("level", "shrink"):
            js[fn_] = jx_low(C4m, C5m, Uc, apply_c((fn_, solve_c(fr, mc.nested_families(Kc.double())[fn_])), Kc)[2])
        return min(js.values())

    def analyze(t, tag):
        us = [u for u in range(basis_step + 1, t + 1) if u % NS < 3]
        if len(us) < 3 * a.min_upd:
            return
        Tb, tau, Dp = coords()
        wts = weights(t)
        s0 = sum(wts.values())
        om = torch.tensor([wts[u] for u in us], device=dev)
        Zr = torch.stack([rows[u - 1].float() / math.sqrt(r) for u in us]) * (tau * Dp).rsqrt()
        e0 = a.delta_t / Dp
        C, Cw = heldout(t, tau, Dp)
        parts = [list(range(i, len(us), 3)) for i in range(3)]
        ev = list(range(0, len(us), 2))
        rec = dict(snapshot=basis_step, step=t, tag=tag, n_upd=len(us), s0=s0, updates=us, curves={}, family=[],
                   kc_min=[], kc_med=[], kc_max=[], m_logstd=float(snap["P"].std()),
                   polon={f"{i}{j}": jx_low(C[i], C[j], sk.U, sk.K) for i, j in PAIRS})
        key = f"{basis_step}_{t}"
        pcs[key] = dict(om=om.double().cpu(), s0=s0, d=d, grid=grid, thirds=[], halves=[])
        names = [f"x{i}{j}" for i, j in PAIRS] + ["xwin45", "x45_polonY", "x45_best"]
        for nm_ in names:
            rec["curves"][nm_] = []
        states = {}

        def one(mv, Uc, Kc, tag_):
            Zs, e = Zr * mv.rsqrt(), e0 / mv
            st = fit_family(Zs, om, s0, e, Uc, Kc, {})
            states[tag_] = st
            Kf = apply_c(st, Kc)[2]
            vals = {f"x{i}{j}": jx_low(C[i], C[j], Uc, Kf, m=mv) for i, j in PAIRS}
            vals["xwin45"] = jx_low(Cw[4], Cw[5], Uc, Kf, m=mv) if len(Cw) == 2 else None
            vals["x45_polonY"] = jx_low(C[4], C[5], Uc, Kc, m=mv)
            vals["x45_best"] = best45(C, mv, Uc, Kc)
            pp = {}
            for scheme, idx in (("thirds", parts[0]), ("halves", ev)):
                wa = mc.WindowStats(Zs[idx], om[idx], s0, e)
                fr = {k_: v_.double() for k_, v_ in wa.frame(Uc).items()}
                del wa
                sts = [None] + [(fn_, solve_c(fr, mc.nested_families(Kc.double())[fn_])) for fn_ in ("level", "shrink")]
                lst = []
                for s_ in sts:
                    w0_, w_, _ = apply_c(s_, Kc)
                    lst.append(pieces(Zs, Uc, w0_, w_, e))
                    if a.check and scheme == "thirds":
                        ref = mc.WindowStats(Zs[parts[1]], om[parts[1]], s0, e).terms(w0_, Uc, w_)["J"].item()
                        mine = jhat(lst[-1], parts[1], pcs[key]["om"], s0, d)
                        assert abs(ref - mine) < 2e-4, (tag_, ref, mine)
                pp[scheme] = lst
            return vals, (None if st is None else st[0]), pp

        vals, fam_, pp = one(one_, sk.U, sk.K, "sk")           # polon's own pair, no re-extraction (θ = 0 as deployed)
        rec["sk"] = dict(vals, family=fam_)
        pcs[key]["sk_thirds"], pcs[key]["sk_halves"] = pp["thirds"], pp["halves"]
        for th in grid:
            c = cand(th)
            if c is None:
                for nm_ in names:
                    rec["curves"][nm_].append(None)
                rec["family"].append(None)
                pcs[key]["thirds"].append(None)
                pcs[key]["halves"].append(None)
                continue
            mv, Uc, Kc = c
            vals, fam_, pp = one(mv, Uc, Kc, th)
            for nm_ in names:
                rec["curves"][nm_].append(vals[nm_])
            rec["family"].append(fam_)
            rec["kc_min"].append(Kc.min().item()), rec["kc_med"].append(Kc.median().item()), rec["kc_max"].append(Kc.max().item())
            pcs[key]["thirds"].append(pp["thirds"])
            pcs[key]["halves"].append(pp["halves"])
        if a.check:
            print(f"PIECES_CHECK_OK {key}", flush=True)
        closing_states[t] = states
        out["records"].append(rec)
        dump()
        i0 = grid.index(0.0)
        print(f"[{time.time() - t0:.0f}s] snapshot {basis_step} scored at {t} ({tag}, {len(us)} updates) polon45 {rec['polon']['45']:.4f}")
        print("   θ    " + " ".join(f"{nm_:>10s}" for nm_ in names) + "  family")
        for gi, th in enumerate(grid):
            print(f" {th:+5.2f}{'*' if gi == i0 else ' '} " + " ".join("         -" if rec["curves"][nm_][gi] is None else f"{rec['curves'][nm_][gi]:10.4f}" for nm_ in names)
                  + f"  {rec['family'][gi]}", flush=True)

    def analyze_fresh(t):
        """The new snapshot's curve at its own refresh step, with the family state inherited from the closing fit."""
        Tb, tau, Dp = coords()
        C, _ = heldout(t, tau, Dp)
        prev = closing_states.get(t, {})
        rec = dict(snapshot=t, step=t, tag="fresh", curves={}, m_logstd=float(snap["P"].std()),
                   polon={f"{i}{j}": jx_low(C[i], C[j], sk.U, sk.K) for i, j in PAIRS})
        names = [f"x{i}{j}" for i, j in PAIRS] + ["x45_polonY", "x45_best"]
        for nm_ in names:
            rec["curves"][nm_] = []
        Kf = apply_c(prev.get("sk"), sk.K)[2]
        rec["sk"] = {f"x{i}{j}": jx_low(C[i], C[j], sk.U, Kf) for i, j in PAIRS}
        for th in grid:
            c = cand(th)
            if c is None:
                for nm_ in names:
                    rec["curves"][nm_].append(None)
                continue
            mv, Uc, Kc = c
            Kf = apply_c(prev.get(th), Kc)[2]
            for i, j in PAIRS:
                rec["curves"][f"x{i}{j}"].append(jx_low(C[i], C[j], Uc, Kf, m=mv))
            rec["curves"]["x45_polonY"].append(jx_low(C[4], C[5], Uc, Kc, m=mv))
            rec["curves"]["x45_best"].append(best45(C, mv, Uc, Kc))
        out["records"].append(rec)
        dump()
        print(f"[{time.time() - t0:.0f}s] snapshot {t} scored fresh at {t} polon45 {rec['polon']['45']:.4f}")
        for gi, th in enumerate(grid):
            print(f" {th:+5.2f}  " + " ".join("         -" if rec["curves"][nm_][gi] is None else f"{rec['curves'][nm_][gi]:10.4f}" for nm_ in names), flush=True)

    def dump():
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        os.makedirs(os.path.dirname(os.path.abspath(a.pieces)), exist_ok=True)
        torch.save(pcs, a.pieces)

    def rebuild(t):
        Tb, tau, Dp = coords()
        R0 = target(Tb, tau, Dp, a.delta)
        h = leftover_h(R0, sk.U).log()
        snap.update(R0=R0, U=sk.U, P=h - h.mean())
        cache.clear()
        for i in range(NS):
            Tw[i].zero_()
            nW[i] = 0

    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        Tw[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        nT[s] += 1
        nW[s] += 1
        if s < 3:
            sk.observe(Z, t, cb)
        fresh = False
        if due(t, every, warm) and sk.seen:
            if basis_step is not None and t <= steps[-1]:
                analyze(t, "closing")
            sk.refresh(raws[t - 1], t)
            if 32 <= t <= steps[-1]:
                rebuild(t)
                basis_step, fresh = t, True
        if t not in steps or basis_step is None:
            continue
        if fresh:
            analyze_fresh(t)
        else:
            analyze(t, "forward")
    out["wall_s"] = time.time() - t0
    dump()
    print(f"DMM_DIRS_DIAG_OK {a.side} seed {a.seed} records {len(out['records'])} wall {out['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

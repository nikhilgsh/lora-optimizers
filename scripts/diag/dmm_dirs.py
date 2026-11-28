"""The diagonal restricted to a few directions built from linear statistics, one fitted step per direction, in the
6-stream cross yardstick (scripts/diag/dmm_derived.py's conventions: sketch on streams 0-2, J× on streams 4, 5, target
T / τ + 1e-8 I, candidates D0 = q / max q + δ, δ = 1e-8).

log D = log D0 + Σ_i θ_i p_i, with p_i centred d-vectors computed at each refresh from polon's sketch pair (U, K) and
the fit streams' running average R at D0 (linear statistics only):
  d1  log h_j,  h = diag(P R P) = R_jj - 2 (U ∘ (R U))_j· 1 + ((U (Uᵀ R U)) ∘ U)_j· 1   (θ_1 = 1 is the residual diagonal)
  d2  log(1 - l_j),  l_j = Σ_i U_ji²                                                   (the complement's share of e_j)
  d3  log of the raw diagonal q_j / max q
θ is a state like the level's coefficients: it is fitted on the statistics of the deployed metric, and a new basis
inherits it (applied to its own direction vectors). At a refresh: p from the new sketch pair, m = exp(Σ θ_i p_i), one
warm refit of the rank part in the coordinates D0 m ("refit"; "keep" leaves polon's U, K). During the interval: the
level / shrink family by its normal equations and forward selection (dmm_derived.fit_family), then Δθ minimizing
J(Δθ) = 1 - f / sqrt(d q) with Y fixed, where f = tr(Y A_v), q = tr(Y A_v Y A_v), v = exp(-Σ Δθ_i p_i / 2) (Nelder-Mead
on the 1-3 steps; Δθ = 0 is feasible).
Statistics:
  fwd    the deployable version: forward rows only (`WindowStats`, products of different updates); Δθ is fitted on the
         even updates of the window and kept only if Ĵ on the odd updates is strictly lower than at Δθ = 0
  exact  the held-out pair's own cross form for the level and for Δθ (the ceiling of the Y-fixed fit; in-sample for J×)
  ceil   d1 only: at each refresh θ on a grid of [-3, 3] in steps of 1/4, with the warm refit and the level / shrink fit
         INSIDE the objective, all scored on the held-out pair (the ceiling of one direction; chosen in hindsight)
  nm     d1 only, the non-myopic forward fit: the refit at a trial θ is computed from the running average AS IT STOOD
         AT THE REFRESH (in an optimizer: an elementwise rescale of the stored sketch and one Nyström solve), so it does
         not depend on the forward rows and Ĵ of the refitted metric is honest. The window's updates are split in
         three: the family (polon's Y, level, shrink) is fitted on the first, θ and the family choice minimize Ĵ on the
         second (Nelder-Mead from the current θ), and the move is kept only if Ĵ on the third is strictly lower than
         at the current θ. Level / shrink and the diagonal step are thus fitted jointly.
  nm_dep the same with the acceptance taken against the metric that is DEPLOYED: while θ = 0 that is polon's own sketch
         pair, not its re-extraction from the running average (d1_nm compares two re-extractions and deploys the
         winner, so a re-extraction that is worse than polon's pair passes whenever some θ beats θ = 0 among
         re-extractions). The candidate on the second third is the better of the Nelder-Mead refit and polon's own
         pair; it replaces the deployed metric only if Ĵ on the third third is strictly lower than the deployed one's.
Pipelines: fam (level / shrink only), d1, d12, d123, each fwd and exact, all "refit"; d1_keep (fwd, no refit); d1_ceil;
d1_nm; d1_nm_dep.

    python scripts/diag/dmm_dirs.py --side 3.up_proj.B --out <json>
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
from dmm_debiased import jx_low  # noqa: E402
from dmm_derived import NS, ROWS, Sketch, apply_c, fit_family, solve_c  # noqa: E402
from dmm_heldout import whiten  # noqa: E402
from dmm_residual import leftover_h, ref_frame, scale  # noqa: E402
from dmm_replay import due  # noqa: E402
from lora_playground import metric_conditions as mc  # noqa: E402
from lora_playground.warm_sketch import probe_columns, refresh  # noqa: E402

FAM = "/mnt/home/nghosh/lora/.claude/worktrees/agent-af15f5e73e5ddd6b3/results/family_cross_optimum"
SETS = {"fam": (), "d1": ("d1",), "d12": ("d1", "d2"), "d123": ("d1", "d2", "d3")}


def nm(fun, n):
    """Nelder-Mead from 0 on n steps; returns (x, f(0) - f(x))."""
    f0 = fun(np.zeros(n))
    res = minimize(fun, np.zeros(n), method="Nelder-Mead",
                   options=dict(initial_simplex=np.vstack([np.zeros(n), 0.5 * np.eye(n)]), xatol=0.02, fatol=1e-5,
                                maxfev=40 * n))
    return (res.x, f0 - res.fun) if res.fun < f0 else (np.zeros(n), 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="128,200,250,300")
    ap.add_argument("--min_upd", type=int, default=8)
    ap.add_argument("--delta", type=float, default=1e-8)
    ap.add_argument("--delta_t", type=float, default=1e-8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pipes", default="", help="comma list: run only these pipelines (a pipeline's result does not depend "
                    "on the others: the sketch and the nm refit have their own generators)")
    ap.add_argument("--dump_dir", default="", help="save (tau, D, per pipeline m, U, K as scored) at the report steps")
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
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sk = Sketch(d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 2), dev, U0, G0, "top")
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    one = torch.ones(d, device=dev)
    fam = {}
    for fn in (f"{a.side}.json", f"{a.side}_128_250.json"):
        fj = os.path.join(FAM, fn)
        if os.path.exists(fj):
            fam.update({x["step"]: x.get("opt_c") for x in json.load(open(fj))["rows"]})
    pipes = {}
    for nm_, dirs in SETS.items():
        for stat in ("fwd", "exact"):
            pipes[f"{nm_}_{stat}"] = dict(dirs=dirs, stat=stat, refit=True)
    pipes["d1_keep_fwd"] = dict(dirs=("d1",), stat="fwd", refit=False)
    pipes["d1_ceil"] = dict(dirs=("d1",), stat="ceil", refit=True)
    pipes["d1_nm"] = dict(dirs=("d1",), stat="nm", refit=True)
    pipes["d1_nm_dep"] = dict(dirs=("d1",), stat="nm", refit=True, dep=True)
    if a.pipes:
        pipes = {key: pipes[key] for key in a.pipes.split(",")}
    snap = {}
    for pp in pipes.values():
        pp.update(theta=np.zeros(len(pp["dirs"])), state=None, m=one.clone(), U=None, K=None, P=None, adopted=False)
    out = dict(side=a.side, d=d, k=k, seed=a.seed, rows=[], events=[])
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

    def mult(pp, th):
        if not pp["dirs"]:
            return one
        return torch.exp(pp["P"] @ torch.as_tensor(th, dtype=torch.float32, device=dev))

    def event(t, tag):
        """Level / shrink and Δθ of every pipeline on the statistics of its deployed metric since the last refresh."""
        us = [u for u in range(basis_step + 1, t + 1) if u % NS < 3]
        Tb, tau, Dp = coords()
        C4 = C5 = Zr = None
        if len(us) >= a.min_upd:
            wts = weights(t)
            s0 = sum(wts.values())
            om = torch.tensor([wts[u] for u in us], device=dev)
            Zr = torch.stack([rows[u - 1].float() / math.sqrt(r) for u in us]) * (tau * Dp).rsqrt()
        C4, C5 = target(T[4], tau, Dp, a.delta_t), target(T[5], tau, Dp, a.delta_t)
        for name, pp in pipes.items():
            U, K, m = pp["U"], pp["K"], pp["m"]
            log = dict(step=t, tag=tag, pipe=name, n_upd=len(us))
            if pp["stat"] == "ceil":
                continue
            if pp["stat"] == "nm":
                if Zr is None:
                    continue
                e0 = a.delta_t / Dp
                if len(us) >= 3 * a.min_upd:
                    parts = [list(range(i, len(us), 3)) for i in range(3)]
                    cache = {}

                    def cand(th):
                        key = round(float(th), 4)
                        if key not in cache:
                            mv = mult(pp, [key])
                            cache[key] = (mv,) + refit_at(snap["R0"], mv)
                        return cache[key]

                    def score(th, idx_fit, idx_eval, c=None):
                        """Ĵ on idx_eval of the refit at θ with the family (polon's Y, level, shrink) fitted on idx_fit
                        and chosen on parts[1]; returns (Ĵ, family state)."""
                        mv, Uc, Kc = cand(th) if c is None else c
                        ms_ = mv.rsqrt()
                        wa = mc.WindowStats(Zr[idx_fit] * ms_, om[idx_fit], s0, e0 / mv)
                        fr = {k_: v_.double() for k_, v_ in wa.frame(Uc).items()}
                        sts = [None] + [(fn_, solve_c(fr, mc.nested_families(Kc.double())[fn_])) for fn_ in ("level", "shrink")]
                        wb = mc.WindowStats(Zr[parts[1]] * ms_, om[parts[1]], s0, e0 / mv)
                        js = [wb.terms(*apply_c(st, Kc)[:1], Uc, apply_c(st, Kc)[1])["J"].item() for st in sts]
                        st = sts[int(np.argmin(js))]
                        if idx_eval is parts[1]:
                            return min(js), st
                        we = mc.WindowStats(Zr[idx_eval] * ms_, om[idx_eval], s0, e0 / mv)
                        w0_, w_, _ = apply_c(st, Kc)
                        return we.terms(w0_, Uc, w_)["J"].item(), st

                    th0 = float(pp["theta"][0])
                    dth, drop = nm(lambda x: score(th0 + float(x[0]), parts[0], parts[1])[0], 1)
                    if pp.get("dep"):
                        dep, own = (pp["m"], pp["U"], pp["K"]), (one, sk.U, sk.K)
                        th1 = th0 + float(dth[0])
                        j_new, to_own = score(th1, parts[0], parts[1])[0], False
                        j_own = score(None, parts[0], parts[1], own)[0]
                        if j_own <= j_new:                   # polon's own pair is always a candidate
                            j_new, to_own = j_own, True
                        j_dep = j_own if not pp["adopted"] else score(None, parts[0], parts[1], dep)[0]
                        drop = j_dep - j_new
                        moved = (pp["adopted"] if to_own else (not pp["adopted"] or abs(th1 - th0) > 0)) and drop > 0
                        chk = 0.0
                        if moved:
                            chk = score(None, parts[0], parts[2], dep)[0] - (score(None, parts[0], parts[2], own)[0] if to_own
                                                                             else score(th1, parts[0], parts[2])[0])
                        log.update(dtheta=dth.tolist(), drop=drop, check=chk, accept=bool(chk > 0), n_refits=len(cache),
                                   to="own" if to_own else th1)
                        if chk > 0 and to_own:
                            pp["theta"], pp["adopted"] = np.zeros(1), False
                            pp["m"], pp["U"], pp["K"] = own
                        elif chk > 0:
                            pp["theta"], pp["adopted"] = np.array([th1]), True
                            pp["m"], pp["U"], pp["K"] = cand(th1)
                    else:
                        chk = score(th0, parts[0], parts[2])[0] - score(th0 + float(dth[0]), parts[0], parts[2])[0] if drop > 0 else 0.0
                        log.update(dtheta=dth.tolist(), drop=drop, check=chk, accept=bool(chk > 0), n_refits=len(cache))
                        if chk > 0:
                            pp["theta"] = pp["theta"] + dth
                            pp["m"], pp["U"], pp["K"] = cand(th0 + float(dth[0]))
                U, K, m = pp["U"], pp["K"], pp["m"]
                pp["state"] = fit_family(Zr * m.rsqrt(), om, s0, e0 / m, U, K, log)
                log["theta"] = pp["theta"].tolist()
                log["family"] = None if pp["state"] is None else pp["state"][0]
                out["events"].append(log)
                continue
            if pp["stat"] == "fwd":
                if Zr is None:
                    continue
                ms = m.rsqrt()
                Zw, ew = Zr * ms, a.delta_t / (Dp * m)
                pp["state"] = fit_family(Zw, om, s0, ew, U, K, log)
                if pp["dirs"]:
                    w0, w, _ = apply_c(pp["state"], K)
                    ev, od = list(range(0, len(us), 2)), list(range(1, len(us), 2))

                    def jh(idx, th):
                        v = mult(pp, th).rsqrt()
                        return mc.WindowStats(Zw[idx] * v, om[idx], s0, ew * v * v).terms(w0, U, w)["J"].item()

                    dth, drop = nm(lambda th: jh(ev, th), len(pp["dirs"]))
                    chk = jh(od, np.zeros(len(dth))) - jh(od, dth) if drop > 0 else 0.0
                    log.update(dtheta=dth.tolist(), drop=drop, check=chk, accept=bool(chk > 0))
                    if chk > 0:
                        pp["theta"] = pp["theta"] + dth
                        pp["m"] = m * mult(pp, dth)
                        v = mult(pp, dth).rsqrt()
                        if pp["state"] is not None:
                            ws = mc.WindowStats(Zw * v, om, s0, ew * v * v)
                            fr = {key: val.double() for key, val in ws.frame(U).items()}
                            pp["state"] = (pp["state"][0], solve_c(fr, mc.nested_families(K.double())[pp["state"][0]]))
            else:
                def lvl(mv):
                    ms_ = mv.rsqrt()
                    fr = ref_frame(scale(C4, ms_), scale(C5, ms_), U)
                    best, bj = None, jx_low(scale(C4, ms_), scale(C5, ms_), U, K)
                    for fam_name in ("level", "shrink"):
                        st = (fam_name, solve_c(fr, mc.nested_families(K.double())[fam_name]))
                        j = jx_low(scale(C4, ms_), scale(C5, ms_), U, apply_c(st, K)[2])
                        if j < bj:
                            best, bj = st, j
                    return best
                pp["state"] = lvl(m)
                if pp["dirs"]:
                    Kf = apply_c(pp["state"], K)[2]

                    def jx(th):
                        v = (m * mult(pp, th)).rsqrt()
                        return jx_low(scale(C4, v), scale(C5, v), U, Kf)

                    dth, drop = nm(jx, len(pp["dirs"]))
                    log.update(dtheta=dth.tolist(), drop=drop)
                    pp["theta"] = pp["theta"] + dth
                    pp["m"] = m * mult(pp, dth)
                    pp["state"] = lvl(pp["m"])
            log["theta"] = pp["theta"].tolist()
            log["family"] = None if pp["state"] is None else pp["state"][0]
            out["events"].append(log)
        del C4, C5

    def refit_at(R0, mv):
        """One warm refit of the rank part of R0 (the running average as it stood at the refresh) in the coordinates
        D0 m, from polon's basis: independent of every row that arrived after the refresh."""
        Om = torch.cat([torch.linalg.qr(mv.sqrt().unsqueeze(1) * snap["U"]).Q,
                        probe_columns(d, p_, torch.Generator(device=dev).manual_seed(a.seed + 99), "rademacher",
                                      torch.float32, dev)], 1)
        Rm = scale(R0, mv.rsqrt())
        return refresh(Rm @ Om, Om, one, one, k, "top", cdiag=Rm.diagonal())

    def rebuild(t):
        """A refresh: direction vectors from the new sketch pair, the multiplier from the inherited θ, the rank part."""
        Tb, tau, Dp = coords()
        R0 = target(Tb, tau, Dp, a.delta)
        h = leftover_h(R0, sk.U)
        lev = sk.U.square().sum(1)
        vecs = {"d1": h.log(), "d2": (1.0 - lev).clamp_min(1e-6).log(), "d3": Dp.log()}
        vecs = {key: v - v.mean() for key, v in vecs.items()}
        snap["R0"], snap["U"] = R0, sk.U
        for name, pp in pipes.items():
            pp["P"] = torch.stack([vecs[x] for x in pp["dirs"]], 1) if pp["dirs"] else None
            if pp["stat"] == "ceil":        # the one-direction ceiling: θ on a grid with the refit INSIDE the objective,
                C4, C5 = target(T[4], tau, Dp, a.delta_t), target(T[5], tau, Dp, a.delta_t)     # held-out statistics
                best = None
                for th in np.arange(-3.0, 3.01, 0.25) if t >= 100 else [0.0]:
                    mv = mult(pp, [th])
                    Om = torch.cat([torch.linalg.qr(mv.sqrt().unsqueeze(1) * sk.U).Q,
                                    probe_columns(d, p_, torch.Generator(device=dev).manual_seed(a.seed + 99), "rademacher",
                                                  torch.float32, dev)], 1)
                    Rm = scale(R0, mv.rsqrt())
                    try:
                        Uc, Kc = refresh(Rm @ Om, Om, one, one, k, "top", cdiag=Rm.diagonal())
                    except torch.linalg.LinAlgError:
                        continue
                    ms_ = mv.rsqrt()
                    C4m, C5m = scale(C4, ms_), scale(C5, ms_)
                    fr = ref_frame(C4m, C5m, Uc)
                    for fam_name in (None, "level", "shrink"):
                        st = None if fam_name is None else (fam_name, solve_c(fr, mc.nested_families(Kc.double())[fam_name]))
                        j = jx_low(C4m, C5m, Uc, apply_c(st, Kc)[2])
                        if best is None or j < best[0]:
                            best = (j, th, mv.clone(), Uc, Kc, st)
                    del C4m, C5m
                _, th, pp["m"], pp["U"], pp["K"], pp["state"] = best
                pp["theta"] = np.array([th])
                del C4, C5
                continue
            pp["m"] = mult(pp, pp["theta"]).clone()
            if pp["stat"] == "nm":
                use = pp["adopted"] if pp.get("dep") else abs(pp["theta"][0]) > 0
                pp["U"], pp["K"] = refit_at(R0, pp["m"]) if use else (sk.U, sk.K)
                continue
            if pp["refit"] and pp["dirs"] and np.abs(pp["theta"]).max() > 0:
                Om = torch.cat([torch.linalg.qr(pp["m"].sqrt().unsqueeze(1) * sk.U).Q,
                                probe_columns(d, p_, gen, "rademacher", torch.float32, dev)], 1)
                Rm = scale(R0, pp["m"].rsqrt())
                pp["U"], pp["K"] = refresh(Rm @ Om, Om, one, one, k, "top", cdiag=Rm.diagonal())
            else:
                pp["U"], pp["K"] = sk.U, sk.K
        return {key: v.std().item() for key, v in vecs.items()}

    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s < 3:
            sk.observe(Z, t, cb)
        fresh = False
        if due(t, every, warm) and sk.seen:
            if basis_step is not None and t <= steps[-1]:
                event(t, "closing")
            sk.refresh(raws[t - 1], t)
            if 32 <= t <= steps[-1]:
                dstd = rebuild(t)
                basis_step, fresh = t, True
        if t not in steps or basis_step is None:
            continue
        if not fresh:
            event(t, "forward")
        Tb, tau, Dp = coords()
        C4, C5 = target(T[4], tau, Dp, a.delta_t), target(T[5], tau, Dp, a.delta_t)
        row = dict(step=t, fresh=fresh, J={"polon": jx_low(C4, C5, sk.U, sk.K)}, theta={}, family={}, dir_std=dstd,
                   family_best=fam.get(t))
        for name, pp in pipes.items():
            ms = pp["m"].rsqrt()
            row["J"][name] = jx_low(scale(C4, ms), scale(C5, ms), pp["U"], apply_c(pp["state"], pp["K"])[2])
            row["theta"][name] = pp["theta"].tolist()
            row["family"][name] = None if pp["state"] is None else pp["state"][0]
        if a.dump_dir:
            os.makedirs(a.dump_dir, exist_ok=True)
            cands = {"polon": dict(m=one.cpu(), U=sk.U.cpu(), K=sk.K.cpu(), J=row["J"]["polon"])}
            for name, pp in pipes.items():
                cands[name] = dict(m=pp["m"].cpu(), U=pp["U"].cpu(), K=apply_c(pp["state"], pp["K"])[2].cpu(), J=row["J"][name],
                                   theta=pp["theta"].tolist(), family=row["family"][name])
            torch.save(dict(side=a.side, step=t, tau=tau.item(), D=Dp.cpu(), delta_t=a.delta_t, cands=cands,
                            note="X = (D m)^-1/2 (I + U diag(1/K - 1) Uᵀ) (D m)^-1/2 in units of T / tau; streams 0-2 only"),
                       os.path.join(a.dump_dir, f"{a.side}_step{t}.pt"))
        out["rows"].append(row)
        print(f"step {t} done at {time.time() - t0:.0f}s", flush=True)
        del C4, C5
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    if a.pipes:
        print(f"DMM_DIRS_OK {a.side} wall {out['wall_s']:.0f}s (pipes {a.pipes})", flush=True)
        return
    F = lambda v: "    -" if v is None else f"{v:5.3f}"
    names = ["polon"] + list(pipes)
    print(f"## {a.side} d={d} k={k} seed={a.seed}")
    print(" step | " + " ".join(f"{c:>11s}" for c in names) + " | family best | θ: d1_fwd d1_exact | d123_fwd | d123_exact")
    for x in out["rows"]:
        th = x["theta"]
        print(f" {x['step']:4d}{'f' if x['fresh'] else ' '}| " + " ".join(f"{F(x['J'][c]):>11s}" for c in names) + f" | {F(x['family_best'])} | "
              + f"{th['d1_fwd'][0]:+.2f} {th['d1_exact'][0]:+.2f} ceil {th['d1_ceil'][0]:+.2f} nm {th['d1_nm'][0]:+.2f} dep {th['d1_nm_dep'][0]:+.2f} | " + " ".join(f"{v:+.2f}" for v in th["d123_fwd"]) + " | "
              + " ".join(f"{v:+.2f}" for v in th["d123_exact"]))
    print(f"DMM_DIRS_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

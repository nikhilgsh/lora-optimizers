"""The non-myopic step along d1 = log h with the acceptance against the deployed metric (dmm_dirs.py, pipeline
d1_nm_dep) under a SHORT refresh interval: every `--every` steps polon's sketch is refreshed and the rank part is
re-extracted from the running average at the carried θ. θ is refitted before each refresh on a sliding window: the
updates since the latest stored snapshot s that has at least 3 * min_upd fit-stream updates after it. Candidates are
the re-extraction of the running average AS IT STOOD AT s in the coordinates D0 exp(θ d1(s)) (Nelder-Mead from the
carried θ) and polon's own pair as of s; three-way split of the window (family fit / choice / acceptance); the reference
of the acceptance is what the carried state would deploy on s (the re-extraction at the carried θ if one is adopted,
polon's own pair otherwise). Same yardstick as dmm_dirs.py (J× on streams 4, 5, sketch on streams 0-2).

At every refresh step in [--score_from, --score_to] (all are fresh steps) the output has J× of polon, of polon's pair
with the fitted level / shrink ("fam"), of the deployed metric ("dep"), and the held-out optimum over θ on a grid with
the re-extraction inside and the same inherited family state (θ*, J*): dep - J* is the fresh-step discrepancy.

    python scripts/diag/dmm_dirs_sliding.py --side 3.down_proj.A --every 25 --out <json>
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
from dmm_residual import leftover_h, scale  # noqa: E402
from dmm_replay import due  # noqa: E402
from lora_playground import metric_conditions as mc  # noqa: E402
from lora_playground.warm_sketch import probe_columns, refresh  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--min_upd", type=int, default=8)
    ap.add_argument("--start", type=int, default=32)
    ap.add_argument("--score_from", type=int, default=100)
    ap.add_argument("--score_to", type=int, default=300)
    ap.add_argument("--delta", type=float, default=1e-8)
    ap.add_argument("--delta_t", type=float, default=1e-8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--accept", default="gt0", choices=("gt0", "se"),
                    help="gt0: improvement on the acceptance third > 0; se: > its own jackknife standard error")
    ap.add_argument("--age_matched", type=int, default=0, help="number of past snapshots in the age-matched curve (0: off)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb = f["curvature_beta"]
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sk = Sketch(d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 2), dev, U0, G0, "top")
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    one = torch.ones(d, device=dev)
    hist = []                                                    # stored snapshots: dict(t, R0, U, K, P)
    st = dict(theta=0.0, adopted=False, state=None, fam=None, m=one, U=None, K=None)
    out = dict(side=a.side, d=d, k=k, seed=a.seed, every=a.every, rows=[], events=[])
    grid = [round(float(x), 2) for x in np.arange(-2.0, 2.01, 0.5)]

    def coords():
        Tb = sum(T[:3]) / 3
        tau = Tb.diagonal().amax()
        return Tb, tau, Tb.diagonal() / tau + a.delta

    def target(Tm, tau, Dp, dt):
        M = mc.sym(Tm / tau)
        M.diagonal().add_(dt)
        return whiten(M, Dp)

    def weights(t):
        age, wts = {s_: 0 for s_ in range(3)}, {}
        for u in range(t, 0, -1):
            if u % NS < 3:
                wts[u] = (1.0 - b) * b ** age[u % NS] / 3
                age[u % NS] += 1
        return wts

    def refit(R0, U, mv):
        Om = torch.cat([torch.linalg.qr(mv.sqrt().unsqueeze(1) * U).Q,
                        probe_columns(d, p_, torch.Generator(device=dev).manual_seed(a.seed + 99), "rademacher",
                                      torch.float32, dev)], 1)
        Rm = scale(R0, mv.rsqrt())
        return refresh(Rm @ Om, Om, one, one, k, "top", cdiag=Rm.diagonal())

    def event(t):
        """θ and the own-pair / re-extraction choice on the sliding window; returns nothing, updates st."""
        ok = [s for s in hist if len([u for u in range(s["t"] + 1, t + 1) if u % NS < 3]) >= 3 * a.min_upd]
        if not ok:
            return
        s = ok[-1]
        us = [u for u in range(s["t"] + 1, t + 1) if u % NS < 3]
        Tb, tau, Dp = coords()
        wts = weights(t)
        s0 = sum(wts.values())
        om = torch.tensor([wts[u] for u in us], device=dev)
        Zr = torch.stack([rows[u - 1].float() / math.sqrt(r) for u in us]) * (tau * Dp).rsqrt()
        e0 = a.delta_t / Dp
        parts = [list(range(i, len(us), 3)) for i in range(3)]
        cache = {}

        def cand(th):
            key = round(float(th), 4)
            if key not in cache:
                mv = torch.exp(s["P"] * key)
                cache[key] = (mv,) + tuple(refit(s["R0"], s["U"], mv))
            return cache[key]

        def score(c, idx_eval):
            mv, Uc, Kc = c
            ms_ = mv.rsqrt()
            wa = mc.WindowStats(Zr[parts[0]] * ms_, om[parts[0]], s0, e0 / mv)
            fr = {k_: v_.double() for k_, v_ in wa.frame(Uc).items()}
            sts = [None] + [(fn_, solve_c(fr, mc.nested_families(Kc.double())[fn_])) for fn_ in ("level", "shrink")]
            wb = mc.WindowStats(Zr[parts[1]] * ms_, om[parts[1]], s0, e0 / mv)
            js = [wb.terms(*apply_c(x, Kc)[:1], Uc, apply_c(x, Kc)[1])["J"].item() for x in sts]
            if idx_eval is parts[1]:
                return min(js)
            w0_, w_, _ = apply_c(sts[int(np.argmin(js))], Kc)
            return mc.WindowStats(Zr[idx_eval] * ms_, om[idx_eval], s0, e0 / mv).terms(w0_, Uc, w_)["J"].item()

        th0 = st["theta"]
        res = minimize(lambda x: score(cand(th0 + float(x[0])), parts[1]), np.zeros(1), method="Nelder-Mead",
                       options=dict(initial_simplex=np.array([[0.0], [0.5]]), xatol=0.02, fatol=1e-5, maxfev=40))
        th1 = th0 + float(res.x[0])
        if score(cand(th0), parts[1]) <= res.fun:
            th1 = th0
        own = (one, s["U"], s["K"])
        dep = cand(th0) if st["adopted"] else own
        j_new, j_own = score(cand(th1), parts[1]), score(own, parts[1])
        to_own = j_own <= j_new                                   # polon's own pair is always a candidate; ties to it
        j_new = min(j_new, j_own)
        j_dep = score(dep, parts[1])
        same = (to_own and not st["adopted"]) or (not to_own and st["adopted"] and th1 == th0)
        chk, se = 0.0, 0.0
        if not same and j_dep - j_new > 0:
            new = own if to_own else cand(th1)
            chk = score(dep, parts[2]) - score(new, parts[2])
            if a.accept == "se":                      # paired delete-one-update jackknife s.e. of the improvement
                loo = np.array([score(dep, parts[2][:i] + parts[2][i + 1:]) - score(new, parts[2][:i] + parts[2][i + 1:])
                                for i in range(len(parts[2]))])
                se = float(np.sqrt((len(loo) - 1) / len(loo) * ((loo - loo.mean()) ** 2).sum()))
        log = dict(step=t, snapshot=s["t"], n_upd=len(us), frm=th0 if st["adopted"] else "own", to="own" if to_own else th1,
                   drop=j_dep - j_new, check=chk, se=se, accept=bool(chk > se), n_refits=len(cache))
        if chk > se:
            st["adopted"], st["theta"] = (False, 0.0) if to_own else (True, th1)
        mv, Uc, Kc = cand(st["theta"]) if st["adopted"] else own
        st["state"] = fit_family(Zr * mv.rsqrt(), om, s0, e0 / mv, Uc, Kc, {})
        st["fam"] = fit_family(Zr, om, s0, e0, s["U"], s["K"], {})
        out["events"].append(log)

    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s_ = t % NS
        T[s_].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s_ < 3:
            sk.observe(Z, t, cb)
        if not (due(t, a.every, True) and sk.seen) or t > a.score_to:
            continue
        if t >= a.start:
            event(t)
        sk.refresh(raws[t - 1], t)
        if t < a.start:
            continue
        Tb, tau, Dp = coords()
        R0 = target(Tb, tau, Dp, a.delta)
        h = leftover_h(R0, sk.U).log()
        snap = dict(t=t, R0=R0, U=sk.U, K=sk.K, P=h - h.mean())
        hist.append(snap)
        while hist[0]["t"] < t - (6 * a.min_upd + 2 * a.every + 12):
            hist.pop(0)
        st["m"] = torch.exp(snap["P"] * st["theta"]) if st["adopted"] else one
        st["U"], st["K"] = refit(R0, sk.U, st["m"]) if st["adopted"] else (sk.U, sk.K)
        if t < a.score_from:
            continue
        C4, C5 = target(T[4], tau, Dp, a.delta_t), target(T[5], tau, Dp, a.delta_t)
        row = dict(step=t, theta=st["theta"], adopted=st["adopted"], polon=jx_low(C4, C5, sk.U, sk.K),
                   fam=jx_low(C4, C5, sk.U, apply_c(st["fam"], sk.K)[2]),
                   dep=jx_low(C4, C5, st["U"], apply_c(st["state"], st["K"])[2], m=st["m"]), curve=[])
        for th in grid:
            mv = torch.exp(snap["P"] * th)
            try:
                Uc, Kc = refit(R0, sk.U, mv)
                row["curve"].append(jx_low(C4, C5, Uc, apply_c(st["state"], Kc)[2], m=mv))
            except torch.linalg.LinAlgError:
                row["curve"].append(None)
        v = [math.inf if x is None or not math.isfinite(x) else x for x in row["curve"]]
        row["theta_star"], row["j_star"], row["j_refit0"] = grid[int(np.argmin(v))], min(v), v[grid.index(0.0)]
        if a.age_matched and len(hist) >= a.age_matched + 1:
            # the forward estimate on the ages at which a re-extraction is USED: each of the last few snapshots scored
            # on the updates between it and the next refresh only (polon's Y on the re-extracted pair), averaged
            wts = weights(t)
            s0 = sum(wts.values())
            e0 = a.delta_t / Dp
            acc, ng = np.zeros(len(grid)), 0
            for j in range(len(hist) - 1 - a.age_matched, len(hist) - 1):
                s, nxt = hist[j], hist[j + 1]["t"]
                us = [u for u in range(s["t"] + 1, nxt + 1) if u % NS < 3]
                if len(us) < 2:
                    continue
                om = torch.tensor([wts[u] for u in us], device=dev)
                Zr = torch.stack([rows[u - 1].float() / math.sqrt(r) for u in us]) * (tau * Dp).rsqrt()
                for gi, th in enumerate(grid):
                    mv = torch.exp(s["P"] * th)
                    Uc, Kc = refit(s["R0"], s["U"], mv)
                    w0_, w_, _ = apply_c(None, Kc)
                    acc[gi] += mc.WindowStats(Zr * mv.rsqrt(), om, s0, e0 / mv).terms(w0_, Uc, w_)["J"].item()
                ng += 1
            if ng:
                row["age_matched"] = (acc / ng).tolist()
                row["theta_age_matched"] = grid[int(np.argmin(acc))]
        out["rows"].append(row)
        del C4, C5
        print(f"[{time.time() - t0:.0f}s] step {t} polon {row['polon']:.4f} fam {row['fam']:.4f} dep {row['dep']:.4f} "
              f"θ {row['theta']:+.2f} adopted {row['adopted']} | refit(0) {row['j_refit0']:.4f} θ* {row['theta_star']:+.2f} "
              f"J* {row['j_star']:.4f} dep-J* {row['dep'] - row['j_star']:+.4f} dep-polon {row['dep'] - row['polon']:+.4f}"
              + (f" | age-matched Ĵ argmin {row['theta_age_matched']:+.2f} curve-min(0) "
                 + " ".join(f"{x - row['age_matched'][grid.index(0.0)]:+.4f}" for x in row["age_matched"]) if "age_matched" in row else ""), flush=True)
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for e in out["events"]:
        print("EV", {k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in e.items()})
    print(f"DMM_DIRS_SLIDING_OK {a.side} every {a.every} seed {a.seed} rows {len(out['rows'])} wall {out['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

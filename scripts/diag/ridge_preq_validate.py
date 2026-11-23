"""Offline score of the shipped prequential ridge selector (lowrank_floor_ref="prequential", optim.py _pq_select) on the
12-setting validation set (delta_likelihood.py ridge -> results/damping_rescore/delta_robust_ridge.json).

The validation set stores, per pair side, the pooled held-out J(c) = log det(M0 + cI) + d log(tr((M0 + cI)⁻¹ H)/d) on a
quarter-decade grid c = g·λ_max(M0), g ∈ 1e-8..1, and the grid argmin c* (c_star_edge: argmin at a grid end, so c* is a
bound only). The deployed rule is one Newton step in x = log c per refresh from the window's exact J_x, J_xx at c0,
clipped to ±1 decade, J_xx <= 0 -> 1-decade step downhill, c >= c_num = 4 eps32. Offline it is simulated with J_x, J_xx
from a natural cubic spline of the stored J in x (the per-window H is not stored, so every window sees the pooled
50-step H: no window noise). `spline_check` measures the spline's error against the exact Newton (dense spectrum) on
the step-1125 gather (scripts/diag/ridge_preq_gather.py output).

Regret: ½(J(c_w) - J*) nats per row, J* the spline minimum on the grid. One-sided on lower-edge sides: c_w at or below
the grid's lower end scores 0 (the true c* is below the grid; J there is unmeasured), above it scores against the
grid minimum. Within ¼ decade: |log10(c_w/c*_r)| <= 1/4, or c_w <= c*_r·10^¼ on lower-edge sides, c*_r = max(c*, c_num) (the
optimum the floor can reach; on most lower-edge sides c* < c_num and the floor's cost is in the regret).

Usage:
  python scripts/diag/ridge_preq_validate.py score --out results/damping_rescore/ridge_validate_score.json
  python scripts/diag/ridge_preq_validate.py spline_check --gather /mnt/ceph/users/$USER/ridge_preq/H_1125.pt \
      --out results/damping_rescore/ridge_validate_spline_check.json
  python scripts/diag/ridge_preq_validate.py blocks --ckpt <qwen step-281 ckpt> \
      --preq results/damping_rescore/delta_robust_preq_qwen15_s281.json --out results/damping_rescore/ridge_validate_qwen281.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from scipy.interpolate import CubicSpline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers

LN10 = math.log(10.0)
CNUM = 4.0 * 1.1920928955078125e-07      # LowRankCurvatureWhitenLoRA.PQ_NUM_ULPS * eps32
MAX_STEP = LN10                          # LowRankCurvatureWhitenLoRA.PQ_MAX_STEP
N_WIN = 6
STARTS = {"cnum": CNUM, "c1e-4": 1e-4}
GRID = [10 ** (e / 4) for e in range(-32, 1)]


def newton_step(c0, Jx, Jxx):
    """_pq_select's update given J_x, J_xx in x = log c at c0."""
    dx = -Jx / Jxx if Jxx > 0 else -math.copysign(MAX_STEP, Jx)
    dx = max(-MAX_STEP, min(MAX_STEP, dx))
    return max(math.exp(math.log(c0) + dx), CNUM)


class SplineJ:
    def __init__(self, c_grid, J, edge_lo):
        self.x = np.log(np.asarray(c_grid))
        self.J = np.asarray(J)
        self.s = CubicSpline(self.x, self.J, bc_type="natural")
        xf = np.linspace(self.x[0], self.x[-1], 4000)
        jf = self.s(xf)
        k = int(jf.argmin())
        self.xstar, self.Jstar = float(xf[k]), float(min(jf[k], self.J.min()))
        self.edge_lo = edge_lo
        self.clamped = 0

    def derivs(self, c):
        x = math.log(c)
        if x < self.x[0] or x > self.x[-1]:
            self.clamped += 1
            x = min(max(x, self.x[0]), self.x[-1])
        return float(self.s(x, 1)), float(self.s(x, 2))

    def regret(self, c):
        x = math.log(c)
        if x <= self.x[0] and self.edge_lo:
            return 0.0
        x = min(max(x, self.x[0]), self.x[-1])
        return max(0.0, 0.5 * (float(self.s(x)) - self.Jstar))

    def within(self, c):
        """Within ¼ decade of the optimum the floor c >= c_num can reach, max(c*, c_num)."""
        dl = (math.log(c) - max(self.xstar, math.log(CNUM))) / LN10
        return dl <= 0.25 if self.edge_lo else abs(dl) <= 0.25

    def n_local_min(self):
        J = self.J
        return int(sum(J[i] < J[i - 1] and J[i] < J[i + 1] for i in range(1, len(J) - 1)) + (J[0] < J[1]))


def simulate(sp, c_start):
    c, traj = c_start, [c_start]
    for _ in range(N_WIN):
        c = newton_step(c, *sp.derivs(c))
        traj.append(c)
    return traj


def cmd_score(a):
    d = json.load(open(a.ridge))
    out = {}
    for setting, v in d.items():
        rows = []
        for s in v["sides"]:
            edge_lo = bool(s["c_star_edge"]) and s["c_over_lmax_star"] < 0.5
            assert not (s["c_star_edge"] and not edge_lo), "upper-edge side: scoring not implemented"
            sp = SplineJ(s["c_grid"], s["J_c"], edge_lo)
            r = dict(blk=f"L{s['layer']}.{s['module']}.{s['side']}", c_star=math.exp(sp.xstar), edge=edge_lo,
                     gain_over_iso_nats=0.5 * (s["iso_J"] - sp.Jstar))
            for sn, c0 in STARTS.items():
                tr = simulate(sp, c0)
                r[sn] = dict(traj=tr, regret=[sp.regret(c) for c in tr], within=[sp.within(c) for c in tr])
            r["spline_clamped_evals"] = sp.clamped
            r["n_local_min_grid"] = sp.n_local_min()
            rows.append(r)
        summ = {}
        for sn in STARTS:
            R = np.array([r[sn]["regret"] for r in rows])          # sides x (N_WIN + 1)
            W = np.array([r[sn]["within"] for r in rows])
            wi = int(R[:, 1:].max(1).argmax())
            summ[sn] = dict(median_regret=np.median(R, 0).tolist(), max_regret=R.max(0).tolist(),
                            n_within=W.sum(0).tolist(), n=len(rows),
                            worst_transient=float(R[:, 1:].max()), worst_transient_blk=rows[wi]["blk"],
                            worst_transient_window=int(R[wi, 1:].argmax()) + 1,
                            worst_transient_frac_of_gain=float(R[wi, 1:].max() / max(rows[wi]["gain_over_iso_nats"], 1e-30)),
                            mean_regret_w5=float(R[:, 5].mean()),
                            stuck_w6=[r["blk"] for r in rows if r[sn]["regret"][-1] > 0.1 and not r[sn]["within"][-1]])
        out[setting] = dict(step=v["step"], precond=v["precond"], n_edge=sum(r["edge"] for r in rows), summary=summ,
                            rows=rows)
        for sn in STARTS:
            m = summ[sn]
            print(f"{setting:48s} {sn:6s} med {' '.join(f'{x:.1e}' for x in m['median_regret'][1:])} | "
                  f"max {' '.join(f'{x:.1e}' for x in m['max_regret'][1:])} | within {m['n_within'][1:]} /{m['n']} | "
                  f"worst {m['worst_transient']:.2f} {m['worst_transient_blk']} w{m['worst_transient_window']} | stuck {m['stuck_w6']}",
                  flush=True)
    json.dump(dict(def_=__doc__.split("Usage")[0], starts=STARTS, n_windows=N_WIN, settings=out), open(a.out, "w"),
              indent=1)


def cmd_spline_check(a):
    """Exact Newton (dense spectrum of M0, pooled H) vs spline Newton on the exact J sampled at the validation grid."""
    from metric_vs_truth import applied_form, used_dense
    g = torch.load(a.gather, weights_only=False)
    meta = g["meta"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for key in sorted(g["stored"].keys(), key=lambda k: (int(k.split("|")[0]), k.split("|")[1])):
        i, side = int(key.split("|")[0]), key.split("|")[1]
        D, U, K = g["stored"][key]
        D0 = (D.double() - meta["delta"]).clamp_min(0).to(dev)
        if U is not None:
            Up, Kp = applied_form(U.to(dev), K.to(dev))
            M0 = used_dense(D0, Up, Kp)
        else:
            M0 = torch.diag(D0)
        mu, V = torch.linalg.eigh(0.5 * (M0 + M0.T))
        del M0
        mu = mu.clamp_min(0)
        H = sum(g["H"][f"{i}|{side}|{h}"].to(dev).double() for h in (0, 1))
        av = ((H @ V) * V).sum(0).clamp_min(0)
        del V, H
        d, lmax = mu.shape[0], mu[-1].item()

        def J(c):
            return torch.log(mu + c).sum().item() + d * math.log((av / (mu + c)).sum().item() / d)

        def exact_derivs(c0):
            y = 1.0 / (mu + c0)
            T, T1, T2 = (av * y).sum().item(), -(av * y * y).sum().item(), 2 * (av * y ** 3).sum().item()
            l1, l2 = y.sum().item(), -(y * y).sum().item()
            gg = l1 + d * T1 / T
            gp = l2 + d * (T2 / T - (T1 / T) ** 2)
            return c0 * gg, c0 * gg + c0 * c0 * gp
        cg = [x * lmax for x in GRID]
        Jg = [J(c) for c in cg]
        k = min(range(len(Jg)), key=Jg.__getitem__)
        sp = SplineJ(cg, Jg, edge_lo=(k == 0))
        r = dict(key=key, lmax=lmax, edge=k == 0)
        for sn, c0 in STARTS.items():
            ce, tre = c0, [c0]
            for _ in range(N_WIN):
                ce = newton_step(ce, *exact_derivs(ce))
                tre.append(ce)
            trs = simulate(sp, c0)
            r[sn] = dict(exact=tre, spline=trs, max_abs_dlog10=max(abs(math.log10(x / y)) for x, y in zip(tre, trs)),
                         regret_exact=[sp.regret(c) for c in tre], regret_spline=[sp.regret(c) for c in trs])
        rows.append(r)
        print(json.dumps({"key": key, **{sn: dict(dlog10=round(r[sn]["max_abs_dlog10"], 3),
                                                  rex=f"{r[sn]['regret_exact'][5]:.1e}",
                                                  rsp=f"{r[sn]['regret_spline'][5]:.1e}") for sn in STARTS}}), flush=True)
    json.dump(dict(gather=a.gather, rows=rows), open(a.out, "w"), indent=1)


def cmd_blocks(a):
    """Stored metric vs identity vs prequential M0 + cI on one setting's preq rows (pooled H), plus the stored K."""
    from dside_kl_fit import load_frozen
    from metric_vs_truth import used_state
    d = json.load(open(a.preq))
    rr = json.load(open(a.ridge))[os.path.basename(a.preq)]
    sides = {(s["layer"], s["module"], s["side"]): s for s in rr["sides"]}
    ix16 = min(range(len(GRID)), key=lambda j: abs(math.log(GRID[j] / 1e-4)))
    kinfo = {}
    if a.ckpt:
        layers = sorted({r["layer"] for r in d["rows"]})
        fz = load_frozen(a.ckpt, layers, torch.device(a.device), allow_product=True)
        used = used_state(fz["opt"], fz["idx"])
        for i in fz["idx"]:
            L, mod, _ = fz["names"][i]
            for sd in "AB":
                U, K = used[(i, sd)][1], used[(i, sd)][2]
                if K is not None:
                    Kd = K.double()
                    kinfo[(L, mod, sd)] = dict(k=int(Kd.numel()), K_min=Kd.min().item(),
                                               n_K_at_clamp=int((Kd <= 1.0000001e-8).sum()),
                                               n_K_le_1em6=int((Kd <= 1e-6).sum()), nref=int(used[(i, sd)][3]))
        del fz
    out = []
    for r in d["rows"]:
        key = (r["layer"], r["module"], r["side"])
        s = sides[key]
        sp = SplineJ(s["c_grid"], s["J_c"], bool(s["c_star_edge"]))
        J_stored = r["relD"]["J"][ix16]      # relD at the stored δ = the stored metric (delta_likelihood.curves)
        row = dict(blk=f"L{key[0]}.{key[1]}.{key[2]}", iso_J=r["iso_J"], J_stored=J_stored,
                   stored_minus_iso_halfJ=0.5 * (J_stored - r["iso_J"]),
                   stored_minus_iso_J=J_stored - r["iso_J"], c_star=math.exp(sp.xstar),
                   Jstar_ridge_minus_iso_halfJ=0.5 * (sp.Jstar - r["iso_J"]), **kinfo.get(key, {}))
        for sn, c0 in STARTS.items():
            tr = simulate(sp, c0)
            row[sn] = dict(traj=tr, J_minus_iso_halfJ=[0.5 * (float(sp.s(min(max(math.log(c), sp.x[0]), sp.x[-1])))
                                                              - r["iso_J"]) for c in tr])
        out.append(row)
    out.sort(key=lambda x: -x["stored_minus_iso_halfJ"])
    for x in out[:a.top]:
        print(f"{x['blk']:20s} stored-iso ½ΔJ={x['stored_minus_iso_halfJ']:9.1f} (ΔJ {x['stored_minus_iso_J']:9.1f}) "
              f"ridge*-iso={x['Jstar_ridge_minus_iso_halfJ']:9.1f} c*={x['c_star']:.1e} | "
              + " ".join(f"{sn}: w1 {x[sn]['J_minus_iso_halfJ'][1]:8.1f} w5 {x[sn]['J_minus_iso_halfJ'][5]:8.1f} "
                         f"c5={x[sn]['traj'][5]:.1e}" for sn in STARTS)
              + f" | K_min={x.get('K_min', float('nan')):.2e} at_clamp={x.get('n_K_at_clamp')}/{x.get('k')}", flush=True)
    json.dump(dict(preq=a.preq, ckpt=a.ckpt, note="½ΔJ = nats per row; negative = better than identity", rows=out),
              open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("score"); p.add_argument("--ridge", default="results/damping_rescore/delta_robust_ridge.json")
    p.add_argument("--out", required=True); p.set_defaults(f=cmd_score)
    p = sp.add_parser("spline_check"); p.add_argument("--gather", required=True); p.add_argument("--out", required=True)
    p.set_defaults(f=cmd_spline_check)
    p = sp.add_parser("blocks"); p.add_argument("--preq", required=True); p.add_argument("--ckpt", default="")
    p.add_argument("--ridge", default="results/damping_rescore/delta_robust_ridge.json")
    p.add_argument("--device", default="cuda"); p.add_argument("--top", type=int, default=10)
    p.add_argument("--out", required=True); p.set_defaults(f=cmd_blocks)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()

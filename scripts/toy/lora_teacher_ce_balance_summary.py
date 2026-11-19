"""Read-out of the balance-probe runs of the CE LoRA toy (sweep G setting m=128 a=1.5 beta=0.15 N=144000, linear decay,
eager, seed 0; cells results/lora_teacher_ce/balance_cells.jsonl, runs balance_runs.jsonl; probe
lora_playground/balance_probe.py, every T/100 steps).

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_balance_summary.py > results/lora_teacher_ce/balance_probe_summary.txt
"""
import json
import math
import os

import numpy as np

RES = "results/lora_teacher_ce"
RUNS = os.path.join(RES, "balance_runs.jsonl")
G_RUNS = os.path.join(RES, "radius_runs_G.jsonl")
ARMS = ("muon_f", "muon_mfro", "dimuon", "dimuon_mfro", "nys", "nys_mfro")
BS = (16, 128)
TRAJ = ("rel_delta1", "tr_delta1_rel", "gram_imb", "fro_imb", "comm_ratio", "ov_4", "dir_cos_median",
        "offdiag_r_A", "offdiag_d_A", "offdiag_r_B", "offdiag_d_B", "leak_d_A", "leak_d_B", "recon_cos_A",
        "recon_cos_B", "polar_align_A_median", "polar_align_B_median", "rot_cos_A", "rot_comm_A", "rot_cos_B",
        "rot_comm_B", "gain_corr_A", "gain_slope_A", "gain_corr_B", "gain_slope_B", "gain_corr_diff",
        "gain_slope_diff", "merged_over_lr")
MIS = ("mis_mean", "mis_sd", "mis_scalar", "mis_r_mean", "mis_d_mean", "mis_r_sd", "mis_d_sd", "mis_r_share",
       "mis_d_share", "sd_lnl_A", "sd_lnrho_A", "sd_lnl_B", "sd_lnrho_B")

DEFS = """# Definitions (lora_playground/balance_probe.py module docstring; per LoRA module m1 = d_in->d_h, m2 = d_h->V; r = 16).
#   Delta_1 = (AA^T)^1/2 - (B^TB)^1/2 (r x r). rel_delta1 = ||Delta_1||_F/(||A||_F+||B||_F); tr_delta1_rel =
#   (||A||_*-||B||_*)/(||A||_*+||B||_*); gram_imb = ||AA^T-B^TB||_F/(||AA^T||_F+||B^TB||_F); fro_imb =
#   (||A||_F^2-||B||_F^2)/(||A||_F^2+||B||_F^2).
#   comm_ratio = ||[AA^T,B^TB]||_F / same with B^TB Haar-rotated (1 = no alignment, 0 = commuting); ov_4 = top-4
#   eigvector overlap of AA^T and B^TB (random 0.25); dir_cos_median = median_i cos(A v_i, B^T u_i), W = U S V^T.
#   Aligned basis: O = polar(AV + B^TU). Gains g_{A,i} = o_i^T dA v_i, g_{B,i} = u_i^T dB o_i; predicted
#   pred_{A,i} = ||dA||_F l_{A,i} rho_{A,i}/||L_A Phi(Z_A) R_A||_F (l = o^T L_A o r side, rho = v^T R_A v d side; B:
#   l_B = u^T L_B u d side, rho_B = o^T R_B o r side). gain_corr / gain_slope = Pearson corr / OLS slope through 0
#   of g on pred over the 16 directions (diff: g_A-g_B on pred_A-pred_B). offdiag_{r,d}_{A,B} = off-diagonal Frobenius
#   fraction of the conditioner in the aligned basis; leak = d-side mass leaving span(V) / span(U).
#   recon_cos = cos(-dA, L Phi(Z) R) (the conditioners reproduce the applied direction); polar_align = median_i
#   -(O^T Phi(Z) V)_ii (1 in the derivation's ideal case). rot_cos = tr(polar(X P))/r for the r-side conditioner X
#   (lemma s7, lora_effective_schedule.md), rot_comm = ||XP-PX||/||XP||.
#   Mismatch m_i = ln pred_{A,i} - ln pred_{B,i} = mis_scalar + (ln l_{A,i} - ln rho_{B,i}) [r side] +
#   (ln rho_{A,i} - ln l_{B,i}) [d side]; *_mean = mean over i, *_sd = sd over i, *_share = cov(part, m)/var(m).
#   Drift: d tr Delta_1 per step: drift_fo = <polar A, dA> - <polar B, dB> (exact first order), drift_pred =
#   sum_i (pred_A,i - pred_B,i). Realized change over an interval between probes vs the trapezoid integral of the
#   per-step drift sampled at the probes (one step per probe; minibatch noise not averaged). int sum g_A / g_B =
#   integrated sum_i g_{A,i} / g_{B,i} (A's / B's per-direction growth in the aligned basis); c pred = polar_align_i x
#   pred_i, the derivation's rate with its alignment assumption replaced by the measured polar alignment (equals g_i
#   exactly when the conditioners are diagonal in the aligned basis)."""


def load():
    rows = [json.loads(l) for l in open(RUNS)]
    return [r for r in rows if r.get("final") is not None or r.get("crash")]


def g_final(opt, B, lr):
    for l in open(G_RUNS):
        d = json.loads(l)
        if d["opt"] == opt and d["B"] == B and d["lr"] == lr and d["seed"] == 0 and d["m"] == 128 and \
                d["knobs"]["a"] == 1.5 and d["knobs"]["beta"] == 0.15 and d.get("beta1", 0.9) == 0.9:
            return d["final"]
    return None


def fmt(x, w=8):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return " " * (w - 3) + "nan"
    return f"{x:{w}.4g}"


def main():
    rows = load()
    print(DEFS)
    print("\n## 1. Finals and tuned lr (seed 0). muon arms: best final over their 7-point grid (edge marked *).")
    print("#   G final = the same cell in radius_runs_G.jsonl (probe off, different batch layout): sanity that the probe "
          "does not change training.")
    pick = {}
    for opt in ARMS:
        for B in BS:
            rs = [r for r in rows if r["opt"] == opt and r["B"] == B and r.get("final") is not None]
            if not rs:
                print(f"{opt:12s} B{B:<4d} no runs")
                continue
            best = min(rs, key=lambda r: r["final"])
            lrs = sorted(r["lr"] for r in rs)
            edge = "*" if len(lrs) > 1 and best["lr"] in (lrs[0], lrs[-1]) else ""
            pick[(opt, B)] = best
            gf = g_final(opt, B, best["lr"])
            gs = f"G final {gf:.6f}  diff {best['final'] - gf:+.2e}" if gf is not None else ""
            print(f"{opt:12s} B{B:<4d} lr {best['lr']:<7g}{edge:1s} final {best['final']:.6f}  {gs}")
            if len(rs) > 1:
                print("    grid: " + "  ".join(f"{r['lr']:g}:{r['final']:.5f}" for r in sorted(rs, key=lambda r: r['lr'])))
    for title, keys in (("2. Balance, alignment, conditioner geometry", TRAJ), ("3. Gain-mismatch decomposition", MIS)):
        print(f"\n## {title}: first / mid / last probe (frac 0.01 / 0.5 / 1.0), per module.")
        for (opt, B), r in pick.items():
            pr = [p for p in r["probes"] if p["kind"] == "balance"]
            sel = [pr[0], pr[len(pr) // 2 - 1], pr[-1]]
            for s_ in ("m1", "m2"):
                print(f"-- {opt} B{B} {s_}")
                for k in keys:
                    if k in sel[0][s_]:
                        print(f"   {k:22s}" + " ".join(fmt(p[s_].get(k)) for p in sel))
    print("\n## 4. Delta_1 drift: realized change of tr Delta_1 vs integrated per-step drift (per module).")
    print("#   tot_real = trD1(last) - trD1(first probe); tot_fo / tot_pred = trapezoid integral of drift_fo / drift_pred;"
          " corr_* = Pearson corr over the 99 intervals of the realized interval change with the integral;"
          " also run-mean of mis_r_share / mis_d_share and of the level terms.")
    for (opt, B), r in pick.items():
        pr = [p for p in r["probes"] if p["kind"] == "balance"]
        steps = np.array([p["step"] for p in pr], float)
        for s_ in ("m1", "m2"):
            tr = np.array([p[s_]["tr_delta1"] for p in pr])
            fo = np.array([p[s_]["drift_fo"] for p in pr])
            pd = np.array([p[s_]["drift_pred"] for p in pr])
            dt = np.diff(steps)
            real = np.diff(tr)
            ifo = 0.5 * (fo[1:] + fo[:-1]) * dt
            ipd = 0.5 * (pd[1:] + pd[:-1]) * dt
            c = lambda a, b: float(np.corrcoef(a, b)[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else float("nan")
            dd = [p[s_]["dir"] for p in pr]
            sgA = np.array([np.sum(d["g_A"]) for d in dd])
            sgB = np.array([np.sum(d["g_B"]) for d in dd])
            cpd = np.array([np.sum(np.array(d["align_A"]) * d["pred_A"]) - np.sum(np.array(d["align_B"]) * d["pred_B"])
                            for d in dd])
            trap = lambda x: float((0.5 * (x[1:] + x[:-1]) * dt).sum())
            gall = np.concatenate([np.array(d["g_A"]) for d in dd] + [np.array(d["g_B"]) for d in dd])
            call = np.concatenate([np.array(d["align_A"]) * d["pred_A"] for d in dd] +
                                  [np.array(d["align_B"]) * d["pred_B"] for d in dd])
            extra = (f"\n{'':19s}int sum g_A {trap(sgA):+.4g} int sum g_B {trap(sgB):+.4g} | int sum(c pred) diff "
                     f"{trap(cpd):+.4g} | corr(g, c*pred) over all dirs x probes {c(gall, call):+.3f} | "
                     f"median polar_align A {np.median([p[s_]['polar_align_A_median'] for p in pr]):+.3f} "
                     f"B {np.median([p[s_]['polar_align_B_median'] for p in pr]):+.3f}")
            m = lambda k: float(np.nanmean([p[s_][k] for p in pr]))
            print(f"{opt:12s} B{B:<4d} {s_}  trD1 first {tr[0]:+.4g} last {tr[-1]:+.4g}  tot_real {real.sum():+.4g} "
                  f"tot_fo {ifo.sum():+.4g} tot_pred {ipd.sum():+.4g}  corr_fo {c(real, ifo):+.3f} "
                  f"corr_pred {c(real, ipd):+.3f} | share r {m('mis_r_share'):+.2f} d {m('mis_d_share'):+.2f} | "
                  f"level scalar {m('mis_scalar'):+.3f} r {m('mis_r_mean'):+.3f} d {m('mis_d_mean'):+.3f} | "
                  f"sd ln l_A {m('sd_lnl_A'):.3f} rho_A {m('sd_lnrho_A'):.3f} l_B {m('sd_lnl_B'):.3f} "
                  f"rho_B {m('sd_lnrho_B'):.3f}" + extra)


if __name__ == "__main__":
    main()

"""Model-level L* (Prop 7, one shared lr over sides) per rule from rerun.py's per-side stores, plus per-claim summary
medians over sides. c-free units (A6: H = Cd_raw / c, c common to all sides; L reported in units of c).
  full: Λ_X(e) = Σ_bins [-(Σγ²/κ)/2 ω(κ) + (e/4)(Σκ) ω(κ)], ω = 1 - exp(-2 e κ t_h), e_X = lr / ‖f_X‖
  diag: Σ_j ω_j(-g2_j/(2h_j) + e y_j h_j/4), ω_j = 1 - exp(-2 e y_j h_j t_h), e_X = lr α_X / ‖f_X‖ (opt_gain form)
  ref (diag only, Prop 11): Σ_j (1/(8 t_h))(1 - e^-x*)(x* - a_j), a_j = 4 (g2_j/h_j) t_h.
Rests on (A9) (step linear in the gradient): false for the polar step.
usage: python aggregate.py <side dir> <out json>"""
import glob
import json
import math
import os
import statistics as stt
import sys

import torch

TEN = {f"L{L}_{m}" for L in (3, 11) for m in ("q_proj_A", "q_proj_B", "v_proj_B", "down_proj_A", "up_proj_B")}
RULES = ("phi", "cand", "hybrid_cand", "I", "qinv")
TS = (250, 500, 750)
THS = (600, 9000)


def golden(f, lo, hi, it=60):
    for _ in range(it):
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if f(m1) < f(m2):
            hi = m2
        else:
            lo = m1
    return 0.5 * (lo + hi)


def minimise(f, e0):
    grid = [e0 * 10 ** (x / 10) for x in range(-80, 81)]
    vals = [f(e) for e in grid]
    i = min(range(len(vals)), key=vals.__getitem__)
    le = golden(lambda z: f(math.exp(z)), math.log(grid[max(i - 1, 0)]), math.log(grid[min(i + 1, len(grid) - 1)]))
    return math.exp(le), i in (0, len(grid) - 1)


def xstar(a):
    a = a.clamp_min(0)
    x = torch.log1p(a)
    for _ in range(60):
        x = x - (x.exp() + x - 1 - a) / (x.exp() + 1)
    return x.clamp_min(0)


def Lfull(lr, D, th):
    tot = 0.0
    for s in D:
        e = lr / s["fnorm"]
        om = -torch.expm1(-2 * e * s["kc"].double() * th)
        tot += (-(s["sig"] * om).sum() / 2 + e / 4 * (s["kap"] * om).sum()).item()
    return tot


def Ldiag(lr, D, th, mask=None):
    tot = 0.0
    for s in D:
        e = lr * s["a_over_f"]
        y, h, g2 = s["y"].double(), s["h"].double(), s["g2"]
        om = -torch.expm1(-2 * e * y * h * th)
        v = om * (-g2 / (2 * h) + e * y * h / 4)
        tot += (v if mask is None else v[g2 <= 0]).sum().item()
    return tot


def main():
    sd, outp = sys.argv[1], sys.argv[2]
    stems = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(sd, "L*.pt")))
    stores = {s: torch.load(os.path.join(sd, s + ".pt"), weights_only=False) for s in stems}
    rows = {s: json.load(open(os.path.join(sd, s + ".json"))) for s in stems}
    out = {"n_sides": len(stems), "model": {}, "medians": {}}
    for setname, sel in (("ten", [s for s in stems if s in TEN]), ("all", stems)):
        for t in TS:
            for drift in ("cross", "within"):
                for th in THS:
                    key = f"{setname}_t{t}_{drift}_th{th}"
                    cell = {"n": len(sel)}
                    for form in ("full", "diag"):
                        res = {}
                        for rule in [x for x in RULES if all((t, x, drift, form) in stores[s] for s in sel)]:
                            D = [stores[s][(t, rule, drift, form)] for s in sel]
                            if form == "full":
                                f = lambda lr: Lfull(lr, D, th)
                                lr0 = 1.0 / (2 * th * max((d["kc"].max().item() / d["fnorm"]) for d in D))
                            else:
                                f = lambda lr: Ldiag(lr, D, th)
                                lr0 = 1.0 / (2 * th * max((d["a_over_f"] * (d["y"] * d["h"]).max().item()) for d in D))
                            lr, edge = minimise(f, lr0)
                            res[rule] = {"L": f(lr), "lr": lr, "edge": edge}
                            if form == "diag":
                                res[rule]["L_g2_le0"] = Ldiag(lr, D, th, mask=True)
                        if form == "diag":
                            D = [stores[s][(t, "I", drift, "diag")] for s in sel]
                            ref = 0.0
                            for d in D:
                                a = 4 * d["g2"] / d["h"].double() * th
                                x = xstar(a)
                                ref += ((1 / (8 * th)) * (-torch.expm1(-x)) * (x - a)).sum().item()
                            res["ref"] = ref
                        cell[form] = res
                        cell[form + "_phi_minus_cand"] = res["phi"]["L"] - res["cand"]["L"]
                        cell[form + "_phi_minus_hybrid"] = res["phi"]["L"] - res["hybrid_cand"]["L"]
                    out["model"][key] = cell
                    print(key, " ".join(f"{fm}: phi-cand {cell[fm + '_phi_minus_cand']:+.4g} phi-hyb "
                                        f"{cell[fm + '_phi_minus_hybrid']:+.4g} (L phi {cell[fm]['phi']['L']:.4g})"
                                        for fm in ("full", "diag")), flush=True)
        # medians over sides of the per-side quantities
        for t in TS:
            m = {}
            C = [rows[s]["t"][str(t)] for s in sel]
            for q in ("slope_modes", "slope_bins", "slope_full_rates", "offdiag_frac", "F_centred", "F_raw",
                      "J_cross", "J_within"):
                for rule in RULES:
                    v = [c["rules"][rule][q] for c in C if rule in c["rules"] and q in c["rules"][rule]]
                    if v:
                        m[f"{q}|{rule}"] = stt.median(v)
            for q in ("J_cross", "J_within", "F_centred", "slope_modes", "offdiag_frac"):
                v = [c["rules"]["phi"][q] - c["rules"]["cand"][q] for c in C]
                m[f"{q}|phi>cand_frac"] = sum(x > 0 for x in v) / len(v)
                v = [c["rules"]["phi"][q] - c["rules"]["hybrid_cand"][q] for c in C]
                m[f"{q}|phi>hybrid_frac"] = sum(x > 0 for x in v) / len(v)
            for drift in ("cross", "within"):
                v = [c["snr"][drift]["slope"] for c in C if c["snr"][drift]["slope"] == c["snr"][drift]["slope"]]
                m[f"snr_slope|{drift}"] = stt.median(v)
                m[f"snr_slope_pos_frac|{drift}"] = sum(x > 0 for x in v) / len(v)
                m[f"snr_slope_ci_excl0_pos|{drift}"] = sum(c["snr"][drift]["slope_ci90"][0] > 0 for c in C
                                                          if c["snr"][drift]["slope_ci90"]) / len(C)
                m[f"snr_slope_ci_excl0_neg|{drift}"] = sum(c["snr"][drift]["slope_ci90"][1] < 0 for c in C
                                                          if c["snr"][drift]["slope_ci90"]) / len(C)
            out["medians"][f"{setname}_t{t}"] = m
    json.dump(out, open(outp, "w"), indent=1)
    print("AGG_OK")


if __name__ == "__main__":
    main()

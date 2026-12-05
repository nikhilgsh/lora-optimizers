"""Per-module medians and worst sides from results/msign_lin/check.json (see check.py for every definition).
run: python results/msign_lin/summarize.py > results/msign_lin/summarize.log"""
import json
import os
import statistics as stt

HERE = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(HERE, "check.json")))
S = res["sides"]


def mod(s):
    return f"{s['name'].split('.')[-1]} {s['side']}"


def cols(s):
    V, nl = s["variants"], s["null"]
    return {"deff/r": s["deff_over_r"], "nu_fit": s["nu_fit"],
            "trR/trRh nest": V["nest"]["tr_ratio"], "trR/trRh ema": V["ema"]["tr_ratio"],
            "Emed nest": V["nest"]["E"]["median"], "Emed ema": V["ema"]["E"]["median"], "Emed fit": V["fit"]["E"]["median"],
            "Emin fit": V["fit"]["E"]["min"], "Emax fit": V["fit"]["E"]["max"],
            "Emin null": nl["E_min"], "Emax null": nl["E_max"],
            "relerr ema": V["ema"]["rel_err"], "relerr fit": V["fit"]["rel_err"], "relerr null": nl["rel_err"],
            "cos(t,l) nest": V["nest"]["cos"]["true|lin"], "cos(t,l) ema": V["ema"]["cos"]["true|lin"],
            "cos(t,l) null": nl["cos_true_lin"], "cos(t,noise)": V["ema"]["cos"]["true|noise"],
            "cos(lin,noise)": V["ema"]["cos"]["lin|noise"], "cos(t,raw)": V["ema"]["cos"]["true|raw"],
            "rho_mod max ema": V["ema"]["rho_model"]["max"], "rho_mod med ema": V["ema"]["rho_model"]["median"],
            "rho_meas max fit": V["fit"]["rho_meas"]["max"], "rho_meas max null": nl["rho_meas_max"],
            "frac rho_mod>1 ema": V["ema"]["rho_model"]["frac_gt1"], "cos_Y(m,Gbar)": s["grad_mean_vs_m_cos"]}


groups = {}
for s in S:
    groups.setdefault(mod(s), []).append(cols(s))
groups["ALL"] = [cols(s) for s in S]
keys = list(groups["ALL"][0])
out = {g: {k: stt.median(c[k] for c in v) for k in keys} | {"n": len(v)} for g, v in groups.items()}
print("module".ljust(14) + "n ".rjust(3) + "".join(k.rjust(18) for k in keys))
for g, v in out.items():
    print(g.ljust(14) + str(v["n"]).rjust(3) + "".join(f"{v[k]:18.4g}" for k in keys))
cnt = {"cos(t,l) ema >= 0.95": sum(c["cos(t,l) ema"] >= 0.95 for c in groups["ALL"]),
       "cos(t,l) nest >= 0.95": sum(c["cos(t,l) nest"] >= 0.95 for c in groups["ALL"]),
       "cos(t,l) ema >= null - 0.01": sum(c["cos(t,l) ema"] >= c["cos(t,l) null"] - 0.01 for c in groups["ALL"]),
       "trR/trRh nest in [1/1.5,1.5]": sum(1 / 1.5 <= c["trR/trRh nest"] <= 1.5 for c in groups["ALL"]),
       "trR/trRh ema in [1/1.5,1.5]": sum(1 / 1.5 <= c["trR/trRh ema"] <= 1.5 for c in groups["ALL"]),
       "rho_meas max fit > null": sum(c["rho_meas max fit"] > c["rho_meas max null"] for c in groups["ALL"]),
       "cos_Y(m,Gbar) < 0": sum(c["cos_Y(m,Gbar)"] < 0 for c in groups["ALL"])}
print("counts over 38 sides:", cnt)
worst = sorted(S, key=lambda s: s["variants"]["ema"]["cos"]["true|lin"])[:5]
print("worst 5 by cos(t,l) ema:")
for s in worst:
    c = cols(s)
    print(f"  {s['stem']:18s} " + " ".join(f"{k}={c[k]:.4g}" for k in ("deff/r", "cos(t,l) ema", "cos(t,l) null",
          "trR/trRh ema", "Emed ema", "Emin fit", "Emax fit", "Emin null", "Emax null", "rho_meas max fit",
          "rho_meas max null", "nu_fit", "cos_Y(m,Gbar)")))
json.dump({"per_module_median": out, "counts": cnt, "worst5": [s["stem"] for s in worst]},
          open(os.path.join(HERE, "summary.json"), "w"), indent=1)

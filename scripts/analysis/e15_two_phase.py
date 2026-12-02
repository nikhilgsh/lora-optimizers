"""Two-phase read-out of the Qwen2.5-0.5B PoLoRA step-size ladders (docs/notes/sstar_rank_invariance.md §11).

(1) e15 dense grid: a_r(S) = -dL_ema/dlnT over steps 1000-2000 (0.99 weight average), per run.
(2) e15 dense grid: G(T) = -dL_ema/dlnS at S = 0.008 (cubic in ln S-bar over the nine runs), at each ema_eval step.
(3) e8 T4000 ladders (raw eval loss, constant lr): S*(t) from results/e8_sstar_mechanism.json
    (scripts/analysis/e8_sstar_mechanism.py), and the late drop L(1000) - L(4000) per lr, a_r = drop / ln 4.
Usage: python scripts/analysis/e15_two_phase.py -> results/e15/two_phase.json"""
import glob, json
import numpy as np
G15 = {16: "e15a_qwen_sstar_r16", 256: "e15b_qwen_sstar_r256"}
R = json.load(open("results/e15/sstar_readout.json"))
out = {"a_e15": {}, "G_T": {}, "e8_late_drop": {}}


def ema_curve(g, i):
    e = {}
    for l in open(f"logs/{g}/run_info/logs/log_{i}.out"):
        if '"event": "ema_eval"' in l:
            d = json.loads(l); e[d["step"]] = d["eval_loss_ema"]
    return e


for r, g in G15.items():
    E = [ema_curve(g, i) for i in range(9)]
    a = []
    for e in E:
        t = np.array([s for s in sorted(e) if 1000 <= s <= 2000]); y = np.array([e[s] for s in t])
        a.append(-float(np.polyfit(np.log(t), y, 1)[0]))
    out["a_e15"][r] = {"Sbar": R[str(r)]["Sbar"], "a": a}
    x = np.log(R[str(r)]["Sbar"])
    out["G_T"][r] = {int(t): -float(np.polyval(np.polyder(np.polyfit(x, [e[t] for e in E], 3)), np.log(0.008)))
                     for t in sorted(set.intersection(*map(set, E))) if t <= 2000}
for r, groups in ((16, ["e8_qwen05_horizon_T4000_r16", "e8_qwen05_horizon_r16_hi"]), (256, ["e8_qwen05_horizon_T4000_r256"])):
    for f in sorted(f for gg in groups for f in glob.glob(f"logs/{gg}/run_info/logs/log_*.out")):
        ev, lr = {}, None
        for l in open(f):
            if '"event": "config"' in l and lr is None:
                lr = float(json.loads(l).get("_cli_args", {})["lr"])
            if '"event": "eval"' in l:
                d = json.loads(l); ev[d["step"]] = d["eval_loss"]
        if max(ev) == 4000:
            out["e8_late_drop"].setdefault(r, {})[lr] = {"drop": ev[1000] - ev[4000], "a": (ev[1000] - ev[4000]) / np.log(4)}
out["e8_sstar_t"] = json.load(open("results/e8_sstar_mechanism.json"))["free_T4000"]["sstar_t"]
json.dump(out, open("results/e15/two_phase.json", "w"), indent=1)
for r in G15:
    print(f"r{r} a(S) e15:", " ".join(f"{s:.4f}:{v:.4f}" for s, v in zip(out["a_e15"][r]["Sbar"], out["a_e15"][r]["a"])))
    print(f"r{r} G(T) at S=0.008:", " ".join(f"{t}:{v:.4f}" for t, v in out["G_T"][r].items()))
    print(f"r{r} e8 late drop 1000->4000:", " ".join(f"lr{lr}:{v['drop']:.4f}" for lr, v in sorted(out["e8_late_drop"][r].items())))
print("e8 S*(t):", {t: (round(v["r16"], 5), round(v["r256"], 5)) for t, v in out["e8_sstar_t"].items()})

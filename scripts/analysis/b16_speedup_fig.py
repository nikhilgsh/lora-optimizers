"""B16 linear-decay eval-loss curves (AdamW at three horizons, DiMuon and polon at 9000 steps) and the AdamW-horizon
speedup readout: how many AdamW steps (tuned lr at each horizon, log-T interpolation) match each method's 9000-step final.

    python scripts/analysis/b16_speedup_fig.py --out previews/b16_speedup.png
"""
import argparse
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS = {  # (label, log, horizon); every lr is the tuned (interior) lr of its ladder at that horizon
    "adamw9000": ("AdamW", "logs/rebuttal_lin0_adamw_llama32_openmath_r256/run_info/logs/log_1.out", 9000),
    "adamw13500": ("AdamW", "logs/rebuttal_lin0_ms13500_adamw_llama32_openmath_r256/run_info/logs/log_1.out", 13500),
    "adamw18000": ("AdamW", "logs/rebuttal_lin0_ms18000_adamw_llama32_openmath_r256/run_info/logs/log_1.out", 18000),
    "dimuon": ("DiMuon", "logs/lin0_dimuon_llama32_openmath_r256/run_info/logs/log_1.out", 9000),
    "polon": ("polon", "logs/mfro_lowrank_lin0_onesided_k256_llama32_openmath_r256_b16/run_info/logs/log_0.out", 9000),
}
COLOR = {"AdamW": "#0072B2", "DiMuon": "#E69F00", "polon": "#009E73"}  # Okabe-Ito
ADAMW_STYLE = {9000: "-", 13500: "--", 18000: ":"}


def evals(path):
    out = []
    for line in open(path):
        if line.startswith("{") and '"eval"' in line:
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("event") == "eval":
                out.append((e["step"], e["eval_loss"]))
    return sorted(dict(out).items())


def adamw_steps_to(target, horizons, finals):
    """log-T interpolation of AdamW's tuned final vs horizon."""
    for (t0, l0), (t1, l1) in zip(zip(horizons, finals), zip(horizons[1:], finals[1:])):
        if l1 <= target <= l0:
            return math.exp(math.log(t0) + (math.log(t1) - math.log(t0)) * (l0 - target) / (l0 - l1))
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cur = {k: evals(v[1]) for k, v in RUNS.items()}
    hz = [9000, 13500, 18000]
    fin = [cur[f"adamw{t}"][-1][1] for t in hz]
    tstar = {m: adamw_steps_to(cur[m][-1][1], hz, fin) for m in ("dimuon", "polon")}
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13, "legend.fontsize": 10.5})
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    for k, (lab, _, T) in RUNS.items():
        s, l = zip(*cur[k])
        if lab == "AdamW":
            ax0.plot(s, l, ADAMW_STYLE[T], color=COLOR[lab], lw=1.6, label=f"AdamW, horizon {T}")
        else:
            ax0.plot(s, l, "-", color=COLOR[lab], lw=2.0, label=f"{lab}, horizon 9000")
    ax0.set_xlim(0, 18500)
    ax0.set_ylim(0.32, 0.42)
    ax0.set_xlabel("optimizer step (batch 16 sequences)")
    ax0.set_ylabel("eval loss")
    ax0.set_title("Eval loss, linear decay to 0 at each horizon, tuned lr")
    ax0.legend(loc="upper right")
    ax1.plot(hz, fin, "o-", color=COLOR["AdamW"], lw=1.6, ms=6, label="AdamW tuned final at horizon $T$")
    for m in ("dimuon", "polon"):
        lab = RUNS[m][0]
        L = cur[m][-1][1]
        ax1.axhline(L, color=COLOR[lab], ls="--", lw=1.4,
                    label=f"{lab} 9000-step final {L:.4f}: AdamW needs {tstar[m]:,.0f} steps ({tstar[m] / 9000:.2f}x)")
        ax1.plot([tstar[m]], [L], "D", color=COLOR[lab], mec="white", ms=8, zorder=5)
    ax1.set_xscale("log")
    ax1.set_xticks(hz + [10000, 12000])
    ax1.set_xticklabels(["9000", "13500", "18000", "10000", "12000"])
    ax1.minorticks_off()
    ax1.set_ylim(0.322, 0.358)
    ax1.set_xlabel("AdamW horizon $T$ (steps, log scale)")
    ax1.set_ylabel("final eval loss")
    ax1.set_title("AdamW steps needed to match each 9000-step final")
    ax1.legend(loc="lower left")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=160)
    print(json.dumps({"adamw_finals": dict(zip(hz, fin)), "tstar": tstar,
                      "speedup": {m: t / 9000 for m, t in tstar.items()}}))


if __name__ == "__main__":
    main()

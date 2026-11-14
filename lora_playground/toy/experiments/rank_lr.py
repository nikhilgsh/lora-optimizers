"""Which step measure has a rank-free optimum: the merged Frobenius step S (sstar_rank_invariance.md) or the feature
change S_x = ||U Sigma_x^1/2||_F (muA, arXiv 2602.06204)? And does the answer flip with batch size?

Linear toy (lora_playground.toy.linear) with --opt frob: polar factor directions, merged step rescaled to ||U||_F = S,
so the ladder variable is S itself. Per batch size and rank: S_F* (vertex of the final loss in log S), S_x* (vertex of
the run-mean S_x against the same losses), the floor at each S from a drop test (continue at S/10 through the same
step map; drop_floor = L(T) - L(T + drop)), and B_simple = tr C_1 / ||gbar||^2 at the final state of the optimum.

Hypotheses (sstar_rank_invariance.md discussion): at batch << B_simple, S_F* is near rank-free and S_x* falls with
rank (gradient noise fills ~rD/(r+D) units that land on low-variance input directions); at batch >> B_simple the
noise floor vanishes and muA's regime may take over (S_x* rank-free). A normalized step keeps ||U||_F = S even on
an exact gradient, so a floor from overshoot can remain at large batch: drop_floor separates the two."""
import argparse
import json
import os

import numpy as np

from lora_playground.toy import linear
from lora_playground.toy.analysis import ladder_optimum, rank_exponent


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--batches", default="16,1024,inf", help='comma list; "inf" = population gradient')
    p.add_argument("--ranks", default="4,8,16,32,64"); p.add_argument("--d", type=int, default=256)
    p.add_argument("--S_min", type=float, default=1e-4); p.add_argument("--S_max", type=float, default=1.0)
    p.add_argument("--n_S", type=int, default=25); p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--drop", type=int, default=200, help="drop-test length at S/10 (0 = skip)")
    p.add_argument("--xalpha", type=float, default=1.0); p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--teacher_k", type=int, default=0); p.add_argument("--teacher_tail", type=float, default=0.0)
    p.add_argument("--noise_std", type=float, default=4.0); p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--train_A", action="store_true"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda"); p.add_argument("--out", default="results/toy/rank_lr/rank_lr.json")
    return p.parse_args(argv)


def linear_argv(a, batch, noise_free=False):
    v = ["--opt", "frob", "--d", str(a.d), "--ranks", a.ranks, "--lr_min", str(a.S_min), "--lr_max", str(a.S_max),
         "--n_lr", str(a.n_S), "--steps", str(a.steps), "--evals", str(a.steps), "--batch", str(batch),
         "--alpha", str(a.alpha), "--xalpha", str(a.xalpha), "--noise_std", str(a.noise_std), "--beta1", str(a.beta1),
         "--teacher_k", str(a.teacher_k), "--teacher_tail", str(a.teacher_tail), "--seed", str(a.seed),
         "--device", a.device, "--no_srank", "--snr_probe", "4096", "--drop", str(a.drop)]
    return v + (["--train_A"] if a.train_A else []) + (["--noise_free"] if noise_free else [])


def main(argv=None):
    a = parse(argv)
    ranks = [int(r) for r in a.ranks.split(",")]
    out = {"args": vars(a), "batches": {}}
    for bs in a.batches.split(","):
        # "inf": step on the population gradient (no gradient noise; batch 16 only keeps the RNG stream defined)
        b = bs if bs == "inf" else int(bs)
        la = linear.parse(linear_argv(a, 16 if b == "inf" else b, noise_free=b == "inf"))
        Ss, res = linear.ladders(la, verbose=False)
        rows = {}
        for r in ranks:
            v = res[r][a.steps]
            # optimum of the last-tenth mean loss (removes the oscillation phase of a constant-S normalized step)
            o = ladder_optimum(v["Sbar"], v["loss_tail"], {"Sx_star": v["Sxbar"]}); i = o["i"]
            rows[r] = {"S_star": o["x_star"], "Sx_star": o["Sx_star"], "Lmin": o["Lmin"], "edge": o["edge"],
                       "S_star_final_iterate": v["S_star"], "Sx_star_final_iterate": v["Sx_star"],
                       "B_simple_at_opt": v["B_simple"][i], "loss": v["loss"], "loss_tail": v["loss_tail"],
                       "Sbar": v["Sbar"], "Sxbar": v["Sxbar"], "drop_floor": v.get("drop_floor"), "align": v["align"]}
        ex = {k: rank_exponent(ranks, [rows[r][k] for r in ranks]) for k in ("S_star", "Sx_star")}
        out["batches"][b] = {"S_grid": Ss, "rows": rows, "exponents": ex}
        print(f"batch {b}: exponent S_F* {ex['S_star']:+.3f}  S_x* {ex['Sx_star']:+.3f}", flush=True)
        for r in ranks:
            w = rows[r]; i = int(np.argmin(np.abs(np.log(np.array(Ss) / w["S_star"]))))
            fl = w["drop_floor"][i] if w["drop_floor"] else float("nan")
            print(f"  r{r:<4} S_F*={w['S_star']:.4g} S_x*={w['Sx_star']:.4g} Lmin={w['Lmin']:.4g} "
                  f"B_simple={w['B_simple_at_opt']:.3g} floor@S*={fl:.3g} floor/Lmin={fl / w['Lmin']:.2f}"
                  f"{' EDGE' if w['edge'] else ''}", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(out, open(a.out, "w"))

"""Is polon's damping δ too large for the loss? Dense-metric damping sweep on the long-run noisy quadratic.

The static criteria score against T̃ = c_a T + c_b I, damped as polon damps its diagonal, so they cannot see over-damping.
Here the loss is the UNDAMPED quadratic H = c_a T (+ 1e-9 · mean eig, numerical floor only), and the dense metric is
Q_δ = c_a T + m δ' I with δ' = f · δ_polon, δ_polon = c_b / m, m = c_a · mean eig T, f over a grid (f = 0: no damping).
Everything else as scripts/diag/longrun_quadratic.py: noise rows N(0, Σ), Σ = T - ḡᵀḡ/r, polon's Nesterov momentum,
unit-Frobenius steps, lr tuned per arm (interior), common random numbers across arms.
Start (sensitivity, both reported): Y_0 = ḡ H_s^-1 with H_s = T̃ ("start=damped", as the long-run note) or
H_s = H ("start=undamped": the start's loss sits in the flattest directions, ḡ_i² / 2h_i).
Also per side, static: fraction of eig(c_a T) below c_b, and the H-weighted step error of the polon-damped dense step
against the undamped one on the window momenta.

    python scripts/diag/damping_longrun.py --sides 3.k_proj.B --out results/longrun_quadratic/damp_3.k_proj.B.json
"""
import argparse
import json
import math
import os
import sys
import time

import torch

from lora_playground.longrun_quadratic import candidate_rules, excess_loss, make_start, tune
from lora_playground.metric_oracle import cos_err, dense_step, sym_pow

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic drivers
from dside_kl_fit import merge  # noqa: E402
from longrun_quadratic import load_side  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moms", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/moms8000_every10_live.pt")
    ap.add_argument("--acc", default="/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p1.pt,"
                                     "/mnt/ceph/users/nghosh/dside_kl_fit/b16r8/acc8000_p2.pt")
    ap.add_argument("--sides", required=True)
    ap.add_argument("--factors", default="0,0.1,0.3,1,3,10,30")
    ap.add_argument("--starts", default="damped,undamped")
    ap.add_argument("--horizons", default="200,1000")
    ap.add_argument("--chains", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="results/longrun_quadratic")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev, dt = torch.device("cuda"), torch.float32
    hz = sorted(int(x) for x in a.horizons.split(","))
    facs = [float(x) for x in a.factors.split(",")]
    mm = torch.load(a.moms, map_location="cpu", weights_only=False)
    pays = [torch.load(p, map_location="cpu", weights_only=False, mmap=True) for p in a.acc.split(",")]
    merged = merge(pays)
    os.makedirs(a.out_dir, exist_ok=True)
    for spec in a.sides.split(","):
        L, mod, side = spec.split(".")
        S = load_side(a, mm, pays, merged, int(L), mod, side, dev, dt)
        ca, cb = S["info"]["ca"], S["info"]["cb"]
        Tt = S["Tt"].double()
        d = Tt.shape[0]
        Hu = Tt - cb * torch.eye(d, dtype=torch.float64, device=dev)            # c_a T
        lam = torch.linalg.eigvalsh(Hu)
        m = lam.mean().item()
        H = Hu + 1e-9 * m * torch.eye(d, dtype=torch.float64, device=dev)
        dpol = cb / m
        Ms, gbar, Sh = S["Ms"], S["gbar"], S["Sh"]
        Hf = H.to(dt)
        ref0 = dense_step(Ms, sym_pow(Hf, -0.5))
        out = dict(**S["info"], delta_polon=dpol, frac_eig_below_cb=(lam < cb).double().mean().item(),
                   eig_quantiles={q: torch.quantile(lam, q).item() / m for q in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)},
                   J_H_polon_damped_vs_undamped=cos_err(dense_step(Ms, sym_pow(Tt.to(dt), -0.5)), ref0, Hf).mean().item(),
                   factors=facs, sim={}, argv=sys.argv)
        print(json.dumps({k: v for k, v in out.items() if k not in ("sim", "argv")}), flush=True)
        rules = {f: candidate_rules({}, sym_pow((Hu + f * cb * torch.eye(d, dtype=torch.float64, device=dev)
                                                 + (1e-9 * m if f == 0 else 0.0) * torch.eye(d, dtype=torch.float64,
                                                                                            device=dev)).to(dt), -0.5),
                                    ns=True)["dense"] for f in facs}
        for start in a.starts.split(","):
            Hs = Tt if start == "damped" else H
            Y0 = make_start(Hs, gbar.double()).to(dt)
            s0, L0 = Y0.norm().item(), excess_loss(Y0, Hf).item()
            o = out["sim"].setdefault(start, dict(L0=L0, s0=s0, res={}))
            # coarse pilot (f = 1, factor-4 grid, 2 chains) centres one common grid; every arm then gets the same grid
            pil = tune(rules[1.0] if 1.0 in rules else rules[facs[0]], Hf, Y0, Sh, [s0 * 4.0 ** -j for j in range(2, 10)],
                       2, hz[-1], hz, seed=a.seed + 1, factor=4.0, chunk=a.chunk)
            center = math.sqrt(pil["best"][hz[0]]["lr"] * pil["best"][hz[-1]]["lr"])
            for f in facs:
                t0 = time.time()
                grid = [center * 2 ** (j / 2) for j in range(-3, 4)]
                res = tune(rules[f], Hf, Y0, Sh, grid, a.chains, hz[-1], hz, seed=a.seed, chunk=a.chunk,
                           refine=(2 ** 0.25, 2 ** 0.125))
                o["res"][str(f)] = {str(t): dict(lr=res["best"][t]["lr"], mean=res["best"][t]["mean"],
                                                 se=res["best"][t]["se"], interior=res["best"][t]["interior"],
                                                 chains=res["excess"][t][res["best"][t]["idx"]].tolist()) for t in hz}
                print(f"  {spec} start={start} f={f:g} {time.time() - t0:.0f}s " + " ".join(
                    f"[{t}] {res['best'][t]['mean'] / L0:.4g}{'' if res['best'][t]['interior'] else ' EDGE'}"
                    for t in hz), flush=True)
                json.dump(out, open(os.path.join(a.out_dir, f"damp_{spec}.json"), "w"), indent=1)
        print(f"DAMP_LONGRUN_SIDE_OK {spec}", flush=True)


if __name__ == "__main__":
    main()

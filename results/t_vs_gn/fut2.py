"""Jiggle-free drift estimates for the future-drift test (fut.py's within-checkpoint ρ is CONTAMINATED: a single
checkpoint's mean gradient is a raw iterate's, ∇L(w̄) + Hδ_t, and the restoring force Hδ_t survives split halves).
Per side, metrics Y_Φ, Y_cand (built at t0, as fut.py) and Y = I (reference):
  (1) cross-checkpoint ρ(ta, tb) = tr(Ḡ(ta) Y Ḡ(tb)ᵀ) / (ν tr(Y Cd_raw(t0))), Ḡ = the 100-batch mean at each checkpoint;
      different checkpoints use independent batches and the fast modes' restoring force decorrelates over 250 steps.
      Reported next to the within-checkpoint split-half ρ(t) (contaminated) for comparison.
  (2) realized-displacement gain: Δ = X(t1) - X(t0) (rows); G_Δ = (‖Δ‖²_F / ‖Δ‖²_{Y^-1}) / (tr(Y Cd_raw) / tr Cd_raw),
      the effective gain of Y along the drift direction relative to its noise-weighted mean gain (scale-free; higher =
      more gain on the drift per unit gain on the noise).
usage: python fut2.py <t0 ckpt copy> <out json> <t>:<ckpt copy>:<share dirs (2, comma)> ...   (first entry = t0)"""
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: helpers
from fut import factors, rows_of, rule_state  # noqa: E402
from jfun import NU, ORDER, dev, moments  # noqa: E402
from jfun_bar import load  # noqa: E402

from lora_playground.checkpoint import read_checkpoint  # noqa: E402


def main():
    ck0, outp = sys.argv[1], sys.argv[2]
    pts = [a.split(":") for a in sys.argv[3:]]
    ts = [int(p[0]) for p in pts]
    ps_all = read_checkpoint(ck0)["payload"]["pair_state"]
    facs = {int(t): factors(c) for t, c, _ in pts}
    stems = sorted(s[:-3] for s in os.listdir(pts[0][2].split(",")[0]) if s.startswith("L"))
    res = []
    for stem in stems:
        P = {int(t): load(dirs.split(","), stem)[0] for t, _, dirs in pts}
        _, (name, side, r) = load(pts[0][2].split(","), stem)
        t0 = ts[0]; P0 = P[t0]
        n0 = sum(p["n"] for p in P0); G0 = moments(P0, 0)[0]
        Cd = (sum(p["sGtG"] for p in P0) / n0 - G0.T @ G0) * n0 / (n0 - 1)
        Gm = {t: moments(P[t], 0)[0] for t in ts}
        Gh = {t: (moments(P[t][:1], 0)[0], moments(P[t][1:], 0)[0]) for t in ts}
        d = Cd.shape[0]
        L = int(re.search(r"layers\.(\d+)", name).group(1)); st = ps_all[7 * L + ORDER.index(name.split(".")[-1])]
        X0 = rows_of(facs[t0], name, side)
        row = {"name": name, "side": side, "d": d, "rules": {}}
        for rule in ("phi", "cand", "I"):
            if rule == "I":
                Y = torch.eye(d, dtype=torch.float64, device=dev); Yinv = Y
            else:
                YU, Yp, Yinv = rule_state(st, side, rule, d); Y = YU + Yp; del YU, Yp
            den = NU * (Y * Cd).sum().item()
            o = {"within": {str(t): (Gh[t][0] @ Y @ Gh[t][1].T).trace().item() / den for t in ts},
                 "cross": {f"{a}x{b}": (Gm[a] @ Y @ Gm[b].T).trace().item() / den
                           for i, a in enumerate(ts) for b in ts[i + 1:]},
                 "disp_gain": {}}
            ynorm = (Y * Cd).sum().item() / Cd.trace().item()
            for t in ts[1:]:
                Dl = rows_of(facs[t], name, side) - X0
                o["disp_gain"][str(t)] = (Dl.square().sum() / (Dl @ Yinv * Dl).sum()).item() / ynorm
            row["rules"][rule] = o
            del Y, Yinv
        res.append(row)
        Rr = row["rules"]
        print(f"== {stem} cross " + " ".join(f"{k}: {Rr['phi']['cross'][k]:.4f}/{Rr['cand']['cross'][k]:.4f}/{Rr['I']['cross'][k]:.4f}"
                                             for k in Rr["phi"]["cross"]) + " | dispgain "
              + " ".join(f"{k}: {Rr['phi']['disp_gain'][k]:.3f}/{Rr['cand']['disp_gain'][k]:.3f}/{Rr['I']['disp_gain'][k]:.3f}"
                         for k in Rr["phi"]["disp_gain"]), flush=True)
        json.dump(res, open(outp, "w"), indent=1)
        torch.cuda.empty_cache()
    print("FUT2_OK", len(res))


if __name__ == "__main__":
    main()

"""Damped-inverse family y_j ∝ 1/(κ_j + θ(t)) with θ constant or θ(t) = θ₀ ε₀/ε(t), each at its best θ₀ (grid).

Answers whether letting the damping rise as 1/ε helps inside the deployed family, where the shape inputs (κ_j) are
static. Same toy as tv.py; losses relative to the per-step optimum saved by tv.py (pmp)."""
import sys

import numpy as np

import tv


def best(cfg, make, grid):
    res = [(tv.loss_sgd(make(g), cfg), g) for g in grid]
    return min(res)


def main():
    for tag, kw in (("u30", dict(c=30.0)), ("s30", dict(c=30.0, scatter=1.0)), ("u300", dict(c=300.0))):
        cfg = tv.config(tag, **kw)
        h, n, eps = cfg["h"], cfg["n"], cfg["eps"]
        Lp = tv.loss_sgd(np.load(f"tv_{tag}.npz")["Ypmp"], cfg)
        grid = np.logspace(-6, -1, 51)
        const = lambda g: tv.normalize(np.tile(1 / (h + g), (cfg["T"], 1)), n)
        rising = lambda g: tv.normalize(1 / (h[None] + g / eps[:, None]), n)
        Lc, gc = best(cfg, const, grid)
        Lr, gr = best(cfg, rising, grid)
        for name, L, g in (("constant θ", Lc, gc), ("θ₀/ε(t)", Lr, gr)):
            print(f"{tag:5s} {name:12s} best θ₀ {g:.2e}  L {L:.6e}  excess vs pmp {(L - Lp) / Lp:7.3%}")
    print("FAMILY_OK")


if __name__ == "__main__":
    sys.exit(main())

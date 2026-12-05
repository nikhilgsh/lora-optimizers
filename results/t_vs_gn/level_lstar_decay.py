"""L*_T under a linear lr decay, along the level family (follow-up to level_lstar.py; polar_step_flow.md §5b, Prop. 7).
Per mode i of M = P^1/2 H P^1/2 (lstar.modes: split-half γ², c-free κ = cλ, step e = ε/c), H, P, Ḡ fixed (A9), start
at X̄ with the STATIONARY variance of the peak step e0 (§5b's mid-horizon form, Var_0 = ε0 c/2), then ε(s) = ε0 (1 − s/T).
With a = κ e0 T and g(a) = ∫_0^1 x² e^{-a x²} dx = √π erf(√a)/(4 a^1.5) − e^{-a}/(2a), the final excess over L(X̄) is
  Λ_dec(e0) = Σ_i [ −γ²/(2κ) (1 − e^{-a}) + (κ e0/4) e^{-a} + ½ κ² e0² T g(a) ]        (c-free; lower is better)
  (mean progress; stored variance left after the decay; noise injected during the decay).
Controls on the same modes: Λ_cs (constant e0 from the stationary start: −γ²/(2κ)(1 − e^{-2κ e0 T}) + κ e0/4) and
Λ_c0 (constant e0 from zero variance, lstar.Lam). Each minimised over e0; stability flag e0 κ_max > 0.1 (A6).
Family Y(t) = Dinv (P + t U K^-1 Uᵀ) Dinv (t = ℓ_own candidate, t = 1 polon's pin), candidate's own lr-0.12 states.
Caveat: rests on the linearized step (assumption (d) of §5h), measured to over-predict per-step progress ~80x.
usage: python results/t_vs_gn/level_lstar_decay.py <step> <out json>"""
import json, math, os, sys
import torch
sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: lstar's modes
from states import Checkpoint, pair_index, side  # noqa: E402
from lstar import modes, Lam  # noqa: E402
from jfun import dev  # noqa: E402

HS = (600, 2000, 8500)
CAP = 0.1                                                         # A6: ε λ_max ≪ 1 − β, β = 0.9
GRID_T = [0.3, 1.0, 3.0]


def g_of(a):
    small = a < 1e-3
    asafe = a.clamp_min(1e-3)
    big = math.sqrt(math.pi) * torch.erf(asafe.sqrt()) / (4 * asafe ** 1.5) - torch.exp(-asafe) / (2 * asafe)
    return torch.where(small, 1 / 3 - a / 5, big)


def L_dec(e, g2, kap, T):
    a = kap * e * T
    return (-(g2 / (2 * kap)) * (-torch.expm1(-a)) + kap * e / 4 * torch.exp(-a) + 0.5 * kap ** 2 * e ** 2 * T * g_of(a)).sum().item()


def L_cs(e, g2, kap, T):
    return (-(g2 / (2 * kap)) * (-torch.expm1(-2 * kap * e * T)) + kap * e / 4).sum().item()


def argmin(fn, kmax, T):
    """Minimise over e on a log grid capped at the stability limit e kmax <= CAP (A6), then golden-refine."""
    e0 = 1.0 / (2 * kmax * T)
    grid = [g for g in (e0 * 10 ** (x / 10) for x in range(-60, 61)) if g * kmax <= CAP] + [CAP / kmax]
    vals = [fn(e) for e in grid]
    i = min(range(len(vals)), key=vals.__getitem__)
    lo, hi = math.log(grid[max(i - 1, 0)]), math.log(grid[min(i + 1, len(grid) - 1)])
    for _ in range(40):
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if fn(math.exp(m1)) < fn(math.exp(m2)):
            hi = m2
        else:
            lo = m1
    e = min(math.exp(0.5 * (lo + hi)), CAP / kmax)
    return {"L": fn(e), "e": e, "eps_lam_max": e * kmax, "edge_grid": i == 0, "at_cap": i == len(grid) - 1}


st = int(sys.argv[1]); outp = sys.argv[2]
F = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12/"
ck = Checkpoint(F + f"ckpt{st}")
dirs = [F + f"bar{st}_s{i}" for i in (1, 2)]
res = []
for stem in sorted(s[:-3] for s in os.listdir(dirs[0]) if s.startswith("L")):
    parts = []
    for dd in dirs:
        o = torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location=dev)
        r = o["zsum_emp"].shape[0]; nh = o["n_half"]
        parts.append({"n": sum(nh), "sG": o["zsum_emp"].to(torch.float64) * r ** 0.5, "sGG": o["rrsum_emp"].to(torch.float64) * r,
                      "sGtG": (o["emp_h0"].to(torch.float64) * nh[0] + o["emp_h1"].to(torch.float64) * nh[1]) * r})
        name, s = o["name"], o["side"]; del o
    f = side(ck, pair_index(name), s, "cand", dev=dev)
    Uo = torch.linalg.qr(f["U"])[0]; Di = f["Dinv"]; d = Di.shape[0]
    P = torch.eye(d, dtype=torch.float64, device=dev) - Uo @ Uo.T
    l = f["l"].item()
    row = {"name": name, "side": s, "d": d, "l_own": l, "cells": {}}
    for t in sorted(set(GRID_T + [l])):
        Sm = Di[:, None] * (P + (Uo * (t / f["K"]).sqrt()) @ Uo.T)
        g2, kap, _ = modes(parts[:1], parts[1:], parts, Sm, r)
        km = kap.max().item()
        row["cells"][str(t)] = {str(T): {"dec": argmin(lambda e: L_dec(e, g2, kap, T), km, T),
                                         "cs": argmin(lambda e: L_cs(e, g2, kap, T), km, T),
                                         "c0": argmin(lambda e: Lam(e, g2, kap, T), km, T)} for T in HS}
        del Sm, g2, kap; torch.cuda.empty_cache()
    res.append(row)
    msg = []
    for T in HS:
        c = row["cells"]
        msg.append(f"T{T} L(1)/L(ℓ) dec {c['1.0'][str(T)]['dec']['L']/c[str(l)][str(T)]['dec']['L']:.3f} "
                   f"cs {c['1.0'][str(T)]['cs']['L']/c[str(l)][str(T)]['cs']['L']:.3f} c0 {c['1.0'][str(T)]['c0']['L']/c[str(l)][str(T)]['c0']['L']:.3f}")
    print(f"{stem:16s} ℓ={l:.3f} | " + " | ".join(msg), flush=True)
    json.dump(res, open(outp, "w"), indent=1)
    del parts, P
print("LEVEL_LSTAR_DECAY_OK", st, len(res))

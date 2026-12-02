"""Fit measured gap(t) = s + A*eta_t^p (constant signal Δ s, floor Δ following the lr eta_t = 1 - t/9000) over t >= 2000.
p = 1 is the adiabatic floor; also free p. usage: python fit.py"""
import json, os
import numpy as np
from scipy.optimize import least_squares
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..")


def ev(f):
    return {j["step"]: j["eval_loss"] for j in (json.loads(l) for l in open(os.path.join(R, f))
                                                  if l.startswith("{") and '"event": "eval"' in l)}


out = {}
for pn, (a, b) in {"orig": ("polon_ablate/run0.out", "polon_ablate/run1.out"),
                   "rerun": ("polon_seed1/ref.out", "polon_seed1/d8.out")}.items():
    P, Q = ev(a), ev(b)
    t = np.array(sorted(k for k in P if k >= 2000)); y = np.array([Q[k] - P[k] for k in t]); e = 1 - t / 9000
    X = np.c_[np.ones_like(e), e]; (s, A), *_ = np.linalg.lstsq(X, y, rcond=None); r1 = y - X @ [s, A]
    f = lambda th: th[0] + th[1] * e ** th[2] - y
    th = least_squares(f, [s, A, 1.0], bounds=([-1, -1, 0.1], [1, 1, 5])).x
    out[pn] = dict(p1=dict(s=s, A=A, rms=float(np.sqrt((r1 ** 2).mean()))),
                   pfree=dict(s=th[0], A=th[1], p=th[2], rms=float(np.sqrt((f(th) ** 2).mean()))))
    print(f"{pn}: p=1: s {s:+.2e} A {A:+.2e} rms {out[pn]['p1']['rms']:.1e} | free p: s {th[0]:+.2e} A {th[1]:+.2e} "
          f"p {th[2]:.2f} rms {out[pn]['pfree']['rms']:.1e} | std of gap {y.std():.1e}")
json.dump(out, open(os.path.join(HERE, "fit.json"), "w"), indent=1, default=float)

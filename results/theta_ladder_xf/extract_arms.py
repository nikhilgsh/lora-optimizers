"""results/matched_states/extract_ladder.py with the damped_placement sweep arms added as rules (for the head-signal y[R]):
  "wht<k>"  whitened: polon's D^-1/2 and U, K -> (K + θ')/(1 + θ'), θ' = θ̃ d / tr D_r, θ̃ = k·δ
            (optim.py LowRankCurvatureWhitenLoRA._dmp_sync / _lowrank_group, verbatim algebra)
  "raw<k>"  raw: Y = (T̂ + θ̃ I)^-1. optim.py `_dmp_factor` forms S = D^-1/2 Λ^-1/2 (I + V C Vᵀ), Λ = 1 + θ̃/D_r,
            V = Λ^-1/2 U = Q R, C = R^-1 (Kc^-1/2 - I) R^-ᵀ, Kc = I + R (K - 1) Rᵀ, so I + V C Vᵀ = I + Q (Kc^-1/2 - I) Qᵀ.
            Here that root is taken by fp64 eigh of the k x k Kc (Kc = W κ Wᵀ) instead of the optimizer's fp32
            Newton-Schulz, giving the Metric form Dinv = D^-1/2 Λ^-1/2, U' = Q W (orthonormal), λ' = κ.
Also the theta rungs "th<theta>" as extract_ladder.py. usage: as extract_ladder.py.
"""
# SPLIT: n/a, same pipeline and sample split as extract_polon.py (noise batches for side moments; selects no directions here)
import runpy
import sys

import torch

from lora_playground import applied_metric as am
from lora_playground import metric_score as ms

EP = "/mnt/home/nghosh/lora/results/polon_spectra/extract_polon.py"
DELTA = 1e-4                       # polon's δ (extract_polon asserts ck.delta == 1e-4)


def mk_th(th):
    def rule(state, idx, s):
        f = am.side(state.ck, idx, s, "cand", dev=state.dev, dtype=state.dtype)
        q = state.ck.ps[idx]["Q" if s == "A" else "P"].to(state.dev, state.dtype)
        return ms.Metric(am.rdinv(q, th), f["U"], f["lam"], info={"l": 1.0, "delta": th})
    return rule


def mk_dmp(kind, k):
    tt = k * DELTA

    def rule(state, idx, s):
        f = am.side(state.ck, idx, s, "cand", dev=state.dev, dtype=state.dtype)    # polon's own Dinv, U, K
        Dinv, U, K = f["Dinv"], f["U"], f["lam"]
        q = state.ck.ps[idx]["Q" if s == "A" else "P"]
        th = tt if float(q.amax()) > 1e-30 else 0.0        # damping_theta guard
        Dr = Dinv.pow(-2)
        if kind == "wht":
            w = th * Dr.shape[0] / Dr.sum()
            return ms.Metric(Dinv, U, (K + w) / (1 + w), info={"l": 1.0, "placement": "whitened", "theta": th})
        lam = 1.0 + th / Dr
        Lh = lam.rsqrt()
        V = Lh[:, None] * U
        Qv, R = torch.linalg.qr(V)
        Kc = torch.eye(K.shape[0], dtype=K.dtype, device=K.device) + (R * (K - 1.0)[None, :]) @ R.T
        Kc = 0.5 * (Kc + Kc.T)
        kap, Wk = torch.linalg.eigh(Kc)
        assert bool((kap > 0).all()), float(kap.min())
        return ms.Metric(Dinv * Lh, Qv @ Wk, kap, info={"l": 1.0, "placement": "raw", "theta": th})
    return rule


for a in sys.argv:
    for R in a.split(","):
        if R.startswith("th"):
            ms.RULES[R] = mk_th(float(R[2:]))
        elif R.startswith(("raw", "wht")):
            ms.RULES[R] = mk_dmp(R[:3], float(R[3:]))
sys.argv = [EP] + sys.argv[1:]
runpy.run_path(EP, run_name="__main__")

"""NQM v3: momentum in the STEP, protocol A (fixed tokens, linear decay to 0, lr tuned per (arm, momentum, B)).
Follow-up to nqm_protocol.py (paper NQM) and nqm_protocol_v2.py (estimated conditioner, noise c = s h^q).

Per mode, with conditioner P (oracle h^-p, or the mean-field EMA of g^2 / of the momentum energy, as in v2) and
e_k = eta (1 - k/T) P_k:
    m'     = beta m + (1 - beta) g,            g = h theta + xi,  Var xi = c / B,  c = s h^q
    step   = a_m m' + a_g g                    heavy ball: a_m = 1/bc1, a_g = 0
                                               Nesterov:   a_m = beta/bc1, a_g = 1 - beta   (NAdam form)
    theta' = theta - e step                    bc1 = 1 - beta^(k+1) (bias-corrected momentum)
This is linear in (theta, m) with additive noise, so mean mu and covariance S of (theta, m) obey exactly
    mu' = M mu,  S' = M S M^T + b b^T c/B,
    M = [[1 - e h k1, -e a_m beta], [(1 - beta) h, beta]],  b = [-e k1, 1 - beta],  k1 = a_m (1 - beta) + a_g.
Loss per mode = h (mu_theta^2 + S_thth) / 2: bias = h mu_theta^2 / 2, variance = h S_thth / 2. Exact for the oracle
arms; the estimated arms replace the EMA of the squared quantity by the EMA of its expectation (mean-field in v):
E g^2 = h^2 (mu_th^2 + S_thth) + c/B,  E m_hat'^2 = (mu_m'^2 + S_mm') / bc1^2 (the momentum buffer of the step).
Stability: an lr is discarded if the 2x2 M ever has spectral radius > 1 on some mode (Jury: |det| <= 1 and
|tr| <= 1 + det); for beta = 0 this is the paper's e h <= 2.
Normalized variant ('norm'): e_k = eta (1 - k/T) P_k / sqrt(E|P step|^2) (mean-field norm, as the An variant of v1),
with the expected step energy computed exactly from (mu, S).

Arms: H25, H5 (oracle), g5 (whitening: EMA_{0.99} of g^2, ^-1/2), m25 (DiMuon: EMA_{0.99} of momentum energy, ^-1/4).
Momentum variants: none (beta 0), hb0.5, hb0.9, nag0.5, nag0.9.

    python scripts/theory/nqm_protocol_v3.py --out results/nqm_protocol
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from nqm_protocol_v2 import spectrum

torch.set_num_threads(4)
DT = torch.float64
BS = (16, 32, 64, 128, 256, 512, 1024)
ARMS = [("H25", 0.25, "H"), ("H5", 0.5, "H"), ("g5", 0.5, "g"), ("m25", 0.25, "m")]
MOMS = [("none", 0.0, "hb"), ("hb0.5", 0.5, "hb"), ("hb0.9", 0.9, "hb"), ("nag0.5", 0.5, "nag"), ("nag0.9", 0.9, "nag")]
B2 = 0.99


def run(sp, s, q, B, T, mults, normalized=False):
    """Returns bias, var per bin, shape (A, Mo, L, K); inf where unstable."""
    h = torch.tensor(sp["h"], dtype=DT)
    n = torch.tensor(sp["n"], dtype=DT)
    c = s * h ** q
    sig2 = c / B
    A, Mo, L, K = len(ARMS), len(MOMS), len(mults), len(h)
    sh = (A, Mo, L, K)
    p = torch.tensor([a[1] for a in ARMS], dtype=DT)[:, None, None, None]
    isH = torch.tensor([a[2] == "H" for a in ARMS])[:, None, None, None]
    isg = torch.tensor([a[2] == "g" for a in ARMS])[:, None, None, None]
    beta = torch.tensor([m[1] for m in MOMS], dtype=DT)[None, :, None, None]
    nag = torch.tensor([m[2] == "nag" for m in MOMS])[None, :, None, None]
    mult = torch.tensor(mults, dtype=DT)[None, None, :, None]
    Z0 = torch.tensor(sp["Z0"], dtype=DT)
    mth = torch.sqrt(2 * Z0 / n / h).expand(sh).clone()          # deterministic init, per mode
    mm = torch.zeros(sh, dtype=DT)
    Stt = torch.zeros(sh, dtype=DT)
    Stm = torch.zeros(sh, dtype=DT)
    Smm = torch.zeros(sh, dtype=DT)
    vref = h[0] ** 2 * mth[0, 0, 0, 0] ** 2 + sig2[0]              # E g_1^2 at init
    eta = mult * torch.where(isH, torch.ones((), dtype=DT), vref ** p)
    Hp = h ** (-p)
    v = torch.zeros(sh, dtype=DT)
    bad = torch.zeros((A, Mo, L), dtype=torch.bool)
    for k in range(T):
        bc1 = 1 - beta ** (k + 1)
        a_m = torch.where(nag, beta / bc1, 1 / bc1)
        a_g = torch.where(nag, 1 - beta, torch.zeros((), dtype=DT))
        k1 = a_m * (1 - beta) + a_g
        # moments of m' (independent of e)
        mm_new = (1 - beta) * h * mth + beta * mm
        Smm_new = ((1 - beta) * h) ** 2 * Stt + 2 * (1 - beta) * h * beta * Stm + beta ** 2 * Smm + (1 - beta) ** 2 * sig2
        Eg2 = h ** 2 * (mth ** 2 + Stt) + sig2
        Em2 = (mm_new ** 2 + Smm_new) / bc1 ** 2
        v = B2 * v + (1 - B2) * torch.where(isg, Eg2, Em2)
        Pk = torch.where(isH, Hp, (v / (1 - B2 ** (k + 1))) ** (-p))
        e = eta * (1 - k / T) * Pk
        if normalized:
            # E (step)^2 per mode: step = k1 h theta + a_m beta m + k1 xi
            ms = k1 * h * mth + a_m * beta * mm
            Es2 = ms ** 2 + (k1 * h) ** 2 * Stt + 2 * k1 * h * a_m * beta * Stm + (a_m * beta) ** 2 * Smm + k1 ** 2 * sig2
            nrm = torch.sqrt((n * Pk ** 2 * Es2).sum(-1, keepdim=True))
            if k == 0:
                n0 = nrm                                               # step norm fixed at its initial value
            e = e / nrm * n0
        M00 = 1 - e * h * k1
        M01 = -e * a_m * beta
        M10 = (1 - beta) * h
        M11 = beta
        b0 = -e * k1
        b1 = 1 - beta
        tr = M00 + M11
        det = M00 * M11 - M01 * M10
        bad |= ((det.abs() > 1 + 1e-12) | (tr.abs() > 1 + det + 1e-12)).any(-1)
        nth = M00 * mth + M01 * mm
        nm = M10 * mth + M11 * mm
        nStt = M00 ** 2 * Stt + 2 * M00 * M01 * Stm + M01 ** 2 * Smm + b0 ** 2 * sig2
        nStm = M00 * M10 * Stt + (M00 * M11 + M01 * M10) * Stm + M01 * M11 * Smm + b0 * b1 * sig2
        nSmm = M10 ** 2 * Stt + 2 * M10 * M11 * Stm + M11 ** 2 * Smm + b1 ** 2 * sig2
        mth, mm, Stt, Stm, Smm = nth, nm, nStt, nStm, nSmm
    inf = torch.tensor(float("inf"), dtype=DT)
    bias = torch.where(bad[..., None], inf, n * h * mth ** 2 / 2)
    var = torch.where(bad[..., None], inf, n * h * Stt / 2)
    return bias, var


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/nqm_protocol")
    ap.add_argument("--d", type=int, default=10000)
    ap.add_argument("--bins", type=int, default=60)
    ap.add_argument("--nlr", type=int, default=61)
    ap.add_argument("--qs", default="0.5,1")
    ap.add_argument("--cells", default="1:0.15:1024,1:0.5:1024,1.5:0.15:128,1.5:0.5:128,2:0.15:128,2:0.15:32,"
                                        "1:0.15:16384,1.5:0.15:1024")
    ap.add_argument("--T16s", default="1000,3000")
    ap.add_argument("--norm_qs", default="1")
    ap.add_argument("--time_one", action="store_true")
    a_ = ap.parse_args()
    mults = np.logspace(-5, np.log10(8.0), a_.nlr)
    cells = [tuple(float(v) for v in c.split(":")) for c in a_.cells.split(",")]
    qs = [float(x) for x in a_.qs.split(",")]
    T16s = [int(x) for x in a_.T16s.split(",")]
    norm_qs = [float(x) for x in a_.norm_qs.split(",")] if a_.norm_qs else []
    if a_.time_one:
        cells, qs, T16s, norm_qs = cells[:1], [1.0], [3000], []
    out = dict(arms=[a[0] for a in ARMS], moms=[m[0] for m in MOMS], BS=BS, mults=mults.tolist(), runs=[])
    t0 = time.time()
    for (a, beta, B0) in cells:
        sp = spectrum(a, beta, a_.d, a_.bins)
        out.setdefault("bins_h", {})[f"{a}:{beta}"] = sp["h"].tolist()
        for q in qs:
            s = B0 * 2 * (sp["hmode"] * sp["z0mode"]).sum() / (sp["hmode"] ** q).sum()
            for normalized in ([False, True] if q in norm_qs else [False]):
                for T16 in (T16s[-1:] if normalized else T16s):
                    rec = dict(a=a, beta=beta, B0=B0, q=q, T16=T16, norm=normalized, L={}, lr={}, edge={}, split={})
                    for B in BS:
                        T = max(1, 16 * T16 // B)
                        bias, var = run(sp, s, q, B, T, mults, normalized)
                        Lt = (bias + var).sum(-1)                     # (A, Mo, L)
                        Lt = torch.where(torch.isfinite(Lt), Lt, torch.full_like(Lt, float("inf")))
                        j = Lt.argmin(-1)                             # (A, Mo)
                        rec["L"][B] = Lt.gather(-1, j[..., None])[..., 0].tolist()
                        rec["lr"][B] = [[float(mults[x]) for x in row] for row in j.tolist()]
                        rec["edge"][B] = [["low" if x == 0 else ("high" if x == len(mults) - 1 else "") for x in row]
                                          for row in j.tolist()]
                        if B in (16, 128):
                            idx = j[..., None, None].expand(-1, -1, 1, bias.shape[-1])
                            rec["split"][B] = dict(bias=bias.gather(2, idx)[:, :, 0].tolist(),
                                                   var=var.gather(2, idx)[:, :, 0].tolist())
                        if a_.time_one:
                            print(f"B={B} T={T} {time.time() - t0:.1f}s", flush=True)
                    out["runs"].append(rec)
                print(f"a={a} beta={beta} B0={B0} q={q} norm={normalized} done {time.time() - t0:.1f}s", flush=True)
    fn = "raw_v3_time_one.json" if a_.time_one else "results_v3.json"
    with open(os.path.join(a_.out, fn), "w") as f:
        json.dump(out, f)
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

"""NQM v4: STATE-DEPENDENT gradient noise, protocol A (fixed tokens, linear decay to 0, lr tuned per (arm, mom, B)).
Follow-up to nqm_protocol_v3.py (momentum in the step; same arms, same exact 2x2 moment recurrence, q = 1).

The paper's NQM fixes C. Here the per-mode single-query noise variance c_i(t) depends on the arm's own trajectory:
  fixed   c_i = s h_i                                                   (v3 reference)
  loss_k  c_i = s h_i (sig0^2 + k L(t)/L(0)) / (sig0^2 + k)            L = expected excess loss of this arm/run
  mode_k  c_i = s h_i (sig0^2 + k z_i(t)/z_i(0)) / (sig0^2 + k)        z_i = expected excess loss of mode i
  shape   c_i = s(t) h_i^q(t), q(t) = 1 - 0.5 k/T, s(t) keeps tr C = s sum h fixed
All start at the v3 noise (c_i(0) = s h_i, B0 calibration unchanged).

Where the approximation enters (MF): c_i(t) is a function of EXPECTATIONS (L(t) or z_i(t) of the ensemble), so
the moment recurrence stays closed. For loss_k this is exact as d -> infinity (L concentrates); for mode_k the true
model would use the realized residual of mode i, which fluctuates; the MC check (--mc) uses the REALIZED per-seed
quantities (loss: sum_i n_i h_i theta_i^2/2 of that seed; mode: h_i theta_i^2/2 of that seed) and compares.
Estimated conditioners are mean-field in v as in v2/v3.

Arms: H25, H5 (oracle), g5 (EMA_{0.99} of g^2, ^-1/2), m25 (EMA_{0.99} of momentum energy, ^-1/4).
Momentum: nag0.5, nag0.9 (Nesterov / NAdam form, bias-corrected).

    python scripts/theory/nqm_protocol_v4.py --out results/nqm_protocol
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from nqm_protocol_v2 import spectrum

torch.set_num_threads(4)
DT = torch.float64
BS = (16, 32, 64, 128, 256, 512, 1024)
ARMS = [("H25", 0.25, "H"), ("H5", 0.5, "H"), ("g5", 0.5, "g"), ("m25", 0.25, "m")]
MOMS = [("nag0.5", 0.5), ("nag0.9", 0.9)]
B2 = 0.99


def noise_fn(model, kappa, sig0, s, h, n, B, Z0mode):
    """Returns f(k, T, mth, Stt) -> per-mode single-query noise variance c (broadcast to state shape)."""
    sumh = (n * h).sum()
    L0 = (Z0mode * n).sum()

    def f(k, T, mth, Stt):
        if model == "fixed":
            return s * h
        if model == "shape":
            qt = 1 - 0.5 * k / T
            return s * sumh / (n * h ** qt).sum() * h ** qt
        z = h * (mth ** 2 + Stt) / 2                                        # per-mode expected excess loss
        if model == "loss":
            r = (n * z).sum(-1, keepdim=True) / L0
        else:
            r = z / Z0mode
        return s * h * (sig0 + kappa * r) / (sig0 + kappa)
    return f


def run(sp, s, B, T, mults, model, kappa, sig0):
    h = torch.tensor(sp["h"], dtype=DT)
    n = torch.tensor(sp["n"], dtype=DT)
    Z0 = torch.tensor(sp["Z0"], dtype=DT)
    Z0mode = Z0 / n
    A, Mo, L, K = len(ARMS), len(MOMS), len(mults), len(h)
    sh = (A, Mo, L, K)
    p = torch.tensor([a[1] for a in ARMS], dtype=DT)[:, None, None, None]
    isH = torch.tensor([a[2] == "H" for a in ARMS])[:, None, None, None]
    isg = torch.tensor([a[2] == "g" for a in ARMS])[:, None, None, None]
    beta = torch.tensor([m[1] for m in MOMS], dtype=DT)[None, :, None, None]
    mult = torch.tensor(mults, dtype=DT)[None, None, :, None]
    cf = noise_fn(model, kappa, sig0, s, h, n, B, Z0mode)
    mth = torch.sqrt(2 * Z0mode / h).expand(sh).clone()
    mm, Stt, Stm, Smm = (torch.zeros(sh, dtype=DT) for _ in range(4))
    vref = h[0] ** 2 * mth[0, 0, 0, 0] ** 2 + s * h[0] / B
    eta = mult * torch.where(isH, torch.ones((), dtype=DT), vref ** p)
    Hp = h ** (-p)
    v = torch.zeros(sh, dtype=DT)
    bad = torch.zeros((A, Mo, L), dtype=torch.bool)

    def bnoise(c):
        return (n * c / B).sum(-1) * B / (n * h ** 2 * (mth ** 2 + Stt)).sum(-1)   # tr C / |grad L|^2 (per query)
    bn0 = bnoise(cf(0, T, mth, Stt))
    for k in range(T):
        sig2 = cf(k, T, mth, Stt) / B
        bc1 = 1 - beta ** (k + 1)
        a_m = beta / bc1
        a_g = 1 - beta
        k1 = a_m * (1 - beta) + a_g
        mm_new = (1 - beta) * h * mth + beta * mm
        Smm_new = ((1 - beta) * h) ** 2 * Stt + 2 * (1 - beta) * h * beta * Stm + beta ** 2 * Smm + (1 - beta) ** 2 * sig2
        Eg2 = h ** 2 * (mth ** 2 + Stt) + sig2
        Em2 = (mm_new ** 2 + Smm_new) / bc1 ** 2
        v = B2 * v + (1 - B2) * torch.where(isg, Eg2, Em2)
        Pk = torch.where(isH, Hp, (v / (1 - B2 ** (k + 1))) ** (-p))
        e = eta * (1 - k / T) * Pk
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
    bn_ratio = bnoise(cf(T, T, mth, Stt)) / bn0
    inf = torch.tensor(float("inf"), dtype=DT)
    bias = torch.where(bad[..., None], inf, n * h * mth ** 2 / 2)
    var = torch.where(bad[..., None], inf, n * h * Stt / 2)
    return bias, var, bn_ratio


def mc_run(sp, s, B, T, lrs, model, kappa, sig0, S, seed):
    """Monte Carlo with REALIZED state-dependent noise, momentum nag form, lrs: (A, Mo, L). Returns per-seed loss."""
    dt = torch.float32
    g_ = torch.Generator().manual_seed(seed)
    h = torch.tensor(sp["h"], dtype=dt)
    n = torch.tensor(sp["n"], dtype=dt)
    Z0mode = torch.tensor(sp["Z0"], dtype=dt) / n
    A, Mo, L = lrs.shape
    K = len(h)
    sh = (A, Mo, L, S, K)
    p = torch.tensor([a[1] for a in ARMS], dtype=dt)[:, None, None, None, None]
    isH = torch.tensor([a[2] == "H" for a in ARMS])[:, None, None, None, None]
    isg = torch.tensor([a[2] == "g" for a in ARMS])[:, None, None, None, None]
    beta = torch.tensor([m[1] for m in MOMS], dtype=dt)[None, :, None, None, None]
    th = torch.sqrt(2 * Z0mode / h).expand(sh).clone()
    m = torch.zeros(sh, dtype=dt)
    v = torch.zeros(sh, dtype=dt)
    vref = h[0] ** 2 * th[0, 0, 0, 0, 0] ** 2 + s * h[0] / B
    eta = lrs.to(dt)[..., None, None] * torch.where(isH, torch.ones((), dtype=dt), vref ** p)
    Hp = h ** (-p)
    sumh = (n * h).sum()
    L0 = (Z0mode * n).sum()
    for k in range(T):
        if model == "fixed":
            c = s * h
        elif model == "shape":
            qt = 1 - 0.5 * k / T
            c = s * sumh / (n * h ** qt).sum() * h ** qt
        else:
            z = h * th ** 2 / 2                                                   # realized
            r = (n * z).sum(-1, keepdim=True) / L0 if model == "loss" else z / Z0mode
            c = s * h * (sig0 + kappa * r) / (sig0 + kappa)
        xi = torch.randn(1, 1, 1, S, K, generator=g_, dtype=dt)
        g = h * th + torch.sqrt(c / B) * xi
        m = beta * m + (1 - beta) * g
        mh = m / (1 - beta ** (k + 1))
        v = B2 * v + (1 - B2) * torch.where(isg, g * g, mh * mh)
        P = torch.where(isH, Hp, (v / (1 - B2 ** (k + 1)) + 1e-30) ** (-p))
        step = beta * mh + (1 - beta) * g
        th = th - eta * (1 - k / T) * P * step
        th = torch.nan_to_num(th, nan=1e18, posinf=1e18, neginf=-1e18).clamp(-1e18, 1e18)
    th = th.double()
    return (n.double() * h.double() * th ** 2 / 2).sum(-1)                         # (A, Mo, L, S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/nqm_protocol")
    ap.add_argument("--d", type=int, default=10000)
    ap.add_argument("--bins", type=int, default=40)
    ap.add_argument("--nlr", type=int, default=45)
    ap.add_argument("--q", type=float, default=1.0)
    ap.add_argument("--sig0", type=float, default=0.1, help="sig0^2 (relative floor of the noise level)")
    ap.add_argument("--models", default="fixed,loss1,loss10,mode1,mode10,shape")
    ap.add_argument("--cells", default="1:0.15:1024,1:0.5:1024,1.5:0.15:128,1.5:0.5:128,2:0.15:128,2:0.15:32,"
                                        "1:0.15:16384,1.5:0.15:1024")
    ap.add_argument("--T16s", default="1000,3000")
    ap.add_argument("--mc_cells", default="1:0.15:1024,1.5:0.15:128")
    ap.add_argument("--mc_models", default="loss10,mode10")
    ap.add_argument("--mc_T16", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=128)
    ap.add_argument("--time_one", action="store_true")
    a_ = ap.parse_args()
    mults = np.logspace(-5, np.log10(8.0), a_.nlr)
    cells = [tuple(float(v) for v in c.split(":")) for c in a_.cells.split(",")]
    models = a_.models.split(",")
    T16s = [int(x) for x in a_.T16s.split(",")]
    mc_cells = [tuple(float(v) for v in c.split(":")) for c in a_.mc_cells.split(",")] if a_.mc_cells else []
    if a_.time_one:
        cells, models, T16s, mc_cells = cells[:1], ["loss10"], [3000], []

    def parse(mname):
        if mname in ("fixed", "shape"):
            return mname, 0.0
        return ("loss" if mname.startswith("loss") else "mode"), float(mname[4:])

    out = dict(arms=[a[0] for a in ARMS], moms=[m[0] for m in MOMS], BS=BS, mults=mults.tolist(), sig0=a_.sig0,
               q=a_.q, runs=[], mc=[])
    t0 = time.time()
    sps = {}
    for (a, beta, B0) in cells:
        sp = sps.setdefault((a, beta), spectrum(a, beta, a_.d, a_.bins))
        out.setdefault("bins_h", {})[f"{a}:{beta}"] = sp["h"].tolist()
        s = B0 * 2 * (sp["hmode"] * sp["z0mode"]).sum() / (sp["hmode"] ** a_.q).sum()
        for mname in models:
            model, kappa = parse(mname)
            for T16 in T16s:
                rec = dict(a=a, beta=beta, B0=B0, model=mname, T16=T16, L={}, lr={}, edge={}, split={}, bn_ratio={})
                for B in BS:
                    T = max(1, 16 * T16 // B)
                    bias, var, bnr = run(sp, s, B, T, mults, model, kappa, a_.sig0)
                    Lt = (bias + var).sum(-1)
                    Lt = torch.where(torch.isfinite(Lt), Lt, torch.full_like(Lt, float("inf")))
                    j = Lt.argmin(-1)
                    rec["L"][B] = Lt.gather(-1, j[..., None])[..., 0].tolist()
                    rec["lr"][B] = [[float(mults[x]) for x in row] for row in j.tolist()]
                    rec["edge"][B] = [["low" if x == 0 else ("high" if x == len(mults) - 1 else "") for x in row]
                                      for row in j.tolist()]
                    rec["bn_ratio"][B] = bnr.gather(-1, j[..., None])[..., 0].tolist()
                    if B in (16, 128):
                        idx = j[..., None, None].expand(-1, -1, 1, bias.shape[-1])
                        rec["split"][B] = dict(bias=bias.gather(2, idx)[:, :, 0].tolist(),
                                               var=var.gather(2, idx)[:, :, 0].tolist())
                    if a_.time_one:
                        print(f"B={B} T={T} {time.time() - t0:.1f}s", flush=True)
                out["runs"].append(rec)
            print(f"a={a} beta={beta} B0={B0} model={mname} done {time.time() - t0:.1f}s", flush=True)
    # ---- MC check: realized state-dependent noise, at the MF-tuned lr x 2^{-1..1}, B16 and B128
    lad = 2.0 ** np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    for (a, beta, B0) in mc_cells:
        sp = sps.setdefault((a, beta), spectrum(a, beta, a_.d, a_.bins))
        s = B0 * 2 * (sp["hmode"] * sp["z0mode"]).sum() / (sp["hmode"] ** a_.q).sum()
        for mname in a_.mc_models.split(","):
            model, kappa = parse(mname)
            rec = dict(a=a, beta=beta, B0=B0, model=mname, T16=a_.mc_T16, L={}, se={}, L_mf={})
            for B in (16, 128):
                T = 16 * a_.mc_T16 // B
                bias, var, _ = run(sp, s, B, T, mults, model, kappa, a_.sig0)
                Lt = (bias + var).sum(-1)
                Lt = torch.where(torch.isfinite(Lt), Lt, torch.full_like(Lt, float("inf")))
                j = Lt.argmin(-1)
                rec["L_mf"][B] = Lt.gather(-1, j[..., None])[..., 0].tolist()
                centre = torch.tensor(mults, dtype=DT)[j]                              # (A, Mo)
                fin = torch.isfinite(Lt)                                               # MF stability guard
                jmax = (fin * torch.arange(len(mults))).amax(-1)
                lrs = torch.minimum(centre[..., None] * torch.tensor(lad, dtype=DT),
                                    torch.tensor(mults, dtype=DT)[jmax][..., None])
                ls = mc_run(sp, s, B, T, lrs, model, kappa, a_.sig0, a_.seeds, seed=int(100 * a + B0 + B))
                Lm = ls.mean(-1)
                Lm = torch.where(torch.isfinite(Lm) & (Lm < 1e3), Lm, torch.full_like(Lm, float("inf")))
                jj = Lm.argmin(-1)
                rec["L"][B] = Lm.gather(-1, jj[..., None])[..., 0].tolist()
                rec["se"][B] = (ls.gather(2, jj[..., None, None].expand(-1, -1, 1, ls.shape[-1]))[:, :, 0].std(-1)
                                / math.sqrt(a_.seeds)).tolist()
                print(f"MC a={a} beta={beta} B0={B0} {mname} B={B} {time.time() - t0:.1f}s", flush=True)
            out["mc"].append(rec)
    fn = "raw_v4_time_one.json" if a_.time_one else "results_v4.json"
    with open(os.path.join(a_.out, fn), "w") as f:
        json.dump(out, f)
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

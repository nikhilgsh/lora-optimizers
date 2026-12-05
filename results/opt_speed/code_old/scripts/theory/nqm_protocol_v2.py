"""NQM under protocol A (fixed tokens, linear decay to 0, lr tuned per (arm, B)) with two departures from the
paper's assumptions (follow-up to scripts/theory/nqm_protocol.py):

  (1) ESTIMATED conditioner instead of P = H^p. Per mode, an Adam-style EMA (beta2 = 0.99, bias-corrected) of a
      squared minibatch quantity, raised to -p:
        src 'g': EMA of g^2          (whitening / PoLoRA-like conditioner source)
        src 'm': EMA of m^2, m = EMA_{beta1=0.9} of g, bias-corrected   (DiMuon-like: momentum energy)
      The update itself is the raw preconditioned gradient (no momentum in the step), so only the conditioner differs.
  (2) Noise not proportional to H: per-mode noise c_i = s h_i^q, q in {0, 0.5, 1}.
  (3) both.

Arms: sgd (p=0); H25, H5 (oracle P = H^p, the paper's model); g25, g5, m25, m5 (estimated, power p = 0.25 / 0.5).
Pairs reported: oracle (H5 vs H25), realistic (g5 vs m25: whitening from g^2, DiMuon from momentum energy),
same-source (g5 vs g25, m5 vs m25).

Two evaluators:
  MF  exact per-mode second-moment recurrence with the conditioner replaced by its EXPECTED EMA (mean-field in v):
      z_b' = (1 - e h)^2 z_b,  z_n' = (1 - e h)^2 z_n + e^2 h c / (2B),  e = eta_k v_hat^-p,
      E[g^2] = 2 h z + c/B,  E[m_hat^2] ~= 2 h z + kappa_k c/B (kappa_k = exact variance factor of the
      bias-corrected momentum noise; the signal part is taken as unfiltered). Exact for the oracle arms.
  MC  Monte Carlo, S seeds per mode, deterministic init theta0 = sqrt(2 z0/h) (deterministic teacher), common random
      numbers across arms and lrs; one representative mode per bin weighted by its mode count. Run on the cells with
      the largest protocol-A whitening gain, at the MF-tuned lr times 2^{-1.5..1.5}. Checks the mean-field.
Stability (MF): an lr whose trajectory ever has e_i h_i > 2 on some mode is discarded (the paper's constraint
eta h~_1 <= 2, applied to the time-varying estimated conditioner). MC: the same MF guard, evaluated on the MC lr ladder.
Bias/variance split per mode: bias = h (E theta)^2 / 2, variance = h Var(theta) / 2 (MF: z_b and z_n exactly).

Spectrum/signal as in nqm_protocol.py: h_i = i^-a, z0_i ~ i^(1-beta-a), sum z0 = 1, noise scale s set by the
initial simple noise scale B0 = tr(C) / |grad L|^2 = s sum h^q / (2 sum h z0).

    python scripts/theory/nqm_protocol_v2.py --out results/nqm_protocol
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

torch.set_num_threads(4)
BS = (16, 32, 64, 128, 256, 512, 1024)
ARMS = [("sgd", 0.0, "H"), ("H25", 0.25, "H"), ("H5", 0.5, "H"), ("g25", 0.25, "g"), ("g5", 0.5, "g"),
        ("m25", 0.25, "m"), ("m5", 0.5, "m")]
PAIRS = [("oracle", "H5", "H25"), ("realistic", "g5", "m25"), ("g_only", "g5", "g25"), ("m_only", "m5", "m25")]
B1, B2 = 0.9, 0.99


def spectrum(a, beta, d, nbins):
    i = np.arange(1, d + 1, dtype=np.float64)
    h = i ** (-a)
    z0 = i ** (1 - beta - a)
    z0 /= z0.sum()
    edges = np.unique(np.round(np.logspace(0, np.log10(d + 1), nbins + 1)).astype(int))
    hb, zb, n = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sl = slice(lo - 1, hi - 1)
        hb.append((h[sl] * z0[sl]).sum() / z0[sl].sum())
        zb.append(z0[sl].sum())
        n.append(hi - lo)
    return dict(h=np.array(hb), Z0=np.array(zb), n=np.array(n, float), hmode=h, z0mode=z0)


def arm_tensors(dt):
    p = torch.tensor([a[1] for a in ARMS], dtype=dt)[:, None, None]
    src = [a[2] for a in ARMS]
    isH = torch.tensor([s == "H" for s in src])[:, None, None]
    isg = torch.tensor([s == "g" for s in src])[:, None, None]
    return p, isH, isg


def kappa(k):
    """Var(m_hat_k) / Var(g) for iid noise, m = EMA_beta1, bias-corrected after k+1 updates."""
    return (1 - B1) ** 2 * (1 - B1 ** (2 * (k + 1))) / (1 - B1 ** 2) / (1 - B1 ** (k + 1)) ** 2


def mf_run(sp, s, q, B, T, mults, dt=torch.float64):
    """Mean-field-in-v recurrence. mults: (A, L) tensor of top-mode initial effective lrs. Returns Zb, Zn (A,L,K)."""
    h = torch.tensor(sp["h"], dtype=dt)
    n = torch.tensor(sp["n"], dtype=dt)
    c = s * h ** q                                                   # per-mode noise variance of one query
    p, isH, isg = arm_tensors(dt)
    A, L = mults.shape
    Zb = torch.tensor(sp["Z0"], dtype=dt).expand(A, L, -1).clone()
    Zn = torch.zeros_like(Zb)
    vref = 2 * h[0] * Zb[0, 0, 0] / n[0] + c[0] / B                 # E g_1^2 at init (per mode)
    eta = mults[..., None] * torch.where(isH, torch.ones(()), vref ** p)
    Hp = h ** (-p)                                                   # (A,1,K)
    vg = torch.zeros_like(Zb)
    vm = torch.zeros_like(Zb)
    bad = torch.zeros(A, L, dtype=torch.bool)
    for k in range(T):
        z = (Zb + Zn) / n
        sig = 2 * h * z
        vg = B2 * vg + (1 - B2) * (sig + c / B)
        vm = B2 * vm + (1 - B2) * (sig + kappa(k) * c / B)
        bc = 1 - B2 ** (k + 1)
        P = torch.where(isH, Hp, torch.where(isg, (vg / bc) ** (-p), (vm / bc) ** (-p)))
        e = eta * (1 - k / T) * P
        bad |= (e * h > 2).any(-1)                                   # paper's stability constraint eta h~ <= 2
        r = (1 - e * h) ** 2
        Zb = r * Zb
        Zn = r * Zn + e * e * n * h * c / (2 * B)
    inf = torch.tensor(float("inf"), dtype=dt)
    return torch.where(bad[..., None], inf, Zb), torch.where(bad[..., None], inf, Zn)


def mc_run(sp, s, q, B, T, mults, S, seed, dt=torch.float32):
    """Monte Carlo, one representative mode per bin (weight n_b), S seeds. mults (A, L). Returns per-seed loss
    (A, L, S) and per-bin bias / variance (A, L, K)."""
    g_ = torch.Generator().manual_seed(seed)
    h = torch.tensor(sp["h"], dtype=dt)
    n = torch.tensor(sp["n"], dtype=dt)
    c = s * h ** q
    p, isH, isg = arm_tensors(dt)
    A, L = mults.shape
    K = len(h)
    th = torch.sqrt(2 * torch.tensor(sp["Z0"], dtype=dt) / n / h).expand(A, L, S, K).clone()
    sd = torch.sqrt(c / B)
    z0b = (torch.tensor(sp["Z0"], dtype=dt) / n)[0]
    vref = 2 * h[0] * z0b + c[0] / B
    p4, isH4, isg4 = p[..., None], isH[..., None], isg[..., None]
    eta = (mults[..., None] * torch.where(isH, torch.ones((), dtype=dt), vref ** p))[..., None]   # (A,L,1,1)
    Hp = h[None, None, None, :] ** (-p4)
    m = torch.zeros_like(th)
    vg = torch.zeros_like(th)
    vm = torch.zeros_like(th)
    for k in range(T):
        xi = torch.randn(1, 1, S, K, generator=g_, dtype=dt)                     # common random numbers
        g = h * th + sd * xi
        m = B1 * m + (1 - B1) * g
        mh = m / (1 - B1 ** (k + 1))
        vg = B2 * vg + (1 - B2) * g * g
        vm = B2 * vm + (1 - B2) * mh * mh
        bc = 1 - B2 ** (k + 1)
        P = torch.where(isH4, Hp, torch.where(isg4, (vg / bc + 1e-30) ** (-p4), (vm / bc + 1e-30) ** (-p4)))
        th = th - eta * (1 - k / T) * P * g
        th = torch.nan_to_num(th, nan=1e18, posinf=1e18, neginf=-1e18).clamp(-1e18, 1e18)
    th = th.double()
    hd, nd = h.double(), n.double()
    loss_seed = (nd * hd * th ** 2 / 2).sum(-1)                                # (A,L,S)
    mean = th.mean(2)
    bias = nd * hd * mean ** 2 / 2
    var = nd * hd * th.var(2, unbiased=True) / 2
    return loss_seed, bias, var


def best(L):
    """L: (A, Lr) -> per arm (value, index, at_low_edge, at_high_edge)."""
    out = []
    for a in range(L.shape[0]):
        v = torch.where(torch.isfinite(L[a]), L[a], torch.full_like(L[a], float("inf")))
        j = int(torch.argmin(v))
        out.append((float(v[j]), j, j == 0, j == L.shape[1] - 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/nqm_protocol")
    ap.add_argument("--d", type=int, default=10000)
    ap.add_argument("--bins", type=int, default=100)
    ap.add_argument("--nlr", type=int, default=81)
    ap.add_argument("--qs", default="0,0.5,1")
    ap.add_argument("--cells", default="1:0.15:1024,1:0.5:1024,1.5:0.15:128,1.5:0.5:128,2:0.15:128,2:0.15:32,"
                                        "1:0.15:16384,1.5:0.15:1024")
    ap.add_argument("--T16s", default="1000,3000")
    ap.add_argument("--mc_cells", default="1:0.15:1024,1.5:0.15:128,2:0.15:32")
    ap.add_argument("--mc_T16", type=int, default=3000)
    ap.add_argument("--mc_qs", default="1,0.5")
    ap.add_argument("--mc_Bs", default="16,32,64,128,256")
    ap.add_argument("--seeds", type=int, default=128)
    ap.add_argument("--time_one", action="store_true")
    a_ = ap.parse_args()
    mults = np.logspace(-5, np.log10(8.0), a_.nlr)
    qs = [float(x) for x in a_.qs.split(",")]
    cells = [tuple(float(v) for v in c.split(":")) for c in a_.cells.split(",")]
    T16s = [int(x) for x in a_.T16s.split(",")]
    if a_.time_one:
        cells, T16s, qs = cells[:1], [3000], [1.0]
    t0 = time.time()
    out = dict(arms=[a[0] for a in ARMS], BS=BS, mults=mults.tolist(), mf=[], mc=[])
    sps = {}
    M = torch.tensor(mults, dtype=torch.float64)[None, :].expand(len(ARMS), -1)
    for (a, beta, B0) in cells:
        sp = sps.setdefault((a, beta), spectrum(a, beta, a_.d, a_.bins))
        for q in qs:
            s = B0 * 2 * (sp["hmode"] * sp["z0mode"]).sum() / (sp["hmode"] ** q).sum()
            for T16 in T16s:
                N = 16 * T16
                rec = dict(a=a, beta=beta, B0=B0, q=q, T16=T16, s=s, L={}, lr={}, edge={}, split={})
                for B in BS:
                    T = max(1, N // B)
                    Zb, Zn = mf_run(sp, s, q, B, T, M)
                    bb = best((Zb + Zn).sum(-1))
                    rec["L"][B] = [x[0] for x in bb]
                    rec["lr"][B] = [float(mults[x[1]]) for x in bb]
                    rec["edge"][B] = ["low" if x[2] else ("high" if x[3] else "") for x in bb]
                    if B in (16, 128):
                        rec["split"][B] = {ARMS[i][0]: dict(bias=Zb[i, bb[i][1]].tolist(), var=Zn[i, bb[i][1]].tolist())
                                           for i in range(len(ARMS))}
                    if a_.time_one:
                        print(f"MF B={B} T={T} {time.time() - t0:.1f}s", flush=True)
                out["mf"].append(rec)
            print(f"MF a={a} beta={beta} B0={B0} q={q} done {time.time() - t0:.1f}s", flush=True)
    out["bins_h"] = {f"{a}:{b}": sp["h"].tolist() for (a, b), sp in sps.items()}
    # ---------------- Monte Carlo check on the top-gain cells
    mc_cells = [tuple(float(v) for v in c.split(":")) for c in a_.mc_cells.split(",")]
    mc_qs = [float(x) for x in a_.mc_qs.split(",")]
    mc_Bs = [int(x) for x in a_.mc_Bs.split(",")]
    if a_.time_one:
        mc_cells, mc_qs, mc_Bs = mc_cells[:1], [1.0], [128]
    lad = 2.0 ** np.arange(-1.5, 1.51, 0.5)
    for (a, beta, B0) in mc_cells:
        sp = sps.setdefault((a, beta), spectrum(a, beta, a_.d, a_.bins))
        for q in mc_qs:
            s = B0 * 2 * (sp["hmode"] * sp["z0mode"]).sum() / (sp["hmode"] ** q).sum()
            N = 16 * a_.mc_T16
            rec = dict(a=a, beta=beta, B0=B0, q=q, T16=a_.mc_T16, L={}, se={}, lr={}, edge={}, split={}, L_mf={})
            for B in mc_Bs:
                T = max(1, N // B)
                Zb, Zn = mf_run(sp, s, q, B, T, M)
                bb = best((Zb + Zn).sum(-1))
                rec["L_mf"][B] = [x[0] for x in bb]
                centre = torch.tensor([mults[x[1]] for x in bb], dtype=torch.float32)
                Mmc = centre[:, None] * torch.tensor(lad, dtype=torch.float32)[None, :]
                ls, bias, var = mc_run(sp, s, q, B, T, Mmc, a_.seeds, seed=int(1000 * a + 10 * B0 + B))
                Zb2, _ = mf_run(sp, s, q, B, T, Mmc.double())               # same stability guard as MF
                ls = torch.where(torch.isfinite(Zb2.sum(-1))[..., None], ls, torch.full_like(ls, float("inf")))
                Lm = ls.mean(-1)
                bm = best(Lm)
                rec["L"][B] = [x[0] for x in bm]
                rec["se"][B] = [float(ls[i, bm[i][1]].std() / math.sqrt(a_.seeds)) for i in range(len(ARMS))]
                rec["lr"][B] = [float(Mmc[i, bm[i][1]]) for i in range(len(ARMS))]
                rec["edge"][B] = ["low" if x[2] else ("high" if x[3] else "") for x in bm]
                # paired SE of each pair's gain at the tuned lrs (common random numbers)
                names = [x[0] for x in ARMS]
                rec.setdefault("pair_se", {})[B] = {
                    pn: float((ls[names.index(x)][bm[names.index(x)][1]] - ls[names.index(y)][bm[names.index(y)][1]]).std()
                              / math.sqrt(a_.seeds)) for pn, x, y in PAIRS}
                rec["split"][B] = {ARMS[i][0]: dict(bias=bias[i, bm[i][1]].tolist(), var=var[i, bm[i][1]].tolist())
                                   for i in range(len(ARMS))}
                print(f"MC a={a} beta={beta} B0={B0} q={q} B={B} {time.time() - t0:.1f}s", flush=True)
            out["mc"].append(rec)
    fn = "raw_v2_time_one.json" if a_.time_one else "results_v2.json"
    with open(os.path.join(a_.out, fn), "w") as f:
        json.dump(out, f)
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

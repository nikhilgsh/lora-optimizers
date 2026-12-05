"""Noisy quadratic model (Zhang et al. 2019, arXiv 1907.04164, §3.1-3.3) run under several training protocols.

Question: the NQM says a stronger preconditioner P = H^p gains more at large batch (it raises the critical batch).
Our LLM/toy runs (fixed TOKEN budget, linear decay to 0, lr tuned per (optimizer, batch)) show the opposite.
Does the NQM itself predict our result when run under our protocol?

Model (paper eqns 1-3, 8): diagonal quadratic L = sum_i h_i theta_i^2 / 2, gradient query g = H theta + eps,
Cov(eps) = C/B, C = s H (Fisher-like, paper §3.5 sets C = H). Preconditioned SGD theta' = theta - eta H^-p g is
SGD on h~ = h^(1-p). Per mode, the expected excess loss z_i = h_i E[theta_i^2]/2 obeys exactly
    z_i' = (1 - eta h_i^(1-p))^2 z_i + eta^2 s h_i^(2-2p) / (2B)
(the same cell as scripts/diag/bandfit_lib.py / autolr curve_cells: z' = (1-eta lam)^2 z + eta^2 c / B with
lam = h^(1-p), c = s h^(2-2p)/2). No momentum (the paper: in the small-batch regime momentum = rescaled lr).

Spectrum and signal (mapped from scripts/toy/lora_teacher_ce.py): h_i = i^-a (h_1 = 1); the toy's teacher energy
along eigendirection i is |w*_i|^2 ~ i^(1-beta), so the initial excess loss per mode is z0_i ~ h_i |w*_i|^2 ~
i^(1-beta-a). Normalized so sum z0 = 1. (The NQM paper's own init theta ~ N(0, I) is beta = 1: z0_i ~ h_i.)
Noise scale s is set by the initial simple noise scale B0 = tr(C) / |grad L|^2 = s sum h / (2 sum h z0).

Modes: d = 10^4, aggregated into log-spaced bins in i (exact sums of z0 and h^(2-2p) per bin, bin curvature = the
z0-weighted mean of h), as in the paper (§3.7, 100 bins).

Protocols (all lr tuned on a log grid per (p, B), grid-edge optima flagged):
  A  fixed tokens N (T = N/B steps), linear decay eta_k = eta (1 - k/T), final loss       <- ours
  C  fixed tokens, constant eta, final loss
  D  fixed STEPS T = N/16 for every B, linear decay, final loss
  E  fixed steps, constant eta, final loss
  B  NQM's: constant eta tuned per horizon, minimal steps to reach a target loss; critical batch
  Ae / Ce  A / C with the EXTENSION conditioner v^-p from the expected gradient energy (Problem.run_energy)
  An       A with the step norm fixed: eta_eff,k = eta_k / sqrt(E|u_k|^2), u = H^-p g. Mean-field
     (deterministic-norm) approximation, E|u|^2 = sum h^-2p (2 h z_i + s h / B); not exact for finite d.

    python scripts/theory/nqm_protocol.py --out results/nqm_protocol
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

torch.set_num_threads(4)
DT = torch.float64
PS = (0.0, 0.25, 0.5)
BS = (16, 32, 64, 128, 256, 512, 1024)


def spectrum(a, beta, d, nbins):
    i = np.arange(1, d + 1, dtype=np.float64)
    h = i ** (-a)
    z0 = i ** (1 - beta - a)
    z0 /= z0.sum()
    edges = np.unique(np.round(np.logspace(0, np.log10(d + 1), nbins + 1)).astype(int))
    hb, zb, cnt, h2 = [], [], [], {p: [] for p in PS}
    for lo, hi in zip(edges[:-1], edges[1:]):
        sl = slice(lo - 1, hi - 1)
        w = z0[sl]
        hb.append((h[sl] * w).sum() / w.sum())
        zb.append(w.sum())
        cnt.append(hi - lo)
        for p in PS:
            h2[p].append((h[sl] ** (2 - 2 * p)).sum())
    return dict(h=np.array(hb), z0=np.array(zb), n=np.array(cnt),
                hnoise={p: np.array(v) for p, v in h2.items()}, sum_h=h.sum(), sum_hz=(h * z0).sum(),
                hmode=h, z0mode=z0)


class Problem:
    """Binned NQM, tensors shaped (P, LR, bins) for one batch size B."""

    def __init__(self, sp, s, B, lrs):
        self.h = torch.tensor(sp["h"], dtype=DT)
        self.z0 = torch.tensor(sp["z0"], dtype=DT)
        pp = torch.tensor(PS, dtype=DT)[:, None, None]
        self.lam = self.h[None, None, :] ** (1 - pp)                      # h^(1-p)
        self.q = torch.stack([torch.tensor(sp["hnoise"][p], dtype=DT) for p in PS])[:, None, :] * s / (2 * B)
        self.lrs = torch.tensor(lrs, dtype=DT)[None, :, None]
        # normalizer pieces: E|u|^2 = sum_bins [ 2 h^(1-2p) z_b ] + (s/B) sum_modes h^(1-2p)
        self.wz = 2 * self.h[None, None, :] ** (1 - 2 * pp)
        hm = torch.tensor(sp["hmode"], dtype=DT)
        self.unoise = torch.stack([(hm ** (1 - 2 * p)).sum() for p in PS])[:, None, None] * s / B
        self.n = torch.tensor(sp["n"], dtype=DT)[None, None, :]
        self.s_over_B = s / B

    def unorm(self, z):
        return torch.sqrt((self.wz * z).sum(-1, keepdim=True) + self.unoise)

    def run(self, T, decay, normalized=False):
        """Exact expected-loss recurrence; returns (bias part, noise part) per bin at step T, shapes (P, LR, bins)."""
        zb = self.z0.expand_as(self.lam).clone()
        zn = torch.zeros_like(zb)
        scale = 1.0 / self.unorm(zb) if normalized else 1.0
        base = self.lrs * scale
        for k in range(T):
            m = (1 - k / T) if decay else 1.0
            e = base * m
            if normalized:
                e = self.lrs * m / self.unorm(zb + zn)
            r = (1 - e * self.lam) ** 2
            zb = r * zb
            zn = r * zn + e * e * self.q
        return zb, zn

    def run_energy(self, T, decay, mults):
        """EXTENSION (not in the paper): conditioner from the expected gradient energy v_i = E g_i^2 =
        2 h_i z_i + s h_i / B, step e_i = eta v_i^-q with q = p (q = 1/4 ~ DiMuon, 1/2 ~ whitening/Adam).
        v depends on B and on the current loss, so the effective power on H moves with batch and training.
        Mean-field (expected v). eta = mult * v_1(0)^q, so e_1(0) = mult. Returns (bias, noise) per bin."""
        pp = torch.tensor(PS, dtype=DT)[:, None, None]
        h = self.h[None, None, :]
        lr = torch.tensor(mults, dtype=DT)[None, :, None]
        zb = self.z0.expand(len(PS), len(mults), -1).clone()
        zn = torch.zeros_like(zb)
        q = self.q[0:1] * 1.0                                                # p=0 row: s sum_i h_i^2 / (2B)
        sB = self.s_over_B
        v0 = 2 * h[..., :1] * zb[..., :1] / self.n[..., :1] + sB * h[..., :1]
        eta = lr * v0 ** pp
        for k in range(T):
            m = (1 - k / T) if decay else 1.0
            v = 2 * h * (zb + zn) / self.n + sB * h
            e = eta * m * v ** (-pp)
            r = (1 - e * h) ** 2
            zb = r * zb
            zn = r * zn + e * e * q
        return zb, zn

    def const_closed(self, Ts):
        """Constant-lr final loss for each horizon in Ts, closed form (paper eqn 4). Returns (P, LR, len(Ts))."""
        r = (1 - self.lrs * self.lam) ** 2                                 # (P, LR, bins)
        ss = self.lrs ** 2 * self.q / torch.clamp(1 - r, min=1e-300)
        Tt = torch.tensor(Ts, dtype=DT)
        out = []
        for t in Tt:
            rt = r ** t
            out.append((rt * self.z0 + (1 - rt) * ss).sum(-1))
        return torch.stack(out, -1)


def tune(L, lrs):
    """L: (P, LR). Best lr per p, grid-edge flag, and parabola-vertex refinement in ln lr."""
    L = L.numpy()
    res = []
    for pi in range(L.shape[0]):
        v = np.where(np.isfinite(L[pi]), L[pi], np.inf)
        j = int(np.argmin(v))
        edge = j in (0, len(lrs) - 1)
        res.append(dict(L=float(v[j]), lr=float(lrs[j]), j=j, edge=bool(edge)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/nqm_protocol")
    ap.add_argument("--d", type=int, default=10000)
    ap.add_argument("--bins", type=int, default=100)
    ap.add_argument("--nlr", type=int, default=81)
    ap.add_argument("--as", dest="As", default="1,1.5,2")
    ap.add_argument("--betas", default="0.15,0.5,1.0")
    ap.add_argument("--B0s", default="1024,16384")
    ap.add_argument("--T16s", default="1000,3000,9000")
    ap.add_argument("--Dprotocol_T16", type=int, default=3000, help="run protocol D only at this T16")
    ap.add_argument("--time_one", action="store_true")
    ap.add_argument("--tag", default="results")
    a_ = ap.parse_args()
    os.makedirs(a_.out, exist_ok=True)
    lrs = np.logspace(-5, np.log10(1.98), a_.nlr)               # eta * h~_1 < 2 for stability (h~_1 = 1)
    lrs_norm_mult = np.logspace(-4, 3, a_.nlr)                # normalized: eta / |u_0|, relative grid
    As = [float(x) for x in a_.As.split(",")]
    betas = [float(x) for x in a_.betas.split(",")]
    B0s = [float(x) for x in a_.B0s.split(",")]
    T16s = [int(x) for x in a_.T16s.split(",")]
    if a_.time_one:
        As, betas, B0s, T16s = As[:1], betas[:1], B0s[:1], T16s[-1:]
    results = []
    t0 = time.time()
    for a in As:
        for beta in betas:
            sp = spectrum(a, beta, a_.d, a_.bins)
            for B0 in B0s:
                s = B0 * 2 * sp["sum_hz"] / sp["sum_h"]
                cfg = dict(a=a, beta=beta, B0=B0, s=s)
                # ---- protocol B: steps to target, constant lr (closed form), on a wide batch ladder
                Tgrid = np.unique(np.round(np.logspace(0, 8, 600))).astype(float)
                stepsB = {}
                for B in [2 ** k for k in range(0, 17)]:
                    pr = Problem(sp, s, B, lrs)
                    Lt = pr.const_closed(Tgrid)                          # (P, LR, T)
                    stepsB[B] = Lt.amin(1).numpy()                       # tuned-lr loss vs horizon, (P, T)
                for T16 in T16s:
                    N = 16 * T16
                    rec = dict(cfg, T16=T16, N=N, A={}, C={}, D={}, E={}, An={}, Ae={}, Ce={}, modes={}, modes_e={})
                    for B in BS:
                        T = max(1, N // B)
                        pr = Problem(sp, s, B, lrs)
                        zb, zn = pr.run(T, decay=True)
                        LA = (zb + zn).sum(-1)
                        tA = tune(LA, lrs)
                        rec["A"][B] = tA
                        # mode split at the tuned lr: bias (signal left) and noise per bin
                        rec["modes"][B] = {str(p): dict(bias=zb[pi, tA[pi]["j"]].tolist(), noise=zn[pi, tA[pi]["j"]].tolist())
                                           for pi, p in enumerate(PS)}
                        rec["C"][B] = tune(pr.const_closed([T])[..., 0], lrs)
                        rec["E"][B] = tune(pr.const_closed([T16])[..., 0], lrs)
                        if T16 == a_.Dprotocol_T16 and not a_.time_one:
                            zb, zn = pr.run(T16, decay=True)
                            rec["D"][B] = tune((zb + zn).sum(-1), lrs)
                        # normalized-step variants: lr grid relative to the initial update norm
                        u0 = pr.unorm(pr.z0.expand_as(pr.lam))           # (P,1,1)
                        prn = Problem(sp, s, B, lrs_norm_mult)
                        prn.lrs = torch.tensor(lrs_norm_mult, dtype=DT)[None, :, None] * u0
                        for key, dec in (("An", True),):
                            zb, zn = prn.run(T, decay=dec, normalized=True)
                            rec[key][B] = tune((zb + zn).sum(-1), lrs_norm_mult)
                        for key, dec in (("Ae", True), ("Ce", False)):
                            zb, zn = pr.run_energy(T, dec, lrs)
                            rec[key][B] = tune((zb + zn).sum(-1), lrs)
                            if key == "Ae":
                                rec["modes_e"][B] = {str(p): dict(bias=zb[pi, rec[key][B][pi]["j"]].tolist(),
                                                                  noise=zn[pi, rec[key][B][pi]["j"]].tolist())
                                                     for pi, p in enumerate(PS)}
                        if a_.time_one:
                            print(f"B={B} T={T} elapsed {time.time() - t0:.1f}s", flush=True)
                    # protocol B target: the protocol-C loss of p=0.25 at B=16 for this N
                    target = rec["C"][16][1]["L"]
                    stp = {}
                    for B, Lt in stepsB.items():
                        row = []
                        for pi in range(len(PS)):
                            ok = np.nonzero(Lt[pi] <= target)[0]
                            row.append(float(Tgrid[ok[0]]) if len(ok) else float("inf"))
                        stp[B] = row
                    rec["B"] = dict(target=target, steps=stp)
                    rec["bins_h"] = sp["h"].tolist()
                    results.append(rec)
                    print(f"a={a} beta={beta} B0={B0} T16={T16} done {time.time() - t0:.1f}s", flush=True)
    with open(os.path.join(a_.out, "raw_time_one.json" if a_.time_one else a_.tag + ".json"), "w") as f:
        json.dump(dict(PS=PS, BS=BS, lrs=lrs.tolist(), d=a_.d, bins=a_.bins, results=results), f)
    print(f"total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

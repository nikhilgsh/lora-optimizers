"""Offline: can kl-lowrank-polar-lora's Nyström sketch Ny be updated on a stride of steps, and
stored in bf16, without losing the refresh's quality?

One refresh cycle of the training estimator on the recorded curvature stream (the dense
lr 1e-2 run, layer 7, 300 steps from step 8001): the sketch is re-seeded at step --reseed
from the rank-l Nyström + exact diagonal (Ω = [top-k eigenvectors | p Gaussian columns],
whitened by the diagonal, as `_refresh_members` does), then accumulates to the last step,
where it is reconstructed and scored against the true EMA there (closure 1 - KL/KL_diag of
the KL-selected diag + rank-k fit, and the whitened spectrum's max/min as `tails`).

Arms: stride s in --strides (update only on every s-th step, with weight 1 - β^s, decay β^s)
x storage in {fp32, bf16 round-to-nearest, bf16 stochastic rounding} of Ny between steps, plus the
"sum" protocol (fp32): every whitened sample is added to a running sum S over the s steps, and on the
s-th step the sketch takes S, scaled so its noise second moment is unbiased: Y += (1 - β^s) Sᵀ(S Ω) / s
(E[SᵀS] = s E[XᵀX] for independent zero-mean samples; the mean term is weighted s times too).
Two cheaper sketches (fp32, same strides): "core" keeps only the k x k core C = EMA[(Xw U)ᵀ(Xw U)] of the
top-k block Ω = [U | G] and the Gaussian block Y_G = EMA[Xwᵀ Xw G] (d x p), and reconstructs the refresh's
input as Y = [U C | Y_G] (dropping (I - UUᵀ) E[XwᵀXw] U, the part that rotates U); "fp32_p<n>" is the full
sketch with n oversample columns instead of --p (n in --ps); "fp32_r<m>" is the full sketch fed, on each sketching
step, a fresh uniform sample of m of the sample's rows (without replacement) scaled by sqrt(rows / m), so the
increment XsᵀXs Ω is unbiased for XᵀX Ω at m / rows of the g-side arithmetic (m in --rows).
Sketch-free live-basis arms (--live; fp32, --alt_strides): the only stored state is Y (d x ℓ), and the basis is
derived from it, U = orth(Y) (QR). Each sketching step forms U from Y, then Y ← b Y + (1 - b) XwᵀXw U (subspace
iteration under the EMA, so Y's out-of-span part rotates U toward the top eigenspace); the fit is the Rayleigh-Ritz
U sym(UᵀY) Uᵀ with U = orth(Y) of the final Y. "live": ℓ = k, seeded with Qw times the top-k eigenvectors; "livep":
ℓ = k + p, seeded with Qw Ω (the same Ω as the sketch arms), the KL-selected rank-k fit chooses among the ℓ Ritz pairs.
The Ritz core is projected onto the PSD cone (Y mixes increments taken under earlier bases, so sym(UᵀY) can be indefinite).
Eigenpair-only arms (--live; after 4-bit Shampoo, arXiv 2405.18144, Algorithm 1): the stored state is (U, λ), d x k and k.
Each sketching step forms b U diag(λ) Uᵀ + (1 - b) XwᵀXw on the span of [U | Xwᵀ] (thin QR, (k + r)² core, eigh) and keeps
the k Ritz pairs of largest KL score λ - 1 - log λ. "eig": U in fp32; "eig4": U stored 4-bit (linear-2 map, absmax blocks
of 64 rows per column) and rectified by one Björck step V ← 1.5 V - 0.5 V VᵀV before each use, as in the paper.
Quantization arms (--quant): "q8" / "q4" store U as the step does (`LowRankCurvatureWhitenLoRA._q8`: per column,
blocks of 64 rows, symmetric absmax, 127 / 7 levels) -- the probe's top block is the dequantized U from the reseed, and
the scored fit applies the dequantized top-k basis of the final fit (the step whitens with U, not with its fp32
original); "fp8_rn" / "fp8_sr" store Ny as float8 e4m3 (same 64-row absmax blocks scaled to 448) between steps, with
round-to-nearest or stochastic rounding; "q4_fp8_sr" combines both; "rad" replaces the Gaussian block G by
Rademacher ±1/√d columns (bf16 round-to-nearest Ny, as the bf16_rn arm); "q4l2" stores U with 4-bit Shampoo's
linear-2 map (16 levels ±(j/7)²) instead of q4's 15 linear levels; "nf4" (QLoRA normal-float levels), "nvfp4" (e2m1
levels, 16-row blocks, e4m3 block scales) and "had_nf4" / "had_l2" (random-sign Walsh-Hadamard rotation of U's rows
before quantizing, inverted after) are the same 4.5 bits per entry; every 4-bit format gets one Björck step (qfmt); "q4l2core" is q4l2 with the metric's
k x k core refit for the stored basis (Vkᵀ W Vk in fp32) instead of the fp32 eigenvalues.
Mixed-precision sketch arms (--quant): "resid8_{rn,sr}" / "residfp8_{rn,sr}" keep the fp32 core C = UᵀY (U = orth of the
probe's top block, fixed between refreshes) and store only the residual R = (I - UUᵀ)Y in int8 / float8 (64-row absmax
blocks, round-to-nearest or stochastic; "int8_{rn,sr}" is the control storing all of Y in int8; "q8resid8" combines int8 U (probe block and
applied basis, as "q8") with the int8 residual, split on the dequantized U itself, Y = U C + R, round-to-nearest;
"q8resid8qr" splits on the QR-orthonormalized dequantized U instead; "q4l2resid8" is the same with the 4-bit
linear-2 + Björck U of "q4l2"), updated as C += (1 - b) Uᵀ inc, R <- Q(b R + (1 - b)(I - UUᵀ) inc); Y = U C + R. The q4 arms' applied basis gets one Björck step
after dequantization (without it the 4-bit basis is non-orthonormal enough that I + U(K - 1)Uᵀ goes indefinite).
The exact diagonal EMA is updated every step in every arm (it is O(d), not the sketch).

Streams recorded from kl-lowrank-polar-lora (`LowRankCurvatureWhitenLoRA._lowrank_observe`) carry no dense
`Cd_{A,B}_before`: the exact EMA Q and its diagonal then start at zero, and --reseed must leave a long
burn-in (e.g. --reseed 150 on a 350-step stream: the zero start leaves β^150 = 0.22 of the EMA weight missing at the
reseed and β^350 = 0.03 at the scored step; the truth and every arm share that truncated weighting).

    python scripts/diag/sketch_stride.py --stream_dir <dir> --out results/kron_headroom/sketch_stride_step8000.json
"""
import argparse
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from structure_kl import damp, logdet, lowrank  # noqa: E402
from structured_rotation import tails  # noqa: E402
from head_tail import kl_best_scale  # noqa: E402
from nystrom_lowrank import nystrom, MODS  # noqa: E402


def bf16_rn(Y):
    return Y.float().to(torch.bfloat16).to(Y.dtype)


def bf16_sr(Y, gen):
    """Stochastic rounding of fp32 values to bf16: add uniform noise below the bf16 mantissa, truncate."""
    b = Y.float().contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, b.shape, generator=gen, device=b.device, dtype=torch.int32)
    return ((b + noise) & -65536).view(torch.float32).to(Y.dtype)


_L2 = None


def quant4_bjorck(U):
    """4-bit Shampoo's eigenvector storage round trip: per column, blocks of 64 rows scaled by their absmax, each value
    mapped to the nearest of the 16 linear-2 levels, dequantized, then one Björck orthonormalization step."""
    global _L2
    if _L2 is None or _L2.device != U.device:
        j = torch.arange(16, dtype=torch.float64, device=U.device)
        v = -1 + 2 * j / 15
        _L2 = torch.where(j < 7, -v.square(), torch.where(j == 7, torch.zeros_like(v), v.square())).sort().values
    d, k = U.shape
    pad = (-d) % 64
    X = torch.cat([U, U.new_zeros(pad, k)]) if pad else U
    X = X.T.reshape(k, -1, 64)
    sc = X.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    Z = (X / sc).contiguous()
    mid = 0.5 * (_L2[1:] + _L2[:-1])
    V = (_L2[torch.bucketize(Z, mid)] * sc).reshape(k, -1).T[:d]
    return 1.5 * V - 0.5 * V @ (V.T @ V)


def blockq(U, levels):
    """`LowRankCurvatureWhitenLoRA._q8` round trip with `levels` (127 = int8, 7 = int4): per column, 64-row absmax blocks."""
    d, k = U.shape
    pad = (-d) % 64
    X = torch.cat([U, U.new_zeros(pad, k)]) if pad else U
    X = X.view(-1, 64, k)
    sc = X.abs().amax(1, keepdim=True).clamp_min(1e-30) / levels
    return ((X / sc).round().clamp(-levels, levels) * sc).view(-1, k)[:d]


_F8 = {}


def fp8_q(Y, gen=None):
    """float8 e4m3 storage round trip of Y with 64-row absmax blocks per column scaled to 448; gen = stochastic
    rounding between the two neighbouring e4m3 magnitudes, None = round-to-nearest."""
    d, k = Y.shape
    pad = (-d) % 64
    X = (torch.cat([Y, Y.new_zeros(pad, k)]) if pad else Y).view(-1, 64, k)
    sc = X.abs().amax(1, keepdim=True).clamp_min(1e-30) / 448.0
    Z = (X / sc).float()
    if gen is None:
        R = Z.to(torch.float8_e4m3fn).float()
    else:
        if Y.device not in _F8:
            _F8[Y.device] = torch.arange(127, dtype=torch.uint8, device=Y.device).view(torch.float8_e4m3fn).float()
        tab = _F8[Y.device]
        a = Z.abs()
        c = a.to(torch.float8_e4m3fn).view(torch.uint8).long().clamp(0, 126)
        lo = torch.where(tab[c] > a, c - 1, c).clamp(0, 125)
        vl, vh = tab[lo], tab[lo + 1]
        up = torch.rand(a.shape, generator=gen, device=a.device) < (a - vl) / (vh - vl)
        R = torch.where(up, vh, vl).copysign(Z)
    return (R.to(Y.dtype) * sc).view(-1, k)[:d]


def lowrank_q(Q, k, levels):
    """structure_kl.lowrank with the top-k basis stored as the step stores U (blockq round trip)."""
    dvec = Q.diagonal()
    s = dvec.rsqrt()
    lam, V = torch.linalg.eigh(s.unsqueeze(1) * Q * s.unsqueeze(0))
    lam = lam.clamp_min(1e-12)
    g = lam.log().mean().exp()
    ln = lam / g
    idx = torch.argsort(ln - 1 - ln.log(), descending=True)[:k]
    Vk = qfmt(V[:, idx], levels) if isinstance(levels, str) else blockq(V[:, idx], levels)
    if not isinstance(levels, str) and levels < 127:    # int4: one Björck step V <- 1.5 V - 0.5 V VᵀV (as 4-bit Shampoo); int8 as the step stores it
        Vk = 1.5 * Vk - 0.5 * Vk @ (Vk.T @ Vk)
    eye = torch.eye(Q.shape[0], device=Q.device, dtype=Q.dtype)
    if levels == "q4l2core":    # fp32 k x k core refit for the stored basis: Vkᵀ W Vk / g instead of diag(ln)
        Ck = Vk.T @ (s.unsqueeze(1) * Q * s.unsqueeze(0)) @ Vk / g
        M = eye + Vk @ (Ck - torch.eye(Ck.shape[0], dtype=Q.dtype, device=Q.device)) @ Vk.T
    else:
        M = eye + (Vk * (ln[idx] - 1)) @ Vk.T
    h = dvec.sqrt()
    return g * h.unsqueeze(1) * M * h.unsqueeze(0)


QLEV = {"q8": 127, "q4": 7, "q4_fp8_sr": 7, "q8resid8": 127, "q8resid8qr": 127, "q8resid4_rn": 127, "q8resid4_sr": 127}


def _nf4_levels(dev):
    """QLoRA's NF4 construction from N(0,1) quantiles (offset 0.9677: 8 positive, 7 negative levels and an exact 0),
    scaled to max |level| = 1."""
    off = 0.9677
    pos = torch.special.ndtri(torch.linspace(off, 0.5, 9, dtype=torch.float64))[:-1]
    neg = -torch.special.ndtri(torch.linspace(off, 0.5, 8, dtype=torch.float64))[:-1]
    v = torch.cat([pos, torch.zeros(1, dtype=torch.float64), neg]).sort().values
    return (v / v.abs().max()).to(dev)


def _l2_levels(dev):
    j = torch.arange(16, dtype=torch.float64, device=dev)
    v = -1 + 2 * j / 15
    return torch.where(j < 7, -v.square(), torch.where(j == 7, torch.zeros_like(v), v.square())).sort().values


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def blockq_levels(U, L, block=64, fp8_scale=False):
    """Per column, `block`-row absmax blocks, each value to the nearest of the levels L (max |L| = 1). fp8_scale:
    NVFP4-style block scale stored as float8 e4m3 after a per-tensor fp32 normalization."""
    d, k = U.shape
    pad = (-d) % block
    X = (torch.cat([U, U.new_zeros(pad, k)]) if pad else U).view(-1, block, k)
    sc = X.abs().amax(1, keepdim=True).clamp_min(1e-30)
    if fp8_scale:
        g = sc.max() / 448.0
        sc = ((sc / g).to(torch.float8_e4m3fn).to(U.dtype) * g).clamp_min(1e-30)
    Z = (X / sc).clamp(-1, 1)
    L = L.to(U.dtype)
    V = L[torch.bucketize(Z.contiguous(), 0.5 * (L[1:] + L[:-1]))] * sc
    return V.view(-1, k)[:d]


_HS = {}


def hadamard_rows(X, inverse=False):
    """Random-sign normalized Walsh-Hadamard transform of the rows of X (d a power of 2): H D X / √d, or its inverse
    D H X / √d (H symmetric, H² = d I). Fixed signs per d (seed 0)."""
    d = X.shape[0]
    assert d & (d - 1) == 0, d
    if (d, X.device) not in _HS:
        g = torch.Generator(device="cpu").manual_seed(0)
        _HS[(d, X.device)] = (torch.randint(0, 2, (d, 1), generator=g) * 2 - 1).to(X.device, X.dtype)
    sg = _HS[(d, X.device)]
    Y = X if inverse else X * sg
    h = 1
    Y = Y.clone()
    while h < d:
        Y = Y.view(d // (2 * h), 2, h, -1)
        Y = torch.stack([Y[:, 0] + Y[:, 1], Y[:, 0] - Y[:, 1]], 1)
        h *= 2
    Y = Y.reshape(d, -1) / d ** 0.5
    return Y * sg if inverse else Y


def bjorck(V):
    return 1.5 * V - 0.5 * V @ (V.T @ V)


def qfmt(U, name):
    """Stored-U round trips at 4.5 bits per entry, each followed by one Björck step (as the step's `_dq4`)."""
    dev = U.device
    if name in ("q4l2", "q4l2resid8", "q4l2resid4"):
        V = blockq_levels(U, _l2_levels(dev))
    elif name == "nf4":
        V = blockq_levels(U, _nf4_levels(dev))
    elif name == "nvfp4":
        e = torch.tensor(_E2M1, dtype=torch.float64, device=dev) / 6.0
        V = blockq_levels(U, torch.cat([-e.flip(0)[:-1], e]), block=16, fp8_scale=True)
    elif name == "q4l2core":
        V = blockq_levels(U, _l2_levels(dev))
    elif name in ("had_nf4", "had_l2"):
        L = _nf4_levels(dev) if name == "had_nf4" else _l2_levels(dev)
        V = hadamard_rows(blockq_levels(hadamard_rows(U), L), inverse=True)
    else:
        raise ValueError(name)
    return bjorck(V.to(U.dtype))


QFMT = ("q4l2", "nf4", "nvfp4", "had_nf4", "had_l2", "q4l2core", "q4l2resid8", "q4l2resid4")
RESID = ("resid8_rn", "resid8_sr", "residfp8_rn", "residfp8_sr", "q8resid8", "q8resid8qr", "q4l2resid8",
         "q8resid4_rn", "q8resid4_sr", "q4l2resid4")
RAW8 = ("int8_rn", "int8_sr")


def int8_q(Y, gen=None, levels=127):
    """int8 storage round trip of Y, 64-row absmax blocks per column (`levels` levels each sign: 127 = int8,
    7 = int4); gen = stochastic rounding."""
    d, k = Y.shape
    pad = (-d) % 64
    X = (torch.cat([Y, Y.new_zeros(pad, k)]) if pad else Y).view(-1, 64, k)
    sc = X.abs().amax(1, keepdim=True).clamp_min(1e-30) / levels
    Z = X / sc
    Z = Z.round() if gen is None else (Z + torch.rand(Z.shape, generator=gen, device=Z.device, dtype=Z.dtype)).floor()
    return (Z.clamp(-levels, levels) * sc).view(-1, k)[:d]


def resid_q(R, sto, gen):
    g = gen if sto.endswith("_sr") else None
    if "resid4" in sto:     # q8resid4_{rn,sr}: int8 U split, 4-bit (7-level) residual in the same 64-row blocks
        return int8_q(R, g, levels=7)
    return (fp8_q if "fp8" in sto else int8_q)(R, g)


def kl_topk(w, V, k):
    sc = w - 1 - torch.log(w.clamp_min(1e-30))
    idx = sc.topk(k).indices
    return V[:, idx], w[idx]


def nystrom_pinv(Y, Om):
    """Y (ΩᵀY)₊ Yᵀ with the symmetrized core's non-positive eigenvalues dropped: the fallback when the
    Cholesky Nyström fails (the "core" arm's ΩᵀY carries GᵀUC where the truth has GᵀQU, so it need not be PSD)."""
    B = Om.T @ Y
    w, V = torch.linalg.eigh(0.5 * (B + B.T))
    keep = w > 1e-10 * w.abs().max()
    F = (Y @ V[:, keep]) * w[keep].rsqrt()
    return F @ F.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream_dir", default=None)
    ap.add_argument("--n_steps", type=int, default=0, help="use only the first n step files (0 = all)")
    ap.add_argument("--pairs", default="", help="comma subset of pair indices to score (one process per pair)")
    ap.add_argument("--merge", default="", help="comma list of per-pair --out files: write their rows + summary to --out")
    ap.add_argument("--ks", default="64,256")
    ap.add_argument("--p", type=int, default=64)
    ap.add_argument("--ps", default="32,16", help="extra oversample counts for the fp32_p<n> arms ('' = none)")
    ap.add_argument("--rows", default="", help="row-sample sizes m for the fp32_r<m> arms ('' = none)")
    ap.add_argument("--live", action="store_true", help="add the sketch-free live-basis arms live / livep")
    ap.add_argument("--quant", action="store_true", help="add the q8 / q4 / fp8_rn / fp8_sr / q4_fp8_sr arms")
    ap.add_argument("--reseed", type=int, default=100)
    ap.add_argument("--strides", default="1,2,4,8")
    ap.add_argument("--stores", default="", help="comma subset of the arms to run (default all)")
    ap.add_argument("--alt_strides", default="", help="strides for the core / fp32_p<n> arms (default --strides)")
    ap.add_argument("--no_tails", action="store_true", help="skip the whitened-spectrum tails (one eigvalsh per fit)")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.merge:
        rows = [r for f in a.merge.split(",") for r in json.load(open(f))["rows"]]
        summarize(rows, a)
        return
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    ks = [int(x) for x in a.ks.split(",")]
    strides = [int(x) for x in a.strides.split(",")]
    ps = [int(x) for x in a.ps.split(",") if x]
    rws = [int(x) for x in a.rows.split(",") if x]
    stores = (RESID + RAW8 if a.quant else ()) + (("fp32", "bf16_rn", "bf16_sr", "sum", "core") + tuple(f"fp32_p{n}" for n in ps)
              + tuple(f"fp32_r{m}" for m in rws) + (("live", "livep", "eig", "eig4") if a.live else ())
              + (("q8", "q4", "fp8_rn", "fp8_sr", "q4_fp8_sr", "rad") + QFMT if a.quant else ()))
    if a.stores:
        assert set(a.stores.split(",")) <= set(stores), a.stores
        stores = tuple(x for x in stores if x in a.stores.split(","))
    alt = [int(x) for x in a.alt_strides.split(",")] if a.alt_strides else strides
    run = lambda sd, sto: sd in alt if (sto == "core" or sto.startswith(("fp32_p", "fp32_r", "live", "eig"))) else True
    acc = {}
    files = sorted(glob.glob(os.path.join(a.stream_dir, "step_*.pt")))
    files = files[:a.n_steps] if a.n_steps else files
    first = torch.load(files[0], map_location="cpu")
    beta = first["curvature_beta"]
    sel = {int(x) for x in a.pairs.split(",")} if a.pairs else set(first["pairs"])
    keys = [(i, s) for i in sorted(first["pairs"]) if i in sel for s in ("A", "B")]
    def init(k):        # dense truth at the stream start, or a cold start at zero (see docstring)
        C = first["pairs"][k[0]].get(f"Cd_{k[1]}_before")
        if C is not None:
            return C.to(dev).double()
        g = first["pairs"][k[0]]["gA" if k[1] == "A" else "gB"]
        d = g.shape[1] if k[1] == "A" else g.shape[0]
        return torch.zeros(d, d, dtype=torch.float64, device=dev)
    Q = {k: init(k) for k in keys}
    cold = all(f"Cd_{k[1]}_before" not in first["pairs"][k[0]] for k in keys)
    print(f"{len(files)} steps, beta {beta}, truth init: {'zero (cold start)' if cold else 'Cd_before'}", flush=True)
    diag = {k: Q[k].diagonal().clone() for k in keys}
    st, s0 = {}, {}

    def sample(rec, side):
        if side == "A":
            g, Ci = rec["gA"].to(dev).double(), rec["CBinv"].to(dev).double()
        else:
            g, Ci = rec["gB"].to(dev).double().T, rec["CAinv"].to(dev).double()
        return torch.linalg.cholesky(0.5 * (Ci + Ci.T)).T @ g / Ci.shape[0] ** 0.5

    for t, f in enumerate(files):
        recs = torch.load(f, map_location="cpu", mmap=True)["pairs"]
        for k in keys:
            X = sample(recs[k[0]], k[1])
            Q[k].mul_(beta).add_(X.T @ X, alpha=1 - beta)
            diag[k].mul_(beta).add_(X.square().sum(0), alpha=1 - beta)
            if t + 1 == a.reseed:
                # re-seed from the truth (a sketch that had been running well), in the
                # coordinates whitened by the current diagonal, as a refresh does
                s0[k] = diag[k].clamp_min(1e-30).rsqrt()
                Qw = s0[k].unsqueeze(1) * Q[k] * s0[k].unsqueeze(0)
                W0, V = torch.linalg.eigh(0.5 * (Qw + Qw.T))
                d = Qw.shape[0]
                for kk in ks:
                    if kk >= d:
                        continue
                    oms = {}
                    for pp in [a.p] + ps:
                        ell = min(kk + pp, d)
                        Om = torch.cat([V[:, -kk:], torch.randn(d, ell - kk, dtype=Qw.dtype, device=dev)], 1)
                        oms[pp] = Om / Om.norm(dim=0, keepdim=True)
                    for sd in strides:
                        for sto in filter(lambda x: run(sd, x), stores):
                            Om = oms[int(sto[6:])] if sto.startswith("fp32_p") else oms[a.p]
                            if sto == "rad":    # Rademacher Gaussian block: ±1/√d entries (unit columns, 1 bit each)
                                R = torch.randint(0, 2, (d, Om.shape[1] - kk), generator=gen, device=dev).to(Qw.dtype)
                                Om = torch.cat([Om[:, :kk], (2 * R - 1) / d ** 0.5], 1)
                            if sto in QFMT:     # 4.5-bit stored-U formats (+ Björck), see qfmt
                                Om = torch.cat([qfmt(Om[:, :kk], sto), Om[:, kk:]], 1)
                            if sto in QLEV:     # the probe's top block is the stored (dequantized) U
                                Om = torch.cat([blockq(Om[:, :kk], QLEV[sto]), Om[:, kk:]], 1)
                            QO = Qw @ Om
                            if sto.startswith("live"):
                                st[(k, kk, sd, sto)] = [None, (QO[:, :kk] if sto == "live" else QO).clone()]
                                continue
                            if sto in RESID:    # fp32 core C = UᵀY on span(U), low-precision residual (I - UUᵀ)Y
                                # q8resid8: the split uses the stored (dequantized int8) U itself, as the step would
                                Uo = Om[:, :kk] if sto in ("q8resid8", "q4l2resid8", "q8resid4_rn", "q8resid4_sr", "q4l2resid4") else torch.linalg.qr(Om[:, :kk]).Q
                                C = Uo.T @ QO
                                st[(k, kk, sd, sto)] = [Om, Uo, C, resid_q(QO - Uo @ C, sto, gen)]
                                continue
                            if sto.startswith("eig"):
                                U0, l0 = kl_topk(W0, V, kk)
                                st[(k, kk, sd, sto)] = [None, quant4_bjorck(U0) if sto == "eig4" else U0.clone(), l0.clone()]
                                continue
                            st[(k, kk, sd, sto)] = ([Om, Om[:, :kk].T @ QO[:, :kk], QO[:, kk:]] if sto == "core"
                                                    else [Om, QO])
            elif t + 1 > a.reseed:
                Xw = X * s0[k].unsqueeze(0)
                since = t + 1 - a.reseed
                for sd in strides:      # "sum" protocol: running sum of the samples since the last sketch
                    acc[(k, sd)] = Xw.clone() if (since - 1) % sd == 0 else acc[(k, sd)] + Xw
                for kk in ks:
                    if kk >= Xw.shape[1]:
                        continue
                    for sd in strides:
                        if since % sd:
                            continue
                        b = beta ** sd
                        for sto in filter(lambda x: run(sd, x), stores):
                            if sto == "core":
                                Om, C, YG = st[(k, kk, sd, sto)]
                                P = Xw @ Om
                                C.mul_(b).add_(P[:, :kk].T @ P[:, :kk], alpha=1 - b)
                                YG.mul_(b).add_(Xw.T @ P[:, kk:], alpha=1 - b)
                                continue
                            if sto.startswith("eig"):
                                _, U, lam = st[(k, kk, sd, sto)]
                                Qb = torch.linalg.qr(torch.cat([U, Xw.T], 1)).Q
                                P = Qb.T @ U
                                R = Xw @ Qb
                                core = b * (P * lam) @ P.T + (1 - b) * (R.T @ R)
                                w2, V2 = torch.linalg.eigh(0.5 * (core + core.T))
                                Un, ln = kl_topk(w2, Qb @ V2, kk)
                                st[(k, kk, sd, sto)] = [None, quant4_bjorck(Un) if sto == "eig4" else Un, ln]
                                continue
                            if sto in RESID:
                                Om, Uo, C, R = st[(k, kk, sd, sto)]
                                inc = Xw.T @ (Xw @ Om)
                                ci = Uo.T @ inc
                                C.mul_(b).add_(ci, alpha=1 - b)
                                st[(k, kk, sd, sto)][3] = resid_q(b * R + (1 - b) * (inc - Uo @ ci), sto, gen)
                                continue
                            Om, Y = st[(k, kk, sd, sto)]
                            if sto.startswith("live"):
                                U = torch.linalg.qr(Y).Q
                                Y.mul_(b).add_(Xw.T @ (Xw @ U), alpha=1 - b)
                                continue
                            if sto == "sum":
                                S = acc[(k, sd)]
                                Y.mul_(b).add_(S.T @ (S @ Om), alpha=(1 - b) / sd)
                                continue
                            if sto.startswith("fp32_r"):
                                m = int(sto[6:])
                                idx = torch.randperm(Xw.shape[0], generator=gen, device=dev)[:m]
                                Xs = Xw[idx] * (Xw.shape[0] / m) ** 0.5
                                Y.mul_(b).add_(Xs.T @ (Xs @ Om), alpha=1 - b)
                                continue
                            Y.mul_(b).add_(Xw.T @ (Xw @ Om), alpha=1 - b)
                            if sto == "bf16_rn":
                                Y.copy_(bf16_rn(Y))
                            elif sto == "bf16_sr":
                                Y.copy_(bf16_sr(Y, gen))
                            elif sto == "rad" or sto in QFMT:
                                Y.copy_(bf16_rn(Y))
                            elif sto in RAW8:     # control: the whole Y in int8, no core / residual split
                                Y.copy_(int8_q(Y, gen if sto == "int8_sr" else None))
                            elif sto == "fp8_rn":
                                Y.copy_(fp8_q(Y))
                            elif sto in ("fp8_sr", "q4_fp8_sr"):
                                Y.copy_(fp8_q(Y, gen))
    rows = []
    for k in keys:
        T = damp(Q[k].float(), a.delta)
        ldQ = logdet(T)
        kd = kl_best_scale(T, torch.diag(T.diagonal()), ldQ)
        row = {"pair": k[0], "module": MODS[k[0] % 7], "side": k[1], "d": T.shape[0]}
        sq = s0[k].reciprocal().float()
        for kk in ks:
            if kk >= T.shape[0]:
                continue
            fits = {f"oracle{kk}": lowrank(T, kk)}
            for sd in strides:
                for sto in filter(lambda x: run(sd, x), stores):
                    if sto == "core":
                        Om, C, YG = st[(k, kk, sd, sto)]
                        Y = torch.cat([Om[:, :kk] @ C, YG], 1)
                    elif sto in RESID:
                        Om, Uo, C, R = st[(k, kk, sd, sto)]
                        Y = Uo @ C + R
                    elif sto.startswith("eig"):
                        _, U, lam = st[(k, kk, sd, sto)]
                        Om = Y = None
                    else:
                        Om, Y = st[(k, kk, sd, sto)]
                    if sto.startswith("eig"):
                        Ql = ((U * lam) @ U.T).float()
                    elif sto.startswith("live"):
                        U = torch.linalg.qr(Y).Q
                        M = U.T @ Y
                        w, V = torch.linalg.eigh(0.5 * (M + M.T))
                        F = (U @ V) * w.clamp_min(0).sqrt()
                        Ql = (F @ F.T).float()
                    else:
                        try:
                            Ql = nystrom(Y, Om).float()
                        except torch.linalg.LinAlgError:
                            Ql = nystrom_pinv(Y, Om).float()
                            row.setdefault("pinv_fallback", []).append(f"s{sd}_{sto}_{kk}")
                    Ql = sq.unsqueeze(1) * Ql * sq.unsqueeze(0)
                    Qs = Ql + torch.diag((diag[k].float() - Ql.diagonal()).clamp_min(0))
                    fits[f"s{sd}_{sto}_{kk}"] = (lowrank_q(damp(Qs, a.delta), kk, QLEV[sto]) if sto in QLEV
                                                 else lowrank_q(damp(Qs, a.delta), kk, sto) if sto in QFMT
                                                 else lowrank(damp(Qs, a.delta), kk))
            for n, S in fits.items():
                row[f"{n}_closed"] = 1 - kl_best_scale(T, S, ldQ) / kd
                if not a.no_tails:
                    row[f"{n}_hi"], row[f"{n}_lo"] = tails(T, 0.5 * (S + S.T))
        rows.append(row)
        print(json.dumps({kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in row.items()}), flush=True)
    summarize(rows, a)


def summarize(rows, a):
    names = list(dict.fromkeys(n[:-7] for r in rows for n in r if n.endswith("_closed")))
    summary = {n: {"closed_median": float(torch.tensor([r[f"{n}_closed"] for r in rows if f"{n}_closed" in r]).median()),
                   "closed_min": float(torch.tensor([r[f"{n}_closed"] for r in rows if f"{n}_closed" in r]).min()),
                   "worst_side": min((r for r in rows if f"{n}_closed" in r), key=lambda r: r[f"{n}_closed"])["module"]
                   + "_" + min((r for r in rows if f"{n}_closed" in r), key=lambda r: r[f"{n}_closed"])["side"],
                   "hi_median": (float("nan") if a.no_tails else
                                 float(torch.tensor([r[f"{n}_hi"] for r in rows if f"{n}_hi" in r]).median()))}
               for n in names}
    print(json.dumps({"summary": summary}, indent=1))
    json.dump(dict(args=vars(a), n_sides=len(rows), rows=rows, summary=summary), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

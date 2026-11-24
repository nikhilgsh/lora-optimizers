"""Gram-space PolarExpress msign with fp16 storage between products (optim.msign_gram_shared, precision "fp16k").

Same iteration as the fp32 path (`optim._polar_express_gram_multi` with gram_norm_eps): per matrix X (r x d, small side
r), c = 1 / ((‖X‖_F + eps) safety) from the first Gram's trace, R = c² X Xᵀ, Q = I, and per step (a, b, c_t)

    M = a I + b R + c_t R²,   Q <- M Q,   R <- (M R) M,
    restart (t = restart_at + 1, Q_r = Q): X1 = Q_r (c X), R = X1 X1ᵀ, Q = I     (in d-space, as the fp32 path)
    out = Q X1

With an output operand Y (Ys given, the recipe's cw_fold_apply) or a precomputed first Gram (grams_in, fold_2pass) the
restart is in r x r space instead, R = sym(c² Q_r G0 Q_rᵀ) with G0 = X Xᵀ formed at tf32x3 (~fp32), and
out = c (Q Q_r) Y: X is read once, by the first Gram, and nothing d-sized is written but the output.

What changes is where the bytes go. The r x r products are memory-bound at fp32, so R, M, Q and M R are stored in
fp16 (every product accumulates in fp32), M is formed in the R² product's epilogue (R² never reaches memory), and M Q
and M R are one kernel sharing the M tiles. Products whose result is not used are skipped: M Q while Q = I (Q <- M),
and the R update at the last step and at the step before the restart. The d-sized products: the first Gram reads the
fp32 X at TF32 operands (fp32 result, so its trace is the norm; upper tiles only); the restart product rounds c X to
fp16 as it loads it and writes X1 in fp16; the output product of a Y (not normalized, may exceed fp16's range) uses
TF32 operands. The r-space restart needs the ~fp32 first Gram: from a TF32 R0 it was up to 10x less accurate than the
TF32 path at Gram condition 1e6 (Q_r amplifies R0's error); the restart products are tf32x3 too.

Under torch.compile an input that Inductor has not yet realized (a fused pointwise result, e.g. the recipe's z) is
written to memory once PER USER-KERNEL ARGUMENT it is passed to (Triton 3.7 / torch 2.13: two kernels reading z, or one
kernel taking it in two slots, store z twice). So unused pointer slots get a one-element placeholder, never another
operand; the fp16 R is produced by a kernel (`_scast`), not a torch cast, so every r x r kernel reads one buffer; and
the Ys path reads X in one kernel only (the reason for its r-space restart: the d-space restart read z in a second
kernel, and the step wrote the recipe's z three times, cancelling the r x r savings).

fp16 has TF32's 10-bit mantissa, so operand rounding matches the production TF32 path; the difference is that the
fp16 path also rounds the stored intermediates. Accuracy against an fp64 run of the same iteration:
scripts/bench/msign_fp16k_bench.py.

`polar_express_gram_fp16k_ref` is the eager reference (same roundings, torch ops; runs on CPU) and the fallback where
the kernels do not apply.
"""
import torch

from lora_playground.kernels import triton_dot_ok

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

H = torch.float16


def _orient(Z):
    """(n, p, q) -> (n, r, d) view with r = min(p, q) (no copy), and whether Z was tall."""
    tall = Z.shape[-2] > Z.shape[-1]
    return (Z.transpose(-2, -1) if tall else Z), tall


def _dummy(like, dtype=None):
    """Placeholder for a kernel's unused pointer argument (see the module docstring)."""
    return torch.empty(1, device=like.device, dtype=dtype or like.dtype)


def _scale(R0, eps, safety_factor):
    tr = R0.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(0)
    return 1.0 / ((tr.sqrt() + eps) * safety_factor)           # (N,)


def _rr_ref(A, B, out_dtype, B2=None, E=None, coef=None):
    """`_rr`'s arithmetic in torch (fp32-accumulated products of fp16-valued operands)."""
    C = A.float() @ B.float()
    if E is not None:
        a, b, c = coef
        C = c * C + b * E.float() + a * torch.eye(C.shape[-1], device=C.device)
    C = C.to(out_dtype)
    return (C, (A.float() @ B2.float()).to(out_dtype)) if B2 is not None else C


def _fp16k_q(G0, coeffs, restart_at, eps, safety_factor, rr, scast, restart):
    """The fp16k iteration from an unscaled ~fp32 first Gram G0 (N, r, r), restart in r x r space: R = c² G0 (fp16),
    at the restart R = sym(c² Q_r G0 Q_rᵀ) from the fp16-valued Q_r (its rounding is a perturbation of Q, not an error
    of the restart: the Gram is exact for the Q_r that Q_total carries). Returns (Q_total, c): Q_total = Q_last Q_r
    (N, r, r) fp32 WITHOUT the scale c = 1 / ((‖X‖_F + eps) safety), (N,). `rr` / `scast` / `restart` (Q_r G0 Q_rᵀ
    in fp32): the kernels or their torch references."""
    N, r, dev = G0.shape[0], G0.shape[-1], G0.device
    cx = _scale(G0, eps, safety_factor)
    R = scast(G0, cx, sym=True)
    Q, Qr = None, None
    nsteps = len(coeffs)
    eye = lambda: torch.eye(r, dtype=H, device=dev).expand(N, r, r).contiguous()
    for t, (a, b, c) in enumerate(coeffs, start=1):
        if restart_at is not None and t == restart_at + 1:
            Qr = Q if Q is not None else eye()
            R = scast(restart(Qr, G0), cx, sym=True)
            Q = None
        M = rr(R, R, H, E=R, coef=(a, b, c))
        need_R = t != nsteps and t != restart_at
        if Q is None:
            Q = M
            MR = rr(M, R, H) if need_R else None
        elif need_R:
            Q, MR = rr(M, Q, H, B2=R)
        else:
            Q = rr(M, Q, H)
        if need_R:
            R = rr(MR, M, H)
    if Q is None:
        Q = eye()
    return (rr(Q, Qr, torch.float32) if Qr is not None else Q.float()), cx


# ── eager reference ─────────────────────────────────────────────────────────────────────────────────────────────────

def _scast_ref(G, cx, sym=False):
    """`_scast`'s arithmetic: fp16 of c² G (sym: of c² (G + Gᵀ) / 2)."""
    G = G.float()
    if sym:
        G = 0.5 * (G + G.transpose(-2, -1))
    return (G * cx.view(-1, 1, 1).square()).to(H)


def polar_express_gram_fp16k_ref(Zs, coeffs, restart_at=2, eps=1e-8, safety_factor=1.05, Ys=None, dweights=None,
                                 grams_in=None, return_q=False):
    """The kernel path's arithmetic with torch ops: f(a, b) = a.float() @ b.float() on fp16-valued operands is the
    fp32-accumulated product (fp16 -> fp32 and fp16 -> TF32 are exact); h = round to fp16. Returns fp32 outputs in
    the inputs' orientations. dweights: see `polar_express_gram_fp16k` (returns the parts instead); grams_in /
    return_q: see `polar_express_gram_fp16k`."""
    def f(a, b):
        return a.float() @ b.float()

    if grams_in is not None or Ys is not None:
        views, talls = zip(*[_orient(Z.float()) for Z in Zs])
        sizes = [v.shape[0] for v in views]
        G0 = (torch.cat([g.float() for g in grams_in]) if grams_in is not None
              else torch.cat([(v.double() @ v.double().transpose(-2, -1)).float() for v in views]))
        # the kernels' tf32x3 products are ~fp32; fp64 here so a CUDA fallback does not run them at TF32
        Qt, cx = _fp16k_q(G0, coeffs, restart_at, eps, safety_factor, rr=_rr_ref, scast=_scast_ref,
                          restart=lambda Qh, G: ((Qh.double() @ G.double()) @ Qh.double().transpose(-2, -1)).float())
        if grams_in is not None:
            return list((Qt * cx.view(-1, 1, 1)).split(sizes))
        outs = []
        for q, y, s, tall in zip(Qt.split(sizes), Ys, cx.split(sizes), talls):
            o = s.view(-1, 1, 1) * (q @ _orient(y.float())[0])
            outs.append(o.transpose(-2, -1) if tall else o)
        return outs

    views, talls = zip(*[_orient(Z.float()) for Z in Zs])
    sizes = [v.shape[0] for v in views]
    r = views[0].shape[-2]
    R0 = torch.cat([v @ v.transpose(-2, -1) for v in views])
    cx = _scale(R0, eps, safety_factor).view(-1, 1, 1)
    R = (R0 * cx.square()).to(H)
    eye = torch.eye(r, device=R.device).expand(R.shape[0], r, r)
    Q, Qr, X1 = None, None, None
    nsteps = len(coeffs)
    for t, (a, b, c) in enumerate(coeffs, start=1):
        if restart_at is not None and t == restart_at + 1:
            Qh = (eye if Q is None else Q).to(H)
            X1 = [f(q, (x * s).to(H)).to(H) for q, x, s in zip(Qh.split(sizes), views, cx.split(sizes))]
            R = torch.cat([f(x, x.transpose(-2, -1)) for x in X1]).to(H)
            if dweights is not None:
                Wd = [_wgram_ref(x, w) for x, w in zip(X1, dweights)]
            Qr, Q = Qh, None
        M = (c * f(R, R) + b * R.float() + a * eye).to(H)
        need_R = t != nsteps and t != restart_at
        Q = M if Q is None else f(M, Q).to(H)
        if need_R:
            R = f(f(M, R).to(H), M).to(H)
    Q = (eye if Q is None else Q).to(H)
    if dweights is not None:
        return list(Q.split(sizes)), X1, Wd
    outs = []
    if X1 is None:                            # no restart ran: out = c Q X0
        Qt = Q.float()
        for q, y, s, tall in zip(Qt.split(sizes), views, cx.split(sizes), talls):
            o = s * (q @ y)
            outs.append(o.transpose(-2, -1) if tall else o)
        return outs
    for q, x, tall in zip(Q.split(sizes), X1, talls):
        o = f(q, x)
        outs.append(o.transpose(-2, -1) if tall else o)
    return outs


def _wgram_ref(x, w):
    """W = x diag(w) xᵀ for fp16 x (n, r, d), w (n, d) fp32: the weighted operand x diag(w) split into an fp16 head
    and an fp16 tail (hi + lo = x w to ~2^-22 relative), each multiplied by the fp16 x with fp32 accumulation (the
    kernel's arithmetic)."""
    xw = x.float() * w[:, None, :]
    hi = xw.to(H)
    lo = (xw - hi.float()).to(H)
    xt = x.float().transpose(-2, -1)
    return hi.float() @ xt + lo.float() @ xt


# ── kernels ─────────────────────────────────────────────────────────────────────────────────────────────────────────

if triton is not None:
    @triton.jit
    def _rr_kernel(A, B, B2, E, C, C2, ca, cb, cc, r,
                   HAS2: tl.constexpr, POLY: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """Batched r x r: C = A B (POLY: C = ca I + cb E + cc A B), and with HAS2 also C2 = A B2 sharing A's tiles.
        Contiguous (N, r, r) operands; fp32 accumulation; stores cast to C's dtype."""
        pid = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        nt = r // BN
        pm = pid // nt
        pn = pid % nt
        base = b * r * r
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        a_ptr = A + base + rm[:, None] * r + rk[None, :]
        b_ptr = B + base + rk[:, None] * r + rn[None, :]
        b2_ptr = B2 + base + rk[:, None] * r + rn[None, :]
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        acc2 = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, r, BK):
            at = tl.load(a_ptr)
            acc += tl.dot(at, tl.load(b_ptr))
            if HAS2:
                acc2 += tl.dot(at, tl.load(b2_ptr))
            a_ptr += BK
            b_ptr += BK * r
            b2_ptr += BK * r
        off = base + rm[:, None] * r + rn[None, :]
        if POLY:
            e = tl.load(E + off).to(tl.float32)
            acc = cc * acc + cb * e + tl.where(rm[:, None] == rn[None, :], ca, 0.0)
        tl.store(C + off, acc.to(C.dtype.element_ty))
        if HAS2:
            tl.store(C2 + off, acc2.to(C2.dtype.element_ty))

    @triton.jit
    def _gram_kernel(X, S, C, Wd, CW, r, d, s_xb, s_xr, s_xd, s_cb, s_wb,
                     TF32: tl.constexpr, SCALE: tl.constexpr, WGT: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
        """C[b] = X_b X_bᵀ (r x r) for X (N, r, d) at any strides, upper tiles only (each also stored transposed).
        TF32: fp32 operands at TF32; else operands rounded to fp16 (after the per-matrix scale S[b] when SCALE).
        WGT (fp16 X, no SCALE): also CW[b] = X_b diag(Wd[b]) X_bᵀ in fp32 on the same X tiles, the weighted operand
        split into an fp16 head and tail (`_wgram_ref`)."""
        pid = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        nt = r // BM
        pm = pid // nt
        pn = pid % nt
        if pm > pn:
            return
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BM + tl.arange(0, BM)
        rk = tl.arange(0, BK)
        xa = X + b * s_xb + rm[:, None] * s_xr + rk[None, :] * s_xd
        xb = X + b * s_xb + rn[None, :] * s_xr + rk[:, None] * s_xd
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        if WGT:
            accw = tl.zeros((BM, BM), dtype=tl.float32)
        if SCALE:
            s = tl.load(S + b)
        for k in range(0, d, BK):
            ka = (k + rk) < d
            ta = tl.load(xa, mask=ka[None, :], other=0.0)
            tb = tl.load(xb, mask=ka[:, None], other=0.0)
            if TF32:
                acc += tl.dot(ta.to(tl.float32), tb.to(tl.float32), input_precision="tf32")
            else:
                if SCALE:
                    ta = ta * s
                    tb = tb * s
                acc += tl.dot(ta.to(tl.float16), tb.to(tl.float16))
                if WGT:
                    w = tl.load(Wd + b * s_wb + k + rk, mask=ka, other=0.0)
                    tw = ta.to(tl.float32) * w[None, :]
                    hi = tw.to(tl.float16)
                    lo = (tw - hi.to(tl.float32)).to(tl.float16)
                    tbh = tb.to(tl.float16)
                    accw += tl.dot(hi, tbh)
                    accw += tl.dot(lo, tbh)
            xa += BK * s_xd
            xb += BK * s_xd
        out = acc.to(C.dtype.element_ty)
        tl.store(C + b * s_cb + rm[:, None] * r + rn[None, :], out)
        if pm != pn:
            tl.store(C + b * s_cb + rn[None, :] * r + rm[:, None], out)
        if WGT:
            tl.store(CW + b * s_cb + rm[:, None] * r + rn[None, :], accw)
            if pm != pn:
                tl.store(CW + b * s_cb + rn[None, :] * r + rm[:, None], accw)

    @triton.jit
    def _left_kernel(Qm, X, S, O, r, d, s_xb, s_xr, s_xd, s_ob, s_or, s_od,
                     TF32: tl.constexpr, SCALE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                     BK: tl.constexpr):
        """O[b] = Q_b (s_b X_b): Q (N, r, r) contiguous, X (N, r, d) and O (N, r, d) at any strides.
        TF32: fp32 operands at TF32, scale in the epilogue; else X scaled, then rounded to fp16 as loaded."""
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        b = tl.program_id(2).to(tl.int64)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        q_ptr = Qm + b * r * r + rm[:, None] * r + rk[None, :]
        x_ptr = X + b * s_xb + rk[:, None] * s_xr + rn[None, :] * s_xd
        nmask = rn[None, :] < d
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        if SCALE:
            s = tl.load(S + b)
        for k in range(0, r, BK):
            qt = tl.load(q_ptr)
            xt = tl.load(x_ptr, mask=nmask, other=0.0)
            if TF32:
                acc += tl.dot(qt.to(tl.float32), xt.to(tl.float32), input_precision="tf32")
            else:
                if SCALE:
                    xt = xt * s
                acc += tl.dot(qt.to(tl.float16), xt.to(tl.float16))
            q_ptr += BK
            x_ptr += BK * s_xr
        if TF32 and SCALE:
            acc = acc * s
        tl.store(O + b * s_ob + rm[:, None] * s_or + rn[None, :] * s_od, acc.to(O.dtype.element_ty), mask=nmask)


if triton is not None:
    @triton.jit
    def _scast_kernel(G, S, O, r, SYM: tl.constexpr, BM: tl.constexpr):
        """O[b] = fp16(S[b]² G[b]) (SYM: of S[b]² (G[b] + G[b]ᵀ) / 2); G (N, r, r) fp32 contiguous."""
        pid = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        nt = r // BM
        rm = (pid // nt) * BM + tl.arange(0, BM)
        rn = (pid % nt) * BM + tl.arange(0, BM)
        base = b * r * r
        g = tl.load(G + base + rm[:, None] * r + rn[None, :])
        if SYM:
            g = 0.5 * (g + tl.load(G + base + rn[None, :] * r + rm[:, None]))
        s = tl.load(S + b)
        tl.store(O + base + rm[:, None] * r + rn[None, :], (g * (s * s)).to(O.dtype.element_ty))


def _scast(G, cx, sym=False, BM=64):
    N, r, _ = G.shape
    O = torch.empty((N, r, r), dtype=H, device=G.device)
    _scast_kernel[((r // BM) ** 2, N)](G, cx, O, r, SYM=sym, BM=BM, num_warps=4)
    return O


RR_CFG = dict(BM=64, BN=64, BK=64, num_warps=4, num_stages=3)
GRAM_CFG = dict(BM=128, BK=32, num_warps=8, num_stages=3)
# weighted Gram (two accumulators) and, on the dweights path, the first (TF32) Gram: 64-row tiles, measured on the
# fused DiMuon step (Llama-3.2-1B r256, RTX PRO 6000): Gram kernels 2.10 -> 1.54 ms (weighted) and a further
# -0.2 ms (TF32) against BM=128 / 8 warps. The default path keeps GRAM_CFG.
GRAMW_CFG = dict(BM=64, BK=32, num_warps=4, num_stages=3)
LEFT_CFG = dict(BM=128, BN=128, BK=32, num_warps=8, num_stages=3)


# Every kernel writes only to a fresh contiguous tensor allocated here and returned (never into a view, never into an
# aliased argument): under torch.compile a user kernel's mutated argument is functionalized (cloned), and a clone of
# a view need not keep the strides read at trace time. Unused pointer arguments get a read-only input.

def _rr(A, B, out_dtype, B2=None, E=None, coef=(0.0, 0.0, 0.0), cfg=None):
    cfg = cfg or RR_CFG
    N, r, _ = A.shape
    C = torch.empty((N, r, r), dtype=out_dtype, device=A.device)
    C2 = torch.empty((N, r, r), dtype=out_dtype, device=A.device) if B2 is not None else None
    grid = ((r // cfg["BM"]) * (r // cfg["BN"]), N)
    dmy = _dummy(A)
    _rr_kernel[grid](A, B, dmy if B2 is None else B2, dmy if E is None else E, C, dmy if C2 is None else C2,
                     float(coef[0]), float(coef[1]), float(coef[2]), r,
                     HAS2=B2 is not None, POLY=E is not None, **cfg)
    return (C, C2) if B2 is not None else C


def _gram(X, out_dtype, s=None, tf32=False, cfg=None, w=None):
    """X Xᵀ (n, r, r) for X (n, r, d) at any strides; s (n,) fp32 scale applied to X before rounding to fp16.
    w (n, d) fp32 (fp16 X, no s): returns (X Xᵀ, X diag(w) Xᵀ), the second fp32, from one kernel."""
    cfg = cfg or (GRAMW_CFG if w is not None else GRAM_CFG)
    n, r, d = X.shape
    C = torch.empty((n, r, r), dtype=out_dtype, device=X.device)
    CW = torch.empty((n, r, r), dtype=torch.float32, device=X.device) if w is not None else None
    BM = cfg["BM"] if r % cfg["BM"] == 0 else 64
    grid = ((r // BM) ** 2, n)
    dmy = _dummy(X, torch.float32)
    _gram_kernel[grid](X, dmy if s is None else s, C, dmy if w is None else w, dmy if CW is None else CW,
                       r, d, X.stride(0), X.stride(1), X.stride(2), C.stride(0), 0 if w is None else w.stride(0),
                       TF32=tf32, SCALE=s is not None, WGT=w is not None, BM=BM, BK=cfg["BK"],
                       num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    return C if w is None else (C, CW)


def _left(Qm, X, out_dtype, s=None, tf32=False, cfg=None):
    """Q (s X) as a fresh contiguous (n, r, d) tensor; Q (n, r, r) contiguous, X (n, r, d) at any strides."""
    cfg = cfg or LEFT_CFG
    n, r, d = X.shape
    O = torch.empty((n, r, d), dtype=out_dtype, device=X.device)
    BM = cfg["BM"] if r % cfg["BM"] == 0 else 64
    grid = (r // BM, triton.cdiv(d, cfg["BN"]), n)
    _left_kernel[grid](Qm, X, _dummy(X, torch.float32) if s is None else s, O, r, d, X.stride(0), X.stride(1), X.stride(2),
                       O.stride(0), O.stride(1), O.stride(2), TF32=tf32, SCALE=s is not None, BM=BM, BN=cfg["BN"],
                       BK=cfg["BK"], num_warps=cfg["num_warps"], num_stages=cfg["num_stages"])
    return O


def restart_product(h2=False):
    """The kernel path's r-space restart Q_r G0 Q_rᵀ (Q_r (N, r, r) fp16, G0 fp32): `kernels.gram.bmm` at tf32x3, or
    (h2) `kernels.gram.bmm_h2`, two fp16 products on a head/tail split of the fp32 operand."""
    from lora_playground.kernels.gram import bmm, bmm_h2
    if h2:
        return lambda Qh, G: bmm_h2(bmm_h2(Qh, G.float()), Qh.transpose(-2, -1))
    return lambda Qh, G: bmm(bmm(Qh, G), Qh.transpose(-2, -1))


def kernel_applies(Zs, Ys=None):
    """Shape / device conditions of the kernel path (the tl.dot capability is decided separately)."""
    if triton is None or not Zs:
        return False
    r = min(Zs[0].shape[-2:])
    return (r % 64 == 0 and all(Z.is_cuda and Z.dim() == 3 and min(Z.shape[-2:]) == r for Z in Zs)
            and (Ys is None or all(Y.shape == Z.shape for Y, Z in zip(Ys, Zs))))


def polar_express_gram_fp16k(Zs, coeffs, restart_at=2, eps=1e-8, safety_factor=1.05, Ys=None, kernel=None,
                             dweights=None, grams_in=None, return_q=False, restart_h2=False):
    """msign of each Z in `Zs` ((n_i, p_i, q_i), common small side r, not normalized), or msign(Z) T for Y = Z T when
    `Ys` is given; fp32 outputs in the inputs' orientations. `coeffs`: the (a, b, c) per step. kernel=None decides
    the tl.dot capability here (eager callers); a traced caller passes the decision it made outside the trace
    (True/False). Falls back to `polar_express_gram_fp16k_ref` where the kernels do not apply.
    dweights (one (n_i, d) fp32 per Z, d its large side; no Ys, a restart within the steps): return the output's
    parts instead, (Qs, X1s, Ws) per Z: the final Q (n_i, r, r) fp16 and the restart's X1 (n_i, r, d) fp16 (output
    = Q X1 in the small-side-first orientation), and W = X1 diag(w) X1ᵀ (fp32), formed in the kernel that forms
    X1's Gram. A caller then has ‖diag(u) (Q X1) diag(√w)‖²_F = Σ_i u_i² (Q W Qᵀ)_ii from r x r quantities and
    applies Q X1 itself (kernels/dimuon_fused.py).
    grams_in, return_q (together, no Ys; cw_lowp_gemms fold_2pass): one precomputed unscaled first Gram per Z
    (n_i, r, r), the Zs read only for their batch sizes; returns per Z the fp32 Q_total with the 1 / ((‖Z‖_F + eps)
    safety) scale folded in. Ys and grams_in restart in r x r space (`_fp16k_q`).
    restart_h2 (Ys / grams_in, kernel path): the r-space restart's two products Q_r G0 and (Q_r G0) Q_rᵀ by
    `kernels.gram.bmm_h2` (Q_r is fp16: two fp16 products on a head/tail split of the fp32 operand) instead of `bmm`
    at tf32x3 (three TF32 products), ~fp32 either way."""
    if grams_in is not None or return_q:
        if grams_in is None or not return_q or Ys is not None:
            raise ValueError("grams_in / return_q go together, without Ys")
        if kernel is None:
            kernel = grams_in[0].is_cuda and triton_dot_ok(grams_in[0].device.index or 0)
        r = grams_in[0].shape[-1]
        if not (kernel and triton is not None and grams_in[0].is_cuda and r % 64 == 0):
            return polar_express_gram_fp16k_ref(Zs, coeffs, restart_at, eps, safety_factor, grams_in=grams_in,
                                                return_q=True)
        G0 = torch.cat([g.float() for g in grams_in])
        Qt, cx = _fp16k_q(G0, coeffs, restart_at, eps, safety_factor, rr=_rr, scast=_scast,
                          restart=restart_product(restart_h2))
        return list((Qt * cx.view(-1, 1, 1)).split([Z.shape[0] for Z in Zs]))
    Zs = [Z.float() for Z in Zs]
    Ys = None if Ys is None else [Y.float() for Y in Ys]
    if dweights is not None and (Ys is not None or restart_at is None or len(coeffs) < restart_at + 1):
        raise ValueError("dweights needs no Ys and a restart within the steps")
    if kernel is None:
        kernel = bool(Zs) and Zs[0].is_cuda and triton_dot_ok(Zs[0].device.index or 0)
    if not (kernel and kernel_applies(Zs, Ys)):
        return polar_express_gram_fp16k_ref(Zs, coeffs, restart_at, eps, safety_factor, Ys, dweights)
    views, talls = zip(*[_orient(Z) for Z in Zs])
    sizes = [v.shape[0] for v in views]
    offs = [sum(sizes[:i]) for i in range(len(sizes))]
    N, r, dev = sum(sizes), views[0].shape[-2], views[0].device
    if Ys is not None:      # X read once (the tf32x3 first Gram), restart in r x r space, out = c (Q Q_r) Y at TF32
        from lora_playground.kernels.gram import gram_corr
        G0 = torch.cat([gram_corr(v, precision="tf32x3") for v in views])
        Qt, cx = _fp16k_q(G0, coeffs, restart_at, eps, safety_factor, rr=_rr, scast=_scast,
                          restart=restart_product(restart_h2))
        outs = [_left(Qt[o:o + n], _orient(y)[0], torch.float32, s=cx[o:o + n], tf32=True)
                for y, o, n in zip(Ys, offs, sizes)]
        return [o.transpose(-2, -1) if tall else o for o, tall in zip(outs, talls)]
    R0 = torch.cat([_gram(v, torch.float32, tf32=True, cfg=None if dweights is None else GRAMW_CFG) for v in views])
    cx = _scale(R0, eps, safety_factor)
    R = _scast(R0, cx)
    Q, Qr, X1 = None, None, None
    nsteps = len(coeffs)
    for t, (a, b, c) in enumerate(coeffs, start=1):
        if restart_at is not None and t == restart_at + 1:
            Qh = Q if Q is not None else torch.eye(r, dtype=H, device=dev).expand(N, r, r).contiguous()
            X1 = [_left(Qh[o:o + n], v, H, s=cx[o:o + n]) for v, o, n in zip(views, offs, sizes)]
            # fp32 Grams rounded by `_scast` (scale 1): the same fp16 values as a direct fp16 store, but one realized
            # buffer for the r x r kernels instead of a pending cat
            if dweights is None:
                R = _scast(torch.cat([_gram(x1, torch.float32) for x1 in X1]), torch.ones(N, device=dev))
            else:
                RW = [_gram(x1, torch.float32, w=w.float().contiguous()) for x1, w in zip(X1, dweights)]
                R = _scast(torch.cat([c for c, _ in RW]), torch.ones(N, device=dev))
                Wd = [cw for _, cw in RW]
            Qr, Q = Qh, None
        M = _rr(R, R, H, E=R, coef=(a, b, c))
        need_R = t != nsteps and t != restart_at
        if Q is None:
            Q = M
            MR = _rr(M, R, H) if need_R else None
        elif need_R:
            Q, MR = _rr(M, Q, H, B2=R)
        else:
            Q = _rr(M, Q, H)
        if need_R:
            R = _rr(MR, M, H)
    if Q is None:
        Q = torch.eye(r, dtype=H, device=dev).expand(N, r, r).contiguous()
    if dweights is not None:
        return [Q[o:o + n] for o, n in zip(offs, sizes)], X1, Wd
    if X1 is None:                            # no restart ran: out = c Q X0 at TF32
        outs = [_left(Q[o:o + n], v, torch.float32, s=cx[o:o + n], tf32=True) for v, o, n in zip(views, offs, sizes)]
    else:
        outs = [_left(Q[o:o + n], x1, torch.float32) for x1, o, n in zip(X1, offs, sizes)]
    return [o.transpose(-2, -1) if tall else o for o, tall in zip(outs, talls)]

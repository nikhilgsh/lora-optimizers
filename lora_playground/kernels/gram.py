"""Batched symmetric Gram with an optional k-sized correction, for the z-free fold (LowRankCurvatureWhitenLoRA,
cw_lowp_gemms "fold_zfree"):

    G = X Xᵀ + V Wᵀ        X (n, r, d), V, W (n, r, k), G (n, r, r), G symmetric when V Wᵀ is

in one kernel: each program owns one upper-triangular (BM x BM) tile of G, accumulates the d-sized product and then the
k-sized correction into the SAME fp32 accumulator (the two terms cancel by up to ~20x on the recipe's operands, so the
correction is never rounded separately), and stores the tile and its mirror. The products run on tensor cores with
input_precision "tf32x3" (three TF32 products, ~fp32 accuracy): IEEE fp32 without tensor cores costs ~0.8 ms/step on
the RTX PRO 6000 for the recipe's ~90 GFLOP, and plain TF32 is ~10x too inaccurate once the terms cancel.

X may be any strided view (the B side passes aᵀ of a (n, d, r) tensor without a copy).
"""
import torch

from lora_playground.kernels import triton_dot_ok

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

PRECISIONS = ("tf32x3", "ieee", "tf32")


def gram_corr_ref(X, V=None, W=None):
    """Eager reference in float64 -> float32 (tests)."""
    G = X.double() @ X.double().transpose(-2, -1)
    if V is not None:
        G = G + V.double() @ W.double().transpose(-2, -1)
    return G.float()


if triton is not None:
    @triton.jit
    def _gram_corr_kernel(X, V, W, G, D, K,
                          s_xb, s_xr, s_xd, s_vb, s_vr, s_vk, s_wb, s_wr, s_wk, s_gb, s_gr, s_gc,
                          BM: tl.constexpr, BK: tl.constexpr, BK2: tl.constexpr, HAS_CORR: tl.constexpr,
                          PREC: tl.constexpr):
        b = tl.program_id(2)
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        if pn < pm:
            return
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BM + tl.arange(0, BM)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        xm = X + b * s_xb + rm[:, None] * s_xr + rk[None, :] * s_xd
        xn = X + b * s_xb + rn[None, :] * s_xr + rk[:, None] * s_xd            # (BK, BM): Xᵀ tile
        for k0 in range(0, D, BK):
            km = (k0 + rk) < D
            u = tl.load(xm, mask=km[None, :], other=0.0)
            v = tl.load(xn, mask=km[:, None], other=0.0)
            acc = tl.dot(u, v, acc, input_precision=PREC)
            xm += BK * s_xd
            xn += BK * s_xd
        if HAS_CORR:
            rk2 = tl.arange(0, BK2)
            vm = V + b * s_vb + rm[:, None] * s_vr + rk2[None, :] * s_vk
            wn = W + b * s_wb + rn[None, :] * s_wr + rk2[:, None] * s_wk
            for k0 in range(0, K, BK2):
                km2 = (k0 + rk2) < K
                u = tl.load(vm, mask=km2[None, :], other=0.0)
                v = tl.load(wn, mask=km2[:, None], other=0.0)
                acc = tl.dot(u, v, acc, input_precision=PREC)
                vm += BK2 * s_vk
                wn += BK2 * s_wk
        gb = G + b * s_gb
        tl.store(gb + rm[:, None] * s_gr + rn[None, :] * s_gc, acc)
        if pn != pm:
            tl.store(gb + rn[None, :] * s_gr + rm[:, None] * s_gc, acc)     # the mirror tile


def gram_corr_ok(X, BM=64):
    """Whether the kernel applies to X (else the caller falls back)."""
    return (triton is not None and X.is_cuda and X.dtype == torch.float32 and X.dim() == 3
            and X.shape[1] % BM == 0 and triton_dot_ok(X.device.index or 0))


def gram_corr(X, V=None, W=None, precision="tf32x3", BM=64, BK=32, BK2=32, num_warps=4, num_stages=3):
    """G = X Xᵀ + V Wᵀ (n, r, r) fp32. X (n, r, d) fp32 (any strides); V, W (n, r, k) fp32 or None. The caller checks
    `gram_corr_ok` (outside traced code); V Wᵀ must be symmetric (only upper tiles are formed and mirrored)."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")
    n, r, d = X.shape
    G = torch.empty(n, r, r, device=X.device, dtype=torch.float32)
    has = V is not None
    if has:
        V = V.float()
        W = W.float()
        k = V.shape[-1]
        sv, sw = V.stride(), W.stride()
    else:
        # unused slots get their own placeholder, never X again: under torch.compile a pending (unrealized) input is
        # materialized once per kernel argument it is passed to, so X in three slots wrote X three times
        dmy = torch.empty(1, device=X.device, dtype=torch.float32)
        k, V, W, sv, sw = 0, dmy, dmy, (0, 0, 0), (0, 0, 0)
    T = r // BM
    _gram_corr_kernel[(T, T, n)](X, V, W, G, d, k, *X.stride(), *sv, *sw, *G.stride(),
                                 BM=BM, BK=BK, BK2=BK2, HAS_CORR=has, PREC=precision,
                                 num_warps=num_warps, num_stages=num_stages)
    return G


if triton is not None:
    @triton.jit
    def _bmm_kernel(A, X, O, M, N, K, s_ab, s_am, s_ak, s_xb, s_xk, s_xn, s_ob, s_om, s_on,
                    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr):
        b = tl.program_id(2)
        pm = tl.program_id(1)
        pn = tl.program_id(0)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        ap = A + b * s_ab + rm[:, None] * s_am + rk[None, :] * s_ak
        xp = X + b * s_xb + rk[:, None] * s_xk + rn[None, :] * s_xn
        nmask = rn[None, :] < N
        for k0 in range(0, K, BK):
            km = (k0 + rk) < K
            acc = tl.dot(tl.load(ap, mask=km[None, :], other=0.0).to(tl.float32),
                         tl.load(xp, mask=km[:, None] & nmask, other=0.0).to(tl.float32), acc, input_precision=PREC)
            ap += BK * s_ak
            xp += BK * s_xk
        tl.store(O + b * s_ob + rm[:, None] * s_om + rn[None, :] * s_on, acc, mask=(rm[:, None] < M) & nmask)


def bmm(A, X, precision="tf32x3", BM=64, BN=128, BK=32, num_warps=4, num_stages=3):
    """O = A X (n, m, d) fp32, A (n, m, r) and X (n, r, d) fp32 (or fp16, upcast as loaded) with any strides; m a multiple of BM (the caller
    checks `gram_corr_ok`). The z-free fold forms its projection P = a U, P C2 and msign's restart Q a with it
    (tf32x3: TF32 or fp16 there is amplified by the Gram's cancellation)."""
    n, m, r = A.shape
    d = X.shape[-1]
    O = torch.empty(n, m, d, device=X.device, dtype=torch.float32)
    _bmm_kernel[(triton.cdiv(d, BN), m // BM, n)](A, X, O, m, d, r, *A.stride(), *X.stride(), *O.stride(),
                                                  BM=BM, BN=BN, BK=BK, PREC=precision,
                                                  num_warps=num_warps, num_stages=num_stages)
    return O


# ── fp16 head + tail products (one operand exactly fp16) ───────────────────────────────────────────────────────────
# O = A X with one operand already fp16-valued (msign's fp16 Q): tf32x3 upcasts it and runs three TF32 products. Here
# only the fp32 operand is split, per K-tile and per output row (split "A") or column (split "X"), into
#     T s = h + l,   h = fp16(T s),   l = fp16(T s - h),   s = 2^(14 - ceil(log2 max|T|))  (an exact power of two)
# so h + l carries ~22 bits of T, and the tile's contribution (F h + F l) / s is two fp16 tensor-core products into
# one fp32 accumulator (F the fp16 operand; fp16 x fp16 products are exact in fp32). max |T s| <= 2^15 < 65504 even
# when log2 is off by one ulp across an integer.

if triton is not None:
    @triton.jit
    def _bmm_h2_kernel(A, X, O, M, N, K, s_ab, s_am, s_ak, s_xb, s_xk, s_xn, s_ob, s_om, s_on,
                       SPLIT_A: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        b = tl.program_id(2)
        pm = tl.program_id(1)
        pn = tl.program_id(0)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        ap = A + b * s_ab + rm[:, None] * s_am + rk[None, :] * s_ak
        xp = X + b * s_xb + rk[:, None] * s_xk + rn[None, :] * s_xn
        nmask = rn[None, :] < N
        for k0 in range(0, K, BK):
            km = (k0 + rk) < K
            a = tl.load(ap, mask=km[None, :], other=0.0)
            x = tl.load(xp, mask=km[:, None] & nmask, other=0.0)
            if SPLIT_A:          # a fp32 (BM, BK): one scale per row
                t = a.to(tl.float32)
                mx = tl.maximum(tl.max(tl.abs(t), axis=1), 1e-30)
                s = tl.exp2(14.0 - tl.ceil(tl.log2(mx)))
                ts = t * s[:, None]
                h = ts.to(tl.float16)
                lo = (ts - h.to(tl.float32)).to(tl.float16)
                f = x.to(tl.float16)
                part = tl.dot(h, f, out_dtype=tl.float32)
                part = tl.dot(lo, f, part, out_dtype=tl.float32)
                acc += part * (1.0 / s)[:, None]
            else:                # x fp32 (BK, BN): one scale per column
                t = x.to(tl.float32)
                mx = tl.maximum(tl.max(tl.abs(t), axis=0), 1e-30)
                s = tl.exp2(14.0 - tl.ceil(tl.log2(mx)))
                ts = t * s[None, :]
                h = ts.to(tl.float16)
                lo = (ts - h.to(tl.float32)).to(tl.float16)
                f = a.to(tl.float16)
                part = tl.dot(f, h, out_dtype=tl.float32)
                part = tl.dot(f, lo, part, out_dtype=tl.float32)
                acc += part * (1.0 / s)[None, :]
            ap += BK * s_ak
            xp += BK * s_xk
        tl.store(O + b * s_ob + rm[:, None] * s_om + rn[None, :] * s_on, acc, mask=(rm[:, None] < M) & nmask)


def bmm_h2(A, X, BM=None, BN=None, BK=32, num_warps=4, num_stages=3):
    """O = A X (n, m, d) fp32 where exactly one of A (n, m, r), X (n, r, d) is fp16 (any strides) and the other fp32:
    two fp16 tensor-core products per K-tile on a head/tail split of the fp32 operand (see above); ~fp32 accuracy, as
    `bmm` at tf32x3. m a multiple of BM. Default tiles: the split operand's scaled side at 64, the other at 128
    (224 x 256 x 256 on the RTX PRO 6000: 0.11 / 0.10 ms vs 0.19 for `bmm` at tf32x3, scripts/bench/h2_micro.py)."""
    if (A.dtype == torch.float16) == (X.dtype == torch.float16):
        raise ValueError("bmm_h2: exactly one operand must be fp16")
    split_a = A.dtype != torch.float16
    BM = BM or (64 if split_a or A.shape[1] % 128 else 128)
    BN = BN or (128 if split_a else 64)
    n, m, r = A.shape
    d = X.shape[-1]
    O = torch.empty(n, m, d, device=X.device, dtype=torch.float32)
    _bmm_h2_kernel[(triton.cdiv(d, BN), m // BM, n)](A, X, O, m, d, r, *A.stride(), *X.stride(), *O.stride(),
                                                     SPLIT_A=split_a, BM=BM, BN=BN, BK=BK,
                                                     num_warps=num_warps, num_stages=num_stages)
    return O


def bmm_h2_ref(A, X):
    """`bmm_h2`'s arithmetic in torch (CPU-runnable): the per-K-tile, per-row / per-column head/tail split of the fp32
    operand, fp32-accumulated products of fp16-valued operands. BK = 32 as the kernel's default."""
    split_a = A.dtype != torch.float16
    T = (A if split_a else X).float()
    F = (X if split_a else A).float()
    K, BK = T.shape[-1] if split_a else T.shape[-2], 32
    out = None
    for k0 in range(0, K, BK):
        t = T[..., k0:k0 + BK] if split_a else T[..., k0:k0 + BK, :]
        f = F[..., k0:k0 + BK, :] if split_a else F[..., k0:k0 + BK]
        mx = t.abs().amax(-1 if split_a else -2, keepdim=True).clamp_min(1e-30)
        s = torch.exp2(14.0 - torch.ceil(torch.log2(mx)))
        ts = t * s
        h = ts.half().float()
        lo = (ts - h).half().float()
        part = (h @ f + lo @ f) if split_a else (f @ h + f @ lo)
        part = part / s
        out = part if out is None else out + part
    return out

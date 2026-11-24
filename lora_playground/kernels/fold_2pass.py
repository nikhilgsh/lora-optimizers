"""Two-pass fold (LowRankCurvatureWhitenLoRA, cw_lowp_gemms "fold_2pass"): msign of z = a R̂^-1/2 with output
Q_total y, y = a R̂^-1 = a (I + U C2 Uᵀ), where neither z nor y is ever written to memory. In the small-side
orientation (X = a for the A side (n, r, d); X = aᵀ, a strided view of the B side's (n, d, r) a):

  pass 1   G0 = X Xᵀ (r x r) and P = X U (r x k), one kernel, both reducing over d on the same X tiles
           (tf32x3, ~fp32: msign's Gram G = G0 + P C2 Pᵀ cancels by up to ~20x on the recipe's operands)
  (r x r)  msign's iteration on G, restart in r x r space, returning Q_total (scale folded in)
  pass 2   O = Q_total X + (Q_total P C2) Uᵀ, one kernel: the d-sized term in tf32x3 (the two terms cancel, as
           y = a R̂^-1 removes most of a's U component, so plain TF32 on Q X, relative to |Q X| > |O|, raised the
           step's median error vs the exact step 1.6x over torch's TF32 Q y on ckpt-562), the k-sized term in fp16
           with power-of-two row scales (as the fold's fp16 expansion), an optional per-column scale (the unwhiten diagonal D, mfro's D / s) in the epilogue,
           stored in X's orientation (the B side's output is written as (n, d, r) directly).

Each function has an eager reference (`*_ref`) used as the fallback off-GPU; `pass2_ref` reproduces the fold_zfree
path's arithmetic (y = a + fp16 expansion of P C2, then Q y), so the CPU step is that path's to fp32 rounding.
"""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def _p2(x, dim):
    """Power-of-two scale of max|x| along dim (exact to divide out)."""
    return torch.exp2(torch.ceil(torch.log2(x.abs().amax(dim=dim, keepdim=True).clamp_min(1e-30))))


def pass1_ref(X, U):
    """G0 = X Xᵀ, P = X U in fp32 torch products."""
    U = U.float()
    return X @ X.transpose(-2, -1), X @ U


if triton is not None:
    @triton.jit
    def _pass1_kernel(X, U, G, P, AM, D, R, K, T, KT,
                      s_xb, s_xr, s_xd, s_ub, s_ud, s_uk, s_gb, s_gr, s_gc, s_pb, s_pr, s_pk, DS, s_gs, s_ps,
                      s_ab, s_as,
                      BM: tl.constexpr, BK: tl.constexpr, PREC: tl.constexpr, HAS_AM: tl.constexpr):
        b = tl.program_id(1)
        idx = tl.program_id(0)
        sp = tl.program_id(2)                    # split-d slice [sp DS, min((sp + 1) DS, D)), its own partial
        d0 = sp * DS
        X += d0 * s_xd
        U += d0 * s_ud
        G += sp * s_gs
        P += sp * s_ps
        AM += sp * s_as
        D = tl.minimum(D - d0, DS)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        if idx < T * T:                          # Gram tile (pm, pn), upper triangle; the mirror stored too
            pm = idx // T
            pn = idx % T
            if pn >= pm:
                rm = pm * BM + tl.arange(0, BM)
                rn = pn * BM + tl.arange(0, BM)
                xm = X + b * s_xb + rm[:, None] * s_xr + rk[None, :] * s_xd
                xn = X + b * s_xb + rn[None, :] * s_xr + rk[:, None] * s_xd
                if HAS_AM and pn == pm:          # the diagonal tiles read every row of the slice: row max |X|
                    amx = tl.zeros((BM, BK), dtype=tl.float32)
                    for k0 in range(0, D, BK):
                        km = (k0 + rk) < D
                        xa = tl.load(xm, mask=km[None, :], other=0.0)
                        amx = tl.maximum(amx, tl.abs(xa))
                        acc = tl.dot(xa, tl.load(xn, mask=km[:, None], other=0.0), acc, input_precision=PREC)
                        xm += BK * s_xd
                        xn += BK * s_xd
                    tl.store(AM + b * s_ab + rm, tl.max(amx, axis=1))
                else:
                    for k0 in range(0, D, BK):
                        km = (k0 + rk) < D
                        acc = tl.dot(tl.load(xm, mask=km[None, :], other=0.0),
                                     tl.load(xn, mask=km[:, None], other=0.0), acc, input_precision=PREC)
                        xm += BK * s_xd
                        xn += BK * s_xd
                gb = G + b * s_gb
                tl.store(gb + rm[:, None] * s_gr + rn[None, :] * s_gc, acc)
                if pn != pm:
                    tl.store(gb + rn[None, :] * s_gr + rm[:, None] * s_gc, acc)
        else:                                    # projection tile (pm, pk) of P = X U
            j = idx - T * T
            pm = j // KT
            pk = j % KT
            rm = pm * BM + tl.arange(0, BM)
            rn = pk * BM + tl.arange(0, BM)
            xm = X + b * s_xb + rm[:, None] * s_xr + rk[None, :] * s_xd
            un = U + b * s_ub + rk[:, None] * s_ud + rn[None, :] * s_uk
            for k0 in range(0, D, BK):
                km = (k0 + rk) < D
                acc = tl.dot(tl.load(xm, mask=km[None, :], other=0.0), tl.load(un, mask=km[:, None], other=0.0),
                             acc, input_precision=PREC)
                xm += BK * s_xd
                un += BK * s_ud
            tl.store(P + b * s_pb + rm[:, None] * s_pr + rn[None, :] * s_pk, acc)


def pass1_ok(X, U, BM=64):
    from lora_playground.kernels import triton_dot_ok
    return (triton is not None and X.is_cuda and X.dtype == torch.float32 and U.dtype == torch.float32
            and X.dim() == 3 and X.shape[1] % BM == 0 and U.shape[-1] % BM == 0
            and triton_dot_ok(X.device.index or 0))


def pass1(X, U, kernel=False, precision="tf32x3", BM=64, BK=32, num_warps=4, num_stages=3, split=1, left=False,
          rowmax=False):
    """(G0, P): G0 = X Xᵀ (n, r, r), P = X U (n, r, k), fp32. X (n, r, d) fp32, any strides; U (n, d, k) fp32.
    kernel: the caller decided (outside traced code) that the Triton kernel applies (`pass1_ok`); else torch.
    split > 1 (split-d): the d range is cut into `split` slices (multiples of BK), each program reduces one slice
    into its own partial (split, n, r, r) / (split, n, r, k), summed afterwards in slice order (deterministic; the
    same products, a different summation order). More programs per launch: with BM = 128 the unsplit grid is
    (T² + T·KT) x n = 8 x 32 = 256 programs on 188 SMs (1.36 waves).
    left: X is given as the (n, d, r) tensor whose transpose is the operand (the B side's a).
    rowmax (cw_lowp_gemms "fold_x1"): also return M (n, r), M[i] = max_j |X[i, j]| (the diagonal Gram tiles read
    every row of their slice in full; per-slice maxima reduced with max, exact in any order), so the fold scale's
    amax needs no pass over a of its own. Returns (G0, P, M) then."""
    Xo = X.transpose(-2, -1) if left else X
    if not kernel:
        G, P = pass1_ref(Xo, U)
        return (G, P, Xo.abs().amax(-1)) if rowmax else (G, P)
    n, r, d = Xo.shape
    k = U.shape[-1]
    ds = -(-d // split)
    ds = -(-ds // BK) * BK
    split = -(-d // ds)
    G = torch.empty(split, n, r, r, device=X.device, dtype=torch.float32)
    P = torch.empty(split, n, r, k, device=X.device, dtype=torch.float32)
    AM = (torch.empty(split, n, r, device=X.device, dtype=torch.float32) if rowmax
          else torch.empty(1, 1, 1, device=X.device))
    T, KT = r // BM, k // BM
    sx = (X.stride(0), X.stride(2), X.stride(1)) if left else X.stride()
    _pass1_kernel[(T * T + T * KT, n, split)](X, U, G, P, AM, d, r, k, T, KT, *sx, *U.stride(),
                                              *G.stride()[1:], *P.stride()[1:], ds, G.stride(0), P.stride(0),
                                              AM.stride(1), AM.stride(0),
                                              BM=BM, BK=BK, PREC=precision, HAS_AM=rowmax,
                                              num_warps=num_warps, num_stages=num_stages)
    if split == 1:
        out = (G[0], P[0])
    else:
        out = (_sum_slices(G), _sum_slices(P))
    if rowmax:
        return out + ((AM[0] if split == 1 else AM.amax(0)),)
    return out


if triton is not None:
    @triton.jit
    def _sum_slices_kernel(S, O, N, NS, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        acc = tl.load(S + offs, mask=m, other=0.0)
        for i in range(1, NS):
            acc += tl.load(S + i * N + offs, mask=m, other=0.0)
        tl.store(O + offs, acc, mask=m)


def _sum_slices(S, BLOCK=1024):
    """Σ_i S[i] over a contiguous (split, ...) fp32 buffer, added in slice order (one memory-bound kernel; Inductor
    fused the torch .sum(0) into the merged rule's reduction kernel, which then ran ~0.3 ms longer per step)."""
    out = torch.empty(S.shape[1:], device=S.device, dtype=S.dtype)
    N = out.numel()
    _sum_slices_kernel[(triton.cdiv(N, BLOCK),)](S, out, N, S.shape[0], BLOCK=BLOCK, num_warps=4)
    return out


def pass2_ref(Q, X, V, U16, colscale=None):
    """The fold_zfree arithmetic: y = X + fp16(V / s) U16ᵀ s (row scales s), then O = Q y (fp32), times colscale."""
    sm = _p2(V, -1)
    y = X + ((V / sm).half() @ U16.transpose(-2, -1)).float() * sm
    O = Q @ y
    return O if colscale is None else O * colscale


if triton is not None:
    @triton.jit
    def _pass2_kernel(Q, X, M, S, U, CS, QS, O, R, D, K,
                      s_qb, s_qr, s_qc, s_xb, s_xr, s_xd, s_mb, s_mr, s_mk, s_sb, s_ub, s_ud, s_uk, s_cb,
                      s_ob, s_or, s_od,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, BK2: tl.constexpr, HAS_CS: tl.constexpr,
                      PREC: tl.constexpr):
        b = tl.program_id(2)
        pm = tl.program_id(1)
        pn = tl.program_id(0)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        nmask = rn[None, :] < D
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        qp = Q + b * s_qb + rm[:, None] * s_qr + rk[None, :] * s_qc
        xp = X + b * s_xb + rk[:, None] * s_xr + rn[None, :] * s_xd
        if PREC == "fp16x3" or PREC == "fp16x2":
            # fp16 operands, split in registers: Q (times its per-pair power-of-two scale) = Q_hi + Q_lo, and for
            # fp16x3 X = X_hi + X_lo too; Q_hi X_hi + Q_lo X_hi (+ Q_hi X_lo), fp32 accumulation (the tf32x3 scheme
            # on fp16 mma; X needs no scale: the fold_fp16 scale keeps |a| O(1))
            qsc = tl.load(QS + b)
            for k0 in range(0, R, BK):
                q = tl.load(qp) * qsc
                x = tl.load(xp, mask=nmask, other=0.0)
                qh = q.to(tl.float16)
                ql = (q - qh.to(tl.float32)).to(tl.float16)
                xh = x.to(tl.float16)
                acc = tl.dot(qh, xh, acc)
                acc = tl.dot(ql, xh, acc)
                if PREC == "fp16x3":
                    acc = tl.dot(qh, (x - xh.to(tl.float32)).to(tl.float16), acc)
                qp += BK * s_qc
                xp += BK * s_xr
            acc = acc * (1.0 / qsc)
        else:
            for k0 in range(0, R, BK):
                acc = tl.dot(tl.load(qp), tl.load(xp, mask=nmask, other=0.0), acc, input_precision=PREC)
                qp += BK * s_qc
                xp += BK * s_xr
        rk2 = tl.arange(0, BK2)
        acc2 = tl.zeros((BM, BN), dtype=tl.float32)
        mp = M + b * s_mb + rm[:, None] * s_mr + rk2[None, :] * s_mk
        up = U + b * s_ub + rn[None, :] * s_ud + rk2[:, None] * s_uk          # Uᵀ tile (BK2, BN)
        for k0 in range(0, K, BK2):
            acc2 += tl.dot(tl.load(mp), tl.load(up, mask=nmask, other=0.0))
            mp += BK2 * s_mk
            up += BK2 * s_uk
        sv = tl.load(S + b * s_sb + rm)
        acc += acc2 * sv[:, None]
        if HAS_CS:
            cs = tl.load(CS + b * s_cb + rn, mask=rn < D, other=0.0)
            acc = acc * cs[None, :]
        tl.store(O + b * s_ob + rm[:, None] * s_or + rn[None, :] * s_od, acc, mask=nmask)


def pass2_ok(X, U16, BM=64, BK2=64):
    from lora_playground.kernels import triton_dot_ok
    return (triton is not None and X.is_cuda and X.dtype == torch.float32 and U16.dtype == torch.float16
            and X.shape[1] % BM == 0 and U16.shape[-1] % BK2 == 0 and triton_dot_ok(X.device.index or 0))


def pass2(Q, X, V, U16, colscale=None, kernel=False, left=False, precision="tf32x3", BM=64, BN=64, BK=32, BK2=64,
          num_warps=4, num_stages=3, out_dtype=torch.float32):
    """O = Q X + (Q V) Uᵀ (fp32), times colscale (n, d) per column if given. Q (n, r, r), X (n, r, d) (any strides),
    V = P C2 (n, r, k) fp32, U16 (n, d, k) fp16. left: X is the transpose of a (n, d, r) tensor and the result is
    returned as (n, d, r) (the B side), written there directly by the kernel. Off the kernel: `pass2_ref` (the
    fold_zfree arithmetic). precision "fp16x3" / "fp16x2" (cw_step_fuse pass2_fp16x3 / pass2_fp16x2): Q a on fp16
    mma with Q split hi + lo (and a too for fp16x3) after a per-pair power-of-two scale of Q. out_dtype float16 (cw_step_fuse mgram16w): the fp32 result rounded to fp16 at the store
    (the caller scales Q so the result is inside fp16's range)."""
    n, r, d = X.shape
    if not kernel:
        O = pass2_ref(Q, X, V, U16, None if colscale is None else colscale.unsqueeze(1)).to(out_dtype)
        return O.transpose(-2, -1) if left else O
    QV = Q @ V                                      # r x r x k, fp32 (rounded to fp16 below anyway)
    sm = _p2(QV, -1)
    M16 = (QV / sm).half()
    smc = sm.reshape(n, r)
    if left:
        out = torch.empty(n, d, r, device=X.device, dtype=out_dtype)
        Ov = out.transpose(-2, -1)
    else:
        out = Ov = torch.empty(n, r, d, device=X.device, dtype=out_dtype)
    k = U16.shape[-1]
    cs = colscale if colscale is not None else smc
    qs = (_p2(Q.reshape(n, -1), -1).reshape(n).reciprocal() if precision in ("fp16x3", "fp16x2")
          else smc)      # Q's fp16 scale: max|Q qs| in (1/2, 1]
    _pass2_kernel[(triton.cdiv(d, BN), r // BM, n)](
        Q, X, M16, smc, U16, cs, qs, Ov, r, d, k, *Q.stride(), *X.stride(), *M16.stride(), smc.stride(0),
        *U16.stride(), cs.stride(0), *Ov.stride(),
        BM=BM, BN=BN, BK=BK, BK2=BK2, HAS_CS=colscale is not None, PREC=precision,
        num_warps=num_warps, num_stages=num_stages)
    return out

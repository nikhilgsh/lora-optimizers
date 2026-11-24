"""cw_step_fuse "mgram16" (LowRankCurvatureWhitenLoRA): the merged rule's per-side Gram pair (X Xᵀ, X U) of
`merged_fro_step_wgram` in ONE kernel with fp16 tensor-core operands and fp32 accumulation, in place of
`fold_2pass.pass1`'s TF32 (same tiling: one read of X per tile pair, only the self Gram's upper tiles computed and
mirrored, optional split-d partials summed in slice order).

X and U stay fp32 in memory; each tile is multiplied by a per-pair power-of-two scale (sx for X, su for U) and cast to
fp16 in registers, and the accumulator is multiplied by 1 / sx² (Gram) or 1 / (sx su) (cross) before the store, so
the scales come back exactly. fp16 and TF32 both carry a 10-bit mantissa: with the scaled operands inside fp16's
normal range the products round as TF32's do (round-to-nearest here; the products themselves are exact in fp32).
On RTX PRO 6000 (Blackwell) fp16 mma runs ~2x TF32 on these r x d x r shapes (results/timing/gemm_precision_rate.txt).
The caller chooses the scales (`LowRankCurvatureWhitenLoRA._mgram_fn`)."""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def pair16_ref(X, U, sx, su):
    """The kernel's arithmetic in torch: operands scaled, rounded to fp16, products in fp32, scales removed. An fp16
    operand is taken as already scaled (as the kernel does)."""
    sx, su = sx.view(-1, 1, 1).float(), su.view(-1, 1, 1).float()
    Xh = X.float() if X.dtype == torch.float16 else (X.float() * sx).half().float()
    Uh = U.float() if U.dtype == torch.float16 else (U.float() * su).half().float()
    return (Xh @ Xh.transpose(-2, -1)) / sx / sx, (Xh @ Uh) / sx / su


if triton is not None:
    @triton.jit
    def _ld16(ptr, mask, s):
        """A tile as fp16 operand: fp32 storage scaled by s and rounded in registers; fp16 storage (already scaled
        by the writer) as is."""
        v = tl.load(ptr, mask=mask, other=0.0)
        if ptr.dtype.element_ty != tl.float16:
            v = (v * s).to(tl.float16)
        return v

    @triton.jit
    def _pair16_kernel(X, U, SX, SU, G, P, D, R, K, T, KT,
                       s_xb, s_xr, s_xd, s_ub, s_ud, s_uk, s_gb, s_gr, s_gc, s_pb, s_pr, s_pk, DS, s_gs, s_ps,
                       BM: tl.constexpr, BK: tl.constexpr):
        b = tl.program_id(1)
        idx = tl.program_id(0)
        sp = tl.program_id(2)                    # split-d slice [sp DS, min((sp + 1) DS, D)), its own partial
        d0 = sp * DS
        X += d0 * s_xd
        U += d0 * s_ud
        G += sp * s_gs
        P += sp * s_ps
        D = tl.minimum(D - d0, DS)
        sx = tl.load(SX + b)
        ix = 1.0 / sx                            # powers of two: exact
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
                for k0 in range(0, D, BK):
                    km = (k0 + rk) < D
                    a = _ld16(xm, km[None, :], sx)
                    c = _ld16(xn, km[:, None], sx)
                    acc = tl.dot(a, c, acc)
                    xm += BK * s_xd
                    xn += BK * s_xd
                acc = acc * ix * ix
                gb = G + b * s_gb
                tl.store(gb + rm[:, None] * s_gr + rn[None, :] * s_gc, acc)
                if pn != pm:
                    tl.store(gb + rn[None, :] * s_gr + rm[:, None] * s_gc, acc)
        else:                                    # cross tile (pm, pk) of P = X U
            su = tl.load(SU + b)
            j = idx - T * T
            pm = j // KT
            pk = j % KT
            rm = pm * BM + tl.arange(0, BM)
            rn = pk * BM + tl.arange(0, BM)
            xm = X + b * s_xb + rm[:, None] * s_xr + rk[None, :] * s_xd
            un = U + b * s_ub + rk[:, None] * s_ud + rn[None, :] * s_uk
            for k0 in range(0, D, BK):
                km = (k0 + rk) < D
                a = _ld16(xm, km[None, :], sx)
                c = _ld16(un, km[:, None], su)
                acc = tl.dot(a, c, acc)
                xm += BK * s_xd
                un += BK * s_ud
            acc = acc * ix * (1.0 / su)
            tl.store(P + b * s_pb + rm[:, None] * s_pr + rn[None, :] * s_pk, acc)


def pair16(X, U, sx, su, kernel=False, BM=128, BK=16, num_warps=8, num_stages=5, split=1):
    """(X Xᵀ, X U) fp32 from fp16 operands (X (n, r, d) fp32, any strides; U (n, d, k) fp32; sx, su (n,) fp32
    powers of two with X sx, U su inside fp16 range). An fp16 X or U (cw_step_fuse mgram16w: pass 2 wrote W sx in
    fp16) is read as is, already scaled; its scale is still removed in the epilogue. kernel: the caller decided outside traced code that the Triton
    kernel applies (`fold_2pass.pass1_ok`: fp32 CUDA operands, r and k multiples of BM); else the torch reference.
    split: as `fold_2pass.pass1` (d slices, partials summed in slice order)."""
    if not kernel:
        return pair16_ref(X, U, sx, su)
    from lora_playground.kernels.fold_2pass import _sum_slices
    n, r, d = X.shape
    k = U.shape[-1]
    ds = -(-d // split)
    ds = -(-ds // BK) * BK
    split = -(-d // ds)
    sx = sx.reshape(n).float().contiguous()
    su = su.reshape(n).float().contiguous()
    G = torch.empty(split, n, r, r, device=X.device, dtype=torch.float32)
    P = torch.empty(split, n, r, k, device=X.device, dtype=torch.float32)
    T, KT = r // BM, k // BM
    _pair16_kernel[(T * T + T * KT, n, split)](X, U, sx, su, G, P, d, r, k, T, KT, *X.stride(), *U.stride(),
                                               *G.stride()[1:], *P.stride()[1:], ds, G.stride(0), P.stride(0),
                                               BM=BM, BK=BK, num_warps=num_warps, num_stages=num_stages)
    if split == 1:
        return G[0], P[0]
    return _sum_slices(G), _sum_slices(P)

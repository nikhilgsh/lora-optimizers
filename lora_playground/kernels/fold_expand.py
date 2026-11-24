"""Fused expansion of the fold (LowRankCurvatureWhitenLoRA, cw_fold_apply + cw_lowp_gemms fold_fp16), A side:

    z = a + (Mz / sz) Uᵀ ⊙ sz,   y = a + (My / sy) Uᵀ ⊙ sy        (row scales sz, sy: powers of two)

with a (n, r, d) fp32 (already carrying the per-pair fold scale), Mz = P C and My = P C2 (n, r, k) prescaled to fp16
by their row scales, U (n, d, k) fp16. The unfused path writes the (n, 2r, d) product E in fp16 and reads it back
with a in a separate kernel; here each program loads one U tile and produces the matching z AND y tiles, adding a in
the epilogue, so E never reaches memory.
"""
import torch

from lora_playground.kernels import triton_dot_ok

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def fold_expand_ref(a, Mz16, sz, My16, sy, U16):
    """Eager reference (the unfused path's arithmetic): fp16 operands, fp32 accumulation."""
    Ez = (Mz16 @ U16.transpose(-2, -1)).float() * sz
    Ey = (My16 @ U16.transpose(-2, -1)).float() * sy
    return a + Ez, a + Ey


if triton is not None:
    @triton.jit
    def _fold_expand_kernel(A, MZ, SZ, MY, SY, U, Z, Y, R, D, K,
                            s_ab, s_ar, s_ad, s_mb, s_mr, s_mk, s_sb, s_ub, s_ud, s_uk,
                            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WITH_Z: tl.constexpr):
        b = tl.program_id(2)
        pm = tl.program_id(1)
        pn = tl.program_id(0)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        accz = tl.zeros((BM, BN), dtype=tl.float32)
        accy = tl.zeros((BM, BN), dtype=tl.float32)
        mz_ptr = MZ + b * s_mb + rm[:, None] * s_mr + rk[None, :] * s_mk
        my_ptr = MY + b * s_mb + rm[:, None] * s_mr + rk[None, :] * s_mk
        u_ptr = U + b * s_ub + rn[None, :] * s_ud + rk[:, None] * s_uk          # Uᵀ tile (BK, BN)
        nmask = rn[None, :] < D
        for k in range(0, K, BK):
            ut = tl.load(u_ptr, mask=nmask, other=0.0)
            if WITH_Z:
                accz += tl.dot(tl.load(mz_ptr), ut)
            accy += tl.dot(tl.load(my_ptr), ut)
            mz_ptr += BK * s_mk
            my_ptr += BK * s_mk
            u_ptr += BK * s_uk
        sy = tl.load(SY + b * s_sb + rm)
        off = b * s_ab + rm[:, None] * s_ar + rn[None, :] * s_ad
        m2 = (rm[:, None] < R) & nmask
        av = tl.load(A + off, mask=m2, other=0.0)
        if WITH_Z:
            sz = tl.load(SZ + b * s_sb + rm)
            tl.store(Z + off, av + accz * sz[:, None], mask=m2)
        tl.store(Y + off, av + accy * sy[:, None], mask=m2)


def fold_expand(a, Mz16, sz, My16, sy, U16, BM=64, BN=128, BK=64, num_warps=8, num_stages=3, check=True):
    """z, y (n, r, d) fp32. sz, sy: (n, r, 1) fp32 row scales. Falls back to the reference where the kernel does not
    apply (no Triton, CPU, a Triton whose tl.dot does not compile here, r or k not multiples of the tile). check=False
    skips the tl.dot probe (the caller decided it once, outside any traced code). Mz16 = sz = None (cw_lowp_gemms
    fold_zfree): y alone, returned as (None, y)."""
    n, r, d = a.shape
    k = U16.shape[-1]
    with_z = Mz16 is not None
    if (triton is None or not a.is_cuda or (check and not triton_dot_ok(a.device.index or 0)) or r % BM or k % BK
            or a.dtype != torch.float32
            or not a.is_contiguous() or (with_z and Mz16.stride() != My16.stride())):
        if not with_z:
            return None, a + (My16 @ U16.transpose(-2, -1)).float() * sy
        return fold_expand_ref(a, Mz16, sz, My16, sy, U16)
    Z = torch.empty_like(a) if with_z else None
    Y = torch.empty_like(a)
    syc = sy.reshape(n, r).contiguous()
    szc = sz.reshape(n, r).contiguous() if with_z else syc
    grid = (triton.cdiv(d, BN), r // BM, n)
    _fold_expand_kernel[grid](a, Mz16 if with_z else My16, szc, My16, syc, U16, Z if with_z else Y, Y, r, d, k,
                              a.stride(0), a.stride(1), a.stride(2), My16.stride(0), My16.stride(1), My16.stride(2),
                              syc.stride(0), U16.stride(0), U16.stride(1), U16.stride(2),
                              BM=BM, BN=BN, BK=BK, WITH_Z=with_z, num_warps=num_warps, num_stages=num_stages)
    return Z, Y


# ── B side (left-applied): a (n, d, r), z = a + U (Mz / sz) ⊙ sz, y = a + U (My / sy) ⊙ sy, column scales ─────────

def fold_expand_left_ref(a, Mz16, sz, My16, sy, U16):
    """Eager reference. Mz16, My16 (n, k, r) fp16; sz, sy (n, 1, r) fp32 column scales; U16 (n, d, k)."""
    return a + (U16 @ Mz16).float() * sz, a + (U16 @ My16).float() * sy


if triton is not None:
    @triton.jit
    def _fold_expand_left_kernel(A, U, MZ, SZ, MY, SY, Z, Y, D, R, K,
                                 s_ab, s_ad, s_ar, s_ub, s_ud, s_uk, s_mb, s_mk, s_mr, s_sb,
                                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, WITH_Z: tl.constexpr):
        b = tl.program_id(2)
        pn = tl.program_id(1)
        pm = tl.program_id(0)
        rm = pm * BM + tl.arange(0, BM)          # rows of d
        rn = pn * BN + tl.arange(0, BN)          # columns of r
        rk = tl.arange(0, BK)
        accz = tl.zeros((BM, BN), dtype=tl.float32)
        accy = tl.zeros((BM, BN), dtype=tl.float32)
        u_ptr = U + b * s_ub + rm[:, None] * s_ud + rk[None, :] * s_uk
        mz_ptr = MZ + b * s_mb + rk[:, None] * s_mk + rn[None, :] * s_mr
        my_ptr = MY + b * s_mb + rk[:, None] * s_mk + rn[None, :] * s_mr
        mmask = rm[:, None] < D
        for k in range(0, K, BK):
            ut = tl.load(u_ptr, mask=mmask, other=0.0)
            if WITH_Z:
                accz += tl.dot(ut, tl.load(mz_ptr))
            accy += tl.dot(ut, tl.load(my_ptr))
            u_ptr += BK * s_uk
            mz_ptr += BK * s_mk
            my_ptr += BK * s_mk
        sy = tl.load(SY + b * s_sb + rn)
        off = b * s_ab + rm[:, None] * s_ad + rn[None, :] * s_ar
        m2 = mmask & (rn[None, :] < R)
        av = tl.load(A + off, mask=m2, other=0.0)
        if WITH_Z:
            sz = tl.load(SZ + b * s_sb + rn)
            tl.store(Z + off, av + accz * sz[None, :], mask=m2)
        tl.store(Y + off, av + accy * sy[None, :], mask=m2)


def fold_expand_left(a, Mz16, sz, My16, sy, U16, BM=128, BN=64, BK=64, num_warps=8, num_stages=3, check=True):
    """z, y (n, d, r) fp32 for the B side; reference fallback where the kernel does not apply. Mz16 = sz = None: y
    alone, returned as (None, y)."""
    n, d, r = a.shape
    k = U16.shape[-1]
    with_z = Mz16 is not None
    if (triton is None or not a.is_cuda or (check and not triton_dot_ok(a.device.index or 0)) or r % BN or k % BK
            or a.dtype != torch.float32
            or not a.is_contiguous() or (with_z and Mz16.stride() != My16.stride())):
        if not with_z:
            return None, a + (U16 @ My16).float() * sy
        return fold_expand_left_ref(a, Mz16, sz, My16, sy, U16)
    Z = torch.empty_like(a) if with_z else None
    Y = torch.empty_like(a)
    syc = sy.reshape(n, r).contiguous()
    szc = sz.reshape(n, r).contiguous() if with_z else syc
    grid = (triton.cdiv(d, BM), r // BN, n)
    _fold_expand_left_kernel[grid](a, U16, Mz16 if with_z else My16, szc, My16, syc, Z if with_z else Y, Y, d, r, k,
                                   a.stride(0), a.stride(1), a.stride(2), U16.stride(0), U16.stride(1), U16.stride(2),
                                   My16.stride(0), My16.stride(1), My16.stride(2), syc.stride(0),
                                   BM=BM, BN=BN, BK=BK, WITH_Z=with_z, num_warps=num_warps, num_stages=num_stages)
    return Z, Y

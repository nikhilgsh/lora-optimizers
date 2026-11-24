"""Fused Nyström sketch update of LowRankCurvatureWhitenLoRA (`_lowrank_observe`), one side:

    Z = Kᵀ g / sqrt(r)  (r x d),   Zw = Z diag(dw)  (dw = Dw^-1/2),   Ω = [U | G]  (d x l),
    Ny <- cb Ny + (1 - cb) Zwᵀ (Zw Ω).

By associativity neither Z, Zw nor the increment has to exist in memory:

    Y0 = g diag(dw) Ω            (r x l)    kernel 1: reads g once, Ω once
    X  = Kᵀ Y0 / sqrt(r)          (r x l)    tiny (r x r x l)
    W  = K X / sqrt(r)            (r x l)    tiny
    Ny <- cb Ny + (1 - cb) diag(dw) gᵀ W     kernel 2: reads g again, the EMA in its epilogue

since Zw Ω = X and Zwᵀ X = diag(dw) gᵀ K X / sqrt(r). g is (n, r, d) for side A and the transposed view of the
(n, d, r) B-side gradient for side B (any strides). K may be None (identity). Dot products in TF32, as the compiled
step's other fp32 GEMMs; accumulation fp32; Ny bf16 or fp32 (read, updated in fp32, stored in its own dtype).
"""
import torch

from lora_playground.kernels import triton_dot_ok

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def sketch_update_ref(Ny, g, dw, K, U, G, cb):
    """Eager reference: the unfused arithmetic (fp32), Ny updated in place."""
    r = g.shape[-2]
    Z = g.float() if K is None else K.transpose(-2, -1) @ g.float()
    Zw = Z / r ** 0.5 * dw.unsqueeze(1)
    Om = torch.cat([U.float(), G.float()], -1)
    inc = Zw.transpose(-2, -1) @ (Zw @ Om)
    Ny.copy_((Ny.float() * cb + inc * (1.0 - cb)).to(Ny.dtype))
    return Ny


if triton is not None:
    @triton.jit
    def _sketch_project_kernel(Gm, DW, U, Gc, Y0, R, D, KU, L,
                               s_gb, s_gr, s_gd, s_wb, s_ub, s_ud, s_uk, s_cb, s_cd, s_ck, s_yb, s_yr, s_yl,
                               ST, s_tb, s_tr, s_td, st_row0,
                               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGE: tl.constexpr):
        """Y0[b, rows, cols] = sum_d g[b, rows, d] dw[b, d] Ω[b, d, cols]; Ω columns < KU from U, the rest from Gc.
        BN divides KU, so a program's column block lies entirely in U or in Gc."""
        b = tl.program_id(2)
        pm = tl.program_id(1)
        pn = tl.program_id(0)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        in_u = pn * BN < KU
        cn = tl.where(in_u, rn, rn - KU)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, D, BK):
            kk = k0 + rk
            km = kk < D
            ga = tl.load(Gm + b * s_gb + rm[:, None] * s_gr + kk[None, :] * s_gd, mask=km[None, :], other=0.0)
            w = tl.load(DW + b * s_wb + kk, mask=km, other=0.0)
            ga = ga * w[None, :]
            if STAGE:       # batched sketch: g dw rounded once to bf16, stored, and used for Y0 (consistent pieces)
                gr = ga.to(tl.bfloat16)
                if pn == 0:
                    tl.store(ST + b * s_tb + (st_row0 + rm)[:, None] * s_tr + kk[None, :] * s_td, gr,
                             mask=km[None, :])
                ga = gr.to(tl.float32)
            if in_u:
                om = tl.load(U + b * s_ub + kk[:, None] * s_ud + cn[None, :] * s_uk, mask=km[:, None], other=0.0)
            else:
                om = tl.load(Gc + b * s_cb + kk[:, None] * s_cd + cn[None, :] * s_ck, mask=km[:, None], other=0.0)
            acc += tl.dot(ga, om.to(tl.float32), input_precision="tf32")
        tl.store(Y0 + b * s_yb + rm[:, None] * s_yr + rn[None, :] * s_yl, acc)

    @triton.jit
    def _sketch_accumulate_kernel(Gm, DW, Wm, NY, R, D, L, alpha, beta,
                                  s_gb, s_gr, s_gd, s_wb, s_mb, s_mr, s_ml, s_nb, s_nd, s_nl,
                                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, HAS_DW: tl.constexpr):
        """Ny[b, drows, cols] = alpha Ny + beta (dw[drows] if HAS_DW) * sum_r g[b, r, drows] W[b, r, cols];
        the inner dimension R is r (one step) or j r (a flush of j staged steps)."""
        b = tl.program_id(2)
        pm = tl.program_id(1)
        pn = tl.program_id(0)
        rm = pm * BM + tl.arange(0, BM)          # d rows
        rn = pn * BN + tl.arange(0, BN)          # l columns
        rk = tl.arange(0, BK)                    # r
        dm = rm < D
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, R, BK):
            kk = k0 + rk
            gt = tl.load(Gm + b * s_gb + kk[None, :] * s_gr + rm[:, None] * s_gd, mask=dm[:, None],
                         other=0.0).to(tl.float32)
            wv = tl.load(Wm + b * s_mb + kk[:, None] * s_mr + rn[None, :] * s_ml)
            acc += tl.dot(gt, wv, input_precision="tf32")
        if HAS_DW:
            w = tl.load(DW + b * s_wb + rm, mask=dm, other=0.0)
            acc = acc * w[:, None]
        off = b * s_nb + rm[:, None] * s_nd + rn[None, :] * s_nl
        ny = tl.load(NY + off, mask=dm[:, None], other=0.0).to(tl.float32)
        ny = ny * alpha + beta * acc
        tl.store(NY + off, ny.to(NY.dtype.element_ty), mask=dm[:, None])


def _launch_update(Ny, g, dw, K, U, G, cb, BM1=64, BN1=64, BK1=64, BM2=128, BN2=64, BK2=32, wrap=lambda k: k):
    n, r, d = g.shape
    k = U.shape[-1]
    ell = Ny.shape[-1]
    dwc = dw.contiguous()
    Y0 = torch.empty(n, r, ell, device=g.device, dtype=torch.float32)
    wrap(_sketch_project_kernel)[(ell // BN1, r // BM1, n)](
        g, dwc, U, G, Y0, r, d, k, ell, g.stride(0), g.stride(1), g.stride(2), dwc.stride(0),
        U.stride(0), U.stride(1), U.stride(2), G.stride(0), G.stride(1), G.stride(2),
        Y0.stride(0), Y0.stride(1), Y0.stride(2), Y0, 0, 0, 0, 0,
        BM=BM1, BN=BN1, BK=BK1, STAGE=False, num_warps=4, num_stages=3)
    X = Y0 if K is None else K.transpose(-2, -1) @ Y0
    W = ((X if K is None else K @ X) / r).contiguous()
    wrap(_sketch_accumulate_kernel)[(ell // BN2, triton.cdiv(d, BM2), n)](
        g, dwc, W, Ny, r, d, ell, cb, 1.0 - cb, g.stride(0), g.stride(1), g.stride(2), dwc.stride(0),
        W.stride(0), W.stride(1), W.stride(2), Ny.stride(0), Ny.stride(1), Ny.stride(2),
        BM=BM2, BN=BN2, BK=BK2, HAS_DW=True, num_warps=8, num_stages=3)


if (triton is not None and hasattr(torch.library, "triton_op")
        and not (hasattr(torch.ops, "lora") and hasattr(torch.ops.lora, "sketch_update"))):   # a module reload
    from typing import Optional                                                               # keeps the op

    @torch.library.triton_op("lora::sketch_update", mutates_args={"Ny"})
    def _sketch_update_op(Ny: torch.Tensor, g: torch.Tensor, dw: torch.Tensor, K: Optional[torch.Tensor],
                          U: torch.Tensor, G: torch.Tensor, cb: float) -> None:
        """The fused update as one custom op (opaque to dynamo, traced by Inductor through wrap_triton)."""
        _launch_update(Ny, g, dw, K, U, G, cb, wrap=torch.library.wrap_triton)


def sketch_update(Ny, g, dw, K, U, G, cb, check=True, BM1=64, BN1=64, BK1=64, BM2=128, BN2=64, BK2=32):
    """In-place Ny update (see module docstring). Ny (n, d, l) bf16/fp32; g (n, r, d) fp32 (any strides); dw (n, d);
    K (n, r, r) or None; U (n, d, k); G (n, d, l-k). Reference fallback where the kernel does not apply."""
    n, r, d = g.shape
    k = U.shape[-1]
    ell = Ny.shape[-1]
    if (triton is None or not g.is_cuda or (check and not triton_dot_ok(g.device.index or 0)) or r % BM1 or k % BN1
            or (ell - k) % BN1 or r % BK2 or ell % BN2 or g.dtype != torch.float32):
        return sketch_update_ref(Ny, g, dw, K, U, G, cb)
    if hasattr(torch.ops, "lora") and hasattr(torch.ops.lora, "sketch_update"):
        torch.ops.lora.sketch_update(Ny, g, dw, K, U, G, float(cb))
    else:
        _launch_update(Ny, g, dw, K, U, G, float(cb))
    return Ny


# ── batched (deferred) sketch: stage every step, flush every m steps ─────────────────────────────────────────────
#
# The EMA is linear, so j staged steps fold into Ny exactly as
#     Ny <- cb^j Ny + sum_{i<j} cb^(j-1-i) (1 - cb) Zw_iᵀ X_i = cb^j Ny + cb^(j-1) sum_i (g_i dw_i)ᵀ W'_i,
#     W'_i = (1 - cb) cb^(-i) K_i K_iᵀ Y0_i / r,
# with (g_i dw_i) staged in bf16 (rounded once; Y0_i is computed from the same rounded values, so each staged
# increment is an exact Gram-type product of one matrix) and W'_i (r x l) in fp32. The flush is ONE GEMM with inner
# dimension j r and one read + write of Ny, instead of one per step. Ny is exact only after a flush: flush before any
# reader (the refresh, a checkpoint).

def sketch_stage_ref(GD, Wst, slot, g, dw, K, U, G, cb):
    """Eager reference of `sketch_stage`. GD (n, m r, d) bf16, Wst (n, m r, l) fp32 staging buffers."""
    r = g.shape[-2]
    gd = (g.float() * dw.unsqueeze(1)).to(torch.bfloat16)
    GD[:, slot * r:(slot + 1) * r].copy_(gd)
    Y0 = gd.float() @ torch.cat([U.float(), G.float()], -1)
    W = Y0 if K is None else K @ (K.transpose(-2, -1) @ Y0)
    Wst[:, slot * r:(slot + 1) * r].copy_(W * ((1.0 - cb) * cb ** (-slot) / r))


def sketch_flush_ref(Ny, GD, Wst, j, r, cb):
    """Eager reference of `sketch_flush`: fold j staged steps into Ny (in place)."""
    if j == 0:
        return Ny
    acc = GD[:, :j * r].float().transpose(-2, -1) @ Wst[:, :j * r]
    Ny.copy_((Ny.float() * cb ** j + acc * cb ** (j - 1)).to(Ny.dtype))
    return Ny


def sketch_stage(GD, Wst, slot, g, dw, K, U, G, cb, check=True, BM1=64, BN1=64, BK1=64):
    """Stage one step into slot `slot` (0-based, < m): GD[:, slot r:(slot+1) r] = bf16(g dw), Wst likewise = W'."""
    n, r, d = g.shape
    k = U.shape[-1]
    ell = Wst.shape[-1]
    if (triton is None or not g.is_cuda or (check and not triton_dot_ok(g.device.index or 0)) or r % BM1 or k % BN1
            or (ell - k) % BN1 or g.dtype != torch.float32):
        return sketch_stage_ref(GD, Wst, slot, g, dw, K, U, G, cb)
    dwc = dw.contiguous()
    Y0 = torch.empty(n, r, ell, device=g.device, dtype=torch.float32)
    _sketch_project_kernel[(ell // BN1, r // BM1, n)](
        g, dwc, U, G, Y0, r, d, k, ell, g.stride(0), g.stride(1), g.stride(2), dwc.stride(0),
        U.stride(0), U.stride(1), U.stride(2), G.stride(0), G.stride(1), G.stride(2),
        Y0.stride(0), Y0.stride(1), Y0.stride(2), GD, GD.stride(0), GD.stride(1), GD.stride(2), slot * r,
        BM=BM1, BN=BN1, BK=BK1, STAGE=True, num_warps=4, num_stages=3)
    W = Y0 if K is None else K @ (K.transpose(-2, -1) @ Y0)
    Wst[:, slot * r:(slot + 1) * r].copy_(W * ((1.0 - cb) * cb ** (-slot) / r))


def sketch_flush(Ny, GD, Wst, j, r, cb, check=True, BM2=128, BN2=64, BK2=32):
    """Fold the j staged steps into Ny in place: one GEMM (inner dimension j r), one read + write of Ny."""
    if j == 0:
        return Ny
    n, d, ell = Ny.shape
    if (triton is None or not Ny.is_cuda or (check and not triton_dot_ok(Ny.device.index or 0)) or (j * r) % BK2
            or ell % BN2):
        return sketch_flush_ref(Ny, GD, Wst, j, r, cb)
    _sketch_accumulate_kernel[(ell // BN2, triton.cdiv(d, BM2), n)](
        GD, GD, Wst, Ny, j * r, d, ell, float(cb) ** j, float(cb) ** (j - 1),
        GD.stride(0), GD.stride(1), GD.stride(2), 0, Wst.stride(0), Wst.stride(1), Wst.stride(2),
        Ny.stride(0), Ny.stride(1), Ny.stride(2), BM=BM2, BN=BN2, BK=BK2, HAS_DW=False, num_warps=8, num_stages=3)
    return Ny

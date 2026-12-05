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


def sketch_update_ref(Ny, g, dw, K, U, G, cb, gs=None):
    """Eager reference: the unfused arithmetic (fp32), Ny updated in place; the gradient is gs * g (gs None: g)."""
    r = g.shape[-2]
    g = g.float() if gs is None else g.float() * gs
    Z = g if K is None else K.transpose(-2, -1) @ g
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


    @triton.jit
    def _sketch_project_wide_kernel(Gm, DW, U, Gc, Y0, D, DCH, SQ,
                                    s_gb, s_gr, s_gd, s_wb, s_ub, s_ud, s_uk, s_cb, s_cd, s_ck,
                                    s_ys, s_yb, s_yr, s_yl, s_qm, s_qb,
                                    BM: tl.constexpr, BK: tl.constexpr, KU: tl.constexpr, KG: tl.constexpr,
                                    DO_SQ: tl.constexpr):
        """Partial Y0 over the d range [ps DCH, (ps + 1) DCH): Y0[ps, b, rows, :] = sum_d g dw [U | Gc]. One program
        covers ALL l = KU + KG columns (two accumulators), so each g tile is loaded once (no re-read per column
        block); the d split (grid axis 0) restores parallelism. DO_SQ: also SQ[pm, b, d] = sum over this program's
        rows of g[row, d]^2 (the column second moment the caller would otherwise read g once more for)."""
        ps = tl.program_id(0)
        pm = tl.program_id(1)
        b = tl.program_id(2)
        rm = pm * BM + tl.arange(0, BM)
        rk = tl.arange(0, BK)
        cu = tl.arange(0, KU)
        cg = tl.arange(0, KG)
        acc_u = tl.zeros((BM, KU), dtype=tl.float32)
        acc_g = tl.zeros((BM, KG), dtype=tl.float32)
        d0 = ps * DCH
        for k0 in range(d0, d0 + DCH, BK):
            kk = k0 + rk
            km = kk < D
            ga = tl.load(Gm + b * s_gb + rm[:, None] * s_gr + kk[None, :] * s_gd, mask=km[None, :], other=0.0)
            if DO_SQ:
                tl.store(SQ + pm * s_qm + b * s_qb + kk, tl.sum(ga * ga, axis=0), mask=km)
            w = tl.load(DW + b * s_wb + kk, mask=km, other=0.0)
            ga = ga * w[None, :]
            om = tl.load(U + b * s_ub + kk[:, None] * s_ud + cu[None, :] * s_uk, mask=km[:, None], other=0.0)
            oc = tl.load(Gc + b * s_cb + kk[:, None] * s_cd + cg[None, :] * s_ck, mask=km[:, None], other=0.0)
            acc_u += tl.dot(ga, om.to(tl.float32), input_precision="tf32")
            acc_g += tl.dot(ga, oc.to(tl.float32), input_precision="tf32")
        base = Y0 + ps * s_ys + b * s_yb + rm[:, None] * s_yr
        tl.store(base + cu[None, :] * s_yl, acc_u)
        tl.store(base + (KU + cg)[None, :] * s_yl, acc_g)


def _launch_update(Ny, g, dw, K, U, G, cb, BM1=64, BN1=64, BK1=64, BM2=128, BN2=64, BK2=32, wrap=lambda k: k,
                   gs=None, wide=False, sq=False):
    """gs (0-d tensor or None): the gradient is gs * g. Applied to the r x l W (as gs², g enters twice) instead of
    to g, so a caller holding g = gs * g_raw passes g_raw and never materializes the scaled copy. wide: the
    projection by `_project_wide` (all l columns per program; each g tile loaded once). sq (with wide): return
    the column sums of squares of g as passed (unscaled), (n, d), formed by the projection kernel; else None."""
    n, r, d = g.shape
    k = U.shape[-1]
    ell = Ny.shape[-1]
    dwc = dw.contiguous()
    sqs = None
    if wide:
        Y0, sqs = _project_wide(g, dwc, U, G, *WIDE_CFG, wrap=wrap, sq=sq)
    else:
        Y0 = torch.empty(n, r, ell, device=g.device, dtype=torch.float32)
        wrap(_sketch_project_kernel)[(ell // BN1, r // BM1, n)](
            g, dwc, U, G, Y0, r, d, k, ell, g.stride(0), g.stride(1), g.stride(2), dwc.stride(0),
            U.stride(0), U.stride(1), U.stride(2), G.stride(0), G.stride(1), G.stride(2),
            Y0.stride(0), Y0.stride(1), Y0.stride(2), Y0, 0, 0, 0, 0,
            BM=BM1, BN=BN1, BK=BK1, STAGE=False, num_warps=4, num_stages=3)
    X = Y0 if K is None else K.transpose(-2, -1) @ Y0
    W = (X if K is None else K @ X) / r
    if gs is not None:
        W = W * (gs * gs)
    W = W.contiguous()
    wrap(_sketch_accumulate_kernel)[(ell // BN2, triton.cdiv(d, BM2), n)](
        g, dwc, W, Ny, r, d, ell, cb, 1.0 - cb, g.stride(0), g.stride(1), g.stride(2), dwc.stride(0),
        W.stride(0), W.stride(1), W.stride(2), Ny.stride(0), Ny.stride(1), Ny.stride(2),
        BM=BM2, BN=BN2, BK=BK2, HAS_DW=True, num_warps=8, num_stages=3)
    return sqs


# (BM, BK, S, num_warps, num_stages) of the wide projection; scripts/bench/sketch_tile_bench.py, RTX PRO 6000 Blackwell,
# Llama-3.2-1B r256 (8 pair-sides, l = 256 + 64): 1.42 ms vs the column-block kernel's 1.67 ms
WIDE_CFG = (64, 32, 1, 4, 3)


def _project_wide(g, dwc, U, G, BM=64, BK=32, S=1, num_warps=4, num_stages=3, wrap=lambda k: k, sq=False):
    """(Y0, sq): Y0 = g diag(dw) [U | G] (n, r, l) fp32 by the wide kernel, split S ways over d (partials summed in
    a fixed order: deterministic); sq = column sums of g^2 over r (n, d) if requested, else None."""
    n, r, d = g.shape
    ku, kg = U.shape[-1], G.shape[-1]
    dch = triton.cdiv(triton.cdiv(d, S), BK) * BK
    S = triton.cdiv(d, dch)
    Yp = torch.empty(S, n, r, ku + kg, device=g.device, dtype=torch.float32)
    sqp = torch.empty(r // BM, n, d, device=g.device, dtype=torch.float32) if sq else Yp
    wrap(_sketch_project_wide_kernel)[(S, r // BM, n)](
        g, dwc, U, G, Yp, d, dch, sqp, g.stride(0), g.stride(1), g.stride(2), dwc.stride(0),
        U.stride(0), U.stride(1), U.stride(2), G.stride(0), G.stride(1), G.stride(2),
        Yp.stride(0), Yp.stride(1), Yp.stride(2), Yp.stride(3), sqp.stride(0), sqp.stride(1),
        BM=BM, BK=BK, KU=ku, KG=kg, DO_SQ=bool(sq), num_warps=num_warps, num_stages=num_stages)
    return (Yp[0] if S == 1 else Yp.sum(0)), (sqp.sum(0) if sq else None)


if (triton is not None and hasattr(torch.library, "triton_op")
        and not (hasattr(torch.ops, "lora") and hasattr(torch.ops.lora, "sketch_update"))):   # a module reload
    from typing import Optional                                                               # keeps the op

    @torch.library.triton_op("lora::sketch_update", mutates_args={"Ny"})
    def _sketch_update_op(Ny: torch.Tensor, g: torch.Tensor, dw: torch.Tensor, K: Optional[torch.Tensor],
                          U: torch.Tensor, G: torch.Tensor, cb: float) -> None:
        """The fused update as one custom op (opaque to dynamo, traced by Inductor through wrap_triton)."""
        _launch_update(Ny, g, dw, K, U, G, cb, wrap=torch.library.wrap_triton)

if (triton is not None and hasattr(torch.library, "triton_op")
        and not (hasattr(torch.ops, "lora") and hasattr(torch.ops.lora, "sketch_update_x"))):
    from typing import Optional

    @torch.library.triton_op("lora::sketch_update_x", mutates_args={"Ny"})
    def _sketch_update_x_op(Ny: torch.Tensor, g: torch.Tensor, dw: torch.Tensor, K: Optional[torch.Tensor],
                            U: torch.Tensor, G: torch.Tensor, cb: float, gs: Optional[torch.Tensor],
                            wide: bool, sq: bool) -> torch.Tensor:
        """`lora::sketch_update` with the gradient scale gs, the wide projection and the column sums of squares
        (see `_launch_update`); returns the sums ((n, d); an empty tensor when not sq)."""
        out = _launch_update(Ny, g, dw, K, U, G, cb, wrap=torch.library.wrap_triton, gs=gs, wide=wide, sq=sq)
        return out if out is not None else g.new_empty(0)


def wide_ok(r, k, ell, BM=WIDE_CFG[0]):
    """The wide projection needs r % BM == 0 and power-of-two k and l - k (one accumulator each)."""
    return r % BM == 0 and k > 0 and ell > k and not (k & (k - 1)) and not ((ell - k) & (ell - k - 1))


def sketch_update(Ny, g, dw, K, U, G, cb, check=True, BM1=64, BN1=64, BK1=64, BM2=128, BN2=64, BK2=32, gs=None,
                  wide=False, sq=False):
    """In-place Ny update (see module docstring). Ny (n, d, l) bf16/fp32; g (n, r, d) fp32 (any strides); dw (n, d);
    K (n, r, r) or None; U (n, d, k); G (n, d, l-k); gs: None or a 0-d fp32 tensor, the gradient being gs * g;
    wide: the wide projection kernel (where `wide_ok`). Reference fallback where the kernel does not apply.
    Returns Ny, or (Ny, sum over r of g^2 (n, d), of g as passed: unscaled by gs) when sq."""
    n, r, d = g.shape
    k = U.shape[-1]
    ell = Ny.shape[-1]
    if (triton is None or not g.is_cuda or (check and not triton_dot_ok(g.device.index or 0)) or r % BM1 or k % BN1
            or (ell - k) % BN1 or r % BK2 or ell % BN2 or g.dtype != torch.float32):
        sketch_update_ref(Ny, g, dw, K, U, G, cb, gs=gs)
        return (Ny, (g.float() * g.float()).sum(-2)) if sq else Ny
    wide = bool(wide) and wide_ok(r, k, ell)
    sqs = None
    if gs is None and not wide and not sq:
        if hasattr(torch.ops, "lora") and hasattr(torch.ops.lora, "sketch_update"):
            torch.ops.lora.sketch_update(Ny, g, dw, K, U, G, float(cb))
        else:
            _launch_update(Ny, g, dw, K, U, G, float(cb))
    elif hasattr(torch.ops, "lora") and hasattr(torch.ops.lora, "sketch_update_x"):
        sqs = torch.ops.lora.sketch_update_x(Ny, g, dw, K, U, G, float(cb), gs, wide, bool(sq and wide))
    else:
        sqs = _launch_update(Ny, g, dw, K, U, G, float(cb), gs=gs, wide=wide, sq=sq and wide)
    if not sq:
        return Ny
    return Ny, (sqs if wide else (g.float() * g.float()).sum(-2))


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

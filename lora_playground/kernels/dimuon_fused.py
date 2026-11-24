"""Fused passes of the stacked, compiled DiMuon step under msign_precision fp16k (`step_compile`, dimuon_fused).

Per shape group, P (n, p, q) the parameters, G the grads, M the bf16 momenta, L (n, p) and R (n, q) the conditioners
of the stored momentum M (DiMuon: L = (e_row / max e_row + damping)^-1/4, the same for R on the column energies).

  momentum   one kernel reads M and G once: m = β M + (1 - β) g, writes M <- bf16(m) in place, writes inner = L m R
             (fp32, msign's input) and the row and column energies of the STORED bf16 M, which are next step's
             conditioner inputs (`step_compile` carries them), so no pass re-reads M for the conditioners.
  msign      `polar_express_gram_fp16k(..., dweights=)` stops before its output product and returns Q, X1 and
             W = X1 diag(s_d²) X1ᵀ (formed in X1's Gram kernel), with s_d the large-side conditioner.
  update     ‖d‖² for d = diag(s_r) Q X1 diag(s_d) is Σ_i s_r_i² (Q W Qᵀ)_ii (r x r work), so one kernel forms
             Q X1, scales it by s_r, s_d and -lr·target/‖d‖ in its epilogue and adds it into P in place: the polar
             factor, d and the update are never written to memory.

Each op has a torch implementation (CPU, and the fallback where the kernels do not apply) with the same roundings
up to fp32 summation order. The in-place writes go through torch.library custom ops that declare the mutation, so
torch.compile does not clone the mutated buffer.
"""
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


# ── momentum + inner + next step's energies ─────────────────────────────────────────────────────────────────────────

if triton is not None:
    @triton.jit
    def _mom_kernel(M, G, GS, L, R, INNER, ER, EC, p, q, beta, omb,
                    BP: tl.constexpr, BQ: tl.constexpr):
        """Tile (BP, BQ) of matrix b. ER (n, cdiv(q, BQ), p) / EC (n, cdiv(p, BP), q): per-tile partial energies."""
        pq = tl.program_id(0)
        pp = tl.program_id(1)
        b = tl.program_id(2).to(tl.int64)
        rp = pp * BP + tl.arange(0, BP)
        rq = pq * BQ + tl.arange(0, BQ)
        mp = rp < p
        mq = rq < q
        msk = mp[:, None] & mq[None, :]
        off = b * p * q + rp[:, None] * q + rq[None, :]
        old = tl.load(M + off, mask=msk, other=0.0).to(tl.float32)
        g = tl.load(G + off, mask=msk, other=0.0)
        gs = tl.load(GS)
        m = beta * old + omb * (g * gs)
        st = m.to(tl.bfloat16)
        tl.store(M + off, st, mask=msk)
        lv = tl.load(L + b * p + rp, mask=mp, other=0.0)
        rv = tl.load(R + b * q + rq, mask=mq, other=0.0)
        tl.store(INNER + off, (lv[:, None] * m) * rv[None, :], mask=msk)
        s = st.to(tl.float32)
        s = s * s
        nqb = tl.num_programs(0)
        npb = tl.num_programs(1)
        tl.store(ER + (b * nqb + pq) * p + rp, tl.sum(s, axis=1), mask=mp)
        tl.store(EC + (b * npb + pp) * q + rq, tl.sum(s, axis=0), mask=mq)


MOM_CFG = dict(BP=32, BQ=128, num_warps=4)


def _momentum_torch(M, G, gscale, L, R, beta):
    old = M.float()
    m = beta * old + (1.0 - beta) * (G.float() * gscale)
    st = m.to(M.dtype)
    M.copy_(st)
    inner = L[..., :, None] * m * R[..., None, :]
    s = st.float().square()
    return inner, s.sum(-1), s.sum(-2)


def _momentum_impl(M: torch.Tensor, G: torch.Tensor, gscale: torch.Tensor, L: torch.Tensor, R: torch.Tensor,
                   beta: float, kernel: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """M (n, p, q) bf16 <- bf16(β M + (1 - β) G·gscale) in place; returns (inner = L m R fp32, row and column
    energies of the stored M, (n, p) and (n, q) fp32). M, G contiguous."""
    if not kernel:
        return _momentum_torch(M, G, gscale, L, R, beta)
    n, p, q = M.shape
    c = MOM_CFG
    gq, gp = triton.cdiv(q, c["BQ"]), triton.cdiv(p, c["BP"])
    inner = torch.empty((n, p, q), dtype=torch.float32, device=M.device)
    er = torch.empty((n, gq, p), dtype=torch.float32, device=M.device)
    ec = torch.empty((n, gp, q), dtype=torch.float32, device=M.device)
    _mom_kernel[(gq, gp, n)](M, G, gscale, L, R, inner, er, ec, p, q, float(beta), float(1.0 - beta),
                             BP=c["BP"], BQ=c["BQ"], num_warps=c["num_warps"])
    return inner, er.sum(1), ec.sum(1)


def _momentum_fake(M, G, gscale, L, R, beta, kernel):
    n, p, q = M.shape
    return (M.new_empty((n, p, q), dtype=torch.float32), M.new_empty((n, p), dtype=torch.float32),
            M.new_empty((n, q), dtype=torch.float32))


def momentum_kernel_applies(M, G):
    from lora_playground.kernels import triton_dot_ok
    return (triton is not None and M.is_cuda and M.dtype == torch.bfloat16 and G.dtype == torch.float32
            and M.is_contiguous() and G.is_contiguous() and triton_dot_ok(M.device.index or 0))


# ── output product + scaling + parameter update ─────────────────────────────────────────────────────────────────────

if triton is not None:
    @triton.jit
    def _apply_kernel(Qm, X, SR, SD, CF, P, r, d, s_pb, s_pr, s_pd,
                      TALL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """P[b] (viewed (r, d) by its strides) += CF[b] · diag(SR[b]) (Q_b X_b) diag(SD[b]); Q (N, r, r) and
        X (N, r, d) fp16 contiguous, the product at fp16 operands with fp32 accumulation (gram_polar._left)."""
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        b = tl.program_id(2).to(tl.int64)
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        q_ptr = Qm + b * r * r + rm[:, None] * r + rk[None, :]
        x_ptr = X + b * r * d + rk[:, None] * d + rn[None, :]
        nmask = rn < d
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, r, BK):
            acc += tl.dot(tl.load(q_ptr), tl.load(x_ptr, mask=nmask[None, :], other=0.0))
            q_ptr += BK
            x_ptr += BK * d
        sr = tl.load(SR + b * r + rm)
        sd = tl.load(SD + b * d + rn, mask=nmask, other=0.0)
        cf = tl.load(CF + b)
        if TALL:        # DiMuon's d = left · polar · right in P's (d, r) orientation: left is s_d, right is s_r
            val = (sd[None, :] * acc) * sr[:, None]
        else:
            val = (sr[:, None] * acc) * sd[None, :]
        pp = P + b * s_pb + rm[:, None] * s_pr + rn[None, :] * s_pd
        msk = nmask[None, :]
        tl.store(pp, tl.load(pp, mask=msk, other=0.0) + cf * val, mask=msk)


APPLY_CFG = dict(BM=64, BN=128, BK=64, num_warps=4, num_stages=3)


def _apply_torch(P, Q, X1, s_r, s_d, coef, tall):
    polar = Q.float() @ X1.float()                       # (n, r, d)
    if tall:
        polar = polar.transpose(-2, -1)
        lc, rc = s_d[..., :, None], s_r[..., None, :]
    else:
        lc, rc = s_r[..., :, None], s_d[..., None, :]
    P.add_((coef.view(-1, 1, 1) * (lc * polar * rc)).to(P.dtype))


def _apply_impl(P: torch.Tensor, Q: torch.Tensor, X1: torch.Tensor, s_r: torch.Tensor, s_d: torch.Tensor,
                coef: torch.Tensor, tall: bool, kernel: bool) -> None:
    """P (n, p, q) fp32 += coef · d, d = diag(s_r) Q X1 diag(s_d) in the small-side-first orientation (transposed
    into P when tall). Q (n, r, r), X1 (n, r, d) fp16; s_r (n, r), s_d (n, d), coef (n,) fp32."""
    if not kernel:
        _apply_torch(P, Q, X1, s_r, s_d, coef, tall)
        return
    n, r, d = X1.shape
    Q, X1 = Q.contiguous(), X1.contiguous()
    s_r, s_d, coef = s_r.contiguous(), s_d.contiguous(), coef.contiguous()
    sb, s0, s1 = P.stride()
    s_pr, s_pd = (s1, s0) if tall else (s0, s1)
    c = APPLY_CFG
    _apply_kernel[(r // c["BM"], triton.cdiv(d, c["BN"]), n)](
        Q, X1, s_r, s_d, coef, P, r, d, sb, s_pr, s_pd, TALL=tall, BM=c["BM"], BN=c["BN"], BK=c["BK"],
        num_warps=c["num_warps"], num_stages=c["num_stages"])


def _apply_fake(P, Q, X1, s_r, s_d, coef, tall, kernel):
    return None


def _register():
    """Register the two ops once per process. The registered bodies look `_momentum_impl` / `_apply_impl` up in this
    module's namespace at call time, so an importlib.reload of this module (a warm worker) runs the new code without
    re-registering (a second registration of the same name raises)."""
    ns = torch.ops.lora_playground
    if not hasattr(ns, "dimuon_momentum"):
        def mom(M: torch.Tensor, G: torch.Tensor, gscale: torch.Tensor, L: torch.Tensor, R: torch.Tensor,
                beta: float, kernel: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return globals()["_momentum_impl"](M, G, gscale, L, R, beta, kernel)
        op = torch.library.custom_op("lora_playground::dimuon_momentum", mutates_args=("M",))(mom)
        op.register_fake(lambda *a: globals()["_momentum_fake"](*a))
    if not hasattr(ns, "dimuon_apply"):
        def app(P: torch.Tensor, Q: torch.Tensor, X1: torch.Tensor, s_r: torch.Tensor, s_d: torch.Tensor,
                coef: torch.Tensor, tall: bool, kernel: bool) -> None:
            globals()["_apply_impl"](P, Q, X1, s_r, s_d, coef, tall, kernel)
        op = torch.library.custom_op("lora_playground::dimuon_apply", mutates_args=("P",))(app)
        op.register_fake(lambda *a: globals()["_apply_fake"](*a))
    return ns.dimuon_momentum, ns.dimuon_apply


dimuon_momentum, dimuon_apply = _register()


# ── v2: two passes over the (r x d) objects, inner never stored ─────────────────────────────────────────────────────
#
# X = fp16(κ · inner) with inner = L m R (fp32 m = β M + (1 - β) g·gscale, the stored-momentum conditioners L, R) and
# κ = 2^k a per-matrix power of two (`v2_scale`) that puts X in fp16's normal range. The msign is of X (κ > 0 does not
# change msign; the fp16 rounding is the operand rounding v1's d-space restart applies to c·inner).
#
#   pass 1 (`dimuon_gram2`, read-only): reads G, M; forms X in registers; returns G0 = X Xᵀ and W0 = X diag(s_d²) Xᵀ
#           (fp32 accumulation; W0's weighted operand split into an fp16 head and tail, `gram_polar._wgram_ref`), as
#           split-d partial sums reduced in a fixed order.
#   r x r   `gram_polar._fp16k_q` from G0 (r-space restart: X1 = c Q_r X is never formed): Q_t, c with
#           msign(X) = c Q_t X. A = fp16(c Q_t 2^-e) (2^e a per-matrix power of two for fp16's range);
#           ‖d‖² = 4^e Σ_i s_r_i² (A W0 Aᵀ)_ii, exact for the applied A (`update_norm`).
#   pass 2 (`dimuon_out2`): reads G, M again, writes M <- bf16(m) and next step's energies, re-forms X with the same
#           arithmetic (`_v2_x`), and adds coef 2^e diag(s_r) (A X) diag(s_d) into P in place.
#
# Pass 1 does not write M, so its programs may re-read any tile; pass 2 gives each program a d-chunk and all r rows,
# so each M element is read and written by one program.

if triton is not None:
    @triton.jit
    def _v2_x(M, G, off, msk, gs, beta, omb, sr, sd, sc, TALL: tl.constexpr):
        """Oriented tile (rows on r, columns on d): (m fp32, X = fp16(sc · inner)), inner = (L m) R in P's (p, q)
        order (L is s_r if not TALL, else s_d)."""
        old = tl.load(M + off, mask=msk, other=0.0).to(tl.float32)
        g = tl.load(G + off, mask=msk, other=0.0)
        m = beta * old + omb * (g * gs)
        if TALL:
            v = (sd[None, :] * m) * sr[:, None]
        else:
            v = (sr[:, None] * m) * sd[None, :]
        return m, (v * sc).to(tl.float16)

    @triton.jit
    def _v2_gram_kernel(M, G, GS, SR, SD, SC, WD, C, CW, r, d, nsplit, chunk, s_mr, s_md, beta, omb,
                        TALL: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
        """Partial (C, CW)[b, split] = X Xᵀ and X diag(WD) Xᵀ over d in [split·chunk, (split+1)·chunk), upper
        (BM, BM) tiles (lower programs exit; each off-diagonal tile also stored transposed); C, CW (n, nsplit, r, r)
        fp32. (Measured slower on the Llama r256 groups: forming a diagonal tile's rows once, by a runtime branch
        or by a separate diagonal launch; loading the second operand transposed; BM = 128 or 8 warps.)"""
        pid = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        nt = r // BM
        pair = pid // nsplit
        sp = pid % nsplit
        pm = pair // nt
        pn = pair % nt
        if pm > pn:
            return
        rm = pm * BM + tl.arange(0, BM)
        rn = pn * BM + tl.arange(0, BM)
        rk = tl.arange(0, BK)
        base = b * r * d
        gs = tl.load(GS)
        sc = tl.load(SC + b)
        srm = tl.load(SR + b * r + rm)
        srn = tl.load(SR + b * r + rn)
        acc = tl.zeros((BM, BM), dtype=tl.float32)
        accw = tl.zeros((BM, BM), dtype=tl.float32)
        k0 = sp * chunk
        k1 = tl.minimum(k0 + chunk, d)
        for k in range(k0, k1, BK):
            kk = k + rk
            ka = kk < k1
            sd = tl.load(SD + b * d + kk, mask=ka, other=0.0)
            msk = ka[None, :]
            _, xa = _v2_x(M, G, base + rm[:, None] * s_mr + kk[None, :] * s_md, msk, gs, beta, omb, srm, sd, sc,
                          TALL)
            _, xb = _v2_x(M, G, base + rn[:, None] * s_mr + kk[None, :] * s_md, msk, gs, beta, omb, srn, sd, sc,
                          TALL)
            xbt = tl.trans(xb)
            acc += tl.dot(xa, xbt)
            w = tl.load(WD + b * d + kk, mask=ka, other=0.0)
            tw = xa.to(tl.float32) * w[None, :]
            hi = tw.to(tl.float16)
            lo = (tw - hi.to(tl.float32)).to(tl.float16)
            accw += tl.dot(hi, xbt)
            accw += tl.dot(lo, xbt)
        cb = (b * nsplit + sp) * r * r
        tl.store(C + cb + rm[:, None] * r + rn[None, :], acc)
        tl.store(CW + cb + rm[:, None] * r + rn[None, :], accw)
        if pm != pn:
            tl.store(C + cb + rn[None, :] * r + rm[:, None], acc)
            tl.store(CW + cb + rn[None, :] * r + rm[:, None], accw)

    @triton.jit
    def _v2_out_kernel(M, G, GS, SR, SD, SC, A, CF, P, ERP, ED, r, d, s_mr, s_md, s_pb, s_pr, s_pd, beta, omb,
                       TALL: tl.constexpr, RB: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """d-chunk pn of matrix b, all RB = r rows: M <- bf16(m) in place; ERP[b, pn] the r-side energy partials of
        the stored M over the chunk, ED[b] its d-side energies; P[b] += CF[b] diag(SR) (A_b X) diag(SD) with
        A (n, r, r) fp16 contiguous (fp32 accumulation)."""
        pn = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        rn = pn * BN + tl.arange(0, BN)
        nmask = rn < d
        ra = tl.arange(0, RB)
        rk = tl.arange(0, BK)
        base = b * r * d
        gs = tl.load(GS)
        sc = tl.load(SC + b)
        sd = tl.load(SD + b * d + rn, mask=nmask, other=0.0)
        acc = tl.zeros((RB, BN), dtype=tl.float32)
        ed = tl.zeros((BN,), dtype=tl.float32)
        nchunk = tl.num_programs(0)
        a_ptr = A + b * r * r + ra[:, None] * r + rk[None, :]
        msk = nmask[None, :]
        for k in range(0, RB, BK):
            kr = k + rk
            off = base + kr[:, None] * s_mr + rn[None, :] * s_md
            srk = tl.load(SR + b * r + kr)
            m, x = _v2_x(M, G, off, msk, gs, beta, omb, srk, sd, sc, TALL)
            st = m.to(tl.bfloat16)
            tl.store(M + off, st, mask=msk)
            s = st.to(tl.float32)
            s = s * s
            ed += tl.sum(s, axis=0)
            tl.store(ERP + (b * nchunk + pn) * r + kr, tl.sum(s, axis=1))
            acc += tl.dot(tl.load(a_ptr), x)
            a_ptr += BK
        tl.store(ED + b * d + rn, ed, mask=nmask)
        sr = tl.load(SR + b * r + ra)
        cf = tl.load(CF + b)
        if TALL:
            val = (sd[None, :] * acc) * sr[:, None]
        else:
            val = (sr[:, None] * acc) * sd[None, :]
        pp = P + b * s_pb + ra[:, None] * s_pr + rn[None, :] * s_pd
        tl.store(pp, tl.load(pp, mask=msk, other=0.0) + cf * val, mask=msk)


# measured on Llama-3.2-1B's r256 groups, RTX PRO 6000 (scripts/bench/dimuon_v2_micro.py); `programs` sets the d-split
# (fewer programs: fewer partial r x r sums to reduce)
GRAM2_CFG = dict(BM=64, BK=32, num_warps=4, num_stages=4, programs=300)
OUT2_CFG = dict(BN=64, BK=64, num_warps=8, num_stages=2)


def _orient_strides(M):
    """(r, d, s_mr, s_md) of an (n, p, q) contiguous buffer viewed small-side-first."""
    n, p, q = M.shape
    return (q, p, 1, q) if p > q else (p, q, q, 1)


def _v2_x_torch(M, G, gscale, s_r, s_d, sc, beta):
    """(m fp32 (n, p, q), X = fp16(sc · L m R) small-side-first): `_v2_x`'s arithmetic."""
    m = beta * M.float() + (1.0 - beta) * (G.float() * gscale)
    if M.shape[-2] > M.shape[-1]:
        v = ((s_d[..., :, None] * m) * s_r[..., None, :]).transpose(-2, -1)
    else:
        v = (s_r[..., :, None] * m) * s_d[..., None, :]
    return m, (v * sc.view(-1, 1, 1)).to(torch.float16)


def _gram2_impl(M: torch.Tensor, G: torch.Tensor, gscale: torch.Tensor, s_r: torch.Tensor, s_d: torch.Tensor,
                sc: torch.Tensor, beta: float, kernel: bool, cfg=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass 1: (X Xᵀ, X diag(s_d²) Xᵀ), (n, r, r) fp32 each, X = fp16(sc · L m R) small-side-first; M, G are only
    read. s_r (n, r), s_d (n, d) the small- / large-side conditioners, sc (n,) powers of two."""
    w = s_d.square().contiguous()
    if not kernel:
        from lora_playground.kernels.gram_polar import _wgram_ref
        _, X = _v2_x_torch(M, G, gscale, s_r, s_d, sc, beta)
        Xf = X.float()
        return Xf @ Xf.transpose(-2, -1), _wgram_ref(X, w)
    n = M.shape[0]
    r, d, s_mr, s_md = _orient_strides(M)
    c = cfg or GRAM2_CFG
    BM, BK = c["BM"], c["BK"]
    nt = r // BM
    npairs = nt * (nt + 1) // 2
    nsplit = max(1, min(triton.cdiv(d, 512), triton.cdiv(c["programs"], n * npairs)))
    chunk = triton.cdiv(triton.cdiv(d, nsplit), BK) * BK
    nsplit = triton.cdiv(d, chunk)
    C = torch.empty((n, nsplit, r, r), dtype=torch.float32, device=M.device)
    CW = torch.empty_like(C)
    _v2_gram_kernel[(nt * nt * nsplit, n)](M, G, gscale, s_r.contiguous(), s_d.contiguous(), sc.contiguous(), w,
                                           C, CW, r, d, nsplit, chunk, s_mr, s_md, float(beta), float(1.0 - beta),
                                           TALL=M.shape[-2] > M.shape[-1], BM=BM, BK=BK, num_warps=c["num_warps"],
                                           num_stages=c["num_stages"])
    if nsplit == 1:
        return C[:, 0], CW[:, 0]
    return C.sum(1), CW.sum(1)


def _gram2_fake(M, G, gscale, s_r, s_d, sc, beta, kernel):
    n, r = s_r.shape
    return M.new_empty((n, r, r), dtype=torch.float32), M.new_empty((n, r, r), dtype=torch.float32)


def _out2_impl(M: torch.Tensor, G: torch.Tensor, gscale: torch.Tensor, s_r: torch.Tensor, s_d: torch.Tensor,
               sc: torch.Tensor, A: torch.Tensor, coef: torch.Tensor, P: torch.Tensor, beta: float,
               kernel: bool, cfg=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass 2: M <- bf16(m) in place and P += coef · diag(s_r) (A X) diag(s_d) in place (transposed into P when
    tall), X re-formed as in pass 1; returns the row and column energies of the stored M, (n, p) and (n, q) fp32.
    A (n, r, r) fp16, coef (n,) fp32."""
    tall = M.shape[-2] > M.shape[-1]
    if not kernel:
        m, X = _v2_x_torch(M, G, gscale, s_r, s_d, sc, beta)
        st = m.to(M.dtype)
        M.copy_(st)
        o = A.float() @ X.float()
        if tall:
            o = o.transpose(-2, -1)
            lc, rc = s_d[..., :, None], s_r[..., None, :]
        else:
            lc, rc = s_r[..., :, None], s_d[..., None, :]
        P.add_((coef.view(-1, 1, 1) * (lc * o * rc)).to(P.dtype))
        s = st.float().square()
        return s.sum(-1), s.sum(-2)
    n = M.shape[0]
    r, d, s_mr, s_md = _orient_strides(M)
    c = cfg or OUT2_CFG
    nchunk = triton.cdiv(d, c["BN"])
    erp = torch.empty((n, nchunk, r), dtype=torch.float32, device=M.device)
    ed = torch.empty((n, d), dtype=torch.float32, device=M.device)
    sb, s0, s1 = P.stride()
    s_pr, s_pd = (s1, s0) if tall else (s0, s1)
    _v2_out_kernel[(nchunk, n)](M, G, gscale, s_r.contiguous(), s_d.contiguous(), sc.contiguous(), A.contiguous(),
                                coef.contiguous(), P, erp, ed, r, d, s_mr, s_md, sb, s_pr, s_pd, float(beta),
                                float(1.0 - beta), TALL=tall, RB=r, BN=c["BN"], BK=c["BK"],
                                num_warps=c["num_warps"], num_stages=c["num_stages"])
    er = erp.sum(1)
    return (ed, er) if tall else (er, ed)


def _out2_fake(M, G, gscale, s_r, s_d, sc, A, coef, P, beta, kernel):
    n, p, q = M.shape
    return M.new_empty((n, p), dtype=torch.float32), M.new_empty((n, q), dtype=torch.float32)


def _register_v2():
    """As `_register`, for the v2 passes."""
    ns = torch.ops.lora_playground
    if not hasattr(ns, "dimuon_gram2"):
        def gram2(M: torch.Tensor, G: torch.Tensor, gscale: torch.Tensor, s_r: torch.Tensor, s_d: torch.Tensor,
                  sc: torch.Tensor, beta: float, kernel: bool) -> tuple[torch.Tensor, torch.Tensor]:
            return globals()["_gram2_impl"](M, G, gscale, s_r, s_d, sc, beta, kernel)
        op = torch.library.custom_op("lora_playground::dimuon_gram2", mutates_args=())(gram2)
        op.register_fake(lambda *a: globals()["_gram2_fake"](*a))
    if not hasattr(ns, "dimuon_out2"):
        def out2(M: torch.Tensor, G: torch.Tensor, gscale: torch.Tensor, s_r: torch.Tensor, s_d: torch.Tensor,
                 sc: torch.Tensor, A: torch.Tensor, coef: torch.Tensor, P: torch.Tensor, beta: float,
                 kernel: bool) -> tuple[torch.Tensor, torch.Tensor]:
            return globals()["_out2_impl"](M, G, gscale, s_r, s_d, sc, A, coef, P, beta, kernel)
        op = torch.library.custom_op("lora_playground::dimuon_out2", mutates_args=("M", "P"))(out2)
        op.register_fake(lambda *a: globals()["_out2_fake"](*a))
    return ns.dimuon_gram2, ns.dimuon_out2


dimuon_gram2, dimuon_out2 = _register_v2()

V2_RMS_LOG2 = -6    # κ puts the estimated RMS of κ·inner at 2^-6: an entry holding the whole norm, ~2^-6 sqrt(r d),
#                     stays below fp16's max for a momentum up to ~2^12 times the estimate (r d <= 2^21)


def v2_scale(ER, left, right):
    """κ (n,) = 2^k with 2^k RMS_est(inner) ≈ 2^V2_RMS_LOG2, RMS_est from the stored momentum's row energies ER
    (n, p): ‖L M R‖²_F ≤ max(R)² Σ_p L_p² ER_p. 1 where that is 0."""
    p, q = left.shape[-1], right.shape[-1]
    est = ((left.square() * ER).sum(-1) * right.amax(-1).square() / (p * q)).sqrt()
    k = torch.round(V2_RMS_LOG2 - torch.log2(est.clamp_min(1e-30))).clamp(-100, 100)
    return torch.where(est > 0, torch.exp2(k), torch.ones_like(est))


def v2_apply_factor(Qs):
    """(A, 2^e): A = fp16(Qs 2^-e) with e per matrix so that max |A| is in [2^14, 2^15) (an exact power-of-two
    scale into fp16's range); 2^e = 1 where Qs is 0."""
    amax = Qs.abs().amax(dim=(-2, -1))
    _, ex = torch.frexp(amax)                       # amax < 2^ex
    p2 = torch.where(amax > 0, torch.exp2((ex - 15).float()), torch.ones_like(amax))
    return (Qs / p2.view(-1, 1, 1)).to(torch.float16), p2


def update_norm(Q, W, s_r, h2=False):
    """‖diag(s_r) Q X1 diag(s_d)‖_F for W = X1 diag(s_d²) X1ᵀ: sqrt(Σ_i s_r_i² (Q W Qᵀ)_ii), (n,). W is split into a
    bf16 head (exact at TF32) and a residual so a TF32 matmul (the trainer's matmul precision) keeps ~fp32 accuracy; Q is fp16,
    exact at TF32. h2 (Q fp16): Q W as `kernels.gram.bmm_h2` instead, two fp16 products on a power-of-two-scaled fp16
    head / tail split of W in one kernel (its torch reference `bmm_h2_ref` off CUDA)."""
    Qf = Q.float()
    if h2:
        from lora_playground.kernels.gram import bmm_h2, bmm_h2_ref
        if Q.dtype != torch.float16:
            raise ValueError("update_norm h2 needs an fp16 Q")
        QW = (bmm_h2 if Q.is_cuda else bmm_h2_ref)(Q, W.float())
    else:
        Wh = W.to(torch.bfloat16).float()
        QW = Qf @ Wh + Qf @ (W - Wh)
    return ((QW * Qf).sum(-1) * s_r.square()).sum(-1).clamp_min(0).sqrt()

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


def update_norm(Q, W, s_r):
    """‖diag(s_r) Q X1 diag(s_d)‖_F for W = X1 diag(s_d²) X1ᵀ: sqrt(Σ_i s_r_i² (Q W Qᵀ)_ii), (n,). W is split into a
    bf16 head (exact at TF32) and a residual so a TF32 matmul (the trainer's matmul precision) keeps ~fp32 accuracy; Q is fp16,
    exact at TF32."""
    Qf = Q.float()
    Wh = W.to(torch.bfloat16).float()
    QW = Qf @ Wh + Qf @ (W - Wh)
    return ((QW * Qf).sum(-1) * s_r.square()).sum(-1).clamp_min(0).sqrt()

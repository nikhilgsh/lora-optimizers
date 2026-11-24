"""Opt-in torch.compile of a whole optimizer step.

`enable_step_compile(optim)` compiles the per-step numeric body of
  * CurvatureWhitenLoRA and its subclasses (kl-diag-polar-lora = PoLoRA,
    kl-lowrank-polar-lora = Nystrom): `CurvatureWhitenLoRA.enable_step_compile`;
  * the vendored Dimuon (third_party/dimuon.py, dimuon-lora): `_install_dimuon` below.

Why: at small shapes (the CE LoRA toy) the eager step is Python-dispatch bound
(thousands of tiny kernels, each launched from Python); one traced graph removes
that dispatch and Inductor fuses the elementwise chains. Off unless called; the
eager step is untouched. Results agree with the eager step to float rounding
(fusion changes the order of operations), not bitwise.

The learning rate enters the compiled body as a float32 tensor, so a schedule
does not recompile. Besides a python float, `lr` may be an object with an
`as_tensor(device)` method returning a per-pair (CurvatureWhitenLoRA, pair order)
or per-matrix (Dimuon, stacked shape-group order) vector; that is how the toy's
per-cell lr (scripts/toy/lora_teacher_ce_batched.PerCellLR) enters.
"""
import math

import torch

from .optim import CurvatureWhitenLoRA
from .third_party import dimuon as _dm


def enable_step_compile(optim, mode=None, fullgraph=False, backend="inductor", dynamic=None, whole_step=False,
                        stacked=False, fused=False, cuda_graph=False):
    """Compile `optim`'s step in place; returns `optim`. Raises TypeError for an
    optimizer without a compiled path (so a caller cannot silently run eager).
    whole_step (Dimuon only): all shape groups in one graph, see `_install_dimuon`.
    stacked (Dimuon whole_step only): parameters, grads and momenta as views into one buffer per shape group, so
    the step gathers and scatters nothing (`_DimuonStacks`).
    fused (stacked Dimuon at msign_precision fp16k only): the fused passes of `_dimuon_whole_fused`; "v2": the
    two-pass `_dimuon_whole_fused_v2`.
    cuda_graph: the steady-state compiled step is captured once into a torch.cuda.CUDAGraph and replayed (no
    dynamo guard evaluation, no CUDA-graph-tree bookkeeping, no per-kernel launches); the compile mode is then the
    Inductor default (the manual graph replaces reduce-overhead's graph trees, which cannot nest in a capture).
    Stacked state only (every tensor the graph reads or writes has a fixed address). Steps that change control
    flow run the ungraphed compiled (or eager) body and drop the graph, which is re-captured on the next plain
    step (`CurvatureWhitenLoRA._cg_step`, `_install_dimuon_whole`)."""
    if fused and not stacked:
        raise ValueError("fused Dimuon step needs stacked=True")
    if is_dimuon_ref(optim):
        if stacked and not whole_step:
            raise ValueError("stacked Dimuon state needs whole_step=True")
        if cuda_graph and not stacked:
            raise ValueError("cuda_graph Dimuon step needs stacked=True")
        if stacked:
            return _install_dimuon_whole(optim, mode=mode, fullgraph=fullgraph, backend=backend, dynamic=dynamic,
                                         stacked=True, fused=fused, cuda_graph=cuda_graph)
        return _install_dimuon(optim, mode=mode, fullgraph=fullgraph, backend=backend, dynamic=dynamic,
                               whole_step=whole_step)
    if whole_step or stacked:
        raise TypeError(f"whole_step / stacked are Dimuon options, not {type(optim).__name__}'s")
    if isinstance(optim, CurvatureWhitenLoRA):
        return optim.enable_step_compile(mode=mode, fullgraph=fullgraph, backend=backend, dynamic=dynamic,
                                         cuda_graph=cuda_graph)
    raise TypeError(f"no compiled step for {type(optim).__name__}")


def supports_step_compile(optim):
    # cw_merged_fro is not traced here: an optimizer with it on runs the eager step
    return (isinstance(optim, CurvatureWhitenLoRA) and not getattr(optim, "cw_merged_fro", False)) \
        or is_dimuon_ref(optim)


def is_dimuon_ref(optim):
    """The vendored Dimuon, or `dimuon_gram.DimuonGramMsign` (the same step with the shared msign): the two
    optimizers `_install_dimuon` compiles."""
    from .dimuon_gram import DimuonGramMsign
    return type(optim) in (_dm.Dimuon, DimuonGramMsign)


def _dimuon_polar(inner, precision):
    """The msign of one DiMuon shape group. `precision` is the vendored routine's ("fp16" / "fp32" / "fp64"), or
    "gram:<msign_precision>:<nsteps>[:<kernel 0|1>]" for the shared Gram-space routine (`optim.msign_gram_shared`;
    `DimuonGramMsign.polar_key`)."""
    if precision.startswith("gram:"):
        from .optim import msign_gram_shared
        _, mp, nsteps, *k = precision.split(":")          # "gram:fp16k:<n>:<0|1>" carries the kernel decision
        kernel = (k[0] == "1") if k else None
        return msign_gram_shared((inner,), int(nsteps), mp, kernel=kernel)[0].to(inner.dtype)
    return _dm._polar_express(inner, precision)


# ── Dimuon ──────────────────────────────────────────────────────────────────
def _dimuon_group(ps, gs, moms, neg_target, *, beta1, damping, precision, state_dtype, momentum_dtype):
    """One shape group of `third_party.dimuon.Dimuon.step` for 2-D factors with
    stored momentum, no grad clipping (scale = 1) and every grad present: the same
    operations, calling the vendored `_conditioner` / `_polar_express`. Writes the
    rounded momentum into `moms` and the step into `ps` in place. The reference's
    `if not live.any(): continue` host sync and its `live` mask (a full read of the
    conditioned momentum) are dropped: a zero conditioned momentum has a zero polar
    factor in both msign routines, so d = 0 and d / max(‖d‖, tiny) is already the
    reference's zero step, and adding it leaves the same parameters."""
    g3 = torch.stack([g.to(state_dtype) for g in gs])
    old3 = torch.stack([m.to(state_dtype) for m in moms])
    left = _dm._conditioner(old3, -1, damping)
    right = _dm._conditioner(old3, -2, damping)
    m_new = beta1 * old3 + (1.0 - beta1) * 1.0 * g3
    if momentum_dtype == torch.bfloat16 and m_new.dtype == torch.float64:
        stored = m_new.to(torch.float32).to(momentum_dtype)
    else:
        stored = m_new.to(momentum_dtype)
    for i, m in enumerate(moms):
        m.copy_(stored[i])
    inner = left[..., :, None] * m_new * right[..., None, :]
    polar = _dimuon_polar(inner, precision)       # exactly 0 where inner is 0 (both msign routines)
    # d = L polar R and ‖d‖_F reduced straight from polar (‖d‖² = Σ polar² L² R²), so d is never written to memory
    # and read back: the update below recomputes it inside its own kernel. d = 0 gives the reference's zero step.
    lc, rc = left[..., :, None], right[..., None, :]
    dn = (polar.square() * lc.square() * rc.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    delta = (neg_target / dn.clamp_min(torch.finfo(polar.dtype).tiny)) * (lc * polar * rc)
    for i, p in enumerate(ps):
        p.add_(delta[i].to(p.dtype))


def _neg_target(lr, rank, n, device):
    """-lr·√rank·(rank/32)^0.175 as float32: 0-d for a python lr, (n, 1, 1) for a
    per-matrix lr. Formed in double per matrix and rounded once, as the eager
    step's python-float (or PerCellLR) arithmetic does."""
    c1, c2 = math.sqrt(rank), (rank / 32) ** 0.175
    if hasattr(lr, "as_tensor"):          # per-matrix lr (PerCellLR): python doubles in .values
        vals = [-(v * c1 * c2) for v in lr.values]
        if len(vals) != n:
            raise RuntimeError(f"per-matrix lr has {len(vals)} entries, shape group has {n}")
        return torch.tensor(vals, dtype=torch.float32, device=device).view(n, 1, 1)
    return torch.tensor(-(float(lr) * c1 * c2), dtype=torch.float32, device=device)


def _install_dimuon(optim, mode=None, fullgraph=False, backend="inductor", dynamic=None, whole_step=False):
    """whole_step=False: one compiled call per shape group (the original path).
    whole_step=True: every shape group of a param group in ONE traced graph (one Inductor
    program; one CUDA graph under mode="reduce-overhead"), with a python-float lr held in a
    persistent device buffer refreshed by `fill_` (no host->device copy, no host sync, no
    recompile as the schedule moves)."""
    if optim.grad_clip_norm > 0:
        raise ValueError("compiled Dimuon step supports grad_clip_norm = 0 only")
    if whole_step:
        return _install_dimuon_whole(optim, mode=mode, fullgraph=fullgraph, backend=backend, dynamic=dynamic)
    eager_step = type(optim).step
    fns = {}
    static = set()          # CUDA graphs (reduce-overhead): params and momenta are mutated in place
    cudagraphs = mode in ("reduce-overhead", "max-autotune")

    def fn_for(beta1):
        f = fns.get(beta1)
        if f is None:
            def body(ps, gs, moms, neg_target):
                _dimuon_group(ps, gs, moms, neg_target, beta1=beta1, damping=optim.damping,
                              precision=getattr(optim, "polar_key", optim.precision), state_dtype=optim.state_dtype,
                              momentum_dtype=optim.momentum_dtype)
            f = fns[beta1] = torch.compile(body, mode=mode, fullgraph=fullgraph, backend=backend,
                                           dynamic=dynamic)
        return f

    @torch.no_grad()
    def step(closure=None):
        ps_all = [p for g in optim.param_groups for p in g["params"]]
        # first step (no momentum yet), a closure, a missing grad or a non-2-D
        # factor: the vendored eager step
        if (closure is not None or any(p.grad is None or p.dim() != 2 or "momentum" not in optim.state[p]
                                       for p in ps_all)):
            return eager_step(optim, closure)
        for group in optim.param_groups:
            lr, beta1 = group["lr"], group["beta1"]
            groups = {}
            for p in group["params"]:
                groups.setdefault((tuple(p.shape), p.device, p.dtype), []).append(p)
            for (shape, dev, _), ps in groups.items():
                if cudagraphs:
                    for p in ps:
                        for t in (p, optim.state[p]["momentum"]):
                            if id(t) not in static:
                                torch._dynamo.mark_static_address(t)
                                static.add(id(t))
                fn_for(beta1)(ps, [p.grad for p in ps], [optim.state[p]["momentum"] for p in ps],
                              _neg_target(lr, min(shape), len(ps), dev))
        return None

    optim.step = step
    optim._step_compiled = True
    return optim


def _dimuon_whole(groups, *, beta1, damping, precision, state_dtype, momentum_dtype):
    """Every shape group of one param group: `_dimuon_group` per group, unrolled at trace time
    into one graph. groups: list of (ps, gs, moms, neg_target)."""
    for ps, gs, moms, neg_target in groups:
        _dimuon_group(ps, gs, moms, neg_target, beta1=beta1, damping=damping, precision=precision,
                      state_dtype=state_dtype, momentum_dtype=momentum_dtype)


def _dimuon_group_stacked(P, G, M, neg_target, gscale, *, beta1, damping, precision, state_dtype, momentum_dtype):
    """`_dimuon_group` on stacked buffers: P (n, a, b) the parameters, G their grads, M the stored momenta, each
    the backing store of the per-parameter views. Same operations; the stack and the per-matrix copy / add are
    one op each on the buffer."""
    g3 = G.to(state_dtype) * gscale          # gscale: the trainer's clip coefficient (1 otherwise)
    old3 = M.to(state_dtype)
    left = _dm._conditioner(old3, -1, damping)
    right = _dm._conditioner(old3, -2, damping)
    m_new = beta1 * old3 + (1.0 - beta1) * 1.0 * g3
    if momentum_dtype == torch.bfloat16 and m_new.dtype == torch.float64:
        M.copy_(m_new.to(torch.float32).to(momentum_dtype))
    else:
        M.copy_(m_new.to(momentum_dtype))
    inner = left[..., :, None] * m_new * right[..., None, :]
    polar = _dimuon_polar(inner, precision)       # exactly 0 where inner is 0 (both msign routines)
    # d = L polar R and ‖d‖_F reduced straight from polar (‖d‖² = Σ polar² L² R²), so d is never written to memory
    # and read back: the update below recomputes it inside its own kernel. d = 0 gives the reference's zero step.
    lc, rc = left[..., :, None], right[..., None, :]
    dn = (polar.square() * lc.square() * rc.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    delta = (neg_target / dn.clamp_min(torch.finfo(polar.dtype).tiny)) * (lc * polar * rc)
    P.add_(delta.to(P.dtype))


class _DimuonStacks:
    """Per (param group, shape group): one buffer each for the parameters, their grads and the momenta; every
    parameter's .data and .grad and every state["momentum"] is a view into them. Built at install (parameters,
    grads) and at the first compiled step (momenta: the eager first step creates them). `sync()` before every
    compiled step re-attaches anything that was replaced -- a zero_grad(set_to_none=True), an
    Optimizer.load_state_dict (which replaces the momentum tensors) -- by copying its values into the buffer, so a
    replacement costs one copy and never a silent read of a stale buffer."""

    def __init__(self, optim, energies=False):
        self.optim = optim
        self.energies = energies    # fused step: also hold the stored momentum's row / column energies ("ER", "EC")
        self.groups = []            # per param group: list of (key, ps, {"P","G","M"})
        with torch.no_grad():
            for group in optim.param_groups:
                sg = {}
                for p in group["params"]:
                    sg.setdefault((tuple(p.shape), p.device, p.dtype), []).append(p)
                out = []
                for key, ps in sg.items():
                    P = torch.stack([p.detach() for p in ps]).contiguous()
                    G = torch.zeros_like(P)
                    for j, p in enumerate(ps):
                        p.data = P[j]
                        p.grad = G[j]
                    out.append((key, ps, {"P": P, "G": G, "M": None, "ER": None, "EC": None, "E_ok": False}))
                self.groups.append(out)

    @torch.no_grad()
    def sync(self):
        st = self.optim.state
        for out in self.groups:
            for key, ps, b in out:
                if b["M"] is None:
                    b["M"] = torch.stack([st[p]["momentum"] for p in ps]).contiguous()
                    for j, p in enumerate(ps):
                        st[p]["momentum"] = b["M"][j]
                    b["E_ok"] = False
                    # each view's address, so the per-step check below indexes no buffer (a select per view per
                    # step cost ~0.6 ms of host time ahead of the step's first launch)
                    b["ptrs"] = [(b["P"][j].data_ptr(), b["G"][j].data_ptr(), b["M"][j].data_ptr())
                                 for j in range(len(ps))]
                if all(p.data_ptr() == pp and p.grad is not None and p.grad.data_ptr() == pg
                       and st[p]["momentum"].data_ptr() == pm for p, (pp, pg, pm) in zip(ps, b["ptrs"])):
                    if self.energies and not b["E_ok"]:
                        self._energies(b)
                    continue
                for j, p in enumerate(ps):
                    if p.data_ptr() != b["P"][j].data_ptr():         # a .data swap: copy the value back in
                        b["P"][j].copy_(p.detach()); p.data = b["P"][j]
                    if p.grad is None or p.grad.data_ptr() != b["G"][j].data_ptr():
                        if p.grad is not None:
                            b["G"][j].copy_(p.grad)
                        else:
                            b["G"][j].zero_()
                        p.grad = b["G"][j]
                    m = st[p]["momentum"]
                    if m.data_ptr() != b["M"][j].data_ptr():
                        b["M"][j].copy_(m); st[p]["momentum"] = b["M"][j]
                        b["E_ok"] = False
                if self.energies and not b["E_ok"]:
                    self._energies(b)

    @staticmethod
    def _energies(b):
        """Energies of the stored momentum, as the step reads it (in place once they exist)."""
        s = b["M"].float().square()
        if b["ER"] is None:
            b["ER"], b["EC"] = s.sum(-1), s.sum(-2)
        else:
            b["ER"].copy_(s.sum(-1)); b["EC"].copy_(s.sum(-2))
        b["E_ok"] = True

    def invalidate_energies(self):
        """The momentum may have changed outside the fused step (an eager step writes it in place)."""
        for out in self.groups:
            for _, _, b in out:
                b["E_ok"] = False

    @torch.no_grad()
    def zero_grad(self):
        for out in self.groups:
            for key, ps, b in out:
                b["G"].zero_()
                for j, p in enumerate(ps):
                    p.grad = b["G"][j]


def _dimuon_whole_stacked(groups, *, beta1, damping, precision, state_dtype, momentum_dtype):
    for P, G, M, neg_target, gscale in groups:
        _dimuon_group_stacked(P, G, M, neg_target, gscale, beta1=beta1, damping=damping, precision=precision,
                              state_dtype=state_dtype, momentum_dtype=momentum_dtype)


def _cond_from_energy(energy, damping):
    """`third_party.dimuon._conditioner` given the energies it reduces (the same operations after the sum)."""
    peak = energy.amax(dim=-1, keepdim=True)
    cond = (energy / peak.clamp_min(torch.finfo(energy.dtype).tiny) + damping) ** -0.25
    return torch.where(peak > 0, cond, torch.ones_like(cond))


def _dimuon_whole_fused(groups, *, beta1, damping, nsteps, kernel):
    """`_dimuon_whole_stacked` under msign_precision fp16k with the passes fused (kernels/dimuon_fused.py). groups:
    (P, G, M, ER, EC, neg_target, gscale) per shape group, ER / EC the row / column energies of the stored momentum M
    (carried from the previous step's momentum kernel; `_DimuonStacks.sync` forms them when M is (re)attached).
    One msign call over every shape group (all share the small side r). Same operations as `_dimuon_group_stacked`
    with the fp16k msign up to fp32 summation order; ‖d‖ comes from r x r quantities (`dimuon_fused.update_norm`)."""
    from .kernels.dimuon_fused import dimuon_apply, dimuon_momentum, update_norm
    from .kernels.gram_polar import polar_express_gram_fp16k
    from .optim import _polar_express_horizon_coeffs
    Zs, dws, meta = [], [], []
    for P, G, M, ER, EC, neg_target, gscale in groups:
        left = _cond_from_energy(ER, damping)
        right = _cond_from_energy(EC, damping)
        inner, er, ec = dimuon_momentum(M, G, gscale, left, right, beta1, kernel)
        ER.copy_(er)
        EC.copy_(ec)
        tall = P.shape[-2] > P.shape[-1]
        s_r, s_d = (right, left) if tall else (left, right)
        Zs.append(inner)
        dws.append(s_d.square())
        meta.append((P, s_r, s_d, neg_target, tall))
    # msign_gram_shared's fp16k call (eps 1e-8), stopped before its output product
    Qs, X1s, Ws = polar_express_gram_fp16k(Zs, _polar_express_horizon_coeffs(nsteps), restart_at=2, eps=1e-8,
                                           safety_factor=1.05, kernel=kernel, dweights=dws)
    for (P, s_r, s_d, neg_target, tall), Q, X1, W in zip(meta, Qs, X1s, Ws):
        dn = update_norm(Q, W, s_r)
        coef = neg_target.reshape(-1) / dn.clamp_min(torch.finfo(torch.float32).tiny)
        dimuon_apply(P, Q, X1, s_r, s_d, coef, tall, kernel)


def _dimuon_whole_fused_v2(groups, *, beta1, damping, nsteps, kernel, h2=frozenset()):
    """`_dimuon_whole_fused` in two passes over the (r x d) objects, inner never stored (kernels/dimuon_fused.py,
    v2): pass 1 reads G, M for X = fp16(κ inner)'s Gram and weighted Gram, the msign runs in r x r space from that
    Gram (r-space restart), pass 2 re-reads G, M, writes M and the energies and adds the update into P. The
    conditioners come from the carried energies, so both passes form the same X.
    h2 (`fused_arg` parts, default none): "restart_h2", the r-space restart's two products by `kernels.gram.bmm_h2`
    (fp16 head / tail split of the fp32 operand, two fp16 products) instead of `bmm` at tf32x3; "norm_h2", the update
    norm's Q W the same way (`dimuon_fused.update_norm` h2) instead of two TF32 GEMMs. ~fp32 either way."""
    from .kernels.dimuon_fused import dimuon_gram2, dimuon_out2, update_norm, v2_apply_factor, v2_scale
    from .kernels import gram_polar as gp
    from .optim import _polar_express_horizon_coeffs
    G0s, W0s, meta = [], [], []
    for P, G, M, ER, EC, neg_target, gscale in groups:
        left = _cond_from_energy(ER, damping)
        right = _cond_from_energy(EC, damping)
        tall = P.shape[-2] > P.shape[-1]
        s_r, s_d = (right, left) if tall else (left, right)
        sc = v2_scale(ER, left, right)
        G0, W0 = dimuon_gram2(M, G, gscale, s_r, s_d, sc, beta1, kernel)
        G0s.append(G0)
        W0s.append(W0)
        meta.append((P, G, M, ER, EC, neg_target, gscale, s_r, s_d, sc))
    sizes = [g.shape[0] for g in G0s]
    scs = torch.cat([m[-1] for m in meta])
    if kernel:
        rr, scast, restart = gp._rr, gp._scast, gp.restart_product("restart_h2" in h2)
    else:
        rr, scast = gp._rr_ref, gp._scast_ref
        restart = lambda Qh, G: ((Qh.double() @ G.double()) @ Qh.double().transpose(-2, -1)).float()  # noqa: E731
    # msign_gram_shared's fp16k constants (eps 1e-8 in inner's units: κ eps in X's)
    Qt, cx = gp._fp16k_q(torch.cat(G0s), _polar_express_horizon_coeffs(nsteps), 2, 1e-8 * scs, 1.05, rr=rr,
                         scast=scast, restart=restart)
    A, p2 = v2_apply_factor(Qt * cx.view(-1, 1, 1))
    for (P, G, M, ER, EC, neg_target, gscale, s_r, s_d, sc), W0, a, e2 in zip(meta, W0s, A.split(sizes),
                                                                               p2.split(sizes)):
        dn = update_norm(a, W0, s_r, h2="norm_h2" in h2) * e2
        coef = torch.where(dn > 0, neg_target.reshape(-1) / dn.clamp_min(torch.finfo(torch.float32).tiny) * e2,
                           torch.zeros_like(dn))
        er, ec = dimuon_out2(M, G, gscale, s_r, s_d, sc, a, coef, P, beta1, kernel)
        ER.copy_(er)
        EC.copy_(ec)


FUSED_H2_PARTS = ("restart_h2", "norm_h2")


def fused_arg(args):
    """`enable_step_compile`'s fused argument from train.py's flags: "v2", True or False; with --dimuon_fused_h2
    parts, "v2+<part>+..." (v2 only)."""
    if not getattr(args, "dimuon_fused_step", False):
        return False
    if not getattr(args, "dimuon_fused_v2", False):
        if getattr(args, "dimuon_fused_h2", ""):
            raise ValueError("--dimuon_fused_h2 needs --dimuon_fused_v2")
        return True
    parts = _fused_h2_parts(getattr(args, "dimuon_fused_h2", ""))
    return "+".join(["v2", *[p for p in FUSED_H2_PARTS if p in parts]])


def _fused_h2_parts(spec):
    parts = frozenset(p.strip() for p in str(spec or "").replace("+", ",").split(",") if p.strip())
    bad = parts - set(FUSED_H2_PARTS)
    if bad:
        raise ValueError(f"dimuon_fused_h2: unknown part(s) {sorted(bad)}; choose from {FUSED_H2_PARTS}")
    return parts


def _fused_split(fused):
    """fused (True / False / "v2" / "v2+<h2 parts>") -> (True / False / "v2", h2 parts)."""
    if isinstance(fused, str) and fused.startswith("v2"):
        return "v2", _fused_h2_parts(fused[2:])
    return fused, frozenset()


def dimuon_fused_ok(optim):
    """Whether the fused stacked step (`_dimuon_whole_fused`) supports `optim`: DimuonGramMsign at msign_precision
    fp16k, fp32 state, bf16 momentum, a restart within the steps."""
    return (getattr(optim, "msign_precision", None) == "fp16k" and optim.state_dtype == torch.float32
            and optim.momentum_dtype == torch.bfloat16 and getattr(optim, "ns_steps", 0) >= 3)


def _install_dimuon_whole(optim, mode=None, fullgraph=False, backend="inductor", dynamic=None, stacked=False,
                          fused=False, cuda_graph=False):
    eager_step = type(optim).step
    if cuda_graph:
        if not stacked:
            raise ValueError("cuda_graph Dimuon step needs stacked=True")
        mode = None if mode in ("reduce-overhead", "max-autotune") else mode    # the manual graph replaces the trees
    # on: replay (False runs the same compiled callable ungraphed: the harness's exactness check)
    cg = {"graph": None, "warm": False, "key": None, "pool": None, "on": True}
    fused, h2 = _fused_split(fused)
    if fused and not dimuon_fused_ok(optim):
        raise ValueError("the fused Dimuon step needs dimuon_msign gram at msign_precision fp16k (ns_steps >= 3), "
                         "fp32 state and bf16 momentum")
    stacks = _DimuonStacks(optim, energies=fused) if stacked else None
    # the Triton kernels: decided here, outside the trace (polar_key carries the tl.dot capability)
    fused_kernel = fused and getattr(optim, "polar_key", "").endswith(":1") and all(
        min(p.shape) % 64 == 0 for g in optim.param_groups for p in g["params"])
    if fused == "v2":       # the output kernel holds all r rows of a d-chunk: r a power of two up to 256
        fused_kernel = fused_kernel and all(min(p.shape) in (64, 128, 256)
                                            for g in optim.param_groups for p in g["params"])
    if stacked:
        if any(p.dtype != torch.float32 for g in optim.param_groups for p in g["params"]):
            raise ValueError("stacked Dimuon state needs fp32 parameters")
        optim.zero_grad = lambda set_to_none=True: stacks.zero_grad()     # keep the grads attached as views
        optim.grad_scale_buf = torch.ones((), dtype=torch.float32,
                                          device=optim.param_groups[0]["params"][0].device)

        def _bufs():
            for out in stacks.groups:
                for key, ps, b in out:
                    for j, p in enumerate(ps):
                        if p.data_ptr() != b["P"][j].data_ptr() or p.grad is None \
                                or p.grad.data_ptr() != b["G"][j].data_ptr():
                            return None
            return ([b["P"] for out in stacks.groups for _, _, b in out],
                    [b["G"] for out in stacks.groups for _, _, b in out])
        optim.stacked_param_grad_buffers = _bufs
    fns = {}
    cudagraphs = mode in ("reduce-overhead", "max-autotune")
    marked = {}             # id -> tensor marked static (held so an id is never reused by a new tensor)
    lr_bufs = {}            # (param-group index, shape-group key) -> float32 0-d device buffer
    sig = {}                # param-group index -> data_ptr signature the CUDA graph was recorded on

    def mark(t):
        if id(t) not in marked:
            torch._dynamo.mark_static_address(t)
            marked[id(t)] = t

    def fn_for(beta1):
        f = fns.get(beta1)
        if f is None:
            def body(groups):
                if fused:
                    if fused == "v2":
                        return _dimuon_whole_fused_v2(groups, beta1=beta1, damping=optim.damping,
                                                      nsteps=optim.ns_steps, kernel=fused_kernel, h2=h2)
                    return _dimuon_whole_fused(groups, beta1=beta1, damping=optim.damping, nsteps=optim.ns_steps,
                                               kernel=fused_kernel)
                (_dimuon_whole_stacked if stacked else _dimuon_whole)(
                    groups, beta1=beta1, damping=optim.damping,
                    precision=getattr(optim, "polar_key", optim.precision),
                    state_dtype=optim.state_dtype, momentum_dtype=optim.momentum_dtype)
            f = fns[beta1] = torch.compile(body, mode=mode, fullgraph=fullgraph, backend=backend,
                                           dynamic=dynamic)
        return f

    @torch.no_grad()
    def step(closure=None):
        ps_all = [p for g in optim.param_groups for p in g["params"]]
        # first step (no momentum yet), a closure, a missing grad or a non-2-D factor: the vendored eager step
        if (closure is not None or any(p.grad is None or p.dim() != 2 or "momentum" not in optim.state[p]
                                       for p in ps_all)):
            if stacked:     # the eager step reads p.grad: apply the clip coefficient to the grads themselves
                for out in stacks.groups:
                    for _, _, b in out:
                        b["G"].mul_(optim.grad_scale_buf)
                stacks.invalidate_energies()
            cg["graph"] = None
            return eager_step(optim, closure)
        if stacked:
            stacks.sync()
        use_graph = cuda_graph and cg["on"]
        if use_graph:
            hp = tuple((group["lr"], group["beta1"]) for group in optim.param_groups)
            if cg["graph"] is not None and hp == cg["key"]:
                cg["graph"].replay()         # the steady state: one launch, no guards, no per-group python
                return None
            if cg["graph"] is not None and tuple(b for _, b in hp) != tuple(b for _, b in cg["key"]):
                cg["graph"] = None           # beta1 is baked into the trace
        calls = []
        for gi, group in enumerate(optim.param_groups):
            lr, beta1 = group["lr"], group["beta1"]
            shape_groups = {}
            for p in group["params"]:
                shape_groups.setdefault((tuple(p.shape), p.device, p.dtype), []).append(p)
            args = []
            for key, ps in shape_groups.items():
                shape, dev = key[0], key[1]
                moms = [optim.state[p]["momentum"] for p in ps]
                if hasattr(lr, "as_tensor"):          # per-matrix lr (toy PerCellLR)
                    nt = _neg_target(lr, min(shape), len(ps), dev)
                else:
                    nt = lr_bufs.get((gi, key))
                    if nt is None:
                        nt = lr_bufs[(gi, key)] = torch.zeros((), dtype=torch.float32, device=dev)
                    # the python double rounded once to float32, as _neg_target's torch.tensor does
                    nt.fill_(-(float(lr) * math.sqrt(min(shape)) * (min(shape) / 32) ** 0.175))
                if stacked:
                    b = next(b for k, _, b in stacks.groups[gi] if k == key)
                    if cudagraphs:
                        for t in (b["P"], b["G"], b["M"], optim.grad_scale_buf) + ((b["ER"], b["EC"]) if fused else ()):
                            mark(t)
                        if not hasattr(lr, "as_tensor"):
                            mark(nt)
                    if fused:
                        args.append((b["P"], b["G"], b["M"], b["ER"], b["EC"], nt, optim.grad_scale_buf))
                    else:
                        args.append((b["P"], b["G"], b["M"], nt, optim.grad_scale_buf))
                    continue
                if cudagraphs:
                    for t in (*ps, *moms):
                        mark(t)
                    if not hasattr(lr, "as_tensor"):
                        mark(nt)
                args.append((ps, [p.grad for p in ps], moms, nt))
            if cudagraphs and not stacked:
                now = tuple(t.data_ptr() for ps, _, moms, _ in args for t in (*ps, *moms))
                if sig.setdefault(gi, now) != now:
                    # a parameter or momentum was re-allocated (e.g. a state load): the CUDA graph
                    # re-records on the new addresses; printed so a per-step re-record is visible
                    print("[step_compile] dimuon: static tensor addresses changed; CUDA graph re-records",
                          flush=True)
                    sig[gi] = now
            calls.append((beta1, args))
        if use_graph and hasattr(optim.param_groups[0]["lr"], "as_tensor"):
            raise ValueError("cuda_graph Dimuon step needs a python-float lr (a per-matrix lr is a fresh tensor)")
        if use_graph and cg["graph"] is not None:   # only the lr moved: its buffers were refilled above
            cg["key"] = hp
            cg["graph"].replay()
            return None
        if use_graph and cg["warm"]:
            # capture after one ungraphed compiled step (compile, Triton first launches and cuBLAS init are done);
            # capture records without running, so the step itself is the first replay
            if cg["pool"] is None:
                cg["pool"] = torch.cuda.graph_pool_handle()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=cg["pool"]):
                for beta1, args in calls:
                    fn_for(beta1)(args)
            cg["graph"], cg["key"] = g, hp
            g.replay()
            return None
        for beta1, args in calls:
            fn_for(beta1)(args)
        if use_graph:
            cg["warm"], cg["key"] = True, hp
        return None

    optim.step = step
    optim._step_compiled = True
    optim._step_compile_cuda_graph = cg if cuda_graph else None
    optim._dimuon_stacks = stacks
    optim._step_compile_whole = True
    optim._step_compile_fused = bool(fused)
    return optim

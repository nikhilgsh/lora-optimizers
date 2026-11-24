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
                        stacked=False):
    """Compile `optim`'s step in place; returns `optim`. Raises TypeError for an
    optimizer without a compiled path (so a caller cannot silently run eager).
    whole_step (Dimuon only): all shape groups in one graph, see `_install_dimuon`.
    stacked (Dimuon whole_step only): parameters, grads and momenta as views into one buffer per shape group, so
    the step gathers and scatters nothing (`_DimuonStacks`)."""
    if is_dimuon_ref(optim):
        if stacked and not whole_step:
            raise ValueError("stacked Dimuon state needs whole_step=True")
        if stacked:
            return _install_dimuon_whole(optim, mode=mode, fullgraph=fullgraph, backend=backend, dynamic=dynamic,
                                         stacked=True)
        return _install_dimuon(optim, mode=mode, fullgraph=fullgraph, backend=backend, dynamic=dynamic,
                               whole_step=whole_step)
    if whole_step or stacked:
        raise TypeError(f"whole_step / stacked are Dimuon options, not {type(optim).__name__}'s")
    if isinstance(optim, CurvatureWhitenLoRA):
        return optim.enable_step_compile(mode=mode, fullgraph=fullgraph, backend=backend, dynamic=dynamic)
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

    def __init__(self, optim):
        self.optim = optim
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
                    out.append((key, ps, {"P": P, "G": G, "M": None}))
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


def _install_dimuon_whole(optim, mode=None, fullgraph=False, backend="inductor", dynamic=None, stacked=False):
    eager_step = type(optim).step
    stacks = _DimuonStacks(optim) if stacked else None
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
            return eager_step(optim, closure)
        if stacked:
            stacks.sync()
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
                        for t in (b["P"], b["G"], b["M"], optim.grad_scale_buf):
                            mark(t)
                        if not hasattr(lr, "as_tensor"):
                            mark(nt)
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
            fn_for(beta1)(args)
        return None

    optim.step = step
    optim._step_compiled = True
    optim._step_compile_whole = True
    return optim

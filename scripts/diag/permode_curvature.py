"""Per-mode curvature and noise at a training checkpoint, with the optimizer's OWN linearized step.

For a checkpoint of kl-lowrank-polar-lora (Nyström, class LowRankCurvatureWhitenLoRA) or kl-diag-polar-lora
(PoLoRA, class CurvatureWhitenLoRA): rebuild the optimizer from the checkpoint's command line, restore its saved
state, and linearize its next step in the polar-step sense of previews/linearized_polar_nqm.md (Lemma 1, §8, §8b).

Symbols (one factor f = A or B of a selected LoRA pair; flat vectors concatenate the selected factors)
  q_f        the polar input before conditioning: the Nesterov momentum m̂ = μ(μ m + (1-μ) g) + (1-μ) g, μ = beta1,
             with m the saved momentum and g one batch-16 training gradient (the linearization point).
  K_in, K_out  the optimizer's conditioning maps into and out of the polar (A: X ↦ C_B^{-½} X Q̂^{-½}, Q̂ the
             diagonal metric plus Nyström's rank-k part; B mirrored). Measured by running the optimizer's own
             step code with the polar replaced (StepProbe), never re-implemented; K_out = K_inᵀ is checked.
  X_f = K_in q_f, the matrix the polar acts on (captured from the real step).
  P0_f       D h(X_f): the Jacobian of the IMPLEMENTED polar, the spectral map σ ↦ p(σ/s_f) of Polar Express at
             the frozen Frobenius pre-norm s_f = ‖X_f‖_F (nlalib.polar.SpectralMapJacobian); --p0 exact uses
             D msign instead (nlalib PolarJacobian).
  c_f        the frozen step scale: the real step is ΔW_f = -c_f K_out φ(X_f) (c_f = c_A ρ/σmax(W_A) in the code),
             read off the parameter change.
  P          = blockdiag_f c_f K_out P0_f K_in: the step's Jacobian in q at the checkpoint rate. Under unit-weight
             momentum (A4 of §8) it is the per-step map from a gradient to a parameter change.
  S          = blockdiag_f √c_f K_out P0_f^½  (polar space -> parameter space), so P = S Sᵀ.
  G          token-mean Gauss-Newton of the held-out cross entropy (nlalib.curvature.NetworkGN) on --n_gn contexts.
  H̃          = Sᵀ G S, same nonzero spectrum as P^½ G P^½. Eigenpairs (λ_i, v_i); u_i = S v_i is the mode's
             parameter-space direction (P G u_i = λ_i u_i). λ_i is the per-step contraction at the checkpoint rate.
  ḡ          mean gradient over N_mb held-out microbatches; g_B a batch-B gradient (mean of B/b_mb microbatches).
  b_i        = ⟨ḡ, u_i⟩;  c_i(B) = Var⟨g_B, u_i⟩ (per-step noise variance along the mode, measured at B = 16, 128).

Per-mode dynamics (derivation). Linearize the loss at the optimum of the measured subspace, δ = θ - θ*,
gradient g_t = G δ_t + ξ_t. One step with rate multiplier m_t is δ_{t+1} = δ_t - m_t P g_t. Expand δ = Σ_i z_i u_i.
Since P G u_i = λ_i u_i and P ξ = S Sᵀ ξ = Σ_i ⟨u_i, ξ⟩ u_i (v_i a complete orthonormal basis of the polar space),
    z_{i,t+1} = (1 - m_t λ_i) z_{i,t} - m_t ⟨u_i, ξ_t⟩,     Var⟨u_i, ξ_t⟩ = c_i(B).
The loss is ½ δᵀ G δ = Σ_i ½ λ_i z_i² (v_iᵀ H̃ v_j = λ_i δ_ij) and the mean gradient's component is
⟨u_i, ḡ⟩ = v_iᵀ H̃ z = λ_i z_i, so z_{i,0} = b_i/λ_i and ℓ_{i,0} = b_i²/(2λ_i). The recursion is linear with
independent noise, so for any z_0
    E z_{i,L}² = A_i² z_{i,0}² + c_i N_i,   A_i = Π_t (1 - m_t λ_i),   N_i = Σ_t m_t² Π_{s>t} (1 - m_s λ_i)²,
and the loss removed by L steps of the schedule m (linear decay m_t = 1 - t/L) is
    R_i(L) = ℓ_{i,0} - E ℓ_{i,L} = b_i² φ_b(λ_i) - c_i φ_n(λ_i),   φ_b = (1 - A²)/(2λ),   φ_n = ½ λ N
(lora_playground.permode; tests/test_permode.py checks it against a 1-D simulation and against §8b's continuum
form ℓ = ℓ_0 e^{-u} + c G(u)/(2u), u = λL). At a constant rate a mode equilibrates at the floor
c_i/(2(2 - λ_i)) ≈ c_i/4 (variance c_i/(λ_i(2 - λ_i)) ∝ c_i(1)/(λ_i B)); the decay removes the floor of modes with
λ_i L ≳ 1 and leaves the frozen noise of slower ones. Assumptions: P and G constant over the decay (frozen c_f,
P0, conditioner statistics), unit-weight momentum (A4), noise independent across steps, co-diagonal noise (A3)
for the per-mode noise; the subspace sums below need no A3.

Totals over ALL modes of the selected subspace (no top-k truncation), by Gauss quadrature on Lanczos runs from
Sᵀḡ and from Sᵀξ (ξ a microbatch-difference noise sample):  Σ_i b_i² φ_b(λ_i) = ḡᵀ S φ_b(H̃) Sᵀ ḡ and
Σ_i c_i φ_n(λ_i) = tr(φ_n(H̃) Sᵀ Σ_B S) = E_ξ ξᵀ S φ_n(H̃) Sᵀ ξ.

Checks in the output (`checks`): K_in linearity and K_out = K_inᵀ; the probe pipeline reproduces the real step;
implemented-polar map against the optimizer's polar output; finite-difference Jacobian of the real optimizer step
against -(1-μ²) c K_out P0 K_in v (implemented and exact P0); λ_max by power iteration against the top Ritz value;
Ritz convergence (m/2 vs m); held-out Rayleigh quotients of the Ritz vectors on --n_gn_ho independent contexts.

Sample-operator inflation: G on n contexts is a sample of the population GN, and in this ~2·10^7-dimensional,
spectrally flat operator its top Ritz values are set by sample noise (they scale ∝ 1/n, and the held-out Rayleigh
quotients of their Ritz vectors are orders of magnitude smaller). `checks.ngn_ladder` (Ritz top-4 vs n) and the
per-mode `lam_ho` (u_iᵀ G_ho u_i on independent contexts, unbiased along a fixed direction) expose it; the per-mode
predictions use lam_ho. The subspace quadrature uses the sample operator's Ritz nodes and inherits the inflation;
the Hutchinson trace, the noise trace and ‖Sᵀḡ‖² are unbiased.

Layers: --layers (default 4,11: one early-middle and one late block, all 7 projections each, as in
scripts/diag/conditioner_swap.py); the operator is the principal block of the selected factors (cross-layer
curvature outside it is dropped).

Usage:
  python scripts/diag/permode_curvature.py --ckpt <ckpt_stepN> --out results/permode/<name>.json [--smoke]
  python scripts/diag/permode_curvature.py --compare nys.json polora.json --out results/permode/survival.json
"""
import argparse
import json
import math
import os
import shlex
import sys
import time

import numpy as np
import torch

T0 = time.time()


def log(**d):
    d["sec"] = round(time.time() - T0, 1)
    print(json.dumps(d, default=float), flush=True)


# ────────────────────────────────────────────────────────────────────── optimizer probe
class StepProbe:
    """Runs the optimizer's real step() on chosen gradients, from the checkpoint state every time, with the polar
    (`_split_direction_op`) and the W_A/W_B σ_max call (`_smax_warm`) intercepted. Selected pairs `sel`.

    modes  real : polar as implemented; records X = K_in q and φ(X) and W = K_out φ(X); the parameters move.
           kin  : momentum zeroed, polar returns 0; records X for gradient g -> K_in((1-μ²) g).
           kout : polar returns the supplied z; records W = K_out z.
    The lowrank refresh/observe hooks (state updates after the step) are disabled; state and parameters are
    restored before every call."""

    def __init__(self, opt, pairs, sel):
        from lora_playground.optim import CurvatureWhitenLoRA
        if not isinstance(opt, CurvatureWhitenLoRA):
            raise TypeError(f"{type(opt).__name__} is not a CurvatureWhitenLoRA")
        bad = dict(use_polar=not opt.use_polar, nesterov=not opt.cw_nesterov, soap_v=opt.soap_v,
                   picard=opt.cw_picard_iters != 1, solved_rho=bool(getattr(opt, "cw_solved_rho", False)),
                   schedule=opt._step_schedule is not None, unpinned=bool(opt.cw_unpinned),
                   flat_outer=bool(opt.flat_outer), msign=opt.msign != "full", diag_metric=not opt.diag_metric,
                   precond=opt.precond_method != "gram_ns",
                   innovation=getattr(opt, "lowrank_innovation", "off") != "off",
                   mm_rescale=os.environ.get("LORA_MULTIMOMENT_RESCALE", "0") == "1")
        if any(bad.values()):
            raise ValueError(f"unsupported optimizer configuration: {[k for k, v in bad.items() if v]}")
        self.opt, self.pairs, self.sel = opt, pairs, list(sel)
        for i in self.sel:
            A, B = pairs[i]
            if A.shape[0] > min(A.shape[1], B.shape[0]):
                raise ValueError("small-side branch (r > width) not supported")
        self.mu = float(opt.beta1)
        self.ps0 = {i: {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in st.items()}
                    for i, st in opt.pair_state.items()}
        self.w0 = [(A.detach().clone(), B.detach().clone()) for A, B in pairs]
        self.sid = {id(st): i for i, st in opt.pair_state.items()}
        self.orig_dir = opt._split_direction_op
        self.orig_smax = opt._smax_warm
        opt._lowrank_refresh = lambda *a, **k: None
        opt._lowrank_observe = lambda *a, **k: None
        opt.log_basic_diagnostics = False
        opt._split_direction_op = self._dir
        opt._smax_warm = self._smax
        self.mode, self.rec, self.zin = None, {}, None
        self.calls, self.sec = 0, 0.0

    def restore(self):
        for i, st in self.opt.pair_state.items():
            st.clear()
            st.update({k: (v.clone() if torch.is_tensor(v) else v) for k, v in self.ps0[i].items()})
        with torch.no_grad():
            for (A, B), (A0, B0) in zip(self.pairs, self.w0):
                A.copy_(A0)
                B.copy_(B0)

    def _dir(self, Z, states, key, side):
        idx = [self.sid[id(st)] for st in states]
        if self.mode == "real":
            out = self.orig_dir(Z, states, key, side)
            for j, i in enumerate(idx):
                if i in self.sel:
                    self.rec[("X", i, side)] = Z[j].detach().clone()
                    self.rec[("phi", i, side)] = out[j].detach().clone()
            return out
        if self.mode == "kin":
            for j, i in enumerate(idx):
                if i in self.sel:
                    self.rec[("X", i, side)] = Z[j].detach().clone()
            return torch.zeros_like(Z)
        out = torch.zeros_like(Z)
        for j, i in enumerate(idx):
            if i in self.sel:
                out[j] = self.zin[(i, side)]
        return out

    def _smax(self, M, states, key, n_warm=3):
        if key in ("v_sigma_WA", "v_sigma_WB"):
            side = key[-1]
            for j, st in enumerate(states):
                i = self.sid[id(st)]
                if i in self.sel:
                    self.rec[("W", i, side)] = M[j].detach().clone()
        return self.orig_smax(M, states, key, n_warm)

    def run(self, mode, grads, z=None):
        """grads: {(i, side): tensor} for selected factors (missing / unselected -> 0, or `full` real grads)."""
        t = time.time()
        self.restore()
        self.mode, self.rec, self.zin = mode, {}, z
        if mode in ("kin", "kout"):
            for st in self.opt.pair_state.values():
                st["m_A"].zero_()
                st["m_B"].zero_()
        for i, (A, B) in enumerate(self.pairs):
            A.grad = grads.get((i, "A"), torch.zeros_like(A)).to(A.dtype).clone()
            B.grad = grads.get((i, "B"), torch.zeros_like(B)).to(B.dtype).clone()
        self.opt.step()
        if mode == "real":
            for i in self.sel:
                for s, P in zip("AB", self.pairs[i]):
                    self.rec[("d", i, s)] = (P.detach().float() - self.w0[i]["AB".index(s)].float()).clone()
        for A, B in self.pairs:
            A.grad = B.grad = None
        rec = self.rec
        self.restore()
        torch.cuda.synchronize()
        self.calls += 1
        self.sec += time.time() - t
        return rec


# ────────────────────────────────────────────────────────────────────── linearized step operator
class LinearStep:
    """Flat-vector operators on the selected factors (layout = `blocks`, NetworkGN's parameter order)."""

    def __init__(self, probe, blocks, mu, X, c, p0="implemented", nsteps=8, eps=1e-8):
        from nlalib.polar import PolarJacobian, SpectralMapJacobian
        from lora_playground.permode import polar_express_scalar
        self.probe, self.blocks, self.mu = probe, blocks, mu
        self.c = c
        self.J, self.neg = {}, {}
        for (_, i, s, shape, off, n) in blocks:
            Xd = X[(i, s)].double()
            if p0 == "exact":
                J = PolarJacobian(Xd, damping=1e-6, relative=True)
            else:
                sf = float(Xd.norm()) + eps

                def h(sig, sf=sf):
                    return torch.as_tensor(polar_express_scalar(sig.cpu().numpy()/sf, nsteps)[0], dtype=sig.dtype,
                                           device=sig.device)

                def dh(sig, sf=sf):
                    return torch.as_tensor(polar_express_scalar(sig.cpu().numpy()/sf, nsteps)[1]/sf, dtype=sig.dtype,
                                           device=sig.device)
                J = SpectralMapJacobian(Xd, h, dh)
                self.neg[(i, s)] = (J.n_negative, J.negative_mass)
            self.J[(i, s)] = J
        self.n = sum(b[5] for b in blocks)

    def split(self, v):
        return {(i, s): v[off:off + n].view(shape) for (_, i, s, shape, off, n) in self.blocks}

    def join(self, d):
        return torch.cat([d[(i, s)].reshape(-1).float() for (_, i, s, _, _, _) in self.blocks])

    def kin(self, x):
        g = {k: v/(1 - self.mu**2) for k, v in self.split(x).items()}
        rec = self.probe.run("kin", g)
        return self.join({(i, s): rec[("X", i, s)] for (_, i, s, *_r) in self.blocks})

    def kout(self, z):
        rec = self.probe.run("kout", {}, z=self.split(z))
        return self.join({(i, s): rec[("W", i, s)] for (_, i, s, *_r) in self.blocks})

    def p0(self, y, p):
        d = self.split(y)
        return self.join({k: self.J[k].apply(v.double(), p).float() for k, v in d.items()})

    def scale(self, y, power):
        d = self.split(y)
        return self.join({k: v*self.c[k]**power for k, v in d.items()})

    def S(self, y):          # polar -> parameter:  √c K_out P0^½ y
        return self.scale(self.kout(self.p0(y, 0.5)), 0.5)

    def St(self, x):         # parameter -> polar:  √c P0^½ K_in x
        return self.scale(self.p0(self.kin(x), 0.5), 0.5)

    def P(self, x):          # c K_out P0 K_in x
        return self.scale(self.kout(self.p0(self.kin(x), 1.0)), 1.0)


# ────────────────────────────────────────────────────────────────────── helpers
def rel(a, b):
    return float((a - b).norm()/b.norm().clamp_min(1e-30))


def tridiag_ritz(alpha, beta, j):
    from scipy.linalg import eigh_tridiagonal
    a = np.asarray(alpha[:j])
    b = np.asarray(beta[:j - 1])
    return np.sort(eigh_tridiagonal(a, b, eigvals_only=True))[::-1]


def gauss(out):
    from nlalib.lanczos import gauss_rule
    al = np.asarray(out["alpha"])
    nodes, w, _ = gauss_rule(al, np.asarray(out["beta"])[:len(al) - 1])
    return nodes, w


def load_state(ckpt_dir, dev):
    """Model + optimizer from the checkpoint's own command line (train.py builders), state applied and verified."""
    from lora_playground import train as T
    from lora_playground.checkpoint import apply_checkpoint, checkpoint_mismatches, read_checkpoint
    meta = json.load(open(os.path.join(ckpt_dir, "meta.json")))
    toks = shlex.split(meta["cfg_snapshot"]["command"])
    toks = toks[1:] if toks and toks[0].endswith(".py") else toks
    drop_val = {"--checkpoint_dir", "--resume_from", "--checkpoint_keep_last", "--checkpoint_every"}
    drop_flag = {"--compile", "--keep_checkpoints"}
    kept, skip = [], False
    for t in toks:
        if skip:
            skip = False
            continue
        if t in drop_val:
            skip = True
            continue
        if t in drop_flag:
            continue
        kept.append(t)
    args = T.make_parser().parse_args(kept)
    args.use_liger = False
    args.gradient_checkpointing = False
    device, use_bf16, dtype = T.resolve_device(args, 1, 0)
    peft, _, svd_rank = T.build_model(args, device=device, dtype=dtype, world_size=1, local_rank=0)
    eff, _ = T.resolve_effective_optimizer(args)
    opt, _ = T.build_optimizer_from_args(args, peft.bare_model, eff, peft.dense_targets, svd_rank)
    ck = read_checkpoint(ckpt_dir)
    st = apply_checkpoint(ck, bare_model=peft.bare_model, optimizer=opt)
    bad = checkpoint_mismatches(ck, bare_model=peft.bare_model, optimizer=opt)
    if bad:
        raise RuntimeError(f"restored state differs from the checkpoint in {len(bad)} tensors: {bad[:5]}")
    return args, peft.bare_model, opt, st, kept


# ────────────────────────────────────────────────────────────────────── main measurement
def measure(a):
    from datasets import load_from_disk
    from torch.utils.data import DataLoader
    from nlalib.curvature import NetworkGN
    from nlalib.lanczos import lanczos_full, lanczos_lowmem
    from nlalib.polar import ritz_directions
    from nlalib.power import lambda_max_symmetric_op
    from lora_playground import permode as pm
    from lora_playground.data import PackingCollator
    from lora_playground.utils import collect_lora_pairs_named
    from ml_utils.rootdir import setup_root

    root = str(setup_root(__file__))
    dev = torch.device("cuda")
    args, bare, opt, rst, kept = load_state(a.ckpt, dev)
    log(event="loaded", ckpt=a.ckpt, optimizer=args.optimizer, step=rst["step"], lr=opt.param_groups[0]["lr"],
        lora_dropout=args.lora_dropout, max_grad_norm=getattr(args, "max_grad_norm", None))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(a.seed)
    named = collect_lora_pairs_named(bare, "default")
    pairs = [(A, B) for A, B, _ in named]
    names = [nm for _, _, nm in named]
    import re
    layers = {int(x) for x in a.layers.split(",")}
    sel = [i for i, nm in enumerate(names) if int(re.search(r"layers\.(\d+)\.", nm).group(1)) in layers]
    for A, B in pairs:
        assert A.dtype == torch.float32 and B.dtype == torch.float32, (A.dtype, B.dtype)
    which = {}
    for i in sel:
        which[id(pairs[i][0])] = (i, "A")
        which[id(pairs[i][1])] = (i, "B")
    sel_params = [(n, p) for n, p in bare.named_parameters() if id(p) in which]
    blocks, off = [], 0
    for n, p in sel_params:
        i, s = which[id(p)]
        blocks.append((n, i, s, tuple(p.shape), off, p.numel()))
        off += p.numel()
    nsel = off
    log(event="selected", layers=sorted(layers), pairs=len(sel), dim=nsel)

    ds = load_from_disk(os.path.join(root, args.data_dir, "train"))
    coll = PackingCollator(seq_length=args.max_seq_length, mask_dtype=torch.bfloat16)
    mbs = args.batch_size
    need = a.n_gn + a.n_gn_ho + a.n_eval + mbs*(args.grad_accum_steps + a.n_mb)
    cursor = [min(a.data_offset, len(ds) - need)]

    def take(k):
        lo = cursor[0]
        cursor[0] += k
        return ds.select(range(lo, lo + k))
    rows_gn, rows_ho, rows_eval = take(a.n_gn), take(a.n_gn_ho), take(a.n_eval)
    rows_lin = take(mbs*args.grad_accum_steps)
    rows_draw = take(mbs*a.n_mb)
    log(event="data", start=a.data_offset, rows=need)

    def batches(rows):
        for b in DataLoader(rows, batch_size=mbs, shuffle=False, num_workers=0, collate_fn=coll):
            yield {k: v.to(dev) for k, v in b.items()}

    def set_dtype(base):
        bare.to(base)
        for i in range(len(pairs)):
            m = bare.get_submodule(names[i].split("[")[0])
            m.lora_A["default"].float()
            m.lora_B["default"].float()
        for A, B in pairs:
            assert A.dtype == torch.float32
    bare.eval()

    # held-out loss at the checkpoint (paired across checkpoints by the shared rows)
    tot, ntok = 0.0, 0
    with torch.no_grad():
        for b in batches(rows_eval):
            k = int((b["labels"][:, 1:] != -100).sum())
            tot += float(bare(**b).loss)*k
            ntok += k
    eval_loss = tot/ntok
    log(event="eval_loss", eval_loss=eval_loss, tokens=ntok)

    # 1. linearization point: one batch-16 gradient (all pairs), the real step
    for A, B in pairs:
        A.requires_grad_(True)
        B.requires_grad_(True)
    gfull = {}
    acc = args.grad_accum_steps
    for b in batches(rows_lin):
        (bare(**b).loss/acc).backward()
    gnorm = math.sqrt(sum(float(p.grad.float().pow(2).sum()) for A, B in pairs for p in (A, B)))
    for i, (A, B) in enumerate(pairs):
        gfull[(i, "A")] = A.grad.detach().float().clone()
        gfull[(i, "B")] = B.grad.detach().float().clone()
        A.grad = B.grad = None
    probe = StepProbe(opt, pairs, sel)
    real = probe.run("real", gfull)
    X = {(i, s): real[("X", i, s)] for (_, i, s, *_r) in blocks}
    c, crec = {}, {}
    for (_, i, s, *_r) in blocks:
        W, d = real[("W", i, s)], real[("d", i, s)]
        cf = -float((d*W).sum()/(W*W).sum())
        c[(i, s)] = cf
        crec[f"{names[i]}.{s}"] = dict(c=cf, resid=rel(d, -cf*W))
    log(event="real_step", grad_l2=gnorm, probe_sec=probe.sec, c_median=float(np.median(list(c.values()))),
        c_resid_max=max(v["resid"] for v in crec.values()))
    lin = LinearStep(probe, blocks, probe.mu, X, c, p0=a.p0, nsteps=opt.ns_steps, eps=opt.eps)
    checks = dict(grad_l2_linpoint=gnorm, c=crec)
    checks["p0_negative_weights"] = {f"{names[i]}.{s}": v for (i, s), v in lin.neg.items()}

    # 2. structural checks of the probed maps
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    x1, x2 = (torch.randn(nsel, device=dev, generator=gen) for _ in range(2))
    y1 = torch.randn(nsel, device=dev, generator=gen)
    k1, k2, k12 = lin.kin(x1), lin.kin(x2), lin.kin(x1 + 2*x2)
    checks["kin_linearity_rel"] = rel(k12, k1 + 2*k2)
    o1 = lin.kout(y1)
    checks["adjoint_rel"] = abs(float((k1*y1).sum()) - float((x1*o1).sum()))/abs(float((k1*y1).sum()))
    phi = lin.join({(i, s): real[("phi", i, s)] for (_, i, s, *_r) in blocks})
    Wr = lin.join({(i, s): real[("W", i, s)] for (_, i, s, *_r) in blocks})
    checks["kout_reproduces_real_W_rel"] = rel(lin.kout(phi), Wr)
    qflat = lin.join({(i, s): (probe.mu*(probe.mu*probe.ps0[i]["m_" + s].float() + (1 - probe.mu)*gfull[(i, s)])
                               + (1 - probe.mu)*gfull[(i, s)]) for (_, i, s, *_r) in blocks})
    checks["kin_reproduces_real_X_rel"] = rel(lin.kin(qflat), lin.join(X))
    # implemented polar map vs the optimizer's φ(X)
    from lora_playground.permode import polar_express_scalar
    errs = []
    for (_, i, s, *_r) in blocks:
        Xd = X[(i, s)].double()
        U, sv, Vh = torch.linalg.svd(Xd, full_matrices=False)
        sf = float(Xd.norm()) + opt.eps
        hv = torch.as_tensor(polar_express_scalar(sv.cpu().numpy()/sf, opt.ns_steps)[0], device=dev)
        errs.append(rel((U*hv) @ Vh, real[("phi", i, s)].double()))
    checks["implemented_polar_rel_max"] = max(errs)
    log(event="structure", **{k: v for k, v in checks.items() if not isinstance(v, dict)})

    # finite-difference Jacobian of the real optimizer step vs the linearization
    from nlalib.polar import PolarJacobian
    fd = []
    for rep in range(a.fd_reps):
        v = torch.randn(nsel, device=dev, generator=gen)
        gs = lin.join({(i, s): gfull[(i, s)] for (_, i, s, *_r) in blocks})
        v = v*(gs.norm()/v.norm())
        lin_impl = -(1 - probe.mu**2)*lin.P(v)
        kv = lin.kin(v)
        ex = lin.join({k: (PolarJacobian(X[k].double(), damping=1e-6, relative=True).apply(t.double(), 1.0)).float()
                       for k, t in lin.split(kv).items()})
        lin_exact = -(1 - probe.mu**2)*lin.scale(lin.kout(ex), 1.0)
        row = dict()
        for eps in a.fd_eps:
            dd = {}
            for sg in (1, -1):
                g2 = dict(gfull)
                for k, t in lin.split(v).items():
                    g2[k] = gfull[k] + sg*eps*t
                r_ = probe.run("real", g2)
                dd[sg] = lin.join({(i, s): r_[("d", i, s)] for (_, i, s, *_r) in blocks})
            fdv = (dd[1] - dd[-1])/(2*eps)
            row[f"eps{eps:g}"] = dict(rel_implemented=rel(lin_impl, fdv), rel_exact=rel(lin_exact, fdv),
                                      cos_implemented=float((lin_impl*fdv).sum()/(lin_impl.norm()*fdv.norm())))
        fd.append(row)
    checks["fd_jacobian"] = fd
    log(event="fd_jacobian", fd=fd, probe_calls=probe.calls, probe_sec_per_call=probe.sec/probe.calls)

    # 3. Gauss-Newton operator on held-out contexts (fp32, no TF32)
    def ctx_list(rows):
        out, masks = [], []
        for b in batches(rows):
            for j in range(b["input_ids"].shape[0]):
                cj = {k: v[j:j + 1] for k, v in b.items()}
                w = torch.zeros(cj["labels"].shape[1], device=dev)
                w[:-1] = (cj["labels"][0, 1:] != -100).float()
                out.append({k: v for k, v in cj.items() if k != "labels"})
                masks.append(w)
        return out, masks

    def fwd(call, xb):
        kw = {k: torch.cat([x[k] for x in xb]) for k in xb[0]}
        dt = bare.get_input_embeddings().weight.dtype      # the additive 4-D mask must match the query dtype
        kw = {k: (v.to(dt) if torch.is_floating_point(v) else v) for k, v in kw.items()}
        return call(**kw).logits

    gn_fp32 = a.gn_dtype == "fp32"
    if gn_fp32:
        set_dtype(torch.float32)
    ac = None if gn_fp32 else torch.bfloat16
    keys = [n for n, _ in sel_params]
    xg, mg = ctx_list(rows_gn)
    xh, mh = ctx_list(rows_ho)
    gn = NetworkGN(bare, xg, None, chunk=1, params=keys, forward=fwd, mask=mg, autocast=ac)
    gn_ho = NetworkGN(bare, xh, None, chunk=1, params=keys, forward=fwd, mask=mh, autocast=ac)
    assert gn.names == keys

    def Gv(x, idx=None):
        return gn.gn_into_grad(x, idx).clone()

    def rq(op, U_):
        return np.concatenate([2*op.quad_forms([U_[j] for j in range(s0, min(len(U_), s0 + 2))], batched=False)
                               for s0 in range(0, len(U_), 2)])

    tg = time.time()
    _ = Gv(torch.randn(nsel, device=dev, generator=gen))
    torch.cuda.synchronize()
    t_g = time.time() - tg
    tp = time.time()
    _ = lin.St(lin.S(torch.randn(nsel, device=dev, generator=gen)))
    torch.cuda.synchronize()
    t_s = time.time() - tp
    log(event="timing", gn_product_sec=t_g, s_st_sec=t_s, matvec_sec=t_g + t_s,
        projected_lanczos_min=(t_g + t_s)*a.lanczos_m/60)

    nprod = [0]

    def Ht(j, y):
        nprod[0] += 1
        return lin.St(Gv(lin.S(y.float())))

    # context-doubling ladder: top Ritz values of the sample operator on the first n contexts, and the held-out
    # Rayleigh quotients of their Ritz vectors (sample-noise inflation shows as Ritz >> held-out and Ritz ∝ 1/n)
    ladder = []
    for n_ in a.ngn_ladder:
        if n_ >= a.n_gn:
            continue
        lzl = lanczos_full(lambda j, y, n_=n_: lin.St(Gv(lin.S(y.float()), list(range(n_)))),
                           torch.randn(nsel, device=dev, generator=gen), a.ladder_m, dot_dtype=torch.float32)
        th_l, E_l = ritz_directions(lzl, 4)
        del lzl
        ho = rq(gn_ho, torch.stack([lin.S(E_l[j].float()) for j in range(4)]))
        ladder.append(dict(n_gn=n_, ritz_top4=th_l.tolist(), lam_ho_top4=ho.tolist()))
        log(event="ladder", **ladder[-1])
    checks["ngn_ladder"] = ladder
    v0 = torch.randn(nsel, device=dev, generator=gen)
    lz = lanczos_full(Ht, v0, a.lanczos_m, dot_dtype=torch.float32)
    m_done = len(lz["alpha"])
    rz = tridiag_ritz(lz["alpha"], lz["beta"], m_done)
    rz_half = tridiag_ritz(lz["alpha"], lz["beta"], m_done//2)
    k = min(a.k, m_done//2)
    conv = np.abs(rz[:k] - rz_half[:k])/np.abs(rz[:k])
    theta, E = ritz_directions(lz, k)
    del lz
    log(event="lanczos", m=m_done, top=rz[:8].tolist(), conv_max_rel=float(conv.max()),
        conv_k_at_1pct=int(np.sum(conv < 0.01)))
    # λ_max by power iteration (independent start)
    lam_pi, _ = lambda_max_symmetric_op(lambda y: Ht(0, y), torch.randn(nsel, device=dev, generator=gen),
                                        n_iters=a.power_iters)
    checks["lambda_max_power"] = float(lam_pi)
    checks["lambda_max_lanczos"] = float(rz[0])
    checks["ritz_conv_rel_half_vs_full"] = conv.tolist()
    log(event="power", lam_power=lam_pi, lam_lanczos=float(rz[0]))
    U = torch.stack([lin.S(E[j].float()) for j in range(k)])          # (k, n) parameter-space mode directions
    # held-out Rayleigh quotients u_iᵀ G_ho u_i (= v_iᵀ H̃_ho v_i), JVP only
    lam_ho = rq(gn_ho, U)
    lam_in = rq(gn, U)
    log(event="rayleigh", lam_ritz=theta[:6].tolist(), lam_in=lam_in[:6].tolist(), lam_ho=lam_ho[:6].tolist())
    # Hutchinson trace of H̃ (Rademacher probes in the polar space)
    hq = []
    for _ in range(a.n_hutch):
        z = (torch.randint(0, 2, (nsel,), device=dev, generator=gen)*2 - 1).float()
        hq.append(2*gn.quad_forms([lin.S(z)], batched=False)[0])
    hq = np.array(hq)
    bulk = dict(trace_H=float(hq.mean()), trace_H_se=float(hq.std(ddof=1)/np.sqrt(len(hq))),
                topk_ritz_sum=float(theta.sum()))
    bulk["topk_trace_share"] = bulk["topk_ritz_sum"]/bulk["trace_H"]
    log(event="hutchinson", **bulk)

    # 4. gradient draws (bf16 base, the training dtype): projections on u_i, ḡ, noise probes, noise trace
    if gn_fp32:
        set_dtype(torch.bfloat16)
    for n_, p in bare.named_parameters():
        p.requires_grad_(id(p) in which)
    proj = np.zeros((a.n_mb, k))
    gsum = torch.zeros(nsel, device=dev, dtype=torch.float64)
    keep, ytr = [], []
    td = time.time()
    for mbi, b in enumerate(batches(rows_draw)):
        for _, p in sel_params:
            p.grad = None
        bare(**b).loss.backward()
        g = torch.cat([p.grad.reshape(-1).float() for _, p in sel_params])
        proj[mbi] = (U @ g).double().cpu().numpy()
        gsum += g.double()
        if mbi < 2*a.n_slq_noise:
            keep.append(g.clone())
        if mbi < a.n_trace:
            ytr.append(lin.St(g).cpu())
        if mbi == 7:
            log(event="draw_timing", sec_per_microbatch=(time.time() - td)/8, projected_min=(time.time() - td)/8*a.n_mb/60)
    for _, p in sel_params:
        p.grad = None
    gbar = (gsum/a.n_mb).float()
    log(event="draws_done", n_mb=a.n_mb, sec=time.time() - td)
    bmb = mbs                                                         # sequences per microbatch
    c_mb = proj.var(0, ddof=1)
    draws = {}
    for B in (16, 128):
        gsz = B//bmb
        nd = a.n_mb//gsz
        gm = proj[:nd*gsz].reshape(nd, gsz, k).mean(1)
        draws[B] = dict(n_draws=nd, c=gm.var(0, ddof=1))
    bhat = proj.mean(0)
    b2c = bhat**2 - c_mb/a.n_mb
    Y = torch.stack(ytr).double()
    tr_mb = float(((Y - Y.mean(0)).pow(2).sum())/(len(Y) - 1))
    stg = lin.St(gbar).double()
    gb_energy = float(stg.pow(2).sum()) - tr_mb/a.n_mb
    bulk.update(noise_trace_mb=tr_mb, noise_trace_B16=tr_mb*bmb/16, noise_trace_B128=tr_mb*bmb/128,
                topk_noise_share_B16=float(draws[16]["c"].sum()/(tr_mb*bmb/16)),
                topk_noise_share_mb=float(c_mb.sum()/tr_mb), grad_energy_StG=gb_energy,
                topk_grad_energy_share=float(b2c.sum()/gb_energy), n_trace=len(ytr))
    log(event="bulk", **bulk)

    # 5. Lanczos quadrature from Sᵀḡ and Sᵀξ for subspace totals (fp32 model again)
    if gn_fp32:
        set_dtype(torch.float32)
    gn.bind()
    quad = {}
    starts = [("gbar", stg.float())] + [(f"xi{j}", lin.St((keep[2*j] - keep[2*j + 1])/math.sqrt(2)))
                                         for j in range(a.n_slq_noise)]
    del keep
    for nm_, v in starts:
        out = lanczos_lowmem(Ht, v.to(dev), a.slq_m)
        nodes, w = gauss(out)
        quad[nm_] = dict(nodes=nodes.tolist(), weights=w.tolist(), norm2=float(v.double().pow(2).sum()))
    log(event="slq_done", products=nprod[0])

    # 6. per-mode table and decay predictions
    lam_use = np.clip(lam_ho, 1e-12, None)
    modes = []
    for j in range(k):
        modes.append(dict(lam_ritz=float(theta[j]), lam_in=float(lam_in[j]), lam_ho=float(lam_ho[j]),
                          b=float(bhat[j]), b2_corr=float(b2c[j]), c_mb=float(c_mb[j]),
                          c16=float(draws[16]["c"][j]), c128=float(draws[128]["c"][j]),
                          c16_over_c128=float(draws[16]["c"][j]/draws[128]["c"][j]),
                          snr16=float(b2c[j]/draws[16]["c"][j]),
                          loss0=float(b2c[j]/(2*lam_use[j])),
                          floor16=float(draws[16]["c"][j]*pm.stationary_floor(lam_use[j])),
                          var_ss16=float(draws[16]["c"][j]/(lam_use[j]*(2 - lam_use[j])))))
    preds = predict(modes, quad, tr_mb, bmb, a.n_mb, a.L, a.B_decay)
    res = dict(args=vars(a), ckpt=a.ckpt, optimizer=args.optimizer, step=rst["step"], command=kept,
               lr=opt.param_groups[0]["lr"], layers=sorted(layers), dim=nsel, eval_loss=eval_loss,
               eval_tokens=ntok, checks=checks, bulk=bulk, modes=modes, quadrature=quad, predictions=preds,
               timing=dict(total_sec=time.time() - T0, products=nprod[0], gn_product_sec=t_g, s_st_sec=t_s,
                           probe_calls=probe.calls, probe_sec=probe.sec))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    log(event="done", out=a.out, predictions=preds)


LAM_CAP = 1.999     # the per-mode recursion diverges for λ > 2; nodes above are capped (mass reported)


def predict(modes, quad, tr_mb, bmb, n_mb, Ls, B):
    """Loss removed by a final linear decay of L steps at batch B: top-k per-mode sum and subspace quadrature."""
    from lora_playground import permode as pm
    lam = np.array([m["lam_ho"] for m in modes]).clip(1e-12, LAM_CAP)
    b2 = np.array([m["b2_corr"] for m in modes])
    cB = np.array([m["c_mb"] for m in modes])*bmb/B
    out = {}
    for L in Ls:
        mult = pm.linear_decay(L)
        bias = b2*pm.phi_bias(lam, mult)
        noise = cB*pm.phi_noise(lam, mult)
        g = quad["gbar"]
        xis = [v for kk, v in quad.items() if kk.startswith("xi")]

        def qf(q, f):
            nodes = np.clip(np.array(q["nodes"]), 1e-12, LAM_CAP)
            return pm.quadrature(nodes, q["weights"], q["norm2"], f)
        noise_mb = float(np.mean([qf(q, lambda x: pm.phi_noise(x, mult)) for q in xis])) if xis else float("nan")
        bias_mb = float(np.mean([qf(q, lambda x: pm.phi_bias(x, mult)) for q in xis])) if xis else float("nan")
        sub_bias = qf(g, lambda x: pm.phi_bias(x, mult)) - bias_mb/n_mb
        sub_noise = noise_mb*bmb/B
        cap_mass = {kk: float(np.sum(np.array(q["weights"])[np.array(q["nodes"]) > LAM_CAP])) for kk, q in quad.items()}
        out[f"L{L}"] = dict(nodes_above_cap_weight=cap_mass, topk_bias=float(bias.sum()), topk_noise=float(noise.sum()),
                            topk_removed=float(bias.sum() - noise.sum()),
                            subspace_bias=sub_bias, subspace_noise=sub_noise,
                            subspace_removed=sub_bias - sub_noise,
                            floor_total_B=tr_mb*bmb/B/4)
    return out


def compare(a):
    """Survival of the eval-loss gap between two checkpoints through a final decay (per-mode model)."""
    x, y = (json.load(open(p)) for p in a.compare)
    d0 = x["eval_loss"] - y["eval_loss"]
    out = dict(a=a.compare[0], b=a.compare[1], eval_loss_a=x["eval_loss"], eval_loss_b=y["eval_loss"],
               gap0=d0, layers=x["layers"], note="removed loss counts only the selected layers; 'scaled' multiplies "
               "by n_layers_total/n_selected (homogeneous-layer assumption)")
    nl = a.n_layers_total/len(x["layers"])
    for L in a.L:
        k = f"L{L}"
        row = {}
        for src in ("topk", "subspace"):
            ra, rb = x["predictions"][k][f"{src}_removed"], y["predictions"][k][f"{src}_removed"]
            for sc, f in (("sel", 1.0), ("scaled", nl)):
                gap = d0 - f*(ra - rb)
                row[f"{src}_{sc}"] = dict(removed_a=f*ra, removed_b=f*rb, gap_after=gap,
                                          survival=gap/d0 if d0 != 0 else float("nan"))
        out[k] = row
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", nargs=2, default=None)
    ap.add_argument("--n_layers_total", type=int, default=16)
    ap.add_argument("--layers", default="4,11")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--lanczos_m", type=int, default=80)
    ap.add_argument("--power_iters", type=int, default=30)
    ap.add_argument("--n_gn", type=int, default=32, help="GN contexts for the operator")
    ap.add_argument("--n_gn_ho", type=int, default=8, help="independent GN contexts for Rayleigh quotients")
    ap.add_argument("--n_eval", type=int, default=64)
    ap.add_argument("--n_mb", type=int, default=2048, help="microbatches for ḡ and the draws (multiple of 32)")
    ap.add_argument("--n_trace", type=int, default=128, help="microbatches for the noise trace tr(SᵀΣS)")
    ap.add_argument("--n_hutch", type=int, default=16)
    ap.add_argument("--n_slq_noise", type=int, default=4)
    ap.add_argument("--slq_m", type=int, default=32)
    ap.add_argument("--fd_reps", type=int, default=2)
    ap.add_argument("--fd_eps", type=float, nargs="+", default=[1e-2, 1e-3])
    ap.add_argument("--gn_dtype", choices=("bf16", "fp32"), default="bf16",
                    help="bf16: base weights bf16 with autocast (training dtype); fp32: whole model fp32, no TF32")
    ap.add_argument("--ngn_ladder", type=int, nargs="*", default=[4, 8, 16])
    ap.add_argument("--ladder_m", type=int, default=24)
    ap.add_argument("--p0", choices=("implemented", "exact"), default="implemented")
    ap.add_argument("--L", type=int, nargs="+", default=[562, 4500])
    ap.add_argument("--B_decay", type=int, default=16)
    ap.add_argument("--data_offset", type=int, default=5_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.compare:
        return compare(a)
    if a.smoke:
        a.k, a.lanczos_m, a.power_iters, a.n_gn, a.n_gn_ho, a.n_eval = 8, 16, 8, 2, 1, 8
        a.ngn_ladder, a.ladder_m = [1], 8
        a.n_mb, a.n_trace, a.n_hutch, a.n_slq_noise, a.slq_m, a.fd_reps = 64, 16, 4, 1, 8, 1
    if a.n_mb % 32:
        raise ValueError("--n_mb must be a multiple of 32 (batch-128 draws of 4-sequence microbatches)")
    measure(a)


if __name__ == "__main__":
    sys.exit(main())

"""Batched runner for the CE LoRA toy (scripts/toy/lora_teacher_ce.py): many cells (opt, B, m, lr, seed, problem
knobs) train as independent LoRA pairs inside ONE process, with ONE real optimizer instance per (optimizer argv
without lr, LoRA module slot) instead of one process per cell, so a step is one batched kernel chain.

Per cell everything the single-cell path does is kept: the problem (ce.make_problem), the init (ce.Net(seed)), the
training generator (seed 1_000_000 + seed) and its draw order (ce.sample, then multinomial), the production argv
(lt.opt_argv), the HF linear-decay schedule (build_scheduler's own lambda, evaluated per cell), and the held-out
eval (ce.evaluate on the cell's own Net). The loss is the SUM of per-cell mean CEs, so each cell's gradient is its
own. What is shared is only the kernel launch: the student forward is a bmm over cells with the same examples per
step, and each optimizer instance stacks the cells' pairs along its batch axis.

Why one instance per module slot (m1 = d_in->d_h, m2 = d_h->V), not per cell: the three optimizers apply their
update per matrix along a stacked batch axis (CurvatureWhitenLoRA groups pairs by (d_in, d_out), the vendored
Dimuon by factor shape), so an instance holding one slot of C cells has exactly ONE shape group per factor, ordered
by cell. The per-cell lr is then a length-C vector aligned with that axis (PerCellLR), applied at the single place
each class reads the lr:
  * Dimuon (third_party/dimuon.py:102): target = lr·√r·(r/32)^0.175, then -target·d/‖d‖. PerCellLR does the scalar
    arithmetic in double per cell and multiplies d by float32(-target_c) -- what the python-float path does.
  * CurvatureWhitenLoRA (optim.py:3361-3362): rho = lr / (c_A σ(B) + c_B σ(A)). For a python float this is
    Tensor.__rtruediv__ = reciprocal(x) · float32(lr); PerCellLR reproduces that operation order per cell.
PerCellLR raises on any other use (float(), bool(), comparisons), so a code path that reads the lr as one scalar
fails loudly instead of silently using one lr for all cells.

kl-lowrank-polar-lora seeds its Nystrom probe columns by PAIR INDEX (optim.py:4318 _probe_columns(i, ...),
4354 _gen_columns(i, ...)) and phases staggered refreshes by i (4594 _due). A single-cell run has m1 at i = 0 and
m2 at i = 1; inside an instance the cell's pair index is its batch position. The builder maps every pair index of
a slot instance back to the slot index (0 or 1), so each cell sees the probes its single-cell run sees.

beta1 is a per-instance scalar in CurvatureWhitenLoRA (self.beta1), so cells with different --beta1 go to
different instances (the instance key is the full argv without --lr). B and m enter only through the data.

Schedules (cell `schedule`, lr_schedule): linear (HF, decay to 0), constant, wsd (wsd_frac), cos (cosine decay
to 0), poly (lr (1 - t/T)^poly_p), drain (drain_t0, drain_div), ramp (ramp_w, ramp_r0: linear ramp_r0·lr -> lr over round(ramp_w·T) steps, then linear decay to 0;
ramp_w = 0 is linear bit for bit).

Cells with different T = N / B may share a batch: a cell past its T gets lr 0 (its params stop moving; its eval
was recorded at T), so the batch runs to the largest T. The grid driver batches by (opt, T) by default so no cell
idles. A cell whose minibatch loss turns non-finite is marked diverged (final None, curve ends with a NaN point at
the next eval step, as in the single-cell path), its parameters are reset to their init and its lr pinned to 0 so
the NaN never reaches an optimizer factorization shared by the batch.

Curve rows (t, KL, lr_t): KL = held-out KL(p*||p) after t optimizer steps; lr_t = the lr used by step t (for t = 0,
the lr the first step will use). Eval steps: t = 0 and round(T·f) for f in --rec_fracs (default i/40, i = 1..40).

    python scripts/toy/lora_teacher_ce_batched.py --out results/toy_batched/grid.jsonl --opts dimuon,polora,nys \
        --Bs 16,128 --ms 1 --seeds 0,1,2 --lrs "dimuon=0.003,0.01,0.03,0.1,0.3;polora=0.03,0.1,0.3,1,3;nys=0.03,0.1,0.3,1,3" \
        --N 64000 --base_scale 1 --delta_scale 0.3 --procs 6
"""
import argparse
import copy
import json
import math
import os
import time
from contextlib import contextmanager
from unittest import mock

import torch
import torch.nn as nn

from lora_playground.optim import LowRankCurvatureWhitenLoRA
from lora_playground.step_compile import enable_step_compile, supports_step_compile
from lora_playground.train import build_optimizer_from_args, build_scheduler, make_parser

import lora_teacher as lt
import lora_teacher_ce as ce

PROBLEM_KNOBS = ("d_in", "d_h", "V", "kstar", "a", "beta", "zipf", "tau_max", "base_scale", "delta_scale",
                 "n_eval", "problem_seed", "teacher_input_align", "n_layers", "teacher_flat_frac", "teacher_out_exp")
KNOB_DEFAULTS = {"teacher_input_align": 0.0, "n_layers": 2, "teacher_flat_frac": None,
                 "teacher_out_exp": 0.0}          # knobs added after older namespaces/records were written
OPT_KNOBS = ("r", "k", "oversample", "refresh_frac", "T_ref", "N")
# Compiled optimizer step (lora_playground.step_compile, CUDA only). A cell's `step_compile` (--step_compile /
# --no-step_compile; None when unset) picks it: None -> the opts in STEP_COMPILE_DEFAULT_OPTS, True -> every opt in
# STEP_COMPILE_OPTS, False -> none. Every other opt and variant stays eager until its compiled final KL is checked
# against eager (results/step_compile/equivalence.json: polora and nys within 0.17 seed sd on all 30 m32 cells each;
# dimuon above its tuned lr moves by up to ~1-2 seed sd, as much as two compiled builds differ from each other, so
# it is opt-in). The record's `step_compiled` is the compile mode that ran (False = eager).
STEP_COMPILE_DEFAULT = None
STEP_COMPILE_OPTS = ("dimuon", "polora", "nys")
STEP_COMPILE_DEFAULT_OPTS = ("polora", "nys")
STEP_COMPILE_MODE = "reduce-overhead"
RECORD_KNOBS = ("N", "m", "d_in", "d_h", "V", "r", "kstar", "a", "beta", "zipf", "tau_max", "base_scale",
                "delta_scale", "k", "oversample", "refresh_frac", "T_ref", "problem_seed", "n_eval", "teacher_input_align",
                "n_layers", "teacher_flat_frac", "teacher_out_exp")


def n_layers(c):
    return int(getattr(c, "n_layers", 2))


class PerCellLR:
    """A vector of per-cell learning rates standing in for the python-float group lr.

    Supports exactly the operations the batched optimizers apply to the lr (see module docstring); `values` are
    python doubles in batch-axis order. Scalar arithmetic stays in double per cell; an op with a tensor X of
    leading size C rounds each value to float32 and broadcasts along X's leading axis."""

    def __init__(self, values, device):
        self.values = [float(v) for v in values]
        self.device = device

    def _vec(self, X):
        if X.shape[0] != len(self.values):
            raise RuntimeError(f"PerCellLR has {len(self.values)} cells but the batch axis is {X.shape[0]}")
        v = torch.tensor(self.values, dtype=X.dtype, device=X.device)
        return v.view(-1, *([1] * (X.dim() - 1)))

    def __mul__(self, o):
        if isinstance(o, torch.Tensor):
            return self._vec(o) * o                       # = float32(lr_c) * X, as python-float * tensor
        if isinstance(o, (int, float)):
            return PerCellLR([v * o for v in self.values], self.device)
        return NotImplemented

    def __rmul__(self, o):
        if isinstance(o, (int, float)):
            return PerCellLR([o * v for v in self.values], self.device)
        return NotImplemented

    def __neg__(self):
        return PerCellLR([-v for v in self.values], self.device)

    def __truediv__(self, o):
        if isinstance(o, torch.Tensor):                   # python float / X == X.reciprocal() * float32(lr)
            return o.reciprocal() * self._vec(o)
        if isinstance(o, (int, float)):
            return PerCellLR([v / o for v in self.values], self.device)
        return NotImplemented

    def as_tensor(self, device):
        """float32(lr_c) per cell: the lr of a compiled step (lora_playground.step_compile)."""
        return torch.tensor(self.values, dtype=torch.float32, device=device)

    def _refuse(self, *a, **k):
        raise TypeError("PerCellLR used as a single scalar: this optimizer code path is not per-cell safe")

    __float__ = __bool__ = __lt__ = __le__ = __gt__ = __ge__ = __rtruediv__ = __add__ = __radd__ = __sub__ = \
        __rsub__ = __pow__ = __index__ = __int__ = _refuse

    def __repr__(self):
        return f"PerCellLR({self.values})"


def cell_namespace(base, **over):
    """A per-cell argparse namespace: the shared knobs of `base` with the cell's own values."""
    c = copy.copy(base)
    for k, v in over.items():
        setattr(c, k, v)
    if getattr(c, "beta1", None) is None:
        c.beta1 = None
    return c


def t_ref(c):
    return c.T_ref if c.T_ref > 0 else c.N // 16


def cell_argv(c, lr, T):
    """The single-cell production argv (lora_teacher_ce.run_cell / abmap_cell.run)."""
    refresh = max(5, round(c.refresh_frac * t_ref(c)))
    base = VARIANTS[c.opt][0] if c.opt in VARIANTS else c.opt
    argv = lt.opt_argv(base, c.k, c.oversample, refresh) + VARIANT_ARGV.get(c.opt, []) + [
        "--lr", repr(lr), "--max_steps", str(T), "--warmup_steps", "0",
        "--lr_scheduler_type", "linear" if c.schedule == "linear" else "constant",
        "--lora_r", str(c.r), "--lora_alpha", str(c.r), "--no-log_basic_diagnostics"]
    if c.beta1 is not None:
        argv += ["--beta1", repr(c.beta1)]
    return argv


def instance_key(c):
    """Cells share an optimizer instance iff their argv agrees except --lr / --max_steps (which the builder does not
    read: train.py:1975-2100) and the scheduler type (applied here per cell)."""
    argv = cell_argv(c, 0.0, 1)
    drop = {"--lr", "--max_steps", "--lr_scheduler_type"}
    kept, skip = [], False
    for tok in argv:
        if skip:
            skip = False
            continue
        if tok in drop:
            skip = True
            continue
        kept.append(tok)
    key = (c.opt,) + tuple(kept)
    if c.opt in SCALAR_LR:                            # one instance per (base lr, T): a python-float lr per step
        key += ("scalar_lr", repr(c.lr), c.N // c.B)
    return key


def lr_schedule(c, T):
    """The lr each step uses: base_lr · λ(t) from build_scheduler's own LambdaLR (what the single-cell path's
    scheduler sets as the group lr before step t)."""
    if c.schedule == "drain":                         # constant lr to step drain_t0 (the checkpoint), then lr / drain_div
        return [c.lr if t < c.drain_t0 else c.lr / c.drain_div for t in range(T)]
    if c.schedule == "wsd":                           # constant, then linear to 0 over the last wsd_frac of T
        n_dec = max(1, int(round(getattr(c, "wsd_frac", 0.1) * T)))
        return [c.lr * min(1.0, (T - t) / n_dec) for t in range(T)]
    if c.schedule == "cos":                           # cosine decay to 0: lr (1 + cos(pi t / T)) / 2
        return [c.lr * (1.0 + math.cos(math.pi * t / T)) / 2.0 for t in range(T)]
    if c.schedule == "poly":                          # polynomial decay to 0: lr (1 - t / T)^poly_p (2 = no-hold quad)
        return [c.lr * (float(T - t) / float(T)) ** c.poly_p for t in range(T)]
    if c.schedule == "ramp":                          # lr = peak eta_p; linear eta_0 -> eta_p over n_w = round(ramp_w T)
        n_w = int(round(c.ramp_w * T))                # steps, then linear eta_p -> 0 at T. The decay leg is HF's
        r0 = c.ramp_r0                                # linear lambda with warmup n_w (identical float ops), so
        base = float(c.lr)                            # ramp_w = 0 equals "linear" bit for bit (r0 then unused)
        return [base * (r0 + (1.0 - r0) * t / n_w) if t < n_w
                else base * max(0.0, float(T - t) / float(max(1, T - n_w))) for t in range(T)]
    args = make_parser().parse_args(cell_argv(c, c.lr, T))
    dummy = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=c.lr)
    s = build_scheduler(args, dummy)
    (lam,), (base,) = s.lr_lambdas, s.base_lrs
    return [base * lam(t) for t in range(T)]


@contextmanager
def _slot_seeded_lowrank(slot):
    """Construct kl-lowrank-polar-lora with every pair's probe seeds taken from pair index `slot`."""
    orig = LowRankCurvatureWhitenLoRA._probe_columns
    with mock.patch.object(LowRankCurvatureWhitenLoRA, "_probe_columns",
                           staticmethod(lambda i, side, step, d, p: orig(slot, side, step, d, p))):
        yield


def build_instance(cells, slot_idx):
    """One real optimizer over module slot `slot_idx` (0 = m1, ..., L-1 = mL) of `cells` (same instance key)."""
    slot = f"m{slot_idx + 1}"
    holder = nn.Module()
    holder.mods = nn.ModuleList([getattr(c.net, slot) for c in cells])
    c0 = cells[0]
    argv = cell_argv(c0, c0.lr, c0.T)
    args = make_parser().parse_args(argv)
    lowrank = args.optimizer == "kl-lowrank-polar-lora"
    if lowrank:
        with _slot_seeded_lowrank(slot_idx):
            optim, _ = build_optimizer_from_args(args, holder, args.optimizer, None, None)
        assert isinstance(optim, LowRankCurvatureWhitenLoRA)
        orig_probe = LowRankCurvatureWhitenLoRA._probe_columns
        orig_gen = LowRankCurvatureWhitenLoRA._gen_columns
        orig_due = LowRankCurvatureWhitenLoRA._due
        optim._probe_columns = lambda i, side, step, d, p: orig_probe(slot_idx, side, step, d, p)
        optim._gen_columns = lambda i, side, gstep, d, p, dev: orig_gen(optim, slot_idx, side, gstep, d, p, dev)
        optim._due = lambda i, step: orig_due(optim, slot_idx, step)
    else:
        optim, _ = build_optimizer_from_args(args, holder, args.optimizer, None, None)
    if c0.beta1 is not None:                          # the later --beta1 wins over opt_argv's; assert it did
        got = optim.beta1 if hasattr(optim, "beta1") else optim.param_groups[0]["beta1"]
        assert got == c0.beta1, (got, c0.beta1)
    if c0.opt in VARIANTS:
        optim = VARIANTS[c0.opt][1](optim, c0)
    optim.toy_slot = slot_idx                         # KFR_VARIANTS: which module's (inputs, dL/dy) the step reads
    optim.toy_cells = cells                           # ORACLE_VARIANTS: the cells (problem, nets) in batch order
    assert bool(getattr(optim, "center_stats", False)) == ("--cw_center_stats" in argv)
    A = [getattr(c.net, slot).lora_A["default"].weight for c in cells]
    Bw = [getattr(c.net, slot).lora_B["default"].weight for c in cells]
    assert A[0].shape != Bw[0].shape, "A and B share a shape: Dimuon would batch them on one axis"
    if hasattr(optim, "pairs"):                       # CurvatureWhitenLoRA family: pairs in cell order, one group
        assert len(optim.pairs) == len(cells)
        assert all(p[0] is a and p[1] is b for p, a, b in zip(optim.pairs, A, Bw))
        assert len({(p[0].shape, p[1].shape) for p in optim.pairs}) == 1
    else:                                             # Dimuon: one group, params [A_0, B_0, A_1, B_1, ...]
        assert len(optim.param_groups) == 1
        ps = optim.param_groups[0]["params"]
        assert len(ps) == 2 * len(cells) and all(ps[2 * j] is A[j] and ps[2 * j + 1] is Bw[j]
                                                   for j in range(len(cells)))
        assert getattr(optim, "grad_clip_norm", 0.0) == 0.0, "global grad clipping would couple cells"
    return optim


# Optimizer variants: name -> (production base name for lt.opt_argv, wrap(optim_built_from_base, cell) -> optim).
# The wrapper must keep the per-cell-safe contract: one shape group per factor in cell order, the lr read only as in
# the base class (PerCellLR raises otherwise). DiMuon conditioner-power copies come from scripts/toy/ce_momentum.py.
VARIANTS = {}
SCALAR_LR = set()          # variants whose class reads the lr as float(lr) (optim.py:3361 / 3444): no PerCellLR
VARIANT_ARGV = {}          # name -> extra production flags appended after lt.opt_argv(base) (before --lr / --beta1)


def register_variant(name, base, wrap, extra_argv=(), scalar_lr=False):
    VARIANTS[name] = (base, wrap)
    if extra_argv:
        VARIANT_ARGV[name] = list(extra_argv)
    if scalar_lr:
        SCALAR_LR.add(name)


def _dimuon_pow(power, cond_ema=None):
    def wrap(ref, c):
        import ce_momentum as cm                      # lazy: only cells that use the variant need it
        assert type(ref).__name__ == "Dimuon"
        return cm.DimuonPow([p for g in ref.param_groups for p in g["params"]], power=power, cond_ema=cond_ema,
                            lr=ref.param_groups[0]["lr"], beta1=ref.param_groups[0]["beta1"],
                            grad_clip_norm=ref.grad_clip_norm, precision=ref.precision, damping=ref.damping,
                            state_dtype=ref.state_dtype, momentum_dtype=ref.momentum_dtype)
    return wrap


register_variant("dimuon_p2", "dimuon", _dimuon_pow(0.5))
register_variant("dimuon_ema", "dimuon", _dimuon_pow(0.25, 0.99))
register_variant("dimuon_ema_p2", "dimuon", _dimuon_pow(0.5, 0.99))


def _assert_no_nesterov(optim, c):
    """polora_nonest: kl-diag-polar-lora built with --no-cw_nesterov (ce_momentum.build's '_nonest' arm)."""
    assert type(optim).__name__ == "CurvatureWhitenLoRA" and optim.cw_nesterov is False, type(optim)
    return optim


register_variant("polora_nonest", "polora", _assert_no_nesterov, ["--no-cw_nesterov"])


def _assert_attrs(**want):
    """Wrapper asserting the built kl-diag-polar-lora carries the variant's resolved attributes."""
    def wrap(optim, c):
        assert type(optim).__name__ == "CurvatureWhitenLoRA", type(optim)
        got = {k: getattr(optim, k) for k in want}
        assert got == want, (got, want)
        return optim
    return wrap


def _assert_attrs_lowrank(**want):
    """Wrapper asserting the built kl-lowrank-polar-lora (LowRankCurvatureWhitenLoRA, whose step() is
    CurvatureWhitenLoRA.step: the rho rule at optim.py:3361 reads self.cw_no_radius) carries the attributes."""
    def wrap(optim, c):
        assert type(optim).__name__ == "LowRankCurvatureWhitenLoRA", type(optim)
        got = {k: getattr(optim, k) for k in want}
        assert got == want, (got, want)
        return optim
    return wrap


# PoLoRA ablations (sweep A2). --precond one-sided: C_B = C_A = I in the p,q fit and the direction (train.py --precond);
# --cw_unpinned: no operator-norm magnitude rule, dX = -eta W raw (reads float(lr): scalar-lr instances);
# --cw_no_radius: rho = lr flat, sigma_max(W) pin kept (reads float(lr): scalar-lr instances).
register_variant("polora_onesided", "polora", _assert_attrs(precond="one-sided", cw_nesterov=True),
                 ["--precond", "one-sided"])
register_variant("polora_onesided_nonest", "polora", _assert_attrs(precond="one-sided", cw_nesterov=False),
                 ["--precond", "one-sided", "--no-cw_nesterov"])
register_variant("polora_unpinned", "polora", _assert_attrs(cw_unpinned=True, cw_no_radius=False, precond="product"),
                 ["--cw_unpinned"], scalar_lr=True)
register_variant("nys_noradius", "nys", _assert_attrs_lowrank(cw_no_radius=True, cw_unpinned=False),
                 ["--cw_no_radius"], scalar_lr=True)
# --cw_fro_magnitude: dX = -c_X eta W_X / ||W_X||_F per factor (DiMuon's Frobenius rule: no radius, no sigma_max(W) pin;
# optim.py:1960, applied at 3533 via rho = full_like(sB, float(lr)) -> scalar-lr instances)
register_variant("polora_fro", "polora", _assert_attrs(cw_fro_magnitude=True, cw_no_radius=False, cw_unpinned=False,
                                                       precond="product"), ["--cw_fro_magnitude"], scalar_lr=True)
register_variant("nys_fro", "nys", _assert_attrs_lowrank(cw_fro_magnitude=True, cw_no_radius=False, cw_unpinned=False),
                 ["--cw_fro_magnitude"], scalar_lr=True)
# Rank-side preconditioner ablation (sweep H2): --precond factorwise = the full r x r fitted EMAs P_A, Q_B in the two
# rank-side slots (train.py --precond), alone and with the merged Frobenius magnitude rule.
register_variant("polora_fw", "polora", _assert_attrs(precond="factorwise", cw_merged_fro=False),
                 ["--precond", "factorwise"])
register_variant("polora_fw_mfro", "polora", _assert_attrs(precond="factorwise", cw_merged_fro=True),
                 ["--precond", "factorwise", "--cw_merged_fro"])

# Merged Frobenius rule (optim.merged_fro_step): unit-Frobenius factor directions, one per-pair s with
# ||(alpha/r)(B dA + dB A)||_F = lr. PoLoRA / Nystrom through --cw_merged_fro (s = lr / tensor: PerCellLR-safe);
# DiMuon through _dimuon_mfro below (directions left . polar . right of the vendored step).
register_variant("polora_mfro", "polora", _assert_attrs(cw_merged_fro=True, cw_fro_magnitude=False, precond="product"),
                 ["--cw_merged_fro"])
register_variant("polora_onesided_mfro", "polora", _assert_attrs(precond="one-sided", cw_merged_fro=True,
                                                               cw_merged_keep_split=False, cw_fro_magnitude=False),
                 ["--precond", "one-sided", "--cw_merged_fro"])
register_variant("nys_mfro", "nys", _assert_attrs_lowrank(cw_merged_fro=True, cw_fro_magnitude=False,
                                                         cw_merged_keep_split=False), ["--cw_merged_fro"])
# Merged rule on the STANDARD rule's dA, dB (--cw_merged_keep_split): spectral normalization and the c_A, c_B split kept,
# one per-pair s with ||(alpha/r)(B dA + dB A)||_F = lr. Separates nys_mfro's time profile from its A/B split.
# One-sided Nystrom under the merged rule (precond one-sided: C_B = C_A = I_r in the fit and the direction, the d-side
# diag + rank-k metric kept; optim.py LowRankCurvatureWhitenLoRA accepts precond in {product, one-sided}).
register_variant("nys_onesided_mfro", "nys", _assert_attrs_lowrank(precond="one-sided", cw_merged_fro=True,
                                                                   cw_fro_magnitude=False, cw_merged_keep_split=False),
                 ["--precond", "one-sided", "--cw_merged_fro"])
register_variant("nys_mspec", "nys", _assert_attrs_lowrank(cw_merged_fro=True, cw_merged_keep_split=True,
                                                          cw_fro_magnitude=False), ["--cw_merged_fro", "--cw_merged_keep_split"])


# Toy-local r-side DIRECTION whiteners for nys_mfro (mechanism test M: does full C^-1/2 spend step energy on the
# low-eigenvalue r directions?). The estimator keeps the product C^-1 (p_e = 1/2), only the direction's r x r map
# changes. Built through optim's decoupled r-side branch (optim.py, after the whitener chain: `_rside_decoupled` and
# p_d not in {0, 1/2} -> whA = _rr_frac_power(C_B, p_d) @ x, whB = x @ _rr_frac_power(C_A, p_d)); this subclass
# overrides _rr_p / _rr_frac_power on the instance only. C is the slot optim already normalized (PA / QB).
#   topk k:  U diag((max(λ, λ_(k)) + δ0 λ_max)^-1/2) Uᵀ  (whiten the top-k eigendirections, a constant = identity on
#            the rest, continuous at λ_(k)); k >= r -> the production gram_ns_inv_sqrt call (bit-identical to nys_mfro);
#            k = 0 -> exact I (identity direction, product estimator).
#   damp δ:  U diag((λ + (δ0 + δ) λ_max)^-1/2) Uᵀ; δ = 0 -> production call; δ = inf -> exact I.
# δ0 = optim.delta (the production relative damping, --precond_delta). Scalars on the map cancel (msign is scale-free
# and the merged rule normalizes each factor direction), so I and c·I are the same direction.
RS_PD = 0.75                                          # sentinel p_d: not 0 / 1/2, > 1/2 so no ramp marker cadence


def _rside_op_class(base_cls):
    class RSideOp(base_cls):
        def _rr_p(self):                              # end points take optim's own exponents (exact paths)
            mode, val = self._rs_mode, self._rs_val
            if (mode == "topk" and val == 0) or (mode == "damp" and math.isinf(val)):
                return (0.0, 0.5)
            if (mode == "damp" and val == 0.0) or (mode == "topk" and val >= self._rs_r):
                return (0.5, 0.5)
            return (RS_PD, 0.5)

        def _rr_frac_power(self, C, p):
            import lora_playground.optim as lo
            mode, val = self._rs_mode, self._rs_val
            r = C.shape[-1]
            full = (mode == "topk" and val >= r) or (mode == "damp" and val == 0.0)
            ident = (mode == "topk" and val == 0) or (mode == "damp" and math.isinf(val))
            if full:
                return lo.gram_ns_inv_sqrt(self._sym(C), nsteps=self.higham_iters, eps=self.delta, eps_relative=True)
            if ident:
                return torch.eye(r, dtype=C.dtype, device=C.device).expand_as(C).clone()
            lam, U = torch.linalg.eigh(self._sym(C).double())          # ascending
            lam = lam.clamp_min(0.0)
            lmax = lam[..., -1:].clamp_min(1e-30)     # C = 0 (B = 0 at init): any scalar map is the same direction
            if mode == "topk":
                f = (torch.maximum(lam, lam[..., r - int(val)].unsqueeze(-1)) + self.delta * lmax).rsqrt()
            else:
                f = (lam + (self.delta + val) * lmax).rsqrt()
            return ((U * f.unsqueeze(-2)) @ U.transpose(-2, -1)).to(C.dtype)
    RSideOp.__name__ = base_cls.__name__              # keeps type-name asserts (balance probe, _assert_attrs) valid
    return RSideOp


def _nys_rside_op(mode, val):
    def wrap(ref, c):
        ref = _assert_attrs_lowrank(cw_merged_fro=True, cw_fro_magnitude=False, cw_merged_keep_split=False)(ref, c)
        assert ref.precond == "product" and ref.cw_rside_switch_step is None and not ref._rside_decoupled
        assert ref.lowrank_innovation == "off" and ref.precond_method == "gram_ns" and not ref.cw_unpinned
        ref.__class__ = _rside_op_class(type(ref))
        ref._rs_mode, ref._rs_val = mode, val
        ref._rs_r = int(c.r)
        ref._rside_decoupled = True
        ref._rr_prev_p = None
        ref._rr_t = 0
        return ref
    return wrap


RS_TOPK = (0, 1, 2, 4, 8, 16, 32)
RS_DAMP = (0.0, 0.1, 1.0, math.inf)
for _k in RS_TOPK:
    register_variant(f"nys_mfro_top{_k}", "nys", _nys_rside_op("topk", _k), ["--cw_merged_fro"])
for _d in RS_DAMP:
    register_variant(f"nys_mfro_damp{_d:g}", "nys", _nys_rside_op("damp", _d), ["--cw_merged_fro"])
# production identity direction with the product estimator (train.py --cw_rside_direction identity): the reference
# nys_mfro_top0 / nys_mfro_dampinf must reproduce (tests/test_toy_ce_rside_ops.py)
register_variant("nys_mfro_iddir", "nys", _assert_attrs_lowrank(cw_merged_fro=True, cw_rside_direction="identity"),
                 ["--cw_merged_fro", "--cw_rside_direction", "identity"])


KFR_EMA = 0.95             # EMA decay over steps of the KFAC rank-side factors C_A, C_B (dimuon_kfr*_mfro_*)
KFR_DAMP = 1e-3            # trace-relative damping: (C + KFR_DAMP * tr(C)/r * I)^-p
# name -> (power p, Fisher): "emp" = delta from the minibatch's data labels, "true" = labels sampled from the model
KFR_VARIANTS = {"dimuon_kfr_mfro_p2": (0.5, "emp"), "dimuon_kfr_mfro_p4": (0.25, "emp"),
                "dimuon_kfrt_mfro_p2": (0.5, "true"), "dimuon_kfrt_mfro_p4": (0.25, "true")}


def _dimuon_mfro(ref, c, kfr_power=None, dir_hook=None, power=0.25):
    """DiMuon (conditioner power 1/4, conditioners from the old momentum: the vendored step's direction) with the
    merged Frobenius magnitude rule in place of its per-factor rank-scaled target. Built from the vendored Dimuon
    instance's hyperparameters; params [A_0, B_0, A_1, B_1, ...] (build_instance asserts that order).

    kfr_power p (KFR_VARIANTS): before the merged rule the DiMuon directions are conditioned on the rank side,
    D_A <- C_A^-p D_A, D_B <- D_B C_B^-p, with C_A = E[hdot hdotᵀ], C_B = E[h hᵀ] (lora_playground.kfac_rside; mean
    over the step's B*m labelled examples, EMA KFR_EMA over steps, damping KFR_DAMP tr/r). The runner sets
    `kfr_batch` = (layer inputs (cells, n, d_in), per-example dL/dy (cells, n, d_out)) before every step."""
    import ce_momentum as cm
    from lora_playground.kfac_rside import damped_inv_power, rside_factors
    from lora_playground.optim import merged_fro_step
    from lora_playground.third_party import dimuon as dm
    assert type(ref).__name__ == "Dimuon" and ref.grad_clip_norm == 0

    class DimuonMfro(cm.DimuonPow):
        @torch.no_grad()
        def step(self, closure=None):
            assert closure is None
            group = self.param_groups[0]
            lr, beta1 = group["lr"], group["beta1"]
            ps = group["params"]
            dirs, shapes = {}, {}
            for p in ps:
                shapes.setdefault(tuple(p.shape), []).append(p)
            for plist in shapes.values():
                states = [self.state[p] for p in plist]
                gs = torch.stack([p.grad.to(self.state_dtype) for p in plist])
                olds = torch.stack([torch.zeros_like(gs[i]) if "momentum" not in st
                                    else st["momentum"].to(self.state_dtype) for i, st in enumerate(states)])
                left, right = self._cond(olds, -1), self._cond(olds, -2)
                m_new = beta1 * olds + (1.0 - beta1) * gs
                stored = m_new.to(self.momentum_dtype)
                for i, st in enumerate(states):
                    st["momentum"] = stored[i].clone()
                inner = left[..., :, None] * m_new * right[..., None, :]
                d = left[..., :, None] * dm._polar_express(inner, self.precision) * right[..., None, :]
                for i, p in enumerate(plist):
                    dirs[p] = d[i]
            As, Bs = ps[0::2], ps[1::2]
            A_, B_ = torch.stack([p.detach() for p in As]), torch.stack([p.detach() for p in Bs])
            WA, WB = torch.stack([dirs[p] for p in As]), torch.stack([dirs[p] for p in Bs])
            if self.kfr_power is not None:
                X, D = self.kfr_batch
                self.kfr_batch = None                 # consumed: a stale batch must never condition a later step
                CA, CB = rside_factors(A_, B_, X, D, self.mfro_scale)
                if self.kfr_CA is None:
                    self.kfr_CA, self.kfr_CB = CA, CB
                else:
                    self.kfr_CA = KFR_EMA * self.kfr_CA + (1 - KFR_EMA) * CA
                    self.kfr_CB = KFR_EMA * self.kfr_CB + (1 - KFR_EMA) * CB
                WA = damped_inv_power(self.kfr_CA, self.kfr_power, KFR_DAMP) @ WA.float()
                WB = WB.float() @ damped_inv_power(self.kfr_CB, self.kfr_power, KFR_DAMP)
            fnorm = "fro"
            if self.dir_hook is not None:             # oracle variants (ce_rside_oracle.OracleHook): reshaped
                WA, WB, fnorm = self.dir_hook(self, A_, B_, WA, WB, lr)   # directions, merged rule sets the size
            dA, dB, _, hit = merged_fro_step(A_, B_, WA, WB, lr, self.mfro_scale, factor_norm=fnorm)
            for i, (a, b) in enumerate(zip(As, Bs)):
                a.add_(dA[i].to(a.dtype))
                b.add_(dB[i].to(b.dtype))
            if self.merged_fro_floor_hits is None:
                self.merged_fro_floor_hits = torch.zeros(len(As), device=hit.device)
                self.merged_fro_steps = torch.zeros(len(As), device=hit.device)
            self.merged_fro_floor_hits += hit.float()
            self.merged_fro_steps += 1
            return None

    opt = DimuonMfro([p for g in ref.param_groups for p in g["params"]], power=power, cond_ema=None,
                     lr=ref.param_groups[0]["lr"], beta1=ref.param_groups[0]["beta1"], grad_clip_norm=ref.grad_clip_norm,
                     precision=ref.precision, damping=ref.damping, state_dtype=ref.state_dtype,
                     momentum_dtype=ref.momentum_dtype)
    opt.mfro_scale = float(c.net.m1.scale)            # the forward's merged-weight scale alpha / r
    opt.merged_fro_floor_hits = opt.merged_fro_steps = None
    opt.kfr_power, opt.kfr_batch, opt.kfr_CA, opt.kfr_CB = kfr_power, None, None, None
    opt.dir_hook = dir_hook
    return opt


register_variant("dimuon_mfro", "dimuon", _dimuon_mfro)
# Plain Muon on the factors (balance-probe reference): DiMuon with conditioner power 0 (L = R = I), so the direction is
# the fp16 Polar Express polar of the momentum. muon_f keeps DiMuon's per-factor rule ||dX||_F = lr sqrt(r) (r/32)^0.175,
# which for a full-rank polar (||Phi||_F = sqrt(r)) is Muon's sigma_max(dX) = lr' with lr' = lr (r/32)^0.175;
# muon_mfro applies the merged Frobenius rule to the same directions.
register_variant("muon_f", "dimuon", _dimuon_pow(0.0))
register_variant("muon_mfro", "dimuon", lambda ref, c: _dimuon_mfro(ref, c, power=0.0))
for _name, (_p, _) in KFR_VARIANTS.items():
    register_variant(_name, "dimuon", lambda ref, c, _p=_p: _dimuon_mfro(ref, c, kfr_power=_p))
# Oracle reshaping of the DiMuon directions before the merged rule (scripts/toy/ce_rside_oracle.py): r side
# dA = -X Dh, dB = -Eh Y (X, Y general r x r), d side diagonal, scalar; X, Y chosen per step from the population
# gradient / Gauss-Newton (newton: unconstrained then rescaled; tr: best at the applied size). Needs optim.toy_cells.
ORACLE_VARIANTS = {"dimuon_rsideoracle_mfro": ("rside", "newton"), "dimuon_rsideoracletr_mfro": ("rside", "tr"),
                   "dimuon_dsideoracle_mfro": ("dside", "newton"), "dimuon_dsideoracletr_mfro": ("dside", "tr"),
                   "dimuon_scalaroracle_mfro": ("scalar", "newton")}


def _dimuon_oracle(kind, mode):
    def wrap(ref, c):
        import ce_rside_oracle as ro                  # lazy: only cells that use the variant need it
        return _dimuon_mfro(ref, c, dir_hook=ro.OracleHook(kind, mode))
    return wrap


for _name, (_k, _m) in ORACLE_VARIANTS.items():
    register_variant(_name, "dimuon", _dimuon_oracle(_k, _m))
# Forced gauge rebalancing on the standard rule (--cw_rebalance_every K): every K steps, after the update, each pair is
# re-factored so B'A' = BA and B'^T B' = A'A'^T (utils.balance_lora_pair), momenta transported (optim.py
# CurvatureWhitenLoRA._rebalance_pairs). Tests whether factor balance alone carries polora_mfro's B128 gain.
# The rebalance re-factors A, B in place after the update, so the realized change A_{t+1} - A_t would include the gauge
# transform; the wrapper stashes the pre-rebalance factors on each parameter (W._pre_rebal, cleared at every step
# start) and h1_record measures dA, dB against them.
def _rebal(K):
    check = _assert_attrs(cw_rebalance_every=K, cw_merged_fro=False, cw_fro_magnitude=False, precond="product")

    def wrap(optim, c):
        optim = check(optim, c)
        orig_step, orig_reb = optim.step, optim._rebalance_pairs

        def rebalance():
            for A, B in optim.pairs:
                A._pre_rebal, B._pre_rebal = A.detach().clone(), B.detach().clone()
            orig_reb()

        def step(closure=None):
            for A, B in optim.pairs:
                for W in (A, B):
                    if hasattr(W, "_pre_rebal"):
                        del W._pre_rebal
            return orig_step(closure)
        optim._rebalance_pairs, optim.step = rebalance, step
        return optim
    return wrap


for _K in (1, 10, 100):
    register_variant(f"polora_rebal{_K}", "polora", _rebal(_K), ["--cw_rebalance_every", str(_K)])
register_variant("polora_noradius", "polora", _assert_attrs(cw_no_radius=True, cw_unpinned=False, precond="product"),
                 ["--cw_no_radius"], scalar_lr=True)


@torch.no_grad()
def kfr_acts(X, h, logits, M2, Y, cells):
    """Per-example (layer input, dL/dy) of both LoRA modules of the KFR_VARIANTS cells, for one minibatch: X (c, n, d_in)
    inputs, h = X M1ᵀ (c, n, d_h) hidden, logits z = h M2ᵀ + b (c, n, V), M2 (c, V, d_h) merged second-layer weight,
    Y (c, n) data labels. With E = softmax(z) - onehot(label), the gradient of the per-example CE (not divided by n):
    module m2 (input h, output z) has dL/dz = E; module m1 (input x, output h) has dL/dh = E M2. label = Y (empirical
    Fisher) or a draw from softmax(z) on the cell's own generator c.g_kfr (true Fisher; the training draws are
    untouched). Returns [((x, dL/dh), (h, dL/dz)) per cell]."""
    P = torch.softmax(logits.float(), -1)
    lab = torch.stack([torch.multinomial(P[j], 1, generator=c.g_kfr).squeeze(1) if KFR_VARIANTS[c.opt][1] == "true"
                       else Y[j] for j, c in enumerate(cells)])
    E = P.scatter_add(-1, lab[..., None], -torch.ones_like(P[..., :1]))
    D1 = torch.bmm(E, M2.float())
    return [((X[j], D1[j]), (h[j], E[j])) for j in range(len(cells))]


def kfr_record(optim, j, step, frac, slot):
    """Condition numbers of the KFR cell j's EMA rank-side factors in one module slot after a step: kappa of C and of
    the damped C + KFR_DAMP tr(C)/r I that the inverse power uses, and tr C."""
    from lora_playground.kfac_rside import psd_condition
    out = dict(kind="kfr", step=step, frac=frac, slot=slot)
    for nm, C in (("CA", optim.kfr_CA[j]), ("CB", optim.kfr_CB[j])):
        C = C.double()
        r = C.shape[-1]
        tr = torch.trace(C)
        out[f"kappa_{nm}"] = float(psd_condition(C))
        out[f"kappa_{nm}_damped"] = float(psd_condition(C + KFR_DAMP * tr / r * torch.eye(r, dtype=C.dtype,
                                                                                         device=C.device)))
        out[f"tr_{nm}"] = float(tr)
    return out


def _is_dimuon_family(optim):
    """Vendored Dimuon or a ce_momentum.DimuonPow subclass (DimuonPow, DimuonMfro): state[p]["momentum"] per factor."""
    from lora_playground.third_party import dimuon as dm
    return isinstance(optim, dm.Dimuon)


def balance_pre(instances, due):
    """Before the step: per due cell, the factors of both slots, and for DiMuon-family instances the cell's old
    momenta; CurvatureWhitenLoRA-family instances with a due cell get an empty conditioner capture."""
    due_ids = {id(c) for c in due}
    for c in due:
        c._bal = {"AB": [(getattr(c.net, s_).lora_A["default"].weight.detach().clone(),
                          getattr(c.net, s_).lora_B["default"].weight.detach().clone()) for s_ in ("m1", "m2")]}
    for optim, cs in instances:
        if not any(id(c) in due_ids for c in cs):
            continue
        if _is_dimuon_family(optim):
            assert getattr(optim, "dir_hook", None) is None and getattr(optim, "kfr_power", None) is None, \
                "balance probe: oracle / KFR DiMuon variants reshape the direction after the conditioners"
            ps = optim.param_groups[0]["params"]
            for j, c in enumerate(cs):
                if id(c) in due_ids:
                    old = []
                    for p in (ps[2 * j], ps[2 * j + 1]):
                        st = optim.state[p]
                        old.append(st["momentum"].to(optim.state_dtype).clone() if "momentum" in st
                                   else torch.zeros_like(p, dtype=optim.state_dtype))
                    c._bal[optim.toy_slot] = ("dimuon", optim, tuple(old))
        elif hasattr(optim, "pairs"):
            assert not getattr(optim, "_step_compiled", None), "balance probe needs the eager CW step"
            optim._balance_capture = {}
            for j, c in enumerate(cs):
                if id(c) in due_ids:
                    c._bal[optim.toy_slot] = ("cw", optim, j)
        else:
            raise TypeError(f"balance probe: unsupported optimizer {type(optim).__name__}")


def balance_record(c, step, lr_t):
    """After the step: lora_playground.balance_probe.pair_probe per module slot from the realized (dA, dB) and the
    conditioners the step used (DiMuon: recomputed from the old momentum exactly as the step does; CW: captured)."""
    from lora_playground import balance_probe as bp
    out = dict(kind="balance", step=step, frac=step / c.T, lr_t=lr_t)
    for k, s_ in enumerate(("m1", "m2")):
        mod = getattr(c.net, s_)
        A0, B0 = c._bal["AB"][k]
        dA = mod.lora_A["default"].weight.detach() - A0
        dB = mod.lora_B["default"].weight.detach() - B0
        kind, optim, ref = c._bal[k]
        if kind == "dimuon":
            oldA, oldB = ref
            Aw, Bw = mod.lora_A["default"].weight, mod.lora_B["default"].weight
            b1 = optim.param_groups[0]["beta1"]
            mA = b1 * oldA + (1.0 - b1) * Aw.grad.to(optim.state_dtype)
            mB = b1 * oldB + (1.0 - b1) * Bw.grad.to(optim.state_dtype)
            cA, cB = bp.dimuon_conds(oldA, oldB, mA, mB, optim.damping, getattr(optim, "power", 0.25))
        else:
            cap = optim._balance_capture.get(ref)
            assert cap is not None and "L_A" in cap, f"no CW capture for pair {ref}: {cap}"
            cA, cB = bp.cw_conds(cap)
        out[s_] = bp.pair_probe(A0, B0, dA, dB, scale=mod.scale, lr=lr_t, cond_A=cA, cond_B=cB, per_direction=True)
    return out


RSNR_K = 32                                            # minibatch draws per rsnr probe


def rsnr_record(c, step, lr_t, instances, dev):
    """Mechanism probe M (cell attr rsnr_fracs), after the step at `step`: per module, in the eigenbasis of the r x r
    slots the optimizer formed THIS step (pair_state P_A = C_B = BᵀP̂B, A's left; Q_B = C_A = AQ̂Aᵀ, B's right):
      lam*   eigenvalues (descending) of C_B / C_A;
      snr*   per r-direction minibatch-gradient SNR ||μ_j||² / s_j², μ_j = E[u_jᵀ G_A] (A side; B side G_B v_j),
             s_j² = E||u_jᵀ G_A − μ_j||², from RSNR_K fresh minibatches of the training size n = B m at θ_step
             (labels sampled from the teacher, generator 8_000_000 + seed + 7919 step); ||μ_j||² unbiased
             (||ḡ_j||² − s_j²/K);
      e*     share of the realized step's energy along u_j: ||u_jᵀ dA||² / ||dA||² (B: ||dB v_j||² / ||dB||²).
    The identity-direction arm with the product estimator (nys_mfro_top0) forms the same slots, so the two arms are
    read in their own C bases with one code path. Slots pinned to I (one-sided) give a flat spectrum."""
    L = n_layers(c)
    assert L == 2, "rsnr probe written for two modules"
    slots = {}
    for optim, cs in instances:
        for j, x in enumerate(cs):
            if x is c:
                st = optim.pair_state[j]
                slots[optim.toy_slot] = (st["P_A"].detach().double(), st["Q_B"].detach().double())
    g = torch.Generator(device=dev).manual_seed(8_000_000 + c.seed + 7919 * step)
    grads = []
    for _ in range(RSNR_K):
        x, p = ce.sample(c.pb, c, c.n, g, dev)
        y = torch.multinomial(p, 1, generator=g).squeeze(1)
        with torch.enable_grad():
            loss = nn.functional.cross_entropy(c.net.logits(x, c.pb), y)
            grads.append([t.detach().double() for t in torch.autograd.grad(loss, c.params)])
    out = dict(kind="rsnr", step=step, frac=step / c.T, lr_t=lr_t, K=RSNR_K)

    def eig_desc(M):
        lam, U = torch.linalg.eigh(0.5 * (M + M.T))
        return lam.flip(-1), U.flip(-1)

    def snr(P):                                       # P: K x r x d (direction j's component per draw)
        m = P.mean(0)
        s2 = ((P - m) ** 2).sum(-1).sum(0) / (RSNR_K - 1)
        mu2 = (m * m).sum(-1) - s2 / RSNR_K
        return (mu2 / s2.clamp_min(1e-300)).tolist(), mu2.tolist(), s2.tolist()
    for k, nm in enumerate(("m1", "m2")):
        CB, CA = slots[k]
        lb, Ub = eig_desc(CB)
        la, Ua = eig_desc(CA)
        dA = (c.params[k].detach() - c._rs_pre[k]).double()
        dB = (c.params[L + k].detach() - c._rs_pre[L + k]).double()
        GA = torch.stack([gr[k] for gr in grads])                      # K x r x d_in
        GB = torch.stack([gr[L + k] for gr in grads])                  # K x d_out x r
        sA, muA, s2A = snr(torch.einsum("rj,krd->kjd", Ub, GA))
        sB, muB, s2B = snr(torch.einsum("kor,rj->kjo", GB, Ua))
        eA = (Ub.T @ dA).pow(2).sum(-1)
        eB = (dB @ Ua).pow(2).sum(0)
        out[nm] = dict(lamB=lb.tolist(), lamA=la.tolist(), snrA=sA, snrB=sB, mu2A=muA, s2A=s2A, mu2B=muB, s2B=s2B,
                       eA=(eA / eA.sum().clamp_min(1e-300)).tolist(), eB=(eB / eB.sum().clamp_min(1e-300)).tolist())
    return out


class CellFailure(RuntimeError):
    def __init__(self, cells, cause):
        super().__init__(f"cells {cells} non-finite at the failing step: {cause!r}")
        self.cells, self.cause = cells, cause


def _bnoise():
    import lora_teacher_ce_abmap_cell as abc         # per-example B_noise estimator, jackknife over groups
    return abc.bnoise


def _smax(M):
    from nlalib.power import sigma_max_power_iter_batched
    return float(sigma_max_power_iter_batched(M.float().unsqueeze(0), n_iters=30)[0][0])


def h1_record(c, step, lr_t):
    """H1 magnitude-rule probe from the realized step of one optimizer step (no optimizer state read): per LoRA module
    (m1, m2), with A, B the factors before the step and dA, dB the realized changes. Every magnitude rule scales the
    same whitened polar direction W_X by a scalar, so sigma_max(dX) / ||dX||_F = sigma_max(W_X) / ||W_X||_F and
    sr_X = (||dX||_F / sigma_max(dX))^2 is the direction's stable rank. rho_A = sigma_max(dA) / c_A is the radius the
    spectral rule used (c_A = c_B = 1 at the production (a, b) = (0, 0)); rho_hat = lr / (sigma_max(B) + sigma_max(A))
    is the radius formula on the pre-step factors (equal to rho_A for polora / nys, = lr for noradius by construction
    not by this formula). eff = ||scale (B dA + dB A)||_F / lr_t (first order, dB dA excluded); sr_U = ||U||_F^2 /
    sigma_max(U)^2, the stable rank of the merged first-order step U = scale (B dA + dB A)."""
    out = dict(kind="h1", step=step, frac=step / c.T, lr_t=lr_t)
    for s_, (A0, B0) in zip(("m1", "m2"), c._h1):
        mod = getattr(c.net, s_)
        WA, WB = mod.lora_A["default"].weight, mod.lora_B["default"].weight
        dA = getattr(WA, "_pre_rebal", WA.detach()) - A0          # polora_rebal{K}: the update before the re-factoring
        dB = getattr(WB, "_pre_rebal", WB.detach()) - B0
        sA, sB = _smax(A0), _smax(B0)
        sdA, sdB = _smax(dA), _smax(dB)
        fdA, fdB = float(dA.norm()), float(dB.norm())
        U = mod.scale * (B0 @ dA + dB @ A0)
        eff = float(U.norm()) / lr_t if lr_t > 0 else float("nan")
        fU, sU = float(U.norm()), _smax(U)
        out[s_] = dict(sig_A=sA, sig_B=sB, fro_A=float(A0.norm()), fro_B=float(B0.norm()), sig_dA=sdA, sig_dB=sdB,
                       fro_dA=fdA, fro_dB=fdB, ratio_A=sdA / max(fdA, 1e-30), ratio_B=sdB / max(fdB, 1e-30),
                       sr_A=(fdA / max(sdA, 1e-30)) ** 2, sr_B=(fdB / max(sdB, 1e-30)) ** 2,
                       rho_A=sdA, rho_hat=lr_t / max(sA + sB, 1e-30), eff=eff,
                       sr_U=(fU / max(sU, 1e-30)) ** 2)
    return out


def sharp_record(c, step, lr_t, theta0):
    """Sharpness along the applied step D = theta_{t+1} - theta_t (params in probe_record order), on the held-out
    population KL L(c) = KL(theta_t + c D): c_crit = smallest c with L(c) > L(0)
    (lora_playground.precond_sharpness.critical_multiplier, as the alignment scorecard's toy_probes), and a quadratic
    fit L(c) ~ L0 + g c + h c^2 / 2 by least squares at c in {0, 0.5, 1, 1.5, 2}: h = curvature along the step
    (preconditioned: D is the optimizer's step), c_opt = -g / h, edge = 2 / c_opt (= 1 at the quadratic stability edge
    for the applied step c = 1). Restores theta_{t+1}."""
    from lora_playground.precond_sharpness import critical_multiplier
    theta1 = [q.detach().clone() for q in c.params]
    D = [u - v for u, v in zip(theta1, theta0)]

    @torch.no_grad()
    def L(cc):
        for q, q0, d in zip(c.params, theta0, D):
            q.copy_(q0 + cc * d)
        return ce.evaluate(c.net, c.pb)[0]
    cc_, _, L0 = critical_multiplier(L)
    cs = [0.0, 0.5, 1.0, 1.5, 2.0]
    ys = [L(x) for x in cs]
    X = torch.tensor([[1.0, x, 0.5 * x * x] for x in cs], dtype=torch.float64)
    coef = torch.linalg.lstsq(X, torch.tensor(ys, dtype=torch.float64).unsqueeze(1)).solution.squeeze(1).tolist()
    _, g, h = coef
    with torch.no_grad():
        for q, q1 in zip(c.params, theta1):
            q.copy_(q1)
    c_opt = -g / h if h > 0 else float("inf")
    return dict(kind="sharp", step=step, frac=step / c.T, lr_t=lr_t, c_crit=cc_, L0=L0, g=g, h=h, c_opt=c_opt,
                edge=2.0 / c_opt if c_opt not in (0.0, float("inf")) else 0.0,
                dnorm2=float(sum((d.double() ** 2).sum() for d in D)))


@torch.no_grad()
def quad_eval(c):
    """Population excess loss of the quadratic (sweep K): 1/2 tr(E1 Sigma_x E1^T) + 1/2 tr(E2 Sigma_h E2^T),
    E_k = dW_k - Dq_k, Sigma_x = Vx diag(sq^2) Vx^T, Sigma_h = W1 Sigma_x W1^T (the frozen base layer's hidden)."""
    L = c.pb["Vx"] * c.pb["sq"][None, :]                       # Sigma_x = L L^T
    E1 = c.net.m1.dW() - c.pb["Dq1"]
    E2 = c.net.m2.dW() - c.pb["Dq2"]
    return float(0.5 * (E1 @ L).pow(2).sum() + 0.5 * (E2 @ (c.pb["W1"] @ L)).pow(2).sum())


GN_SPIKE_RATIO = 3.0       # gradient-norm spike: ||G_t||_F / ||G_{t-1}||_F above this (per pair)
LOSS_SPIKE_SD = 5.0        # loss spike: minibatch loss above its running mean by this many running sds
LOSS_RUN_WIN = 100         # running mean / sd window (steps) of the loss-spike rule; earlier steps are not flagged


def gn_record(c, gn, loss):
    """Gradient-norm probe (cell attr gn_diag) from per-step series: gn (T, 2) = ||dL/dW_k||_F of the minibatch loss
    w.r.t. the MERGED weight W_k + scale B_k A_k of module k in (m1, m2); loss (T,) = minibatch CE. Returns window
    means over the eval intervals (rec steps) and spike flags: gn step-to-step ratio > GN_SPIKE_RATIO, and loss above
    the mean of the previous LOSS_RUN_WIN steps by more than LOSS_SPIKE_SD of their sd."""
    import numpy as np
    gn, loss = np.asarray(gn, dtype=np.float64).reshape(-1, 2), np.asarray(loss, dtype=np.float64)
    T = len(loss)
    edges = [0] + sorted(t for t in c.rec if 0 < t <= T)
    win = [dict(step=b, frac=b / c.T, gn_m1=float(gn[a:b, 0].mean()), gn_m2=float(gn[a:b, 1].mean()),
                loss=float(loss[a:b].mean())) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    ratio = gn[1:] / np.maximum(gn[:-1], 1e-30)
    gsp = [(int(t) + 2, int(k)) for t, k in zip(*np.nonzero(ratio > GN_SPIKE_RATIO))]
    lsp = []
    if T > LOSS_RUN_WIN:
        cs, cs2 = np.concatenate([[0], np.cumsum(loss)]), np.concatenate([[0], np.cumsum(loss ** 2)])
        t = np.arange(LOSS_RUN_WIN, T)
        mu = (cs[t] - cs[t - LOSS_RUN_WIN]) / LOSS_RUN_WIN
        sd = np.sqrt(np.maximum((cs2[t] - cs2[t - LOSS_RUN_WIN]) / LOSS_RUN_WIN - mu ** 2, 0))
        z = (loss[t] - mu) / np.maximum(sd, 1e-30)
        lsp = [(int(u) + 1, float(zz)) for u, zz in zip(t[z > LOSS_SPIKE_SD], z[z > LOSS_SPIKE_SD])]
    return dict(kind="gn", T=T, windows=win,
                gn_max_ratio=[float(ratio[:, k].max()) if T > 1 else float("nan") for k in (0, 1)],
                gn_spikes=len(gsp), gn_spike_steps=gsp[:20], loss_spikes=len(lsp), loss_spike_steps=lsp[:20],
                gn_ratio_rule=GN_SPIKE_RATIO, loss_sd_rule=LOSS_SPIKE_SD, loss_win=LOSS_RUN_WIN)


SIGCURV_N = 16384           # fresh examples per sigma-curvature probe


@torch.no_grad()
def sigcurv_record(c, step, lr_t):
    """Curvature along the merged adapter's singular directions (cell attr sc_fracs): per module k in (m1, m2),
    s B_k A_k = U Σ Vᵀ and for each direction u_i v_iᵀ the exact GN curvature of the population mean CE
    (ce_mgd.gn_rank1 on SIGCURV_N fresh examples, the model's own softmax: no label sampling) and its K-FAC
    factorisation mean_n (v_iᵀ inp_n)² · mean_n w_iᵀ(diag p_n - p_n p_nᵀ)w_i (inp = x for m1, h = x M1ᵀ for m2;
    w_i = M2 u_i for m1, u_i for m2). Generator 9_000_000 + seed + 7919 step (the training stream is untouched)."""
    from scipy.stats import spearmanr
    import ce_mgd
    g = torch.Generator(device=c.pb["W1"].device).manual_seed(9_000_000 + c.seed + 7919 * step)
    x, _ = ce.sample(c.pb, c, SIGCURV_N, g, c.pb["W1"].device)
    L = n_layers(c)
    if L == 2:
        M1 = c.pb["W1"] + c.net.m1.dW()
        M2 = c.pb["W2"] + c.net.m2.dW()
        h = x @ M1.T
        p = torch.softmax(h @ M2.T + c.pb["b"][None, :], -1)
        mods = (("m1", x, M2), ("m2", h, None))
    else:                                             # module k: input h_{k-1}, output map M_L ... M_{k+1}
        Ms = [W + m.dW() for W, m in zip(c.pb["Ws"], c.net.mods())]
        hs = [x]
        for M in Ms:
            hs.append(hs[-1] @ M.T)
        p = torch.softmax(hs[-1] + c.pb["b"][None, :], -1)
        mods, after = [], None
        for k in range(L, 0, -1):
            mods.append((f"m{k}", hs[k - 1], after))
            after = Ms[k - 1] if after is None else after @ Ms[k - 1]
        mods = mods[::-1]
    out = dict(kind="sigcurv", step=step, frac=step / c.T, lr_t=lr_t, n=SIGCURV_N)
    for nm, inp, omap in mods:
        U, S, Vh = torch.linalg.svd(getattr(c.net, nm).dW().double(), full_matrices=False)
        r = c.r
        U, S, V = U[:, :r].float(), S[:r].float(), Vh[:r].T.float()
        gn = ce_mgd.gn_rank1(inp[None], None if omap is None else omap[None], p[None], U[None], V[None])[0]
        w = U if omap is None else omap @ U
        pw = p @ w
        uhu = ((p @ (w * w)) - pw * pw).mean(0)
        vsv = (inp @ V).pow(2).mean(0)
        kf = uhu * vsv
        sg, gnl, kfl = S.tolist(), gn.tolist(), kf.tolist()
        k = max(1, round(0.1 * r))
        o = sorted(range(r), key=lambda i: sg[i])
        top_bot = lambda hh: (sum(hh[i] for i in o[-k:]) / k) / max(sum(hh[i] for i in o[:k]) / k, 1e-300)
        out[nm] = dict(sigma=sg, h_gn=gnl, h_kfac=kfl, rho_gn=float(spearmanr(sg, gnl)[0]),
                       rho_kfac=float(spearmanr(sg, kfl)[0]), rho_gn_kfac=float(spearmanr(gnl, kfl)[0]),
                       top_bot_gn=top_bot(gnl), top_bot_kfac=top_bot(kfl))
        pre = getattr(c, "_sc_pre", None)
        if pre is not None:                           # effective preconditioning power (both factor sides)
            j = int(nm[1:]) - 1
            S_in = inp.T @ inp / inp.shape[0]
            if omap is None:                          # output = logits: E[diag p - p pᵀ]
                S_out = torch.diag(p.mean(0)) - p.T @ p / p.shape[0]
            else:                                     # output = h: M2ᵀ E[diag p - p pᵀ] M2
                S_out = omap.T @ ((torch.diag(p.mean(0)) - p.T @ p / p.shape[0]) @ omap)
            A_new, B_new = c.params[j].detach(), c.params[L + j].detach()
            dA, dB = A_new - pre["theta"][j], B_new - pre["theta"][L + j]
            gA, gB = pre["g"][j], pre["g"][L + j]
            if getattr(c, "_pers", None) is not None:   # persistence probe: K-FAC factors and W's basis at this step
                snap = c._pers["at"].setdefault(step, {})
                snap[(nm, "A")], snap[(nm, "B")], snap[(nm, "UV")] = S_in.clone(), S_out.clone(), (U.clone(), V.clone())
            for side, S, G, D in (("A", S_in, gA, dA), ("B", S_out, gB.T, dB.T)):
                lam, E = torch.linalg.eigh(0.5 * (S + S.T).double())
                E = E.float()
                out[nm][f"pp_{side}"] = dict(lam=lam.tolist(), g=(G @ E).pow(2).sum(0).tolist(),
                                             d=(D @ E).pow(2).sum(0).tolist())
    return out


PERS_LAM_FLOOR = 1e-7     # persistence fits: eigvecs with lam > PERS_LAM_FLOOR * lam_max


def _pers_sides(c):
    """{(module, side): X (r x d)}: X = A (side A, d = d_in) or Bᵀ (side B, d = d_out), detached views."""
    return {(nm, sd): (getattr(c.net, nm).lora_A["default"].weight if sd == "A"
                       else getattr(c.net, nm).lora_B["default"].weight.T).detach()
            for nm in [f"m{k}" for k in range(1, n_layers(c) + 1)] for sd in ("A", "B")}


def pers_init(c):
    """Persistence probe (cell attr pers): per factor side, online sums over steps of the step Gram Σ_t Δ_tᵀΔ_t (d x d)
    and the net step Σ_t Δ_t (r x d); snapshots at the sigcurv steps. With pers_wbasis {m: (U, V)} (r columns each),
    also Σ_t (u_iᵀ ΔW_t v_i)² and the endpoint projections u_iᵀ(W_t - W_0)v_i of the merged W = s B A."""
    X = _pers_sides(c)
    c._pers = dict(X0={k: v.clone() for k, v in X.items()}, G={k: torch.zeros(v.shape[1], v.shape[1], device=v.device)
                                                               for k, v in X.items()},
                   net={k: torch.zeros_like(v) for k, v in X.items()}, n=0, snaps={}, at={})
    wb = getattr(c, "pers_wbasis", None)
    if wb is not None:
        c._pers["W0"] = {nm: getattr(c.net, nm).dW().detach().clone() for nm in ("m1", "m2")}
        c._pers["eW"] = {nm: torch.zeros(wb[nm][0].shape[1], device=c._pers["W0"][nm].device) for nm in ("m1", "m2")}


@torch.no_grad()
def pers_before(c):
    c._pers["prev"] = {k: v.clone() for k, v in _pers_sides(c).items()}
    if "eW" in c._pers:
        c._pers["prevW"] = {nm: getattr(c.net, nm).dW().detach().clone() for nm in ("m1", "m2")}


@torch.no_grad()
def pers_after(c, step):
    P = c._pers
    for k, x in _pers_sides(c).items():
        d = x - P["prev"][k]
        P["G"][k] += d.T @ d
        P["net"][k] += d
    P["n"] += 1
    if "eW" in P:
        for nm in ("m1", "m2"):
            U, V = c.pers_wbasis[nm]
            dW = getattr(c.net, nm).dW() - P["prevW"][nm]
            P["eW"][nm] += ((U.T @ dW) * V.T).sum(1).pow(2)
    if step in c.sc_steps:
        X = _pers_sides(c)
        sn = dict(n=P["n"], G={k: v.clone() for k, v in P["G"].items()}, net={k: v.clone() for k, v in P["net"].items()},
                  disp={k: X[k] - P["X0"][k] for k in X})
        if "eW" in P:
            sn["eW"] = {nm: v.clone() for nm, v in P["eW"].items()}
            sn["nW"] = {nm: ((c.pers_wbasis[nm][0].T @ (getattr(c.net, nm).dW() - P["W0"][nm])) *
                             c.pers_wbasis[nm][1].T).sum(1).pow(2) for nm in ("m1", "m2")}
        P["snaps"][step] = sn


def pers_record(c, ref_fracs=(0.5, 1.0)):
    """Per (module, side), reference basis = eigvecs v_j / eigvals lam_j of the exact K-FAC factor at the sigcurv step
    nearest each ref frac, and per window [0, t] (each sigcurv step t): E_j = v_jᵀ(Σ Δᵀ Δ)v_j, N_j = ||(Σ Δ) v_j||²
    (online), N_end_j = ||(X_t - X_0) v_j||² (endpoints), pt_j = N_j / (n E_j) ∈ [0, 1] (n = steps in the window;
    1 = every step along v_j points the same way, ~1/n = a random walk, ->0 = cancellation)."""
    P = c._pers
    steps = sorted(P["snaps"])
    out = dict(kind="persist", windows=[dict(step=s_, frac=s_ / c.T, n=P["snaps"][s_]["n"]) for s_ in steps], refs={},
               sanity={})
    worst_N, worst_pt = 0.0, 0.0
    for rf in ref_fracs:
        st = min(P["at"], key=lambda s_: abs(s_ / c.T - rf))
        R = {}
        for nm in [f"m{k}" for k in range(1, n_layers(c) + 1)]:
            for sd in ("A", "B"):
                lam, E = torch.linalg.eigh(0.5 * (P["at"][st][(nm, sd)] + P["at"][st][(nm, sd)].T).double())
                E = E.float()
                rows = []
                for s_ in steps:
                    sn = P["snaps"][s_]
                    En = ((sn["G"][(nm, sd)] @ E) * E).sum(0)
                    N = (sn["net"][(nm, sd)] @ E).pow(2).sum(0)
                    Ne = (sn["disp"][(nm, sd)] @ E).pow(2).sum(0)
                    pt = N / (sn["n"] * En).clamp_min(1e-300)
                    worst_N = max(worst_N, ((N - Ne).abs().max() / Ne.max().clamp_min(1e-300)).item())
                    worst_pt = max(worst_pt, pt.max().item())
                    rows.append(dict(step=s_, E=En.tolist(), N=N.tolist()))
                R[f"{nm}{sd}"] = dict(lam=lam.tolist(), windows=rows)
        out["refs"][f"{rf:g}"] = dict(step=st, frac=st / c.T, sides=R)
    out["sanity"] = dict(max_rel_N_online_vs_endpoint=worst_N, max_pt=worst_pt)
    if "eW" in P:
        out["W"] = {nm: [dict(step=s_, E=P["snaps"][s_]["eW"][nm].tolist(), N=P["snaps"][s_]["nW"][nm].tolist())
                         for s_ in steps] for nm in ("m1", "m2")}
    st = max(P["at"])
    out["UV_final"] = {nm: [x.tolist() for x in P["at"][st][(nm, "UV")]]
                       for nm in [f"m{k}" for k in range(1, n_layers(c) + 1)]}
    out["UV_step"] = st
    return out


def sigcurv_pre(c, t):
    """Before step t + 1 of a sigcurv probe step: θ_t and the population gradient at θ_t (16384 fresh examples,
    soft labels; generator 9_500_000 + seed + 7919 (t + 1)) for the effective-preconditioning-power fit."""
    gp = torch.Generator(device=c.pb["W1"].device).manual_seed(9_500_000 + c.seed + 7919 * (t + 1))
    with torch.enable_grad():
        g = ce.population_grad(c.net, c.pb, c, SIGCURV_N, gp, c.params)
    c._sc_pre = dict(theta=[q.detach().clone() for q in c.params], g=[x.detach() for x in g])


def run_batch(cells_spec, dev="cuda", rec_fracs=None, log_every=0):
    """Train every cell of `cells_spec` (list of namespaces with opt, B, m, lr, seed and the knobs of ce.add_args)
    in one batch. Returns one record per cell, in input order."""
    rec_fracs = rec_fracs or [i / 40 for i in range(1, 41)]
    cells = [copy.copy(c) for c in cells_spec]
    problems = {}
    for j, c in enumerate(cells):
        c.idx = j
        c.T = c.N // c.B
        c.n = c.B * c.m
        pkey = tuple(getattr(c, k, KNOB_DEFAULTS.get(k)) for k in PROBLEM_KNOBS)
        if pkey not in problems:
            problems[pkey] = ce.make_problem(c, dev)
        c.pb, c.pkey = problems[pkey], pkey
        c.net = ce.Net(c.d_in, c.d_h, c.V, c.r, c.seed, n_layers(c)).to(dev)
        c.init = [p.detach().clone() for p in c.net.parameters()]
        c.g = torch.Generator(device=dev).manual_seed(1_000_000 + c.seed)
        c.lrs = lr_schedule(c, c.T)
        c.rec = {int(round(c.T * f)) for f in rec_fracs}
        if getattr(c, "drain_t0", None) is not None:  # eval at the checkpoint (L(checkpoint) of the drain split)
            c.rec.add(int(c.drain_t0))
        c.curve, c.dead_at, c.nan_pending, c.done, c.final = [], None, False, False, None
        c.params = ([m.lora_A["default"].weight for m in c.net.mods()] +
                    [m.lora_B["default"].weight for m in c.net.mods()])     # A_1..A_L, B_1..B_L (L = 2: probe_record)
        if n_layers(c) > 2:                           # probes / variants written for two modules only
            assert not any(getattr(c, k, None) for k in ("d1_fracs", "sharp_fracs", "balance_fracs", "gn_diag",
                                                         "h1_diag", "pers_wbasis")), "probe not ported to n_layers > 2"
            assert getattr(c, "loss_kind", "ce") == "ce" and c.opt not in KFR_VARIANTS and c.opt not in ORACLE_VARIANTS
        c.bn_steps = {int(round(c.T * f)) for f in (getattr(c, "bn_fracs", None) or [])}
        c.sc_steps = {max(1, int(round(c.T * f))) for f in (getattr(c, "sc_fracs", None) or [])}
        c.rs_steps = {max(1, int(round(c.T * f))) for f in (getattr(c, "rsnr_fracs", None) or [])}
        c._pers = None
        if getattr(c, "pers", False):
            assert c.sc_steps, "the persistence probe snapshots at the sigcurv steps (sc_fracs)"
            pers_init(c)
        w = getattr(c, "probe_window", 1)
        c.d1_steps = {s for f in (getattr(c, "d1_fracs", None) or [])
                      for s in range(max(1, int(round(c.T * f)) - w + 1), int(round(c.T * f)) + 1)}
        c.probes = []
        c.sharp_steps = {int(round(c.T * f)) for f in (getattr(c, "sharp_fracs", None) or [])}
        c.bal_steps = {max(1, int(round(c.T * f))) for f in (getattr(c, "balance_fracs", None) or [])}
        if c.opt in KFR_VARIANTS and KFR_VARIANTS[c.opt][1] == "true":   # sampled labels: own generator
            c.g_kfr = torch.Generator(device=dev).manual_seed(3_000_000 + c.seed)
    # optimizer instances: (instance key, slot) -> cells in batch order
    groups = {}
    for c in cells:
        groups.setdefault(instance_key(c), []).append(c)
    instances = [(build_instance(cs, s), cs) for cs in groups.values() for s in range(n_layers(cs[0]))]
    for optim, cs in instances:
        want = getattr(cs[0], "step_compile", STEP_COMPILE_DEFAULT)
        opts = STEP_COMPILE_DEFAULT_OPTS if want is None else STEP_COMPILE_OPTS if want else ()
        compiled = torch.device(dev).type == "cuda" and cs[0].opt in opts and supports_step_compile(optim)
        mode = getattr(cs[0], "step_compile_mode", STEP_COMPILE_MODE)
        if compiled:
            enable_step_compile(optim, mode=mode)
        for c in cs:
            c.step_compiled = (mode or "default") if compiled else False
    # forward groups: same examples per step and dimensions -> one bmm chain
    fwd = {}
    for c in cells:
        c.quad = getattr(c, "loss_kind", "ce") == "quad"
        if c.quad:
            assert not (c.bn_steps or c.d1_steps), "B_noise / d1 probes are CE-only"
            c.pb.setdefault("Dq1", c.pb["T1"] - c.pb["W1"])      # teacher deltas delta_scale * D1, D2
            c.pb.setdefault("Dq2", c.pb["T2"] - c.pb["W2"])
        fwd.setdefault((c.quad, c.n, c.d_in, c.d_h, c.V, c.r, n_layers(c)), []).append(c)
    fwd = [dict(cells=cs, quad=cs[0].quad, W1=torch.stack([c.pb["W1"] for c in cs]),
                W2=torch.stack([c.pb["W2"] for c in cs]), b=torch.stack([c.pb["b"] for c in cs]),
                scale=cs[0].net.m1.scale,
                Dq1=torch.stack([c.pb["Dq1"] for c in cs]) if cs[0].quad else None,
                Dq2=torch.stack([c.pb["Dq2"] for c in cs]) if cs[0].quad else None,
                sig=torch.tensor([float(getattr(c, "quad_sigma", 0.0)) for c in cs], device=dev).view(-1, 1, 1),
                L=n_layers(cs[0]),
                Wmid=[torch.stack([c.pb["Ws"][k] for c in cs]) for k in range(1, n_layers(cs[0]) - 1)])
           for cs in fwd.values()]
    for f in fwd:
        assert all(m.scale == f["scale"] for c in f["cells"] for m in c.net.mods())
        f["gn"] = any(getattr(c, "gn_diag", False) for c in f["cells"])
        assert not (f["gn"] and f["quad"]), "gn probe is CE-only"
        f["gn_hist"], f["loss_hist"] = [], []

    def record(c, t):
        kl = float("nan") if c.nan_pending else (quad_eval(c) if c.quad else ce.evaluate(c.net, c.pb)[0])
        c.curve.append((t, kl, c.lrs[max(t - 1, 0)]))
        if not math.isfinite(kl):
            c.done = True

    for c in cells:
        record(c, 0)
    Tmax = max(c.T for c in cells)
    t0 = time.time()
    for t in range(Tmax):
        live = [c for c in cells if t < c.T and not c.done]
        if not live:
            break
        # data: each cell's own generator, in the single-cell draw order (cells past T / diverged draw too, so the
        # batch shape is fixed; their lr is 0 and their records are closed)
        losses = []
        for f in fwd:
            if f["quad"]:                             # x ~ N(0, Sigma_x); label noise on both layers' targets
                xs, e1, e2 = [], [], []
                for c in f["cells"]:
                    z = torch.randn(c.n, c.d_in, device=dev, generator=c.g)
                    xs.append((z * c.pb["sq"][None, :]) @ c.pb["Vx"].T)
                    e1.append(torch.randn(c.n, c.d_h, device=dev, generator=c.g))
                    e2.append(torch.randn(c.n, c.V, device=dev, generator=c.g))
                X = torch.stack(xs)
                H0 = torch.bmm(X, f["W1"].transpose(1, 2))
                f["X"], f["H0"] = X, H0
                f["Y1"] = torch.bmm(X, f["Dq1"].transpose(1, 2)) + f["sig"] * torch.stack(e1)
                f["Y2"] = torch.bmm(H0, f["Dq2"].transpose(1, 2)) + f["sig"] * torch.stack(e2)
                continue
            xs, ys = [], []
            for c in f["cells"]:
                x, p = ce.sample(c.pb, c, c.n, c.g, dev)
                xs.append(x)
                ys.append(torch.multinomial(p, 1, generator=c.g).squeeze(1))
            f["X"], f["Y"] = torch.stack(xs), torch.stack(ys)
        for attempt in range(2):
            losses = []
            for f in fwd:
                cs = f["cells"]
                A1 = torch.stack([c.net.m1.lora_A["default"].weight for c in cs])
                B1 = torch.stack([c.net.m1.lora_B["default"].weight for c in cs])
                A2 = torch.stack([c.net.m2.lora_A["default"].weight for c in cs])
                B2 = torch.stack([c.net.m2.lora_B["default"].weight for c in cs])
                if f["quad"]:                         # 1/2 ||x dW1^T - y1||^2 + 1/2 ||h0 dW2^T - y2||^2, batch mean
                    r1 = torch.bmm(f["X"], torch.bmm(f["scale"] * B1, A1).transpose(1, 2)) - f["Y1"]
                    r2 = torch.bmm(f["H0"], torch.bmm(f["scale"] * B2, A2).transpose(1, 2)) - f["Y2"]
                    losses.append((cs, 0.5 * (r1 * r1).sum(-1).mean(1) + 0.5 * (r2 * r2).sum(-1).mean(1)))
                    continue
                M1 = f["W1"] + torch.bmm(f["scale"] * B1, A1)
                if f["L"] > 2:                        # n_layers > 2: m1 .. mL in series (m2 above is not used)
                    assert not f["gn"]
                    h = torch.bmm(f["X"], M1.transpose(1, 2))
                    for k in range(2, f["L"] + 1):
                        Ak = torch.stack([getattr(c.net, f"m{k}").lora_A["default"].weight for c in cs])
                        Bk = torch.stack([getattr(c.net, f"m{k}").lora_B["default"].weight for c in cs])
                        Wk = f["Wmid"][k - 2] if k < f["L"] else f["W2"]
                        h = torch.bmm(h, (Wk + torch.bmm(f["scale"] * Bk, Ak)).transpose(1, 2))
                    logits = h + f["b"][:, None]
                    n, V = logits.shape[1], logits.shape[2]
                    lv = nn.functional.cross_entropy(logits.reshape(-1, V), f["Y"].reshape(-1), reduction="none")
                    losses.append((cs, lv.view(len(cs), n).mean(1)))
                    continue
                M2 = f["W2"] + torch.bmm(f["scale"] * B2, A2)
                if f["gn"]:                           # gn probe: keep dL/dM_k (merged-weight gradient) per cell
                    M1.retain_grad()
                    M2.retain_grad()
                    f["M"] = (M1, M2)
                h = torch.bmm(f["X"], M1.transpose(1, 2))
                logits = torch.bmm(h, M2.transpose(1, 2)) + f["b"][:, None]
                n, V = logits.shape[1], logits.shape[2]
                lv = nn.functional.cross_entropy(logits.reshape(-1, V), f["Y"].reshape(-1), reduction="none")
                losses.append((cs, lv.view(len(cs), n).mean(1)))
                kidx = [j for j, c in enumerate(cs) if c.opt in KFR_VARIANTS]
                if kidx:                              # KFAC rank-side variants: per-example inputs and dL/dy
                    acts = kfr_acts(f["X"][kidx], h[kidx].detach(), logits[kidx].detach(), M2[kidx].detach(),
                                    f["Y"][kidx], [cs[j] for j in kidx])
                    for j, a_ in zip(kidx, acts):
                        cs[j]._acts = a_
                if f["gn"]:
                    f["lv"] = losses[-1][1]
            fin = torch.cat([torch.isfinite(lv) for _, lv in losses]).tolist()
            order = [c for cs, _ in losses for c in cs]
            bad = [c for c, ok in zip(order, fin) if not ok]
            if not bad:
                break
            with torch.no_grad():                     # quarantine: reset to init, lr 0 from now on, NaN at next eval
                for c in bad:
                    if c.dead_at is None:
                        c.dead_at, c.nan_pending = t, True
                    for p, p0 in zip(c.net.parameters(), c.init):
                        p.copy_(p0)
        d1_cells = [c for c in cells if (t + 1) in c.d1_steps and c.dead_at is None and t < c.T]
        for c in cells:                               # sigcurv probe: θ_t and ḡ(θ_t) before the step
            if (t + 1) in c.sc_steps and c.dead_at is None and t < c.T:
                sigcurv_pre(c, t)
        for c in d1_cells:                            # ḡ at θ_t on the cell's own probe generator (training untouched)
            gp = torch.Generator(device=dev).manual_seed(5_000_000 + 7919 * c.seed + t)
            gh = [ce.population_grad(c.net, c.pb, c, c.n_gbar // 2, gp, c.params) for _ in range(2)]
            c._gbar = ([(u + v) / 2 for u, v in zip(*gh)], gh, [q.detach().clone() for q in c.params])
        for optim, _ in instances:
            optim.zero_grad(set_to_none=True)
        sum(lv.sum() for _, lv in losses).backward()
        for c in d1_cells:
            c._gmb = [q.grad.detach().clone() for q in c.params]
        for f in fwd:
            if f["gn"]:
                M1, M2 = f.pop("M")
                f["gn_hist"].append(torch.stack([M1.grad.flatten(1).norm(dim=1), M2.grad.flatten(1).norm(dim=1)], 1))
                f["loss_hist"].append(f.pop("lv").detach().clone())
        sharp_cells = [c for c in cells if (t + 1) in c.sharp_steps and c.dead_at is None and t < c.T]
        for c in sharp_cells:
            c._sh = [q.detach().clone() for q in c.params]
        for c in cells:                               # persistence probe: factors before the step
            if c._pers is not None and c.dead_at is None and t < c.T:
                pers_before(c)
        h1_cells = [c for c in cells if getattr(c, "h1_diag", False) and (t + 1) in c.rec and c.dead_at is None
                    and t < c.T]
        for c in h1_cells:                            # H1: factors before the step (realized dA, dB after it)
            c._h1 = [(getattr(c.net, s_).lora_A["default"].weight.detach().clone(),
                      getattr(c.net, s_).lora_B["default"].weight.detach().clone()) for s_ in ("m1", "m2")]
        rs_cells = [c for c in cells if (t + 1) in c.rs_steps and c.dead_at is None and t < c.T]
        for c in rs_cells:                            # rsnr probe: factors before the step
            c._rs_pre = [q.detach().clone() for q in c.params]
        bal_cells = [c for c in cells if (t + 1) in c.bal_steps and c.dead_at is None and t < c.T]
        if bal_cells:                                 # balance probe: factors / old momenta / CW capture
            balance_pre(instances, bal_cells)
        for optim, cs in instances:
            if cs[0].opt in SCALAR_LR:                # same base lr and T for every cell: one python float
                live_lr = {c.lrs[t] for c in cs if t < c.T and c.dead_at is None}
                assert len(live_lr) <= 1, live_lr
                optim.param_groups[0]["lr"] = live_lr.pop() if live_lr else 0.0
            else:
                optim.param_groups[0]["lr"] = PerCellLR(
                    [c.lrs[t] if (t < c.T and c.dead_at is None) else 0.0 for c in cs], dev)
            if cs[0].opt in KFR_VARIANTS:             # this module slot's (inputs, dL/dy), cell order
                sl = optim.toy_slot
                optim.kfr_batch = (torch.stack([c._acts[sl][0] for c in cs]), torch.stack([c._acts[sl][1] for c in cs]))
            try:
                optim.step()
            except Exception as e:                    # name the cells whose grads/params are non-finite
                bad = sorted({c.idx for c in cs for p in c.net.parameters()
                              if not bool(torch.isfinite(p).all()) or
                              (p.grad is not None and not bool(torch.isfinite(p.grad).all()))})
                if bad:
                    raise CellFailure(bad, e) from e
                raise
        with torch.no_grad():                         # scalar-lr instances cannot pin a dead cell's lr to 0:
            for c in cells:                           # hold its params at init instead (its record is closed)
                if c.opt in SCALAR_LR and c.dead_at is not None:
                    for p_, p0 in zip(c.net.parameters(), c.init):
                        p_.copy_(p0)
        for optim, cs in instances:
            if cs[0].opt in KFR_VARIANTS:
                for j, c in enumerate(cs):
                    if (t + 1) in c.rec and c.dead_at is None and t < c.T:
                        c.probes.append(kfr_record(optim, j, t + 1, (t + 1) / c.T, ("m1", "m2")[optim.toy_slot]))
        for c in h1_cells:
            c.probes.append(h1_record(c, t + 1, c.lrs[t]))
            del c._h1
        for c in bal_cells:
            c.probes.append(balance_record(c, t + 1, c.lrs[t]))
            del c._bal
        if bal_cells:
            for optim, _ in instances:
                if getattr(optim, "_balance_capture", None) is not None:
                    optim._balance_capture = None
        for c in sharp_cells:
            c.probes.append(sharp_record(c, t + 1, c.lrs[t], c._sh))
            del c._sh
        for c in d1_cells:                            # realized update vs ḡ (lora_teacher_ce.probe_record)
            gbar, gh, theta0 = c._gbar
            rec_ = ce.probe_record(t + 1, None, c.params, theta0, gbar, gh, c._gmb)
            rec_.update(kind="d1", lr_t=c.lrs[t])
            c.probes.append(rec_)
            del c._gbar, c._gmb
        for c in rs_cells:
            if c.dead_at is None:
                c.probes.append(rsnr_record(c, t + 1, c.lrs[t], instances, dev))
            del c._rs_pre
        for c in cells:
            if (t + 1) in c.bn_steps and c.dead_at is None and t < c.T:   # B_noise at θ_{t+1} (abmap_cell.bnoise)
                gprobe = torch.Generator(device=dev).manual_seed(7_000_000 + c.seed + 7919 * (t + 1))
                r_ = _bnoise()(c.net, c.pb, c, c.params, c.K, c.b, c.groups, gprobe)
                r_.update(kind="bnoise", step=t + 1, frac=(t + 1) / c.T, kl=ce.evaluate(c.net, c.pb)[0],
                          B_over_Bnoise=c.n / r_["B_noise"])
                c.probes.append(r_)
        for c in cells:
            if (t + 1) in c.sc_steps and c.dead_at is None and t < c.T:
                c.probes.append(sigcurv_record(c, t + 1, c.lrs[t]))
                c._sc_pre = None
            if c._pers is not None and c.dead_at is None and t < c.T:
                pers_after(c, t + 1)
        for c in cells:
            if t + 1 in c.rec and not c.done and t < c.T:
                record(c, t + 1)
            if t + 1 == c.T and c.dead_at is None:
                c.final = (quad_eval(c),) * 2 if c.quad else ce.evaluate(c.net, c.pb)
        if log_every and (t + 1) % log_every == 0:
            print(json.dumps(dict(step=t + 1, of=Tmax, sec=round(time.time() - t0, 1))), flush=True)
    for c in cells:
        if c._pers is not None and c.dead_at is None:
            c.probes.append(pers_record(c))
            c._pers = None
    for f in fwd:                                     # gn probe: per-step series -> window means and spike flags
        if f["gn"] and f["gn_hist"]:
            G = torch.stack(f["gn_hist"]).cpu()       # (steps, cells, 2)
            Lh = torch.stack(f["loss_hist"]).cpu()    # (steps, cells)
            for j, c in enumerate(f["cells"]):
                if getattr(c, "gn_diag", False):
                    Tc = min(c.T, G.shape[0]) if c.dead_at is None else c.dead_at
                    c.probes.append(gn_record(c, G[:Tc, j].tolist(), Lh[:Tc, j].tolist()))
    mfro = {}                                         # cell idx -> [floor hits, steps] summed over the two slots
    for optim, cs in instances:
        if getattr(optim, "merged_fro_floor_hits", None) is not None:
            if hasattr(optim, "cw_merged_lora_scale"):
                assert optim.cw_merged_lora_scale == float(cs[0].net.m1.scale), "merged scale != forward alpha/r"
            h, n = optim.merged_fro_floor_hits.tolist(), optim.merged_fro_steps.tolist()
            for j, c in enumerate(cs):
                acc = mfro.setdefault(c.idx, [0.0, 0.0])
                acc[0] += h[j]
                acc[1] += n[j]
    out = []
    for c in cells:
        r = dict(opt=c.opt, B=c.B, m=c.m, B_ex=c.n, T=c.T, lr=c.lr, seed=c.seed, step_compiled=c.step_compiled)
        if c.beta1 is not None:
            r["beta1"] = c.beta1
        if c.dead_at is not None or (c.curve and not math.isfinite(c.curve[-1][1])):
            r.update(final=None, ce=None, diverged_at=c.dead_at)
        else:
            kl, cel = c.final                         # evaluated right after step T
            r.update(final=kl if math.isfinite(kl) else None, ce=cel)
        if c.idx in mfro:
            r["mfro_floor_hits"], r["mfro_steps"] = mfro[c.idx]
        r["curve"] = c.curve
        if c.probes:
            r["probes"] = c.probes
        r["knobs"] = {k: getattr(c, k, KNOB_DEFAULTS.get(k)) for k in RECORD_KNOBS}
        r["knobs"]["T_ref"] = t_ref(c)
        r["knobs"]["schedule"] = c.schedule
        if c.opt in KFR_VARIANTS:
            r["knobs"].update(kfr_power=KFR_VARIANTS[c.opt][0], kfr_fisher=KFR_VARIANTS[c.opt][1], kfr_ema=KFR_EMA,
                              kfr_damp=KFR_DAMP)
        if c.quad:
            r["knobs"].update(loss_kind="quad", quad_sigma=float(getattr(c, "quad_sigma", 0.0)))
        if c.schedule == "wsd":
            r["knobs"]["wsd_frac"] = getattr(c, "wsd_frac", 0.1)
        if c.schedule == "ramp":
            r["knobs"].update(ramp_w=c.ramp_w, ramp_r0=c.ramp_r0)
        if c.schedule == "poly":
            r["knobs"]["poly_p"] = c.poly_p
        if c.schedule == "drain":
            r["knobs"].update(drain_t0=c.drain_t0, drain_div=c.drain_div,
                              drain_ckpt_frac=getattr(c, "drain_ckpt_frac", None), drain_T0=getattr(c, "drain_T0", None))
        out.append(r)
    return out


def run_batch_robust(cells_spec, dev="cuda", rec_fracs=None, log_every=0):
    """run_batch; if an optimizer step raises on cells with non-finite state, rerun the batch without them and
    record those cells as crashed. The survivors' rerun trajectories are the same up to the fp32 reduction-order
    differences a different batch layout gives (no quantity couples cells)."""
    spec = list(cells_spec)
    crashed = {}
    while True:
        try:
            res = run_batch([spec[i] for i in range(len(spec)) if i not in crashed], dev, rec_fracs, log_every)
            break
        except CellFailure as e:
            keep = [i for i in range(len(spec)) if i not in crashed]
            for j in e.cells:
                crashed[keep[j]] = repr(e.cause).splitlines()[0][:300]
    it = iter(res)
    out = []
    for i, c in enumerate(spec):
        if i in crashed:
            out.append(dict(opt=c.opt, B=c.B, m=c.m, B_ex=c.B * c.m, T=c.N // c.B, lr=c.lr, seed=c.seed,
                            final=None, crash=crashed[i], curve=[]))
        else:
            out.append(next(it))
    return out


def parse_lrs(s, opts):
    """'0.1,0.3' (all opts) or 'dimuon=0.01,0.03;nys=0.3,1;nys@128=1,3' (per opt, per opt@B)."""
    if "=" not in s:
        v = [float(x) for x in s.split(",")]
        return {o: v for o in opts}
    out = {}
    for part in s.split(";"):
        o, vals = part.split("=")
        out[o.strip()] = [float(x) for x in vals.split(",")]
    return out


def _floats(s):
    return [float(x) for x in s.split(",")]


def grid_cells(a_):
    """Cartesian grid. Each of --as/--betas/--tau_maxs/--zipfs/--beta1s (comma lists; empty = the single scalar
    knob) adds an axis; every (a, beta, tau_max, zipf) is its own teacher/problem, so mixed configs share a batch.
    --lrs may be keyed by opt and by '(opt,B)' -- 'nys=0.3,1;nys@128=1,3' -- the most specific key wins."""
    opts = a_.opts.split(",")
    lrs = parse_lrs(a_.lrs, opts)
    axes = dict(a=_floats(a_.as_) if a_.as_ else [a_.a], beta=_floats(a_.betas) if a_.betas else [a_.beta],
                tau_max=_floats(a_.tau_maxs) if a_.tau_maxs else [a_.tau_max],
                zipf=_floats(a_.zipfs) if a_.zipfs else [a_.zipf])
    beta1s = _floats(a_.beta1s) if a_.beta1s else [a_.beta1]
    probe = dict(bn_fracs=_floats(a_.bn_fracs) if a_.bn_fracs else None,
                 d1_fracs=_floats(a_.d1_fracs) if a_.d1_fracs else None, probe_window=a_.probe_window,
                 n_gbar=a_.n_gbar, K=a_.K, b=a_.b, groups=a_.groups)
    cells = []
    for opt in opts:
        for a in axes["a"]:
            for beta in axes["beta"]:
                for tau_max in axes["tau_max"]:
                    for zipf in axes["zipf"]:
                        for b1 in beta1s:
                            for m in [int(x) for x in a_.ms.split(",")]:
                                for B in [int(x) for x in a_.Bs.split(",")]:
                                    for lr in lrs.get(f"{opt}@{B}", lrs.get(opt, [])):
                                        for seed in [int(x) for x in a_.seeds.split(",")]:
                                            cells.append(cell_namespace(
                                                a_, opt=opt, B=B, m=m, lr=lr, seed=seed, beta1=b1, a=a, beta=beta,
                                                tau_max=tau_max, zipf=zipf, **probe))
    return cells


def make_batches(cells, by):
    """Group cells into batches: 'opt_T' (default: one batch per (opt, m, T), so no cell idles past its T),
    'T' (all opts in one batch per (m, T)), or 'all' (one batch)."""
    groups = {}
    for c in cells:
        key = {"opt_T": (c.opt, c.m, c.N // c.B), "T": (c.m, c.N // c.B), "all": ()}[by]
        groups.setdefault(key, []).append(c)
    return list(groups.values())


def _worker(args):
    batch, rec_fracs, out, wid = args
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    res = run_batch_robust(batch, "cuda", rec_fracs)
    sec = round(time.time() - t0, 2)
    with open(out, "a") as fh:
        for r in res:
            r.update(batch_sec=sec, batch_size=len(batch), worker=wid)
            fh.write(json.dumps(r) + "\n")
    return len(batch), sec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--opts", default="dimuon,polora,nys")
    ap.add_argument("--Bs", default="16,128", help="sequences per step")
    ap.add_argument("--ms", default="1", help="labelled examples per sequence")
    ap.add_argument("--lrs", default="dimuon=0.003,0.01,0.03,0.1,0.3;polora=0.03,0.1,0.3,1,3;nys=0.03,0.1,0.3,1,3")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--beta1", type=float, default=None, help="appended as --beta1 to every cell's argv")
    ap.add_argument("--beta1s", default="", help="comma list of beta1 values (a grid axis; overrides --beta1)")
    ap.add_argument("--as", dest="as_", default="", help="comma list of capacity exponents a (grid axis)")
    ap.add_argument("--betas", default="", help="comma list of source exponents beta (grid axis)")
    ap.add_argument("--tau_maxs", default="", help="comma list of tau_max (grid axis)")
    ap.add_argument("--zipfs", default="", help="comma list of zipf (grid axis)")
    ap.add_argument("--bn_fracs", default="", help="B_noise probe at these fractions of T (abmap_cell.bnoise)")
    ap.add_argument("--d1_fracs", default="", help="d1 / cos probe for the updates in a window ending at these "
                    "fractions of T (lora_teacher_ce.probe_record)")
    ap.add_argument("--probe_window", type=int, default=4)
    ap.add_argument("--n_gbar", type=int, default=65536)
    ap.add_argument("--K", type=int, default=1024)
    ap.add_argument("--b", type=int, default=16)
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--rec_fracs", default=",".join(f"{i / 40:g}" for i in range(1, 41)))
    ap.add_argument("--batch_by", default="opt_T", choices=["opt_T", "T", "all"])
    ap.add_argument("--procs", type=int, default=1, help="worker processes sharing the GPU (one batch each)")
    ap.add_argument("--step_compile", action=argparse.BooleanOptionalAction, default=STEP_COMPILE_DEFAULT,
                    help="torch.compile the optimizer step (lora_playground.step_compile; CUDA only). Unset: "
                         "polora and nys; --step_compile: also dimuon; --no-step_compile: none")
    ap.add_argument("--step_compile_mode", default=STEP_COMPILE_MODE,
                    help="torch.compile mode of the step: 'reduce-overhead' (CUDA graphs) or 'default'")
    ce.add_args(ap)
    ap.set_defaults(T_ref=0)                          # 0 -> N // 16 (cal_a1 rule; = 4000 at N = 64000)
    a_ = ap.parse_args()
    if a_.schedule not in ("linear",):
        raise SystemExit("batched runner supports --schedule linear only")
    rec_fracs = [float(x) for x in a_.rec_fracs.split(",")]
    torch.backends.cuda.matmul.allow_tf32 = False
    cells = grid_cells(a_)
    batches = make_batches(cells, a_.batch_by)
    batches.sort(key=lambda b: -sum(c.N // c.B for c in b) * len(b))
    os.makedirs(os.path.dirname(os.path.abspath(a_.out)), exist_ok=True)
    t0 = time.time()
    jobs = [(b, rec_fracs, a_.out, i) for i, b in enumerate(batches)]
    if a_.procs <= 1:
        stats = [_worker(j) for j in jobs]
    else:
        ctx = torch.multiprocessing.get_context("spawn")
        with ctx.Pool(min(a_.procs, len(jobs))) as pool:
            stats = pool.map(_worker, jobs, chunksize=1)
    wall = time.time() - t0
    print(json.dumps(dict(cells=len(cells), batches=len(batches), procs=a_.procs, wall_sec=round(wall, 1),
                          cells_per_sec=round(len(cells) / wall, 3), batch_secs=[s for _, s in stats])), flush=True)


if __name__ == "__main__":
    main()

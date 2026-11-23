"""Schedule-Free averaging with a fixed or Polyak step, wrapped around ANY LoRA optimizer.

The wrapped ("base") optimizer keeps all of its own state (momentum, Nystrom statistics, P/Q EMAs) and is
only used to produce a DIRECTION from the gradient at the query point y:

    d_t = (p_before - p_after) / lr_base,        base.step() run at its constant lr = lr_base,

after which p is overwritten. The direction therefore includes whatever the base does (normalization, merged
Frobenius magnitude rule, decoupled weight decay); every base gets the identical outer rule, which is the
fairness requirement for comparing arms. The recovery assumes the base step is linear in lr (true for AdamW,
DiMuon, the polar family and `merged_fro_step`); for a base where it is not, lr_base fixes the scale at which
the direction is evaluated.

Outer rule (ScheduleFree+, Defazio arXiv 2605.19095 Algorithm 1; AMUSE, arXiv 2605.22432 eq. 5):

    z_{t+1} = z_t - alpha_t^2 * lambda * y_t - alpha_t * d_t                (AdamC decoupled decay, lambda=sf_weight_decay)
    x_{t+1} = (1 - c_{t+1}) x_t + c_{t+1} z_{t+1}
    y_{t+1} = beta_{t+1} x_{t+1} + (1 - beta_{t+1}) z_{t+1}                 (written back into the params)

  step  'fixed':  alpha_t = lr * warmup_t
        'polyak': alpha_t = warmup_t * m * max(0, N_hat_t) / e_hat_t,  capped at sf_alpha_max
                  N_t = F_t + I_t   (F_t = minibatch loss at y, f* = 0;  I_t = beta_y <g, z - x>, only with
                                     sf_include_I on: the paper's SF+; off is the user's I-free m-variant)
                  e_t = <g, d>      summed over every LoRA parameter (one global scalar, so a per-pair
                                     normalized base keeps its per-pair weights)
                  N_hat, e_hat: bias-corrected EMAs with coefficient sf_polyak_beta (N only if sf_ema_numerator),
                  through step t (published SF+) or through step t-1 (sf_polyak_lag on; alpha_1 = 0)
  warmup_t = min(1, t / sf_warmup_steps)                                                  (t = 1, 2, ...)
  c_t      = 1 for t <= sf_c_warmup, else w_t / sum_{s<=t} w_s with w_t = t^r * gmax_t^p,
             gmax_t = running max of alpha (sf_weight_source gamma_max, the paper) or warmup_t (user's note)
  beta_t   = sf_beta ('fixed'), or AMUSE: beta_init = sf_beta for t <= T0, then
             1 - (T0 / t)^rho (1 - beta_init), T0 = max(1, sf_warmup_steps), rho = sf_beta_rho ('amuse').

Guards: a non-positive e_hat takes no step (alpha = 0) and is counted (`guard_hits`); a non-positive raw <g, d>
is counted (`gd_nonpos`) but enters the EMA as is. The params hold y during training; `at_x()` swaps them to x
for evaluation and checkpointing (the saved adapter is x, the shipped model) and back to y after.

Storage: z and x are kept explicitly in fp32 (AMUSE's x-from-(y, z) recovery divides by beta, which amplifies
rounding for beta_init = 0.4 and fails at beta = 0). Two persistent fp32 copies plus two scratch
copies (p_before then d; the gradient snapshot) of the adapter, ~0.7 GB each at Llama-3.2-1B r256 all-linear.
"""
from __future__ import annotations

import argparse
import contextlib
import math

import torch

STEP_MODES = ("fixed", "polyak")
BETA_SCHEDULES = ("fixed", "amuse")
WEIGHT_SOURCES = ("gamma_max", "warmup")
BASE_MOMENTUM = ("keep", "zero")
ON_OFF = ("on", "off")

# CLI flag -> (argparse kwargs). One table so the parser, the argv renderer and the spec parser agree.
FLAGS = {
    "schedule_free": dict(choices=ON_OFF, default="off"),
    "sf_beta": dict(type=float, default=0.9),
    "sf_beta_schedule": dict(choices=BETA_SCHEDULES, default="fixed"),
    "sf_beta_rho": dict(type=float, default=0.0),
    "sf_step": dict(choices=STEP_MODES, default="polyak"),
    "sf_m": dict(type=float, default=1.0),
    "sf_include_I": dict(choices=ON_OFF, default="on"),
    "sf_polyak_beta": dict(type=float, default=0.9),
    "sf_ema_numerator": dict(choices=ON_OFF, default="on"),
    "sf_polyak_lag": dict(choices=ON_OFF, default="off"),
    "sf_warmup_steps": dict(type=int, default=0),
    "sf_c_warmup": dict(type=int, default=0),
    "sf_weight_power": dict(type=float, default=0.0),
    "sf_weight_lr_power": dict(type=float, default=2.0),
    "sf_weight_source": dict(choices=WEIGHT_SOURCES, default="gamma_max"),
    "sf_alpha_max": dict(type=float, default=None),
    "sf_weight_decay": dict(type=float, default=0.0),
    "sf_base_momentum": dict(choices=BASE_MOMENTUM, default="keep"),
    "sf_eval_y": dict(choices=ON_OFF, default="on"),
    "sf_log_every": dict(type=int, default=10),
    "sf_nuclear_every": dict(type=int, default=50),
    "sf_merged_probe_pairs": dict(type=int, default=0),
}

HELP = {
    "schedule_free": "Schedule-Free outer loop around the chosen optimizer (lora_playground/schedule_free.py). "
                     "Requires --lr_scheduler_type constant --warmup_steps 0 (the base runs at constant --lr, "
                     "which only sets where its direction is evaluated); eval_loss is then reported at x.",
    "sf_beta": "Interpolation y = beta x + (1-beta) z (AMUSE: beta_init).",
    "sf_beta_schedule": "fixed: beta_t = sf_beta. amuse: 1 - (T0/t)^rho (1 - sf_beta) after T0 = sf_warmup_steps.",
    "sf_beta_rho": "AMUSE rho in [0, 1]; 0 = fixed beta.",
    "sf_step": "fixed: alpha = lr * warmup_t. polyak: alpha = warmup_t * m * max(0, N)/EMA<g,d>.",
    "sf_m": "Polyak multiplier m (1 with sf_include_I on = ScheduleFree+).",
    "sf_include_I": "Add I_t = beta <g, z - x> to the Polyak numerator (on = ScheduleFree+).",
    "sf_polyak_beta": "EMA coefficient of the Polyak denominator (and numerator); 0 = raw per-step values.",
    "sf_ema_numerator": "Also EMA-smooth the Polyak numerator F + I.",
    "sf_polyak_lag": "on: alpha_t uses the Polyak EMAs through step t-1, so the step size is independent of the "
                     "minibatch it multiplies (removes the same-batch <g, z-x> drift that cools SF+ at small B); "
                     "alpha_1 = 0. off: ScheduleFree+ as published (EMAs include step t).",
    "sf_warmup_steps": "Linear warmup length of alpha (t/T, t = 1..T); also AMUSE's T0.",
    "sf_c_warmup": "Averaging weight c_t = 1 (x tracks z) for t <= this many steps (paper: 2x warmup).",
    "sf_weight_power": "r in w_t = t^r * gmax^p.",
    "sf_weight_lr_power": "p in w_t = t^r * gmax^p.",
    "sf_weight_source": "gmax = running max of alpha (gamma_max, the paper) or warmup_t (the user's note).",
    "sf_alpha_max": "Optional cap on alpha_t.",
    "sf_weight_decay": "AdamC decoupled decay z -= alpha^2 lambda y (base --weight_decay must be 0).",
    "sf_base_momentum": "keep: base inner momentum unchanged. zero: set the base's beta1/momentum to 0.",
    "sf_eval_y": "Also evaluate at y each eval (sf_eval event); eval_loss itself is at x.",
    "sf_log_every": "Cadence of the per-step sf_step event (alpha, <g,d>, F, I, z/x norms).",
    "sf_nuclear_every": "Cadence of grad_nuclear = sum_j ||G_j||_* (the <g, msign g> denominator proxy) in the "
                        "sf_step event; ~2 s per evaluation at Llama-3.2-1B r256, so ~0.04 s/step at 50. 0 = off.",
    "sf_merged_probe_pairs": "Diagnostic: dense average of B_z A_z over this many LoRA pairs (spread over depth), "
                             "logged at eval as merged_gap_x = ||B_x A_x - avg(BA)|| / ||avg(BA)||. 0 = off.",
}


def add_args(parser: argparse.ArgumentParser) -> None:
    for name, kw in FLAGS.items():
        parser.add_argument("--" + name, help=HELP[name], **kw)


def render_argv(values: dict) -> list:
    """Every flag rendered explicitly (both on and off), defaults filled in. `values` keys are flag names."""
    unknown = set(values) - set(FLAGS)
    if unknown:
        raise ValueError(f"unknown schedule-free keys: {sorted(unknown)}")
    out = []
    for name, kw in FLAGS.items():
        v = values.get(name, kw["default"])
        if v is None:
            continue                                   # sf_alpha_max None = no cap; argparse default restores it
        out += ["--" + name, str(v)]
    return out


# Short spec keys used in sweep params JSON (one positional per cell): "off" or "step=polyak,m=1,beta=0.9".
SPEC_KEYS = {k[len("sf_"):]: k for k in FLAGS if k.startswith("sf_")}


def spec_to_values(spec: str) -> dict:
    spec = spec.strip()
    if spec in ("", "off", "none", "0"):
        return {"schedule_free": "off"}
    vals = {"schedule_free": "on"}
    for item in spec.split(","):
        if item.strip() in ("on", ""):
            continue
        if "=" not in item:
            raise ValueError(f"schedule-free spec item {item!r} is not key=value")
        k, v = (s.strip() for s in item.split("=", 1))
        if k not in SPEC_KEYS:
            raise ValueError(f"unknown schedule-free spec key {k!r}; known: {sorted(SPEC_KEYS)}")
        vals[SPEC_KEYS[k]] = v
    p = argparse.ArgumentParser()
    add_args(p)
    ns = p.parse_args(render_argv(vals))            # type / choices validation
    return {k: getattr(ns, k) for k in FLAGS}


def validate_args(args) -> None:
    if args.schedule_free != "on":
        return
    if args.lr_scheduler_type != "constant" or args.warmup_steps != 0:
        raise ValueError("--schedule_free on needs --lr_scheduler_type constant --warmup_steps 0; the outer "
                         "step alpha_t carries the schedule (use --sf_warmup_steps).")
    if getattr(args, "weight_decay", 0.0):
        raise ValueError("--schedule_free on: put decay in --sf_weight_decay (AdamC form), not --weight_decay.")
    if not 0.0 <= args.sf_beta < 1.0 or not 0.0 <= args.sf_beta_rho <= 1.0:
        raise ValueError("--sf_beta must be in [0, 1) and --sf_beta_rho in [0, 1]")
    if args.sf_beta_schedule == "fixed" and args.sf_beta_rho != 0.0:
        raise ValueError("--sf_beta_rho applies only to --sf_beta_schedule amuse")
    if args.sf_step == "fixed" and (args.sf_m != 1.0 or args.sf_alpha_max is not None):
        raise ValueError("--sf_m / --sf_alpha_max apply only to --sf_step polyak")
    if not 0.0 <= args.sf_polyak_beta < 1.0:
        raise ValueError("--sf_polyak_beta must be in [0, 1)")
    if args.sf_step == "fixed" and args.sf_polyak_lag == "on":
        raise ValueError("--sf_polyak_lag applies only to --sf_step polyak")


def from_args(args, base):
    """Wrap `base` when --schedule_free on; otherwise return `base` itself (bitwise-unchanged training)."""
    if getattr(args, "schedule_free", "off") != "on":
        return base
    return ScheduleFreeWrapper(
        base, lr=args.lr, beta=args.sf_beta, beta_schedule=args.sf_beta_schedule, beta_rho=args.sf_beta_rho,
        step_mode=args.sf_step, m=args.sf_m, include_I=args.sf_include_I == "on",
        polyak_beta=args.sf_polyak_beta, ema_numerator=args.sf_ema_numerator == "on",
        warmup_steps=args.sf_warmup_steps, c_warmup=args.sf_c_warmup, weight_power=args.sf_weight_power,
        weight_lr_power=args.sf_weight_lr_power, weight_source=args.sf_weight_source,
        alpha_max=args.sf_alpha_max, weight_decay=args.sf_weight_decay, base_momentum=args.sf_base_momentum,
        log_every=args.sf_log_every, polyak_lag=args.sf_polyak_lag == "on", nuclear_every=args.sf_nuclear_every)


def _zero_base_momentum(base) -> list:
    """Set the base's first-moment coefficient to 0. Returns what was changed; raises if nothing was found."""
    changed = []
    for i, g in enumerate(base.param_groups):
        for key in ("beta1", "momentum"):
            if isinstance(g.get(key), (int, float)):
                g[key] = 0.0
                changed.append(f"param_groups[{i}].{key}")
        if isinstance(g.get("betas"), (tuple, list)):
            g["betas"] = (0.0, *tuple(g["betas"])[1:])
            changed.append(f"param_groups[{i}].betas[0]")
    for key in ("beta1", "momentum"):
        if isinstance(getattr(base, key, None), (int, float)) and not isinstance(getattr(base, key), bool):
            setattr(base, key, 0.0)
            changed.append(key)
    if not changed:
        raise ValueError(f"--sf_base_momentum zero: no beta1/momentum/betas found on {type(base).__name__}")
    return changed


class ScheduleFreeWrapper:
    """Schedule-Free + (fixed | Polyak) step around a base optimizer. Unknown attributes delegate to the base,
    so diagnostics that read `optimizer.pair_state` etc. keep working; `state_dict` / `load_state_dict` are the
    base's, and the outer state travels separately (`sf_state_dict`, read by checkpoint.py)."""

    def __init__(self, base, *, lr, beta=0.9, beta_schedule="fixed", beta_rho=0.0, step_mode="polyak", m=1.0,
                 include_I=True, polyak_beta=0.9, ema_numerator=True, warmup_steps=0, c_warmup=0,
                 weight_power=0.0, weight_lr_power=2.0, weight_source="gamma_max", alpha_max=None,
                 weight_decay=0.0, base_momentum="keep", log_every=10, polyak_lag=False, nuclear_every=50):
        if step_mode not in STEP_MODES or beta_schedule not in BETA_SCHEDULES:
            raise ValueError(f"bad step_mode {step_mode!r} / beta_schedule {beta_schedule!r}")
        if weight_source not in WEIGHT_SOURCES or base_momentum not in BASE_MOMENTUM:
            raise ValueError(f"bad weight_source {weight_source!r} / base_momentum {base_momentum!r}")
        object.__setattr__(self, "base", base)
        self.lr = float(lr)
        self.beta0, self.beta_schedule, self.beta_rho = float(beta), beta_schedule, float(beta_rho)
        self.step_mode, self.m, self.include_I = step_mode, float(m), bool(include_I)
        self.polyak_beta, self.ema_numerator = float(polyak_beta), bool(ema_numerator)
        self.warmup_steps, self.c_warmup = int(warmup_steps), int(c_warmup)
        self.weight_power, self.weight_lr_power, self.weight_source = float(weight_power), float(weight_lr_power), weight_source
        self.alpha_max = None if alpha_max is None else float(alpha_max)
        self.weight_decay, self.log_every = float(weight_decay), int(log_every)
        self.polyak_lag = bool(polyak_lag)
        self.nuclear_every = int(nuclear_every)
        self.momentum_changed = _zero_base_momentum(base) if base_momentum == "zero" else []
        self.base_momentum = base_momentum
        for g in base.param_groups:
            if g.get("weight_decay"):
                raise ValueError("schedule-free: the base has weight_decay; use sf_weight_decay (AdamC form)")
            g["lr"] = self.lr
        self.params = [p for g in base.param_groups for p in g["params"] if p.requires_grad]
        with torch.no_grad():
            self.z = [p.detach().float().clone() for p in self.params]
            self.x = [p.detach().float().clone() for p in self.params]
        self._tmp = [torch.empty_like(z) for z in self.z]       # p_before, then d; also the y stash in at_x()
        self._gbuf = [torch.empty_like(z) for z in self.z]      # gradient snapshot
        self.k = 0                                               # steps taken
        self.weight_sum = 0.0
        self.gmax = 0.0
        self.e_ema = 0.0                                         # raw EMA of <g, d>
        self.n_ema = 0.0                                         # raw EMA of F + I
        self.n_last = 0.0                                        # last raw F + I (lag with ema_numerator off)
        self.beta_y = self._beta_at(1)                           # beta that produced the current y
        self.guard_hits = 0
        self.gd_nonpos = 0
        self._step_loss = None
        self.last = {}
        self.history = []                                        # sf_step events since the last drain
        self._initialized = True

    # ── delegation ─────────────────────────────────────────────────────────
    _initialized = False

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "base"), name)

    def __setattr__(self, name, value):
        # After construction, attributes the wrapper does not own go to the base, so trainer flags such as
        # `optimizer.snapshot_pair_tensors = True` reach the optimizer that reads them.
        if not self._initialized or name in self.__dict__:
            object.__setattr__(self, name, value)
        else:
            setattr(self.base, name, value)

    def __delattr__(self, name):
        if name in self.__dict__:
            object.__delattr__(self, name)
        else:
            delattr(self.base, name)

    @property
    def param_groups(self):
        return self.base.param_groups

    def zero_grad(self, set_to_none=True):
        return self.base.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return self.base.state_dict()

    def load_state_dict(self, sd):
        return self.base.load_state_dict(sd)

    # ── schedule pieces ────────────────────────────────────────────────────
    def _warmup(self, t):
        return 1.0 if self.warmup_steps <= 0 else min(1.0, t / self.warmup_steps)

    def _beta_at(self, t):
        if self.beta_schedule == "fixed" or self.beta_rho == 0.0:
            return self.beta0
        t0 = max(1, self.warmup_steps)
        if t <= t0:
            return self.beta0
        return 1.0 - (t0 / t) ** self.beta_rho * (1.0 - self.beta0)

    def set_step_loss(self, loss: float) -> None:
        """F_t: the minibatch loss at y whose gradient is in p.grad (called by run_one_train_step)."""
        self._step_loss = float(loss)

    @staticmethod
    def _allreduce_mean(v: float, device) -> float:
        if torch.distributed.is_available() and torch.distributed.is_initialized() \
                and torch.distributed.get_world_size() > 1:
            t = torch.tensor([v], device=device, dtype=torch.float64)
            torch.distributed.all_reduce(t)
            return t.item() / torch.distributed.get_world_size()
        return v

    # ── the step ───────────────────────────────────────────────────────────
    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("ScheduleFreeWrapper.step takes no closure; F_t comes from set_step_loss")
        t = self.k + 1
        params = self.params
        dev = params[0].device
        # g at y, snapshotted: some bases rewrite p.grad in place (zero_, rotated copies)
        grads = []
        for gbuf, p in zip(self._gbuf, params):
            if p.grad is None:
                grads.append(None)
            else:
                gbuf.copy_(p.grad)
                grads.append(gbuf)
        # I_t's inner product uses the pre-step z, x
        gzx = sum(((g * (z - x)).sum() for g, z, x in zip(grads, self.z, self.x) if g is not None),
                  torch.zeros((), device=dev, dtype=torch.float32))
        for buf, p in zip(self._tmp, params):
            buf.copy_(p)
        for g in self.base.param_groups:                                        # base lr held at self.lr
            g["lr"] = self.lr
        self.base.step()
        for buf, p in zip(self._tmp, params):                                   # buf <- d = (p_before - p_after)/lr
            buf.sub_(p.float()).div_(self.lr)
        gd = sum(((g * d).sum() for g, d in zip(grads, self._tmp) if g is not None),
                 torch.zeros((), device=dev, dtype=torch.float32))
        dn2 = sum((d.square().sum() for d in self._tmp), torch.zeros((), device=dev, dtype=torch.float32))
        gd, gzx, dnorm = gd.item(), gzx.item(), math.sqrt(dn2.item())
        warm = self._warmup(t)
        F = I = None
        if self.step_mode == "fixed":
            alpha = self.lr * warm
        else:
            if self._step_loss is None:
                raise RuntimeError("polyak step without a loss: call set_step_loss(F_t) before step()")
            F = self._allreduce_mean(self._step_loss, dev)
            I = self.beta_y * gzx
            num = F + (I if self.include_I else 0.0)
            bp = self.polyak_beta
            if self.polyak_lag:
                # alpha_t from the EMAs through step t-1 only, so it is independent of step t's minibatch; step 1
                # has no estimate yet and takes no step (alpha_1 = 0)
                if t == 1:
                    e_hat = n_hat = None
                else:
                    e_hat = self.e_ema / (1 - bp ** (t - 1))
                    n_hat = self.n_ema / (1 - bp ** (t - 1)) if self.ema_numerator else self.n_last
            self.e_ema = bp * self.e_ema + (1 - bp) * gd
            self.n_ema = bp * self.n_ema + (1 - bp) * num
            self.n_last = num
            if not self.polyak_lag:
                e_hat = self.e_ema / (1 - bp ** t)
                n_hat = self.n_ema / (1 - bp ** t) if self.ema_numerator else num
            if gd <= 0:
                self.gd_nonpos += 1
            if e_hat is None:
                alpha = 0.0
            elif not (e_hat > 0 and math.isfinite(e_hat) and math.isfinite(n_hat)):
                self.guard_hits += 1
                alpha = 0.0
            else:
                alpha = warm * self.m * max(0.0, n_hat) / e_hat
                if self.alpha_max is not None:
                    alpha = min(alpha, self.alpha_max)
        self._step_loss = None
        # averaging weight
        self.gmax = max(self.gmax, alpha if self.weight_source == "gamma_max" else warm)
        if t <= self.c_warmup:
            c = 1.0
        else:
            w = (t ** self.weight_power) * (self.gmax ** self.weight_lr_power)
            self.weight_sum += w
            c = 1.0 if self.weight_sum <= 0 else w / self.weight_sum
        beta_next = self._beta_at(t + 1)
        lam = self.weight_decay
        for p, z, x, d in zip(params, self.z, self.x, self._tmp):
            if lam:                                                             # AdamC: -alpha^2 lambda y_t
                z.sub_(x.mul(self.beta_y).add_(z, alpha=1 - self.beta_y), alpha=alpha * alpha * lam)
            z.sub_(d, alpha=alpha)
            x.mul_(1 - c).add_(z, alpha=c)
            p.copy_(x.mul(beta_next).add_(z, alpha=1 - beta_next))
        self.k = t
        self.beta_y = beta_next
        self.last = {"step": t, "alpha": alpha, "warmup": warm, "m": self.m, "gd": gd, "d_norm": dnorm,
                     "step_len": alpha * dnorm, "gzx": gzx, "F": F, "I": I, "e_hat": self.e_ema / (1 - self.polyak_beta ** t),
                     "c": c, "beta_y": beta_next, "gmax": self.gmax, "guard_hits": self.guard_hits,
                     "gd_nonpos": self.gd_nonpos}
        want_nuc = self.nuclear_every > 0 and (t % self.nuclear_every == 0 or t == 1)
        if want_nuc or (self.log_every > 0 and (t % self.log_every == 0 or t == 1)):
            ev = dict(self.last)
            ev.update(self.state_summary())
            if want_nuc:
                ev["grad_nuclear"] = sum(torch.linalg.matrix_norm(g, ord="nuc").item() if g.dim() == 2
                                         else g.abs().sum().item() for g in grads if g is not None)
            self.history.append(ev)
        return None

    # ── eval / checkpoint at x ─────────────────────────────────────────────
    @contextlib.contextmanager
    def at_x(self):
        """Params hold x inside the block, y again after (restored bitwise from a stash)."""
        with torch.no_grad():
            for buf, p, x in zip(self._tmp, self.params, self.x):
                buf.copy_(p)
                p.copy_(x)
        try:
            yield
        finally:
            with torch.no_grad():
                for buf, p in zip(self._tmp, self.params):
                    p.copy_(buf)

    @torch.no_grad()
    def state_summary(self) -> dict:
        """Scalars plus ||z||, ||x||, ||z - x||: a resume check compares these across the save / load."""
        zn = math.sqrt(sum(z.square().sum().item() for z in self.z))
        xn = math.sqrt(sum(x.square().sum().item() for x in self.x))
        zx = math.sqrt(sum((z - x).square().sum().item() for z, x in zip(self.z, self.x)))
        return {"k": self.k, "weight_sum": self.weight_sum, "gmax": self.gmax, "e_ema": self.e_ema,
                "n_ema": self.n_ema, "z_norm": zn, "x_norm": xn, "zx_norm": zx}

    def drain_events(self) -> list:
        h, self.history = self.history, []
        return h

    # ── persistence ────────────────────────────────────────────────────────
    SCALARS = ("k", "weight_sum", "gmax", "e_ema", "n_ema", "n_last", "beta_y", "guard_hits", "gd_nonpos")

    def sf_state_dict(self) -> dict:
        return {"z": {str(i): z for i, z in enumerate(self.z)},
                "x": {str(i): x for i, x in enumerate(self.x)},
                **{k: getattr(self, k) for k in self.SCALARS}}

    @torch.no_grad()
    def load_sf_state_dict(self, sd: dict) -> None:
        """Restore z, x and the scalars, then set the params to y = beta_y x + (1 - beta_y) z (the checkpoint's
        adapter holds x)."""
        for name in ("z", "x"):
            src, dst = sd[name], getattr(self, name)
            if len(src) != len(dst):
                raise ValueError(f"sf_state {name}: {len(src)} tensors, optimizer has {len(dst)}")
            for i, t in enumerate(dst):
                t.copy_(src[str(i)].to(t.device, t.dtype))
        for k in self.SCALARS:
            v = sd.get(k, 0.0) if k == "n_last" else sd[k]          # n_last postdates the first checkpoints
            setattr(self, k, v.item() if isinstance(v, torch.Tensor) else v)
        self.k, self.guard_hits, self.gd_nonpos = int(self.k), int(self.guard_hits), int(self.gd_nonpos)
        for p, z, x in zip(self.params, self.z, self.x):
            p.copy_(x.mul(self.beta_y).add_(z, alpha=1 - self.beta_y))


class MergedAverageProbe:
    """The LoRA factor-averaging caveat, measured: x averages A and B separately, so B_x A_x is not the average
    of the merged products. For a few pairs this keeps the dense M_j = sum_t c-weighted (B_z A_z)_j with the
    SAME weights c_t as x (M <- (1-c) M + c B_z A_z after each step) and reports
    gap = sqrt(sum_j ||B_x A_x - M_j||^2 / sum_j ||M_j||^2), plus the same for y (B_y A_y vs M)."""

    def __init__(self, sf: "ScheduleFreeWrapper", pairs):
        idx = {id(p): i for i, p in enumerate(sf.params)}
        self.sf, self.ij = sf, [(idx[id(A)], idx[id(B)]) for A, B in pairs]
        self.M = [sf.z[j] @ sf.z[i] for i, j in self.ij]           # step 0: x = z = init

    @torch.no_grad()
    def update(self):
        c = self.sf.last["c"]
        for M, (i, j) in zip(self.M, self.ij):
            M.mul_(1 - c).add_(self.sf.z[j] @ self.sf.z[i], alpha=c)

    @torch.no_grad()
    def gaps(self) -> dict:
        sf, num_x, num_y, den = self.sf, 0.0, 0.0, 0.0
        b = sf.beta_y
        for M, (i, j) in zip(self.M, self.ij):
            yA = b * sf.x[i] + (1 - b) * sf.z[i]
            yB = b * sf.x[j] + (1 - b) * sf.z[j]
            num_x += (sf.x[j] @ sf.x[i] - M).square().sum().item()
            num_y += (yB @ yA - M).square().sum().item()
            den += M.square().sum().item()
        return {"merged_gap_x": math.sqrt(num_x / max(den, 1e-300)),
                "merged_gap_y": math.sqrt(num_y / max(den, 1e-300)), "merged_probe_pairs": len(self.M)}


if __name__ == "__main__":                       # `python -m lora_playground.schedule_free argv <spec>`
    import sys
    if len(sys.argv) != 3 or sys.argv[1] != "argv":
        raise SystemExit("usage: python -m lora_playground.schedule_free argv '<off | key=val,...>'")
    print(" ".join(render_argv(spec_to_values(sys.argv[2]))))

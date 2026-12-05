"""Momentum (β1) sensitivity of DiMuon vs the whitened-polar optimizers in the CE LoRA toy, with a pre-polar probe.

Trajectory = lora_teacher_ce_abmap_cell.run's: problem / init / training generator of lora_teacher_ce.run_cell, m
labelled examples per "sequence", per-step batch B·m examples, T = N / B steps, linear decay to 0, Nyström refresh
round(refresh_frac · N/16) (the cal_a1 rule). Only β1 is added to the production argv (lt.opt_argv + --beta1); the
built optimizer's β1 is asserted.

Optimizers:
  dimuon     DimuonPow(power=1/4): a copy of third_party.dimuon.Dimuon.step whose conditioner exponent is a knob
             (cond = (e / max e + damping)^-power on each side of the OLD momentum's row / column energies e) plus a
             pre-polar hook. At power 1/4 it is bit-identical to the vendored reference (--check_dimuon_copy).
  dimuon_p2  DimuonPow(power=1/2), everything else identical.
  polora     kl-diag-polar-lora, nys: kl-lowrank-polar-lora (CurvatureWhitenLoRA; lt.opt_argv production argv).

Probe (--probe, at the steps of a window of --probe_window steps ending at each recorded step):
  ḡ = population gradient at θ_t (lora_teacher_ce.population_grad, soft labels, --n_gbar fresh x, own generator).
  X(g) = the polar INPUT the optimizer forms from the minibatch gradient g (CurvatureWhitenLoRA: zA, zB as passed to
  _maybe_dump_pre_polar; DimuonPow: inner = left · M · right), captured on a deep copy of the optimizer so the real
  step is untouched (RNG forked). The conditioning map is linear and does not read g_t (CW metrics lag one step;
  DiMuon conditioners come from the old momentum), so  Y = X(g + s ḡ) − X(g) ∝ (conditioned ḡ); linearity is
  checked per probe (lin_err = ‖X(g+2sḡ) − X(g) − 2Y‖ / ‖2Y‖).
    sig_X   = per-factor cos²(X, Y), averaged over the 4 factors (A1, A2, B1, B2): energy fraction of the polar input
              along the conditioned population gradient.
    sig_M   = same for the unconditioned momentum fed to the conditioner (DiMuon M_t; CW Nesterov m̂_t) against ḡ.
    d1      = −⟨ḡ, Δ⟩ / ‖Δ‖ for the realized update Δ = θ_{t+1} − θ_t (lora_teacher_ce.probe_record).

    python scripts/toy/ce_momentum.py --out cell.json --opt nys --beta1 0.5 --B 128 --m 32 --lr 1 --seed 0 \
        --N 64000 --base_scale 1 --delta_scale 0.3
"""
import argparse
import copy
import json
import math
import time

import torch
import torch.nn as nn

from lora_playground.third_party import dimuon as dm
from lora_playground.train import build_optimizer_from_args, build_scheduler, make_parser

import lora_teacher as lt
import lora_teacher_ce as ce

REC = (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
POWER = {"dimuon": 0.25, "dimuon_p2": 0.5, "dimuon_ema": 0.25, "dimuon_ema_p2": 0.5}
EMA_COND = {"dimuon_ema", "dimuon_ema_p2"}


class DimuonPow(dm.Dimuon):
    """third_party.dimuon.Dimuon.step with the conditioner exponent as a knob and a pre-polar hook (2-D factors)."""

    def __init__(self, params, power=0.25, cond_ema=None, **kw):
        super().__init__(params, **kw)
        self.power = power
        self.cond_ema = cond_ema      # None: conditioners from the old momentum (DiMuon); float β: from a lagged
        self.pre_polar_hook = None    # β-EMA of the GRADIENT row / column energies (β1-independent, like CW's metric)

    def _cond_from_energy(self, energy):
        peak = energy.amax(dim=-1, keepdim=True)
        cond = (energy / peak.clamp_min(torch.finfo(energy.dtype).tiny) + self.damping) ** -self.power
        return torch.where(peak > 0, cond, torch.ones_like(cond))

    def _cond(self, m_old, dim):
        energy = (m_old * m_old).sum(dim=dim)
        peak = energy.amax(dim=-1, keepdim=True)
        cond = (energy / peak.clamp_min(torch.finfo(energy.dtype).tiny) + self.damping) ** -self.power
        return torch.where(peak > 0, cond, torch.ones_like(cond))

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None and self.grad_clip_norm == 0
        for group in self.param_groups:
            lr, beta1 = group["lr"], group["beta1"]
            groups = {}
            for p in group["params"]:
                state = self.state[p]
                if p.grad is None and "momentum" not in state:
                    continue
                groups.setdefault((tuple(p.shape), p.device, p.dtype), []).append((p, state))
            for _, entries in groups.items():
                ps, states = zip(*entries)
                assert ps[0].dim() == 2
                gs = torch.stack([torch.zeros_like(p, dtype=self.state_dtype) if p.grad is None
                                  else p.grad.to(self.state_dtype) for p in ps])
                olds = torch.stack([torch.zeros_like(gs[i]) if "momentum" not in st
                                    else st["momentum"].to(self.state_dtype) for i, st in enumerate(states)])
                if self.cond_ema is None:
                    left = self._cond(olds, -1)
                    right = self._cond(olds, -2)
                else:             # lagged: the EMA over g_1..g_{t-1} (zero at t = 1 -> identity), then fold in g_t
                    erow = torch.stack([st.get("e_row", torch.zeros(p.shape[0], device=p.device)) for p, st in entries])
                    ecol = torch.stack([st.get("e_col", torch.zeros(p.shape[1], device=p.device)) for p, st in entries])
                    left = self._cond_from_energy(erow)
                    right = self._cond_from_energy(ecol)
                    b = self.cond_ema
                    for i, st in enumerate(states):
                        st["e_row"] = b * erow[i] + (1 - b) * (gs[i] * gs[i]).sum(-1)
                        st["e_col"] = b * ecol[i] + (1 - b) * (gs[i] * gs[i]).sum(-2)
                m_new = beta1 * olds + (1.0 - beta1) * gs
                stored = m_new.to(self.momentum_dtype)
                for i, st in enumerate(states):
                    st["momentum"] = stored[i].clone()
                inner = left[..., :, None] * m_new * right[..., None, :]
                if self.pre_polar_hook is not None:
                    self.pre_polar_hook(ps, inner)
                live = torch.linalg.vector_norm(inner, dim=(-2, -1)) > 0
                if not bool(live.any()):
                    continue
                polar = dm._polar_express(inner, self.precision)
                d = left[..., :, None] * polar * right[..., None, :]
                rank = min(d.shape[-2], d.shape[-1])
                target = lr * math.sqrt(rank) * (rank / 32) ** 0.175
                dn = torch.linalg.vector_norm(d, dim=(-2, -1), keepdim=True)
                live_mask = live[:, None, None]
                delta = torch.where(live_mask, -target * d / dn.clamp_min(torch.finfo(d.dtype).tiny),
                                    torch.zeros_like(d))
                for i, p in enumerate(ps):
                    p.add_(delta[i].to(p.dtype))
        return None


def build(opt, beta1, lr, T, refresh, net, a_):
    base = "dimuon" if opt in POWER else opt.replace("_nonest", "")
    argv = lt.opt_argv(base, a_.k, a_.oversample, refresh) + (["--no-cw_nesterov"] if opt.endswith("_nonest") else []) + [
        "--beta1", repr(beta1), "--lr", repr(lr), "--max_steps", str(T), "--warmup_steps", "0",
        "--lr_scheduler_type", "linear", "--lora_r", str(a_.r), "--lora_alpha", str(a_.r),
        "--no-log_basic_diagnostics"]
    # opt_argv for polora/nys carries "--beta1 0.9"; the later flag wins in argparse. Assert it did.
    args = make_parser().parse_args(argv)
    assert args.beta1 == beta1, (args.beta1, beta1)
    optim, _ = build_optimizer_from_args(args, net, args.optimizer, None, None)
    if opt in POWER:
        assert type(optim) is dm.Dimuon and optim.param_groups[0]["beta1"] == beta1
        ref = optim
        optim = DimuonPow([p for g in ref.param_groups for p in g["params"]], power=POWER[opt],
                          cond_ema=0.99 if opt in EMA_COND else None,
                          lr=ref.param_groups[0]["lr"], beta1=ref.param_groups[0]["beta1"],
                          grad_clip_norm=ref.grad_clip_norm, precision=ref.precision, damping=ref.damping,
                          state_dtype=ref.state_dtype, momentum_dtype=ref.momentum_dtype)
        assert optim.param_groups[0]["beta1"] == beta1 and optim.power == POWER[opt]
    else:
        assert type(optim).__name__ in ("CurvatureWhitenLoRA", "LowRankCurvatureWhitenLoRA"), type(optim)
        assert optim.beta1 == beta1, (optim.beta1, beta1)
        assert bool(optim.cw_nesterov) == (not opt.endswith("_nonest"))
        assert opt.startswith("nys") == (type(optim).__name__ == "LowRankCurvatureWhitenLoRA")
    return optim, build_scheduler(args, optim)


# ── probe ────────────────────────────────────────────────────────────────────────────────────────────────────────
def capture_X(optim, params, grads, dev):
    """Polar inputs, one per factor in params order (A1, A2, B1, B2), from a deep copy of optim stepped on grads."""
    out = {}
    with torch.random.fork_rng(devices=[dev]):
        memo = {}       # Optimizer.__getstate__ keeps only defaults/state/param_groups: copy __dict__ itself
        oc = object.__new__(type(optim))
        oc.__dict__ = copy.deepcopy({k: v for k, v in optim.__dict__.items() if k != "step"}, memo)
        # (the lr scheduler installs an instance-level `step` wrapper bound to the ORIGINAL optimizer)
        cps = [memo[id(p)] for p in params]
        for c, gq in zip(cps, grads):
            c.grad = gq.clone()
        pos = {id(c): j for j, c in enumerate(cps)}
        if isinstance(oc, DimuonPow):
            def hook(ps, inner):
                for i, p in enumerate(ps):
                    out[pos[id(p)]] = inner[i].detach().double().clone()
            oc.pre_polar_hook = hook
        else:
            def hook(step, idxs, zA, zB):
                for loc, i in enumerate(idxs):
                    A, B = oc.pairs[i]
                    out[pos[id(A)]] = zA[loc].detach().double().clone()
                    out[pos[id(B)]] = zB[loc].detach().double().clone()
            oc._maybe_dump_pre_polar = hook
        oc.step()
    assert sorted(out) == list(range(len(params))), sorted(out)
    return [out[j] for j in range(len(params))]


def raw_momentum(optim, params, grads):
    """The unconditioned momentum the conditioner is applied to: DiMuon M_t; CW Nesterov m̂_t = β m_t + (1−β) g."""
    if isinstance(optim, DimuonPow):
        b = optim.param_groups[0]["beta1"]
        M = []
        for p, gq in zip(params, grads):
            st = optim.state[p]
            old = st["momentum"].float() if "momentum" in st else torch.zeros_like(gq, dtype=torch.float32)
            M.append((b * old + (1 - b) * gq.float()).double())
        return M
    b = optim.beta1
    M = [None] * len(params)
    pos = {id(p): j for j, p in enumerate(params)}
    for i, (A, B) in enumerate(optim.pairs):
        for side, P in (("A", A), ("B", B)):
            j = pos[id(P)]
            m = optim.pair_state[i][f"m_{side}"].float() * b + (1 - b) * grads[j].float()
            M[j] = (b * m + (1 - b) * grads[j].float()).double()
    return M


def cos2(u, v):
    return (float((u * v).sum()) ** 2) / (float((u * u).sum()) * float((v * v).sum()))


def prepolar_probe(optim, params, gmb, gbar, dev):
    snap = [q.detach().clone() for q in params]
    ng = math.sqrt(sum(float((q.double() ** 2).sum()) for q in gbar))
    nm = math.sqrt(sum(float((q.double() ** 2).sum()) for q in gmb))
    s = nm / ng
    X0 = capture_X(optim, params, gmb, dev)
    X1 = capture_X(optim, params, [u + s * v for u, v in zip(gmb, gbar)], dev)
    X2 = capture_X(optim, params, [u + 2 * s * v for u, v in zip(gmb, gbar)], dev)
    Y = [b - a for a, b in zip(X0, X1)]
    lin = max(float((c - a - 2 * y).norm() / (2 * y).norm()) for a, c, y in zip(X0, X2, Y))
    M = raw_momentum(optim, params, gmb)
    sx = [cos2(x, y) for x, y in zip(X0, Y)]
    sm = [cos2(m_, g_.double()) for m_, g_ in zip(M, gbar)]
    assert all(torch.equal(a, q.detach()) for a, q in zip(snap, params)), "probe touched the real parameters"
    return dict(sig_X=sum(sx) / len(sx), sig_M=sum(sm) / len(sm), sig_X_f=[round(v, 5) for v in sx],
                sig_M_f=[round(v, 5) for v in sm], lin_err=lin)


def run(a_):
    dev = "cuda"
    pb = ce.make_problem(a_, dev)
    net = ce.Net(a_.d_in, a_.d_h, a_.V, a_.r, a_.seed).to(dev)
    T = a_.N // a_.B
    Bex = a_.B * a_.m
    refresh = max(5, round(a_.refresh_frac * (a_.N // 16)))
    optim, sched = build(a_.opt, a_.beta1, a_.lr, T, refresh, net, a_)
    g = torch.Generator(device=dev).manual_seed(1_000_000 + a_.seed)          # training stream, as run_cell
    rec = {int(round(T * f)) for f in REC}
    params = [m.lora_A["default"].weight for m in (net.m1, net.m2)] + \
        [m.lora_B["default"].weight for m in (net.m1, net.m2)]
    prec = {s for r_ in rec for s in range(max(2, r_ - a_.probe_window + 1), r_ + 1)} if a_.probe else set()
    curve, probes = [], []
    for t in range(T):
        probe = (t + 1) in prec
        if probe:
            gp = torch.Generator(device=dev).manual_seed(5_000_000 + 7919 * a_.seed + t)
            gbar_h = [ce.population_grad(net, pb, a_, a_.n_gbar // 2, gp, params) for _ in range(2)]
            gbar = [(u + v) / 2 for u, v in zip(*gbar_h)]
            theta0 = [q.detach().clone() for q in params]
        x, p = ce.sample(pb, a_, Bex, g, dev)
        y = torch.multinomial(p, 1, generator=g).squeeze(1)
        loss = nn.functional.cross_entropy(net.logits(x, pb), y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        if probe:
            gmb = [q.grad.detach().clone() for q in params]
            pp = prepolar_probe(optim, params, gmb, gbar, dev)
        optim.step()
        sched.step()
        if probe:
            r_ = ce.probe_record(t + 1, optim, params, theta0, gbar, gbar_h, gmb)
            r_.update(pp)
            probes.append(r_)
        if t + 1 in rec:
            kl = ce.evaluate(net, pb)[0]
            curve.append((t + 1, kl))
            if not math.isfinite(kl):
                break
    kl, cel = ce.evaluate(net, pb)
    out = dict(opt=a_.opt, beta1=a_.beta1, B=a_.B, m=a_.m, B_ex=Bex, T=T, lr=a_.lr, seed=a_.seed,
               final=kl if math.isfinite(kl) else None, ce=cel, curve=curve)
    if a_.probe:
        out["probes"] = probes
    return out


def check_dimuon_copy(a_):
    """DimuonPow(power=1/4) vs the vendored Dimuon on the toy: max |Δθ| after 40 steps (must be 0)."""
    dev = "cuda"
    pb = ce.make_problem(a_, dev)
    res = {}
    for beta1 in (0.9, 0.5):
        thetas = []
        for use_copy in (False, True):
            net = ce.Net(a_.d_in, a_.d_h, a_.V, a_.r, 0).to(dev)
            optim, _ = build("dimuon", beta1, 0.1, 40, 89, net, a_)
            if not use_copy:
                optim = dm.Dimuon([p for g_ in optim.param_groups for p in g_["params"]], lr=0.1, beta1=beta1)
            g = torch.Generator(device=dev).manual_seed(1)
            for _ in range(40):
                x, p = ce.sample(pb, a_, 256, g, dev)
                y = torch.multinomial(p, 1, generator=g).squeeze(1)
                loss = nn.functional.cross_entropy(net.logits(x, pb), y)
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
            thetas.append([q.detach().clone() for q in net.parameters() if q.requires_grad])
        res[beta1] = max(float((u - v).abs().max()) for u, v in zip(*thetas))
    print(json.dumps(dict(check="dimuon_copy_vs_reference_max_abs_diff", **{str(k): v for k, v in res.items()})))
    assert all(v == 0.0 for v in res.values()), res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--opt", choices=list(POWER) + ["polora", "nys", "polora_nonest"])
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--B", type=int, default=128, help="sequences per step")
    ap.add_argument("--m", type=int, default=32, help="labelled examples per sequence")
    ap.add_argument("--lr", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--probe_window", type=int, default=4)
    ap.add_argument("--n_gbar", type=int, default=65536)
    ap.add_argument("--check_dimuon_copy", action="store_true")
    ce.add_args(ap)                                   # --N counts SEQUENCES
    a_ = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    if a_.check_dimuon_copy:
        check_dimuon_copy(a_)
        return
    knobs = {k: getattr(a_, k) for k in ("N", "m", "d_in", "d_h", "V", "r", "kstar", "a", "beta", "zipf", "tau_max",
                                         "base_scale", "delta_scale", "k", "oversample", "refresh_frac")}
    t0 = time.time()
    res = run(a_)
    res.update(sec=round(time.time() - t0, 1), knobs=knobs)
    with open(a_.out, "w") as fh:
        json.dump(res, fh)
    print(json.dumps({k: res.get(k) for k in ("opt", "beta1", "B", "T", "lr", "seed", "final", "sec")}), flush=True)


if __name__ == "__main__":
    main()

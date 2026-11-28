"""Directional sharpness of the applied update (train.py --lowrank_track_dsharp N; read-only).

At a step t with t % N == 0, Δ = θ_{t+1} - θ_t is the update the optimizer applied to the trainable (LoRA)
parameters, all of them jointly, η_eff = ‖Δ‖ its length and Δ̂ = Δ / ‖Δ‖. On the NEXT step's microbatches (the ones
step t + 1 trains on; peeked from the train iterator and handed back to it, so the data order is unchanged), with
f(θ) = (1/G) Σ_mb loss_mb (the objective the training backward differentiates, G = grad_accum_steps):

    λ_dir(ε) = 2 [f(θ + ε Δ̂) - f(θ) - ε g·Δ̂] / ε²        (Kalra et al.'s finite difference; SAMuon eq 7)
    λ_c(ε)   = [f(θ + ε Δ̂) + f(θ - ε Δ̂) - 2 f(θ)] / ε²    (central second difference, needs no g)

at θ = θ_{t+1}, g = ∇f(θ_{t+1}) on those microbatches. ε = ‖Δ‖ (the curvature over one step length, so
η_eff · λ_dir is the quadratic model's stability number along the step: 2 is the deterministic edge along Δ̂); the
linearity check repeats λ_dir at ε / 2 (lin_rel = |λ_dir(ε) - λ_dir(ε/2)| / |λ_dir(ε)|, small when the quadratic
model holds over the step) and compares g·Δ̂ with the central first difference (f(+ε) - f(-ε)) / 2ε.
Each perturbed point uses the REALIZED perturbation δ = θ_pert - θ (after rounding to the parameter dtype) in the
formula, ‖δ‖ in place of ε. Cost per measurement: one forward + backward (g; the next step's own backward cannot be
reused without reading p.grad after an in-place clip) and four forwards (+ε, +ε/2, -ε, and +1e-3 ε for the
rounding floor lam_floor: the same numerator at a perturbation whose true second-order part is 1e-6 of the
primary one, divided by ε², so |lam_floor| ≪ |lam_dir| says the forward resolves λ), on G microbatches each.
Every forward resets the RNG to the same state (equal dropout masks); the RNG, the parameters (bitwise) and p.grad
(never written: torch.autograd.grad) are restored. See optimizer-facts eos_seos.md §3-4: this sees the deterministic
edge along Δ only; a polar step does not diverge past it, it oscillates."""
import collections
import math

import torch

from .training_kernel import batch_to_device, count_tokens


FLOOR_FRAC = 1e-3      # the noise-floor point's perturbation, as a fraction of ε


class PeekIter:
    """An iterator with a push-back buffer: items peeked for the probe are served again, in order, before the
    underlying iterator is read."""

    def __init__(self, it):
        self.it = it
        self.buf = collections.deque()

    def __iter__(self):
        return self

    def __next__(self):
        if self.buf:
            return self.buf.popleft()
        return next(self.it)


def peek_batches(train_iter, n):
    """(iterator, batches): the next n items of train_iter, and an iterator that yields them again first. batches is
    None when train_iter ends before n items (the next step then restarts the loader itself, exactly as without the
    probe; the measurement is skipped)."""
    it = train_iter if isinstance(train_iter, PeekIter) else PeekIter(train_iter)
    got = []
    for _ in range(n):
        try:
            got.append(next(it))
        except StopIteration:
            it.buf.extend(got)
            return it, None
    it.buf.extend(got)
    return it, got


def _rng_state(devices):
    return torch.get_rng_state(), [torch.cuda.get_rng_state(d) for d in devices]


def _set_rng(state, devices):
    torch.set_rng_state(state[0])
    for d, s in zip(devices, state[1]):
        torch.cuda.set_rng_state(s, d)


def directional_sharpness(model, params, theta0, batches, grad_accum_steps, device, eps_scales=(1.0, 0.5)):
    """The `dsharp` record (see the module docstring) for the update params - theta0, or None when Δ = 0 or no
    microbatch has supervised tokens. params: the trainable tensors (at θ_{t+1}); theta0: their values before the
    step. eps_scales: ε / ‖Δ‖ of the primary point and the linearity point."""
    G = int(grad_accum_steps)
    mbs = [batch_to_device(b, device) for b in batches if count_tokens(b) > 0]
    if not mbs:
        return None
    theta1 = [p.detach().clone() for p in params]
    wd = [torch.promote_types(p.dtype, torch.float32) for p in params]     # fp32 work (fp64 params stay fp64)
    delta = [p1.to(w) - p0.to(w) for p1, p0, w in zip(theta1, theta0, wd)]
    dn = torch.sqrt(sum(d.square().sum() for d in delta))
    if not bool(dn > 0):
        return None
    dhat = [d / dn for d in delta]
    devices = [device] if device.type == "cuda" else []

    def f(state, grad):
        _set_rng(state, devices)
        tot = torch.zeros((), dtype=torch.float64, device=theta1[0].device)     # the loss sum in fp64
        gs = [torch.zeros_like(d) for d in delta] if grad else None
        for b in mbs:
            loss = model(**b).loss / G
            if grad:
                gr = torch.autograd.grad(loss, params, allow_unused=True)
                for a, x in zip(gs, gr):
                    if x is not None:
                        a += x.to(a.dtype)
            tot += loss.detach().double()
            del loss
        return tot, gs

    rec = None
    with torch.random.fork_rng(devices=devices):
        state = _rng_state(devices)
        try:
            f0, g = f(state, True)
            gdot = sum((a * b).sum() for a, b in zip(g, dhat))
            pts = {}
            for nm, c in (("p", eps_scales[0]), ("h", eps_scales[1]), ("m", -eps_scales[0]),
                          ("f", FLOOR_FRAC * eps_scales[0])):
                with torch.no_grad():
                    for p, p1, d in zip(params, theta1, dhat):
                        p.copy_((p1.to(d.dtype) + (c * dn) * d).to(p.dtype))
                    dl = [p.to(d.dtype) - p1.to(d.dtype) for p, p1, d in zip(params, theta1, dhat)]
                    gd = sum((a * b).sum() for a, b in zip(g, dl))
                    en = torch.sqrt(sum(x.square().sum() for x in dl))
                    err = torch.sqrt(sum((x - (c * dn) * d).square().sum() for x, d in zip(dl, dhat))) / (abs(c) * dn)
                fc, _ = f(state, False)
                pts[nm] = (fc, gd, en, err)
        finally:
            with torch.no_grad():
                for p, p1 in zip(params, theta1):
                    p.copy_(p1)
    vals = {k: [x.item() for x in v] for k, v in pts.items()}
    f0, gdot, dn = f0.item(), gdot.item(), dn.item()

    def lam1(nm):
        fc, gd, en, _ = vals[nm]
        return 2.0 * (fc - f0 - gd) / en ** 2 if en > 0 else float("nan")
    lp, lh = lam1("p"), lam1("h")
    # the forward's rounding floor in λ units at the primary ε: the same formula's numerator at a perturbation
    # FLOOR_FRAC x ε (its true second-order part is FLOOR_FRAC² of the primary one), divided by the primary ε²
    fc, gd, _, _ = vals["f"]
    lfl = 2.0 * (fc - f0 - gd) / vals["p"][2] ** 2 if vals["p"][2] > 0 else float("nan")
    ec = 0.5 * (vals["p"][2] + vals["m"][2])
    lc = (vals["p"][0] + vals["m"][0] - 2.0 * f0) / ec ** 2 if ec > 0 else float("nan")
    rec = {
        "eta_eff": dn, "eps": eps_scales[0] * dn, "eps_half": eps_scales[1] * dn,
        "lam_dir": lp, "eta_lam_dir": dn * lp,
        "lam_dir_half": lh, "lin_rel": abs(lp - lh) / max(abs(lp), 1e-30),
        "lam_dir_central": lc, "eta_lam_dir_central": dn * lc,
        "gdot": gdot, "gdot_fd": (vals["p"][0] - vals["m"][0]) / (2.0 * ec) if ec > 0 else float("nan"),
        "loss": f0, "loss_eps": vals["p"][0], "loss_half": vals["h"][0], "loss_meps": vals["m"][0],
        "lam_floor": lfl, "loss_floor": vals["f"][0],
        "perturb_rel_err": max(vals[k][3] for k in ("p", "h", "m")),
        "n_microbatches": len(mbs),
    }
    if not all(math.isfinite(v) for v in rec.values() if isinstance(v, float)):
        rec["nonfinite"] = True
    return rec

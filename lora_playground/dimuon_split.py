"""DiMuon with merged-step control and a chosen A/B branch split (dimuon-split-lora).

Per LoRA pair (A: r x d_in, B: d_out x r) the DiMuon factor steps dA0, dB0 are formed exactly as the vendored
reference (third_party/dimuon.py: momentum, diagonal conditioners from the old momentum, fp16 Polar Express, each
factor's step Frobenius-normalised to lr * sqrt(r) * (r/32)^0.175). With the pre-step factors A, B the two
first-order branches of the merged step are

    U_A = B dA (the A-branch),   U_B = dB A (the B-branch),   U = U_A + U_B,

and the B-branch energy share is w = ||U_B||_F^2 / (||U_A||_F^2 + ||U_B||_F^2).

split (per pair, applied as factor multipliers s_A, s_B on dA0, dB0):
  per_factor  s_A = s_B = 1 (DiMuon's own relative scaling of dA vs dB).
  balanced    w = 1/2.
  fixed_w     w = the `w` argument.
For balanced / fixed_w the pair's total branch energy E = ||B dA0||^2 + ||dB0 A||^2 is kept and redistributed,
||B dA||^2 = (1-w) E and ||dB A||^2 = w E, so the split changes only the A/B allocation inside each pair, not the
allocation across pairs. A pair with a zero branch (B = 0 at init) keeps s_A = s_B = 1.

step_schedule (optional JSON path, the cw_step_schedule format of optim.CurvatureWhitenLoRA):
  {"stat": "median" | "rss", "steps": [...], "S": [...]}. After the split, one global multiplier m_t rescales every
  pair's (dA, dB) so that the chosen statistic over pairs of ||B dA + dB A||_F equals S(t) (linear interpolation in
  step, clamped at the end; steps before the first entry are left unscaled). S may reach 0 (linear decay to zero).
  Without a schedule, per_factor is DiMuon exactly.

Per step `_last_step_schedule` (logged by train.py as event step_schedule every 100 steps) records the target, the
pre-multiplier median merged norm, m_t, DiMuon's natural median w, the realized median w, median branch norms, and
the median / mean / RSS over pairs of the realized first-order merged norm ||B dA + dB A||_F.
"""
from __future__ import annotations

import json
import math
import statistics

import torch

from .third_party.dimuon import _conditioner, _polar_express

SPLITS = ("per_factor", "balanced", "fixed_w")


def load_step_schedule(path):
    with open(path) as fh:
        sch = json.load(fh)
    if sch.get("stat") not in ("median", "rss"):
        raise ValueError("step_schedule stat must be 'median' or 'rss'")
    st_ = [float(x) for x in sch["steps"]]
    S_ = [float(x) for x in sch["S"]]
    if len(st_) != len(S_) or len(st_) < 1 or any(b <= a for a, b in zip(st_, st_[1:])) or min(S_) < 0:
        raise ValueError("step_schedule needs increasing steps and non-negative S of equal length")
    return sch["stat"], st_, S_


def schedule_target(st_, S_, t):
    """S(t): None before the first entry, linear interpolation inside, clamped at the end."""
    if t < st_[0]:
        return None
    if t >= st_[-1]:
        return S_[-1]
    k = next(k for k in range(1, len(st_)) if st_[k] >= t)
    a = (t - st_[k - 1]) / (st_[k] - st_[k - 1])
    return (1.0 - a) * S_[k - 1] + a * S_[k]


class DimuonSplit(torch.optim.Optimizer):
    def __init__(self, pairs, lr: float = 3e-3, beta1: float = 0.9, precision: str = "fp16", damping: float = 1e-4,
                 momentum_dtype: torch.dtype = torch.bfloat16, split: str = "per_factor", w: float = 0.5,
                 step_schedule: str | None = None):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if not 0.0 < w < 1.0:
            raise ValueError("w must be in (0, 1)")
        self.pairs = [(A, B) for A, B in pairs]
        params = [p for A, B in self.pairs for p in (A, B)]
        super().__init__(params, {"lr": lr})
        # beta1 is an attribute (not a param-group entry) so update_noise's momentum-off variant can zero it.
        self.beta1, self.precision, self.damping, self.momentum_dtype = beta1, precision, damping, momentum_dtype
        self.split, self.w, self.step_schedule = split, w, step_schedule
        self._schedule = load_step_schedule(step_schedule) if step_schedule else None
        self._last_step_schedule = None

    @torch.no_grad()
    def _factor_steps(self, lr):
        """DiMuon's per-factor step for every param (the vendored update, batched over equal shapes).
        Returns {param: step tensor (fp32) or None when the conditioned momentum is zero}."""
        beta1 = self.beta1
        groups = {}
        for p in self.param_groups[0]["params"]:
            groups.setdefault((tuple(p.shape), p.device), []).append(p)
        out = {}
        for _, ps in groups.items():
            gs = torch.stack([torch.zeros_like(p, dtype=torch.float32) if p.grad is None else p.grad.float()
                              for p in ps])
            olds = torch.stack([self.state[p]["momentum"].float() if "momentum" in self.state[p]
                                else torch.zeros_like(gs[0]) for p in ps])
            left = _conditioner(olds, -1, self.damping)
            right = _conditioner(olds, -2, self.damping)
            m_new = beta1 * olds + (1.0 - beta1) * gs
            for p, m in zip(ps, m_new):
                self.state[p]["momentum"] = m.to(self.momentum_dtype).clone()
            inner = left[..., :, None] * m_new * right[..., None, :]
            live = torch.linalg.vector_norm(inner, dim=(-2, -1)) > 0
            if not bool(live.any()):
                for p in ps:
                    out[p] = None
                continue
            d = left[..., :, None] * _polar_express(inner, self.precision) * right[..., None, :]
            rank = min(d.shape[-2], d.shape[-1])
            target = lr * math.sqrt(rank) * (rank / 32) ** 0.175
            dn = torch.linalg.vector_norm(d, dim=(-2, -1), keepdim=True)
            delta = -target * d / dn.clamp_min(torch.finfo(d.dtype).tiny)
            for i, p in enumerate(ps):
                out[p] = delta[i] if bool(live[i]) else None
        return out

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        lr = self.param_groups[0]["lr"]
        st0 = self.state[self.pairs[0][0]]
        st0["step"] = int(st0.get("step", 0)) + 1
        t = st0["step"]
        steps = self._factor_steps(lr)
        recs = []   # per pair: (dA0, dB0, a2, b2, c) as 0-d tensors
        for A, B in self.pairs:
            A32, B32 = A.float(), B.float()
            dA0 = steps[A] if steps[A] is not None else torch.zeros_like(A32)
            dB0 = steps[B] if steps[B] is not None else torch.zeros_like(B32)
            GB, GA = B32.T @ B32, A32 @ A32.T
            a2 = (GB * (dA0 @ dA0.T)).sum().clamp_min(0.0)               # ||B dA0||^2
            b2 = ((dB0.T @ dB0) * GA).sum().clamp_min(0.0)               # ||dB0 A||^2
            c = ((B32.T @ dB0) * (dA0 @ A32.T)).sum()                    # <B dA0, dB0 A>
            recs.append((dA0, dB0, a2, b2, c))
        stats = torch.stack([torch.stack([a2, b2, c]) for _, _, a2, b2, c in recs]).double().cpu()  # one host sync
        a2s, b2s, cs = stats[:, 0], stats[:, 1], stats[:, 2]
        E = a2s + b2s
        w_nat = torch.where(E > 0, b2s / E.clamp_min(1e-300), torch.full_like(E, float("nan")))
        sA = torch.ones_like(E)
        sB = torch.ones_like(E)
        if self.split != "per_factor":
            w = 0.5 if self.split == "balanced" else self.w
            ok = (a2s > 0) & (b2s > 0)
            sA = torch.where(ok, torch.sqrt((1.0 - w) * E / a2s.clamp_min(1e-300)), sA)
            sB = torch.where(ok, torch.sqrt(w * E / b2s.clamp_min(1e-300)), sB)
        n2 = (sA ** 2 * a2s + sB ** 2 * b2s + 2.0 * sA * sB * cs).clamp_min(0.0)
        n = n2.sqrt()
        m, target, cur = 1.0, None, None
        if self._schedule is not None:
            stat, st_, S_ = self._schedule
            target = schedule_target(st_, S_, t)
            if target is not None:
                # statistics.median averages the two middle values for an even pair count, as train.py's
                # merged_step median does (torch.median would return the lower one)
                cur = statistics.median(n.tolist()) if stat == "median" else float(n2.sum().sqrt())
                m = target / max(cur, 1e-30)
        for (A, B), (dA0, dB0, *_), fa, fb in zip(self.pairs, recs, (m * sA).tolist(), (m * sB).tolist()):
            if fa != 0.0:
                A.add_((fa * dA0).to(A.dtype))
            if fb != 0.0:
                B.add_((fb * dB0).to(B.dtype))
        bA = (m * sA * a2s.sqrt())
        bB = (m * sB * b2s.sqrt())
        Ef = bA ** 2 + bB ** 2
        w_real = torch.where(Ef > 0, bB ** 2 / Ef.clamp_min(1e-300), torch.full_like(Ef, float("nan")))
        med = lambda x: float(statistics.median([v for v in x.tolist() if v == v])) if bool((x == x).any()) else None
        self._last_step_schedule = {
            "step": t, "split": self.split, "w_set": (0.5 if self.split == "balanced" else
                                                      self.w if self.split == "fixed_w" else None),
            "target": target, "unscaled": cur, "multiplier": m,
            "w_natural_median": med(w_nat), "w_median": med(w_real),
            "branch_A_median": med(bA), "branch_B_median": med(bB),
            "merged_median": statistics.median((m * n).tolist()),
            "merged_mean": float((m * n).mean()),
            "merged_rss": float(m * n2.sum().sqrt()),
        }
        return loss

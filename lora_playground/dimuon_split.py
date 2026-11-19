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
  balance_w   w_i = clip(1/2 + balance_gain * delta_i, 0.02, 0.98), delta_i = (||A||^2 - ||B||^2)/(||A||^2 + ||B||^2)
              from the current factors: more of the step goes to the smaller factor until ||A||_F = ||B||_F, where
              w = 1/2. DiMuon's own split is close to w = (1 + delta)/2, i.e. balance_gain = 1/2.
For balanced / fixed_w / balance_w the pair's total branch energy E = ||B dA0||^2 + ||dB0 A||^2 is kept and redistributed,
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

SPLITS = ("per_factor", "balanced", "fixed_w", "curv_w", "balance_w")


def _rd_inv(C: torch.Tensor, delta: float = 1e-4) -> torch.Tensor:
    """(C + delta * (tr C / r) I)^{-1} for a PSD r x r C (relative damping; float64 solve)."""
    r = C.shape[-1]
    Cd = C.double()
    lam = delta * Cd.diagonal().sum() / r + 1e-30
    return torch.linalg.inv(Cd + lam * torch.eye(r, dtype=Cd.dtype, device=Cd.device)).float()


def kl_diag_observe(A, B, p, q, gA, gB, delta: float = 1e-4):
    """One coupled KL-diag observation (the kl-diag-polar-lora `product` estimator, CLAUDE.md "What P and Q are"):
    with C_B = B^T P B and C_A = A Q A^T (relative-damped inverses),
        q_hat = (1/r) diag(G_A^T C_B^{-1} G_A)   (d_in),     p_hat = (1/r) diag(G_B C_A^{-1} G_B^T)   (d_out),
    G_A = dL/dA = B^T G (r x d_in), G_B = dL/dB = G A^T (d_out x r). Returns (p_hat, q_hat)."""
    A, B, gA, gB = A.float(), B.float(), gA.float(), gB.float()
    r = A.shape[0]
    CBi = _rd_inv(B.T @ (p[:, None] * B), delta)
    CAi = _rd_inv((A * q[None, :]) @ A.T, delta)
    q_hat = (gA * (CBi @ gA)).sum(0) / r
    p_hat = (gB * (gB @ CAi)).sum(1) / r
    return p_hat, q_hat


def kl_diag_ema_update(st, A, B, gA, gB, beta: float):
    """curv_w's per-pair (P, Q) state update from one observation of the factor gradients (gA, gB), in the dict `st`:
    kl_p / kl_q are bias-corrected EMAs (decay beta) read by kron_curv; kl_mp / kl_mq the raw EMAs started at zero;
    kl_n the observation count. Mixing a ones init into the EMA itself kept P, Q ~uniform for thousands of steps
    (observations are orders of magnitude below 1), so c_A = c_B and w = c_A/(c_A+c_B) sat at 0.5. B = 0 at init gives
    G_A = B^T G = 0 and a singular C_B, so nothing is observed until B is nonzero."""
    if "kl_p" not in st:
        st["kl_p"] = torch.ones(B.shape[0], device=B.device)
        st["kl_q"] = torch.ones(A.shape[1], device=A.device)
        st["kl_mp"] = torch.zeros(B.shape[0], device=B.device)
        st["kl_mq"] = torch.zeros(A.shape[1], device=A.device)
        st["kl_n"] = 0
    if gA is None or gB is None or not bool(B.ne(0).any()):
        return
    ph, qh = kl_diag_observe(A, B, st["kl_p"], st["kl_q"], gA, gB)
    st["kl_mp"].mul_(beta).add_(ph, alpha=1 - beta)
    st["kl_mq"].mul_(beta).add_(qh, alpha=1 - beta)
    st["kl_n"] = int(st["kl_n"]) + 1
    bc = 1.0 - beta ** st["kl_n"]
    for kk, mk in (("kl_p", "kl_mp"), ("kl_q", "kl_mq")):
        v = st[mk] / bc
        st[kk] = v.clamp_min(1e-12 * float(v.mean().clamp_min(1e-30)))


def kron_curv(A, B, dA, dB, p, q):
    """Kronecker-diagonal curvature per unit squared norm of the two branches, c(U) = tr(P U Q U^T)/||U||_F^2:
    returns (c_A, c_B) for U_A = B dA and U_B = dB A (float64 scalars; nan for a zero branch)."""
    A, B, dA, dB = A.double(), B.double(), dA.double(), dB.double()
    sp, sq = p.double().clamp_min(0).sqrt(), q.double().clamp_min(0).sqrt()
    Bp, dAq = sp[:, None] * B, dA * sq[None, :]
    dBp, Aq = sp[:, None] * dB, A * sq[None, :]
    numA = ((Bp.T @ Bp) * (dAq @ dAq.T)).sum()
    numB = ((dBp.T @ dBp) * (Aq @ Aq.T)).sum()
    denA = ((B.T @ B) * (dA @ dA.T)).sum()
    denB = ((dB.T @ dB) * (A @ A.T)).sum()
    nan = torch.tensor(float("nan"), dtype=torch.float64, device=A.device)
    return (numA / denA if denA > 0 else nan), (numB / denB if denB > 0 else nan)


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
                 step_schedule: str | None = None, curv_beta: float = 0.99, curv_w_beta: float = 0.9,
                 curv_warmup: int = 20, balance_gain: float = 1.0, merged_fro: bool = False,
                 lora_scale: float = 1.0):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if not 0.0 < w < 1.0:
            raise ValueError("w must be in (0, 1)")
        if not balance_gain > 0.0:
            raise ValueError("balance_gain must be > 0")
        self.balance_gain = balance_gain
        # merged_fro: optim.merged_fro_step on DiMuon's per-factor directions (unit-Frobenius dA, dB, then one per-pair
        # scalar with ||lora_scale (B dA + dB A)||_F = lr). Replaces DiMuon's rank-scaled per-factor target.
        if merged_fro and (split != "per_factor" or step_schedule):
            raise ValueError("merged_fro needs split='per_factor' and no step_schedule")
        self.merged_fro, self.lora_scale = bool(merged_fro), float(lora_scale)
        self.cw_merged_fro = self.merged_fro   # train.py records config["cw_merged_fro"] from this attribute
        self.merged_fro_floor_hits = self.merged_fro_steps = None
        self.pairs = [(A, B) for A, B in pairs]
        params = [p for A, B in self.pairs for p in (A, B)]
        super().__init__(params, {"lr": lr})
        # beta1 is an attribute (not a param-group entry) so update_noise's momentum-off variant can zero it.
        self.beta1, self.precision, self.damping, self.momentum_dtype = beta1, precision, damping, momentum_dtype
        self.split, self.w, self.step_schedule = split, w, step_schedule
        # curv_w: per pair, Kronecker-diagonal (P, Q) EMA from the factor gradients (kl_diag_observe, beta curv_beta),
        # the branch curvatures c_A, c_B of DiMuon's own step under it (kron_curv), and the equal-loss-noise share
        # w_i = c_A/(c_A + c_B), EMA'd with curv_w_beta. per_factor is used until curv_warmup steps have passed.
        self.curv_beta, self.curv_w_beta, self.curv_warmup = curv_beta, curv_w_beta, curv_warmup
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
        if self.split == "curv_w":
            for A, B in self.pairs:
                kl_diag_ema_update(self.state[A], A, B, A.grad, B.grad, self.curv_beta)
        steps = self._factor_steps(lr)
        if self.merged_fro:
            return self._merged_fro_apply(steps, lr, loss)
        recs = []   # per pair: (dA0, dB0, a2, b2, c) as 0-d tensors
        for A, B in self.pairs:
            A32, B32 = A.float(), B.float()
            dA0 = steps[A] if steps[A] is not None else torch.zeros_like(A32)
            dB0 = steps[B] if steps[B] is not None else torch.zeros_like(B32)
            GB, GA = B32.T @ B32, A32 @ A32.T
            a2 = (GB * (dA0 @ dA0.T)).sum().clamp_min(0.0)               # ||B dA0||^2
            b2 = ((dB0.T @ dB0) * GA).sum().clamp_min(0.0)               # ||dB0 A||^2
            c = ((B32.T @ dB0) * (dA0 @ A32.T)).sum()                    # <B dA0, dB0 A>
            recs.append((dA0, dB0, a2, b2, c, GA.trace(), GB.trace()))  # ||A||_F^2, ||B||_F^2
        stats = torch.stack([torch.stack(list(rec[2:])) for rec in recs]).double().cpu()  # one host sync
        a2s, b2s, cs, nA2, nB2 = stats[:, 0], stats[:, 1], stats[:, 2], stats[:, 3], stats[:, 4]
        delta = (nA2 - nB2) / (nA2 + nB2).clamp_min(1e-300)
        E = a2s + b2s
        w_nat = torch.where(E > 0, b2s / E.clamp_min(1e-300), torch.full_like(E, float("nan")))
        sA = torch.ones_like(E)
        sB = torch.ones_like(E)
        w_curv = None
        if self.split == "curv_w":
            ws = []
            for (A, B), (dA0, dB0, *_) in zip(self.pairs, recs):
                stA = self.state[A]
                cA, cB = kron_curv(A, B, dA0, dB0, stA["kl_p"], stA["kl_q"])
                wi = cA / (cA + cB)
                ws.append(torch.where(torch.isfinite(wi), wi, torch.full_like(wi, float("nan"))))
            w_now = torch.stack(ws).cpu()                                    # one host sync
            prev = self.state[self.pairs[0][0]].get("curv_w_ema")
            prev = None if prev is None else prev.detach().double().cpu()   # load_state_dict moves it to the param
            if prev is None:
                ema = w_now.clone()
            else:
                ema = torch.where(torch.isfinite(w_now), self.curv_w_beta * prev + (1 - self.curv_w_beta) * w_now, prev)
                ema = torch.where(torch.isfinite(prev), ema, w_now)
            self.state[self.pairs[0][0]]["curv_w_ema"] = ema
            if t > self.curv_warmup:
                w_curv = ema.clamp(0.02, 0.98)
        if self.split != "per_factor" and (self.split != "curv_w" or w_curv is not None):
            w = (0.5 if self.split == "balanced" else self.w if self.split == "fixed_w" else
                 (0.5 + self.balance_gain * delta).clamp(0.02, 0.98) if self.split == "balance_w" else w_curv)
            ok = (a2s > 0) & (b2s > 0)
            if self.split == "curv_w":
                ok = ok & torch.isfinite(w_curv)
                w = torch.where(torch.isfinite(w_curv), w_curv, torch.full_like(w_curv, 0.5))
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
                                                      self.w if self.split == "fixed_w" else
                                                      med((0.5 + self.balance_gain * delta).clamp(0.02, 0.98))
                                                      if self.split == "balance_w" else
                                                      med(w_curv) if w_curv is not None else None),
            "target": target, "unscaled": cur, "multiplier": m,
            "w_natural_median": med(w_nat), "w_median": med(w_real), "delta_median": med(delta),
            "branch_A_median": med(bA), "branch_B_median": med(bB),
            "merged_median": statistics.median((m * n).tolist()),
            "merged_mean": float((m * n).mean()),
            "merged_rss": float(m * n2.sum().sqrt()),
        }
        return loss

    @torch.no_grad()
    def _merged_fro_apply(self, steps, lr, loss):
        """Apply optim.merged_fro_step per pair to DiMuon's factor steps (their norm is discarded; only the
        direction is used). A pair whose two factor steps are both None takes no step."""
        from .optim import merged_fro_step
        hits, done = [], []
        for A, B in self.pairs:
            sA, sB = steps[A], steps[B]
            if sA is None and sB is None:
                hits.append(torch.zeros((), dtype=torch.bool, device=A.device)); done.append(0.0)
                continue
            WA = torch.zeros_like(A, dtype=torch.float32) if sA is None else -sA      # merged_fro_step steps along -W
            WB = torch.zeros_like(B, dtype=torch.float32) if sB is None else -sB
            dA, dB, _, hit = merged_fro_step(A.detach()[None], B.detach()[None], WA[None], WB[None], lr,
                                             self.lora_scale)
            A.add_(dA[0].to(A.dtype)); B.add_(dB[0].to(B.dtype))
            hits.append(hit[0]); done.append(1.0)
        h = torch.stack(hits).float()
        d = torch.tensor(done, device=h.device)
        if self.merged_fro_floor_hits is None or self.merged_fro_floor_hits.device != h.device:
            self.merged_fro_floor_hits = torch.zeros_like(h); self.merged_fro_steps = torch.zeros_like(h)
        self.merged_fro_floor_hits += h
        self.merged_fro_steps += d
        return loss

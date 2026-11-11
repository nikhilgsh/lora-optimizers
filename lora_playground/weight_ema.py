"""Exponential moving averages of the trainable (LoRA) parameters, for measuring the noise floor without changing lr.

For each beta, w_bar_n = sum_k beta^(n-k) (1-beta) w_k / (1 - beta^n), started at the first update after construction
(zero-initialised with bias correction, so the average does not over-weight the starting point).

    floor estimate  F_ema(beta) = L(w_n) - L(w_bar_n)

Averaging the factors gives B_bar A_bar, not the average of B A; the difference is the covariance of the factor
fluctuations, second order in the step.
"""
from __future__ import annotations

import torch


class WeightEMA:
    def __init__(self, params, betas):
        self.params = [p for p in params if p.requires_grad]
        self.betas = list(betas)
        self.avg = {b: [torch.zeros_like(p, dtype=torch.float32) for p in self.params] for b in self.betas}
        self.n = 0

    @torch.no_grad()
    def update(self):
        self.n += 1
        for b in self.betas:
            for a, p in zip(self.avg[b], self.params):
                a.mul_(b).add_(p.detach().float(), alpha=1 - b)

    @torch.no_grad()
    def averaged(self, beta):
        """{id(param): bias-corrected average} for one beta (float32 tensors on the parameters' device)."""
        corr = 1 - beta ** self.n
        return {id(p): a / corr for a, p in zip(self.avg[beta], self.params)}

    @torch.no_grad()
    def evaluate(self, eval_fn):
        """{beta: eval_fn() with each parameter set to its bias-corrected average}; parameters are restored."""
        saved = [p.detach().clone() for p in self.params]
        out = {}
        try:
            for b in self.betas:
                corr = 1 - b ** self.n
                for a, p in zip(self.avg[b], self.params):
                    p.copy_((a / corr).to(p.dtype))
                out[b] = eval_fn()
        finally:
            for s, p in zip(saved, self.params):
                p.copy_(s)
        return out

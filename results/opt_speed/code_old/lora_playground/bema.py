"""Bias-corrected EMA (BEMA) of the trainable (LoRA) parameters, an eval-only averaged copy.

Block & Zhang et al. 2025 (arXiv 2508.00180), Algorithm 1 and Fig. 1(d). With theta_0 the parameters at the
end of burn-in, at every update step t (t > tau, (t - tau) % phi == 0):

    beta_t  = (rho + gamma t)^(-kappa),   alpha_t = (rho + gamma t)^(-eta)
    mu_EMA <- (1 - beta_t) mu_EMA + beta_t theta_t          (mu_EMA starts at theta_0)
    mu_hat  = alpha_t (theta_t - theta_0) + mu_EMA

For t <= tau, theta_0 <- theta_t and mu_EMA <- theta_t (no correction before burn-in ends). eta = inf gives
alpha_t = 0, i.e. the plain EMA with the same beta_t schedule. Paper defaults (Table 2): kappa 0.5, eta 0.2,
gamma 1, rho 10, tau 0, phi 400. alpha_t and beta_t are indexed by the step t, not the update count, so phi also
sets the EMA's lag relative to the alpha_t (theta_t - theta_0) correction; phi = 1 overshoots theta_t. The averages
are of A and B separately, as in weight_ema.py.

Never touches the training update: update() reads the parameters, evaluate() swaps the average in and restores
the live values bit-exactly.
"""
from __future__ import annotations

import math

import torch


class BEMA:
    def __init__(self, params, kappa=0.5, eta=0.2, gamma=1.0, rho=10.0, burnin=0, every=1):
        self.params = [p for p in params if p.requires_grad]
        self.kappa, self.eta, self.gamma, self.rho = float(kappa), float(eta), float(gamma), float(rho)
        self.burnin, self.every = int(burnin), int(every)
        if self.every < 1:
            raise ValueError("BEMA every (phi) must be >= 1")
        snap = [p.detach().float().clone() for p in self.params]
        self.theta0 = snap
        self.ema = [s.clone() for s in snap]
        self.hat = [s.clone() for s in snap]
        self.n = 0              # number of BEMA updates applied (after burn-in)
        self.last_t = None      # step of the last update
        self.last_alpha = self.last_beta = None

    def coeffs(self, t):
        x = self.rho + self.gamma * t
        beta = x ** (-self.kappa)
        alpha = 0.0 if math.isinf(self.eta) else x ** (-self.eta)
        return alpha, beta

    @torch.no_grad()
    def update(self, t):
        """Call once after optimizer step t (1-indexed global step)."""
        if t <= self.burnin:
            for z, e, h, p in zip(self.theta0, self.ema, self.hat, self.params):
                v = p.detach().float()
                z.copy_(v); e.copy_(v); h.copy_(v)
            return
        if (t - self.burnin) % self.every != 0:
            return
        alpha, beta = self.coeffs(t)
        for z, e, h, p in zip(self.theta0, self.ema, self.hat, self.params):
            v = p.detach().float()
            e.mul_(1.0 - beta).add_(v, alpha=beta)
            torch.sub(v, z, out=h)
            h.mul_(alpha).add_(e)
        self.n += 1
        self.last_t, self.last_alpha, self.last_beta = t, alpha, beta

    @torch.no_grad()
    def averaged(self):
        """{id(param): mu_hat} (float32, on the parameters' device)."""
        return {id(p): h for h, p in zip(self.hat, self.params)}

    @torch.no_grad()
    def evaluate(self, eval_fn):
        """eval_fn() with every parameter set to mu_hat; the live parameters are restored exactly."""
        saved = [p.detach().clone() for p in self.params]
        try:
            for h, p in zip(self.hat, self.params):
                p.copy_(h.to(p.dtype))
            return eval_fn()
        finally:
            for s, p in zip(saved, self.params):
                p.copy_(s)

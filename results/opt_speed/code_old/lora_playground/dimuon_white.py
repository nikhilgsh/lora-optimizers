"""DiMuon with partner-Gram whitening and balanced merged terms (dimuon-white-lora).

Per LoRA pair (A: r x d_in, B: d_out x r), on top of the vendored DiMuon update (third_party/dimuon.py):
  1. as DiMuon: momentum M <- beta1 M + (1-beta1) grad (stored bf16), diagonal conditioners l, rho from the old
     momentum, D = l * polar(l * M * rho) * rho (fp16 Polar Express);
  2. whitening by the partner factor's Gram, two Newton-Schulz inverse-square-root steps with trace normalisation:
       G_B = B^T B,  kappa = max(tr G_B / r, ||G_B||_F / 3),  Gh = G_B / kappa,
       Y1 = (3I - Gh)/2,  W_B = Y1 (3I - Gh Y1^2)/2,  D~_A = W_B D_A;   symmetrically D~_B = D_B W_A, G_A = A A^T.
     The cap ||G||_F/3 keeps every eigenvalue of Gh below 3, so no direction's weight turns negative.
  3. balanced merged step: A <- A - (tau/sqrt2) D~_A / ||B D~_A||_F,  B <- B - (tau/sqrt2) D~_B / ||D~_B A||_F,
     so the two first-order merged terms B dA and dB A each have Frobenius norm tau/sqrt2 (share w = 1/2) and the
     merged step has Frobenius norm ~tau. tau is the run's lr (a merged-step norm, no rank factor).
     When a factor is still zero (B at init), its partner's term is zero and only the other term is stepped, at
     norm tau.
No state beyond DiMuon's momentum. Extra work per pair: two r x r Grams, two r x r Newton-Schulz evaluations,
two r x r . r x d products and the two term norms.
"""
from __future__ import annotations

import math

import torch

from .third_party.dimuon import _conditioner, _polar_express


def _ns_isqrt(G: torch.Tensor) -> torch.Tensor:
    """Two Newton-Schulz inverse-square-root steps on the trace-normalised Gram, with the eigenvalue cap."""
    r = G.shape[-1]
    I = torch.eye(r, dtype=G.dtype, device=G.device)
    kappa = torch.maximum(G.diagonal().sum() / r, torch.linalg.matrix_norm(G) / 3.0)
    Gh = G / kappa.clamp_min(torch.finfo(G.dtype).tiny)
    Y = 0.5 * (3.0 * I - Gh)
    return 0.5 * Y @ (3.0 * I - Gh @ Y @ Y)


class DimuonWhiten(torch.optim.Optimizer):
    def __init__(self, pairs, lr: float = 0.05, beta1: float = 0.9, precision: str = "fp16", damping: float = 1e-4,
                 momentum_dtype: torch.dtype = torch.bfloat16):
        self.pairs = [(A, B) for A, B in pairs]
        params = [p for A, B in self.pairs for p in (A, B)]
        super().__init__(params, {"lr": lr, "beta1": beta1})
        self.precision, self.damping, self.momentum_dtype = precision, damping, momentum_dtype

    def _direction(self, p, beta1):
        st = self.state[p]
        g = torch.zeros_like(p, dtype=torch.float32) if p.grad is None else p.grad.float()
        old = st["momentum"].float() if "momentum" in st else torch.zeros_like(g)
        left, right = _conditioner(old[None], -1, self.damping)[0], _conditioner(old[None], -2, self.damping)[0]
        m = beta1 * old + (1.0 - beta1) * g
        st["momentum"] = m.to(self.momentum_dtype)
        inner = left[:, None] * m * right[None, :]
        if not bool(torch.linalg.vector_norm(inner) > 0):
            return None
        return left[:, None] * _polar_express(inner[None], self.precision)[0] * right[None, :]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        lr, beta1 = self.param_groups[0]["lr"], self.param_groups[0]["beta1"]
        tiny = torch.finfo(torch.float32).tiny
        for A, B in self.pairs:
            DA, DB = self._direction(A, beta1), self._direction(B, beta1)
            A32, B32 = A.float(), B.float()
            GB, GA = B32.T @ B32, A32 @ A32.T
            nA = nB = None
            if DA is not None and bool(GB.diagonal().sum() > 0):
                DA = _ns_isqrt(GB) @ DA
                nA = torch.sqrt((GB * (DA @ DA.T)).sum().clamp_min(tiny))      # ||B DA||_F
            if DB is not None and bool(GA.diagonal().sum() > 0):
                DB = DB @ _ns_isqrt(GA)
                nB = torch.sqrt((GA * (DB.T @ DB)).sum().clamp_min(tiny))      # ||DB A||_F
            live = [x is not None for x in (nA, nB)]
            share = lr
            if all(live):
                # equal-norm terms whose SUM has Frobenius norm lr: ||B uA + uB A||^2 = 2 + 2c with uA = DA/nA,
                # uB = DB/nB and c = <B uA, uB A> = sum((B^T uB) * (A uA^T)^T), from r x r products only
                c = ((B32.T @ (DB / nB)) * (A32 @ (DA / nA).T).T).sum()
                share = lr / torch.sqrt((2.0 + 2.0 * c).clamp_min(1e-6))
            if nA is not None:
                A.add_((-share * DA / nA).to(A.dtype))
            if nB is not None:
                B.add_((-share * DB / nB).to(B.dtype))
        return loss

"""DiMuon with the Nystrom recipe's msign (dimuon-lora --dimuon_msign gram).

The vendored update (third_party/dimuon.py, run unchanged under the default --dimuon_msign vendored) with one
substitution: the matrix sign of each shape group's conditioned momentum is `optim.msign_gram_shared` (Gram-space
PolarExpress, Frobenius pre-normalization, the recipe's coefficients and restart) at `ns_steps` iterations and
`msign_precision` GEMM operands, instead of `third_party.dimuon._polar_express` (fp16, 5 fixed steps). Conditioners,
momentum (bf16 storage), the per-factor Frobenius target lr*sqrt(r)*(r/32)^0.175 and the update are DiMuon's, run
through the same per-group body the compiled DiMuon step traces (`step_compile._dimuon_group`), so the eager and the
compiled step share one implementation.
"""
from __future__ import annotations

import torch

from .optim import MSIGN_PRECISIONS
from .third_party.dimuon import Dimuon


class DimuonGramMsign(Dimuon):
    def __init__(self, params, lr: float = 1e-3, beta1: float = 0.9, ns_steps: int = 5,
                 msign_precision: str = "fp16", **kwargs):
        super().__init__(params, lr=lr, beta1=beta1, **kwargs)
        if msign_precision not in MSIGN_PRECISIONS:
            raise ValueError(f"msign_precision must be one of {MSIGN_PRECISIONS}, got {msign_precision!r}")
        if int(ns_steps) < 1:
            raise ValueError(f"ns_steps must be >= 1, got {ns_steps!r}")
        if self.grad_clip_norm > 0:
            raise ValueError("DimuonGramMsign supports grad_clip_norm = 0 only (the dimuon-lora setting)")
        self.ns_steps, self.msign_precision = int(ns_steps), str(msign_precision)
        # read by step_compile._dimuon_polar in place of the vendored `precision`
        self.polar_key = f"gram:{self.msign_precision}:{self.ns_steps}"
        if self.msign_precision == "fp16k":     # the Triton kernels' capability, decided here, outside the trace
            from .kernels import triton_dot_ok
            ok = torch.cuda.is_available() and triton_dot_ok(torch.cuda.current_device())
            self.polar_key += ":1" if ok else ":0"

    @torch.no_grad()
    def step(self, closure=None):
        from .step_compile import _dimuon_group, _neg_target
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, beta1 = group["lr"], group["beta1"]
            groups = {}
            for p in group["params"]:
                st = self.state[p]
                if p.grad is None and "momentum" not in st:
                    continue
                if p.dim() != 2:
                    raise ValueError("DimuonGramMsign expects 2-D factors")
                if "momentum" not in st:     # zero old momentum: identity conditioners, as the vendored first step
                    st["momentum"] = torch.zeros_like(p, dtype=self.momentum_dtype)
                groups.setdefault((tuple(p.shape), p.device, p.dtype), []).append(p)
            for (shape, dev, _), ps in groups.items():
                gs = [p.grad if p.grad is not None else torch.zeros_like(p) for p in ps]
                _dimuon_group(ps, gs, [self.state[p]["momentum"] for p in ps],
                              _neg_target(lr, min(shape), len(ps), dev), beta1=beta1, damping=self.damping,
                              precision=self.polar_key, state_dtype=self.state_dtype,
                              momentum_dtype=self.momentum_dtype)
        return loss

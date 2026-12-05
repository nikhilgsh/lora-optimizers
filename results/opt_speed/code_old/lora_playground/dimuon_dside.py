"""DiMuon with the r-side diagonal conditioner set to identity (dimuon-dside-lora).

The vendored reference (third_party/dimuon.py, `Dimuon.step`) forms, per factor M with old momentum M_old,
    left  = (rowE / max rowE + damping)^(-1/4)   (length = M.shape[-2], from row energies, dim=-1)
    right = (colE / max colE + damping)^(-1/4)   (length = M.shape[-1], from column energies, dim=-2)
    D = left * polar(left * M * right) * right,  then ||D||_F rescaled to lr * sqrt(rank) * (rank/32)^0.175.

For a LoRA factor A (r x d_in) the r side is `left`; for B (d_out x r) it is `right`. This ablation replaces the
conditioner whose length equals the LoRA rank r by ones and leaves the d-side conditioner and everything else
untouched. The vendored file is not edited: during `step` the module-level `_conditioner` that `Dimuon.step`
calls is swapped for a wrapper that returns ones on the r side. With `identity_rside=False` the wrapper is
not installed, so the step is the vendored step exactly.

Every factor must have exactly one dimension equal to r (asserted at construction; a factor with d == r would
make the r side ambiguous).
"""
from __future__ import annotations

import torch

from .third_party import dimuon as _dm


def _rside_identity_conditioner(rank: int, counts: dict):
    orig = _dm._conditioner

    def cond(m_old: torch.Tensor, dim: int, damping: float) -> torch.Tensor:
        out = orig(m_old, dim, damping)
        # dim=-1 reduces over columns -> one entry per row (length shape[-2]); dim=-2 -> length shape[-1].
        length = m_old.shape[-2] if dim in (-1, m_old.dim() - 1) else m_old.shape[-1]
        assert out.shape[-1] == length
        if length == rank:
            counts["r"] += out.shape[0]
            return torch.ones_like(out)
        counts["d"] += out.shape[0]
        return out

    return cond


class DimuonDside(_dm.Dimuon):
    def __init__(self, params, lr: float = 1e-3, *, rank: int, identity_rside: bool = True, **kw):
        params = list(params)
        for p in params:
            assert p.dim() == 2, f"DimuonDside expects 2-D LoRA factors, got {tuple(p.shape)}"
            n_r = sum(int(s == rank) for s in p.shape)
            assert n_r == 1, (f"factor {tuple(p.shape)} has {n_r} dims equal to r={rank}; "
                              "the r side must be unambiguous")
        super().__init__(params, lr=lr, **kw)
        self.rank, self.identity_rside = rank, identity_rside

    @torch.no_grad()
    def step(self, closure=None):
        if not self.identity_rside:
            return super().step(closure)
        orig = _dm._conditioner
        counts = {"r": 0, "d": 0}
        _dm._conditioner = _rside_identity_conditioner(self.rank, counts)
        try:
            out = super().step(closure)
        finally:
            _dm._conditioner = orig
        self._steps = getattr(self, "_steps", 0) + 1
        if self._steps == 1:
            # Marker: per step every factor gets one r-side (identity) and one d-side (vendored) conditioner.
            print(f"[dimuon-dside] step 1: r-side identity conditioners={counts['r']} "
                  f"d-side vendored conditioners={counts['d']} rank={self.rank}", flush=True)
            assert counts["r"] == counts["d"] > 0, counts
        return out

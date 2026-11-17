"""DiMuon with a current-B (resp. current-A) r-side whitener (dimuon-rwhite-lora).

Per LoRA pair (A: r x d_in, B: d_out x r) the vendored DiMuon step (third_party/dimuon.py, `Dimuon.step`) is
    D = left * polar(left * M * right) * right,   ||D||_F rescaled to lr * sqrt(r) * (r/32)^0.175,
with left/right the diagonal energy^(-1/4) conditioners of the old momentum. dimuon-dside-lora sets the
conditioner on the r side (A's left, B's right) to ones. This optimizer keeps the d-side conditioner and replaces
the r side by a full r x r whitener built from the CURRENT partner factor, at power 1/2 inside and outside msign
(PoLoRA's product-branch r-side slots):
    A:  D_A = W_B polar(W_B M_A R_A) R_A,      W_B = C_B^{-1/2},   C_B = B^T diag(p) B
    B:  D_B = L_B polar(L_B M_B W_A) W_A,      W_A = C_A^{-1/2},   C_A = A diag(q) A^T
R_A (d_in) and L_B (d_out) are DiMuon's own d-side conditioners; the Frobenius rule is unchanged.

p (d_out), q (d_in) are PoLoRA's coupled KL-diagonal estimates (the kl-diag-polar-lora `product` estimator,
dimuon_split.kl_diag_observe semantics): q_hat = (1/r) diag(G_A^T C_B^{-1} G_A), p_hat = (1/r) diag(G_B C_A^{-1} G_B^T),
bias-corrected EMA with decay curv_beta, ones before the first observation, nothing observed while B = 0. The
r x r inverse square root is PoLoRA's: (C + delta lambda_max(C) I)^{-1/2} by Gram Newton-Schulz (gram_ns_inv_sqrt,
eps_relative); the observation and the whitener share it (both use p, q from the previous step).
A pair whose partner Gram has zero trace (B = 0 at init) uses the identity whitener for that factor.

rside="identity" replaces W by I and is then dimuon-dside-lora exactly (tests/test_dimuon_rwhite.py).

rside="fhm_kl" / "fhm_dm" (dimuon-fhm-lora): the r-side whitener from the stored (old) momentum instead of the partner
factor, W_B = F_A^{-1/2}, F_A = M_A diag(qd)^-1 M_A^T for A and W_A = F_B^{-1/2}, F_B = M_B^T diag(pd)^-1 M_B for B,
qd, pd max-relative damped; fhm_kl takes q, p from the online KL diagonal (offline row rs_fhm_h of
scripts/diag/dimuon_cond_onestep.py, which uses the KL diagonal fits), fhm_dm from DiMuon's momentum energies.
"""
from __future__ import annotations

import math

import torch

from .third_party.dimuon import _conditioner, _polar_express

RSIDES = ("kl_diag", "identity", "fhm_kl", "fhm_dm")


def _inv_sqrt_batched(C: torch.Tensor, delta: float):
    """C (n, r, r) PSD -> (C + delta lambda_max(C) I)^{-1/2} in float32 via the library Gram Newton-Schulz
    (optim.gram_ns_inv_sqrt, eps_relative: PoLoRA's production r x r inverse square root, precond_method=gram_ns).
    A batched float64 eigh cost ~2 s per 112 pairs on GPU, i.e. seconds per step. ok mask = (tr C > 0); rows with
    tr C = 0 (B = 0 at init) get the identity."""
    from .optim import gram_ns_inv_sqrt
    r = C.shape[-1]
    C = C.float()
    ok = C.diagonal(dim1=-2, dim2=-1).sum(-1) > 0
    W = gram_ns_inv_sqrt(C, nsteps=8, eps=delta, eps_relative=True)
    eye = torch.eye(r, dtype=W.dtype, device=W.device).expand_as(W)
    W = torch.where(ok[:, None, None], W, eye)
    return W.float(), ok


class DimuonRWhite(torch.optim.Optimizer):
    def __init__(self, pairs, lr: float = 3e-3, *, rside: str = "kl_diag", beta1: float = 0.9,
                 precision: str = "fp16", damping: float = 1e-4, momentum_dtype: torch.dtype = torch.bfloat16,
                 curv_beta: float = 0.99, delta: float = 1e-4):
        if rside not in RSIDES:
            raise ValueError(f"rside must be one of {RSIDES}")
        self.pairs = [(A, B) for A, B in pairs]
        for A, B in self.pairs:
            assert A.dim() == 2 and B.dim() == 2 and A.shape[0] == B.shape[1], (A.shape, B.shape)
            r = A.shape[0]
            assert A.shape[1] != r and B.shape[0] != r, "r side must be unambiguous (d != r)"
        super().__init__([p for A, B in self.pairs for p in (A, B)], {"lr": lr})
        self.rside, self.beta1, self.precision, self.damping = rside, beta1, precision, damping
        self.momentum_dtype, self.curv_beta, self.delta = momentum_dtype, curv_beta, delta
        # shape groups of pair indices (all A's in a group share a shape, as do all B's)
        groups = {}
        for i, (A, B) in enumerate(self.pairs):
            groups.setdefault((tuple(A.shape), tuple(B.shape), A.device), []).append(i)
        self._groups = list(groups.values())
        self._marker_done = False

    def _mom(self, ps, gs):
        olds = torch.stack([self.state[p]["momentum"].float() if "momentum" in self.state[p]
                            else torch.zeros_like(g) for p, g in zip(ps, gs)])
        return olds

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        lr, beta1 = self.param_groups[0]["lr"], self.beta1
        n_white = 0
        for idxs in self._groups:
            As = [self.pairs[i][0] for i in idxs]
            Bs = [self.pairs[i][1] for i in idxs]
            r = As[0].shape[0]
            gA = torch.stack([torch.zeros_like(p, dtype=torch.float32) if p.grad is None else p.grad.float() for p in As])
            gB = torch.stack([torch.zeros_like(p, dtype=torch.float32) if p.grad is None else p.grad.float() for p in Bs])
            oldA, oldB = self._mom(As, gA), self._mom(Bs, gB)
            # d-side conditioners (vendored): A's right (dim=-2, length d_in), B's left (dim=-1, length d_out)
            RA = _conditioner(oldA, -2, self.damping)
            LB = _conditioner(oldB, -1, self.damping)
            mA = beta1 * oldA + (1.0 - beta1) * gA
            mB = beta1 * oldB + (1.0 - beta1) * gB
            for p, m in zip(As, mA):
                self.state[p]["momentum"] = m.to(self.momentum_dtype).clone()
            for p, m in zip(Bs, mB):
                self.state[p]["momentum"] = m.to(self.momentum_dtype).clone()
            WB = WA = None
            if self.rside in ("kl_diag", "fhm_kl"):
                A32 = torch.stack([p.float() for p in As])
                B32 = torch.stack([p.float() for p in Bs])
                st = [self.state[p] for p in As]
                if "kl_p" not in st[0]:
                    for s, A, B in zip(st, As, Bs):
                        s["kl_p"] = torch.ones(B.shape[0], device=B.device)
                        s["kl_q"] = torch.ones(A.shape[1], device=A.device)
                        s["kl_mp"] = torch.zeros(B.shape[0], device=B.device)
                        s["kl_mq"] = torch.zeros(A.shape[1], device=A.device)
                        s["kl_n"] = torch.zeros((), device=A.device)
                P = torch.stack([s["kl_p"] for s in st])
                Q = torch.stack([s["kl_q"] for s in st])
                CB = B32.mT @ (P[:, :, None] * B32)            # (n, r, r)
                CA = (A32 * Q[:, None, :]) @ A32.mT            # (n, r, r)
                WB, okB = _inv_sqrt_batched(CB, self.delta)    # whitens A's r side
                WA, okA = _inv_sqrt_batched(CA, self.delta)    # whitens B's r side
                if self.rside == "kl_diag":
                    n_white += int(okB.sum()) + int(okA.sum())
                # coupled KL-diag observation (kl_diag_observe), using the same inverse square roots
                obs = okB & okA & (gA.flatten(1).abs().sum(1) > 0) & (gB.flatten(1).abs().sum(1) > 0)
                X = WB @ gA                                     # C_B^{-1/2} G_A
                Y = gB @ WA                                     # G_B C_A^{-1/2}
                qh = (X * X).sum(1) / r
                ph = (Y * Y).sum(2) / r
                b = self.curv_beta
                for j, s in enumerate(st):
                    if not bool(obs[j]):
                        continue
                    s["kl_mp"].mul_(b).add_(ph[j], alpha=1 - b)
                    s["kl_mq"].mul_(b).add_(qh[j], alpha=1 - b)
                    s["kl_n"] = s["kl_n"] + 1
                    bc = 1.0 - b ** float(s["kl_n"])
                    for kk, mk in (("kl_p", "kl_mp"), ("kl_q", "kl_mq")):
                        v = s[mk] / bc
                        s[kk] = v.clamp_min(1e-12 * float(v.mean().clamp_min(1e-30)))
            if self.rside in ("fhm_kl", "fhm_dm"):
                # r side from the STORED (old) momentum, the quantity DiMuon's conditioners read:
                #   F_A = M_A diag(qd)^-1 M_A^T (whitens A's r side), F_B = M_B^T diag(pd)^-1 M_B (B's r side),
                # qd, pd max-relative damped (x / max x + 1e-4): fhm_kl from the KL diagonal p, q (before this step's
                # update), as scripts/diag/dimuon_cond_onestep.py rs_fhm; fhm_dm from DiMuon's own momentum energies.
                if self.rside == "fhm_kl":
                    qraw, praw = Q, P
                else:
                    qraw, praw = oldA.pow(2).sum(-2), oldB.pow(2).sum(-1)
                mrel = lambda x: x / x.amax(-1, keepdim=True).clamp_min(1e-30) + 1e-4
                FA = (oldA / mrel(qraw)[:, None, :]) @ oldA.mT
                FB = oldB.mT @ (oldB / mrel(praw)[:, :, None])
                WB, okB = _inv_sqrt_batched(FA, self.delta)
                WA, okA = _inv_sqrt_batched(FB, self.delta)
                n_white += int(okB.sum()) + int(okA.sum())
            target = lr * math.sqrt(r) * (r / 32) ** 0.175
            for side, ps, m, dcond in (("A", As, mA, RA), ("B", Bs, mB, LB)):
                if side == "A":
                    inner = m * dcond[:, None, :]
                    if WB is not None:
                        inner = WB @ inner
                else:
                    inner = dcond[:, :, None] * m
                    if WA is not None:
                        inner = inner @ WA
                live = torch.linalg.vector_norm(inner, dim=(-2, -1)) > 0
                if not bool(live.any()):
                    continue
                pol = _polar_express(inner, self.precision)
                if side == "A":
                    d = (WB @ pol if WB is not None else pol) * dcond[:, None, :]
                else:
                    d = dcond[:, :, None] * (pol @ WA if WA is not None else pol)
                dn = torch.linalg.vector_norm(d, dim=(-2, -1), keepdim=True)
                delta = -target * d / dn.clamp_min(torch.finfo(d.dtype).tiny)
                for i, p in enumerate(ps):
                    if bool(live[i]):
                        p.add_(delta[i].to(p.dtype))
        if not self._marker_done:
            self._marker_done = True
            print(f"[dimuon-rwhite] step 1: rside={self.rside} whitened factors (tr C > 0)={n_white} "
                  f"of {2 * len(self.pairs)} curv_beta={self.curv_beta} delta={self.delta}", flush=True)
        return loss

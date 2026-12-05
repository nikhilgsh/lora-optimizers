"""Linear teacher-student population shared by the linear toys.

x ~ N(0, Sigma_x), Sigma_x = Qx diag(lam) Qx^T with lam_i ~ i^-xalpha (mean 1);
y = (W0 + D*) x + noise_std eps; the student is W0 + B A, so only E = B A - D* matters and W0 drops out.
D* = Q1 diag(s) Q2^T with s_i ~ i^-alpha, ||D*||_F = dnorm (or teacher_k equal top values plus a power-law tail).
Population excess loss 1/2 tr(E Sigma_x E^T).

The RNG draw order (Q1, Q2, Qx, then whatever the caller draws next) is part of the contract: runs at the same seed
reproduce the instance and trajectory of every earlier run of this toy."""
import math
from dataclasses import dataclass

import torch


@dataclass
class LinearInstance:
    Dst: torch.Tensor   # d x d teacher displacement D*
    lam: torch.Tensor   # d, eigenvalues of Sigma_x (mean 1)
    Qx: torch.Tensor    # d x d eigenvectors of Sigma_x
    Lx: torch.Tensor    # Qx diag(sqrt(lam)): x = Lx z with z ~ N(0, I)
    Sig: torch.Tensor   # Sigma_x

    def loss(self, A, B):
        """Population excess loss per batch entry, A: L x r x d, B: L x d x r."""
        E = B @ A - self.Dst
        return 0.5 * ((E @ self.Sig) * E).sum((1, 2))


def linear_instance(a, rn, dev):
    """Build the instance from args `a` (d, alpha, dnorm, teacher_k, teacher_tail, xalpha, spike, uninformative_top)
    using the draw function rn(*shape) of the caller's generator."""
    d = a.d
    s = torch.arange(1, d + 1, device=dev, dtype=torch.float32) ** (-a.alpha); s = a.dnorm * s / s.norm()
    if getattr(a, "teacher_k", 0):
        # low-rank signal plus a power-law tail: the top teacher_k singular values are equal and carry
        # (1 - teacher_tail) of ||D*||_F^2; the remaining d - k follow i^-alpha and carry teacher_tail of it.
        k = a.teacher_k
        tail = torch.arange(k + 1, d + 1, device=dev, dtype=torch.float32) ** (-a.alpha)
        tail = tail * math.sqrt(a.teacher_tail) / tail.norm() if a.teacher_tail > 0 else tail * 0
        s = a.dnorm * torch.cat([torch.full((k,), math.sqrt((1 - a.teacher_tail) / k), device=dev), tail])
    Q1, _ = torch.linalg.qr(rn(d, d)); Q2, _ = torch.linalg.qr(rn(d, d))
    Dst = (Q1 * s) @ Q2.T
    lam = torch.arange(1, d + 1, device=dev, dtype=torch.float32) ** (-a.xalpha); lam = lam / lam.mean()
    if getattr(a, "spike", 0):
        # set lam_1 / mean(lam) = spike exactly: lam_1 = spike * sum_{i>1} lam_i / (d - spike), then renormalise to mean 1
        lam[0] = a.spike * lam[1:].sum() / (d - a.spike); lam = lam / lam.mean()
    Qx, _ = torch.linalg.qr(rn(d, d))
    Lx = Qx * lam.sqrt()
    Sig = (Qx * lam) @ Qx.T
    if getattr(a, "uninformative_top", 0):
        # teacher carries no signal on Sigma_x's top-k directions: D* <- D* (I - P P^T), P = top-k eigenvectors.
        # Applied after the RNG draws, so the rest of the instance is unchanged.
        P = Qx[:, :a.uninformative_top]
        Dst = Dst - (Dst @ P) @ P.T
    return LinearInstance(Dst, lam, Qx, Lx, Sig)

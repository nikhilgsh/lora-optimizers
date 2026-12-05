"""KFAC-style rank-side (r x r) factors for stacked LoRA pairs.

For a LoRA module y = (W + s B A) x with A (r, d_in), B (d_out, r), s = alpha / r, the per-example rank-space
activation is h = A x and its backpropagated gradient hdot = dL/dh = s Bᵀ delta, delta = dL/dy (per-example loss).
KFAC on the bottleneck gives the two r x r factors of the LoRA factor gradients g_A = E[hdot xᵀ], g_B = s E[delta hᵀ]:

    C_A = E[hdot hdotᵀ] = s² Bᵀ E[delta deltaᵀ] B      (rank side of A)
    C_B = E[h hᵀ]       = A E[x xᵀ] Aᵀ                (rank side of B)

computed from the projections X Aᵀ (n, r) and D B (n, r), never a d x d matrix. E is the mean over the n examples
given. The caller picks delta: the per-example gradient of the data-label loss (empirical Fisher) or of a
model-sampled-label loss (true Fisher). The inverse powers are nlalib.spd.damped_inv_power (trace-relative damping,
so a common scale of delta changes the conditioned direction only by a scalar)."""
import torch
from nlalib.spd import damped_inv_power, psd_condition  # noqa: F401  (re-exported for callers)


def rside_factors(A, B, X, D, scale=1.0):
    """A (p, r, d_in), B (p, d_out, r), X (p, n, d_in) layer inputs, D (p, n, d_out) per-example dL/dy.
    Returns C_A (p, r, r) = s² Bᵀ (DᵀD / n) B and C_B (p, r, r) = A (XᵀX / n) Aᵀ, in float32 (float64 in -> float64)."""
    dt = torch.promote_types(A.dtype, torch.float32)
    A, B, X, D = A.to(dt), B.to(dt), X.to(dt), D.to(dt)
    n = X.shape[-2]
    H = X @ A.transpose(-2, -1)                    # (p, n, r): h per example
    Hd = scale * (D @ B)                           # (p, n, r): hdot per example
    return Hd.transpose(-2, -1) @ Hd / n, H.transpose(-2, -1) @ H / n

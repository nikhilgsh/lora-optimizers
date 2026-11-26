"""Long-run noisy-quadratic simulation of one module side: which d-side metric gives the lowest loss after many steps?

One factor side only (the other factor, the merged A/B coupling and the r-side metric are ignored; r side identity).
Shapes: X, Y = X - X*, gradients and momenta are r x d (B side transposed); H, Σ, Q are d x d.

Model (docs/notes/longrun_quadratic.md):
    L(X) = 1/2 tr((X - X*) H (X - X*)ᵀ),   g_t = Y_t H + ε_t,   rows of ε_t iid N(0, Σ), independent over t,
    Y_0 = ḡ H^-1 (so the mean gradient at the start is ḡ),
    m_t = β m_{t-1} + (1 - β) g_t,   m̂_t = β m_t + (1 - β) g_t   (polon's Nesterov vector, optim.py:4402-4406),
    Δ_t = msign(m̂_t Q^-1/2) Q^-1/2  (Q fixed, as within a refresh window),   u_t = Δ_t / ||Δ_t||_F,
    Y_{t+1} = Y_t - lr_t u_t            (the merged Frobenius rule's unit direction at one scheduled size).
Excess loss E[L(X_t)] - L(X*) = E[1/2 tr(Y_t H Y_tᵀ)], averaged over replicate chains.

Chains are batched as (n_lr, n_chain, r, d); the noise depends only on (seed, chain, step), so every lr of a grid and
every candidate metric run with the same seed see the same noise draws (common random numbers: paired comparisons).
"""
import math

import torch

from lora_playground.metric_oracle import dense_step, lowrank_step, msign, w_apply, wt_apply  # noqa: F401


def msign_ns(X, tol=1e-5, max_iter=80):
    """(X Xᵀ)^-1/2 X for X (..., r, d) by the coupled Newton-Schulz iteration on the r x r Gram, in X's dtype.
    G = X Xᵀ / s (s = ‖G‖_F, so eig ∈ (0, 1]); Y_0 = G, Z_0 = I; P = (3I - Z Y)/2, Y <- Y P, Z <- P Z: Z -> G^-1/2.
    Stops when max |Z Y - I| < tol (iterations ~ log2 cond(G) + a few). Replaces metric_oracle.msign's batched float64
    eigh (17 ms per 256 x 256 matrix on an A6000) in the simulation loop; agreement checked in the tests."""
    G = X @ X.mT
    s = torch.linalg.matrix_norm(G).clamp_min(torch.finfo(X.dtype).tiny)[..., None, None]
    Y = G / s
    I = torch.eye(G.shape[-1], dtype=X.dtype, device=X.device).expand_as(G)
    Z = I.clone()
    for _ in range(max_iter):
        P = 0.5 * (3 * I - Z @ Y)
        Y, Z = Y @ P, P @ Z
        if (Z @ Y - I).abs().amax() < tol:
            break
    return (Z @ X) / s.sqrt()


def lowrank_step_ns(M, ds, U, K):
    return wt_apply(msign_ns(w_apply(M, ds, U, K)), ds, U, K)


def dense_step_ns(M, Tisqrt):
    return msign_ns(M @ Tisqrt) @ Tisqrt


def psd_sqrt(S):
    """Symmetric square root of S with negative eigenvalues clamped at 0."""
    w, V = torch.linalg.eigh(0.5 * (S + S.mT))
    return (V * w.clamp_min(0).sqrt()) @ V.mT


def lr_factor(schedule, t, horizon):
    """Multiplier of the base lr at step t (0-based) of a run of `horizon` steps.
    const: 1. wsd: 1 for t < horizon/2, then linear decay (horizon - t) / (horizon/2) (last step 2/horizon > 0)."""
    if schedule == "const":
        return 1.0
    if schedule == "wsd":
        half = horizon / 2
        return 1.0 if t < half else (horizon - t) / half
    raise ValueError(f"schedule must be const / wsd, got {schedule!r}")


def excess_loss(Y, H):
    """1/2 tr(Y H Yᵀ) per leading index of Y (..., r, d)."""
    return 0.5 * ((Y @ H) * Y).sum((-2, -1))


def make_start(H, gbar):
    """Y_0 = ḡ H^-1 (H SPD): the start whose mean gradient is ḡ."""
    return torch.linalg.solve(H, gbar.mT).mT


def simulate(step_fn, H, Y0, Sh, lrs, n_chains, horizon, evals, beta=0.9, nesterov=True, schedule="const", seed=0,
             trace_every=0):
    """Run n_chains replicate chains for every lr in lrs (tensor (n_lr,)) for `horizon` steps.

    step_fn: maps momenta (B, r, d) to step directions (B, r, d) (any scale; normalized here).
    Sh: Σ^1/2 (d x d), or None for noise-free gradients.
    evals: steps (1..horizon) after which the excess loss is recorded.
    Returns dict(excess={t: (n_lr, n_chain)}, trace=(n_trace, n_lr) chain-mean excess every trace_every steps,
    trace_steps, L0)."""
    dev, dt = Y0.device, Y0.dtype
    r, d = Y0.shape
    lrs = torch.as_tensor(lrs, dtype=dt, device=dev)
    nl = lrs.numel()
    gen = torch.Generator(device=dev).manual_seed(seed)
    Y = Y0.expand(nl, n_chains, r, d).clone()
    m = torch.zeros_like(Y)
    evals = sorted(set(int(e) for e in evals))
    assert evals and evals[-1] <= horizon and evals[0] >= 1
    out, trace, tsteps = {}, [], []
    for t in range(horizon):
        g = Y @ H
        if Sh is not None:
            eps = torch.randn(n_chains, r, d, dtype=dt, device=dev, generator=gen) @ Sh
            g = g + eps
        m.mul_(beta).add_(g, alpha=1 - beta)
        mh = m * beta + g * (1 - beta) if nesterov else m
        D = step_fn(mh.reshape(-1, r, d)).reshape(nl, n_chains, r, d)
        u = D / D.norm(dim=(-2, -1), keepdim=True).clamp_min(torch.finfo(dt).tiny)
        Y.sub_(u * (lrs * lr_factor(schedule, t, horizon))[:, None, None, None])
        if t + 1 in evals:
            out[t + 1] = excess_loss(Y, H)
        if trace_every and (t + 1) % trace_every == 0:
            trace.append(excess_loss(Y, H).mean(1))
            tsteps.append(t + 1)
    return dict(excess=out, trace=torch.stack(trace) if trace else None, trace_steps=tsteps,
                L0=excess_loss(Y0, H).item())


def tune(step_fn, H, Y0, Sh, lrs, n_chains, horizon, evals, schedule="const", seed=0, max_extend=6, factor=2 ** 0.5,
         chunk=None, refine=(), **kw):
    """Grid over lr (sorted ascending), extended by one point at an edge (factor apart) while any eval's best lr sits
    on that edge (at most max_extend extensions per side). Every lr is run with the same seed (paired chains).
    chunk: max lrs per simulate call (memory). refine: factors f (e.g. (2 ** 0.25, 2 ** 0.125)); after bracketing,
    lrs best * f and best / f are added for each eval, one factor after the other. Returns dict(lrs, excess {t: (n_lr, n_chain)}, best {t: dict}).
    best[t] = dict(lr, mean, se, idx, interior) with mean/se over chains of the excess at the best lr."""
    lrs = sorted(float(x) for x in lrs)
    res = {}

    def run(new):
        new = [x for x in new if x not in res]
        step = chunk or len(new)
        for i in range(0, len(new), step):
            part = new[i:i + step]
            o = simulate(step_fn, H, Y0, Sh, torch.tensor(part), n_chains, horizon, evals, schedule=schedule, seed=seed,
                         **kw)
            for j, x in enumerate(part):
                res[x] = {t: o["excess"][t][j].detach().cpu() for t in o["excess"]}

    run(lrs)
    ext = {"lo": 0, "hi": 0}
    while True:
        grid = sorted(res)
        means = {t: torch.stack([res[x][t].mean() for x in grid]) for t in evals}
        lo = any(means[t].argmin().item() == 0 for t in evals)
        hi = any(means[t].argmin().item() == len(grid) - 1 for t in evals)
        add = []
        if lo and ext["lo"] < max_extend:
            add.append(grid[0] / factor)
            ext["lo"] += 1
        if hi and ext["hi"] < max_extend:
            add.append(grid[-1] * factor)
            ext["hi"] += 1
        if not add:
            break
        run(add)
    for f in refine:                      # halve the spacing around each eval's best lr (after bracketing)
        grid = sorted(res)
        add = set()
        for t in evals:
            x = grid[torch.stack([res[y][t].mean() for y in grid]).argmin().item()]
            add.update((x * f, x / f))
        run(sorted(add))
    grid = sorted(res)
    best = {}
    for t in evals:
        E = torch.stack([res[x][t] for x in grid])                   # (n_lr, n_chain)
        i = E.mean(1).argmin().item()
        se = (E[i].std() / math.sqrt(E.shape[1])).item() if E.shape[1] > 1 else 0.0
        best[t] = dict(lr=grid[i], mean=E[i].mean().item(), se=se, idx=i,
                       interior=0 < i < len(grid) - 1)
    return dict(lrs=grid, excess={t: torch.stack([res[x][t] for x in grid]) for t in evals}, best=best)


def onestep_decrease(steps, g, H):
    """Greedy one-step expected loss decrease at the best scale of the unit-Frobenius direction (loss_closeness.py):
    (E <g, u>)₊² / (2 E ||u||²_H), u = step / ||step||_F, over the leading index of steps (L, r, d)."""
    u = steps / steps.norm(dim=(-2, -1), keepdim=True)
    num = (u * g).sum((-2, -1)).mean()
    den = ((u @ H) * u).sum((-2, -1)).mean()
    return (num.clamp_min(0) ** 2 / (2 * den)).item()


def candidate_rules(forms, Tisqrt, ns=False):
    """{name: step_fn} for metric_oracle.candidate_forms' (ds, U, K) forms plus 'dense' (msign(M T^-1/2) T^-1/2).
    ns: msign by Newton-Schulz (msign_ns) instead of metric_oracle's float64 eigh."""
    lo, de = (lowrank_step_ns, dense_step_ns) if ns else (lowrank_step, dense_step)
    rules = {n: (lambda M, f=f: lo(M, *f)) for n, f in forms.items()}
    rules["dense"] = lambda M: de(M, Tisqrt)
    return rules


def spearman(x, y):
    rx = torch.tensor(x, dtype=torch.float64).argsort().argsort().double()
    ry = torch.tensor(y, dtype=torch.float64).argsort().argsort().double()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return (rx * ry).sum().item() / (rx.norm() * ry.norm()).item()

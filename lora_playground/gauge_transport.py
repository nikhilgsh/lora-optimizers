"""Gauge (reparametrization) motion of LoRA factors and transport of factor-gradient statistics.

Convention (PEFT): A: (..., r, d_in), B: (..., d_out, r), adapter W = s * B A (s = alpha/r drops out of everything here).

Gauge group. For an invertible r x r matrix S = I + X, (A, B) -> (S A, B S^-1) leaves B A unchanged exactly; to first
order in X this is (A + X A, B - B X).

Gauge component of a factor displacement (dA, dB): the least-squares X minimizing
    ||dA - X A||_F^2 + ||dB + B X||_F^2,
whose normal equation is the Sylvester equation
    X M + N X = R,   M = A Aᵀ, N = Bᵀ B, R = dA Aᵀ - Bᵀ dB.
`gauge_component` solves it exactly by eigendecomposing M and N (Y_ij = (Q_Nᵀ R Q_M)_ij / (mu_i + lambda_j));
`gauge_component_cg` solves it by batched conjugate gradients (the operator X -> X M + N X is symmetric positive
definite in the Frobenius inner product whenever M is PD), which avoids 2 eigh per pair per step in training.
The gauge share of the step is ||(X A, -B X)||_F / ||(dA, dB)||_F (in [0, 1]: (X A, -B X) is an orthogonal projection
of (dA, dB) onto the tangent space of the gauge orbit).

Transport. With G = dL/dW (unchanged because W is unchanged), G_A = s Bᵀ G and G_B = s G Aᵀ. At the new
parametrization (S A, B S^-1):
    G_A' = s S^-ᵀ Bᵀ G = S^-ᵀ G_A,        G_B' = s G Aᵀ Sᵀ = G_B Sᵀ.
These are exact for any loss of B A (tests/test_gauge_transport.py checks them by finite differences). Consequently:
    momentum of A:  m_A -> S^-ᵀ m_A;   momentum of B: m_B -> m_B Sᵀ.
    second moments: column j of G_A (an r-vector) maps g -> S^-ᵀ g, so its r x r covariance C -> S^-ᵀ C S^-1;
                    row i of G_B maps (as a column r-vector) b -> S b, so C -> S C Sᵀ.
An elementwise (diagonal) second moment v cannot be transported exactly from v alone; `GaugeTrackers` therefore keeps
the per-column (A) / per-row (B) r x r covariances and reads the transported diagonal off them (toy sizes only).

Proper scores at a frozen state (fresh gradients g' drawn at that state):
    mean score       D_m = E[||g' - m||^2 - ||g' - m~||^2]                         (> 0: transported m~ predicts better)
    second-moment    S2(v; g) = sum_i (log v_i + g_i^2 / v_i), D_V = E[S2(v; g') - S2(v~; g')]   (> 0: v~ better)
"""
from __future__ import annotations

import math

import torch


# ------------------------------------------------------------------ gauge component

def sylvester_rhs(A, B, dA, dB):
    """M = A Aᵀ, N = Bᵀ B, R = dA Aᵀ - Bᵀ dB (batched, input dtype)."""
    return A @ A.mT, B.mT @ B, dA @ A.mT - B.mT @ dB


def solve_gauge_sylvester(M, N, R):
    """Exact X with X M + N X = R for symmetric PSD M, N with M + N-spectra sums > 0 (batched, eigh)."""
    lam, QM = torch.linalg.eigh(0.5 * (M + M.mT))
    mu, QN = torch.linalg.eigh(0.5 * (N + N.mT))
    Y = (QN.mT @ R @ QM) / (mu[..., :, None] + lam[..., None, :])
    return QN @ Y @ QM.mT


def gauge_component(A, B, dA, dB, dtype=torch.float64):
    """Least-squares gauge component X (..., r, r) of the displacement (dA, dB) at (A, B); exact (eigh), in `dtype`."""
    A, B, dA, dB = (t.to(dtype) for t in (A, B, dA, dB))
    return solve_gauge_sylvester(*sylvester_rhs(A, B, dA, dB))


def solve_gauge_cg(M, N, R, iters=100, tol=1e-6):
    """Batched Jacobi-preconditioned CG for X M + N X = R. Returns (X, rel_residual (...,)). R = 0 gives X = 0."""
    op = lambda X: X @ M + N @ X
    tiny = torch.finfo(R.dtype).tiny
    sdiv = lambda a, b: torch.where(b > tiny, a / b.clamp_min(tiny), torch.zeros_like(a))
    dinv = 1.0 / (torch.diagonal(N, dim1=-2, dim2=-1)[..., :, None]
                  + torch.diagonal(M, dim1=-2, dim2=-1)[..., None, :]).clamp_min(tiny)
    dot = lambda U, V: (U * V).sum((-2, -1), keepdim=True)
    X = R * dinv
    res = R - op(X)
    z = res * dinv
    p = z.clone()
    rz = dot(res, z)
    rnorm0 = R.flatten(-2).norm(dim=-1)
    for _ in range(iters):
        Ap = op(p)
        alpha = sdiv(rz, dot(p, Ap))
        X = X + alpha * p
        res = res - alpha * Ap
        rel = sdiv(res.flatten(-2).norm(dim=-1), rnorm0)
        if bool((rel < tol).all()):
            break
        z = res * dinv
        rz_new = dot(res, z)
        p = z + sdiv(rz_new, rz) * p
        rz = rz_new
    rel = sdiv((R - op(X)).flatten(-2).norm(dim=-1), rnorm0)
    return X, rel


def gauge_share(A, B, dA, dB, X):
    """||(X A, -B X)||_F / ||(dA, dB)||_F per batch element."""
    num = (X @ A).square().sum((-2, -1)) + (B @ X).square().sum((-2, -1))
    den = dA.square().sum((-2, -1)) + dB.square().sum((-2, -1))
    return (num / den.clamp_min(1e-300)).sqrt()


# ------------------------------------------------------------------ group action and transport

def _eye_like(X):
    return torch.eye(X.shape[-1], dtype=X.dtype, device=X.device).expand_as(X)


def apply_gauge(A, B, X):
    """Exact group action (A, B) -> ((I+X) A, B (I+X)^-1); B A is unchanged."""
    S = _eye_like(X) + X
    return S @ A, torch.linalg.solve(S.mT, B.mT).mT


def transport_grad_A(G_A, X):
    """G_A -> (I+X)^-ᵀ G_A."""
    return torch.linalg.solve((_eye_like(X) + X).mT, G_A)


def transport_grad_B(G_B, X):
    """G_B -> G_B (I+X)ᵀ."""
    return G_B @ (_eye_like(X) + X).mT


def transport_cov_A(C, X):
    """Per-column covariances of G_A, C: (..., d_in, r, r) -> T C Tᵀ with T = (I+X)^-ᵀ."""
    T = torch.linalg.inv(_eye_like(X) + X).mT.unsqueeze(-3)
    return T @ C @ T.mT


def transport_cov_B(C, X):
    """Per-row covariances of G_B, C: (..., d_out, r, r) -> S C Sᵀ with S = I + X."""
    S = (_eye_like(X) + X).unsqueeze(-3)
    return S @ C @ S.mT


def transport_gram_A(C, X):
    """r x r Gram of G_A (E[G_A G_Aᵀ]) -> T C Tᵀ with T = (I+X)^-ᵀ (exact: G_A -> T G_A)."""
    T = torch.linalg.inv(_eye_like(X) + X).mT
    return T @ C @ T.mT


def transport_gram_B(C, X):
    """r x r Gram of G_B (E[G_Bᵀ G_B]) -> S C Sᵀ with S = I + X (exact: G_B -> G_B Sᵀ)."""
    S = _eye_like(X) + X
    return S @ C @ S.mT


def gram_score(C, G, side):
    """Gaussian proper score of the r x r Gram tracker C for a fresh factor gradient G (lower is better):
    side 'A' (G: ..., r, d_in, columns g_j ~ N(0, C)):  d_in logdet C + tr(C^-1 G Gᵀ);
    side 'B' (G: ..., d_out, r, rows ~ N(0, C)):        d_out logdet C + tr(C^-1 Gᵀ G).
    C here is the per-column (per-row) covariance, i.e. EMA[G Gᵀ]/d_in (EMA[Gᵀ G]/d_out)."""
    n = G.shape[-1] if side == "A" else G.shape[-2]
    return gram_score_from_outer(C, G @ G.mT if side == "A" else G.mT @ G, n)


def gram_score_from_outer(C, S, n):
    """n logdet C + tr(C^-1 S) (S = the fresh gradient's r x r outer product, n = columns / rows).
    Computed in float64. C must be PD: pass it through `ridge_gram` first (an EMA Gram tracker is generally
    ill-conditioned and, formed in fp32, can be numerically indefinite). Falls back to an eigendecomposition with
    eigenvalues floored at 1e-12 * max if the Cholesky still fails."""
    C, S = C.double(), S.double()
    L, info = torch.linalg.cholesky_ex(C)
    if bool((info > 0).any()):
        lam, Q = torch.linalg.eigh(0.5 * (C + C.mT))
        lam = lam.clamp_min(1e-12 * lam.amax(-1, keepdim=True).clamp_min(1e-300))
        logdet = lam.log().sum(-1)
        quad = (torch.diagonal(Q.mT @ S @ Q, dim1=-2, dim2=-1) / lam).sum(-1)
        return n * logdet + quad
    logdet = 2 * torch.diagonal(L, dim1=-2, dim2=-1).log().sum(-1)
    return n * logdet + torch.diagonal(torch.cholesky_solve(S, L), dim1=-2, dim2=-1).sum(-1)


def ridge_gram(C, delta=1e-3):
    """Symmetrize and add delta * tr(C)/r * I (float64). The same delta goes on the raw and the transported
    tracker, so the ridge is part of the forecast being scored, identically for both."""
    C = C.double()
    r = C.shape[-1]
    C = 0.5 * (C + C.mT)
    tr = torch.diagonal(C, dim1=-2, dim2=-1).sum(-1)
    return C + (delta * tr / r)[..., None, None] * torch.eye(r, dtype=C.dtype, device=C.device)


# ------------------------------------------------------------------ trackers and scores

class GaugeTrackers:
    """Raw and transported EMA trackers of the factor gradients along one trajectory (batched over a leading dim).

    m_* : momentum m <- b1 m + (1-b1) g          (raw: never transported; tr: transported by every measured gauge X)
    v_* : diagonal second moment v <- b2 v + (1-b2) g^2 (raw); transported diag read off the r x r covariances.
    Call order per step: update(gA, gB) with gradients at the current state, then the optimizer moves the state,
    then transport(X) with the gauge component of that move (so the stats are in the new state's frame)."""

    def __init__(self, A, B, beta1=0.9, beta2=0.99):
        self.b1, self.b2 = beta1, beta2
        z = lambda t: torch.zeros_like(t)
        r = A.shape[-2]
        self.mA_raw, self.mA_tr, self.vA_raw = z(A), z(A), z(A)
        self.mB_raw, self.mB_tr, self.vB_raw = z(B), z(B), z(B)
        self.CA = A.new_zeros(*A.shape[:-2], A.shape[-1], r, r)   # per column of G_A
        self.CB = B.new_zeros(*B.shape[:-2], B.shape[-2], r, r)   # per row of G_B
        # r x r Gram trackers (PoLoRA-like curvature state), per-column / per-row normalised, raw and transported
        self.GA_raw, self.GA_tr = A.new_zeros(*A.shape[:-2], r, r), A.new_zeros(*A.shape[:-2], r, r)
        self.GB_raw, self.GB_tr = A.new_zeros(*A.shape[:-2], r, r), A.new_zeros(*A.shape[:-2], r, r)

    def update(self, gA, gB):
        b1, b2 = self.b1, self.b2
        for name, g in (("mA_raw", gA), ("mA_tr", gA), ("mB_raw", gB), ("mB_tr", gB)):
            setattr(self, name, b1 * getattr(self, name) + (1 - b1) * g)
        self.vA_raw = b2 * self.vA_raw + (1 - b2) * gA * gA
        self.vB_raw = b2 * self.vB_raw + (1 - b2) * gB * gB
        cA = gA.mT.unsqueeze(-1)                       # (..., d_in, r, 1)
        cB = gB.unsqueeze(-1)                          # (..., d_out, r, 1)
        self.CA = b2 * self.CA + (1 - b2) * (cA @ cA.mT)
        self.CB = b2 * self.CB + (1 - b2) * (cB @ cB.mT)
        gramA, gramB = gA @ gA.mT / gA.shape[-1], gB.mT @ gB / gB.shape[-2]
        self.GA_raw = b2 * self.GA_raw + (1 - b2) * gramA
        self.GA_tr = b2 * self.GA_tr + (1 - b2) * gramA
        self.GB_raw = b2 * self.GB_raw + (1 - b2) * gramB
        self.GB_tr = b2 * self.GB_tr + (1 - b2) * gramB

    def transport(self, X):
        self.mA_tr = transport_grad_A(self.mA_tr, X)
        self.mB_tr = transport_grad_B(self.mB_tr, X)
        self.CA = transport_cov_A(self.CA, X)
        self.CB = transport_cov_B(self.CB, X)
        self.GA_tr = transport_gram_A(self.GA_tr, X)
        self.GB_tr = transport_gram_B(self.GB_tr, X)

    @property
    def vA_tr(self):
        return torch.diagonal(self.CA, dim1=-2, dim2=-1).mT        # (..., r, d_in)

    @property
    def vB_tr(self):
        return torch.diagonal(self.CB, dim1=-2, dim2=-1)           # (..., d_out, r)


def mean_score(gs, m_raw, m_tr):
    """D_m per batch element: mean over fresh draws gs (K, ...) of ||g - m_raw||^2 - ||g - m_tr||^2."""
    dims = tuple(range(-2, 0))
    return ((gs - m_raw).square().sum(dims) - (gs - m_tr).square().sum(dims)).mean(0)


def s2_score(v, g, eps=0.0):
    """S2(v; g) = sum_i (log v_i + g_i^2 / v_i) over the last two dims."""
    v = v + eps
    return (v.log() + g * g / v).sum((-2, -1))


def second_moment_score(gs, v_raw, v_tr, eps=0.0):
    """D_V per batch element: mean over fresh draws gs (K, ...) of S2(v_raw; g) - S2(v_tr; g)."""
    return (s2_score(v_raw, gs, eps) - s2_score(v_tr, gs, eps)).mean(0)


# ------------------------------------------------------------------ drift accumulation

class GaugeDriftLog:
    """Accumulated gauge drift of a batch of pairs (X: (P, r, r)), on the device of X.

    ema[b]  : D_b <- b (D_b + X_t) = sum_u b^(t-u+1) X_u. This is the first-order frame error of an EMA tracker with
              weights (1-b) b^(t-s): the tracker's term from step s is off by sum_{u=s+1..t} X_u, and summing those
              offsets with the tracker's weights gives D_b.
    win[W]  : sum of the last W gauge components. W = `short` exactly (ring buffer); W = `short * blocks` from a ring
              of `blocks` block sums (exact on steps divisible by `short`, else None).
    Norms reported are ||.||_F / sqrt(r) (RMS singular value, rank-comparable) and, when `spectral`, ||.||_2."""

    def __init__(self, n_pairs, r, device, dtype=torch.float32, betas=(0.9, 0.99), short=10, blocks=10):
        self.r, self.short, self.blocks = r, short, blocks
        self.ema = {b: torch.zeros(n_pairs, r, r, device=device, dtype=dtype) for b in betas}
        self.ring = torch.zeros(short, n_pairs, r, r, device=device, dtype=dtype)
        self.bring = torch.zeros(blocks, n_pairs, r, r, device=device, dtype=dtype)
        self.block = torch.zeros(n_pairs, r, r, device=device, dtype=dtype)
        self.t = 0

    def update(self, X):
        X = X.to(self.ring.dtype)
        for b in self.ema:
            self.ema[b].add_(X).mul_(b)
        self.ring[self.t % self.short].copy_(X)
        self.block.add_(X)
        self.t += 1
        if self.t % self.short == 0:
            self.bring[(self.t // self.short - 1) % self.blocks].copy_(self.block)
            self.block.zero_()

    def rms(self, M):
        return M.flatten(-2).norm(dim=-1) / math.sqrt(self.r)

    def window(self, long=False):
        if not long:
            return self.ring.sum(0)
        if self.t % self.short:
            return None
        return self.bring.sum(0)


# ------------------------------------------------------------------ training-loop recorder

class TrainGaugeRecorder:
    """Per-step gauge diagnostics of all LoRA pairs during training (train.py --gauge_log_out).

    pre(pairs) before the optimizer step snapshots (A, B); post(pairs, step) measures the displacement, solves for X
    per pair (batched CG, fp32, Jacobi-preconditioned; residual recorded), and accumulates GaugeDriftLog windows.
    Arrays (steps x pairs, float32): xF (||X||_F/sqrt r), step_norm (||(dA, dB)||_F), share (gauge share),
    ema_0.9 / ema_0.99 (||D_b||_F/sqrt r), win10 (||sum last 10 X||_F/sqrt r), win100 (every 10th step, NaN between),
    ema_0.9_spec / ema_0.99_spec / win10_spec / win100_spec (||.||_2, every 10th step), cg_rel (CG relative residual)."""

    def __init__(self, n_pairs, r, device, cg_iters=200, cg_tol=1e-5, spec_every=10, track=True,
                 beta1=0.9, beta2=0.99):
        self.drift = GaugeDriftLog(n_pairs, r, device, dtype=torch.float32, betas=(beta1, beta2), short=10, blocks=10)
        self.cg_iters, self.cg_tol, self.spec_every = cg_iters, cg_tol, spec_every
        self.b1, self.b2, self.track = beta1, beta2, track
        self.rows, self.pre_snap, self.state = [], None, None
        self.save_path, self.save_names, self.save_every = None, None, 100

    def autosave(self, path, names=None, every=100):
        """Write the drift logs to `path` every `every` steps during the run (so a later crash loses nothing)."""
        self.save_path, self.save_names, self.save_every = path, names, every

    @torch.no_grad()
    def _update_trackers(self, pairs):
        """Raw and transported momentum (beta1) and r x r Gram trackers (beta2) from the step's factor gradients
        (p.grad, computed at the pre-step state; same order as GaugeTrackers: update, then transport)."""
        gs = [(A.grad.detach().float(), B.grad.detach().float()) for A, B in pairs]
        if self.state is None:
            r = gs[0][0].shape[0]
            dev = gs[0][0].device
            self.state = {"mA_raw": [torch.zeros_like(a) for a, _ in gs], "mA_tr": [torch.zeros_like(a) for a, _ in gs],
                          "mB_raw": [torch.zeros_like(b) for _, b in gs], "mB_tr": [torch.zeros_like(b) for _, b in gs]}
            for k in ("GA_raw", "GA_tr", "GB_raw", "GB_tr"):
                self.state[k] = torch.zeros(len(gs), r, r, device=dev)
        st, b1, b2 = self.state, self.b1, self.b2
        for i, (gA, gB) in enumerate(gs):
            for k, g in (("mA_raw", gA), ("mA_tr", gA), ("mB_raw", gB), ("mB_tr", gB)):
                st[k][i].mul_(b1).add_(g, alpha=1 - b1)
        gramA = torch.stack([gA @ gA.T / gA.shape[1] for gA, _ in gs])
        gramB = torch.stack([gB.T @ gB / gB.shape[0] for _, gB in gs])
        for k, g in (("GA_raw", gramA), ("GA_tr", gramA), ("GB_raw", gramB), ("GB_tr", gramB)):
            st[k].mul_(b2).add_(g, alpha=1 - b2)

    @torch.no_grad()
    def _transport_trackers(self, X):
        st = self.state
        S = _eye_like(X) + X
        T = torch.linalg.inv(S).mT                                  # A side: G_A -> T G_A
        for i in range(X.shape[0]):
            st["mA_tr"][i] = T[i] @ st["mA_tr"][i]
            st["mB_tr"][i] = st["mB_tr"][i] @ S[i].T
        st["GA_tr"] = T @ st["GA_tr"] @ T.mT
        st["GB_tr"] = S @ st["GB_tr"] @ S.mT

    @torch.no_grad()
    def score(self, pairs, grad_fn, K, gram_ridge=1e-3):
        """Fresh-gradient proper scores at the current (frozen) state: K calls of grad_fn() each leave a fresh
        minibatch gradient in p.grad. Returns per-pair means and per-draw totals (numpy):
        D_m = ||g - m_raw||^2 - ||g - m_tr||^2 (A + B), err_tr = ||g - m_tr||^2, msq = ||m_tr||^2,
        D_C = Gram score(raw) - Gram score(tr) (A + B), n_ent = entries of (A, B); frame errors fe_m, fe_C."""
        st = self.state
        P = len(pairs)
        r = st["GA_raw"].shape[-1]
        eye = torch.eye(r, device=st["GA_raw"].device)
        Cs = {k: ridge_gram(st[k], gram_ridge) for k in ("GA_raw", "GA_tr", "GB_raw", "GB_tr")}
        acc = {k: torch.zeros(P, device=eye.device, dtype=torch.float64) for k in ("D_m", "err_tr", "D_C")}
        per_draw = {"D_m": [], "D_C": [], "err_tr": []}
        for _ in range(K):
            with torch.enable_grad():
                grad_fn()
            gs = [(A.grad.detach().float(), B.grad.detach().float()) for A, B in pairs]
            dm = torch.stack([((gA - st["mA_raw"][i]).square().sum() - (gA - st["mA_tr"][i]).square().sum()
                               + (gB - st["mB_raw"][i]).square().sum() - (gB - st["mB_tr"][i]).square().sum())
                              for i, (gA, gB) in enumerate(gs)]).double()
            et = torch.stack([(gA - st["mA_tr"][i]).square().sum() + (gB - st["mB_tr"][i]).square().sum()
                              for i, (gA, gB) in enumerate(gs)]).double()
            SA = torch.stack([gA @ gA.T for gA, _ in gs]); SB = torch.stack([gB.T @ gB for _, gB in gs])
            nA = torch.tensor([gA.shape[1] for gA, _ in gs], device=eye.device, dtype=torch.float32)
            nB = torch.tensor([gB.shape[0] for _, gB in gs], device=eye.device, dtype=torch.float32)
            dc = (gram_score_from_outer(Cs["GA_raw"], SA, nA) - gram_score_from_outer(Cs["GA_tr"], SA, nA)
                  + gram_score_from_outer(Cs["GB_raw"], SB, nB) - gram_score_from_outer(Cs["GB_tr"], SB, nB)).double()
            for k, v in (("D_m", dm), ("err_tr", et), ("D_C", dc)):
                acc[k] += v
                per_draw[k].append(v.sum().item())
        out = {f"score_{k}": (v / K).float().cpu().numpy() for k, v in acc.items()}
        out.update({f"score_{k}_per_draw": torch.tensor(v).numpy() for k, v in per_draw.items()})
        msq = torch.stack([st["mA_tr"][i].square().sum() + st["mB_tr"][i].square().sum() for i in range(P)])
        dm2 = torch.stack([(st["mA_raw"][i] - st["mA_tr"][i]).square().sum() + (st["mB_raw"][i] - st["mB_tr"][i]).square().sum()
                           for i in range(P)])
        out["score_msq"] = msq.cpu().numpy()
        out["score_fe_m"] = (dm2 / msq).cpu().numpy()
        feC = lambda a, b: ((st[a] - st[b]).flatten(1).norm(dim=1) / st[b].flatten(1).norm(dim=1)).cpu().numpy()
        out["score_fe_GA"], out["score_fe_GB"] = feC("GA_raw", "GA_tr"), feC("GB_raw", "GB_tr")
        out["score_n_ent"] = torch.tensor([A.numel() + B.numel() for A, B in pairs]).numpy()
        out["score_K"] = K
        out["score_gram_ridge"] = gram_ridge
        self.scores = out
        return out

    @torch.no_grad()
    def pre(self, pairs):
        self.pre_snap = [(A.detach().float().clone(), B.detach().float().clone()) for A, B in pairs]

    @torch.no_grad()
    def post(self, pairs, step):
        from lora_playground.spectral import sigma_max_power_iter_batched
        if self.track:
            self._update_trackers(pairs)
        Ms, Ns, Rs, sq = [], [], [], []
        for (A, B), (A0, B0) in zip(pairs, self.pre_snap):
            dA, dB = A.detach().float() - A0, B.detach().float() - B0
            M, N, R = sylvester_rhs(A0, B0, dA, dB)
            Ms.append(M); Ns.append(N); Rs.append(R)
            sq.append(torch.stack([dA.square().sum() + dB.square().sum(), A0.square().sum(), B0.square().sum()]))
        M, N, R, sq = torch.stack(Ms), torch.stack(Ns), torch.stack(Rs), torch.stack(sq)
        X, rel = solve_gauge_cg(M, N, R, iters=self.cg_iters, tol=self.cg_tol)
        # gauge share from Grams: ||X A||^2 = tr(X M Xᵀ), ||B X||^2 = tr(Xᵀ N X)
        gsq = (X @ M * X).sum((-2, -1)) + (N @ X * X).sum((-2, -1))
        self.drift.update(X)
        if self.track:
            self._transport_trackers(X)
        d = self.drift
        row = {"step": step, "xF": d.rms(X), "step_norm": sq[:, 0].sqrt(), "share": (gsq / sq[:, 0].clamp_min(1e-30)).sqrt(),
               "A_fro": sq[:, 1].sqrt(), "B_fro": sq[:, 2].sqrt(), "cg_rel": rel,
               "ema_0.9": d.rms(d.ema[self.b1]), "ema_0.99": d.rms(d.ema[self.b2]), "win10": d.rms(d.window())}
        w100 = d.window(True)
        nan = torch.full_like(rel, float("nan"))
        row["win100"] = d.rms(w100) if w100 is not None else nan
        if step % self.spec_every == 0:
            for k, Mx in (("ema_0.9", d.ema[self.b1]), ("ema_0.99", d.ema[self.b2]), ("win10", d.window()), ("win100", w100)):
                row[k + "_spec"] = sigma_max_power_iter_batched(Mx, n_iters=16)[0] if Mx is not None else nan
        else:
            for k in ("ema_0.9", "ema_0.99", "win10", "win100"):
                row[k + "_spec"] = nan
        self.rows.append({k: (v.float().cpu() if torch.is_tensor(v) else v) for k, v in row.items()})
        self.pre_snap = None
        if self.save_path is not None and step % self.save_every == 0:
            self.save(self.save_path, self.save_names)

    def save(self, path, names=None):
        import json
        import numpy as np
        keys = [k for k in self.rows[0] if k != "step"]
        arr = {k: torch.stack([r[k] for r in self.rows]).numpy() for k in keys}
        arr["steps"] = np.array([r["step"] for r in self.rows])
        arr.update(getattr(self, "scores", {}))
        tmp = str(path) + ".tmp.npz"
        np.savez_compressed(tmp, **arr)
        import os
        os.replace(tmp, path)
        if names is not None:
            with open(str(path).rsplit(".", 1)[0] + "_names.json", "w") as f:
                json.dump(names, f)

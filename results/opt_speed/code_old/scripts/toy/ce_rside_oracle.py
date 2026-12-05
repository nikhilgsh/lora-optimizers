"""Oracle r-side / d-side reshaping of DiMuon's factor directions in the CE LoRA toy (lora_teacher_ce), as an upper
bound on what any rank-side (or diagonal input/output-side) preconditioner could gain under the merged Frobenius rule.

Per LoRA pair (A: r x d_in, B: d_out x r, merged weight W = s B A; s = alpha / r) and per step, with D_A, D_B the
vendored DiMuon directions (left . polar . right of the momentum, _dimuon_mfro) normalised to unit Frobenius norm
(Dh = D_A / ||D_A||_F, Eh = D_B / ||D_B||_F; the base step of dimuon_mfro is -sigma (Dh, Eh)):

  r side   theta = (X, Y), X, Y in R^{r x r} general:     dA = -X Dh,         dB = -Eh Y
  d side   theta = (x, y), x in R^{d_in}, y in R^{d_out}: dA = -Dh diag(x),   dB = -diag(y) Eh
  merged first-order change of the pair: -U(theta), U = s (B X Dh + Eh Y A)  (r side; d side analogously)

theta_I (X = Y = I, x = y = 1) is the base step's shape. The local quadratic model of the POPULATION loss in the
merged weights, restricted to this pair's step (the other pair held at theta_t):

  q(theta) = <g_pop, -U(theta)> + 1/2 U(theta)^T GN_pop U(theta) = -b^T theta + 1/2 theta^T H theta,

g_pop, GN_pop = gradient and Gauss-Newton of E_x E_{y ~ p*(x)} CE(student(x), y) w.r.t. the merged weight, estimated
on N_POP fresh examples x (with their per-example teacher temperature) and EXACT soft labels p*(x): no closed form over
x exists (softmax), so the x-expectation is a fresh-sample average, redrawn every step. The GN quadratic form uses
Hs(x) = diag(p) - p p^T (p = student softmax):
  r side   exact in y: H = (s^2/n) sum_n Omega_n^T K^T Hs_n K Omega_n with K the (V x 2r) logit map of [X a; Y c].
  d side   2 (d_in + d_out) unknowns make the exact y-sum O(n V d^2) per step for the first pair (d_out = d_h with a
           dense V x d_h logit map), so H is the sampled-label Fisher: L_MC labels y ~ p(x) per x,
           H = (s^2 / (n L)) sum gamma gamma^T, gamma = J^T (p - e_y) (an unbiased estimate of the same GN).

Solves (float64, damping lambda = ORACLE_DAMP tr(H) centred at theta_I so null directions of U stay at the base
shape): with N the quadratic form of ||U(theta)||_F^2 and rho = lr_t (the size the merged rule applies),
  newton  theta_N = argmin q (unconstrained), then rescaled to ||U|| = rho by merged_fro_step(factor_norm='keep')
  tr      theta_TR = argmin q subject to ||U(theta)||_F = rho (the best shape AT the applied size; generalised
          trust-region problem solved exactly by the secular equation after Cholesky + eigh)
  scalar  theta = c* theta_I, c* = b^T theta_I / theta_I^T H theta_I; after the merged rule this is the base step
          when c* > 0 and its negative otherwise (the arm separates sign / size from shape).
Probes (kind 'oracle', DIAG_POINTS per run per pair): q at the applied size rho of the base step, of the rescaled
Newton step and of the TR step; q and size of the unconstrained Newton step; c*; U-space cosines to the base step.
"""
import numpy as np
import torch

import lora_teacher_ce as ce

N_POP = 65536              # fresh population examples per step (soft labels p*(x) exact)
POP_CHUNK = 16384
ORACLE_DAMP = 1e-6         # lambda = ORACLE_DAMP * tr(H) (centred at theta_I): caps H's condition number at ~1e6,
                           # above the float32 rounding of H (x10 per retry if Cholesky still fails)
L_MC = 2                   # sampled labels per x for the d-side Fisher
DIAG_POINTS = 100          # oracle probe records per run per pair (every T / DIAG_POINTS steps)
POP_SEED = 11_000_000      # population sample generator: POP_SEED + 7919 seed + step (shared by the two pairs)

_POP = {}                  # (id(pb), seed, step) -> (x, p*): one fresh sample per (problem, seed, step)
_SNAP = {}                 # id(cell net) -> (step, M2, h, p, e) at theta_t (_snapshot), set by the first pair


def pop_sample(pb, c, step, dev, n=None):
    key = (id(pb), c.seed, step)
    if key not in _POP:
        for k in [k for k in _POP if k[2] != step]:
            del _POP[k]
        g = torch.Generator(device=dev).manual_seed(POP_SEED + 7919 * c.seed + step)
        _POP[key] = ce.sample(pb, c, n or N_POP, g, dev)
    return _POP[key]


# ----------------------------------------------------------------------------------------------- systems (one pair)
def rside_system(K, w, p, e, s, chunk=POP_CHUNK, mc_labels=0, gen=None):
    """r-side (b, H) for one pair. K (V, 2r): logit change per unit of phi = [X a; Y c]; w (n, 2r) = [a; c] per
    example; p (n, V) student probs, e = p - p* (n, V). theta = (vec_row X, vec_row Y): X_ij multiplies K[:, i] w_j,
    Y_ij multiplies K[:, r + i] w_{r + j}. mc_labels > 0: sampled-label Fisher with that many labels per x instead of
    the exact y-sum (diagnostic of the d side's estimator)."""
    V, r2 = K.shape
    r = r2 // 2
    n = w.shape[0]
    KK = (K[:, :, None] * K[:, None, :]).reshape(V, r2 * r2)
    H = torch.zeros(2 * r * r, 2 * r * r, dtype=torch.float64, device=K.device)
    bf = torch.zeros(r2, r2, dtype=torch.float64, device=K.device)
    for s0 in range(0, n, chunk):
        pc, ec, wc = p[s0:s0 + chunk], e[s0:s0 + chunk], w[s0:s0 + chunk]
        m = wc.shape[0]
        bf += ((ec @ K).T @ wc).double()
        if mc_labels:
            for _ in range(mc_labels):
                y = torch.multinomial(pc, 1, generator=gen).squeeze(1)
                eps = pc.clone()
                eps[torch.arange(m, device=pc.device), y] -= 1.0
                Ke = eps @ K                                           # (m, 2r)
                gam = torch.cat([(Ke[:, :r, None] * wc[:, None, :r]).reshape(m, r * r),
                                 (Ke[:, r:, None] * wc[:, None, r:]).reshape(m, r * r)], 1)
                H += (gam.T @ gam).double() / mc_labels
            continue
        Kp = pc @ K
        Hh = (pc @ KK).view(m, r2, r2) - Kp[:, :, None] * Kp[:, None, :]
        for hi in (0, 1):
            for hk in (0, 1):
                sub = Hh[:, hi * r:(hi + 1) * r, hk * r:(hk + 1) * r].reshape(m, r * r)       # [i, k]
                ww = (wc[:, hi * r:(hi + 1) * r, None] * wc[:, None, hk * r:(hk + 1) * r]).reshape(m, r * r)  # [j, l]
                T = (sub.T @ ww).view(r, r, r, r).permute(0, 2, 1, 3).reshape(r * r, r * r)   # [(i, j), (k, l)]
                H[hi * r * r:(hi + 1) * r * r, hk * r * r:(hk + 1) * r * r] += T.double()
    b = torch.cat([bf[:r, :r].reshape(-1), bf[r:, r:].reshape(-1)]) * (s / n)
    return b, H * (s * s / n)


def rside_metric(B, Eh, A, Dh, s):
    """||U(theta)||_F^2 = theta^T N theta for U = s (B X Dh + Eh Y A), theta = (vec_row X, vec_row Y)."""
    B, Eh, A, Dh = (t.double() for t in (B, Eh, A, Dh))
    NXX = torch.kron(B.T @ B, Dh @ Dh.T)
    NYY = torch.kron(Eh.T @ Eh, A @ A.T)
    NXY = torch.kron(B.T @ Eh, Dh @ A.T)
    return s * s * torch.cat([torch.cat([NXX, NXY], 1), torch.cat([NXY.T, NYY], 1)], 0)


def dside_system(K1, Dh, K2, u, v, p, e, s, gen, chunk=POP_CHUNK, mc_labels=L_MC):
    """d-side (b, H) for one pair: logit change dz_n = s [K1 Dh (x o u_n) + K2 (y o v_n)], theta = (x, y). K1 (V, r),
    Dh (r, d_in), K2 (V, d_out) or None (= identity), u (n, d_in), v (n, d_out). H = sampled-label Fisher."""
    n = u.shape[0]
    KD = K1 @ Dh                                                       # (V, d_in), rank r
    P = u.shape[1] + v.shape[1]
    H = torch.zeros(P, P, dtype=torch.float64, device=u.device)
    b = torch.zeros(P, dtype=torch.float64, device=u.device)
    for s0 in range(0, n, chunk):
        pc, ec, uc, vc = p[s0:s0 + chunk], e[s0:s0 + chunk], u[s0:s0 + chunk], v[s0:s0 + chunk]
        m = uc.shape[0]
        b += torch.cat([(uc * (ec @ KD)).sum(0), (vc * (ec if K2 is None else ec @ K2)).sum(0)]).double()
        for _ in range(mc_labels):
            y = torch.multinomial(pc, 1, generator=gen).squeeze(1)
            eps = pc.clone()
            eps[torch.arange(m, device=pc.device), y] -= 1.0
            gam = torch.cat([uc * (eps @ KD), vc * (eps if K2 is None else eps @ K2)], 1)
            H += (gam.T @ gam).double()
    return b * (s / n), H * (s * s / (n * mc_labels))


def dside_metric(B, Eh, A, Dh, s):
    """||U||_F^2 for U = s (B Dh diag(x) + diag(y) Eh A), theta = (x, y)."""
    BD, EA = (B @ Dh).double(), (Eh @ A).double()
    X = (BD * EA).T                                                    # [j, i] = BD_ij EA_ij
    return s * s * torch.cat([torch.cat([torch.diag((BD * BD).sum(0)), X], 1),
                              torch.cat([X.T, torch.diag((EA * EA).sum(1))], 1)], 0)


# ----------------------------------------------------------------------------------------------------------- solver
def qval(b, H, th):
    return -(b * th).sum(-1) + 0.5 * (th * (H @ th[..., None])[..., 0]).sum(-1)


def solve(b, H, N, th0, rho, damp=ORACLE_DAMP, tr_solve=True):
    """Batched (leading axis C) float64: Newton minimiser and (tr_solve) the minimiser of q on the sphere ||U|| = rho.
    Returns dict(theta_N, theta_TR, mu, lam_rel). theta = th0 + delta with damping lambda ||delta||^2 / 2."""
    b, H, N, th0 = (t.double() for t in (b, H, N, th0))
    C, P = b.shape
    rho = torch.as_tensor(rho, dtype=torch.float64, device=b.device).reshape(-1).expand(C)
    H = 0.5 * (H + H.mT)
    tr = torch.diagonal(H, dim1=-2, dim2=-1).sum(-1)
    lam = damp * torch.where(tr > 0, tr, torch.ones_like(tr))
    I = torch.eye(P, dtype=torch.float64, device=b.device)
    for _ in range(12):                    # H is formed in float32: its rounding can exceed lam on a direction
        L, info = torch.linalg.cholesky_ex(H + lam[:, None, None] * I)
        if not bool((info > 0).any()):
            break
        lam = torch.where(info > 0, lam * 10, lam)
    else:
        raise RuntimeError("oracle H not positive definite after damping 1e12 x")
    rhs = (b + lam[:, None] * th0)[..., None]
    lam_rel = lam / tr.clamp_min(1e-300)
    if not tr_solve:                       # Newton only: no eigendecomposition (the per-step cost of the TR solve)
        return dict(theta_N=torch.cholesky_solve(rhs, L)[..., 0], lam_rel=lam_rel)
    Li_N = torch.linalg.solve_triangular(L, N, upper=False)
    Nt = torch.linalg.solve_triangular(L, Li_N.mT, upper=False)        # L^-1 N L^-T (symmetric)
    Lam, Q = torch.linalg.eigh(0.5 * (Nt + Nt.mT))
    Lam = Lam.clamp_min(0)
    c = (Q.mT @ torch.linalg.solve_triangular(L, rhs, upper=False))[..., 0]

    def theta(mu):
        z = c / (1 + mu[:, None] * Lam)
        return torch.linalg.solve_triangular(L.mT, (Q @ z[..., None]), upper=True)[..., 0]

    # secular equation ||U(theta(mu))||^2 = sum_k Lam_k c_k^2 / (1 + mu Lam_k)^2 = rho^2, decreasing in mu on
    # (-1 / Lam_max, inf): bisection on the host in float64 (one transfer instead of hundreds of tiny kernels)
    Lh, ch, rh = Lam.cpu().numpy(), c.cpu().numpy(), rho.cpu().numpy()

    def size2(mu):
        return (Lh * ch * ch / (1 + mu[:, None] * Lh) ** 2).sum(-1)

    lo = -1.0 / np.maximum(Lh[:, -1], 1e-300) * (1 - 1e-12)
    hi = np.ones_like(lo)
    for _ in range(400):                                               # grow hi until size2(hi) <= rho^2
        bad = size2(hi) > rh ** 2
        if not bad.any():
            break
        hi = np.where(bad, hi * 4, hi)
    for _ in range(200):                                               # bisection
        mid = 0.5 * (lo + hi)
        big = size2(mid) > rh ** 2
        lo, hi = np.where(big, mid, lo), np.where(big, hi, mid)
    mu = torch.as_tensor(0.5 * (lo + hi), dtype=torch.float64, device=b.device)
    return dict(theta_N=theta(torch.zeros_like(mu)), theta_TR=theta(mu), mu=mu, lam_rel=lam_rel)


def unorm(N, th):
    return (th * (N @ th[..., None])[..., 0]).sum(-1).clamp_min(0).sqrt()


# ------------------------------------------------------------------------------------------- the optimizer-side hook
def _snapshot(c, A1, B1, s, step, dev):
    """Population forward at theta_t (before the first pair's update), shared by both pairs' oracles this step:
    M2, the hidden h = x M1^T, the student softmax p and e = p - p*."""
    pb = c.pb
    x, pstar = pop_sample(pb, c, step, dev)
    M1 = pb["W1"] + s * B1.float() @ A1.float()
    m2 = c.net.m2
    M2 = pb["W2"] + s * m2.lora_B["default"].weight.detach().float() @ m2.lora_A["default"].weight.detach().float()
    h = x @ M1.T
    p = torch.softmax(h @ M2.T + pb["b"][None], -1)
    return M2, h, p, p - pstar


def _pair_inputs(c, slot, step, dev):
    """(layer input u, M2, p, e) of pair `slot` at theta_t for cell c."""
    t_, M2, h, p, e = _SNAP[id(c.net)]
    assert t_ == step, (t_, step)
    return (pop_sample(c.pb, c, step, dev)[0] if slot == 0 else h), M2, p, e


class OracleHook:
    """dir_hook of _dimuon_mfro (lora_teacher_ce_batched): replace the unit-Frobenius DiMuon directions by the oracle's
    and return factor_norm='keep' so merged_fro_step only sets the per-pair size to lr_t."""

    def __init__(self, kind, mode):
        assert kind in ("rside", "dside", "scalar") and mode in ("newton", "tr")
        self.kind, self.mode = kind, mode
        self.step_idx = 0

    def __call__(self, opt, A_, B_, WA, WB, lr):
        slot, cells, s = opt.toy_slot, opt.toy_cells, opt.mfro_scale
        step = self.step_idx
        self.step_idx += 1
        dev = A_.device
        C = len(cells)
        lrs = list(lr.values) if hasattr(lr, "values") else [float(lr)] * C
        WA, WB = WA.float(), WB.float()
        tiny = torch.finfo(torch.float32).tiny
        Dh = WA / torch.linalg.vector_norm(WA, dim=(-2, -1), keepdim=True).clamp_min(tiny)
        Eh = WB / torch.linalg.vector_norm(WB, dim=(-2, -1), keepdim=True).clamp_min(tiny)
        A, B = A_.float(), B_.float()
        if slot == 0:
            for k in [k for k, v in _SNAP.items() if v[0] != step]:   # stale (earlier step / finished batch)
                del _SNAP[k]
            for j, c in enumerate(cells):
                _SNAP[id(c.net)] = (step,) + _snapshot(c, A[j], B[j], s, step, dev)
        bs, Hs, Ns, th0s = [], [], [], []
        for j, c in enumerate(cells):
            u, M2, p, e = _pair_inputs(c, slot, step, dev)
            Kout = M2 if slot == 0 else None                           # logit map of the pair's output change
            if self.kind == "rside":
                K = torch.cat([B[j], Eh[j]], 1)
                K = K if Kout is None else Kout @ K
                w = torch.cat([u @ Dh[j].T, u @ A[j].T], 1)
                b, H = rside_system(K, w, p, e, s)
                N = rside_metric(B[j], Eh[j], A[j], Dh[j], s)
                r = A.shape[1]
                th0 = torch.cat([torch.eye(r, device=dev).reshape(-1)] * 2).double()
            elif self.kind == "dside":
                K1 = B[j] if Kout is None else Kout @ B[j]
                v = (u @ A[j].T) @ Eh[j].T                             # (n, d_out): Eh A u
                g = torch.Generator(device=dev).manual_seed(POP_SEED + 104729 * c.seed + 2 * step + slot)
                b, H = dside_system(K1, Dh[j], Kout, u, v, p, e, s, g)
                N = dside_metric(B[j], Eh[j], A[j], Dh[j], s)
                th0 = torch.ones(A.shape[2] + B.shape[1], dtype=torch.float64, device=dev)
            else:                                                      # scalar: one unknown along theta_I
                UI = s * (B[j] @ Dh[j] + Eh[j] @ A[j])
                dz = u @ UI.T if Kout is None else (u @ UI.T) @ Kout.T
                n = u.shape[0]
                bI = (e * dz).sum() / n
                HI = ((p * dz * dz).sum() - ((p * dz).sum(1) ** 2).sum()) / n
                b, H = bI.double().reshape(1), HI.double().reshape(1, 1)
                N = (UI.double() ** 2).sum().reshape(1, 1)
                th0 = torch.ones(1, dtype=torch.float64, device=dev)
            bs.append(b), Hs.append(H), Ns.append(N), th0s.append(th0)
        b, H, N, th0 = torch.stack(bs), torch.stack(Hs), torch.stack(Ns), torch.stack(th0s)
        rho = torch.tensor(lrs, dtype=torch.float64, device=dev)
        diag = any(self._due(c, step, lrs[j]) for j, c in enumerate(cells))
        sol = solve(b, H, N, th0, torch.where(rho > 0, rho, torch.ones_like(rho)),
                    tr_solve=diag or (self.mode == "tr" and self.kind != "scalar"))
        thN, thT = sol["theta_N"], sol.get("theta_TR")
        cstar = (b * th0).sum(-1) / qval(torch.zeros_like(b), H, th0).mul(2).clamp_min(1e-300)
        if self.kind == "scalar":
            th = torch.sign(cstar)[:, None] * th0
        else:
            th = thN if self.mode == "newton" else thT
        if diag:
            self._record(cells, step, lrs, b, H, N, th0, thN, thT, cstar, sol["mu"], slot, sol["lam_rel"])
        th = th.float()
        if self.kind == "rside":
            r = A.shape[1]
            X, Y = th[:, :r * r].view(C, r, r), th[:, r * r:].view(C, r, r)
            WA_, WB_ = X @ Dh, Eh @ Y
        elif self.kind == "dside":
            d_in = A.shape[2]
            WA_, WB_ = Dh * th[:, None, :d_in], th[:, d_in:, None] * Eh
        else:
            WA_, WB_ = Dh * th[:, :, None], Eh * th[:, :, None]
        dead = rho <= 0                                                # lr 0: keep the base shape (s = 0 anyway)
        if bool(dead.any()):
            WA_ = torch.where(dead[:, None, None], Dh, WA_)
            WB_ = torch.where(dead[:, None, None], Eh, WB_)
        return WA_, WB_, "keep"

    @staticmethod
    def _due(c, step, lr_t):
        every = max(1, c.T // DIAG_POINTS)
        return (step + 1) % every == 0 and step < c.T and lr_t > 0 and c.dead_at is None

    def _record(self, cells, step, lrs, b, H, N, th0, thN, thT, cstar, mu, slot, lam_rel):
        for j, c in enumerate(cells):
            if not self._due(c, step, lrs[j]):
                continue
            rho = lrs[j]

            def at_rho(th):
                nu = float(unorm(N[j], th))
                return th * (rho / nu) if nu > 0 else th
            tb_, tn_, tt_ = at_rho(th0[j]), at_rho(thN[j]), at_rho(thT[j])

            def cos(u_, v_):
                d = float(unorm(N[j], u_) * unorm(N[j], v_))
                return float((u_ * (N[j] @ v_)).sum()) / d if d > 0 else float("nan")
            qb = float(qval(b[j], H[j], tb_))
            rec = dict(kind="oracle", slot=("m1", "m2")[slot], step=step + 1, frac=(step + 1) / c.T, lr_t=rho,
                       oracle=self.kind, mode=self.mode, q_base=qb, q_newton_resc=float(qval(b[j], H[j], tn_)),
                       q_tr=float(qval(b[j], H[j], tt_)), q_newton=float(qval(b[j], H[j], thN[j])),
                       size_newton=float(unorm(N[j], thN[j])) / rho, lin_base=float((b[j] * tb_).sum()),
                       c_star=float(cstar[j]), q_scalar=float(qval(b[j], H[j], cstar[j] * th0[j])),
                       cos_newton=cos(thN[j], th0[j]), cos_tr=cos(thT[j], th0[j]), mu=float(mu[j]), lam_rel=float(lam_rel[j]))
            c.probes.append(rec)

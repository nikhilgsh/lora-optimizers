"""Training-level oracle for the CE LoRA toy: metagradient descent (MGD; Engstrom et al. 2025, arXiv 2503.13751) on
schedules of transforms applied to dimuon_mfro's directions, differentiating the final held-out KL exactly through
the unrolled training run.

The training run is a functional re-implementation of lora_teacher_ce_batched.run_batch with the dimuon_mfro variant
(lora_teacher_ce_batched._dimuon_mfro): same problem (ce.make_problem), init (ce.Net(seed)), data stream (generator
1_000_000 + seed; ce.sample then multinomial, B*m examples per step), forward (bmm over cells), DiMuon directions
(conditioners from the stored old momentum, power 1/4, damping 1e-4, Polar Express, beta1 0.9), merged Frobenius rule
(optim.merged_fro_step, floor 1e-2) and HF linear-decay lr. `mode` sets the arithmetic:
  prod   Polar Express in fp16, momentum stored in bf16 (the production DiMuon defaults; forward only)
  fp32   Polar Express and stored momentum in fp32 (what MGD differentiates; no rounding casts in the graph)
  fp64   everything in fp64 (finite-difference check of the metagradient)

Arms (metaparameters per LoRA pair k = 1, 2, at K keypoints, linearly interpolated in t as paper eq. 10):
  base    dimuon_mfro (no metaparameters)
  rside   dA = X(t) D_A,  dB = D_B Y(t)            X, Y in R^{r x r}, init I
  dside   dA = D_A diag(x(t)),  dB = diag(y(t)) D_B  x in R^{d_in}, y in R^{d_out}, init 1
  scalar  the base step times c(t)                  c in R, init 1 (an lr-schedule multiplier, applied after the rule)
  svd     per-singular-direction step sizes of W = s B A = U S V^T: the branch merged steps U_A = s B dA, U_B = s dB A
          become U diag(k_A(t)) U^T U_A and U_B V diag(k_B(t)) V^T, mapped back by least squares in the factor
          (dA' = pinv(sB) U_A', dB' = U_B' pinv(sA)). With B = Q_B R_B, A^T = Q_A R_A and u S v^T = svd(s R_B R_A^T)
          this is exactly an r-side transform: dA' = X dA, X = I + R_B^-1 u diag(k_A - 1) u^T R_B, and
          dB' = dB Y, Y = I + R_A^T v diag(k_B - 1) v^T R_A^-T. k in R^r per branch, init 1; inactive at t = 0
          (B = 0, R_B singular), so k acts from step 1 on.
D_A, D_B are DiMuon's directions at unit Frobenius norm; for rside / dside the merged rule then runs with
factor_norm="keep", so the per-pair merged first-order size stays lr_t and the transform sets only the shape (and
the A / B split). At the init every arm equals dimuon_mfro.

Differentiability: every operation in the step is differentiable as written (Polar Express is 5 polynomial
iterations; the conditioners use amax, whose subgradient autograd takes; the merged rule's max(norm, floor) is
piecewise smooth and its floor never binds in these runs). Two forward-identical rewrites remove 0 * inf in the
backward: the conditioner's peak > 0 guard (zero old momentum at t = 0) and the floor's sqrt at ||B dA|| = 0 (B = 0
at t = 0). Gradients flow through the momentum and the conditioners (nothing is detached).

Memory: REPLAY with two levels (paper section 2.3, k = T / seg): one no-grad forward stores the state and the data
generators' states every `seg` steps; the backward re-runs each segment with the graph (create_graph through the
minibatch gradient) and pulls the adjoint back to the segment start.
"""
import argparse
import math

import torch
import torch.nn as nn

from lora_playground.optim import MERGED_FRO_FLOOR_FRAC
from lora_playground.third_party import dimuon as dm

import lora_teacher_ce as ce
import lora_teacher_ce_batched as lb

ARMS = ("base", "rside", "dside", "scalar", "svd", "c1", "kdir")
BETA1, DAMPING, POWER = 0.9, 1e-4, 0.25
MODES = {"prod": dict(pe="fp16", mom=torch.bfloat16, dt=torch.float32),
         "fp32": dict(pe="fp32", mom=torch.float32, dt=torch.float32),
         "fp64": dict(pe="fp64", mom=torch.float64, dt=torch.float64)}
# sweep G (results/lora_teacher_ce/radius_runs_G.jsonl knobs)
G_KNOBS = dict(N=144000, m=128, a=1.5, beta=0.15, base_scale=1.0, delta_scale=0.3, T_ref=9000,
               refresh_frac=200 / 9000)


def g_namespace(**over):
    ap = argparse.ArgumentParser()
    ce.add_args(ap)
    a_ = ap.parse_args([])
    a_.__dict__.update(G_KNOBS)
    a_.__dict__.update(over)
    return a_


def polar_express(z, precision):
    """dm._polar_express with the working precision as an argument (fp64 added); same operations. In fp32 / fp64 the
    guard is 0 as in the vendored code, but a zero input is mapped to 0 instead of 0 / 0 (in production fp16 the 1e-7
    guard does this)."""
    transpose = z.shape[-2] > z.shape[-1]
    x = z.mT if transpose else z
    norm = torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)
    work = {"fp16": torch.float16, "fp32": torch.float32, "fp64": torch.float64}[precision]
    guard = 1e-7 if precision == "fp16" else 0.0
    if precision == "fp16":
        x = (x / (norm * 1.01 + guard)).to(work)
    else:                                             # zero input (t = 0: A's momentum is 0 while B = 0): output 0
        x = (x / torch.where(norm > 0, norm * 1.01, torch.ones_like(norm))).to(work)
    for a, b, c in dm.PE_COEFFICIENTS:
        gram = x @ x.mT
        middle = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, middle, x, beta=a, alpha=1.0)
    x = x.to(z.dtype)
    return x.mT if transpose else x


def cond(m_old, dim):
    """ce_momentum.DimuonPow._cond (power 1/4) with the peak = 0 guard applied to the denominator too (forward
    identical: the guarded branch is discarded by the where) so its backward has no 0 * inf."""
    energy = (m_old * m_old).sum(dim=dim)
    peak = energy.amax(dim=-1, keepdim=True)
    live = peak > 0
    safe = torch.where(live, peak, torch.ones_like(peak))
    c = (energy / safe.clamp_min(torch.finfo(energy.dtype).tiny) + DAMPING) ** -POWER
    return torch.where(live, c, torch.ones_like(c))


def _sqrt0(x):
    """sqrt(max(x, 0)) with zero gradient at x <= 0 (forward identical to x.clamp_min(0).sqrt())."""
    pos = x > 0
    return torch.where(pos, x, torch.ones_like(x)).sqrt() * pos


def merged_rule(A, B, dA, dB, lr_t, scale):
    """optim.merged_fro_step(factor_norm='keep') on given directions; returns (-s dA, -s dB). The lr enters as
    den.reciprocal() * float(lr_t) in the working dtype, the operation order of the runner's PerCellLR."""
    tiny = torch.finfo(A.dtype).tiny
    BtB = B.transpose(-2, -1) @ B
    AAt = A @ A.transpose(-2, -1)
    t1 = (BtB * (dA @ dA.transpose(-2, -1))).sum((-2, -1))
    t2 = ((dB.transpose(-2, -1) @ dB) * AAt).sum((-2, -1))
    t3 = ((B.transpose(-2, -1) @ dB) * (dA @ A.transpose(-2, -1))).sum((-2, -1))
    sq = (t1 + t2 + 2 * t3).clamp_min(0)
    nrm = scale * sq.sqrt()
    floor = MERGED_FRO_FLOOR_FRAC * scale * (_sqrt0(t1) + _sqrt0(t2))
    den = torch.maximum(nrm, floor)
    live = den > 0
    lr_v = torch.tensor(lr_t, dtype=A.dtype, device=A.device)
    s = torch.where(live, den.clamp_min(tiny).reciprocal() * lr_v, torch.zeros_like(den))
    return -s.view(-1, 1, 1) * dA, -s.view(-1, 1, 1) * dB, (nrm < floor)


def interp(z, t, T):
    """Paper eq. (10): z has keypoint axis 1 (K keypoints at t / (T - 1) = j / (K - 1)); value at step t."""
    K = z.shape[1]
    tau = (t / max(T - 1, 1)) * (K - 1)
    j = min(int(math.floor(tau)), K - 2)
    w = tau - j
    return z[:, j] + w * (z[:, j + 1] - z[:, j])    # exact z_j when neighbouring keypoints are equal


def init_meta(arm, K, r, dims, dev, dtype, n_cfg=1):
    """Metaparameters at the init (every arm = dimuon_mfro). dims = [(d_in, d_out)] per pair. Each tensor has a
    leading config axis (1 = shared by all cells, or one per cell)."""
    if arm == "base":
        return []
    out = []
    for d_in, d_out in dims:
        if arm == "rside":
            eye = torch.eye(r, dtype=dtype, device=dev).expand(n_cfg, K, r, r).clone()
            out += [eye, eye.clone()]
        elif arm == "dside":
            out += [torch.ones(n_cfg, K, d_in, dtype=dtype, device=dev), torch.ones(n_cfg, K, d_out, dtype=dtype, device=dev)]
        elif arm == "scalar":
            out += [torch.ones(n_cfg, K, dtype=dtype, device=dev)]
        elif arm == "svd":
            out += [torch.ones(n_cfg, K, r, dtype=dtype, device=dev), torch.ones(n_cfg, K, r, dtype=dtype, device=dev)]
        elif arm in ("c1", "kdir"):          # shared by both pairs: one tensor, set below
            break
        else:
            raise ValueError(arm)
    if arm == "c1":                          # ln c_k, c = lr multiplier (both pairs)
        out = [torch.zeros(n_cfg, K, dtype=dtype, device=dev)]
    elif arm == "kdir":                      # (gamma_A, delta_A, gamma_B, delta_B) per keypoint (both pairs)
        out = [torch.zeros(n_cfg, K, 4, dtype=dtype, device=dev)]
    return out


def svd_factors(A, B, scale):
    """B = Q_B R_B, A^T = Q_A R_A, u S v^T = svd(scale R_B R_A^T) (singular values descending): W = scale B A has left /
    right singular vectors Q_B u, Q_A v and singular values S."""
    QB, RB = torch.linalg.qr(B)
    QA, RA = torch.linalg.qr(A.transpose(-2, -1))
    u, S, vh = torch.linalg.svd(scale * RB @ RA.transpose(-2, -1))
    return QB, RB, QA, RA, u, S, vh.transpose(-2, -1)


def transforms_from(RB, RA, u, v, kA, kB):
    """X = I + R_B^-1 u diag(kA - 1) u^T R_B, Y = I + R_A^T v diag(kB - 1) v^T R_A^-T. Exactly I at k = 1."""
    eye = torch.eye(RB.shape[-1], dtype=RB.dtype, device=RB.device)
    X = eye + torch.linalg.solve_triangular(RB, (u * (kA - 1)[..., None, :]) @ u.transpose(-2, -1) @ RB, upper=True)
    M = RA.transpose(-2, -1) @ (v * (kB - 1)[..., None, :]) @ v.transpose(-2, -1)          # R_A^T Z
    Y = eye + torch.linalg.solve_triangular(RA, M.transpose(-2, -1), upper=True).transpose(-2, -1)
    return X, Y


def svd_transforms(A, B, scale, kA, kB):
    """r x r transforms of the svd arm (module docstring): X = I + R_B^-1 u diag(kA - 1) u^T R_B,
    Y = I + R_A^T v diag(kB - 1) v^T R_A^-T, with B = Q_B R_B, A^T = Q_A R_A, u S v^T = svd(scale R_B R_A^T) (singular
    values descending, so k[i] belongs to W's i-th largest direction). Exactly I at k = 1."""
    _, RB, _, RA, u, _, v = svd_factors(A, B, scale)
    return transforms_from(RB, RA, u, v, kA, kB)


def gn_rank1(inp, out_map, p, a, b):
    """Exact Gauss-Newton curvature of the minibatch mean CE along the unit rank-1 merged-weight directions
    â_i b̂_i^T, per cell: h_i = mean_n (b̂_i . inp_n)^2 w_i^T (diag p_n - p_n p_n^T) w_i, w_i = out_map â_i.
    inp (C, n, d_in), out_map (C, V, d_out) or None (identity), p (C, n, V), a (C, d_out, r), b (C, d_in, r)."""
    tiny = torch.finfo(a.dtype).tiny
    a = a / torch.linalg.vector_norm(a, dim=-2, keepdim=True).clamp_min(tiny)
    b = b / torch.linalg.vector_norm(b, dim=-2, keepdim=True).clamp_min(tiny)
    w = a if out_map is None else torch.bmm(out_map, a)                     # (C, V, r)
    z = torch.bmm(inp, b)                                                   # (C, n, r)
    pw = torch.bmm(p, w)
    quad = torch.bmm(p, w * w) - pw * pw                                    # (C, n, r)
    return (z * z * quad).mean(1)


def kdir_gains(S, h, e, gam, dlt):
    """KDIR per-direction gains of one branch: k_i = (S_i / mean S)^gam (h_i / mean h)^dlt, then scaled by
    c = sqrt(sum e / sum k^2 e) (e_i = the branch merged step's energy along direction i), so the branch's merged step
    keeps its Frobenius norm (shape only; the A / B split is unchanged too). Exactly 1 at gam = dlt = 0.
    S, h, e (C, r); gam, dlt (C,)."""
    tiny = torch.finfo(S.dtype).tiny
    rel = lambda x: x / x.mean(-1, keepdim=True).clamp_min(tiny)
    floor = lambda x: x.clamp_min(1e-12 * x.amax(-1, keepdim=True).clamp_min(tiny))
    k = rel(floor(S)) ** gam[:, None] * rel(floor(h)) ** dlt[:, None]
    num, den = e.sum(-1, keepdim=True), (k * k * e).sum(-1, keepdim=True)
    c = torch.where((den > 0) & (num > 0), (num / den.clamp_min(tiny)).sqrt(), torch.ones_like(den))
    return k * c


class Toy:
    """C cells (seeds, repeats allowed) of the G-setting CE toy trained by dimuon_mfro + one arm's transforms."""

    def __init__(self, seeds, B, lr, arm="base", mode="fp32", T=None, dev="cuda", a_=None, lr_scale=1.0,
                 detach_dirs=False):
        self.a_ = a_ or g_namespace()
        md = MODES[mode]
        self.mode, self.pe, self.mdt, self.dt = mode, md["pe"], md["mom"], md["dt"]
        self.arm, self.dev, self.seeds, self.C = arm, dev, list(seeds), len(seeds)
        self.detach_dirs = detach_dirs    # diagnostic surrogate: DiMuon directions treated as constants in the backward
        self.B, self.n = B, B * self.a_.m
        self.T = T if T is not None else self.a_.N // B
        c = lb.cell_namespace(self.a_, opt="dimuon_mfro", B=B, lr=lr, seed=0, beta1=None)
        self.lrs = [lr_scale * v for v in lb.lr_schedule(c, self.T)]
        pb = ce.make_problem(self.a_, dev)
        self.pb = {k: (v.to(self.dt) if v.is_floating_point() else v) for k, v in pb.items()}
        nets = [ce.Net(self.a_.d_in, self.a_.d_h, self.a_.V, self.a_.r, s) for s in self.seeds]
        self.scale = nets[0].m1.scale
        st = lambda f: torch.stack([f(n_).detach() for n_ in nets]).to(dev, self.dt)
        self.init = [st(lambda n_: n_.m1.lora_A["default"].weight), st(lambda n_: n_.m2.lora_A["default"].weight),
                     st(lambda n_: n_.m1.lora_B["default"].weight), st(lambda n_: n_.m2.lora_B["default"].weight)]
        self.init += [torch.zeros_like(p, dtype=self.mdt) for p in self.init]   # stored momenta mA1 mA2 mB1 mB2
        self.dims = [(self.a_.d_in, self.a_.d_h), (self.a_.d_h, self.a_.V)]
        self.W1 = self.pb["W1"].expand(self.C, -1, -1)
        self.W2 = self.pb["W2"].expand(self.C, -1, -1)
        self.bias = self.pb["b"].expand(self.C, -1)

    # ---- data -----------------------------------------------------------------------------------------------
    def new_gens(self):
        return [torch.Generator(device=self.dev).manual_seed(1_000_000 + s) for s in self.seeds]

    def data(self, gens):
        xs, ys = [], []
        for g in gens:
            x, p = ce.sample(self.pb, self.a_, self.n, g, self.dev)
            xs.append(x)
            ys.append(torch.multinomial(p, 1, generator=g).squeeze(1))
        return torch.stack(xs), torch.stack(ys)

    # ---- one optimizer step -----------------------------------------------------------------------------------
    def step(self, st, t, meta, X, Y, graph):
        A1, A2, B1, B2 = st[:4]
        with torch.enable_grad():
            leaves = st[:4] if graph else [p.detach().requires_grad_() for p in st[:4]]
            A1, A2, B1, B2 = leaves
            M1 = self.W1 + torch.bmm(self.scale * B1, A1)
            M2 = self.W2 + torch.bmm(self.scale * B2, A2)
            h = torch.bmm(X, M1.transpose(1, 2))
            logits = torch.bmm(h, M2.transpose(1, 2)) + self.bias[:, None]
            if self.arm == "kdir" and t > 0:     # exact GN along the step's singular directions needs p and the inputs
                kd_p, kd_in, kd_M2 = torch.softmax(logits.detach(), -1), (X, h.detach()), M2.detach()
            V = logits.shape[2]
            lv = nn.functional.cross_entropy(logits.reshape(-1, V), Y.reshape(-1), reduction="none")
            lv = lv.view(self.C, -1).mean(1)
            G = torch.autograd.grad(lv.sum(), leaves, create_graph=graph)
        if not graph:
            G = [g.detach() for g in G]
            A1, A2, B1, B2 = [p.detach() for p in leaves]
        As, Bs, newA, newB, mom = [A1, A2], [B1, B2], [], [], [None] * 4
        for s in range(2):
            dirs = []
            for which, (p_old, g) in enumerate(((st[4 + s], G[s]), (st[6 + s], G[2 + s]))):
                old = p_old.to(self.dt)
                left, right = cond(old, -1), cond(old, -2)
                m_new = BETA1 * old + (1.0 - BETA1) * g
                mom[s + 2 * which] = m_new.to(self.mdt)
                inner = left[..., :, None] * m_new * right[..., None, :]
                dirs.append(left[..., :, None] * polar_express(inner, self.pe) * right[..., None, :])
            WA, WB = (d.detach().contiguous() if self.detach_dirs else d.contiguous() for d in dirs)  # the runner restacks the directions (contiguous): a transposed
            # layout from Polar Express changes cuBLAS's rounding in the merged rule's Grams, by 1 ulp at step 0, which
            # the fp16 Polar Express amplifies to ~1e-4 in the final KL
            tiny = torch.finfo(self.dt).tiny
            dA = WA / torch.linalg.vector_norm(WA, dim=(-2, -1), keepdim=True).clamp_min(tiny)
            dB = WB / torch.linalg.vector_norm(WB, dim=(-2, -1), keepdim=True).clamp_min(tiny)
            if self.arm == "rside":
                dA = interp(meta[2 * s], t, self.T) @ dA
                dB = dB @ interp(meta[2 * s + 1], t, self.T)
            elif self.arm == "dside":
                dA = dA * interp(meta[2 * s], t, self.T)[:, None, :]
                dB = interp(meta[2 * s + 1], t, self.T)[:, :, None] * dB
            elif self.arm == "kdir" and t > 0:
                gd = interp(meta[0], t, self.T)                              # (n_cfg, 4)
                gd = gd.expand(self.C, 4) if gd.shape[0] == 1 else gd
                QB, RB, QA, RA, u, S, v = svd_factors(As[s].detach(), Bs[s].detach(), self.scale)
                Uf, Vf = QB @ u, QA @ v                                      # W's singular vectors (C, d_out, r), (C, d_in, r)
                UA = self.scale * Bs[s].detach() @ dA                        # branch merged steps of the unit directions
                UB = self.scale * dB @ As[s].detach()
                qA = UA.transpose(-2, -1) @ Uf                               # (C, d_in, r): UA = sum_i Uf_i qA_i^T
                aB = UB @ Vf                                                 # (C, d_out, r): UB = sum_i aB_i Vf_i^T
                om = kd_M2 if s == 0 else None
                hA = gn_rank1(kd_in[s], om, kd_p, Uf, qA)
                hB = gn_rank1(kd_in[s], om, kd_p, aB, Vf)
                kA = kdir_gains(S, hA, (qA * qA).sum(-2), gd[:, 0], gd[:, 1])
                kB = kdir_gains(S, hB, (aB * aB).sum(-2), gd[:, 2], gd[:, 3])
                X_, Y_ = transforms_from(RB, RA, u, v, kA, kB)
                dA, dB = X_ @ dA, dB @ Y_
            elif self.arm == "svd" and t > 0:
                X_, Y_ = svd_transforms(As[s], Bs[s], self.scale, interp(meta[2 * s], t, self.T),
                                        interp(meta[2 * s + 1], t, self.T))
                dA, dB = X_ @ dA, dB @ Y_
            uA, uB, _ = merged_rule(As[s], Bs[s], dA, dB, self.lrs[t], self.scale)
            if self.arm == "scalar":
                c_t = interp(meta[s], t, self.T).view(-1, 1, 1)
                uA, uB = c_t * uA, c_t * uB
            elif self.arm == "c1":
                c_t = torch.exp(interp(meta[0], t, self.T)).view(-1, 1, 1)
                uA, uB = c_t * uA, c_t * uB
            newA.append(As[s] + uA.to(self.dt))
            newB.append(Bs[s] + uB.to(self.dt))
        return newA + newB + mom

    # ---- eval ---------------------------------------------------------------------------------------------------
    def kl(self, st):
        """Held-out KL(p* || p) per cell, as ce.evaluate (ce - entropy, both batch means)."""
        A1, A2, B1, B2 = st[:4]
        x, p = self.pb["x_eval"], self.pb["p_eval"]
        ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1).mean()
        out = []
        for j in range(self.C):
            h = x @ (self.pb["W1"] + self.scale * B1[j] @ A1[j]).T
            lp = torch.log_softmax(h @ (self.pb["W2"] + self.scale * B2[j] @ A2[j]).T + self.pb["b"][None, :], -1)
            out.append(-(p * lp).sum(-1).mean() - ent)
        return torch.stack(out)

    # ---- runs -----------------------------------------------------------------------------------------------------
    @torch.no_grad()
    def run(self, meta, seg=0, rec=()):
        """Forward run. Returns (final state, checkpoints [(t0, state, gen states)] every seg steps, {t: KL})."""
        gens = self.new_gens()
        st = [p.clone() for p in self.init]
        ckpts, curve = [], {}
        meta = [m.detach() for m in meta]
        for t in range(self.T):
            if seg and t % seg == 0:
                ckpts.append((t, [p.clone() for p in st], [g.get_state() for g in gens]))
            X, Y = self.data(gens)
            st = self.step(st, t, meta, X, Y, graph=False)
            if t + 1 in rec:
                curve[t + 1] = self.kl(st).tolist()
        return st, ckpts, curve

    def metagrad(self, meta, seg=25, weights=None, trunc=False):
        """Objective f = mean over cells (or `weights`) of the final held-out KL, and df/dmeta (exact, REPLAY).
        trunc=True: truncated metagradient. Each segment of `seg` steps is differentiated with the FINAL-state adjoint
        dKL/dstate_T (a state change made in the segment is carried unchanged to step T), so no product of more than
        `seg` step Jacobians forms; the training state is detached at every segment boundary."""
        final, ckpts, _ = self.run(meta, seg=seg)
        w = torch.full((self.C,), 1.0 / self.C, dtype=self.dt, device=self.dev) if weights is None else weights
        with torch.enable_grad():
            fin = [p.detach().requires_grad_() for p in final]
            kls = self.kl(fin)
            f = (w * kls).sum()
            adj = list(torch.autograd.grad(f, fin, allow_unused=True))
        adj = [torch.zeros_like(p) if a is None else a for p, a in zip(final, adj)]
        adj_final = adj
        gmeta = [torch.zeros_like(m) for m in meta]
        mleaf = [m.detach().requires_grad_() for m in meta]
        for k in range(len(ckpts) - 1, -1, -1):
            t0, st0, gstates = ckpts[k]
            t1 = ckpts[k + 1][0] if k + 1 < len(ckpts) else self.T
            gens = self.new_gens()
            for g, s_ in zip(gens, gstates):
                g.set_state(s_)
            with torch.enable_grad():
                start = [p.detach().requires_grad_() for p in st0]
                cur = start
                for t in range(t0, t1):
                    X, Y = self.data(gens)
                    cur = self.step(cur, t, mleaf, X, Y, graph=True)
                pairs = [(c_, a) for c_, a in zip(cur, adj) if c_.requires_grad]
                outs, gouts = zip(*pairs)
                grads = torch.autograd.grad(outs, start + mleaf, grad_outputs=gouts, allow_unused=True)
            adj = adj_final if trunc else [torch.zeros_like(p) if g_ is None else g_.detach()
                                           for p, g_ in zip(start, grads[:len(start)])]
            for i, g_ in enumerate(grads[len(start):]):
                if g_ is not None:
                    gmeta[i] += g_.detach()
            del grads, cur, start, pairs, outs, gouts
        return f.detach(), kls.detach(), gmeta


def metasmoothness(theta0, theta_h, theta_2h, h):
    """Paper Def. 2: sign(Delta(z; v))^T diag(d / ||d||_1) sign(Delta(z + hv; v)), d = |theta_2h - theta_0|."""
    d1 = (theta_h - theta0) / h
    d2 = (theta_2h - theta_h) / h
    d = (theta_2h - theta0).abs()
    return ((torch.sign(d1) * torch.sign(d2) * d).sum() / d.sum().clamp_min(1e-300)).item()

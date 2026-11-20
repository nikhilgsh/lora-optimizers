"""Metasmoothed training-level oracle for the CE LoRA toy (sweep G, B128, dimuon_mfro): diagnosis of the metagradient
explosion, backward-only smoothings, and PES, on the arms c1 (ln lr-multiplier keypoints) and kdir (per-singular-
direction gains) of scripts/toy/ce_mgd.py.

SmoothToy is ce_mgd.Toy with the same forward (bit for bit, `equiv` checks it on the production arithmetic) and two
additions that act on the DERIVATIVE only:
  freeze   per-variant component freezing for the Lyapunov diagnosis (`lyap`): cells are laid out as V + 1 blocks of
           the same seeds (block 0 = reference). In block j the outputs of the components in freeze[j] are replaced by
           block 0's (one gather), so the difference block j - block 0 propagates through the step Jacobian with those
           components' derivatives set to zero. Components: grad (minibatch gradient), mom (stored momentum as input
           of the step: momentum feedback), cond (DiMuon left/right conditioners), polar (Polar Express output),
           norm (Frobenius normalisation scalars of D_A, D_B), merged (merged-rule step size s), dirs (D_A, D_B).
  smoothing (forward exact; custom backward):
           polar_bwd "pe"    autograd through Polar Express in the forward's own arithmetic (exact derivative)
                     "fp32"  forward = production Polar Express, backward = VJP of fp32 Polar Express at the same input
                     "damp"  forward = production Polar Express, backward = VJP of the exact polar factor with its
                             1 / (s_i + s_j) replaced by 1 / (s_i + s_j + eps), eps = polar_eps * s_max (per matrix)
           cond_eta  forward = DiMuon conditioner (x + 1e-4)^(-1/4), backward = derivative of (x + 1e-4 + eta)^(-1/4)
                     (x = row / column energy over its max)

Commands (PYTHONPATH=scripts/toy python scripts/toy/ce_mgd_smooth.py <cmd> ...; Blackwell only):
    equiv                         forward of SmoothToy (every smoothing flag) == ce_mgd.Toy, prod, T1125, bit for bit
    lyap <T> <variants>           per-step growth of a state tangent (fp64 Benettin), each freeze variant
    growth <arm> <cfgs> <Ts>      |smoothed metagradient| at the init vs horizon T
    fd <arm> <cfg> <T>            predicted vs realized decrease along -g (prod objective, one batch)
    gsmooth <arm> <cfg> <T>       gradient stability: cos(g(z), g(z + h v)) for h 0.01, 0.1
    pes <arm> <T> <W> <sigma> <P> PES and full-unroll ES at the init; cos with the smoothed metagradient
    mgd <tag> <arm> <cfg> <T> <meta_lr> <steps>  meta-optimisation with the smoothed metagradient (FIT seeds)
    final <tag>                   last iterate on UNSEEN seeds, paired vs base in one batch, plus FIT
    summary
"""
import json
import math
import os
import sys
import time

import torch
import torch.nn as nn

import ce_mgd as mg

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results",
                   "lora_teacher_ce")
OUT = os.path.join(RES, "mgds")
B, K = 128, 5
FIT, UNSEEN = (100, 101, 102), (200, 201, 202)
LR_T = {1125: 0.55, 225: 0.7755}        # tuned base lr per horizon (radius_runs_G B128 best; zo/lrscan.jsonl at T225)
DIM = {"c1": (K,), "kdir": (K, 4)}
REF_FP = ("NVIDIA RTX PRO 6000 Blackwell Server Edition x_eval 418.321441 p_eval 590.187863 x -3752.169022 "
          "y 1432653")
FP = None
COMPONENTS = ("grad", "mom", "cond", "polar", "norm", "merged", "dirs")
PREREG = """# Pre-registered reading (written 2026-11-19 17:50, before any UNSEEN cell of a learned schedule was run;
# T225 MGD trajectories on FIT seen, T1125 MGD in progress):
#   Learned theta per arm at T1125 = the iterate with the lowest REAL (prod) FIT objective over all T1125 MGD runs of
#   that arm (traj.jsonl, every iterate of a run in one fixed-composition batch; FIT seeds only); the last iterate of
#   each run is reported next to it. UNSEEN seeds (200, 201, 202) are read once (cmd_final), one batch per arm of
#   identical composition (4 configs x 3 seeds, config 0 = base = dimuon_mfro bit for bit).
#   g_X = KL(X) - KL(base), paired per UNSEEN seed, SE = sd / sqrt(3).
#   (R-value)   g_KDIR < -2 SE: the r-side shape (KDIR keeps every branch's merged size) has value.
#   (R-out)     g_KDIR >= -2 SE AND g_C1 < -2 SE (the oracle has power on the schedule) -> no r-side value found
#               within the KDIR family at this oracle's resolution.
#   (No-power)  g_KDIR >= -2 SE and g_C1 >= -2 SE.
#   KDIR - C1 (paired per UNSEEN seed, across two batches of identical composition) is secondary."""


# ---- smoothing primitives ----------------------------------------------------------------------------------------------
class Surrogate(torch.autograd.Function):
    """y = f_exact(x) in the forward; the backward is the VJP of f_sur at the same x (first order: the meta backward
    never differentiates this backward again)."""

    @staticmethod
    def forward(ctx, x, f_exact, f_sur):
        ctx.save_for_backward(x)
        ctx.f_sur = f_sur
        return f_exact(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        with torch.enable_grad():
            xx = x.detach().requires_grad_()
            y = ctx.f_sur(xx)
            (gx,) = torch.autograd.grad(y, xx, g)
        return gx, None, None


class DampedPolar(torch.autograd.Function):
    """Forward: f_exact(x) (production Polar Express). Backward: VJP of the exact polar factor U V^T of x with the
    divided differences damped. Tall x (m >= n) = Q S W^T: g_x = Q [(H - H^T) / (s_i + s_j + e)] W^T
    + (I - Q Q^T) g W diag(1 / (s_i + e)) W^T, H = Q^T g W, e = eps_rel * s_max; wide x by transposition. eps_rel = 0 is
    the exact polar derivative (for full-rank x)."""

    @staticmethod
    def forward(ctx, x, f_exact, eps_rel):
        ctx.save_for_backward(x)
        ctx.eps_rel = eps_rel
        return f_exact(x)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return damped_polar_vjp(x, g, ctx.eps_rel), None, None


def damped_polar_vjp(x, g, eps_rel):
    wide = x.shape[-2] < x.shape[-1]
    xd, gd = x.double(), g.double()
    if wide:
        xd, gd = xd.mT, gd.mT
    Q, S, Wh = torch.linalg.svd(xd, full_matrices=False)
    W = Wh.mT
    e = eps_rel * S[..., :1]                                             # (C, 1)
    H = Q.mT @ gd @ W
    den = S[..., :, None] + S[..., None, :] + e[..., None]
    live = den > 0
    core = torch.where(live, (H - H.mT) / torch.where(live, den, torch.ones_like(den)), torch.zeros_like(H))
    out = Q @ core @ Wh
    sd = S + e
    inv = torch.where(sd > 0, 1.0 / torch.where(sd > 0, sd, torch.ones_like(sd)), torch.zeros_like(sd))
    perp = gd - Q @ (Q.mT @ gd)
    out = out + ((perp @ W) * inv[..., None, :]) @ Wh
    if wide:
        out = out.mT
    return out.to(x.dtype)


def cond_eta(m_old, dim, eta):
    """ce_mgd.cond with damping 1e-4 + eta (the backward surrogate of the conditioner)."""
    energy = (m_old * m_old).sum(dim=dim)
    peak = energy.amax(dim=-1, keepdim=True)
    live = peak > 0
    safe = torch.where(live, peak, torch.ones_like(peak))
    c = (energy / safe.clamp_min(torch.finfo(energy.dtype).tiny) + mg.DAMPING + eta) ** -mg.POWER
    return torch.where(live, c, torch.ones_like(c))


class SmoothToy(mg.Toy):
    def __init__(self, *a, polar_bwd="pe", polar_eps=0.0, cond_eta=None, freeze=None, **kw):
        super().__init__(*a, **kw)
        assert self.arm in ("base", "c1", "kdir"), self.arm
        self.polar_bwd, self.polar_eps, self.cond_eta = polar_bwd, polar_eps, cond_eta
        self.freeze = freeze                       # list of sets, one per block (block 0 = reference: empty)
        if freeze is not None:
            nb = len(freeze)
            assert self.C % nb == 0
            self.nb, self.nper = nb, self.C // nb

    def fr(self, name, v):
        if self.freeze is None:
            return v
        src = torch.tensor([0 if name in f else j for j, f in enumerate(self.freeze)], device=v.device)
        if (src == torch.arange(self.nb, device=v.device)).all():
            return v
        return v.view(self.nb, self.nper, *v.shape[1:])[src].reshape(v.shape)

    def polar(self, inner):
        f = lambda z: mg.polar_express(z, self.pe)
        if self.polar_bwd == "pe":
            out = f(inner)
            if self.freeze is not None and any(("pstretch" in z) or ("protate" in z) for z in self.freeze):
                out = self.split_polar(out)
            return out
        if self.polar_bwd == "fp32":
            return Surrogate.apply(inner, f, lambda z: mg.polar_express(z, "fp32"))
        if self.polar_bwd == "damp":
            return DampedPolar.apply(inner, f, self.polar_eps)
        raise ValueError(self.polar_bwd)

    def split_polar(self, P):
        """Freeze one part of the Polar Express output P = U diag(p) V^T: 'pstretch' blocks take the reference's
        singular values p (own U, V), 'protate' blocks take the reference's U, V (own p). Every block is rebuilt from
        its SVD (round-off ~1e-15 in fp64)."""
        U, S, Vh = torch.linalg.svd(P, full_matrices=False)
        sh = lambda v: v.view(self.nb, self.nper, *v.shape[1:])
        srcS = torch.tensor([0 if "pstretch" in z else j for j, z in enumerate(self.freeze)], device=P.device)
        srcR = torch.tensor([0 if "protate" in z else j for j, z in enumerate(self.freeze)], device=P.device)
        S = sh(S)[srcS].reshape(S.shape)
        U, Vh = sh(U)[srcR].reshape(U.shape), sh(Vh)[srcR].reshape(Vh.shape)
        return (U * S[..., None, :]) @ Vh

    def condf(self, old, dim):
        if self.cond_eta is None:
            return mg.cond(old, dim)
        return Surrogate.apply(old, lambda z: mg.cond(z, dim), lambda z: cond_eta(z, dim, self.cond_eta))

    # same operations as ce_mgd.Toy.step (arms base, c1, kdir), with the fr() hooks and the smoothing switches
    def step(self, st, t, meta, X, Y, graph):
        A1, A2, B1, B2 = st[:4]
        with torch.enable_grad():
            leaves = st[:4] if graph else [p.detach().requires_grad_() for p in st[:4]]
            A1, A2, B1, B2 = leaves
            M1 = self.W1 + torch.bmm(self.scale * B1, A1)
            M2 = self.W2 + torch.bmm(self.scale * B2, A2)
            h = torch.bmm(X, M1.transpose(1, 2))
            logits = torch.bmm(h, M2.transpose(1, 2)) + self.bias[:, None]
            if self.arm == "kdir" and t > 0:
                kd_p, kd_in, kd_M2 = torch.softmax(logits.detach(), -1), (X, h.detach()), M2.detach()
            V = logits.shape[2]
            lv = nn.functional.cross_entropy(logits.reshape(-1, V), Y.reshape(-1), reduction="none")
            lv = lv.view(self.C, -1).mean(1)
            G = torch.autograd.grad(lv.sum(), leaves, create_graph=graph)
        if not graph:
            G = [g.detach() for g in G]
            A1, A2, B1, B2 = [p.detach() for p in leaves]
        G = [self.fr("grad", g) for g in G]
        As, Bs, newA, newB, mom = [A1, A2], [B1, B2], [], [], [None] * 4
        for s in range(2):
            dirs = []
            for which, (p_old, g) in enumerate(((st[4 + s], G[s]), (st[6 + s], G[2 + s]))):
                old = self.fr("mom", p_old.to(self.dt))
                left, right = self.fr("cond", self.condf(old, -1)), self.fr("cond", self.condf(old, -2))
                m_new = mg.BETA1 * old + (1.0 - mg.BETA1) * g
                mom[s + 2 * which] = m_new.to(self.mdt)
                inner = left[..., :, None] * m_new * right[..., None, :]
                dirs.append(left[..., :, None] * self.fr("polar", self.polar(inner)) * right[..., None, :])
            WA, WB = (self.fr("dirs", d.detach().contiguous() if self.detach_dirs else d.contiguous()) for d in dirs)
            tiny = torch.finfo(self.dt).tiny
            nA = self.fr("norm", torch.linalg.vector_norm(WA, dim=(-2, -1), keepdim=True).clamp_min(tiny))
            nB = self.fr("norm", torch.linalg.vector_norm(WB, dim=(-2, -1), keepdim=True).clamp_min(tiny))
            dA, dB = WA / nA, WB / nB
            if self.arm == "kdir" and t > 0:
                gd = mg.interp(meta[0], t, self.T)
                gd = gd.expand(self.C, 4) if gd.shape[0] == 1 else gd
                QB, RB, QA, RA, u, S, v = mg.svd_factors(As[s].detach(), Bs[s].detach(), self.scale)
                Uf, Vf = QB @ u, QA @ v
                UA = self.scale * Bs[s].detach() @ dA
                UB = self.scale * dB @ As[s].detach()
                qA = UA.transpose(-2, -1) @ Uf
                aB = UB @ Vf
                om = kd_M2 if s == 0 else None
                hA = mg.gn_rank1(kd_in[s], om, kd_p, Uf, qA)
                hB = mg.gn_rank1(kd_in[s], om, kd_p, aB, Vf)
                kA = mg.kdir_gains(S, hA, (qA * qA).sum(-2), gd[:, 0], gd[:, 1])
                kB = mg.kdir_gains(S, hB, (aB * aB).sum(-2), gd[:, 2], gd[:, 3])
                X_, Y_ = mg.transforms_from(RB, RA, u, v, kA, kB)
                dA, dB = X_ @ dA, dB @ Y_
            uA, uB = merged_rule_fr(self, As[s], Bs[s], dA, dB, self.lrs[t], self.scale)
            if self.arm == "c1":
                c_t = torch.exp(mg.interp(meta[0], t, self.T)).view(-1, 1, 1)
                uA, uB = c_t * uA, c_t * uB
            newA.append(As[s] + uA.to(self.dt))
            newB.append(Bs[s] + uB.to(self.dt))
        return newA + newB + mom


def merged_rule_fr(toy, A, B, dA, dB, lr_t, scale):
    """ce_mgd.merged_rule (same operations) with the step size s passed through toy.fr('merged', .)."""
    tiny = torch.finfo(A.dtype).tiny
    BtB = B.transpose(-2, -1) @ B
    AAt = A @ A.transpose(-2, -1)
    t1 = (BtB * (dA @ dA.transpose(-2, -1))).sum((-2, -1))
    t2 = ((dB.transpose(-2, -1) @ dB) * AAt).sum((-2, -1))
    t3 = ((B.transpose(-2, -1) @ dB) * (dA @ A.transpose(-2, -1))).sum((-2, -1))
    sq = (t1 + t2 + 2 * t3).clamp_min(0)
    nrm = scale * sq.sqrt()
    floor = mg.MERGED_FRO_FLOOR_FRAC * scale * (mg._sqrt0(t1) + mg._sqrt0(t2))
    den = torch.maximum(nrm, floor)
    live = den > 0
    lr_v = torch.tensor(lr_t, dtype=A.dtype, device=A.device)
    s = toy.fr("merged", torch.where(live, den.clamp_min(tiny).reciprocal() * lr_v, torch.zeros_like(den)))
    return -s.view(-1, 1, 1) * dA, -s.view(-1, 1, 1) * dB


# ---- config strings -------------------------------------------------------------------------------------------------
def parse_cfg(cfg):
    """'exact' | 'fp32pe' | 'damp<eps>' | 'eta<eta>' | combos joined by '+', e.g. 'damp0.01+eta0.01'; 'det' = DiMuon
    directions held constant in the backward (ce_mgd's detach_dirs surrogate)."""
    kw = dict(polar_bwd="pe", polar_eps=0.0, cond_eta=None, detach_dirs=False)
    for p in cfg.split("+"):
        if p == "exact":
            continue
        elif p == "fp32pe":
            kw["polar_bwd"] = "fp32"
        elif p.startswith("damp"):
            kw["polar_bwd"], kw["polar_eps"] = "damp", float(p[4:])
        elif p.startswith("eta"):
            kw["cond_eta"] = float(p[3:])
        elif p == "det":
            kw["detach_dirs"] = True
        else:
            raise ValueError(p)
    return kw


def setup():
    global FP
    torch.backends.cuda.matmul.allow_tf32 = False
    name = torch.cuda.get_device_name(0)
    if "RTX PRO 6000 Blackwell" not in name and not os.environ.get("MGDS_ALLOW_ANY_GPU"):
        raise SystemExit(f"refusing to run on {name}: CE-toy data depend on the GPU model; Blackwell only")
    from ce_rng_device_check import fingerprint
    FP = fingerprint()
    if FP != REF_FP and not os.environ.get("MGDS_ALLOW_ANY_GPU"):
        raise SystemExit(f"data fingerprint {FP!r} != reference {REF_FP!r}")
    os.makedirs(OUT, exist_ok=True)


def log(name, rec):
    rec = dict(rec, gpu=torch.cuda.get_device_name(0), fingerprint=FP, t=time.strftime("%Y-%m-%d %H:%M:%S"))
    path = os.path.join(OUT, name)
    if os.environ.get("MGDS_ALLOW_ANY_GPU"):
        path += ".scratch"
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec)[:600], flush=True)


def a_T(T):
    return mg.g_namespace(N=int(T) * B)


def toy(arm, seeds, T, cfg="exact", mode="prod", **kw):
    return SmoothToy(list(seeds), B, LR_T[int(T)], arm=arm, mode=mode, a_=a_T(T), **parse_cfg(cfg), **kw)


def theta0(arm):
    return torch.zeros(DIM[arm])


def batch_kl(arm, thetas, seeds, T, mode="prod"):
    """Final KL of every (config, seed) cell in ONE batched run (fixed composition): thetas (n_cfg, *DIM)."""
    n = thetas.shape[0]
    tt = toy(arm, [s for _ in range(n) for s in seeds], T, mode=mode)
    return tt.kl(tt.run([thetas.to("cuda", tt.dt).repeat_interleave(len(seeds), 0)])[0]).view(n, len(seeds))


def smooth_grad(arm, theta, T, cfg, seeds=FIT, mode="prod", seg=25):
    tt = toy(arm, seeds, T, cfg, mode=mode)
    f, kls, g = tt.metagrad([theta.to("cuda", tt.dt)[None]], seg=seg)
    return f.item(), kls.tolist(), g[0][0].double().cpu()


# ---- commands -------------------------------------------------------------------------------------------------------
def cmd_equiv(T=1125):
    T = int(T)
    out = {}
    for arm in ("c1", "kdir"):
        meta = [theta0(arm).cuda()[None]]
        ref = mg.Toy(list(FIT), B, LR_T[T], arm=arm, mode="prod", a_=a_T(T))
        kr = ref.kl(ref.run(meta)[0])
        for cfg in ("exact", "fp32pe", "damp0.01+eta0.01"):
            tt = toy(arm, FIT, T, cfg)
            k = tt.kl(tt.run(meta)[0])
            out[f"{arm}/{cfg}"] = (k - kr).abs().max().item()
        out[f"{arm}/kl"] = kr.tolist()
    out["pass"] = all(v == 0.0 for k, v in out.items() if not k.endswith("/kl"))
    log("equiv.jsonl", dict(T=T, maxdiff=out))


VARIANTS = {"none": set(), "polar": {"polar"}, "cond": {"cond"}, "mom": {"mom"}, "norm": {"norm"},
            "merged": {"merged"}, "grad": {"grad"}, "dirs": {"dirs"}, "polar+cond": {"polar", "cond"},
            "polar+mom": {"polar", "mom"}, "pstretch": {"pstretch"}, "protate": {"protate"},
            "pstretch+cond": {"pstretch", "cond"}, "cond+mom": {"cond", "mom"}, "allbut_grad": set(COMPONENTS) - {"grad"}}


@torch.no_grad()
def cmd_lyap(T=1125, variants="none,polar,cond,mom,norm,merged,grad,dirs,polar+cond", seeds="100,101,102",
             eps=1e-7, mode="fp64"):
    """Benettin: a state tangent delta (all 8 state tensors, Euclidean) is propagated through one step of the
    linearised map by the difference of two runs, then renormalised to |delta| = eps |state| each step. Per-step
    growth ln(|delta_{t+1}| / |delta_t|); its mean over a window is the finite-time Lyapunov exponent there, i.e. the
    per-step log growth of the metagradient's adjoint. Block j's frozen components take block 0's (reference) values."""
    T, eps = int(T), float(eps)
    names = variants.split(",")
    seeds = [int(s) for s in seeds.split(",")]
    freeze = [set()] + [VARIANTS[n] for n in names]
    nb, ns = len(freeze), len(seeds)
    tt = SmoothToy([s for _ in range(nb) for s in seeds], B, LR_T.get(T, 0.55), arm="base", mode=mode,
                   a_=a_T(T), freeze=freeze)
    gens = tt.new_gens()
    st = [p.clone() for p in tt.init]
    gen0 = torch.Generator(device="cuda").manual_seed(5)
    view = lambda p: p.view(nb, ns, -1)

    def renorm(st, first=False):
        ref = [view(p)[0] for p in st]
        d = [view(p)[1:] - r[None] for p, r in zip(st, ref)] if not first else \
            [torch.randn(view(p)[1:].shape, generator=gen0, device="cuda", dtype=p.dtype) for p in st]
        dn = torch.sqrt(sum((x.double() ** 2).sum(-1) for x in d))           # (nb-1, ns)
        sn = torch.sqrt(sum((r.double() ** 2).sum(-1) for r in ref))          # (ns,)
        tgt = eps * sn.clamp_min(1.0)
        new = []
        for p, r, x in zip(st, ref, d):
            sc = (tgt[None] / dn.clamp_min(1e-300)).to(p.dtype)[..., None]
            q = torch.cat([r[None], r[None] + x * sc]).view(p.shape)
            new.append(q)
        return new, dn, tgt
    st, _, tgt = renorm(st, first=True)
    logg, kap = [], []
    for t in range(T):
        X, Y = tt.data(gens)
        st = tt.step(st, t, [], X, Y, graph=False)
        st, dn, tg_new = renorm(st)
        logg.append(torch.log(dn / tgt[None]).mean(-1).tolist())        # mean over seeds, per variant
        tgt = tg_new
        if t % 25 == 0 or t < 30:                                            # conditioning of the polar input
            kap.append((t, polar_input_stats(tt, st)))
    wins = [(0, 10), (10, 30), (30, 100), (100, 300), (300, 700), (700, T)]
    lg = torch.tensor(logg)
    res = {n: {f"{a}-{b}": lg[a:b, j].mean().item() for a, b in wins if a < T} for j, n in enumerate(names)}
    for j, n in enumerate(names):
        res[n]["total"] = lg[:, j].sum().item()
    log("lyap.jsonl", dict(T=T, mode=mode, eps=eps, seeds=seeds, windows=res, series=lg.tolist(), polar_input=kap))


@torch.no_grad()
def polar_input_stats(tt, st):
    """Reference block: s_min / s_max of the Polar Express input (conditioned new momentum ~ conditioned old momentum
    here) and the smallest conditioner input energy ratio, per factor, mean over seeds."""
    out = {}
    for i, nm in enumerate(("A1", "A2", "B1", "B2")):
        m = st[4 + i].view(tt.nb, tt.nper, *st[4 + i].shape[1:])[0].double()
        if m.abs().max() == 0:
            continue
        l_, r_ = mg.cond(m, -1), mg.cond(m, -2)
        inner = l_[..., :, None] * m * r_[..., None, :]
        S = torch.linalg.svdvals(inner)
        e = (m * m).sum(-1)
        out[nm] = dict(smin_over_smax=(S[..., -1] / S[..., 0]).mean().item(),
                       s2_over_smax=(S[..., S.shape[-1] // 2] / S[..., 0]).mean().item(),
                       emin_over_emax=(e.amin(-1) / e.amax(-1)).mean().item())
    return out


def cmd_growth(arm, cfgs, Ts, mode="prod"):
    """Ladder in T at the T1125 base lr 0.55 for every T (linear decay to 0 over each T)."""
    for T in [int(x) for x in Ts.split(",")]:
        LR_T[T] = 0.55
        for cfg in cfgs.split(","):
            t0 = time.time()
            f, kls, g = smooth_grad(arm, theta0(arm), T, cfg, mode=mode)
            log("growth.jsonl", dict(arm=arm, cfg=cfg, T=T, mode=mode, lr=LR_T[T], f=f, gnorm=g.norm().item(),
                                     g=g.tolist(), sec=time.time() - t0))


def cmd_fd(arm, cfg, T, eps="0.03,0.1,0.3", theta=None, tag=""):
    """At theta (init by default): smoothed gradient g (FIT, 3-cell batch), then the real objective (prod forward)
    at theta and theta -/+ e u (u = g / |g|) for each e, all in ONE batch on FIT seeds. Predicted decrease e |g| vs
    realized f(theta) - f(theta - e u); slope ratio = realized central slope / |g|."""
    T = int(T)
    th = theta0(arm) if theta is None else theta
    t0 = time.time()
    f, _, g = smooth_grad(arm, th, T, cfg)
    sec = time.time() - t0
    u = (g / g.norm()).float()
    es_ = [float(e) for e in eps.split(",")]
    pts = [th]
    for e in es_:
        pts += [th - e * u, th + e * u]
    kl = batch_kl(arm, torch.stack(pts), FIT, T)
    F = kl.mean(1).tolist()
    rows = []
    for i, e in enumerate(es_):
        fm, fp = F[1 + 2 * i], F[2 + 2 * i]
        # paired per seed SE of the decrease
        dec = (kl[0] - kl[1 + 2 * i]).tolist()
        m = sum(dec) / 3
        se = (sum((x - m) ** 2 for x in dec) / 2) ** 0.5 / 3 ** 0.5
        rows.append(dict(eps=e, pred=e * g.norm().item(), realized=F[0] - fm, realized_se=se,
                         slope_real=(fp - fm) / (2 * e), ratio=(fp - fm) / (2 * e) / g.norm().item()))
    log("fd.jsonl", dict(arm=arm, cfg=cfg, T=T, tag=tag, f_smooth_batch=f, f0=F[0], gnorm=g.norm().item(),
                         g=g.tolist(), sec_grad=sec, rows=rows))


def cmd_gsmooth(arm, cfg, T, hs="0.01,0.1"):
    """Gradient stability (a backward analogue of paper Def. 2; Def. 2 itself is a property of the forward, which
    the backward-only smoothings leave unchanged): cos(g(z), g(z + h v)), v a fixed random unit direction."""
    T = int(T)
    gen = torch.Generator().manual_seed(11)
    v = torch.randn(DIM[arm], generator=gen)
    v = v / v.norm()
    _, _, g0 = smooth_grad(arm, theta0(arm), T, cfg)
    out = []
    for h in [float(x) for x in hs.split(",")]:
        _, _, gh = smooth_grad(arm, theta0(arm) + h * v, T, cfg)
        out.append(dict(h=h, cos=(g0 @ gh / (g0.norm() * gh.norm())).item() if g0.dim() == 1 else
                        ((g0 * gh).sum() / (g0.norm() * gh.norm())).item(), ratio=(gh.norm() / g0.norm()).item()))
    log("gsmooth.jsonl", dict(arm=arm, cfg=cfg, T=T, rows=out))


# ---- PES ------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def run_windows(arm, per, seeds, T, w_):
    """One batched run; config i uses metaparameters per[k][i] in window k (steps k w_ .. (k + 1) w_ - 1).
    Returns final KL (n_cfg, n_seeds)."""
    n, ns = per[0].shape[0], len(seeds)
    tt = toy(arm, [s for _ in range(n) for s in seeds], T)
    gens = tt.new_gens()
    st = [p.clone() for p in tt.init]
    for t in range(T):
        th = per[t // w_].to("cuda", tt.dt).repeat_interleave(ns, 0)
        X, Y = tt.data(gens)
        st = tt.step(st, t, [th], X, Y, graph=False)
    return tt.kl(st).view(n, ns)


def cmd_pes(arm, T, W, sigma, P, reps="2"):
    """PES (Vicol et al. 2021; the meta-trainer of 2209.11208 App. B) for a terminal objective F = mean final FIT
    KL. Each particle draws a fresh perturbation e^k ~ N(0, s^2 I) in every truncation window k (antithetic pairs
    +e^k / -e^k), unrolls persistently with theta + e^k in window k, and accumulates xi = sum_k e^k. The PES estimate
    of grad E[F(theta + e)] (independent noise per window) is g = sum_i xi_i F_i / (N s^2), N = 2P particles. With
    a terminal loss every window's partial PES estimate except the last is zero, so the online PES sum equals this
    one-shot form. Full-unroll ES (one perturbation for the whole run) is the case W = T. Both are computed `reps`
    times with independent noise (the cos between replicates is each estimator's own noise ceiling)."""
    T, W, sigma, P, reps = int(T), int(W), float(sigma), int(P), int(reps)
    gen = torch.Generator().manual_seed(1000 + W)
    out = []
    for rep in range(reps):
        for w_, kind in ((W, "pes"), (T, "es")):
            nw = math.ceil(T / w_)
            eps = torch.randn((nw, P) + DIM[arm], generator=gen) * sigma
            per = [torch.cat([eps[k], -eps[k]]) for k in range(nw)]
            t0 = time.time()
            kl = run_windows(arm, per, FIT, T, w_).mean(1).double().cpu()
            xi = sum(per).double()
            g = (xi * (kl - kl.mean()).view(-1, *([1] * len(DIM[arm])))).sum(0) / (2 * P * sigma ** 2)
            out.append(dict(rep=rep, kind=kind, W=w_, nwin=nw, g=g.tolist(), gnorm=g.norm().item(), F=kl.tolist(),
                            sec=time.time() - t0))
            print(kind, rep, g.norm().item(), time.time() - t0, flush=True)
    log("pes.jsonl", dict(arm=arm, T=T, W=W, sigma=sigma, P=P, est=out))


# ---- meta-optimisation ----------------------------------------------------------------------------------------------
def cmd_mgd(tag, arm, cfg, T, meta_lr, steps, init=""):
    """Normalised gradient descent on the smoothed metagradient: theta <- theta - meta_lr g / |g| (a trust-region
    step; |g| carries the smoothing's scale, not the objective's). Each meta-step logs f (3-cell batch, FIT) and the
    gradient; the real FIT objective of every iterate is read afterwards in one fixed-composition batch (cmd_traj)."""
    T, meta_lr, steps = int(T), float(meta_lr), int(steps)
    th = theta0(arm) if not init else torch.tensor(json.load(open(os.path.join(OUT, f"mgd_{init}.json")))["theta"])
    path = f"mgd_{tag}.jsonl"
    log(path, dict(kind="config", tag=tag, arm=arm, cfg=cfg, T=T, lr=LR_T[T], meta_lr=meta_lr, steps=steps,
                   init=init, theta0=th.tolist(), argv=sys.argv))
    thetas = [th.clone()]
    for k in range(steps):
        t0 = time.time()
        f, kls, g = smooth_grad(arm, th, T, cfg)
        th = th - meta_lr * (g / g.norm()).float()
        thetas.append(th.clone())
        log(path, dict(kind="step", mstep=k + 1, f_prev=f, gnorm=g.norm().item(), theta=th.tolist(),
                       sec=time.time() - t0))
    json.dump(dict(tag=tag, arm=arm, cfg=cfg, T=T, theta=th.tolist(), thetas=[x.tolist() for x in thetas]),
              open(os.path.join(OUT, f"mgd_{tag}.json"), "w"))


def cmd_traj(tag):
    """Real (prod) FIT objective of every MGD iterate, in one batch (fixed composition)."""
    d = json.load(open(os.path.join(OUT, f"mgd_{tag}.json")))
    ths = torch.tensor(d["thetas"])
    kl = batch_kl(d["arm"], ths, FIT, d["T"])
    log("traj.jsonl", dict(tag=tag, arm=d["arm"], T=d["T"], f=kl.mean(1).tolist(), kl=kl.tolist()))


def cmd_select(arm, tags):
    """PREREG: the iterate with the lowest real FIT objective over the runs `tags` (traj.jsonl) -> mgd_<arm>_best.json."""
    best = None
    for r in _rows("traj.jsonl"):
        if r["tag"] not in tags.split(","):
            continue
        d = json.load(open(os.path.join(OUT, f"mgd_{r['tag']}.json")))
        assert d["arm"] == arm
        for m, f in enumerate(r["f"]):
            if best is None or f < best[0]:
                best = (f, r["tag"], m, d["thetas"][m], d["T"])
    f, tag, m, th, T = best
    json.dump(dict(tag=f"{arm}_best", arm=arm, T=T, theta=th, thetas=[th], source=dict(tag=tag, mstep=m, f_fit=f)),
              open(os.path.join(OUT, f"mgd_{arm}_best.json"), "w"))
    log("select.jsonl", dict(arm=arm, tags=tags, tag=tag, mstep=m, f_fit=f, theta=th))


def cmd_final(tags, T="1125", n_cfg="4"):
    """Last iterates on UNSEEN and on FIT seeds, paired vs base. One batch per arm, each with the same composition
    (n_cfg configs x 3 seeds; config 0 = base = theta 0, which equals dimuon_mfro bit for bit (equiv); padding = base),
    so arms compare across batches of identical composition."""
    T, n_cfg = int(T), int(n_cfg)
    by_arm = {}
    for t in tags.split(","):
        d = json.load(open(os.path.join(OUT, f"mgd_{t}.json")))
        by_arm.setdefault(d["arm"], []).append((t, torch.tensor(d["theta"])))
    for arm, lst in by_arm.items():
        ths = [theta0(arm)] + [x for _, x in lst]
        ths += [theta0(arm)] * (n_cfg - len(ths))
        for which, seeds in (("unseen", UNSEEN), ("fit", FIT)):
            kl = batch_kl(arm, torch.stack(ths), seeds, T)
            rows = {}
            for i, (t, _) in enumerate(lst):
                d = (kl[1 + i] - kl[0]).tolist()
                m = sum(d) / 3
                se = (sum((x - m) ** 2 for x in d) / 2) ** 0.5 / 3 ** 0.5
                rows[t] = dict(kl=kl[1 + i].tolist(), diff=m, se=se, per_seed=d)
            log("final.jsonl", dict(arm=arm, T=T, which=which, n_cfg=n_cfg, seeds=list(seeds), base=kl[0].tolist(),
                                    pad=kl[len(lst) + 1:].tolist(), rows=rows))


def _rows(name):
    p = os.path.join(OUT, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def _cos(a, b):
    a, b = torch.tensor(a, dtype=torch.float64).flatten(), torch.tensor(b, dtype=torch.float64).flatten()
    return (a @ b / (a.norm() * b.norm())).item()


def cmd_summary():
    """Tables from results/lora_teacher_ce/mgds/*.jsonl (the deliverable's appendix)."""
    P_ = print
    P_(PREREG)
    fps = sorted({r["fingerprint"] for f in os.listdir(OUT) if f.endswith(".jsonl") for r in _rows(f)})
    P_(f"# hardware fingerprint of every record: {fps}")
    P_("\n## A. Equivalence: SmoothToy forward (each smoothing config) vs ce_mgd.Toy, prod, FIT seeds, T1125, |diff| max")
    for r in _rows("equiv.jsonl"):
        P_("  " + "  ".join(f"{k} {v:.1e}" for k, v in r["maxdiff"].items() if not k.endswith("/kl") and k != "pass")
           + f"  PASS={r['maxdiff']['pass']}")
    P_("\n## B. Per-step growth of the state tangent (fp64 Benettin, base dimuon_mfro lr 0.55 T1125, FIT seeds, mean")
    P_("##    over seeds): mean ln(|delta_t+1| / |delta_t|) per window; 'total' = sum over all steps (ln of the")
    P_("##    end-to-end amplification). Frozen component = its derivative set to 0 (forward unchanged).")
    for r in _rows("lyap.jsonl"):
        w = r["windows"]
        keys = list(next(iter(w.values())).keys())
        P_("  frozen          " + " ".join(f"{k:>9s}" for k in keys))
        for n, v in w.items():
            P_(f"  {n:15s} " + " ".join(f"{v[k]:+9.3f}" for k in keys))
        P_("  Polar Express input conditioning (reference run; s_min / s_max of the conditioned momentum, per factor):")
        for t, d in r["polar_input"]:
            if t in (1, 2, 5, 10, 25, 100, 500, 1100) or t == r["polar_input"][-1][0]:
                P_(f"    t {t:4d}: " + " ".join(f"{k} {v['smin_over_smax']:.3f}" for k, v in d.items()))
    P_("\n## C. |smoothed metagradient| at the init vs horizon T (FIT seeds, lr 0.55 at every T, prod forward)")
    gr = {}
    for r in _rows("growth.jsonl"):
        gr.setdefault((r["arm"], r["cfg"]), {})[r["T"]] = r["gnorm"]
    Ts = sorted({T for v in gr.values() for T in v})
    P_("  arm  cfg              " + " ".join(f"{'T' + str(T):>10s}" for T in Ts))
    for (arm, cfg), v in gr.items():
        P_(f"  {arm:4s} {cfg:16s} " + " ".join(f"{v[T]:10.2e}" if T in v else f"{'-':>10s}" for T in Ts))
    P_("\n## D. Predictiveness: real (prod) FIT objective along -g/|g| at step e, one batch per row; pred = e |g|;")
    P_("##    realized = f(0) - f(-e u) (paired SE over 3 FIT seeds); ratio = central slope (f(+e u) - f(-e u)) / 2e / |g|")
    for r in _rows("fd.jsonl"):
        P_(f"  {r['arm']:4s} {r['cfg']:12s} T{r['T']:<5d}{r.get('tag', '')} |g| {r['gnorm']:.2e} f0 {r['f0']:.6f}")
        for x in r["rows"]:
            P_(f"      e {x['eps']:<5g} pred {x['pred']:+.2e} realized {x['realized']:+.2e} ± {x['realized_se']:.1e}"
               f"  slope ratio {x['ratio']:+.2f}")
    P_("\n## E. Gradient stability (backward analogue of Def. 2): cos(g(z), g(z + h v)), |g(z+hv)| / |g(z)|")
    for r in _rows("gsmooth.jsonl"):
        P_(f"  {r['arm']:4s} {r['cfg']:12s} T{r['T']}: " + "  ".join(
            f"h {x['h']:g}: cos {x['cos']:+.3f} ratio {x['ratio']:.2f}" for x in r["rows"]))
    P_("\n## F. Estimator agreement at the init (cosines). PES = per-window perturbations accumulated (W steps);")
    P_("##    ES = one perturbation for the run; 'rep' = two independent noise draws; smoothed = growth.jsonl gradient")
    zo = os.path.join(RES, "zo")
    for r in _rows("pes.jsonl"):
        arm, T = r["arm"], r["T"]
        est = r["est"]
        # smoothed gradients at the same horizon AND base lr as the PES run (growth ladder: lr 0.55 at every T; fd: LR_T)
        smg = {x["cfg"]: x["g"] for x in _rows("growth.jsonl") if x["arm"] == arm and x["T"] == T
               and x["lr"] == LR_T[T]}
        smg.update({x["cfg"] + "(fd)": x["g"] for x in _rows("fd.jsonl") if x["arm"] == arm and x["T"] == T
                    and x["cfg"] + "(fd)" not in smg and x["cfg"] not in smg})
        P_(f"  {arm} T{T} W {r['W']} sigma {r['sigma']} pairs {r['P']}: " + ", ".join(
            f"{e['kind']}{e['rep']} |g| {e['gnorm']:.2e}" for e in est))
        by = {(e["kind"], e["rep"]): e["g"] for e in est}
        for (k1, r1), (k2, r2) in (((("pes", 0), ("pes", 1))), (("es", 0), ("es", 1)), (("pes", 0), ("es", 0)),
                                   (("pes", 1), ("es", 1)), (("pes", 0), ("es", 1)), (("pes", 1), ("es", 0))):
            if (k1, r1) in by and (k2, r2) in by:
                P_(f"     cos({k1}{r1}, {k2}{r2}) {_cos(by[(k1, r1)], by[(k2, r2)]):+.3f}")
        for cfg, g in smg.items():
            P_(f"     cos(smoothed {cfg}, .): " + " ".join(f"{k}{rr} {_cos(g, v):+.3f}" for (k, rr), v in by.items()))
        zofile = {("c1", 1125): "es_c1_s0.1.jsonl", ("kdir", 1125): "es_kdir_s0.3.jsonl",
                  ("c1", 225): "es_T225_gc_c1.jsonl", ("kdir", 225): "es_T225_gc_kdir.jsonl"}.get((arm, T))
        if zofile and os.path.exists(os.path.join(zo, zofile)):
            st = [json.loads(l) for l in open(os.path.join(zo, zofile))]
            g_es = [x for x in st if x["kind"] == "step"][0]["g"]
            P_(f"     ES-run gradient at init ({zofile}, 12 pairs): " + " ".join(
                f"{k}{rr} {_cos(g_es, v):+.3f}" for (k, rr), v in by.items()) + " " +
               " ".join(f"smoothed {c} {_cos(g_es, g):+.3f}" for c, g in smg.items()))
    P_("\n## G. Meta-optimisation (normalised steps on the smoothed metagradient), real FIT objective per iterate")
    for r in _rows("traj.jsonl"):
        f = r["f"]
        P_(f"  {r['tag']} ({r['arm']} T{r['T']}): f(m) " + " ".join(f"{m}:{v:.6f}" for m, v in enumerate(f))
           + f"  | f(0) - f(end) {f[0] - f[-1]:+.2e}")
    P_("\n## H. Final iterate vs base, paired per seed, one batch per arm (identical composition)")
    for r in _rows("final.jsonl"):
        for t, x in r["rows"].items():
            P_(f"  {r['which']:6s} {t:18s} KL " + " ".join(f"{v:.6f}" for v in x["kl"]) + " | base " +
               " ".join(f"{v:.6f}" for v in r["base"]) + f" | diff {x['diff']:+.6f} ± {x['se']:.6f}")
    P_("\n## I. Learned schedules")
    for f in sorted(os.listdir(OUT)):
        if f.startswith("mgd_") and f.endswith(".json"):
            d = json.load(open(os.path.join(OUT, f)))
            th = d["theta"]
            if d["arm"] == "c1":
                P_(f"  {d['tag']}: c_k = " + " ".join(f"{math.exp(v):.3f}" for v in th))
            else:
                for i, nm in enumerate(("gamma_A", "delta_A", "gamma_B", "delta_B")):
                    P_(f"  {d['tag']}: {nm}(t) = " + " ".join(f"{row[i]:+.3f}" for row in th))


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    if cmd != "summary":
        setup()
    dict(equiv=cmd_equiv, lyap=cmd_lyap, growth=cmd_growth, fd=cmd_fd, gsmooth=cmd_gsmooth, pes=cmd_pes,
         mgd=cmd_mgd, traj=cmd_traj, final=cmd_final, select=cmd_select, summary=cmd_summary)[cmd](*rest)

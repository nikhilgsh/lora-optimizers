"""Score a per-factor d-side metric Y (a "rule") on the whole-network noisy-quadratic model of
docs/notes/polar_step_flow.md §5i, at a saved training state.

Model (§5i). All factors stacked into w; J the Jacobian of the logits, H_out the per-token softmax curvature
diag(p) - p pᵀ weighted by the loss's token weights, G := Jᵀ H_out J (Gauss–Newton), ḡ the mean gradient, ζ the
minibatch noise. A rule enters only through its d-side metric Y = S Sᵀ on every pair side; the step on one side
(rows x: A is r x d_in, Bᵀ is r x d_out) is a linear direction W(x) followed by the merged Frobenius magnitude rule
(`optim.merged_fro_step`, one scale s per pair, lr_eff = lr η(t)):

    linR  (default)  W(x) = R̄^-1/2 x Y,   R̄ = mean_b g_b Y g_bᵀ - ḡ Y ḡᵀ (sample covariance, n/(n-1))
    lin              W(x) = Cr^-1/2 x Y,   Cr from the moment shares (identity on sides without shares)
    polar            W(x) = msign(x S) Sᵀ  (the actual polar step; exact msign via the r x r Gram)

The linear preconditioner of a side is P_side = c̄_side · (R ⊗ Y) (R the row whitener of the form), with
c̄_side = mean_b s_b / ‖W_side(ζ_b)‖_F over all noise samples b, so that Δ(ζ) ≈ -P ζ at the noise-set magnitude.

Outputs per state and rule (one sample b = one B16 noise gradient ζ_b = g_b - ḡ; ± are SEs over samples / probes):

    π     progress         Σ_side c̄_side · ½(⟨ḡ₂, W(ḡ₁)⟩ + ⟨ḡ₁, W(ḡ₂)⟩), ḡ₁, ḡ₂ the even / odd-b halves (no noise bias):
                           the first-order loss decrease of the linear step -P ḡ
    N     noise injection  mean_b ‖J Δ(ζ_b)‖²_{H_out} = mean_b Δ_bᵀ G Δ_b on the eval set; the injected loss is ½N
    N_in  within-pair part mean_b ‖J (σ_b∘Δ_b)‖²_{H_out}, σ_b iid ±1 per pair (cross-pair terms cancel in E_σ)
    χ     cross-pair share 1 - N_in / N
    F     floor coefficient tr(H_out K_P) = tr(G P) = E_v ‖J M v‖²_{H_out}, M Mᵀ = P, v Rademacher (Hutchinson);
                           M v = √c̄ · R^{1/2} v Sᵀ per side (R^{1/2} = R̄^-1/4 for linR)
    split per-pair rows of N: ⟨(G Δ)_p, Δ_p⟩ (sums to N), summed per module type
    qa    (optional) exact ⟨g(w + Δ) - g(w), Δ⟩, the full-Hessian counterpart of N

Rule API: a callable rule(state, idx, side) -> Metric (see RULES); a new metric is a few lines.

Validated pieces come from results/kp_test/kp.py (step forms, merged-Fro step, GN central difference, progress,
batch selection), results/signflip/flip.py (per-pair sign flips) and results/curv_split/split.py (per-pair rows).
"""
import math
import os
import re
import time

import torch
import torch.nn.functional as Fn

from lora_playground.applied_metric import Checkpoint, pair_index, rdinv, side
from lora_playground.optim import merged_fro_step

f64 = torch.float64
LINEAR_KINDS = ("linR", "lin")


def psd_pow(M, p, rel_floor=1e-14):
    """M^p for a symmetric PSD M, eigenvalues floored at rel_floor · max (kp_test's jfun.psd_sqrt_inv at p = -1/2)."""
    e, V = torch.linalg.eigh(0.5 * (M + M.T))
    return (V * e.clamp_min(e.max() * rel_floor).pow(p)) @ V.T


def eta_linear(step, max_steps=9000):
    """η(t) = 1 - t / max_steps: hold_power with hold_frac 0 and decay_power 1 (the runs scored here)."""
    return 1.0 - step / max_steps


# ── metrics ────────────────────────────────────────────────────────────────────────────────────────────────────────
class Metric:
    """A d-side metric Y = S Sᵀ applied to row blocks v (n x d).

    Low-rank-plus-diagonal form (the tracker's): S = diag(Dinv) X, X = I + U diag(λ^-1/2 - 1) Uᵀ (U used as stored).
    Dense form: S given (d x d). Dinv None means unit diagonal; U None means X = I.
    """

    def __init__(self, Dinv=None, U=None, lam=None, S=None, info=None):
        self.Dinv, self.U, self.lam, self.Sd = Dinv, U, lam, S
        self.a = None if U is None else lam.rsqrt() - 1.0
        self.info = info or {}

    def to(self, dev, dtype):
        cv = lambda t: None if t is None else t.to(dev, dtype)
        return Metric(cv(self.Dinv), cv(self.U), cv(self.lam), cv(self.Sd), self.info)

    def _X(self, v):
        return v if self.U is None else v + ((v @ self.U) * self.a) @ self.U.T

    def S(self, v):                       # v S
        if self.Sd is not None:
            return v @ self.Sd
        return self._X(v if self.Dinv is None else v * self.Dinv)

    def St(self, v):                      # v Sᵀ
        if self.Sd is not None:
            return v @ self.Sd.T
        w = self._X(v)
        return w if self.Dinv is None else w * self.Dinv

    def Y(self, v):                       # v Y
        return self.St(self.S(v))

    def dense_S(self, d, dtype=f64, device="cpu"):
        return self.S(torch.eye(d, dtype=dtype, device=device))


class ScoreState:
    """A checkpoint plus optional moment shares (results/t_vs_gn jfun_accum outputs: L{layer}_{module}_{side}.pt)."""

    def __init__(self, ckpt, share_dirs=(), dev="cpu", dtype=torch.float32):
        self.ck = ckpt if isinstance(ckpt, Checkpoint) else Checkpoint(ckpt)
        self.dev, self.dtype = torch.device(dev), dtype
        self.share_dirs = list(share_dirs)
        self.share_files = {}
        if self.share_dirs:
            for fn in sorted(os.listdir(self.share_dirs[0])):
                m = re.match(r"L(\d+)_(\w+_proj)_([AB])\.pt$", fn)
                if m:
                    idx = 7 * int(m.group(1)) + ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                                 "down_proj"].index(m.group(2))
                    self.share_files[(idx, m.group(3))] = [os.path.join(d, fn) for d in self.share_dirs]
        self._mom = {}

    def moments(self, idx, s):
        """(M, Cr, n) of one side from its shares (fp64 on self.dev): M = raw E[GᵀG] (d x d, kp_test's polon-like
        input), Cr = centered r x r noise covariance (jfun.moments). None if the side has no shares."""
        if (idx, s) not in self.share_files:
            return None
        if (idx, s) in self._mom:
            return self._mom[(idx, s)]
        n = 0
        sG = sGG = sGtG = None
        for p in self.share_files[(idx, s)]:
            o = torch.load(p, weights_only=False, map_location=self.dev)
            r = o["zsum_emp"].shape[0]
            nh = o["n_half"]
            n += sum(nh)
            a = o["zsum_emp"].to(f64) * r ** 0.5
            b = o["rrsum_emp"].to(f64) * r
            c = (o["emp_h0"].to(f64) * nh[0] + o["emp_h1"].to(f64) * nh[1]) * r
            sG, sGG, sGtG = (a, b, c) if sG is None else (sG + a, sGG + b, sGtG + c)
            del o
        G = sG / n
        Cr = (sGG / n - G @ G.T) * n / (n - 1)
        out = (sGtG / n, Cr, n)
        self._mom[(idx, s)] = out
        return out


def rule_cand(state, idx, s):
    f = side(state.ck, idx, s, "cand", dev=state.dev, dtype=state.dtype)
    return Metric(f["Dinv"], f["U"], f["lam"], info={"l": f["l"].item()})


def rule_l1(state, idx, s):
    """The candidate's tracker deployed at level 1: λ = K (`--lowrank_track_level_one`)."""
    f = side(state.ck, idx, s, "cand", dev=state.dev, dtype=state.dtype)
    return Metric(f["Dinv"], f["U"], f["K"], info={"l": f["l"].item()})


def rule_identity(state, idx, s):
    return Metric()


def rule_qinv(state, idx, s):
    """Diagonal only: Y = diag(Dc)^-1, Dc = (q + δ q_max) / q_max (the tracker's whitening, no low-rank part)."""
    q = state.ck.ps[idx]["Q" if s == "A" else "P"].to(state.dev, state.dtype)
    return Metric(rdinv(q, state.ck.delta))


def rule_polonlike(state, idx, s):
    """Level 1 with U, K = exact top-k eigenpairs of the q-whitened T = c Dc^-1/2 M Dc^-1/2, M = raw E[GᵀG] from the
    shares, Dc = q + δ q_max, c = ((d - k) ℓ + ΣK) / tr(Dc^-1/2 M Dc^-1/2) (the tracker's trace-conserving units);
    the candidate's Dinv. Sides without shares: the ℓ := 1 metric (info["fallback"] = True). kp_test prep."""
    mom = state.moments(idx, s)
    if mom is None:
        m = rule_l1(state, idx, s)
        m.info["fallback"] = True
        return m
    M = mom[0]
    f = side(state.ck, idx, s, "cand", dev=state.dev, dtype=f64)
    q = state.ck.ps[idx]["Q" if s == "A" else "P"].to(state.dev, f64)
    Dc = q + state.ck.delta * q.max()
    Th = M / Dc.sqrt()[:, None] / Dc.sqrt()[None, :]
    k, d = f["K"].shape[0], Th.shape[0]
    ev, V = torch.linalg.eigh(Th.float())
    ev, V = ev.flip(0)[:k].double(), V.flip(1)[:, :k]
    c = ((d - k) * f["l"].item() + f["K"].sum().item()) / Th.trace().item()
    ov = ((f["U"].T @ V.double()).norm() ** 2 / k).item()
    return Metric(f["Dinv"].to(state.dtype), V.to(state.dtype), (c * ev).to(state.dtype),
                  info={"fallback": False, "subspace_overlap_vs_cand": ov, "c": c})


RULES = {"cand": rule_cand, "l1": rule_l1, "polonlike": rule_polonlike, "I": rule_identity, "qinv": rule_qinv}


# ── network interface ──────────────────────────────────────────────────────────────────────────────────────────────
class Network:
    """What the scorer needs from a network. Factor dicts are {name: (B_like (d_out x r), A_like (r x d_in))}.

    names: pair names in a fixed order; fac: {name: (B, A)}; module_of(name) -> module type.
    grad(batches, dfac=None)   factor gradient of the mean loss over `batches` at w (+ dfac)
    gn(dfac)                   Δᵀ G Δ on the eval set (G = Jᵀ H_out J)
    gn_split(dfac)             (Δᵀ G Δ, {name: ⟨(G Δ)_name, Δ_name⟩})
    exact(dfac, g0)            (⟨g(w+Δ) - g(w), Δ⟩, per-name split); g0 = grad(eval) at w
    """
    names = ()
    fac = {}

    def module_of(self, name):
        return name.split(".")[-1]


def fdot(x, y, names):
    return sum((x[n][0] * y[n][0]).sum() + (x[n][1] * y[n][1]).sum() for n in names).item()


class Scorer:
    """The rule-dependent part of the model: row whiteners, steps, progress, injection, floor probes.

    metrics: {rule: {(i, side): Metric}} with i the position of the pair in net.names.
    lr_eff: lr η(t) of the merged Frobenius rule. Cr_isqrt: {(i, side): Cr^-1/2} for the lin form.
    """

    def __init__(self, net, metrics, lr_eff, kinds=("linR",), Cr_isqrt=None, rules=None):
        self.net, self.metrics, self.lr_eff = net, metrics, float(lr_eff)
        self.kinds = tuple(kinds)
        self.rules = tuple(rules or metrics)
        self.Cr_isqrt = Cr_isqrt or {}
        self.names = list(net.names)
        self.n_acc = 0
        any_ = next(iter(net.fac.values()))[0]
        self.dev, self.dtype = any_.device, any_.dtype
        self.gsum = {n: (torch.zeros_like(net.fac[n][0]), torch.zeros_like(net.fac[n][1])) for n in self.names}
        self.ghalf = [{n: (torch.zeros_like(net.fac[n][0]), torch.zeros_like(net.fac[n][1])) for n in self.names}
                      for _ in range(2)]
        self.nhalf = [0, 0]
        self.Racc = {R: {} for R in self.rules} if "linR" in self.kinds else None
        self.Ri, self.Ri4, self.Ci4 = {}, {}, {}

    # rows of a factor-space dict entry: A side = rows of A, B side = rows of Bᵀ
    @staticmethod
    def side_rows(x, n):
        return {"A": x[n][1], "B": x[n][0].T}

    # ── pass 1 ──
    def accumulate(self, b, gb):
        with torch.no_grad():
            for n in self.names:
                for j in (0, 1):
                    self.gsum[n][j].add_(gb[n][j])
                    self.ghalf[b % 2][n][j].add_(gb[n][j])
            self.nhalf[b % 2] += 1
            self.n_acc += 1
            if self.Racc is not None:
                for R in self.rules:
                    for i, n in enumerate(self.names):
                        for s, x in self.side_rows(gb, n).items():
                            z = self.metrics[R][(i, s)].S(x)
                            acc = self.Racc[R].get((i, s))
                            self.Racc[R][(i, s)] = z @ z.T if acc is None else acc.add_(z @ z.T)

    def export_partial(self):
        """This shard's pass-1 sums (CPU) for merge_partials: halves, counts, R̄ accumulators."""
        cpu = lambda d: {k: (v[0].cpu(), v[1].cpu()) for k, v in d.items()}
        return {"ghalf": [cpu(h) for h in self.ghalf], "nhalf": list(self.nhalf), "n_acc": self.n_acc,
                "Racc": None if self.Racc is None else {R: {k: v.cpu() for k, v in d.items()}
                                                         for R, d in self.Racc.items()}}

    def merge_partials(self, parts):
        """Replace the pass-1 sums by the sum of all shards' exports (one shared noise pass across shards)."""
        dev = lambda t: t.to(self.dev)
        self.ghalf = [{n: tuple(sum(dev(p["ghalf"][h][n][j]) for p in parts) for j in (0, 1)) for n in self.names}
                      for h in (0, 1)]
        self.gsum = {n: (self.ghalf[0][n][0] + self.ghalf[1][n][0], self.ghalf[0][n][1] + self.ghalf[1][n][1])
                     for n in self.names}
        self.nhalf = [sum(p["nhalf"][h] for p in parts) for h in (0, 1)]
        self.n_acc = sum(p["n_acc"] for p in parts)
        if self.Racc is not None:
            self.Racc = {R: {k: sum(dev(p["Racc"][R][k]) for p in parts) for k in parts[0]["Racc"][R]}
                         for R in self.rules}

    def finalize(self):
        n_ = self.n_acc
        self.gbar = {n: (self.gsum[n][0] / n_, self.gsum[n][1] / n_) for n in self.names}
        self.gh = [{n: (h[n][0] / c, h[n][1] / c) for n in self.names} for h, c in zip(self.ghalf, self.nhalf)]
        del self.gsum, self.ghalf
        if self.Racc is not None:
            for R in self.rules:
                for i, n in enumerate(self.names):
                    for s, x in self.side_rows(self.gbar, n).items():
                        z = self.metrics[R][(i, s)].S(x)
                        Rb = (self.Racc[R][(i, s)] / n_ - z @ z.T).to(f64) * n_ / (n_ - 1)
                        self.Ri[(R, i, s)] = psd_pow(Rb, -0.5).to(self.dtype)
                        self.Ri4[(R, i, s)] = psd_pow(Rb, -0.25).to(self.dtype)
            del self.Racc
            self.Racc = None
        for key, Ci in self.Cr_isqrt.items():
            self.Ci4[key] = psd_pow(Ci.to(f64), 0.5).to(self.dtype)      # (Cr^-1/2)^1/2 = Cr^-1/4

    def zeta(self, gb):
        return {n: (gb[n][0] - self.gbar[n][0], gb[n][1] - self.gbar[n][1]) for n in self.names}

    # ── steps ──
    def direction(self, R, kind, i, s, x):
        m = self.metrics[R][(i, s)]
        if kind == "linR":
            return self.Ri[(R, i, s)] @ m.Y(x)
        if kind == "lin":
            w = m.Y(x)
            Ci = self.Cr_isqrt.get((i, s))
            return Ci.to(w.dtype) @ w if Ci is not None else w
        if kind == "polar":
            y = m.S(x).double()
            e, V = torch.linalg.eigh(y @ y.T)
            ms = ((V * e.clamp_min(e.max() * 1e-14).rsqrt()) @ V.T) @ y
            return m.St(ms.to(x.dtype))
        raise ValueError(kind)

    def step(self, x, R, kind):
        """Δ (dict n -> (ΔB, ΔA)) of the merged Frobenius rule on directions W(x); cs[(i, s)] = s / ‖W_side‖."""
        out, cs = {}, {}
        for i, n in enumerate(self.names):
            rw = self.side_rows(x, n)
            WA = self.direction(R, kind, i, "A", rw["A"])
            WBt = self.direction(R, kind, i, "B", rw["B"])
            B, A = self.net.fac[n]
            dA, dB, s_, _ = merged_fro_step(A[None], B[None], WA[None], WBt.T[None], self.lr_eff)
            out[n] = (dB[0].to(self.dtype), dA[0].to(self.dtype))
            cs[(i, "A")] = (s_ / WA.norm()).item()
            cs[(i, "B")] = (s_ / WBt.norm()).item()
        return out, cs

    def linear_op(self, R, kind, i, s, x):
        assert kind in LINEAR_KINDS
        return self.direction(R, kind, i, s, x)

    def progress_raw(self, R, kind):
        """{(i, s): ½(⟨ḡ₂, W(ḡ₁)⟩ + ⟨ḡ₁, W(ḡ₂)⟩)} for the linear operator W of the form."""
        u = {}
        for i, n in enumerate(self.names):
            r1, r2 = self.side_rows(self.gh[0], n), self.side_rows(self.gh[1], n)
            for s in "AB":
                a = (r2[s] * self.linear_op(R, kind, i, s, r1[s])).sum()
                b = (r1[s] * self.linear_op(R, kind, i, s, r2[s])).sum()
                u[(i, s)] = 0.5 * (a + b).item()
        return u

    def probe_step(self, R, kind, v, cbar, scale=1.0):
        """Δ_v = scale · M v with M Mᵀ = P: per side √c̄ · R^{1/2} v Sᵀ (rows), R^{1/2} = R̄^-1/4 (linR), Cr^-1/4 (lin)."""
        out = {}
        for i, n in enumerate(self.names):
            rw = self.side_rows(v, n)
            d = {}
            for s in "AB":
                w = self.metrics[R][(i, s)].St(rw[s])
                if kind == "linR":
                    w = self.Ri4[(R, i, s)] @ w
                elif (i, s) in self.Ci4:
                    w = self.Ci4[(i, s)] @ w
                d[s] = (scale * math.sqrt(cbar[(i, s)])) * w
            out[n] = (d["B"].T.contiguous(), d["A"])
        return out

    def rademacher(self, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        rnd = lambda t: (torch.randint(0, 2, t.shape, generator=g).to(t.device, t.dtype) * 2 - 1)
        return {n: (rnd(self.net.fac[n][0]), rnd(self.net.fac[n][1])) for n in self.names}

    def pair_signs(self, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        return (torch.randint(0, 2, (len(self.names),), generator=g) * 2 - 1).tolist()

    def within_exact(self, D):
        """Σ_p Δ_pᵀ G_pp Δ_p by evaluating each pair alone (n_pairs GN passes; for small networks / tests)."""
        z = {n: (torch.zeros_like(D[n][0]), torch.zeros_like(D[n][1])) for n in self.names}
        tot = 0.0
        for n in self.names:
            one = dict(z)
            one[n] = D[n]
            tot += self.net.gn(one)
        return tot


def score_shard(net, scorer, noise_fn, n_noise, samples, probes=(), split_samples=(), within_samples=None,
                exact=False, within_exact=False, log=print, save=None, noise_ids=None, comm=None):
    """Run the model on one shard.

    noise_fn(b) -> factor gradient of noise batch b. This shard computes the noise gradients b in noise_ids (default
    all n_noise), twice: pass 1 accumulates ḡ, its halves and R̄; pass 2 forms c̄ and the progress U-statistic pieces
    and keeps the shard's ζ_b. With several shards, comm.allreduce(key, obj) -> [obj of every shard] merges the
    passes, so each noise gradient is computed once overall. samples ⊂ noise_ids: this shard's scored samples;
    within_samples ⊂ samples (default all) get N_in; split_samples ⊂ samples the per-pair split of N; probes: this
    shard's Hutchinson probe ids. Returns raw per-sample / per-probe numbers (`summarize` builds the table). save(res),
    if given, is called after every sample and probe.

    Progress U-statistic (per side, W the linear operator of the form, symmetric in ⟨·,·⟩_F):
        Σ_{a≠b} ⟨g_a, W g_b⟩ / (n(n-1)) = (⟨Σg, W Σg⟩ - Σ_b q_b) / (n(n-1)),  q_b = ⟨g_b, W g_b⟩, t_b = ⟨g_b, W Σg⟩,
    so the leave-one-out value is (⟨Σg, W Σg⟩ - 2 t_j + 2 q_j - Σ_b q_b) / ((n-1)(n-2)) (jackknife SE, c̄ held fixed).
    """
    noise_ids = list(range(n_noise)) if noise_ids is None else list(noise_ids)
    within_samples = samples if within_samples is None else within_samples
    assert set(samples) <= set(noise_ids)
    t0 = time.time()
    for b in noise_ids:
        scorer.accumulate(b, noise_fn(b))
    if comm is not None:
        scorer.merge_partials(comm.allreduce("pass1", scorer.export_partial()))
    assert scorer.n_acc == n_noise, (scorer.n_acc, n_noise)
    scorer.finalize()
    log(f"pass 1 ({len(noise_ids)} of {n_noise} noise gradients here) {time.time() - t0:.0f}s; |ḡ| "
        f"{math.sqrt(fdot(scorer.gbar, scorer.gbar, scorer.names)):.4e}")
    lin_kinds = [k for k in scorer.kinds if k in LINEAR_KINDS]
    gS = {n: (n_noise * scorer.gbar[n][0], n_noise * scorer.gbar[n][1]) for n in scorer.names}
    WgS = {}
    for R in scorer.rules:
        for k in lin_kinds:
            for i, n in enumerate(scorer.names):
                for s, x in scorer.side_rows(gS, n).items():
                    WgS[(R, k, i, s)] = scorer.linear_op(R, k, i, s, x)
    csum = {(R, k): {} for R in scorer.rules for k in lin_kinds}
    tq = {(R, k): {} for R in scorer.rules for k in lin_kinds}          # b -> {(i, s): (t_b, q_b)}
    keep = {}
    t1 = time.time()
    for b in noise_ids:
        gb = noise_fn(b)
        z = scorer.zeta(gb)
        for R in scorer.rules:
            for k in lin_kinds:
                _, cs = scorer.step(z, R, k)
                for key, v in cs.items():
                    csum[(R, k)][key] = csum[(R, k)].get(key, 0.0) + v / n_noise
                d = {}
                for i, n in enumerate(scorer.names):
                    for s, x in scorer.side_rows(gb, n).items():
                        d[(i, s)] = ((x * WgS[(R, k, i, s)]).sum().item(),
                                     (x * scorer.linear_op(R, k, i, s, x)).sum().item())
                tq[(R, k)][b] = d
        if b in samples:
            keep[b] = z
        del z, gb
    if comm is not None:
        parts = comm.allreduce("pass2", {"csum": csum, "tq": tq})
        csum = {key: {kk: sum(p["csum"][key][kk] for p in parts) for kk in csum[key]} for key in csum}
        tq = {key: {b: v for p in parts for b, v in p["tq"][key].items()} for key in tq}
    log(f"pass 2 (c̄ and progress pieces over {n_noise}) {time.time() - t1:.0f}s")
    prog_u = {}
    for R in scorer.rules:
        for k in lin_kinds:
            Q = {(i, s): (x * WgS[(R, k, i, s)]).sum().item()
                 for i, n in enumerate(scorer.names) for s, x in scorer.side_rows(gS, n).items()}
            prog_u[(R, k)] = {"Q": Q, "tq": tq[(R, k)]}
    del WgS
    res = {"cbar_all": csum, "prog_raw": {(R, k): scorer.progress_raw(R, k) for R in scorer.rules for k in lin_kinds},
           "prog_u": prog_u, "samples": {}, "probes": {}, "n_noise": n_noise, "lr_eff": scorer.lr_eff,
           "names": list(scorer.names), "modules": [net.module_of(n) for n in scorer.names]}
    g0 = net.grad(net.eval_batches) if exact else None
    # probes first (a run cut short keeps F); the probe is scaled to the step norm of the first sample's step
    stepnorm = {}
    if samples:
        for R in scorer.rules:
            for k in lin_kinds:
                D, _ = scorer.step(keep[samples[0]], R, k)
                stepnorm[(R, k)] = math.sqrt(fdot(D, D, scorer.names))
                del D
    for p in probes:
        v = scorer.rademacher(20_000 + p)
        rec = {}
        for R in scorer.rules:
            for k in lin_kinds:
                tp = time.time()
                D1 = scorer.probe_step(R, k, v, csum[(R, k)])
                n1 = math.sqrt(fdot(D1, D1, scorer.names))
                tau = stepnorm.get((R, k), n1) / n1
                D = {n: (tau * D1[n][0], tau * D1[n][1]) for n in scorer.names}
                rec[(R, k)] = {"F": net.gn(D) / tau ** 2, "tau": tau}
                log(f"probe {p} {R:9s} {k:5s} F {rec[(R, k)]['F']:.4e} {time.time() - tp:.0f}s")
                del D, D1
        res["probes"][p] = rec
        if save is not None:
            save(res)
    for b in samples:
        z = keep.pop(b)
        sig = scorer.pair_signs(10_000 + b)
        rec = {}
        for R in scorer.rules:
            for k in scorer.kinds:
                tp = time.time()
                D, cs = scorer.step(z, R, k)
                r_ = {"cs": cs, "D_norm": math.sqrt(fdot(D, D, scorer.names))}
                if b in split_samples:
                    r_["N"], r_["N_split"] = net.gn_split(D)
                else:
                    r_["N"] = net.gn(D)
                if b in within_samples:
                    Ds = {n: (sg * D[n][0], sg * D[n][1]) for n, sg in zip(scorer.names, sig)}
                    r_["N_in"] = net.gn(Ds)
                    del Ds
                if within_exact:
                    r_["N_in_exact"] = scorer.within_exact(D)
                if exact:
                    r_["qa"], r_["qa_split"] = net.exact(D, g0)
                rec[(R, k)] = r_
                log(f"b {b} {R:9s} {k:5s} N {r_['N']:.4e} N_in {r_.get('N_in', float('nan')):.4e} "
                    f"{'qa %.4e ' % r_['qa'] if exact else ''}|Δ| {r_['D_norm']:.3e} {time.time() - tp:.0f}s")
                del D
        res["samples"][b] = rec
        if save is not None:
            save(res)
    return res


def progress_u(prog_u, cbar, n):
    """(π_U, jackknife SE) from score_shard's prog_u pieces: π_U = Σ_side c̄ (Q - Σ_b q_b) / (n(n-1))."""
    Q, tq = prog_u["Q"], prog_u["tq"]
    bs = sorted(tq)
    assert len(bs) == n, (len(bs), n)
    sides = list(Q)
    sq = {key: sum(tq[b][key][1] for b in bs) for key in sides}
    pi = sum(cbar[key] * (Q[key] - sq[key]) for key in sides) / (n * (n - 1))
    loo = [sum(cbar[key] * (Q[key] - 2 * tq[j][key][0] + 2 * tq[j][key][1] - sq[key]) for key in sides)
           / ((n - 1) * (n - 2)) for j in bs]
    m = sum(loo) / n
    return pi, math.sqrt((n - 1) / n * sum((x - m) ** 2 for x in loo)), loo


def _jack_ratio(loo_a, loo_b, full):
    n = len(loo_a)
    r = [a / b for a, b in zip(loo_a, loo_b)]
    m = sum(r) / n
    return full, math.sqrt((n - 1) / n * sum((x - m) ** 2 for x in r))


# ── analysis ───────────────────────────────────────────────────────────────────────────────────────────────────────
def _ms(xs):
    m = sum(xs) / len(xs)
    return m, ((sum((x - m) ** 2 for x in xs) / (len(xs) - 1) / len(xs)) ** 0.5 if len(xs) > 1 else float("nan"))


def _ratio_se(num, den):
    """Paired ratio of means with its delta-method SE (kp_test)."""
    mn, md = sum(num) / len(num), sum(den) / len(den)
    Rr = mn / md
    res = [x - Rr * y for x, y in zip(num, den)]
    se = (sum(r * r for r in res) / (len(res) - 1) / len(res)) ** 0.5 / abs(md) if len(res) > 1 else float("nan")
    return Rr, se


def summarize(shards, ref="cand", sample_subset=None):
    """Merge shard dicts into {(rule, kind): row}. Row fields: pi, N, N_in, chi, F (mean, SE), their paired ratios vs
    `ref`, qa (if present), module shares of N, pi_cs (π with c̄ from the scored samples, kp_test's convention)."""
    S, P = {}, {}
    base = shards[0]
    for sh in shards:
        for b, rec in sh["samples"].items():
            S.setdefault(b, {}).update(rec)
        for p, rec in sh["probes"].items():
            P.setdefault(p, {}).update(rec)
    keys = sorted({k for rec in S.values() for k in rec})
    bs = sorted(b for b in S if all(k in S[b] for k in keys) and (sample_subset is None or b in sample_subset))
    ps = sorted(p for p in P)
    out = {}
    for key in keys:
        R, kind = key
        refk = (ref, kind)
        row = {"n_samples": len(bs), "n_probes": len(ps)}
        for f in ("N", "N_in", "qa"):
            bf = [b for b in bs if f in S[b][key]]          # N_in / qa may cover a subset of the samples
            if not bf:
                continue
            xs = [S[b][key][f] for b in bf]
            row[f] = _ms(xs)
            if refk in S[bf[0]]:
                row[f + "_ratio"] = _ratio_se(xs, [S[b][refk][f] for b in bf])
        bw = [b for b in bs if "N_in" in S[b][key]]
        row["n_within"] = len(bw)
        row["chi"] = tuple(1 - x if i == 0 else x for i, x in
                           enumerate(_ratio_se([S[b][key]["N_in"] for b in bw], [S[b][key]["N"] for b in bw])))
        row["D_norm"] = _ms([S[b][key]["D_norm"] for b in bs])
        if key in base["prog_raw"]:
            pr = base["prog_raw"][key]
            cb = base["cbar_all"][key]
            row["pi_split_half"] = sum(cb[k] * pr[k] for k in pr)
            if "prog_u" in base:
                pi, se, loo = progress_u(base["prog_u"][key], cb, base["n_noise"])
                row["pi"], row["pi_se"], row["_pi_loo"] = pi, se, loo
            else:
                row["pi"] = row["pi_split_half"]
            cs = {k: sum(S[b][key]["cs"][k] for b in bs) / len(bs) for k in pr}
            row["pi_cs"] = sum(cs[k] * pr[k] for k in pr)
            fs = [P[p][key]["F"] for p in ps if key in P[p]]
            if fs:
                row["F"] = _ms(fs)
                if refk in P[ps[0]]:
                    row["F_ratio"] = _ratio_se(fs, [P[p][refk]["F"] for p in ps])
        sp = [b for b in bs if "N_split" in S[b][key]]
        if sp:
            mods = base["modules"]
            tot = sum(sum(S[b][key]["N_split"].values()) for b in sp)
            share = {}
            for b in sp:
                for n, v in S[b][key]["N_split"].items():
                    m = mods[base["names"].index(n)]
                    share[m] = share.get(m, 0.0) + v / tot
            row["module_share"] = dict(sorted(share.items(), key=lambda t: -t[1]))
            row["split_check"] = _ratio_se([sum(S[b][key]["N_split"].values()) for b in sp],
                                           [S[b][key]["N"] for b in sp])
            row["n_split"] = len(sp)
        out[key] = row
    for key, row in out.items():
        refk = (ref, key[1])
        if "pi" in row and refk in out and "pi" in out[refk]:
            row["pi_ratio"] = row["pi"] / out[refk]["pi"]
            row["pi_cs_ratio"] = row["pi_cs"] / out[refk]["pi_cs"]
            row["pi_split_half_ratio"] = row["pi_split_half"] / out[refk]["pi_split_half"]
            if "_pi_loo" in row:
                row["pi_ratio_se"] = _jack_ratio(row["_pi_loo"], out[refk]["_pi_loo"], row["pi_ratio"])[1]
    for row in out.values():
        row.pop("_pi_loo", None)
    return out


# ── the LoRA LLM ───────────────────────────────────────────────────────────────────────────────────────────────────
class LoraLLMNet(Network):
    """A causal LM with its LoRA pairs merged into the base weights (alpha / r = 1 asserted by the caller), as
    results/kp_test/kp.py: token-mean CE per microbatch / (accum · n_batches), bf16 autocast forward over fp32
    weights, CE and the GN form in fp32, lm_head not adapted. Eval set: the first n_batches · accum microbatches of a
    seed-`eval_seed` shuffled loader; noise batch b: accum microbatches of a seed-`noise_seed` loader."""

    def __init__(self, ckpt_path, model="meta-llama/Llama-3.2-1B",
                 data_dir="/mnt/home/nghosh/lora/data/openmath_instruct_2_2m_packed_seq2048_llama32", seq=2048,
                 batch=4, accum=4, n_batches=10, n_noise=48, eval_seed=1, noise_seed=3, chunk=2048, dev="cuda",
                 gn_fp32=True):
        from datasets import load_from_disk
        from torch.utils.data import DataLoader
        from transformers import AutoModelForCausalLM

        from lora_playground.checkpoint import read_checkpoint
        from lora_playground.data import PackingCollator
        self.dev = torch.device(dev)
        self.accum, self.n_batches, self.chunk = accum, n_batches, chunk
        self.gn_fp32 = gn_fp32        # GN central difference without autocast: bf16 rounding of W0 + ΔW is 11-83% of ΔW
        ck = read_checkpoint(ckpt_path, adapter_in_memory=True)
        fac = {}
        for k, v in ck["adapter"].items():
            mm = re.search(r"(model\.layers\.\d+\.\w+\.\w+_proj)\.lora_A\.weight$", k)
            if mm:
                fac[mm.group(1)] = (ck["adapter"][k.replace("lora_A", "lora_B")].float(), v.float())
        self.names = sorted(fac, key=pair_index)
        assert [pair_index(n) for n in self.names] == list(range(len(self.names)))
        self.fac = {n: (fac[n][0].to(self.dev), fac[n][1].to(self.dev)) for n in self.names}
        del ck
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=torch.float32,
                                                          attn_implementation="sdpa").to(self.dev).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.mods = dict(self.model.named_modules())
        self.W0 = {n: self.mods[n].weight.data.clone() for n in self.names}
        for n in self.names:
            self.mods[n].weight.requires_grad_(True)

        def loader(seed):
            ds = load_from_disk(os.path.join(data_dir, "train"))
            return iter(DataLoader(ds, batch_size=batch, shuffle=True,
                                   generator=torch.Generator().manual_seed(seed), drop_last=True,
                                   collate_fn=PackingCollator(seq_length=seq, mask_dtype=torch.float32)))
        it = loader(eval_seed)
        self.eval_batches = [next(it) for _ in range(n_batches * accum)]
        it = loader(noise_seed)
        self.noise_batches = [[next(it) for _ in range(accum)] for _ in range(n_noise)]

    def set_w(self, dfac=None, sign=1.0):
        with torch.no_grad():
            for n in self.names:
                B, A = self.fac[n]
                if dfac is not None:
                    B, A = B + sign * dfac[n][0], A + sign * dfac[n][1]
                self.mods[n].weight.data.copy_(self.W0[n] + B @ A)
                self.mods[n].weight.grad = None

    def hidden(self, c, fp32=False):
        c = {k: v.to(self.dev) for k, v in c.items()}
        labels = c.pop("labels")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not fp32):
            h = self.model.model(input_ids=c["input_ids"], attention_mask=c.get("attention_mask"),
                                 **{k: v for k, v in c.items() if k not in ("input_ids", "attention_mask")}
                                 ).last_hidden_state[:, :-1]
        lb = labels[:, 1:]
        m = lb != -100
        return h[m].float(), lb[m]

    def _factor_grads(self, dfac=None):
        with torch.no_grad():
            g = {}
            for n in self.names:
                B, A = self.fac[n]
                if dfac is not None:
                    B, A = B + dfac[n][0], A + dfac[n][1]
                gW = self.mods[n].weight.grad
                g[n] = (gW @ A.T, B.T @ gW)
        return g

    def grad(self, mbs, dfac=None):
        """Factor gradient of Σ_mb CE_sum / (n_tok len(mbs)) at w (+ dfac)."""
        self.set_w(dfac)
        for c in mbs:
            h, lb = self.hidden(c)
            ce = Fn.cross_entropy(self.model.lm_head(h).float(), lb, reduction="sum")
            (ce / (lb.numel() * len(mbs))).backward()
            del h, ce
        return self._factor_grads(dfac)

    def noise_grad(self, b):
        return self.grad(self.noise_batches[b])

    def _gn_mb(self, c, dfac, want_vec):
        """Central difference δz = (z(w+Δ) - z(w-Δ)) / 2 on one microbatch: (Σ ω δzᵀ H_out δz, ω lm_headᵀ H_out δz)."""
        denom = len(self.eval_batches)
        self.set_w(dfac, 1.0)
        hp, lb = self.hidden(c, self.gn_fp32)
        self.set_w(dfac, -1.0)
        hm, _ = self.hidden(c, self.gn_fp32)
        dh, hmid = (hp - hm) * 0.5, (hp + hm) * 0.5
        del hp, hm
        om = 1.0 / (lb.numel() * denom)
        s = 0.0
        gh = torch.empty_like(dh) if want_vec else None
        Wl = self.model.lm_head.weight
        for j in range(0, dh.shape[0], self.chunk):
            dz = self.model.lm_head(dh[j:j + self.chunk]).float()
            p = torch.softmax(self.model.lm_head(hmid[j:j + self.chunk]).float(), -1)
            u = p * dz
            u -= p * u.sum(-1, keepdim=True)                 # H_out δz = p∘δz - p (pᵀδz)
            s += (u * dz).sum().item()
            if want_vec:
                gh[j:j + self.chunk] = (u @ Wl.float()) * om
            del dz, p, u
        return s * om, gh

    @torch.no_grad()
    def gn(self, dfac):
        return sum(self._gn_mb(c, dfac, False)[0] for c in self.eval_batches)

    def gn_split(self, dfac):
        """(Δᵀ G Δ, per-pair ⟨(G Δ)_p, Δ_p⟩): the central difference gives δz and H_out δz; one backward at w of
        ⟨stop(ω lm_headᵀ H_out δz), h⟩ gives Jᵀ H_out J Δ on the merged weights, mapped to factors at w."""
        tot, ghs = 0.0, []
        with torch.no_grad():
            for c in self.eval_batches:
                s, gh = self._gn_mb(c, dfac, True)
                tot += s
                ghs.append(gh)
        self.set_w(None)
        for c, gh in zip(self.eval_batches, ghs):
            h, _ = self.hidden(c)
            (h * gh).sum().backward()
            del h
        del ghs
        g = self._factor_grads(None)
        per = {n: ((g[n][0] * dfac[n][0]).sum() + (g[n][1] * dfac[n][1]).sum()).item() for n in self.names}
        return tot, per

    def exact(self, dfac, g0):
        g1 = self.grad(self.eval_batches, dfac)
        per = {n: (((g1[n][0] - g0[n][0]) * dfac[n][0]).sum() + ((g1[n][1] - g0[n][1]) * dfac[n][1]).sum()).item()
               for n in self.names}
        return sum(per.values()), per

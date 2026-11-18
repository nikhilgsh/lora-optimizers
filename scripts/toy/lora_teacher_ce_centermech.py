"""Why centering moves the offline conditioner swap but not training (CE LoRA toy, scripts/toy/lora_teacher_ce.py).

The swap (scripts/toy/lora_teacher_ce_swap.py) builds the nys conditioner from 8 minibatch draws at one frozen state,
uncentered or centered on the draws' own mean, and centering moved its one-step descent. In training
(--cw_center_stats: lagged EMA mean) it moved nothing (center_summary.txt). This script trains nys and nys_c in
lockstep (same seed, same data stream, the run_cell argv) and at a few states evaluates the swap's one-step metrics
(g1 = mean over apply draws of <gbar, d>, d the unit-norm conditioned direction of one minibatch gradient; dL =
g1²/(2(h_sig+h_noise)) with the Gauss-Newton Gram of the directions) for conditioners built from:
  a   8 fresh draws at the frozen state, own-mean centered (swap protocol), --reps sets;
  b   the optimizer's EMA statistic, kept DENSE by a hook on _lowrank_observe (the exact matrix its Nyström sketch
      tracks: EMA_t of gᵀ C⁻¹ g / r with the step's own C⁻¹): b_unc (nys run), b_cs (nys run, shadow lagged-mean
      centered, same gradients and C⁻¹ as the optimizer), b_cr (the nys_c run's own centered statistic), b_co
      (nys run, oracle: each g_t centered by the held-out gradient ḡ_t at θ_t, removing the whole EMA[ḡ_t ḡ_tᵀ]);
  bopt the optimizer's actual metric (relative-damped Q/P diagonal, sketched U, K) of the nys / nys_c run;
  c   --n_frozen draws at the frozen state, EMA weights β^k (k = 0 newest), centered on their weighted mean;
  d   --n_frozen draws at the frozen state, equal weights.
Plus: the fraction of each statistic's top-k energy (in its unit-diagonal coordinates, the ones lowrank_part ranks in)
carried by the mean term; and the rotation of the population-gradient term M_t = ḡ_tᵀ C_t⁻¹ ḡ_t / r: effective rank
of EMA_t[M_t] vs the current M_s, top-eigenvector overlap, the share of EMA[M] in M_s's range, and the share of
EMA[M] the lagged mean m̂ᵀ C⁻¹ m̂ keeps. A swap state (DiMuon B16 at --swap_lr for half its run, the swap's state)
gets a, c, d and the B128/B16 g1 ratios that reproduce swap.json.

    python scripts/toy/lora_teacher_ce_centermech.py --out results/lora_teacher_ce/centermech.json \
        --base_scale 1 --delta_scale 0.3
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn

from lora_playground.cond_decomp import _damped_pow
from lora_playground.optim import _polar_express as polora_polar
from lora_playground.train import build_optimizer_from_args, build_scheduler, make_parser

import lora_teacher as lt
import lora_teacher_ce as ce

NM = 2


def maxrel(x):
    return x / x.max().clamp_min(1e-30) + 1e-4


def erank(M):
    ev = torch.linalg.eigvalsh(0.5 * (M + M.T)).clamp_min(0)
    p = ev / ev.sum().clamp_min(1e-30)
    return math.exp(-(p * torch.log(p.clamp_min(1e-30))).sum().item())


class State:
    """Frozen-state evaluation context: factors, gbar, apply draws, GN examples."""

    def __init__(self, net, pb, a, B_apply, n_apply, gen_seed):
        self.net, self.pb, self.a = net, pb, a
        self.mods = [net.m1, net.m2]
        self.s = self.mods[0].scale
        self.dev = pb["W1"].device
        self.A0 = [m.lora_A["default"].weight.detach().clone() for m in self.mods]
        self.B0 = [m.lora_B["default"].weight.detach().clone() for m in self.mods]
        self.g = torch.Generator(device=self.dev).manual_seed(gen_seed)
        net.zero_grad(set_to_none=True)
        xe, pe = pb["x_eval"], pb["p_eval"]
        (-(pe * torch.log_softmax(net.logits(xe, pb), -1)).sum(-1).mean()).backward()
        self.gbar = self._grads()
        self.apply_ = [self.draw(B_apply) for _ in range(n_apply)]
        self.xg = xe[:a.n_gn]
        with torch.no_grad():
            self.pg = torch.softmax(net.logits(self.xg, pb), -1)

    def _grads(self):
        return [(m.lora_A["default"].weight.grad.detach().clone(), m.lora_B["default"].weight.grad.detach().clone())
                for m in self.mods]

    def draw(self, B):
        self.net.zero_grad(set_to_none=True)
        x, p = ce.sample(self.pb, self.a, B, self.g, self.dev)
        y = torch.multinomial(p, 1, generator=self.g).squeeze(1)
        nn.functional.cross_entropy(self.net.logits(x, self.pb), y).backward()
        return self._grads()

    # ── ported from lora_teacher_ce_swap.py (nys branch), with draw weights ──────────────────────────────
    def kl_fit(self, draws, w, mu):
        pv = [torch.ones(self.B0[i].shape[0], device=self.dev) for i in range(NM)]
        qv = [torch.ones(self.A0[i].shape[1], device=self.dev) for i in range(NM)]
        r = self.a.r
        for _ in range(self.a.kl_iters):
            for i in range(NM):
                CBi = _damped_pow((self.B0[i].T * maxrel(pv[i])) @ self.B0[i], -1.0)
                CAi = _damped_pow((self.A0[i] * maxrel(qv[i])) @ self.A0[i].T, -1.0)
                q_, p_ = torch.zeros_like(qv[i]), torch.zeros_like(pv[i])
                for wd, d in zip(w, draws):
                    X = d[i][0] - (mu[i][0] if mu else 0)
                    Y = d[i][1] - (mu[i][1] if mu else 0)
                    q_ += wd * ((CBi @ X) * X).sum(0)
                    p_ += wd * ((Y @ CAi) * Y).sum(1)
                qv[i], pv[i] = q_ / (r * sum(w)), p_ / (r * sum(w))
        return pv, qv

    def stats_from_draws(self, draws, w, centered):
        """(pv, qv, HA, HB, mean-term MA, MB) as the swap builds them; weights w (sum normalized to 1)."""
        w = [x / sum(w) for x in w]
        mu = [[sum(wd * d[i][sd] for wd, d in zip(w, draws)) for sd in (0, 1)] for i in range(NM)]
        pv, qv = self.kl_fit(draws, w, mu if centered else None)
        HA, HB, MA, MB = [], [], [], []
        for i in range(NM):
            CBi = _damped_pow((self.B0[i].T * maxrel(pv[i])) @ self.B0[i], -1.0)
            CAi = _damped_pow((self.A0[i] * maxrel(qv[i])) @ self.A0[i].T, -1.0)
            c = [mu[i][0] if centered else 0, mu[i][1] if centered else 0]
            HA.append(sum(wd * (d[i][0] - c[0]).T @ (CBi @ (d[i][0] - c[0])) for wd, d in zip(w, draws)))
            HB.append(sum(wd * ((d[i][1] - c[1]) @ CAi) @ (d[i][1] - c[1]).T for wd, d in zip(w, draws)))
            MA.append(mu[i][0].T @ (CBi @ mu[i][0]))
            MB.append((mu[i][1] @ CAi) @ mu[i][1].T)
        return pv, qv, HA, HB, MA, MB

    def lowrank_part(self, H):
        H = 0.5 * (H + H.T)
        sc = H.diagonal().clamp_min(1e-30).rsqrt()
        lam, V = torch.linalg.eigh(sc[:, None] * H * sc[None, :])
        lam = lam.clamp_min(1e-8)
        kk = min(self.a.k, lam.numel())
        cand = torch.argsort(lam, descending=True)[:min(kk + self.a.oversample, lam.numel())]
        idx = cand[torch.argsort(lam[cand] - 1 - lam[cand].log(), descending=True)[:kk]]
        return V[:, idx].contiguous(), lam[idx]

    def maps_lr(self, pd, qd, UA, KA, UB, KB):
        """Swap's nys map from diagonals pd (d_out), qd (d_in) and rank-k (U, K) per side, per module."""
        maps = []
        for i in range(NM):
            Bt = pd[i].sqrt()[:, None] * self.B0[i]
            BU = UB[i].T @ Bt
            CB = Bt.T @ Bt + (BU.T * (KB[i] - 1)) @ BU
            At = self.A0[i] * qd[i].sqrt()[None, :]
            AU = At @ UA[i]
            CA = At @ At.T + (AU * (KA[i] - 1)) @ AU.T
            maps.append(((("dense", _damped_pow(CB, -0.5)), ("lr", qd[i].rsqrt(), UA[i], KA[i].rsqrt() - 1)),
                         (("lr", pd[i].rsqrt(), UB[i], KB[i].rsqrt() - 1), ("dense", _damped_pow(CA, -0.5)))))
        return maps

    def maps_from_stats(self, pv, qv, HA, HB):
        lrA = [self.lowrank_part(H) for H in HA]
        lrB = [self.lowrank_part(H) for H in HB]
        maps = self.maps_lr([maxrel(p) for p in pv], [maxrel(q) for q in qv],
                            [u for u, _ in lrA], [k for _, k in lrA], [u for u, _ in lrB], [k for _, k in lrB])
        topK = {f"m{i + 1}{sd}": [round(v, 3) for v in torch.sort(lr[i][1], descending=True).values[:3].tolist()]
                for i in range(NM) for sd, lr in (("A", lrA), ("B", lrB))}
        return maps, topK

    @staticmethod
    def _side(op, Y, where, transpose=False):
        k = op[0]
        if k == "diag":
            return op[1][:, None] * Y if where == "L" else Y * op[1][None, :]
        if k == "dense":
            M = op[1].T if transpose else op[1]
            return M @ Y if where == "L" else Y @ M
        dis, U, kis = op[1:]
        if not transpose:
            if where == "R":
                Z = Y * dis[None, :]
                return Z + ((Z @ U) * kis[None, :]) @ U.T
            Z = dis[:, None] * Y
            return Z + U @ (kis[:, None] * (U.T @ Z))
        if where == "R":
            W = Y + ((Y @ U) * kis[None, :]) @ U.T
            return W * dis[None, :]
        W = Y + U @ (kis[:, None] * (U.T @ Y))
        return dis[:, None] * W

    def gram(self, dirs):
        s, pb, xg, pg = self.s, self.pb, self.xg, self.pg

        def logits_of(A1, B1, A2, B2):
            h = xg @ (pb["W1"] + s * B1 @ A1).T
            return h @ (pb["W2"] + s * B2 @ A2).T + pb["b"][None, :]
        prim = (self.A0[0], self.B0[0], self.A0[1], self.B0[1])
        dz = []
        for D in dirs:
            _, d = torch.func.jvp(logits_of, prim, (D[0][0], D[0][1], D[1][0], D[1][1]))
            dz.append(d - (pg * d).sum(-1, keepdim=True))
        Z = torch.stack(dz)                                            # K x n x V
        H = torch.einsum("jnv,nv,lnv->jl", Z, pg, Z) / Z.shape[1]
        return H.double().cpu().numpy()

    def onestep(self, maps):
        dirs = []
        for d in self.apply_:
            Dd = []
            for i in range(NM):
                pair = []
                for sd in (0, 1):
                    left, right = maps[i][sd]
                    Z = self._side(left, self._side(right, d[i][sd], "R"), "L")
                    P = polora_polar(Z if sd == 0 else Z.T, nsteps=8)
                    P = P if sd == 0 else P.T
                    X = self._side(left, self._side(right, P, "R", True), "L", True)
                    pair.append(X / X.norm())
                Dd.append(pair)
            tot = math.sqrt(sum(x.pow(2).sum().item() for p in Dd for x in p))
            dirs.append([[x / tot for x in p] for p in Dd])
        g1 = np.array([sum((self.gbar[i][sd] * D[i][sd]).sum().item() for i in range(NM) for sd in (0, 1))
                       for D in dirs])
        H = self.gram(dirs)
        Kn = len(dirs)
        hn = (np.trace(H) - H.sum() / Kn) / (Kn - 1)
        hs = H.sum() / Kn ** 2 - hn / Kn
        G1 = g1.mean()
        return dict(g1=float(G1), dL=float(G1 ** 2 / (2 * (hs + hn))), h_sig=float(hs), h_noise=float(hn))


def mean_frac(H, M, k):
    """Share of H's top-k energy (unit-diagonal coordinates of H) carried by the PSD term M."""
    H = 0.5 * (H + H.T)
    sc = H.diagonal().clamp_min(1e-30).rsqrt()
    Hn = sc[:, None] * H * sc[None, :]
    Mn = sc[:, None] * (0.5 * (M + M.T)) * sc[None, :]
    _, V = torch.linalg.eigh(Hn)
    V = V[:, -k:]
    return ((V.T @ Mn @ V).trace() / (V.T @ Hn @ V).trace()).item()


def blocks_mean(fn, HA, HB, MA, MB, k):
    vals = {f"m{i + 1}{sd}": fn(H[i], M[i], k) for i in range(NM) for sd, H, M in (("A", HA, MA), ("B", HB, MB))}
    vals["mean"] = float(np.mean(list(vals.values())))
    return vals


class Shadow:
    """Hook on the optimizer's _lowrank_observe: dense EMA of what the sketch tracks, a shadow lagged-mean-centered
    copy, and EMA of the population term M_t = ḡ_tᵀ C_t⁻¹ ḡ_t / r (ḡ_t set by the caller before each step)."""

    def __init__(self, optim, beta, track_gbar):
        self.optim, self.b = optim, beta
        self.orig = optim._lowrank_observe
        self.R = {}          # (i, side) -> dense EMA statistic of the g the optimizer fed in
        self.Rc = {}         # shadow: centered by the lagged bias-corrected EMA mean of that g
        self.m = {}          # EMA mean of g (raw, unbiased by 1 - b^t)
        self.Ro = {}         # oracle: centered by the per-step population gradient ḡ_t (needs track_gbar)
        self.Mema, self.Mlast, self.Cinv = {}, {}, {}
        self.t = {}          # per (pair, side): number of observations so far
        self.keep_samples, self.samples = False, {}
        self.gbar = None
        self.track_gbar = track_gbar
        optim._lowrank_observe = self.hook

    def hook(self, idxs, gA, PAinv, gB, QBinv, cb):
        assert abs(cb - self.b) < 1e-12
        r = gA.shape[1]
        b = self.b
        for j, i in enumerate(idxs):
            for side, G, Ci in (("A", gA[j], PAinv[j]), ("B", gB[j].T, QBinv[j])):   # G: r x d
                key = (i, side)
                S = G.T @ (Ci @ G) / r
                self.R[key] = b * self.R.get(key, 0) + (1 - b) * S
                m_prev = self.m.get(key)
                tk = self.t.get(key, 0)
                if m_prev is not None and tk > 0:
                    Gc = G - m_prev / (1 - b ** tk)
                else:
                    Gc = G
                self.Rc[key] = b * self.Rc.get(key, 0) + (1 - b) * (Gc.T @ (Ci @ Gc) / r)
                self.m[key] = b * (m_prev if m_prev is not None else 0) + (1 - b) * G
                self.Cinv[key] = Ci.clone()
                if self.keep_samples:          # raw g and the C⁻¹ it was whitened with, per step (hybrid rows)
                    self.samples.setdefault(key, []).append((G.clone(), Ci.clone()))
                self.t[key] = tk + 1
                if self.track_gbar:
                    gb = self.gbar[i][0] if side == "A" else self.gbar[i][1].T
                    Mt = gb.T @ (Ci @ gb) / r
                    self.Mema[key] = b * self.Mema.get(key, 0) + (1 - b) * Mt
                    self.Mlast[key] = Mt
                    Go = G - gb
                    self.Ro[key] = b * self.Ro.get(key, 0) + (1 - b) * (Go.T @ (Ci @ Go) / r)
        return self.orig(idxs, gA, PAinv, gB, QBinv, cb)


def build_run(opt, B, lr, seed, a, pb, dev):
    net = ce.Net(a.d_in, a.d_h, a.V, a.r, seed).to(dev)
    T = a.N // B
    refresh = max(5, round(a.refresh_frac * a.T_ref))
    argv = lt.opt_argv(opt, a.k, a.oversample, refresh) + [
        "--lr", repr(lr), "--max_steps", str(T), "--warmup_steps", "0", "--lr_scheduler_type", "linear",
        "--lora_r", str(a.r), "--lora_alpha", str(a.r), "--no-log_basic_diagnostics"]
    args = make_parser().parse_args(argv)
    optim, _ = build_optimizer_from_args(args, net, args.optimizer, None, None)
    if opt.startswith("nys"):
        assert bool(optim.center_stats) == (opt == "nys_c")
    sched = build_scheduler(args, optim)
    g = torch.Generator(device=dev).manual_seed(1_000_000 + seed)
    return dict(net=net, optim=optim, sched=sched, g=g, T=T)


def train_step(run, pb, a, B, dev):
    x, p = ce.sample(pb, a, B, run["g"], dev)
    y = torch.multinomial(p, 1, generator=run["g"]).squeeze(1)
    loss = nn.functional.cross_entropy(run["net"].logits(x, pb), y)
    run["optim"].zero_grad(set_to_none=True)
    loss.backward()
    run["optim"].step()
    run["sched"].step()


def heldout_grad(net, pb):
    params = [m.lora_A["default"].weight for m in (net.m1, net.m2)] + \
        [m.lora_B["default"].weight for m in (net.m1, net.m2)]
    xe, pe = pb["x_eval"], pb["p_eval"]
    L = -(pe * torch.log_softmax(net.logits(xe, pb), -1)).sum(-1).mean()
    gr = torch.autograd.grad(L, params)
    return [(gr[0].detach(), gr[2].detach()), (gr[1].detach(), gr[3].detach())]


def frozen_rows(st, a, B, out):
    """a (reps x 8 draws), c (EMA-weighted n_frozen), d (equal n_frozen): uncentered and centered."""
    b = a.curvature_beta
    sets = {f"a{k}": ([st.draw(B) for _ in range(8)], None) for k in range(a.reps)}
    big = [st.draw(B) for _ in range(a.n_frozen)]
    sets["c"] = (big, [b ** k for k in range(a.n_frozen)][::-1])     # newest (last) draw weighted 1
    sets["d"] = (big, None)
    for name, (draws, w) in sets.items():
        w = w if w is not None else [1.0] * len(draws)
        for cen in (False, True):
            pv, qv, HA, HB, MA, MB = st.stats_from_draws(draws, w, cen)
            maps, topK = st.maps_from_stats(pv, qv, HA, HB)
            row = st.onestep(maps)
            row["topK"] = topK
            if not cen:
                row["mean_frac"] = blocks_mean(mean_frac, HA, HB, MA, MB, a.k)
            out[f"{name}_{'c' if cen else 'u'}"] = row
    return big


def opt_damped_diag(optim):
    """The optimizer's relative-damped diagonals (its _rdinv): pd (d_out), qd (d_in) per pair."""
    pd, qd = [], []
    for i in range(NM):
        S = optim.pair_state[i]
        Q, P = S["Q"].float()[None], S["P"].float()[None]
        qd.append(optim._rdinv(Q, partner_trace=P.sum(-1, keepdim=True)).square().reciprocal()[0])
        pd.append(optim._rdinv(P, partner_trace=Q.sum(-1, keepdim=True)).square().reciprocal()[0])
    return pd, qd


def whitened_H(samples, w, centered):
    """H = Σ w_k (G_k - μ)ᵀ C_k⁻¹ (G_k - μ) / Σw for samples [(G_k (r x d), C_k⁻¹ (r x r))], μ the weighted mean."""
    tot = sum(w)
    mu = sum(wk * G for wk, (G, _) in zip(w, samples)) / tot if centered else 0
    return sum(wk * (G - mu).T @ (Ci @ (G - mu)) for wk, (G, Ci) in zip(w, samples)) / tot


def maps_H_diag(st, HA, HB, pd, qd):
    lrA = [st.lowrank_part(H) for H in HA]
    lrB = [st.lowrank_part(H) for H in HB]
    return st.maps_lr(pd, qd, [u for u, _ in lrA], [k for _, k in lrA], [u for u, _ in lrB], [k for _, k in lrB])


def frozen_kl_inverses(st, pv, qv):
    """C_B⁻¹ (whitens g_A) and C_A⁻¹ (whitens g_B) of the frozen-state KL fit, per module."""
    CBi = [_damped_pow((st.B0[i].T * maxrel(pv[i])) @ st.B0[i], -1.0) for i in range(NM)]
    CAi = [_damped_pow((st.A0[i] * maxrel(qv[i])) @ st.A0[i].T, -1.0) for i in range(NM)]
    return CBi, CAi


def hybrid_rows(st, a, Su, optim, big, out):
    """Swap the whitening C⁻¹ and the diagonal between the frozen-draw and the optimizer-history statistics.
      d_optCinv  frozen d draws, whitened by the optimizer's current C⁻¹ (last step's), diagonal = diag(H)
      d_optC     frozen d draws, optimizer's current C⁻¹ AND its damped Q/P diagonal
      b_win      the optimizer's per-step sample history (raw g_t, its own C_t⁻¹, weights β^(s-t)), diagonal = diag(H):
                 the control that should reproduce b_unc (centered: own weighted mean, not the lagged one)
      b_optdiag  b_win with the optimizer's damped Q/P diagonal
      b_frozenKL the same history whitened by the frozen-state KL fit of the d draws (C⁻¹ and diagonal)
      b_selfKL   the history with its own weighted KL fit at the frozen state (the swap construction on it)"""
    b = a.curvature_beta
    keys = [(i, sd) for i in range(NM) for sd in ("A", "B")]
    hist = {kk: Su.samples[kk] for kk in keys}
    n = len(hist[(0, "A")])
    assert all(len(v) == n for v in hist.values())
    wh = [b ** (n - 1 - t) for t in range(n)]
    hist_draws = [[(hist[(i, "A")][t][0], hist[(i, "B")][t][0].T) for i in range(NM)] for t in range(n)]
    opt_pd, opt_qd = opt_damped_diag(optim)
    for cen in (False, True):
        tag = "c" if cen else "u"
        wd = [1.0] * len(big)
        # frozen draws with the optimizer's whitening
        HA = [whitened_H([(d[i][0], Su.Cinv[(i, "A")]) for d in big], wd, cen) for i in range(NM)]
        HB = [whitened_H([(d[i][1].T, Su.Cinv[(i, "B")]) for d in big], wd, cen) for i in range(NM)]
        out[f"d_optCinv_{tag}"] = st.onestep(maps_H_diag(st, HA, HB, [maxrel(H.diagonal()) for H in HB],
                                                         [maxrel(H.diagonal()) for H in HA]))
        out[f"d_optC_{tag}"] = st.onestep(maps_H_diag(st, HA, HB, opt_pd, opt_qd))
        # optimizer history, its own per-step whitening
        HA = [whitened_H(hist[(i, "A")], wh, cen) for i in range(NM)]
        HB = [whitened_H(hist[(i, "B")], wh, cen) for i in range(NM)]
        out[f"b_win_{tag}"] = st.onestep(maps_H_diag(st, HA, HB, [maxrel(H.diagonal()) for H in HB],
                                                     [maxrel(H.diagonal()) for H in HA]))
        out[f"b_optdiag_{tag}"] = st.onestep(maps_H_diag(st, HA, HB, opt_pd, opt_qd))
        # optimizer history, frozen-state KL fit of the d draws (fit centered for the centered row, as in the swap)
        w1 = [1.0 / len(big)] * len(big)
        mu = [[sum(x * d[i][sd] for x, d in zip(w1, big)) for sd in (0, 1)] for i in range(NM)]
        pv, qv = st.kl_fit(big, w1, mu if cen else None)
        CBi, CAi = frozen_kl_inverses(st, pv, qv)
        HA = [whitened_H([(G, CBi[i]) for G, _ in hist[(i, "A")]], wh, cen) for i in range(NM)]
        HB = [whitened_H([(G, CAi[i]) for G, _ in hist[(i, "B")]], wh, cen) for i in range(NM)]
        out[f"b_frozenKL_{tag}"] = st.onestep(maps_H_diag(st, HA, HB, [maxrel(p) for p in pv], [maxrel(q) for q in qv]))
        pv, qv, HA, HB, _, _ = st.stats_from_draws(hist_draws, wh, cen)
        out[f"b_selfKL_{tag}"] = st.onestep(st.maps_from_stats(pv, qv, HA, HB)[0])


def opt_metric_maps(st, optim):
    """The optimizer's actual metric: relative-damped Q/P diagonal (its _rdinv) with the sketched U, K."""
    pd, qd, UA, KA, UB, KB = [], [], [], [], [], []
    for i, (Aw, Bw) in enumerate(optim.pairs):
        S = optim.pair_state[i]
        Q, P = S["Q"].float()[None], S["P"].float()[None]
        qd.append(optim._rdinv(Q, partner_trace=P.sum(-1, keepdim=True)).square().reciprocal()[0])
        pd.append(optim._rdinv(P, partner_trace=Q.sum(-1, keepdim=True)).square().reciprocal()[0])
        for side, Ul, Kl in (("A", UA, KA), ("B", UB, KB)):
            s = optim._store((i,), side)
            optim._lr_cache = {}
            Ul.append(optim._U(s)[0].clone())
            Kl.append(s["K"][0].clone())
    optim._lr_cache = {}
    return st.maps_lr(pd, qd, UA, KA, UB, KB)


def run_trajectory(a, pb, dev, B, lr, states, log):
    runs = {o: build_run(o, B, lr, a.seed, a, pb, dev) for o in ("nys", "nys_c")}
    sh = {o: Shadow(runs[o]["optim"], a.curvature_beta, o == "nys") for o in runs}
    sh["nys"].keep_samples = bool(a.hybrid)
    out = []
    T = runs["nys"]["T"]
    for t in range(T):
        sh["nys"].gbar = heldout_grad(runs["nys"]["net"], pb)      # ḡ at θ_t, before the step
        for o in runs:
            train_step(runs[o], pb, a, B, dev)
        if t + 1 not in states:
            continue
        t0 = time.time()
        rec = dict(B=B, lr=lr, step=t + 1, T=T, kl={o: ce.evaluate(runs[o]["net"], pb)[0] for o in runs})
        st = State(runs["nys"]["net"], pb, a, B, a.n_apply, 9_000_000 + 101 * (t + 1) + B)
        rows = {}
        big = frozen_rows(st, a, B, rows)
        if a.hybrid:
            hybrid_rows(st, a, sh["nys"], runs["nys"]["optim"], big, rows)
        k = a.k
        Su, Sc = sh["nys"], sh["nys_c"]
        keys = [(i, sd) for i in range(NM) for sd in ("A", "B")]

        def stats_from(Rd):
            HA = [Rd[(i, "A")] for i in range(NM)]
            HB = [Rd[(i, "B")] for i in range(NM)]
            return [H.diagonal() for H in HB], [H.diagonal() for H in HA], HA, HB
        for name, Rd in (("b_unc", Su.R), ("b_cs", Su.Rc), ("b_cr", Sc.R), ("b_co", Su.Ro)):
            pv, qv, HA, HB = stats_from(Rd)
            maps, topK = st.maps_from_stats(pv, qv, HA, HB)
            rows[name] = dict(st.onestep(maps), topK=topK)
        for name, o in (("bopt_unc", "nys"), ("bopt_cr", "nys_c")):
            rows[name] = st.onestep(opt_metric_maps(st, runs[o]["optim"]))
        # mean-term shares of the uncentered EMA statistic R: lagged mean m̂ᵀC⁻¹m̂ (current C⁻¹), and EMA[M_t]
        mhat = {kk: Su.m[kk] / (1 - a.curvature_beta ** Su.t[kk]) for kk in keys}
        Mm = {kk: mhat[kk].T @ (Su.Cinv[kk] @ mhat[kk]) / a.r for kk in keys}
        rows["b_unc"]["mean_frac"] = {f"m{i + 1}{sd}": mean_frac(Su.R[(i, sd)], Mm[(i, sd)], k) for i, sd in keys}
        rows["b_unc"]["gbar_ema_frac"] = {f"m{i + 1}{sd}": mean_frac(Su.R[(i, sd)], Su.Mema[(i, sd)], k)
                                          for i, sd in keys}
        for kk in ("mean_frac", "gbar_ema_frac"):
            rows["b_unc"][kk]["mean"] = float(np.mean(list(rows["b_unc"][kk].values())))
        rot = {}
        for i, sd in keys:
            E, Ms = Su.Mema[(i, sd)], Su.Mlast[(i, sd)]
            E = 0.5 * (E + E.T); Ms = 0.5 * (Ms + Ms.T)
            evE, VE = torch.linalg.eigh(E)
            evM, VM = torch.linalg.eigh(Ms)
            Vr = VM[:, -a.r:]
            rot[f"m{i + 1}{sd}"] = dict(
                erank_ema=erank(E), erank_cur=erank(Ms),
                top1_overlap=(VE[:, -1] @ VM[:, -1]).pow(2).item(),
                ema_in_cur_range=((Vr.T @ E @ Vr).trace() / E.trace()).item(),
                lagged_mean_share=(Mm[(i, sd)].trace() / E.trace()).item(),
                ema_over_cur_trace=(E.trace() / Ms.trace()).item())
        rec["rotation"] = rot
        rec["rows"] = rows
        rec["sec"] = round(time.time() - t0, 1)
        out.append(rec)
        log(rec)
    return out


def swap_state(a, pb, dev, log):
    """The swap's state: DiMuon at B16, lr --swap_lr, frac of its run; a/c/d rows at B128 plus the B16-built a rows."""
    net = ce.Net(a.d_in, a.d_h, a.V, a.r, 0).to(dev)
    T = a.N // 16
    args = make_parser().parse_args(lt.opt_argv("dimuon", a.k, a.oversample, 100) + [
        "--lr", repr(a.swap_lr), "--max_steps", str(T), "--lr_scheduler_type", "linear", "--warmup_steps", "0",
        "--lora_r", str(a.r), "--lora_alpha", str(a.r), "--no-log_basic_diagnostics"])
    opt, _ = build_optimizer_from_args(args, net, args.optimizer, None, None)
    sched = build_scheduler(args, opt)
    run = dict(net=net, optim=opt, sched=sched, g=torch.Generator(device=dev).manual_seed(7))
    for _ in range(int(0.5 * T)):
        train_step(run, pb, a, 16, dev)
    st = State(net, pb, a, 128, a.n_apply, 8_000_000)
    rows = {}
    frozen_rows(st, a, 128, rows)
    for k in range(a.reps):                    # B16-built conditioners on the same B128 apply draws (swap ratio)
        draws = [st.draw(16) for _ in range(8)]
        for cen in (False, True):
            pv, qv, HA, HB, _, _ = st.stats_from_draws(draws, [1.0] * 8, cen)
            rows[f"a{k}_b16_{'c' if cen else 'u'}"] = st.onestep(st.maps_from_stats(pv, qv, HA, HB)[0])
    rec = dict(state="swap_dimuon_B16", step=int(0.5 * T), rows=rows)
    log(rec)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--kl_iters", type=int, default=3)
    ap.add_argument("--n_gn", type=int, default=2048)
    ap.add_argument("--n_apply", type=int, default=32)
    ap.add_argument("--n_frozen", type=int, default=100)
    ap.add_argument("--curvature_beta", type=float, default=0.99, help="must match the optimizer's (_POLORA)")
    ap.add_argument("--b128_lr", type=float, default=1.0)
    ap.add_argument("--b128_states", default="150,300,450")
    ap.add_argument("--b16_lr", type=float, default=0.3)
    ap.add_argument("--b16_states", default="1000,2000,3500")
    ap.add_argument("--swap_lr", type=float, default=0.03)
    ap.add_argument("--parts", default="b128,b16,swap")
    ap.add_argument("--hybrid", action="store_true",
                    help="add the C⁻¹/diagonal hybrid rows (frozen draws with the optimizer's whitening; the optimizer's "
                         "sample history with the frozen-state KL fit)")
    ce.add_args(ap)
    a = ap.parse_args()
    assert a.curvature_beta == float(lt._POLORA[lt._POLORA.index("--curvature_beta") + 1])
    dev = "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    pb = ce.make_problem(a, dev)
    res = dict(args=vars(a), traj=[], swap=None)

    def log(rec):
        print(json.dumps(summ(rec)), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    parts = a.parts.split(",")
    if "b128" in parts:
        res["traj"] += run_trajectory(a, pb, dev, 128, a.b128_lr, {int(x) for x in a.b128_states.split(",")}, log)
    if "b16" in parts:
        res["traj"] += run_trajectory(a, pb, dev, 16, a.b16_lr, {int(x) for x in a.b16_states.split(",")}, log)
    if "swap" in parts:
        res["swap"] = swap_state(a, pb, dev, log)
    json.dump(res, open(a.out, "w"), indent=1)


def summ(rec):
    return {k: (round(v["g1"], 5) if isinstance(v, dict) and "g1" in v else v)
            for k, v in rec["rows"].items()} | {k: rec[k] for k in ("B", "step", "state", "sec") if k in rec}


if __name__ == "__main__":
    main()

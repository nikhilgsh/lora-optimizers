"""CPU tests of lora_playground.metric_score on a two-layer LoRA toy (fp64).

The toy's eval loss is cross-entropy against soft targets equal to its own softmax at w, so ḡ_eval = 0 and the exact
Hessian equals the Gauss–Newton G = Jᵀ H_out J there: the loss change along a step is ½ ΔᵀGΔ + O(Δ³).
"""
import math

import pytest
import torch
import torch.nn.functional as Fn

from lora_playground.metric_score import (Metric, Network, Scorer, fdot, progress_u, psd_pow, score_shard,
                                          summarize)
from lora_playground.optim import merged_fro_step

torch.set_default_dtype(torch.float64)
D0, D1, C, R = 6, 5, 4, 2
NAMES = ["layer0.up_proj", "layer1.down_proj"]


class ToyNet(Network):
    """x -> tanh(x W1ᵀ) -> logits = h W2ᵀ, W_l = W0_l + B_l A_l; loss = mean over batches of token-mean CE."""

    def __init__(self, seed=0, n_eval=48):
        g = torch.Generator().manual_seed(seed)
        rn = lambda *s: torch.randn(*s, generator=g)
        self.W0 = {NAMES[0]: rn(D1, D0) * 0.6, NAMES[1]: rn(C, D1) * 0.6}
        self.fac = {NAMES[0]: (rn(D1, R) * 0.3, rn(R, D0) * 0.3), NAMES[1]: (rn(C, R) * 0.3, rn(R, D1) * 0.3)}
        self.names = list(NAMES)
        self.g = g
        x = rn(n_eval, D0)
        with torch.no_grad():
            q = torch.softmax(self.logits(x), -1)
        self.eval_batches = [(x[:24], q[:24]), (x[24:], q[24:])]

    def logits(self, x, dfac=None, sign=1.0):
        W = {}
        for n in self.names:
            B, A = self.fac[n]
            if dfac is not None:
                B, A = B + sign * dfac[n][0], A + sign * dfac[n][1]
            W[n] = self.W0[n] + B @ A
        return torch.tanh(x @ W[NAMES[0]].T) @ W[NAMES[1]].T

    def loss(self, batches, dfac=None):
        tot = 0.0
        for x, y in batches:
            z = self.logits(x, dfac)
            ce = -(y * torch.log_softmax(z, -1)).sum(-1) if y.dtype.is_floating_point else Fn.cross_entropy(
                z, y, reduction="none")
            tot = tot + ce.mean() / len(batches)
        return tot

    def grad(self, batches, dfac=None):
        leaves = {n: (self.fac[n][0].clone().requires_grad_(), self.fac[n][1].clone().requires_grad_())
                  for n in self.names}
        saved = self.fac
        self.fac = leaves
        L = self.loss(batches, dfac)
        gs = torch.autograd.grad(L, [t for n in self.names for t in leaves[n]])
        self.fac = saved
        return {n: (gs[2 * i], gs[2 * i + 1]) for i, n in enumerate(self.names)}

    def gn(self, dfac):
        tot = 0.0
        for x, _ in self.eval_batches:
            zp, zm = self.logits(x, dfac, 1.0), self.logits(x, dfac, -1.0)
            dz, p = (zp - zm) / 2, torch.softmax((zp + zm) / 2, -1)
            pdz = (p * dz).sum(-1)
            tot += ((p * dz * dz).sum(-1) - pdz ** 2).sum().item() / (x.shape[0] * len(self.eval_batches))
        return tot

    def gn_split(self, dfac):
        flat = [t for n in self.names for t in self.fac[n]]
        dflat = [t for n in self.names for t in dfac[n]]

        def f(*ts):
            saved = self.fac
            self.fac = {n: (ts[2 * i], ts[2 * i + 1]) for i, n in enumerate(self.names)}
            out = torch.cat([self.logits(x) for x, _ in self.eval_batches])
            self.fac = saved
            return out
        z, dz = torch.func.jvp(f, tuple(flat), tuple(dflat))
        p = torch.softmax(z, -1)
        w = torch.cat([torch.full((x.shape[0], 1), 1.0 / (x.shape[0] * len(self.eval_batches)))
                       for x, _ in self.eval_batches])
        u = w * (p * dz - p * (p * dz).sum(-1, keepdim=True))
        _, vjp = torch.func.vjp(f, *flat)
        g = vjp(u)
        per = {n: ((g[2 * i] * dfac[n][0]).sum() + (g[2 * i + 1] * dfac[n][1]).sum()).item()
               for i, n in enumerate(self.names)}
        return self.gn(dfac), per

    def exact(self, dfac, g0):
        g1 = self.grad(self.eval_batches, dfac)
        per = {n: (((g1[n][0] - g0[n][0]) * dfac[n][0]).sum() + ((g1[n][1] - g0[n][1]) * dfac[n][1]).sum()).item()
               for n in self.names}
        return sum(per.values()), per

    # dense helpers (independent of the scorer)
    def flat(self, d):
        return torch.cat([t.reshape(-1) for n in self.names for t in d[n]])

    def unflat(self, v):
        out, o = {}, 0
        for n in self.names:
            B, A = self.fac[n]
            out[n] = (v[o:o + B.numel()].view_as(B), v[o + B.numel():o + B.numel() + A.numel()].view_as(A))
            o += B.numel() + A.numel()
        return out

    def dense_hessian(self):
        v0 = self.flat(self.fac)
        saved = self.fac

        def L(v):
            self.fac = self.unflat(v)
            out = self.loss(self.eval_batches)
            return out
        H = torch.autograd.functional.hessian(L, v0)
        self.fac = saved
        return H

    def dense_gn(self):
        v0 = self.flat(self.fac)
        saved = self.fac
        Gs = 0
        for x, _ in self.eval_batches:
            def z(v):
                self.fac = self.unflat(v)
                return self.logits(x)
            J = torch.autograd.functional.jacobian(z, v0)               # (n, C, P)
            self.fac = saved
            p = torch.softmax(self.logits(x), -1)
            Hout = torch.diag_embed(p) - p[:, :, None] * p[:, None, :]
            Gs = Gs + torch.einsum("ncp,ncd,ndq->pq", J, Hout, J) / (x.shape[0] * len(self.eval_batches))
        return Gs


def toy_metric(seed, d):
    g = torch.Generator().manual_seed(seed)
    U, _ = torch.linalg.qr(torch.randn(d, 1, generator=g))
    return Metric(Dinv=0.5 + torch.rand(d, generator=g), U=U, lam=torch.tensor([0.2 + 3 * torch.rand(1, generator=g)
                                                                                 .item()]))


def metrics_for(rule_fn):
    return {(0, "A"): rule_fn(1, D0), (0, "B"): rule_fn(2, D1), (1, "A"): rule_fn(3, D1), (1, "B"): rule_fn(4, C)}


def train_noise(net, n, seed=7, bs=6):
    """Per-minibatch gradients with hard labels on fresh inputs (real minibatch noise of the toy)."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        x = torch.randn(bs, D0, generator=g)
        y = torch.randint(0, C, (bs,), generator=g)
        out.append(net.grad([(x, y)]))
    return out


def run(net, metrics, noise, kinds=("linR",), lr=1e-2, probes=(), within_exact=False, split=()):
    sc = Scorer(net, metrics, lr, kinds=kinds)
    res = score_shard(net, sc, lambda b: noise[b], len(noise), list(range(len(noise))), probes=probes,
                      split_samples=split, within_exact=within_exact, log=lambda *a: None)
    return sc, res


def test_metric_lowrank_matches_dense():
    m = toy_metric(0, 7)
    S = m.dense_S(7)
    X = torch.eye(7) + (m.U * (m.lam.rsqrt() - 1)) @ m.U.T
    assert torch.allclose(S, m.Dinv[:, None] * X)
    v = torch.randn(3, 7)
    assert torch.allclose(m.Y(v), v @ S @ S.T)
    assert torch.allclose(m.St(v), v @ S.T)
    assert torch.allclose(Metric(S=S).Y(v), m.Y(v))


def test_N_matches_direct_monte_carlo():
    """N (scorer, GN central difference) = mean ΔᵀHΔ with dense exact H; ½N = mean of the loss change L(w+Δ) - L(w)."""
    net = ToyNet()
    g0 = net.grad(net.eval_batches)
    assert math.sqrt(fdot(g0, g0, net.names)) < 1e-12            # soft-target point: ḡ_eval = 0, H = G
    noise = train_noise(net, 24)
    mets = {"cand": metrics_for(toy_metric)}
    sc, res = run(net, mets, noise, split=(0, 1, 2))
    row = summarize([res])[("cand", "linR")]
    # independent dense construction of every Δ_b
    n = len(noise)
    gbar = {k: (sum(g[k][0] for g in noise) / n, sum(g[k][1] for g in noise) / n) for k in net.names}
    H = net.dense_hessian()
    G = net.dense_gn()
    assert torch.allclose(H, G, atol=1e-10)
    q_exact, dL = [], []
    for g in noise:
        z = {k: (g[k][0] - gbar[k][0], g[k][1] - gbar[k][1]) for k in net.names}
        D = {}
        for i, k in enumerate(net.names):
            W = {}
            for s, rows_all, x in (("A", [h[k][1] - gbar[k][1] for h in noise], z[k][1]),
                                   ("B", [(h[k][0] - gbar[k][0]).T for h in noise], z[k][0].T)):
                Sd = mets["cand"][(i, s)].dense_S(x.shape[1])
                Y = Sd @ Sd.T
                Rb = sum(r_ @ Y @ r_.T for r_ in rows_all) / (n - 1)
                e, V = torch.linalg.eigh(Rb)
                W[s] = (V @ torch.diag(e.rsqrt()) @ V.T) @ x @ Y
            B, A = net.fac[k]
            dA, dB, _, _ = merged_fro_step(A[None], B[None], W["A"][None], W["B"].T[None], 1e-2)
            D[k] = (dB[0].double(), dA[0].double())
        v = net.flat(D)
        q_exact.append((v @ H @ v).item())
        dL.append((net.loss(net.eval_batches, D) - net.loss(net.eval_batches)).item())
    N_mc = sum(q_exact) / n
    assert row["N"][0] == pytest.approx(N_mc, rel=1e-4)        # central-difference truncation O(|Δ|²): ~1e-5 here
    assert 0.5 * row["N"][0] == pytest.approx(sum(dL) / n, rel=2e-2)
    # per-pair split (linearized J) sums to N (central difference), up to the same O(|Δ|²) truncation
    assert row["split_check"][0] == pytest.approx(1.0, abs=1e-4)


def test_cross_share_zero_for_independent_layers_positive_for_shared_output_noise():
    net = ToyNet(seed=1)
    mets = {"I": metrics_for(lambda s, d: Metric())}
    g = torch.Generator().manual_seed(3)
    # independent per-layer noise, antithetic in layer 1 so the sample cross moment is exactly zero
    base = []
    for _ in range(16):
        base.append({k: (torch.randn(net.fac[k][0].shape, generator=g), torch.randn(net.fac[k][1].shape, generator=g))
                     for k in net.names})
    indep = []
    for e in base:
        indep.append(e)
        indep.append({NAMES[0]: e[NAMES[0]], NAMES[1]: (-e[NAMES[1]][0], -e[NAMES[1]][1])})
    _, res = run(net, mets, indep, within_exact=True)
    S = res["samples"]
    N = sum(S[b][("I", "linR")]["N"] for b in S)
    Nin = sum(S[b][("I", "linR")]["N_in_exact"] for b in S)
    assert abs(1 - Nin / N) < 1e-4
    # shared output noise: sampled-label gradients on the eval inputs, ζ = Jᵀ(p - e_y) ω couples the layers
    x = torch.cat([xb for xb, _ in net.eval_batches])
    p = torch.softmax(net.logits(x), -1)
    shared = []
    for b in range(64):
        idx = torch.randint(0, x.shape[0], (8,), generator=g)
        y = torch.multinomial(p[idx], 1, generator=g)[:, 0]
        shared.append(net.grad([(x[idx], y)]))
    _, res = run(net, mets, shared, within_exact=True)
    S = res["samples"]
    N = sum(S[b][("I", "linR")]["N"] for b in S)
    Nin = sum(S[b][("I", "linR")]["N_in_exact"] for b in S)
    chi_exact = 1 - Nin / N
    assert chi_exact > 0.1
    row = summarize([res])[("I", "linR")]
    assert row["chi"][0] == pytest.approx(chi_exact, abs=max(4 * row["chi"][1], 0.02))    # sign-flip estimator


def test_identity_lin_is_normalized_sgd():
    """Y = I with the lin form and no Cr: Δ = merged-Frobenius normalized SGD on the noise; N and π by hand."""
    net = ToyNet(seed=2)
    noise = train_noise(net, 20, seed=11)
    mets = {"I": metrics_for(lambda s, d: Metric())}
    _, res = run(net, mets, noise, kinds=("lin",))
    row = summarize([res], ref="I")[("I", "lin")]
    n = len(noise)
    gbar = {k: (sum(g[k][0] for g in noise) / n, sum(g[k][1] for g in noise) / n) for k in net.names}
    G = net.dense_gn()
    Ns, cbar = [], {}
    for g in noise:
        D = {}
        for i, k in enumerate(net.names):
            zB, zA = g[k][0] - gbar[k][0], g[k][1] - gbar[k][1]
            B, A = net.fac[k]
            dA, dB = zA / zA.norm(), zB / zB.norm()
            s = 1e-2 / (B @ dA + dB @ A).norm()
            D[k] = (-s * dB, -s * dA)
            cbar[(i, "A")] = cbar.get((i, "A"), 0) + (s / zA.norm()).item() / n
            cbar[(i, "B")] = cbar.get((i, "B"), 0) + (s / zB.norm()).item() / n
        v = net.flat(D)
        Ns.append((v @ G @ v).item())
    assert row["N"][0] == pytest.approx(sum(Ns) / n, rel=1e-4)      # central-difference truncation O(|Δ|²)
    h = [{k: tuple(sum(noise[b][k][j] for b in range(par, n, 2)) / (n // 2) for j in (0, 1)) for k in net.names}
         for par in (0, 1)]
    pi = sum(cbar[(i, "A")] * (h[0][k][1] * h[1][k][1]).sum().item() + cbar[(i, "B")] * (h[0][k][0] * h[1][k][0])
             .sum().item() for i, k in enumerate(net.names))
    assert row["pi_split_half"] == pytest.approx(pi, rel=1e-5)


def test_floor_probe_is_square_root_of_P_and_hutchinson_unbiased():
    net = ToyNet(seed=3)
    noise = train_noise(net, 16, seed=5)
    mets = {"cand": metrics_for(toy_metric)}
    sc, res = run(net, mets, noise, probes=range(300))
    cb = res["cbar_all"][("cand", "linR")]
    v0 = net.flat(net.fac)
    P_ = v0.numel()
    cols_M, cols_P = [], []
    for j in range(P_):
        e = torch.zeros(P_)
        e[j] = 1.0
        ed = net.unflat(e)
        cols_M.append(net.flat(sc.probe_step("cand", "linR", ed, cb)))
        Pe = {}
        for i, k in enumerate(net.names):
            rw = sc.side_rows(ed, k)
            wa = cb[(i, "A")] * sc.linear_op("cand", "linR", i, "A", rw["A"])
            wb = cb[(i, "B")] * sc.linear_op("cand", "linR", i, "B", rw["B"])
            Pe[k] = (wb.T, wa)
        cols_P.append(net.flat(Pe))
    M = torch.stack(cols_M, 1)
    Pm = torch.stack(cols_P, 1)
    assert torch.allclose(M @ M.T, Pm, atol=1e-6 * Pm.abs().max())
    G = net.dense_gn()
    tr = torch.trace(G @ Pm).item()
    row = summarize([res])[("cand", "linR")]
    assert abs(row["F"][0] - tr) < 4 * row["F"][1]
    assert row["F"][1] < 0.1 * tr


def test_progress_u_statistic_matches_brute_force_and_jackknife():
    net = ToyNet(seed=4)
    noise = train_noise(net, 12, seed=9)
    mets = {"cand": metrics_for(toy_metric)}
    sc, res = run(net, mets, noise)
    cb = res["cbar_all"][("cand", "linR")]
    n = len(noise)
    tot = 0.0
    for a_ in range(n):
        for b_ in range(n):
            if a_ == b_:
                continue
            for i, k in enumerate(net.names):
                ra, rb = sc.side_rows(noise[a_], k), sc.side_rows(noise[b_], k)
                for s in "AB":
                    tot += cb[(i, s)] * (ra[s] * sc.linear_op("cand", "linR", i, s, rb[s])).sum().item()
    pi, se, loo = progress_u(res["prog_u"][("cand", "linR")], cb, n)
    assert pi == pytest.approx(tot / (n * (n - 1)), rel=1e-9)
    assert se > 0 and len(loo) == n
    row = summarize([res])[("cand", "linR")]
    assert row["pi"] == pi and row["pi_se"] == se


def test_merged_partials_equal_one_pass():
    """Two shards' pass-1 sums, merged, give the same ḡ, halves and R̄^-1/2 as one pass over all noise."""
    net = ToyNet(seed=5)
    noise = train_noise(net, 10, seed=3)
    mets = {"cand": metrics_for(toy_metric)}
    full = Scorer(net, mets, 1e-2)
    for b, g in enumerate(noise):
        full.accumulate(b, g)
    full.finalize()
    parts = []
    for r in (0, 1):
        sc = Scorer(net, mets, 1e-2)
        for b, g in enumerate(noise):
            if b % 2 == r:
                sc.accumulate(b, g)
        parts.append(sc.export_partial())
    merged = Scorer(net, mets, 1e-2)
    merged.merge_partials(parts)
    merged.finalize()
    for k in net.names:
        assert torch.allclose(merged.gbar[k][1], full.gbar[k][1])
        assert torch.allclose(merged.gh[1][k][0], full.gh[1][k][0])
    for key in full.Ri:
        assert torch.allclose(merged.Ri[key], full.Ri[key])


def test_two_shards_with_file_comm_equal_one_shard(tmp_path):
    """score_shard on two shards (threads) joined by the CLI's FileComm gives the one-shard samples, c̄ and π."""
    import importlib.util
    import threading
    spec = importlib.util.spec_from_file_location("score_metric_cli", "scripts/diag/score_metric.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    net = ToyNet(seed=6)
    noise = train_noise(net, 8, seed=2)
    mets = {"cand": metrics_for(toy_metric)}
    _, one = run(net, mets, noise)
    out = [None, None]

    def shard(r):
        sc = Scorer(net, mets, 1e-2)
        out[r] = score_shard(net, sc, lambda b: noise[b], 8, [b for b in range(8) if b % 2 == r],
                             noise_ids=[b for b in range(8) if b % 2 == r],
                             comm=cli.FileComm(str(tmp_path), r, 2), log=lambda *a: None)
    th = [threading.Thread(target=shard, args=(r,)) for r in (0, 1)]
    [t.start() for t in th]
    [t.join() for t in th]
    two = summarize(out)[("cand", "linR")]
    ref = summarize([one])[("cand", "linR")]
    for f in ("N", "N_in"):
        assert two[f][0] == pytest.approx(ref[f][0], rel=1e-9)
    assert two["pi"] == pytest.approx(ref["pi"], rel=1e-9) and two["pi_se"] == pytest.approx(ref["pi_se"], rel=1e-9)
    key = ("cand", "linR")
    assert out[0]["cbar_all"][key] == pytest.approx(one["cbar_all"][key], rel=1e-9)


def test_psd_pow():
    A = torch.randn(5, 5)
    M = A @ A.T + 0.1 * torch.eye(5)
    Mi4 = psd_pow(M, -0.25)
    assert torch.allclose(Mi4 @ Mi4 @ Mi4 @ Mi4 @ M, torch.eye(5), atol=1e-8)

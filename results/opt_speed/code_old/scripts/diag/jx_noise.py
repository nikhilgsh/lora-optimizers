"""Noise scale and coupling bias of the 6-stream cross yardstick J× (scripts/diag/family_floor.py, dmm_dirs.py).

Symbols. Z_u = rows_u / sqrt(r) (r x d) the captured row block of step u; stream of u = u mod 6; b = β^6;
w_u(t) = (1 - b) b^(number of later updates of u's stream up to t) the weight of step u in its stream's running average
T_s(t) = Σ_u w_u Z_uᵀ Z_u. A candidate is a symmetric X (d x d, inverse metric in units of T / τ, τ and the diagonal D
those of the candidate's own fit streams); target of stream s: C_s = T_s / τ + δ I (δ = 1e-8).
    J×(X; i, j) = 1 - lin / sqrt(d quad),  lin = (tr X C_i + tr X C_j) / 2,  quad = tr(X C_i X C_j).
Per-step statistics of X (W_u = Z_u X):  a_u = tr(Z_u X Z_uᵀ),  n_u = ||W_u||_F²,  Q_uv = ||W_u Z_vᵀ||_F² = tr(X Ĉ_u X Ĉ_v)
with Ĉ_u = Z_uᵀ Z_u, so that  tr X T_i = Σ_u w_u a_u  and  tr(X T_i X T_j) = Σ_u Σ_v w_u w_v Q_uv: the score, every
resampled score and the cross moment at every lag are sums over the saved (a, n, Q).

`stats` (GPU): for one side and the steps t in --steps, every candidate
    polon3, polon_level, d1_nm      dmm_dirs.py --dump_dir (sketch on streams 0-2; level / shrink; the one-direction algorithm)
    top4, alg4, F1, F0              family_floor.py's saved parameters (fit on streams 0-3): exact top-256 at polon's diagonal
                                    with its own level, the one-direction member, the feasible floor, the unrestricted optimum
    alg3, F1_3                      the same from the _p3 files (directions from streams 0-2, weights still on {0,1}|{2,3})
    perp, inU                       probes: the two parts of top4 (S P⊥ S / z and S U diag(1/λ) Uᵀ S)
-> a_u, n_u, Q_uv for u, v <= --nmax; with the truth passes T*_ck (ck = 100, 200, 300; passes p1, p2 and their half
blocks a, b; scripts/diag/pop_truth_early.load_truth): tr(X T), tr(X T X), tr(X T1_ck X T2_ck') and the series
g_u(ck) = tr(X Ĉ_u X T*_ck), T*_ck = (p1 + p2) / 2.
`analyze` (CPU) -> results/jx_noise:
  noise.txt     s.e. of J× and of paired differences: block bootstrap over time blocks of the scoring streams (the same
                resamples for every candidate, weights renormalized per stream), and the scoring pairs (3,4), (3,5), (4,5)
                for candidates fitted on streams 0-2. Conditional on the fitted candidates (no fit noise).
  coupling.txt  (2a) J× against truth-pass targets (window (100, t], T* linear between checkpoints); (2b) κ(l), the
                stream x stream cross moment by lag; (2b') jump at a checkpoint of h_u = tr(X Ĉ_u X T*_ck) / tr(X Ĉ_u)
                (steps u <= ck fed the checkpoint's weights, later steps did not; the FRESH steps right after it are left
                out); (2b'') h_u over its same-weights value tr(X T1 X T2) / tr(X T): the level ρ and single steps.
  verdict.txt, digest.txt   the implied bias of J×, of differences and of the level; one block per side.
  Convention used and NOT traced through the checkpoint writer: ckpt_step<ck> holds the weights after step ck, so the
  rows of step ck + 1 are drawn at the truth pass's weights (rows index = the optimizer's step counter, optim.py
  `_stream_rows_step`); the single-step profile (2b'') peaks at ck + 1, ck + 2, as this convention predicts.

    python scripts/diag/jx_noise.py stats --side 3.q_proj.A
    python scripts/diag/jx_noise.py analyze
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

ROWS = "/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16_400"
TRUTH = "/mnt/ceph/users/nghosh/dside_kl_fit/early_truth_b16"
FLOOR = "/mnt/ceph/users/nghosh/dside_kl_fit/family_floor"
OUT = "/mnt/ceph/users/nghosh/dside_kl_fit/jx_noise"
NS = 6
SIDES = ("3.up_proj.B", "3.gate_proj.B", "3.down_proj.A", "3.q_proj.A", "3.q_proj.B", "3.v_proj.B")
CKS = (100, 200, 300)
KINDS = (("p1", "p2"), ("a1", "a2"), ("b1", "b2"))
DT = torch.float64


# ───────────────────────────────────────────── candidates ─────────────────────────────────────────────
def dense_x(D, a, w, L, M):
    """X = D^-1/2 S (w I + L M Lᵀ) S D^-1/2, S = exp(a / 2); fp64."""
    s = (0.5 * a.to(DT)).exp() * D.to(DT).rsqrt()
    L = L.to(DT)
    Y = (L @ M.to(DT)) @ L.T
    Y.diagonal().add_(w)
    Y = Y * s.unsqueeze(1) * s.unsqueeze(0)
    return 0.5 * (Y + Y.T)


def candidates(side, t, dev, dirs_dir):
    """Yields (name, tau, saved score or None, streams used to fit, X fp64 on dev)."""
    to = lambda x: x.to(dev)
    pd = os.path.join(dirs_dir, f"{side}_step{t}.pt")
    if os.path.exists(pd):
        f = torch.load(pd, map_location="cpu", weights_only=False)
        for nm, key in (("polon3", "polon"), ("polon_level", "fam_fwd"), ("d1_nm", "d1_nm")):
            c = f["cands"][key]
            yield nm, f["tau"], c["J"], 3, dense_x(to(f["D"] * c["m"]), torch.zeros_like(to(f["D"])), 1.0, to(c["U"]),
                                                  torch.diag(1.0 / to(c["K"]).to(DT) - 1.0))
    for tag, sfx, nfit in (("4", "", 4), ("3", "_p3", 3)):
        pf = os.path.join(FLOOR, f"{side}_step{t}{sfx}.pt")
        if not os.path.exists(pf):
            continue
        f = torch.load(pf, map_location="cpu", weights_only=False)
        D0, zero = to(f["D0"]), torch.zeros_like(to(f["D0"]))
        U, lam, z = to(f["polon"]["U"]), to(f["polon"]["lam"]).to(DT), f["polon"]["z"]
        al, F1, F0 = f["alg"], f["F1"], f["F0"]
        yield "alg" + tag, f["tau"], None, 4, dense_x(D0, (D0 / to(al["D"])).log(), 1.0, to(al["U"]),
                                                     torch.diag(1.0 / to(al["K"]).to(DT) - 1.0))
        yield ("F1" if tag == "4" else "F1_3"), f["tau"], F1["score"], 4, dense_x(
            D0, to(F1["a"]), 1.0, to(F1["U"]), torch.diag(1.0 / to(F1["K"]).to(DT) - 1.0))
        if tag == "3":
            continue
        G = to(F0["G"]).to(DT)
        yield "F0", f["tau"], F0["score"], 4, dense_x(
            D0, to(F0["a"]), 1.0, G, -torch.linalg.inv(torch.eye(G.shape[1], dtype=DT, device=dev) + G.T @ G))
        yield "top4", f["tau"], None, 4, dense_x(D0, zero, 1.0 / z, U, torch.diag(1.0 / lam - 1.0 / z))
        yield "perp", f["tau"], None, 4, dense_x(D0, zero, 1.0 / z, U, torch.diag(torch.full_like(lam, -1.0 / z)))
        yield "inU", f["tau"], None, 4, dense_x(D0, zero, 0.0, U, torch.diag(1.0 / lam))


# ───────────────────────────────────────────── GPU statistics ─────────────────────────────────────────
@torch.no_grad()
def step_stats(X, Zs, truth, chunk=8):
    """a, n (N,), Q (N, N), truth traces and g series for one dense X (fp64). Zs (N, r, d) fp32."""
    N, r, d = Zs.shape
    Zf = Zs.reshape(N * r, d)
    W = torch.empty_like(Zf)
    a, n = torch.zeros(N, dtype=DT, device=X.device), torch.zeros(N, dtype=DT, device=X.device)
    for i in range(0, N, chunk):
        sl = slice(i * r, min(i + chunk, N) * r)
        Zc = Zf[sl].to(DT)
        Wc = Zc @ X
        a[i:i + chunk] = (Wc * Zc).reshape(-1, r * d).sum(1)
        n[i:i + chunk] = Wc.square().reshape(-1, r * d).sum(1)
        W[sl] = Wc.float()
    Q = torch.zeros(N, N, dtype=DT, device=X.device)
    for i in range(0, N, chunk):
        c = min(i + chunk, N) - i
        P = W[i * r:(i + c) * r] @ Zf.T
        Q[i:i + c] = P.square_().reshape(c, r, N, r).sum((1, 3)).to(DT)
    out = dict(a=a.cpu(), n=n.cpu(), Q=(0.5 * (Q + Q.T)).cpu(), Q_asym=((Q - Q.T).abs().max() / Q.abs().max()).item(),
               trX=X.diagonal().sum().item(), frX=X.square().sum().item())
    if truth:
        lin, lxx, quad, g = {}, {}, {}, {}
        for k1, k2 in KINDS:
            A = {}
            for ck in truth:
                for k in (k1, k2):
                    A[(ck, k)] = X @ truth[ck][k]
                    lin[f"{ck}|{k}"] = A[(ck, k)].diagonal().sum().item()
                    lxx[f"{ck}|{k}"] = (A[(ck, k)] * X).sum().item()
            for c1 in truth:
                for c2 in truth:
                    quad[f"{c1}|{k1}|{c2}|{k2}"] = (A[(c1, k1)] * A[(c2, k2)].T).sum().item()
            del A
        for ck in truth:
            Tm = (0.5 * (truth[ck]["p1"] + truth[ck]["p2"])).float()
            gs = torch.zeros(N, dtype=DT, device=X.device)
            for i in range(0, N, 4 * chunk):
                sl = slice(i * r, min(i + 4 * chunk, N) * r)
                gs[i:i + 4 * chunk] = ((W[sl] @ Tm) * W[sl]).reshape(-1, r * d).sum(1).to(DT)
            g[str(ck)] = gs.cpu()
            del Tm
        out.update(t_lin=lin, t_lxx=lxx, t_quad=quad, g=g)
    del W
    return out


def run_stats(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(a.device)
    t0 = time.time()
    f = torch.load(os.path.join(ROWS, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    N = min(a.nmax, f["rows"].shape[0])
    r, d = f["rows"].shape[1:]
    steps = sorted(int(x) for x in a.steps.split(","))
    tau0 = torch.load(os.path.join(FLOOR, f"{a.side}_step{steps[0]}.pt"), map_location="cpu", weights_only=False)["tau"]
    Zs = f["rows"][:N].to(dev).float() / math.sqrt(r * tau0)
    truth = {}
    if not a.no_truth:
        from pop_truth_early import load_truth
        layer, mod, sd = a.side.split(".")
        for ck in CKS:
            T, _, meta = load_truth(TRUTH, ck, int(layer), mod, sd, dev)
            truth[ck] = {k: (T[k] / tau0) for k in ("p1", "p2", "a1", "a2", "b1", "b2")}
            del T
            print(f"truth {ck} loaded: draws per block {meta['N_block']} [{time.time() - t0:.0f}s]", flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    for t in steps:
        po = os.path.join(a.out_dir, f"{a.side}_step{t}.pt")
        if os.path.exists(po) and not a.redo:
            continue
        res = {}
        for nm, tau, saved, nfit, X in candidates(a.side, t, dev, a.dirs_dir):
            ts = time.time()
            st = step_stats(X, Zs, truth)
            st.update(tau=tau, saved=saved, nfit=nfit)
            res[nm] = st
            j = jx_from(st, t, (4, 5), f["curvature_beta"], d, tau0, a.delta)
            print(f"{a.side} step {t} {nm:12s} J×(4,5) {j:.5f} saved {('%.5f' % saved) if saved is not None else '   -   '} "
                  f"Q asym {st['Q_asym']:.1e} [{time.time() - ts:.0f}s]", flush=True)
            if saved is not None:
                assert abs(j - saved) < 2e-4, (nm, j, saved)
            del X
        torch.save(dict(side=a.side, step=t, d=d, r=r, N=N, tau0=tau0, beta=f["curvature_beta"], delta=a.delta, cands=res,
                        truth=bool(truth)), po)
    print(f"JX_NOISE_STATS_OK {a.side} steps {steps} {time.time() - t0:.0f}s", flush=True)


# ───────────────────────────────────────────── scoring from the statistics ────────────────────────────
def stream_weights(t, s, beta, N, lo=0):
    """w_u(t) for u = 1..N (index u - 1), zero off stream s, after t, and for u <= lo."""
    b = beta ** NS
    w = np.zeros(N)
    us = [u for u in range(1, min(t, N) + 1) if u % NS == s]
    for age, u in enumerate(reversed(us)):
        if u > lo:
            w[u - 1] = (1.0 - b) * b ** age
    return w


def jx_terms(st, wi, wj, d, tau0, delta):
    a, n, Q = (np.asarray(st[k], dtype=np.float64) for k in ("a", "n", "Q"))
    rho = tau0 / st["tau"]
    lin = 0.5 * rho * (wi @ a + wj @ a) + delta * st["trX"]
    quad = rho * rho * (wi @ Q @ wj) + rho * delta * (wi @ n + wj @ n) + delta * delta * st["frX"]
    return lin, quad


def jx_from(st, t, pair, beta, d, tau0, delta, mult=None, lo=0):
    N = len(st["a"])
    wi, wj = stream_weights(t, pair[0], beta, N, lo), stream_weights(t, pair[1], beta, N, lo)
    if mult is not None:
        wi, wj = wi * mult * (wi.sum() / (wi * mult).sum()), wj * mult * (wj.sum() / (wj * mult).sum())
    lin, quad = jx_terms(st, wi, wj, d, tau0, delta)
    return 1.0 - lin / math.sqrt(d * quad)


# ───────────────────────────────────────────── analysis (CPU) ─────────────────────────────────────────
DIFFS = (("polon3", "d1_nm"), ("polon_level", "d1_nm"), ("top4", "alg4"), ("d1_nm", "F1"), ("alg4", "F1"), ("alg3", "F1_3"),
         ("F1", "F0"))
ORDER = ("polon3", "polon_level", "d1_nm", "top4", "alg4", "F1", "F0", "alg3", "F1_3")
BLOCKS = (6, 12, 24)
LAGS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 50)
FRESH = 3


def acf(x, nlag):
    x = x - x.mean()
    v = (x * x).sum()
    return np.array([(x[l:] * x[:-l]).sum() / v for l in range(1, nlag + 1)])


def boot_mults(t, N, block, B, rng):
    """(B, N) multiplicities: time blocks of `block` consecutive steps counted back from t, resampled with replacement."""
    blk = np.array([(t - u) // block if u <= t else 0 for u in range(1, N + 1)])
    nb = blk[:t].max() + 1
    cnt = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=B)
    return cnt[:, blk].astype(np.float64)


def jx_boot(st, t, pair, beta, d, tau0, delta, M, lo=0):
    N = len(st["a"])
    a, n, Q = (np.asarray(st[k], dtype=np.float64) for k in ("a", "n", "Q"))
    rho = tau0 / st["tau"]
    Ws = []
    for s in pair:
        w = stream_weights(t, s, beta, N, lo)
        Wm = M * w
        tot = Wm.sum(1, keepdims=True)
        Ws.append(Wm * (w.sum() / np.where(tot > 0, tot, np.nan)))          # a resample with no step of a stream: nan
    lin = 0.5 * rho * (Ws[0] @ a + Ws[1] @ a) + delta * st["trX"]
    quad = rho * rho * ((Ws[0] @ Q) * Ws[1]).sum(1) + rho * delta * (Ws[0] @ n + Ws[1] @ n) + delta * delta * st["frX"]
    return 1.0 - lin / np.sqrt(d * quad)


def truth_j(st, alpha, kinds, d, tau0, delta):
    """Cross score against the truth target Σ_ck α_ck T*_ck / τ + δ I (two independent passes `kinds`)."""
    rho = tau0 / st["tau"]
    k1, k2 = kinds
    lin = sum(al * 0.5 * (st["t_lin"][f"{ck}|{k1}"] + st["t_lin"][f"{ck}|{k2}"]) for ck, al in alpha.items())
    lxx = sum(al * (st["t_lxx"][f"{ck}|{k1}"] + st["t_lxx"][f"{ck}|{k2}"]) for ck, al in alpha.items())
    quad = sum(a1 * a2 * st["t_quad"][f"{c1}|{k1}|{c2}|{k2}"] for c1, a1 in alpha.items() for c2, a2 in alpha.items())
    return 1.0 - (rho * lin + delta * st["trX"]) / math.sqrt(d * (rho * rho * quad + rho * delta * lxx + delta * delta * st["frX"]))


def interp_alpha(t, beta, N, lo, clamp=False):
    """Weights of the checkpoints in the time average Σ_u w_u T*(θ_(u-1)) over the scoring streams' steps u in (lo, t],
    T*(θ_e) linear in e between the checkpoints 100, 200, 300 (clamp: steps before 101 take T*_100)."""
    w = 0.5 * (stream_weights(t, 4, beta, N, lo) + stream_weights(t, 5, beta, N, lo))
    al = {ck: 0.0 for ck in CKS}
    for u in range(1, t + 1):
        e = u - 1
        if w[u - 1] == 0:
            continue
        if e < CKS[0]:
            assert clamp
            al[CKS[0]] += w[u - 1]
            continue
        j = min(int((e - CKS[0]) // 100), len(CKS) - 2)
        f = (e - CKS[j]) / 100.0
        al[CKS[j]] += w[u - 1] * (1 - f)
        al[CKS[j + 1]] += w[u - 1] * f
    return {ck: v for ck, v in al.items() if v != 0}


def jump_fit(h, ck, half, streams=None):
    """OLS of h_u on [1, u - ck - 1/2, 1(u <= ck)] over u in (ck - half, ck + half] (only steps of `streams` if given);
    returns (level α, jump γ, s.e. of γ) with a Newey-West (lag 6 observations) covariance."""
    us = np.arange(ck - half + 1, ck + half + 1)
    us = us[(us <= ck) | (us > ck + FRESH)]          # the FRESH steps after the checkpoint are drawn at (nearly) its weights
    if streams is not None:
        us = us[np.isin(us % NS, streams)]
    y = h[us - 1]
    Xd = np.stack([np.ones(len(us)), us - ck - 0.5, (us <= ck).astype(float)], 1)
    XtXi = np.linalg.inv(Xd.T @ Xd)
    co = XtXi @ Xd.T @ y
    e = y - Xd @ co
    Xe = Xd * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, 7):
        G = Xe[l:].T @ Xe[:-l]
        S += (1 - l / 7.0) * (G + G.T)
    cov = XtXi @ S @ XtXi
    return co[0] + 0.5 * co[2], co[2], math.sqrt(cov[2, 2])


def lag_curve(st, lo, hi):
    """κ(l) = Σ_s Q_(s, s+l) / Σ_s a_s a_(s+l) over s, s + l in (lo, hi], and its delete-block (25 steps) jackknife s.e."""
    a, Q = np.asarray(st["a"], dtype=np.float64), np.asarray(st["Q"], dtype=np.float64)
    out, med, top = {}, {}, {}
    for l in range(1, 51):
        s = np.arange(lo, hi - l)                 # 0-based index of step s + 1
        num, den = Q[s, s + l], a[s] * a[s + l]
        med[l] = float(np.median(num / den))
        i = int(np.argmax(num))
        top[l] = (int(s[i] + 1), float(num[i] / num.sum()))
        blk = (s - lo) // 25
        full = num.sum() / den.sum()
        jk = np.array([(num.sum() - num[blk == b_].sum()) / (den.sum() - den[blk == b_].sum()) for b_ in np.unique(blk)])
        out[l] = (full, math.sqrt((len(jk) - 1) / len(jk) * ((jk - jk.mean()) ** 2).sum()))
    return out, med, top


def analyze(a):
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    noise, diffs, alt, truth_rows, lag_rows, jump_rows, acf_rows, prof_rows, summ = [], [], [], [], [], [], [], [], {}
    for side in SIDES:
        for t in (128, 200, 250):
            p = os.path.join(a.in_dir, f"{side}_step{t}.pt")
            if not os.path.exists(p):
                continue
            f = torch.load(p, map_location="cpu", weights_only=False)
            d, tau0, beta, delta, N, C = f["d"], f["tau0"], f["beta"], f["delta"], f["N"], f["cands"]
            names = [n for n in ORDER if n in C]
            key = f"{side}|{t}"
            rec = summ.setdefault(key, {})
            J = lambda nm, pair=(4, 5), lo=0: jx_from(C[nm], t, pair, beta, d, tau0, delta, lo=lo)
            # ---- correlation of the per-step statistics along the run (block length)
            ref = C["F1"]
            aa, QQ = np.asarray(ref["a"], dtype=np.float64), np.asarray(ref["Q"], dtype=np.float64)
            # scoring-stream steps only (the candidates were fitted on the others, which puts a period of 6 into a_u):
            # u = stream-4 steps, the pair statistic is that of (u, u + 1), lags in updates of the stream (6 steps)
            us = np.array([u for u in range(max(t - 200, 8), t) if u % NS == 4]) - 1
            la = np.log(aa[us].clip(1e-300))
            la = la - np.polyval(np.polyfit(us, la, 1), us)
            al = QQ[us, us + 1] / (aa[us] * aa[us + 1])
            al = al - np.polyval(np.polyfit(us, al, 1), us)
            ac1, ac2 = acf(la, 6), acf(al, 6)
            thr = 2.0 / math.sqrt(len(us))
            L1 = next((l for l in range(1, 7) if abs(ac1[l - 1]) < thr), 6)
            L2 = next((l for l in range(1, 7) if abs(ac2[l - 1]) < thr), 6)
            blk_min = 6 * max(L1 - 1, L2 - 1, 1)                       # steps over which the statistic stays correlated
            head = max(next((b_ for b_ in BLOCKS if b_ >= blk_min), BLOCKS[-1]), 12)
            acf_rows.append(f"{side:14s} {t:4d} | log a_u: " + " ".join(f"{ac1[l - 1]:+.2f}" for l in (1, 2, 3, 4)) + f" (first |acf| < {thr:.2f} at lag {L1})"
                            f" | Q_(u,u+1)/(a_u a_(u+1)): " + " ".join(f"{ac2[l - 1]:+.2f}" for l in (1, 2, 3, 4)) + f" (lag {L2}) | block used {head} steps")
            # ---- (1a) block bootstrap, same resamples for every candidate
            bs = {}
            for b_ in BLOCKS:
                M = boot_mults(t, N, b_, a.boot, rng)
                bs[b_] = {nm: jx_boot(C[nm], t, (4, 5), beta, d, tau0, delta, M) for nm in names}
            Mw = boot_mults(t, N, 12, a.boot, rng)
            bw = {nm: jx_boot(C[nm], t, (4, 5), beta, d, tau0, delta, Mw, lo=100) for nm in names}
            for nm in names:
                j = J(nm)
                se = {b_: bs[b_][nm].std(ddof=1) for b_ in BLOCKS}
                pairs = [J(nm, pr) for pr in ((3, 4), (3, 5), (4, 5))] if C[nm]["nfit"] == 3 else None
                w4_, w5_ = stream_weights(t, 4, beta, N), stream_weights(t, 5, beta, N)
                Qn = np.asarray(C[nm]["Q"], dtype=np.float64)
                i4 = np.nonzero(w4_[:-1])[0]
                f1 = (w4_[i4] * w5_[i4 + 1] * Qn[i4, i4 + 1]).sum() / (w4_ @ Qn @ w5_)
                rec[nm] = dict(J=j, se={str(k): v for k, v in se.items()}, se_head=se[head], block=head, pairs=pairs,
                               boot_mean=bs[head][nm].mean(), lag1_share=f1)
                noise.append(f"{side:14s} {t:4d} {nm:12s} | {j:.4f} | " + " ".join(f"{se[b_]:.4f}" for b_ in BLOCKS) + f" | {se[head]:.4f} | "
                             + ("(3,4) %.4f (3,5) %.4f (4,5) %.4f  s.d. %.4f" % (*pairs, np.std(pairs, ddof=1)) if pairs else "-"))
            for x, y in DIFFS:
                if x not in C or y not in C:
                    continue
                dv = J(x) - J(y)
                se = {b_: (bs[b_][x] - bs[b_][y]).std(ddof=1) for b_ in BLOCKS}
                sh = max(se[b_] for b_ in BLOCKS if b_ >= head)
                both3 = C[x]["nfit"] == 3 and C[y]["nfit"] == 3
                pr = [J(x, q) - J(y, q) for q in ((3, 4), (3, 5), (4, 5))] if both3 else None
                ratio = abs(dv) / sh if sh > 0 else float("nan")
                rec[f"{x}-{y}"] = dict(diff=dv, se={str(k): v for k, v in se.items()}, se_head=sh, ratio=ratio, pairs=pr)
                diffs.append(f"{side:14s} {t:4d} {x + ' - ' + y:20s} | {dv:+.4f} | " + " ".join(f"{se[b_]:.4f}" for b_ in BLOCKS)
                             + f" | {sh:.4f} | {ratio:6.1f} | {2 * sh:.4f} | "
                             + ("(3,4) %+.4f (3,5) %+.4f (4,5) %+.4f  s.d. %.4f" % (*pr, np.std(pr, ddof=1)) if pr else "-"))
            # ---- the level of top4 as a function of the three quadratic terms (X_top4 = X_perp + X_inU):
            # multiplier s on the complement, s* = (l_p q_U - l_U e) / (l_U q_p - l_p e); d log s* / d log(q_p, q_U, e)
            N_ = len(C["top4"]["a"])
            w4, w5 = stream_weights(t, 4, beta, N_), stream_weights(t, 5, beta, N_)
            lp, qp = jx_terms(C["perp"], w4, w5, d, tau0, delta)
            lu, qu = jx_terms(C["inU"], w4, w5, d, tau0, delta)
            _, qt = jx_terms(C["top4"], w4, w5, d, tau0, delta)
            ee = 0.5 * (qt - qp - qu)
            sstar = lambda qp_, qu_, e_: (lp * qu_ - lu * e_) / (lu * qp_ - lp * e_)
            jlev = lambda s_, qp_=qp, qu_=qu, e_=ee: 1.0 - (s_ * lp + lu) / math.sqrt(d * (s_ * s_ * qp_ + 2 * s_ * e_ + qu_))
            s0 = sstar(qp, qu, ee)
            h_ = 1e-4
            sens = [(math.log(sstar(qp * (1 + h_), qu, ee)) - math.log(s0)) / h_, (math.log(sstar(qp, qu * (1 + h_), ee)) - math.log(s0)) / h_,
                    (math.log(sstar(qp, qu, ee * (1 + h_))) - math.log(s0)) / h_]
            rec["level"] = dict(s_star=s0, dlogs_dlogq=sens, J_at_1=jlev(1.0), J_at_star=jlev(s0),
                                J_curv=(jlev(s0 * 1.1) + jlev(s0 / 1.1) - 2 * jlev(s0)) / math.log(1.1) ** 2, share_e=2 * ee / qt, share_p=qp / qt)
            if not f["truth"]:
                continue
            # ---- (2a) truth-pass targets
            al_win = interp_alpha(t, beta, N, 100)
            al_all = interp_alpha(t, beta, N, 0, clamp=True)
            inst = {128: (100,), 200: (200,), 250: (200, 300)}[t]
            tj = {}
            for nm in names:
                st = C[nm]
                x = dict(Jx=J(nm), Jx_win=J(nm, lo=100), Jx_win_se=np.nanstd(bw[nm], ddof=1))
                for tag, al_ in (("win", al_win), ("clamp", al_all)) + tuple((f"inst{ck}", {ck: 1.0}) for ck in inst):
                    x["Jt_" + tag] = truth_j(st, al_, ("p1", "p2"), d, tau0, delta)
                    x["Jt_" + tag + "_se"] = abs(truth_j(st, al_, ("a1", "a2"), d, tau0, delta) - truth_j(st, al_, ("b1", "b2"), d, tau0, delta)) / 2
                tj[nm] = x
                truth_rows.append(f"{side:14s} {t:4d} {nm:12s} | {x['Jx']:.4f} | {x['Jx_win']:.4f} ±{x['Jx_win_se']:.4f} | {x['Jt_win']:.4f} ±{x['Jt_win_se']:.4f} | "
                                  f"{x['Jx_win'] - x['Jt_win']:+.4f} | {x['Jt_clamp']:.4f} ({x['Jx'] - x['Jt_clamp']:+.4f}) | "
                                  + " ".join(f"T*_{ck} {x[f'Jt_inst{ck}']:.4f} ±{x[f'Jt_inst{ck}_se']:.4f}" for ck in inst))
            rec["truth"] = tj
            rec["alpha_win"], rec["alpha_clamp"] = {str(k): v for k, v in al_win.items()}, {str(k): v for k, v in al_all.items()}
            off = np.array([tj[nm]["Jx_win"] - tj[nm]["Jt_win"] for nm in names])
            offc = np.array([tj[nm]["Jx"] - tj[nm]["Jt_clamp"] for nm in names])
            dl = []
            for x, y in DIFFS:
                if x in tj and y in tj:
                    sdw = np.nanstd(bw[x] - bw[y], ddof=1)
                    dl.append(f"{x}-{y}: stream {tj[x]['Jx'] - tj[y]['Jx']:+.4f}, stream(win) {tj[x]['Jx_win'] - tj[y]['Jx_win']:+.4f}±{sdw:.4f}, "
                              f"truth(win) {tj[x]['Jt_win'] - tj[y]['Jt_win']:+.4f}, truth(clamp) {tj[x]['Jt_clamp'] - tj[y]['Jt_clamp']:+.4f}")
                    rec[f"{x}-{y}"].update(win_stream=tj[x]["Jx_win"] - tj[y]["Jx_win"], win_stream_se=sdw,
                                           win_truth=tj[x]["Jt_win"] - tj[y]["Jt_win"], clamp_truth=tj[x]["Jt_clamp"] - tj[y]["Jt_clamp"])
            rk = lambda v: np.argsort(np.argsort(v))
            sp = lambda u_, v_: float(np.corrcoef(rk(np.array(u_)), rk(np.array(v_)))[0, 1])
            rec["offset"] = dict(win_mean=off.mean(), win_sd=off.std(ddof=1), clamp_mean=offc.mean(), clamp_sd=offc.std(ddof=1),
                                 spearman_win=sp([tj[n]["Jx_win"] for n in names], [tj[n]["Jt_win"] for n in names]),
                                 spearman_clamp=sp([tj[n]["Jx"] for n in names], [tj[n]["Jt_clamp"] for n in names]))
            truth_rows.append(f"{side:14s} {t:4d} offset stream - truth over the {len(names)} candidates: window {off.mean():+.4f} (s.d. across candidates {off.std(ddof=1):.4f}), "
                              f"clamped {offc.mean():+.4f} (s.d. {offc.std(ddof=1):.4f}); rank correlation window {rec['offset']['spearman_win']:.2f}, clamped {rec['offset']['spearman_clamp']:.2f}")
            truth_rows += [f"{side:14s} {t:4d}    {x}" for x in dl]
            # ---- (2b) lag dependence of the cross moment for a fixed X, steps (60, N]
            rec["lag"] = {}
            for nm in ("top4", "F1", "F0"):
                lc, med, top = lag_curve(C[nm], 60, N)
                far = np.mean([lc[l][0] for l in range(20, 51)])
                mfar = np.mean([med[l] for l in range(20, 51)])
                msl, mic = np.polyfit(np.arange(10, 51), [med[l] / mfar for l in range(10, 51)], 1)
                mres = np.array([med[l] / mfar - (mic + msl * l) for l in range(1, 51)])
                mshort, mscat = mres[:3].mean(), mres[9:].std(ddof=2)
                lbig = max(range(1, 51), key=lambda l: lc[l][0])
                ls = np.arange(10, 51)
                sl, ic = np.polyfit(ls, [lc[l][0] / far for l in ls], 1)
                short = np.mean([lc[l][0] / far - (ic + sl * l) for l in (1, 2, 3)])
                short_se = np.sqrt(np.mean([(lc[l][1] / far) ** 2 for l in (1, 2, 3)]))
                rec["lag"][nm] = dict(curve={str(l): (lc[l][0] / far, lc[l][1] / far) for l in range(1, 51)}, slope_per_50=50 * sl,
                                      short_excess=short, short_se=short_se, median_curve={str(l): med[l] / mfar for l in range(1, 51)},
                                      median_slope_per_50=50 * msl, median_short_excess=mshort, median_scatter=mscat,
                                      largest_lag=lbig, largest_pair_first_step=top[lbig][0], largest_pair_share=top[lbig][1])
                lag_rows.append(f"{side:14s} {t:4d} {nm:5s} median | " + " ".join(f"{med[l] / mfar:.3f}" for l in LAGS) + f" | trend over 50 lags {50 * msl:+.3f} | "
                                f"lags 1-3 above the trend {mshort:+.3f} (scatter of single lags 10-50 about the trend {mscat:.3f}; s.e. of a 3-lag mean {mscat / math.sqrt(3):.3f})"
                                f" | largest ratio-of-sums lag {lbig}: {lc[lbig][0] / far:.2f}, its largest pair (steps {top[lbig][0]}, {top[lbig][0] + lbig}) carries {top[lbig][1]:.0%} of that lag's sum")
                lag_rows.append(f"{side:14s} {t:4d} {nm:5s} sums   | " + " ".join(f"{lc[l][0] / far:.3f}" for l in LAGS) + f" | s.e. lag 1: {lc[1][1] / far:.3f}, lag 24: {lc[24][1] / far:.3f}"
                                f" | trend over 50 lags (fit on 10-50) {50 * sl:+.3f} | lags 1-3 above the trend {short:+.3f} (s.e. of one lag {short_se:.3f})")
            # ---- (2b') signed lag against the checkpoint population moment: jump at u = ck
            rec["jump"] = {}
            for ck in CKS:
                if ck + 48 > N:
                    continue
                hs = {}
                for nm in ("top4", "alg4", "F1", "F0", "perp", "inU", "polon3", "d1_nm"):
                    if nm in C:
                        hs[nm] = np.asarray(C[nm]["g"][str(ck)], dtype=np.float64) / np.asarray(C[nm]["a"], dtype=np.float64).clip(1e-300)
                den = np.asarray(C["top4"]["a"], dtype=np.float64).clip(1e-300)
                gx = (np.asarray(C["top4"]["g"][str(ck)]) - np.asarray(C["perp"]["g"][str(ck)]) - np.asarray(C["inU"]["g"][str(ck)])) / 2
                parts = {"q_perp": np.asarray(C["perp"]["g"][str(ck)], dtype=np.float64) / den,
                         "q_U": np.asarray(C["inU"]["g"][str(ck)], dtype=np.float64) / den, "e_cross": np.asarray(gx, dtype=np.float64) / den}
                # same-weights level of each series from the two truth passes: tr(X T1 X T2) / tr(X T)
                tq = lambda nm: C[nm]["t_quad"][f"{ck}|p1|{ck}|p2"]
                tl = lambda nm: 0.5 * (C[nm]["t_lin"][f"{ck}|p1"] + C[nm]["t_lin"][f"{ck}|p2"])
                htt = {nm: tq(nm) / tl(nm) for nm in hs}
                htt.update(q_perp=tq("perp") / tl("top4"), q_U=tq("inU") / tl("top4"), e_cross=0.5 * (tq("top4") - tq("perp") - tq("inU")) / tl("top4"))
                r_ = {}
                VAR = (("all48", 48, None), ("all24", 24, None), ("score48", 48, (4, 5)))
                for nm, h in list(hs.items()) + list(parts.items()):
                    r_[nm] = {}
                    for tag, half, strm in VAR:
                        al0, gm, se = jump_fit(h, ck, half, strm)
                        r_[nm][tag] = (gm / al0, se / abs(al0))
                    r_[nm]["rho"] = jump_fit(h, ck, 48, None)[0] / htt[nm]
                    r_[nm]["rho_score"] = jump_fit(h, ck, 48, (4, 5))[0] / htt[nm]
                    r_[nm]["profile"] = [float(h[ck + l - 1] / htt[nm]) for l in range(-3, 7)]
                for x, y in (("top4", "alg4"), ("alg4", "F1"), ("F1", "F0"), ("polon3", "d1_nm")):
                    if x in hs and y in hs:
                        r_[f"{x}-{y}"] = {}
                        for tag, half, strm in VAR:
                            hx, hy = hs[x] / jump_fit(hs[x], ck, half, strm)[0], hs[y] / jump_fit(hs[y], ck, half, strm)[0]
                            _, gm, se = jump_fit(hx - hy, ck, half, strm)
                            r_[f"{x}-{y}"][tag] = (gm, se)
                # which steps of the window the candidates were fitted on: none (window after t), the fit-stream steps
                # on both sides (window up to t), or one side only (the jump then also measures the fit)
                kind = "unseen" if ck - 48 >= t else ("seen both sides" if ck + 48 <= t else "straddles the fit")
                rec["jump"][str(ck)] = dict(kind=kind, fits=r_)
                jump_rows.append(f"{side:14s} Y of step {t:4d} ck {ck} [{kind}] | " + " | ".join(
                    f"{nm} {r_[nm]['all48'][0]:+.3f}±{r_[nm]['all48'][1]:.3f} ({r_[nm]['all24'][0]:+.3f}±{r_[nm]['all24'][1]:.3f}; {r_[nm]['score48'][0]:+.3f}±{r_[nm]['score48'][1]:.3f})" for nm in r_))
                prof_rows.append(f"{side:14s} Y of step {t:4d} ck {ck} [{kind}] | " + " | ".join(
                    f"{nm}: ρ {r_[nm]['rho']:.2f} (streams 4,5: {r_[nm]['rho_score']:.2f}); u - ck = -3..6: " + " ".join(f"{v:.2f}" for v in r_[nm]["profile"])
                    for nm in ("top4", "F1", "F0", "q_perp", "q_U") if nm in r_))
    hdr = lambda s: "### " + s
    with open(os.path.join(a.out, "noise.txt"), "w") as fo:
        fo.write(hdr("Correlation along the run of the per-step statistics of F1 (linear trend over the last 150 steps removed): over the stream-4 steps of the last 200, autocorrelation at lags of 1 2 3 4 stream updates (6 steps each); 2/sqrt(n) threshold\n"))
        fo.write("\n".join(acf_rows) + "\n\n")
        fo.write(hdr("J× on streams 4, 5 and its standard error by block bootstrap over steps (blocks of 6 / 12 / 24 consecutive steps = 1 / 2 / 4 updates of each stream; "
                     f"{a.boot} resamples, the same for every candidate); for candidates fitted on streams 0-2 only, the three scoring pairs\n"))
        fo.write("side           step candidate    |   J×   | s.e. block 6 12 24    | used  | scoring pairs among streams 3, 4, 5\n")
        fo.write("\n".join(noise) + "\n\n")
        fo.write(hdr("Paired differences (same scoring streams, same resamples)\n"))
        fo.write("side           step difference           |  diff   | s.e. block 6 12 24    | used  | |diff|/s.e. | 2 s.e. | scoring pairs\n")
        fo.write("\n".join(diffs) + "\n")
    with open(os.path.join(a.out, "coupling.txt"), "w") as fo:
        fo.write(hdr("(2a) stream cross score against truth-pass targets. window = steps (100, t] only; truth(win) = cross form over passes p1, p2 of Σ α_ck T*_ck, "
                     "T* linear in the step between checkpoints; clamp = full window with every step before 101 given T*_100 (crude); ± of truth = half the difference of the two half-block pairs\n"))
        fo.write("side           step candidate    | J× full | J× window ± boot | truth(win) ± | stream - truth (win) | truth(clamp) (J× full - it) | instantaneous T*\n")
        fo.write("\n".join(truth_rows) + "\n\n")
        fo.write(hdr("(2b) κ(l) = Σ_s Q_(s,s+l) / Σ_s a_s a_(s+l) over steps (60, N], divided by its mean over lags 20-50; lags " + " ".join(str(l) for l in LAGS) + "\n"))
        fo.write("\n".join(lag_rows) + "\n\n")
        fo.write(hdr("(2b') jump at the checkpoint of h_u = tr(X Ĉ_u X T*_ck) / tr(X Ĉ_u): OLS on [1, u - ck, 1(u <= ck)] over ck ± 48 without the 3 steps after the checkpoint, all streams (in brackets: ck ± 24; ck ± 48 on the scoring streams 4, 5 only), "
                     "jump / level ± Newey-West s.e.; [unseen] = the window lies after the candidate's step, [seen both sides] = before it, [straddles the fit] = the jump also measures the fit; q_perp, q_U, e_cross = the three quadratic terms of top4 over tr(X_top4 Ĉ_u); x-y = jump of the difference of level-normalized series\n"))
        fo.write("\n".join(jump_rows) + "\n\n")
        fo.write(hdr("(2b'') h_u relative to its same-weights value tr(X T1 X T2) / tr(X T) from the two truth passes: ρ = level of the fit above (all steps but the "
                     f"{FRESH} after the checkpoint) over that value; then single steps u - ck = -3..6 (step ck + 1 is drawn at the checkpoint's weights)\n"))
        fo.write("\n".join(prof_rows) + "\n")
    # ---- verdict table
    V = [hdr("Per side and step: paired differences on the full stream yardstick, their resolution (2 s.e.), and what the truth passes say about each\n"
             "  dd = [stream(window) difference] - [truth(window) difference] ± bootstrap s.e. of the stream part (window = steps (100, t]; t = 128 has 4-5 steps per stream);\n"
             "  offset = mean over candidates of stream(window) - truth(window), ± its s.d. across candidates"), ""]
    for key, rec in summ.items():
        side, t = key.split("|")
        if "truth" not in rec:
            continue
        o = rec["offset"]
        V.append(f"{side:14s} {t:>4s} | offset {o['win_mean']:+.4f} ± {o['win_sd']:.4f} | " + " | ".join(
            f"{x}-{y} {rec[f'{x}-{y}']['diff']:+.4f} (2 s.e. {2 * rec[f'{x}-{y}']['se_head']:.4f}) dd {rec[f'{x}-{y}']['win_stream'] - rec[f'{x}-{y}']['win_truth']:+.4f}±{rec[f'{x}-{y}']['win_stream_se']:.4f}"
            for x, y in DIFFS if f"{x}-{y}" in rec and "win_truth" in rec[f"{x}-{y}"]))
    V += ["", hdr("Coupling, per (side, candidate step, checkpoint) whose window does not straddle the candidate's fit. Symbols: γ = jump of the cross moment at the checkpoint "
                  "(steps that fed its weights vs later steps, the 3 steps right after it excluded); ρ = cross-step level / same-weights level; f1 = share of the scoring quadratic carried by the lag-1 pairs (u, u+1).\n"
                  "  persistent: ΔJ = (1 - J) γ / 2;   lag-1 bound: ΔJ >= -(1 - J) f1 (1/ρ - 1) / 2 (if the population moments of adjacent steps were as aligned as a moment with itself, "
                  "the stream form would miss that much);\n  differences: the same two terms differenced; level: Δ log s* = Σ_x (d log s* / d log q_x) bias_x over the three quadratic terms of top4, and the J it costs"), ""]
    for key, rec in summ.items():
        side, t = key.split("|")
        for ck, jr in rec.get("jump", {}).items():
            if jr["kind"] == "straddles the fit":
                continue
            fz = jr["fits"]
            tag = "all48"
            g, ge = fz["F1"][tag]
            if ge > 0.1:
                continue
            Jc = {nm: rec[nm]["J"] for nm in ("top4", "alg4", "F1", "F0", "polon3", "d1_nm") if nm in rec}
            fast = {nm: -(1 - Jc[nm]) * rec[nm]["lag1_share"] * (1 / min(fz[nm]["rho"], 1.0) - 1) / 2 for nm in Jc if nm in fz}
            lv = rec["level"]
            f1 = rec["top4"]["lag1_share"]
            gx = [fz[x][tag] for x in ("q_perp", "q_U", "e_cross")]
            dls = sum(c_ * g_[0] for c_, g_ in zip(lv["dlogs_dlogq"], gx))
            dls_se = math.sqrt(sum((c_ * g_[1]) ** 2 for c_, g_ in zip(lv["dlogs_dlogq"], gx)))
            rx = [fz[x]["rho"] for x in ("q_perp", "q_U", "e_cross")]
            dlf = sum(c_ * (-f1 * (1 / r_ - 1)) for c_, r_ in zip(lv["dlogs_dlogq"], rx) if 0 < r_ <= 1)
            rec.setdefault("verdict", {})[ck] = dict(gamma_F1=(g, ge), dJ_persistent=(1 - Jc["F1"]) * g / 2, dJ_fast_bound=fast, dlog_level=(dls, dls_se, dlf))
            V.append(f"{side:14s} Y of {t:>4s} ck {ck} [{jr['kind']}] | F1: γ {g:+.3f}±{ge:.3f}, ρ {fz['F1']['rho']:.2f}, f1 {rec['F1']['lag1_share']:.3f} -> persistent ΔJ {(1 - Jc['F1']) * g / 2:+.4f}±{(1 - Jc['F1']) * ge / 2:.4f}, "
                     f"lag-1 bound {fast['F1']:+.4f} | " + " | ".join(
                         f"{k}: Δγ {fz[k][tag][0]:+.3f}±{fz[k][tag][1]:.3f} -> {(1 - Jc['F1']) * fz[k][tag][0] / 2:+.4f}±{(1 - Jc['F1']) * fz[k][tag][1] / 2:.4f}, lag-1 {fast[k.split('-')[0]] - fast[k.split('-')[1]]:+.4f}"
                         for k in ("top4-alg4", "alg4-F1", "F1-F0", "polon3-d1_nm") if k in fz and k.split('-')[0] in fast and k.split('-')[1] in fast)
                     + f" | level: Δ log s* persistent {dls:+.3f}±{dls_se:.3f}, lag-1 bound {dlf:+.3f}; J cost at the sum {0.5 * lv['J_curv'] * (abs(dls) + dls_se + abs(dlf)) ** 2:.5f}")
    # ---- digest: one block per side
    G = [hdr("Digest per side. Noise: paired difference at steps 128 / 200 / 250 with (2 s.e.). Coupling rows use F1; checkpoints whose window straddles the fit or whose γ has s.e. > 0.1 are left out.")]
    KEY = (("polon3", "d1_nm"), ("top4", "alg4"), ("d1_nm", "F1"), ("alg4", "F1"), ("F1", "F0"))
    for side in SIDES:
        cells = [(t, summ.get(f"{side}|{t}")) for t in (128, 200, 250)]
        cells = [(t, r) for t, r in cells if r]
        if not cells:
            continue
        G.append(f"\n## {side}")
        G.append("  single J× s.e. (F1): " + " / ".join(f"{r['F1']['se_head']:.4f}" for _, r in cells))
        worst = 0.0
        for x, y in KEY:
            k = f"{x}-{y}"
            if all(k in r for _, r in cells):
                G.append(f"  {k:16s} " + " / ".join(f"{r[k]['diff']:+.4f} ({2 * r[k]['se_head']:.4f})" for _, r in cells)
                         + "   |diff|/s.e. " + " / ".join(f"{r[k]['ratio']:.1f}" for _, r in cells))
                if (x, y) in (("polon3", "d1_nm"), ("d1_nm", "F1"), ("F1", "F0")):
                    worst = max(worst, max(2 * r[k]["se_head"] for _, r in cells))
        G.append(f"  smallest resolvable difference (largest 2 s.e. over polon3-d1_nm, d1_nm-F1, F1-F0 and the three steps): {worst:.4f};"
                 f" same-fit pairs (top4-alg4, alg4-F1): {max(max(2 * r[k]['se_head'] for _, r in cells) for k in ('top4-alg4', 'alg4-F1')):.4f}")
        for t, r in cells:
            if "offset" in r:
                o = r["offset"]
                G.append(f"  step {t}: stream(window) - truth(window) {o['win_mean']:+.4f} ± {o['win_sd']:.4f} across candidates, rank corr {o['spearman_win']:.2f}; "
                         + "; ".join(f"{x}-{y}: stream {r[f'{x}-{y}']['win_stream']:+.4f}±{r[f'{x}-{y}']['win_stream_se']:.4f} truth {r[f'{x}-{y}']['win_truth']:+.4f}"
                                     for x, y in KEY if f"{x}-{y}" in r and "win_truth" in r[f"{x}-{y}"]))
            if "lag" in r:
                l_ = r["lag"]["F1"]
                G.append(f"  step {t}: stream x stream lag curve (F1, median form): lags 1-3 above the 10-50 trend {l_['median_short_excess']:+.3f} ± {l_['median_scatter'] / math.sqrt(3):.3f}; trend over 50 lags {l_['median_slope_per_50']:+.3f}")
            for ck, v in r.get("verdict", {}).items():
                fz = r["jump"][ck]["fits"]
                G.append(f"  Y of {t} ck {ck} [{r['jump'][ck]['kind']}]: ρ {fz['F1']['rho']:.2f}; steps ck-1, ck, ck+1, ck+2, ck+3, ck+4: " + " ".join(f"{x:.2f}" for x in fz["F1"]["profile"][2:8])
                         + f"; γ {v['gamma_F1'][0]:+.3f}±{v['gamma_F1'][1]:.3f} -> ΔJ {v['dJ_persistent']:+.4f}; lag-1 term ΔJ {v['dJ_fast_bound']['F1']:+.4f} (f1 {r['F1']['lag1_share']:.3f}); differences, lag-1 term: "
                         + ", ".join(f"{x}-{y} {v['dJ_fast_bound'][x] - v['dJ_fast_bound'][y]:+.4f}" for x, y in KEY if x in v["dJ_fast_bound"] and y in v["dJ_fast_bound"])
                         + "; Δγ: " + ", ".join(f"{k} {fz[k]['all48'][0]:+.3f}±{fz[k]['all48'][1]:.3f}" for k in ("top4-alg4", "alg4-F1", "F1-F0", "polon3-d1_nm") if k in fz)
                         + f"; level Δ log s* {v['dlog_level'][0]:+.3f}±{v['dlog_level'][1]:.3f} (persistent) {v['dlog_level'][2]:+.3f} (lag-1)")
    open(os.path.join(a.out, "digest.txt"), "w").write("\n".join(G) + "\n")
    open(os.path.join(a.out, "verdict.txt"), "w").write("\n".join(V) + "\n")
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(f"JX_NOISE_ANALYZE_OK {len(summ)} cells -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats")
    s.add_argument("--side", required=True)
    s.add_argument("--steps", default="128,200,250")
    s.add_argument("--nmax", type=int, default=360)
    s.add_argument("--delta", type=float, default=1e-8)
    s.add_argument("--dirs_dir", default=os.path.join(OUT, "dirs"))
    s.add_argument("--out_dir", default=OUT)
    s.add_argument("--no_truth", action="store_true")
    s.add_argument("--redo", action="store_true")
    s.add_argument("--device", default="cuda")
    z = sub.add_parser("analyze")
    z.add_argument("--in_dir", default=OUT)
    z.add_argument("--out", default="results/jx_noise")
    z.add_argument("--boot", type=int, default=2000)
    z.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "stats":
        run_stats(a)
    else:
        analyze(a)


if __name__ == "__main__":
    main()

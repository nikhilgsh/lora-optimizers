"""Early-training d-side metrics scored against the POPULATION metric T*(θ_t), not the run's own sample EMA.

PREDICTION (written before any population number was computed; prior of the brief): J× of the dense sample EMA against
the population is far from 0 on the width-8192 sides (>= .3); the dense EMA is closer to the population than polon on
A sides but not clearly on B sides; the naive J (noise-biased) overstates every distance and the bias is largest for
candidates that are themselves smooth (diagonal, low rank), so the ranking polon-vs-dense may move.

SETTING. One trajectory (tuned B16 polon run with --lowrank_refresh_warmup, scripts/diag/pop_truth_early_run.sh):
captured d-side rows of every step 1..400 (rows_<side>.pt; Z_t = rows_t / √r) and checkpoints at t = 100, 200, 300, 400.
At each checkpoint the population metric T*(θ_t) = E_batch[ZᵀZ] is estimated by the step-8000 truth generator, unchanged
(scripts/diag/head_block_score.py gpu -> dside_kl_fit.gpu_pass; U-statistic `ustat_T` over microbatch gradients), in
BLOCKS of 192 B16 draws on disjoint contiguous slices of the train split: pass 1 = blocks 1a + 1b, pass 2 = 2a + 2b
(merged by dside_kl_fit.merge; files acc<step>_<block>.pt), plus a 48-draw block s48 for the small-n noise points.

COORDINATES. Everything is scored in the coordinates whitened by polon's LIVE damped diagonal at t,
D_t = q_t / max q_t + δ (q the Q / P EMA saved with the rows, δ = 1e-4): a candidate is Q̂ = D_t^1/2 R D_t^1/2 and
J(Q̂; T) = 1 - tr(R^-1 C) / sqrt(d tr(R^-1 C R^-1 C)), C = D_t^-1/2 T D_t^-1/2  (metric_oracle.surrogate_jt).
Sample target (what earlier scripts used): C_s = `dmm_replay.dense_c`(Td_t) (the dense arm's C: unit diagonal).
Population target: T̃_i = T_i / τ* + δ* I with τ* = max diag of (T_1 + T_2) / 2 (the dense mode's convention, T/τ + δ I,
applied to the population with its own τ; δ* = --pop_delta, default δ) and C_i = D_t^-1/2 T̃_i D_t^-1/2 for every truth
block / pass i (one τ* for all of them, so they are unbiased estimates of ONE matrix).

SCORES of a candidate R that is independent of the truth (everything fitted from the training rows):
  Jx    = 1 - tr(R^-1 C̄) / sqrt(d tr(R^-1 C_1 R^-1 C_2)),  C̄ = (C_1 + C_2) / 2    (cross form: no 1/n noise term)
  Jbar  = J(R; C̄), J1 = J(R; C_1)                                               (naive; biased up by truth noise)
  Js    = J(R; C_s)                                                              (against the sample EMA, β = 0.99)
  se    = |Jx[1a, 2a] - Jx[1b, 2b]| / 2: Jx from the two disjoint half-data pairs, half their difference.
Candidates built FROM the truth (oracles, truth samples) are built on one pass / block and scored on the other pass's
two blocks, Jx = 1 - tr(R^-1 (C_a + C_b) / 2) / sqrt(d tr(R^-1 C_a R^-1 C_b)), averaged over both directions.

CANDIDATES (R; "level" w means R^-1 = w P⊥ + U N Uᵀ, i.e. the complement of span U sits at 1 / w):
  diag                         R = I (polon's damped diagonal alone)
  polon_fresh / polon_dep      replayed sketch (dmm_replay.Sim, rule=none): refit at t / the fit of the last refresh
                               before t (U, K frozen, live D_t), R = I + U(K - 1)Uᵀ; _poplvl: best population level;
                               _shr<s>: K -> 1 + s(K - 1); _k<k'>: the k' best-scoring pairs kept (others -> 1)
  polon_ckpt                   the checkpoint's own (U, K) (truth file "used"; = the run's state after step t)
  ex<β>                        exact top-256 of C_s built at decay β (0.98, 0.99, 0.995, 0.998): _l1 (K = λ, level 1),
                               _ls (level z = S2/S1 of its own sample leftover), _lp (best population level);
                               β = 0.99 also _k<k'> truncations and _shr<s> (λ -> z + s(λ - z) at level z)
  dense<β>                     R = dense_c(Td_β) (the dense arm when fresh); dense_dep: C frozen at the last refresh
                               before t; dense_own: Td/τ + δ I with its own diagonal instead of D_t
  orc_k<k>, orc_diag           exact top-k of C_i (level from the builder's leftover: _ls; best level on the scoring
                               blocks: _lp), and diag(C_i)
  smp<n>                       the truth of n B16 draws at θ_t as a dense metric (own diagonal): a zero-lag sample of
                               the population (n = 384 pass, 192 block, 96 half block, 48 / 24 from s48); smp384's
                               naive J against the other pass is the truth-vs-truth floor (floor_naive).
Second statistic (step): with the checkpoint momentum M (r x d rows), S(R) = (M̃ R^-1 M̃ᵀ)^-1/2 M̃ R^-1, M̃ = M D_t^-1/2,
1 - cos_C(S(R), S(C_a)) with the T* step built from one pass and the inner products <X, Y> = tr(X C Yᵀ) from the other.

    python scripts/diag/pop_truth_early.py --side 3.up_proj.B --steps 200 --out results/pop_truth_early/3.up_proj.B.json
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_leftover import eig_desc  # noqa: E402
from dmm_replay import Sim, dense_c, due, parse  # noqa: E402
from dside_kl_fit import merge, ustat_T  # noqa: E402
from head_block_score import truth  # noqa: E402
from metric_vs_truth import applied_form  # noqa: E402

from lora_playground.warm_sketch import kl_score, probe_columns, refresh  # noqa: E402

ROWS = "/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16_400"
TRUTH = "/mnt/ceph/users/nghosh/dside_kl_fit/early_truth_b16"
CKPTS = "/mnt/ceph/users/nghosh/lora_ckpt/dmm0_llama32_openmath_r256_b16/truth_polon"
BETAS = (0.98, 0.99, 0.995, 0.998)
PAIRS = (("p1", "p2"), ("p1", "p1"), ("p2", "p2"), ("a1", "a2"), ("b1", "b2"), ("a1", "b1"), ("a2", "b2"), ("s", "s"))
SHR = (0.25, 0.5, 0.75, 1.5, 2.0)
DT = torch.float64


def tr2(X, Y):
    return (X * Y.T).sum().item()


class Targets:
    """Named whitened target matrices C (fp64) and tr(C_i C_j) for PAIRS."""

    def __init__(self, C):
        self.C = C
        self.d = next(iter(C.values())).shape[0]
        self.pairs = [p for p in PAIRS if p[0] in C and p[1] in C]
        self.tr = {n: X.diagonal().sum().item() for n, X in C.items()}
        self.cc = {p: tr2(C[p[0]], C[p[1]]) for p in self.pairs}


def lq_dense(tg, apply_inv):
    """l[i] = tr(R^-1 C_i), q[i, j] = tr(R^-1 C_i R^-1 C_j); apply_inv(C) = R^-1 C."""
    X = {n: apply_inv(C) for n, C in tg.C.items()}
    l = {n: x.diagonal().sum().item() for n, x in X.items()}
    q = {p: tr2(X[p[0]], X[p[1]]) for p in tg.pairs}
    return l, q


class Basis:
    """Statistics of an orthonormal basis U (d x k) against the targets, so that every metric R^-1 = w P⊥ + U diag(n) Uᵀ
    is scored in k x k algebra: G_i = UᵀC_iU, a_i = tr(P⊥C_i), E_ij = UᵀC_iP⊥C_jU, b_ij = tr(P⊥C_iP⊥C_j)."""

    def __init__(self, U, tg):
        U = U.to(DT)
        self.tg, self.k = tg, U.shape[1]
        CU = {n: C @ U for n, C in tg.C.items()}
        self.G = {n: U.T @ x for n, x in CU.items()}
        self.a = {n: tg.tr[n] - self.G[n].diagonal().sum().item() for n in CU}
        self.Ed, self.b, self.GG = {}, {}, {}
        for i, j in tg.pairs:
            cc = CU[i].T @ CU[j]
            gg = self.G[i] @ self.G[j]
            self.Ed[(i, j)] = (cc - gg).diagonal().clone()       # diag E_ij (diag E_ji is the same vector)
            self.b[(i, j)] = tg.cc[(i, j)] - 2.0 * cc.diagonal().sum().item() + gg.diagonal().sum().item()
            self.GG[(i, j)] = self.G[i] * self.G[j].T
        self.Gd = {n: g.diagonal().clone() for n, g in self.G.items()}

    def parts(self, n):
        """Per target c_i = tr(N G_i); per pair e = tr(N E_ij), g = tr(N G_i N G_j), for N = diag(n)."""
        n = n.to(DT)
        c = {i: (n @ self.Gd[i]).item() for i in self.Gd}
        e = {p: (n @ self.Ed[p]).item() for p in self.Ed}
        g = {p: (n @ (self.GG[p] @ n)).item() for p in self.GG}
        return c, e, g

    def lq(self, w, n):
        c, e, g = self.parts(n)
        l = {i: w * self.a[i] + c[i] for i in c}
        q = {p: w * w * self.b[p] + 2.0 * w * e[p] + g[p] for p in e}
        return l, q

    def best_w(self, n, lin, cross):
        """argmax_w (w a + c) / sqrt(w² b + 2 w e + g) with the linear term on targets `lin` and the quadratic on the
        pair `cross`: w = (a g - c e) / (c b - a e)."""
        c, e, g = self.parts(n)
        a_ = sum(self.a[i] for i in lin) / len(lin)
        c_ = sum(c[i] for i in lin) / len(lin)
        num, den = a_ * g[cross] - c_ * e[cross], c_ * self.b[cross] - a_ * e[cross]
        return num / den if (den > 0 and num > 0) else float("nan")


def jform(lin, quad, d):
    return 1.0 - lin / math.sqrt(d * quad) if quad > 0 else float("nan")


def scores(l, q, d):
    """The standard score set of a truth-independent candidate."""
    out = {}
    if ("p1", "p2") in q:
        lb = 0.5 * (l["p1"] + l["p2"])
        out["Jx"] = jform(lb, q[("p1", "p2")], d)
        out["Jbar"] = jform(lb, 0.25 * (q[("p1", "p1")] + 2.0 * q[("p1", "p2")] + q[("p2", "p2")]), d)
        out["J1"] = jform(l["p1"], q[("p1", "p1")], d)
    if ("a1", "a2") in q and ("b1", "b2") in q:
        xa = jform(0.5 * (l["a1"] + l["a2"]), q[("a1", "a2")], d)
        xb = jform(0.5 * (l["b1"] + l["b2"]), q[("b1", "b2")], d)
        out["se"] = abs(xa - xb) / 2.0
    if ("s", "s") in q:
        out["Js"] = jform(l["s"], q[("s", "s")], d)
    return out


def score_on(l, q, d, blocks):
    """Cross score of a truth-built candidate on the OTHER pass's two blocks."""
    return jform(0.5 * (l[blocks[0]] + l[blocks[1]]), q[blocks], d)


def chol_inv(R):
    """apply_inv for a dense PD R (fp64 Cholesky; eigenvalue clamp at 1e-10 λ_max if it is not PD)."""
    R = R.to(DT)
    L, info = torch.linalg.cholesky_ex(R)
    if int(info) == 0:
        return (lambda C: torch.cholesky_solve(C, L)), False
    lam, V = torch.linalg.eigh(R)
    li = lam.clamp_min(lam[-1] * 1e-10).reciprocal()
    return (lambda C: (V * li) @ (V.T @ C)), True


def truth_part(pay, i, s, dev, part="full", half=None):
    """The truth of one side from a pass / block payload (half: 0 / 1 = its even / odd micro-batches only).
    part "full": head_block_score.truth's T = `ustat_T` (E[GᵀG] / r of the B16 step rows G);
    "msq": the mean part M = μᵀμ / r = accum² E[g_iᵀg_j]_(i≠j) / r (μ the expected step rows; rank <= r);
    "var": T - M, the covariance part (= accum (E[g_iᵀg_i] - E[g_iᵀg_j]) / r)."""
    meta = pay["meta"]
    M, accum, r = meta["M"], meta["accum"], meta["lora_r"]
    g = lambda k: pay["acc"][f"{i}|{k}"].to(dev).double()
    if half is None:
        H, S, m = g(f"H{s}0") + g(f"H{s}1"), g(f"S{s}0") + g(f"S{s}1"), M
    else:
        H, S, m = g(f"H{s}{half}"), g(f"S{s}{half}"), ((M + 1) // 2 if half == 0 else M // 2)
    if s == "B":
        S = S.T
    T = ustat_T(H, S, m, accum, r)
    if part == "full":
        return T
    cross = (S.T @ S - H) / (m * (m - 1))
    Mq = accum * accum * 0.5 * (cross + cross.T) / r
    return Mq if part == "msq" else T - Mq


def load_truth(tdir, step, layer, mod, side, dev, part="full"):
    """Truth matrices of one side at one checkpoint: passes p1, p2 (merged blocks), blocks a1, b1, a2, b2, extra
    samples, checkpoint state (D, U, K, momentum rows) and meta."""
    pays, T, meta = {}, {}, {}
    for blk in ("1a", "1b", "2a", "2b", "s48"):
        f = os.path.join(tdir, f"acc{step}_{blk}.pt")
        if os.path.exists(f):
            pays[blk] = torch.load(f, map_location="cpu", weights_only=False, mmap=True)
    if not all(b in pays for b in ("1a", "2a")):
        raise FileNotFoundError(f"truth blocks 1a / 2a of step {step} missing in {tdir}")
    p0 = pays["1a"]
    i = [int(i_) for i_, nm in p0["meta"]["names"].items() if tuple(nm) == (layer, mod)]
    assert len(i) == 1, (layer, mod, i)
    i = i[0]
    assert p0["meta"]["step"] == step or os.environ.get("POP_TRUTH_NOCHECK"), (p0["meta"]["step"], step)
    # this pair's accumulators only (merge sums every key it is given: 28 sides, 6 GB per block, otherwise)
    pays = {b: dict(meta=p["meta"], used=p["used"],
                    acc={k: v for k, v in p["acc"].items() if k.startswith(f"{i}|") and k[-3] in "HS" and k[-2] == side})
            for b, p in pays.items()}
    p0 = pays["1a"]
    for blk, pay in pays.items():
        key = {"1a": "a1", "1b": "b1", "2a": "a2", "2b": "b2", "s48": "s48"}[blk]
        T[key] = truth_part(pay, i, side, dev, part)
        if part == "full" and blk == "1a":       # the canonical reader gives the same matrix
            assert torch.equal(T[key], truth(pay, i, side, dev)[0])
    tau_full = []
    for p, (x, y) in (("p1", ("1a", "1b")), ("p2", ("2a", "2b"))):
        mp = merge([pays[x], pays[y]]) if y in pays else pays[x]
        T[p] = truth_part(mp, i, side, dev, part)
        tau_full.append(truth_part(mp, i, side, dev, "full").diagonal() if part != "full" else T[p].diagonal())
    T["h96"] = truth_part(pays["1a"], i, side, dev, part, half=0)
    if "s48" in pays:
        T["h24"] = truth_part(pays["s48"], i, side, dev, part, half=0)
    D, U, K = (None if x is None else x.to(dev) for x in p0["used"][f"{i}|{side}"])
    m = p0["meta"]
    meta = dict(pair=i, blocks=sorted(pays), N_block={b: p["meta"]["N"] for b, p in pays.items()},
                M_block={b: p["meta"]["M"] for b, p in pays.items()},
                data_start={b: p["meta"]["data_start"] for b, p in pays.items()},
                clip_draws={b: int(p["meta"]["clip_draws"]) for b, p in pays.items()},
                gnorm_median=float(torch.tensor(m["gnorms"]).median()), accum=m["accum"], lora_r=m["lora_r"],
                hook_relerr=m["hook_relerr"], part=part,
                tau_full=(0.5 * (tau_full[0] + tau_full[1])).amax().item())
    return T, (D, U, K), meta


def whiten(T, tau, delta, isq):
    """D_t^-1/2 (T / τ + δ I) D_t^-1/2."""
    C = (T / tau) * isq.unsqueeze(1) * isq.unsqueeze(0)
    C.diagonal().add_(delta * isq.square())
    return 0.5 * (C + C.T)


def sample_level(lam, k):
    lb = lam[k:].double().clamp_min(0)
    return (lb.square().sum() / lb.sum()).item()


def step_stat(Mw, apply_inv_list, tg, ref_builders):
    """Second statistic. Mw = M D_t^-1/2 (r x d, fp64). apply_inv_list: name -> function Y -> R^-1 Y for d x r right-hand
    sides. ref_builders: [(function, (block_a, block_b))]: the T* step from one pass, inner products on the other pass's
    mean C. Returns name -> mean over the two directions of 1 - cos_C(S(R), S(T*))."""
    def stepdir(inv):
        Y = inv(Mw.T).T                                  # M̃ R^-1 (r x d)
        G = Y @ Mw.T
        ev, Q = torch.linalg.eigh(0.5 * (G + G.T))
        return (Q * ev.clamp_min(ev[-1] * 1e-12).rsqrt()) @ Q.T @ Y
    S = {n: stepdir(f) for n, f in apply_inv_list.items()}
    out = {n: [] for n in S}
    for f, (ba, bb) in ref_builders:
        Sr = stepdir(f)
        Cm = 0.5 * (tg.C[ba] + tg.C[bb])
        SrC = Sr @ Cm
        nr = (SrC * Sr).sum()
        for n, s in S.items():
            out[n].append((1.0 - (SrC * s).sum() / ((s @ Cm) * s).sum().sqrt() / nr.sqrt()).item())
    return {n: sum(v) / len(v) for n, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True, help="<layer>.<module>.<A|B>")
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--truth", default=TRUTH)
    ap.add_argument("--ckpts", default=CKPTS)
    ap.add_argument("--steps", default="100,200,300,400")
    ap.add_argument("--pop_delta", type=float, default=None, help="δ* of the population target (default: the run's δ)")
    ap.add_argument("--part", default="full", choices=["full", "msq", "var"],
                    help="population target: T* (full), its mean part M = μᵀμ / r, or the covariance part T* - M "
                         "(same τ*, δ* as the full target)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_step", action="store_true", help="skip the step-direction statistic")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    layer, mod, side = a.side.split(".")
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, stride, every, warm = f["curvature_beta"], f["sketch_stride"], f["refresh_every"], f["refresh_warmup"]
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    pdelta = delta if a.pop_delta is None else a.pop_delta
    p, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    assert cb == 0.99 and warm, (cb, warm)
    steps = sorted(int(x) for x in a.steps.split(","))
    assert steps[-1] <= n, (steps, n)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    sim = Sim(parse("rule=none"), d, k, p, torch.Generator(device=dev).manual_seed(a.seed + 1), dev, U0,
              probe_columns(d, p, gen, "rademacher", torch.float32, dev))
    Td = {b: torch.zeros(d, d, device=dev) for b in BETAS}
    W0 = torch.zeros(1, 1, device=dev)
    seen, last = False, None           # last: (step, C frozen at that refresh)
    out = dict(side=a.side, d=d, k=k, r=r, delta=delta, pop_delta=pdelta, beta=cb, stride=stride, every=every,
               steps=[], rows_dir=a.rows, truth_dir=a.truth, part=a.part)

    for t in range(1, steps[-1] + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        raw = raws[t - 1]
        if t % stride == 0:
            for b, M in Td.items():
                M.mul_(b ** stride).addmm_(Z.T, Z, alpha=1.0 - b ** stride)
            sim.observe(Z, cb ** stride)
            seen = True
        is_due = due(t, every, warm) and seen
        want = t in steps
        if want:
            dep = dict(step=last[0], U=sim.U.clone(), K=sim.K.clone(), C=last[1], nref=sim.nref)
            rawc = raw.clamp_min(raw.max() * 1e-12 + 1e-30)
            Uf, Kf = refresh(sim.Ny, sim.Om, sim.Dw, rawc, k, "kl")          # the fit a refresh at t writes
        if is_due:
            sim.refresh(raw, t, W0, 1.0, False)
            last = (t, dense_c(Td[cb], delta))
            if want:
                Uf, Kf = sim.U.clone(), sim.K.clone()
        if not want:
            continue
        ts = time.time()
        # ── targets ───────────────────────────────────────────────────────────────────────────────────────
        Dt = (raw / raw.max() + delta).to(DT)
        isq = Dt.rsqrt()
        T, (Dc, Uc, Kc), meta = load_truth(a.truth, t, int(layer), mod, side, dev, a.part)
        tau = torch.tensor(meta["tau_full"], dtype=DT, device=dev)       # max diag of the FULL population mean
        Cs = {b: dense_c(M, delta) for b, M in Td.items()}
        tgC = {nm: whiten(T[nm], tau, pdelta, isq) for nm in ("p1", "p2", "a1", "b1", "a2", "b2") if nm in T}
        tgC["s"] = Cs[cb].to(DT)
        tg = Targets(tgC)
        full = all(x in tgC for x in ("b1", "b2")) and a.part == "full"
        res = {}
        rec = dict(step=t, meta=meta, full=full, cand=res, dep_fit_step=dep["step"],
                   Dt_vs_ckpt=((Dc.to(DT) - Dt).abs().max() / Dt.max()).item(),
                   tau_pop=tau.item(), tau_ema=Td[cb].diagonal().amax().item(),
                   diag_logcorr=torch.corrcoef(torch.stack([
                       Dt.log(), (0.5 * (T["p1"] + T["p2"])).diagonal().div(tau).add(pdelta).clamp_min(1e-12).log()]))[0, 1].item(),
                   neff_updates={str(b): ((1 - (b ** stride) ** (t // stride)) ** 2 / (1 - b ** stride) ** 2
                                          / ((1 - (b ** stride) ** (2 * (t // stride))) / (1 - b ** (2 * stride))))
                                 for b in BETAS})
        add = lambda nm, l, q: res.__setitem__(nm, scores(l, q, d))
        # truth-vs-truth floor (naive, as the brief asks: the pass-1 dense matrix against pass 2 and the reverse)
        inv_p = {}
        for x in ("p1", "p2"):
            inv_p[x], _ = chol_inv(tgC[x] if pdelta > 0 else tgC[x] + 1e-12 * torch.eye(d, dtype=DT, device=dev))
        X12 = inv_p["p1"](tgC["p2"])
        X21 = inv_p["p2"](tgC["p1"])
        rec["floor_naive"] = 0.5 * (jform(X12.diagonal().sum().item(), tr2(X12, X12), d)
                                    + jform(X21.diagonal().sum().item(), tr2(X21, X21), d))
        del X12, X21
        # ── (a) diagonal ──────────────────────────────────────────────────────────────────────────────────
        add("diag", dict(tg.tr), dict(tg.cc))
        # ── (b) polon: replay fresh / deployed, the checkpoint's own state ────────────────────────────────
        inv_step = {"diag": lambda Y: Y}
        pol = {"polon_fresh": (Uf, Kf), "polon_dep": (dep["U"], dep["K"])}
        if Uc is not None:
            pol["polon_ckpt"] = tuple(x.to(dev) for x in applied_form(Uc.cpu(), Kc.cpu()))
        for nm, (U, K) in pol.items():
            U = torch.linalg.qr(U.to(DT)).Q if nm != "polon_ckpt" else U.to(DT)
            K = K.to(DT)
            if nm != "polon_ckpt":           # qr may flip signs only; K stays attached to its column
                pass
            bs = Basis(U, tg)
            add(nm, *bs.lq(1.0, K.reciprocal()))
            w = bs.best_w(K.reciprocal(), ("p1", "p2"), ("p1", "p2"))
            res[nm + "_poplvl"] = dict(scores(*bs.lq(w, K.reciprocal()), d), w=w)
            for s in SHR:
                add(f"{nm}_shr{s:g}", *bs.lq(1.0, (1.0 + s * (K - 1.0)).clamp_min(1e-8).reciprocal()))
            order = torch.argsort(kl_score(K), descending=True)
            for kk in (32, 64, 128):
                nvec = torch.ones(k, dtype=DT, device=dev)
                nvec[order[:kk]] = K[order[:kk]].reciprocal()
                add(f"{nm}_k{kk}", *bs.lq(1.0, nvec))
            if nm in ("polon_dep", "polon_fresh"):
                Kr = K.reciprocal() - 1.0
                inv_step[nm] = (lambda Y, U=U, Kr=Kr: Y + U @ (Kr.unsqueeze(1) * (U.T @ Y)))
            del bs
        # ── (c), (f) exact top-k of the sample EMA at each decay ──────────────────────────────────────────
        for b in BETAS:
            lam, V = eig_desc(Cs[b])
            U, lk = V[:, :k].to(DT), lam[:k].to(DT)
            del V
            bs = Basis(U, tg)
            z = sample_level(lam, k)
            tagb = f"ex{b:g}"
            add(tagb + "_l1", *bs.lq(1.0, lk.reciprocal()))
            res[tagb + "_ls"] = dict(scores(*bs.lq(1.0 / z, lk.reciprocal()), d), z=z)
            w = bs.best_w(lk.reciprocal(), ("p1", "p2"), ("p1", "p2"))
            res[tagb + "_lp"] = dict(scores(*bs.lq(w, lk.reciprocal()), d), z=1.0 / w)
            if b == cb:
                for kk in (32, 64, 128):
                    zk = sample_level(lam, kk)
                    for lv, wv in (("l1", 1.0), ("ls", 1.0 / zk)):
                        nvec = torch.full((k,), wv, dtype=DT, device=dev)
                        nvec[:kk] = lk[:kk].reciprocal()
                        add(f"{tagb}_k{kk}_{lv}", *bs.lq(wv, nvec))
                    # best population level of the truncation: the dropped directions move with the level, so scan
                    best = (9.0, None)
                    for wv in torch.logspace(math.log10(0.02 / zk), math.log10(50.0 / zk), 61).tolist():
                        nvec = torch.full((k,), wv, dtype=DT, device=dev)
                        nvec[:kk] = lk[:kk].reciprocal()
                        sc = scores(*bs.lq(wv, nvec), d)
                        if sc["Jx"] < best[0]:
                            best = (sc["Jx"], dict(sc, z=1.0 / wv))
                    res[f"{tagb}_k{kk}_lp"] = best[1]
                for s in SHR:
                    add(f"{tagb}_shr{s:g}", *bs.lq(1.0 / z, (z + s * (lk - z)).clamp_min(1e-8).reciprocal()))
            del bs, U
        # ── (d), (f) dense sample EMA: fresh at each decay, frozen at the last refresh, own diagonal ──────
        dense = {f"dense{b:g}": Cs[b] for b in BETAS}
        dense["dense_dep"] = dep["C"]
        dg = Td[cb].diagonal()
        own = ((dg / dg.amax() + delta).to(DT) / Dt).sqrt()
        for nm, C in dense.items():
            inv, clamped = chol_inv(C)
            res[nm] = dict(scores(*lq_dense(tg, inv), d), clamped=clamped)
            if nm in (f"dense{cb:g}", "dense_dep"):
                inv_step[nm] = inv
            if nm == f"dense{cb:g}":
                l, q = lq_dense(tg, lambda X: inv(X / own.unsqueeze(1)) / own.unsqueeze(1))
                add("dense_own", l, q)
        # ── (e) oracles and zero-lag truth samples: built on one pass / block, scored on the other pass ───
        if full:
            orc = {}
            for build, blocks in (("p1", ("a2", "b2")), ("p2", ("a1", "b1"))):
                lam, V = eig_desc(tgC[build].float())
                bs = Basis(V[:, :k].to(DT), tg)
                lk = lam[:k].to(DT)
                del V
                for kk in (64, 128, 256):
                    zk = sample_level(lam, kk)
                    nvec = torch.full((k,), 1.0 / zk, dtype=DT, device=dev)
                    nvec[:kk] = lk[:kk].reciprocal()
                    orc.setdefault(f"orc_k{kk}_ls", []).append(score_on(*bs.lq(1.0 / zk, nvec), d, blocks))
                    orc.setdefault(f"orc_k{kk}_l1", []).append(
                        score_on(*bs.lq(1.0, torch.cat([lk[:kk].reciprocal(), nvec.new_ones(k - kk)])), d, blocks))
                    best = 9.0
                    for wv in torch.logspace(math.log10(0.05 / zk), math.log10(20.0 / zk), 41).tolist():
                        nvec = torch.full((k,), wv, dtype=DT, device=dev)
                        nvec[:kk] = lk[:kk].reciprocal()
                        best = min(best, score_on(*bs.lq(wv, nvec), d, blocks))
                    orc.setdefault(f"orc_k{kk}_lp", []).append(best)
                del bs
                dgc = tgC[build].diagonal()
                l = {i: (tg.C[i].diagonal() / dgc).sum().item() for i in blocks}
                X = {i: tg.C[i] / dgc.unsqueeze(1) for i in blocks}
                orc.setdefault("orc_diag", []).append(jform(0.5 * (l[blocks[0]] + l[blocks[1]]),
                                                            tr2(X[blocks[0]], X[blocks[1]]), d))
                del X
            smp = {"smp384": [("p1", ("a2", "b2")), ("p2", ("a1", "b1"))],
                   "smp192": [("a1", ("a2", "b2")), ("a2", ("a1", "b1"))],
                   "smp96": [("h96", ("a2", "b2"))]}
            if "s48" in T:
                smp["smp48"] = [("s48", ("p1", "p2"))]
                smp["smp24"] = [("h24", ("p1", "p2"))]
            for nm, lst in smp.items():
                for build, blocks in lst:
                    Tn = T[build]
                    R = whiten(Tn, Tn.diagonal().amax(), delta, isq)
                    inv, clamped = chol_inv(R)
                    X = {i: inv(tg.C[i]) for i in blocks}
                    orc.setdefault(nm, []).append(jform(0.5 * sum(x.diagonal().sum().item() for x in X.values()),
                                                        tr2(X[blocks[0]], X[blocks[1]]), d))
                    del X, R
            for nm, v in orc.items():
                res[nm] = dict(Jx=sum(v) / len(v), each=v)
        # ── second statistic: step directions with the checkpoint momentum ───────────────────────────────
        if not a.no_step and full:
            from lora_playground.checkpoint import load_optimizer_payload
            rec["step_stat"] = None
            ck = os.path.join(a.ckpts, f"ckpt_step{t}")
            mom = None
            if os.path.isdir(ck):          # the run's momentum after step t: m_A (r x d_in), m_B (d_out x r) -> rows
                ps = load_optimizer_payload(ck)["pair_state"][meta["pair"]]
                mom = ps["m_A"].float() if side == "A" else ps["m_B"].float().T
                assert mom.shape == (r, d), mom.shape
            if mom is not None:
                Mw = mom.to(dev, DT) * isq
                rec["step_stat"] = step_stat(Mw, inv_step, tg, [(inv_p["p1"], ("a2", "b2")), (inv_p["p2"], ("a1", "b1"))])
                rec["step_stat"]["truth_vs_truth"] = step_stat(Mw, {"x": inv_p["p1"]}, tg, [(inv_p["p2"], ("a1", "b1"))])["x"]
        rec["sec"] = round(time.time() - ts, 1)
        out["steps"].append(rec)
        g = lambda nm, key="Jx": res.get(nm, {}).get(key, float("nan"))
        print(f"## {a.side} d={d} step {t} (dep fit {dep['step']}; truth blocks {meta['blocks']}; floor_naive "
              f"{rec['floor_naive']:.3f}; {rec['sec']}s)")
        for nm in ("diag", "polon_fresh", "polon_dep", "polon_ckpt", "ex0.99_l1", "ex0.99_ls", "ex0.99_lp", "dense0.99",
                   "dense_dep", "dense0.995", "dense0.998", "orc_k256_ls", "orc_k256_lp", "smp384", "smp192", "smp96"):
            if nm in res:
                print(f"  {nm:14s} Jx {g(nm):6.3f}  se {g(nm, 'se'):6.3f}  Jbar {g(nm, 'Jbar'):6.3f}  J1 {g(nm, 'J1'):6.3f}"
                      f"  Js {g(nm, 'Js'):6.3f}", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        del tg, tgC, T, Cs
        torch.cuda.empty_cache()
    out["seconds"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"POP_TRUTH_OK {a.side} steps {steps} {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

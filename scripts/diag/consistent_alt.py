"""An alternating scheme in which EVERY block of the diagonal + rank-k d-side metric follows the unbiased
(different-updates) least-squares objective, replayed on captured rows and scored on untouched streams.

Family, in the coordinates of the scheme's diagonal D m (D = polon's raw diagonal q / τ + 1e-8, m the scheme's
multiplier): Y = w0 I + U diag(w) Uᵀ (U d x k orthonormal; K_i^-1 = w0 + w_i > 0). Objective
L = d - 2 tr(Y C) + tr(Y C Y C), J = 1 - tr(Y C) / sqrt(d tr(Y C Y C)); the scale that L picks is s = f / q
(f = tr(Y C), q = tr(Y C Y C)), and at that scale E = C - s C Y C.

Statistics backends (same interface; `halves()` returns (A, B, all): directions / fits are formed on A, every line
search and family choice is decided on B, the final refit uses all):
  Rows   what an optimizer holds: the whitened row blocks Z_s (r x d) of the fit-stream updates since the previous
         refresh (the state does not depend on them), running-average weights ω_s, and CONSECUTIVE DISJOINT PAIRS
         (s, s') only. A = even pairs, B = odd pairs (no update in common). With P_s = Z_s U, G_ss' = Z_s Z_s'ᵀ,
         M_ss' = Z_s Y Z_s'ᵀ = w0 G_ss' + P_s diag(w) P_s'ᵀ:
             (C U)^     = Σ_s ω_s Z_sᵀ P_s
             (C Y C U)^ = Σ_pairs π [Z_sᵀ (M_ss' P_s') + Z_s'ᵀ (M_s's P_s)] / 2          (π ∝ ω_s ω_s', Σ π = 1)
             frame of U (lora_playground.metric_conditions.solve_weights / solve_atoms): t1, s linear; t2 = Σ π ‖G‖²,
             ζ_i = Σ π (P_sᵀ G P_s')_ii, H = Σ π (P_sᵀP_s) ∘ (P_s'ᵀP_s'); Ĵ(w0, w) = 1 - (w0 t1 + w·s) / sqrt(d (w0² t2 +
             2 w0 w·ζ + wᵀHw)) is the forward estimate for any weights on that basis
             a = diag(Y C)^, b = diag(sym Y C Y C)^ likewise;  h = diag(P⊥ C P⊥)^ (linear)
  Dense  the ceiling: the pooled running averages of streams {0, 1} | {2, 3} at the refresh step (C_a, C_b, the
         statistics of the joint optimum of family_cross_optimum.py): C -> C̄_ab, C Y C -> sym(C_a Y C_b); A = B = all.
Blocks of one sweep:
  dir    U <- polar(U + t G), G = (E U)^ diag(w) on A (the full gradient direction of -L / 4: its out-of-span part is
         P⊥ E U (K^-1 - w0), its in-span skew part the rotation condition), t on a geometric grid around ‖U‖ / ‖G‖ and
         t = 0, chosen by Ĵ on B. Variants: colnorm (columns of G normalized), power (proposal polar((C U)^) -- one
         subspace-iteration step, the sketch's U block -- on the segment polar((1 - t) U + t U_pow), t in [0, 1]).
  wl     level + weights: keep / cone {P⊥, U K^-1 Uᵀ} (2 coefficients) / per-direction weights (k + 1), each solved
         on A, the one with the lowest Ĵ on B (a larger family only if strictly lower) refitted on all.
  diag   D <- D exp(τ v), v = centred log h_j ("logh") or centred log(b_j / a_j) on A ("grad": the exact gradient
         direction), τ on a symmetric grid chosen by Ĵ on B; then wl again.
Schemes start from polon's state (sketch on streams 0-3) at step 128 and sweep at 200, 250, 300; scores are J× on
streams 4, 5 (undamped target), next to polon, polon + the cone level fitted on the ending interval, and the joint
optimum / "top-256 at D*" of results/family_cross_optimum.

--selftest: the gradient formula against autograd, and the pair formulas against the dense products (CPU, tiny).

    python scripts/diag/consistent_alt.py --side 3.up_proj.B --out results/consistent_alt/3.up_proj.B.json
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_replay import Sim, due, parse  # noqa: E402
from family_cross_optimum import NS, ROWS, jx64  # noqa: E402
from lora_playground import metric_conditions as mc  # noqa: E402
from lora_playground.warm_sketch import probe_columns  # noqa: E402

PFIT = 4
TGRID = [2.0 ** j for j in range(-8, 5)]
SEG = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1.0]
TAUS = [x * sgn for x in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0) for sgn in (1, -1)]


def polar(X):
    Us, _, Vh = torch.linalg.svd(X, full_matrices=False)
    return Us @ Vh


def jfr(fr, w0, w):
    """Forward / cross estimate of (J, scale s = f / q) from a frame."""
    w = w.to(fr["H"].dtype)
    f = w0 * fr["t1"] + w @ fr["s"]
    q = w0 * w0 * fr["t2"] + 2.0 * w0 * (w @ fr["zeta"]) + w @ fr["H"] @ w
    d = fr["d"]
    return (1.0 - f / (d * q.clamp_min(1e-300)).sqrt()).item(), (f / q).item()


class Dense:
    def __init__(self, Ca, Cb):
        self.Ca, self.Cb, self.d = Ca, Cb, Ca.shape[0]

    def scaled(self, sv):
        sc = sv.unsqueeze(1) * sv.unsqueeze(0)
        return Dense(self.Ca * sc, self.Cb * sc)

    def halves(self):
        return self, self, self

    def frame(self, U):
        XA, XB = self.Ca @ U, self.Cb @ U
        SA, SB = (U.T @ XA).double(), (U.T @ XB).double()
        return dict(d=self.d, t1=0.5 * (self.Ca.diagonal().sum() + self.Cb.diagonal().sum()).double(),
                    t2=(self.Ca.double() * self.Cb.double()).sum(), s=0.5 * (SA.diagonal() + SB.diagonal()),
                    zeta=(XA.double() * XB.double()).sum(0), H=0.5 * (SA * SB + (SA * SB).T))

    def eu(self, U, w0, w):
        XA, XB = self.Ca @ U, self.Cb @ U
        yx = lambda X: w0 * X + U @ (w.unsqueeze(1) * (U.T @ X))
        return 0.5 * (XA + XB), 0.5 * (self.Ca @ yx(XB) + self.Cb @ yx(XA))

    def ab(self, U, w0, w):
        yc = lambda C: w0 * C + U @ (w.unsqueeze(1) * (U.T @ C))
        YA, YB = yc(self.Ca), yc(self.Cb)
        return 0.5 * (YA.diagonal() + YB.diagonal()), 0.5 * ((YA * YB.T).sum(1) + (YB * YA.T).sum(1))

    def h(self, U):
        Cm = 0.5 * (self.Ca + self.Cb)
        X = Cm @ U
        return Cm.diagonal() - 2.0 * (U * X).sum(1) + ((U @ (U.T @ X)) * U).sum(1)


class Rows:
    def __init__(self, Z, om, pairs):
        self.Z, self.pairs, self.d = Z, pairs, Z.shape[2]
        used = sorted({i for p in pairs for i in p})
        self.used = used
        o = torch.zeros_like(om)
        o[used] = om[used]
        self.om = o / o.sum()
        pw = torch.tensor([float(om[i] * om[j]) for i, j in pairs], dtype=torch.float64, device=Z.device)
        self.pw = pw / pw.sum()
        self.om_raw = om

    def scaled(self, sv):
        return Rows(self.Z * sv, self.om_raw, self.pairs)

    def halves(self):
        return Rows(self.Z, self.om_raw, self.pairs[0::2]), Rows(self.Z, self.om_raw, self.pairs[1::2]), self

    def frame(self, U):
        Z, om = self.Z, self.om
        P = Z @ U
        t1 = sum(om[i].double() * Z[i].double().square().sum() for i in self.used)
        s = sum(om[i].double() * P[i].double().square().sum(0) for i in self.used)
        k = U.shape[1]
        t2 = torch.zeros((), dtype=torch.float64, device=Z.device)
        zeta = torch.zeros(k, dtype=torch.float64, device=Z.device)
        H = torch.zeros(k, k, dtype=torch.float64, device=Z.device)
        for (i, j), pw in zip(self.pairs, self.pw):
            G = (Z[i] @ Z[j].T).double()
            Pi, Pj = P[i].double(), P[j].double()
            t2 += pw * G.square().sum()
            zeta += pw * ((G @ Pj) * Pi).sum(0)
            H += pw * (Pi.T @ Pi) * (Pj.T @ Pj)
        return dict(d=self.d, t1=t1, t2=t2, s=s, zeta=zeta, H=0.5 * (H + H.T))

    def eu(self, U, w0, w):
        Z, om = self.Z, self.om
        P = Z @ U
        CU = sum(float(om[i]) * (Z[i].T @ P[i]) for i in self.used)
        CYCU = torch.zeros_like(CU)
        for (i, j), pw in zip(self.pairs, self.pw):
            M = w0 * (Z[i] @ Z[j].T) + (P[i] * w) @ P[j].T
            CYCU += 0.5 * float(pw) * (Z[i].T @ (M @ P[j]) + Z[j].T @ (M.T @ P[i]))
        return CU, CYCU

    def ab(self, U, w0, w):
        Z, om = self.Z, self.om
        P = Z @ U
        yz = lambda i: w0 * Z[i].T + U @ (w.unsqueeze(1) * P[i].T)               # Y Z_iᵀ (d x r)
        a = sum(float(om[i]) * (yz(i) * Z[i].T).sum(1) for i in self.used)
        b = torch.zeros_like(a)
        for (i, j), pw in zip(self.pairs, self.pw):
            M = w0 * (Z[i] @ Z[j].T) + (P[i] * w) @ P[j].T
            b += 0.5 * float(pw) * (((yz(i) @ M) * Z[j].T).sum(1) + ((yz(j) @ M.T) * Z[i].T).sum(1))
        return a, b

    def h(self, U):
        Z, om = self.Z, self.om
        return sum(float(om[i]) * (Z[i] - (Z[i] @ U) @ U.T).square().sum(0) for i in self.used)


def pd_clamp(w0, w):
    """Keep K_i^-1 = w0 + w_i positive (count of clamped directions returned)."""
    w0 = float(w0)
    lo = 1e-4 * w0
    bad = int((w0 + w < lo).sum())
    return w.clamp_min(lo - w0), bad


def block_wl(st, stats, log):
    A, B, ALL = stats.halves()
    U, w0, w = st["U"], st["w0"], st["w"]
    frA, frB, frL = A.frame(U), B.frame(U), ALL.frame(U)
    same = A is B

    def solve(fr, fam):
        if fam == "keep":
            return w0, w.double()
        if fam == "cone":
            sol = mc.solve_atoms(fr, [(1.0, -torch.ones_like(fr["s"])), (0.0, (w0 + w).double())])
        else:
            sol = mc.solve_weights(fr)
        if not bool(sol[0] > 0):
            return None
        wc, _ = pd_clamp(sol[0], sol[1])
        return float(sol[0]), wc

    cand = {}
    for fam in ("keep", "cone", "weights"):
        sol = solve(frA, fam)
        if sol is not None:
            cand[fam] = jfr(frB, *sol)[0]
    sel = "keep"
    for fam in ("cone", "weights"):
        if fam in cand and cand[fam] < cand[sel]:
            sel = fam
    if same:
        sel = "weights" if "weights" in cand else sel
    sol = solve(frL, sel)
    if sol is not None and sel != "keep":
        st["w0"], st["w"] = sol[0], sol[1].float()
        st["w"], bad = pd_clamp(st["w0"], st["w"])
        log.setdefault("clamped", []).append(bad)
    log.setdefault("wl", []).append(dict(sel=sel, Jhat=cand))


def block_dir(st, stats, variant, log):
    A, B, _ = stats.halves()
    U, w0, w = st["U"], st["w0"], st["w"]
    frA = A.frame(U)
    _, sc = jfr(frA, w0, w)
    CU, CYCU = A.eu(U, w0, w)
    j0 = jfr(B.frame(U), w0, w)[0]
    cands = []
    if variant == "power":
        Up = polar(CU)
        Up = Up @ polar(Up.T @ U)                           # align the proposal's columns with U's (weights stay attached)
        cands = [(t, polar((1.0 - t) * U + t * Up)) for t in SEG]
    elif variant == "scaled":
        # per-direction (Gauss-Newton-like) scaling: for a near-invariant basis E u_i w_i ≈ s w0² (P C P)(P C u_i) and the
        # curvature of L along δu_i ⊥ U is ≈ w_i² λ_i (P C P), so the Newton step is ≈ -sign(w_i) P E u_i / λ_i up to
        # the leftover level: the out-of-span part of a power step, formed from DIFFERENT updates. t on an absolute grid.
        G = CU - sc * CYCU
        G = G - U @ (U.T @ G)
        G = G * (torch.sign(w) / frA["s"].float().clamp_min(1e-30))
        cands = [(float(tg), polar(U + tg * G)) for tg in TGRID]
    else:
        G = (CU - sc * CYCU) * (sc * w)
        if variant == "colnorm":
            G = G / G.norm(dim=0, keepdim=True).clamp_min(1e-30)
        t0 = U.norm() / G.norm().clamp_min(1e-30)
        cands = [(float(tg), polar(U + tg * t0 * G)) for tg in TGRID]
    best = (j0, 0.0, U)
    prof = []
    for tg, Uc in cands:
        j = jfr(B.frame(Uc), w0, w)[0]
        prof.append((tg, j))
        if j < best[0]:
            best = (j, tg, Uc)
    move = 1.0 - ((U.T @ best[2]).square().sum() / U.shape[1]).item()
    st["U"] = best[2]
    log.setdefault("dir", []).append(dict(J0=j0, J=best[0], t=best[1], move=move, profile=prof))


def block_diag(st, stats, direction, log):
    A, B, _ = stats.halves()
    U, w0, w = st["U"], st["w0"], st["w"]
    if direction == "logh":
        hv = A.h(U)
        v = hv.clamp_min(1e-12 * hv.mean()).log()
    else:
        av, bv = A.ab(U, w0, w)
        _, sc = jfr(A.frame(U), w0, w)
        ok = (av > 0) & (bv > 0)
        v = torch.where(ok, (sc * bv.clamp_min(1e-30) / av.clamp_min(1e-30)).log(), torch.zeros_like(av))
    v = v - v.mean()
    j0 = jfr(B.frame(U), w0, w)[0]
    best, prof = (j0, 0.0), []
    for tau in TAUS:
        j = jfr(B.scaled((-0.5 * tau * v).exp()).frame(U), w0, w)[0]
        prof.append((tau, j))
        if j < best[0]:
            best = (j, tau)
    tau = best[1]
    log.setdefault("diag", []).append(dict(J0=j0, J=best[0], tau=tau, v_std=v.std().item(), profile=prof))
    if tau != 0.0:
        st["m"] = st["m"] * (tau * v).exp()
        return stats.scaled((-0.5 * tau * v).exp())
    return stats


def sweep(st, stats, blocks, dirvar, diagdir, log):
    if "dir" in blocks:
        block_dir(st, stats, dirvar, log)
    if "wl" in blocks:
        block_wl(st, stats, log)
    if "diag" in blocks:
        stats = block_diag(st, stats, diagdir, log)
        block_wl(st, stats, log)
    return stats


SCHEMES = {
    # name: (backend, blocks, direction variant, diagonal direction, sweeps per refresh)
    "R wl": ("rows", ("wl",), None, None, 1),
    "R dir+wl": ("rows", ("dir", "wl"), "grad", None, 1),
    "R dir(colnorm)+wl": ("rows", ("dir", "wl"), "colnorm", None, 1),
    "R dir(power)+wl": ("rows", ("dir", "wl"), "power", None, 1),
    "R wl+diag(logh)": ("rows", ("wl", "diag"), None, "logh", 1),
    "R dir+wl+diag(logh)": ("rows", ("dir", "wl", "diag"), "grad", "logh", 1),
    "R dir+wl+diag(grad)": ("rows", ("dir", "wl", "diag"), "grad", "grad", 1),
    "R dir(power)+wl+diag(logh)": ("rows", ("dir", "wl", "diag"), "power", "logh", 1),
    "D wl": ("dense", ("wl",), None, None, 1),
    "D dir+wl": ("dense", ("dir", "wl"), "grad", None, 1),
    "D dir(power)+wl": ("dense", ("dir", "wl"), "power", None, 1),
    "D wl+diag(grad)": ("dense", ("wl", "diag"), None, "grad", 1),
    "D dir+wl+diag(logh)": ("dense", ("dir", "wl", "diag"), "grad", "logh", 1),
    "D dir+wl+diag(grad)": ("dense", ("dir", "wl", "diag"), "grad", "grad", 1),
    "R dir(scaled)+wl": ("rows", ("dir", "wl"), "scaled", None, 1),
    "R dir(scaled)+wl+diag(logh)": ("rows", ("dir", "wl", "diag"), "scaled", "logh", 1),
    "D dir(scaled)+wl": ("dense", ("dir", "wl"), "scaled", None, 1),
    "D dir(scaled)+wl+diag(grad)": ("dense", ("dir", "wl", "diag"), "scaled", "grad", 1),
    "D dir(scaled)+wl+diag(grad) x10": ("dense", ("dir", "wl", "diag"), "scaled", "grad", 10),
    "D dir(scaled)+wl+diag(grad) x30": ("dense", ("dir", "wl", "diag"), "scaled", "grad", 30),
    "D dir(power)+wl+diag(grad) x10": ("dense", ("dir", "wl", "diag"), "power", "grad", 10),
    "D dir+wl x10": ("dense", ("dir", "wl"), "grad", None, 10),
    "D dir+wl+diag(grad) x10": ("dense", ("dir", "wl", "diag"), "grad", "grad", 10),
    "D dir(colnorm)+wl+diag(grad) x10": ("dense", ("dir", "wl", "diag"), "colnorm", "grad", 10),
}


def selftest():
    torch.manual_seed(0)
    d, k, r, m = 40, 6, 5, 8
    dt = torch.float64
    Z = torch.randn(m, r, d, dtype=dt) * torch.linspace(0.3, 2.0, d, dtype=dt)
    om = torch.rand(m, dtype=dt)
    om = om / om.sum()
    C = sum(om[i] * Z[i].T @ Z[i] for i in range(m))
    U = torch.linalg.qr(torch.randn(d, k, dtype=dt)).Q
    w0, w = 0.7, -0.5 * torch.rand(k, dtype=dt)
    # (1) gradient: L(U) = d - 2 tr(Y C) + tr(Y C Y C), dL/dU = -4 E U diag(w), E = C - C Y C
    Uv = U.clone().requires_grad_(True)
    Y = w0 * torch.eye(d, dtype=dt) + (Uv * w) @ Uv.T
    L = d - 2 * (Y * C).sum() + (Y @ C @ Y @ C).diagonal().sum()
    g, = torch.autograd.grad(L, Uv)
    Yd = Y.detach()
    E = C - C @ Yd @ C
    e1 = ((g + 4 * (E @ U) * w).norm() / g.norm()).item()
    # (2) the pair formulas over ALL ordered pairs plus self terms reproduce the dense products
    allp = [(i, j) for i in range(m) for j in range(m)]
    R = Rows(Z, om, allp)
    CU, CYCU = R.eu(U, w0, w)
    e2 = ((CU - C @ U).norm() / (C @ U).norm()).item()
    e3 = ((CYCU - C @ Yd @ C @ U).norm() / (C @ Yd @ C @ U).norm()).item()
    av, bv = R.ab(U, w0, w)
    e4 = ((av - (Yd @ C).diagonal()).norm() / av.norm()).item()
    e5 = ((bv - (Yd @ C @ Yd @ C).diagonal()).norm() / bv.norm()).item()
    fr = R.frame(U)
    j, _ = jfr(fr, w0, w)
    jd = 1 - ((Yd * C).sum() / (d * (Yd @ C @ Yd @ C).diagonal().sum()).sqrt()).item()
    hd = ((torch.eye(d, dtype=dt) - U @ U.T) @ C @ (torch.eye(d, dtype=dt) - U @ U.T)).diagonal()
    e6 = ((R.h(U) - hd).norm() / hd.norm()).item()
    Dn = Dense(C, C)
    e7 = abs(jfr(Dn.frame(U), w0, w)[0] - jd)
    e8 = ((Dn.eu(U, w0, w)[1] - C @ Yd @ C @ U).norm() / (C @ Yd @ C @ U).norm()).item()
    errs = dict(grad=e1, CU=e2, CYCU=e3, a=e4, b=e5, J_frame=abs(j - jd), h=e6, dense_J=e7, dense_CYCU=e8)
    print("selftest relative errors:", {k_: f"{v:.1e}" for k_, v in errs.items()})
    assert max(errs.values()) < 1e-9, errs
    print("CONSISTENT_ALT_SELFTEST_OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side")
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--start", type=int, default=128)
    ap.add_argument("--refresh", default="200,250,300")
    ap.add_argument("--schemes", default="all")
    ap.add_argument("--ref_dir", default="results/family_cross_optimum")
    ap.add_argument("--delta_t", type=float, default=1e-8)
    ap.add_argument("--delta_p", type=float, default=1e-8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    refresh = sorted(int(x) for x in a.refresh.split(","))
    names = list(SCHEMES) if a.schemes == "all" else [x for x in a.schemes.split(";") if x]
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sim = Sim(parse("rule=none"), d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 4), dev, U0, G0)
    last_obs, seen = 0, False
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    states, logs, prev = {}, {}, a.start
    out = dict(side=a.side, d=d, k=k, r=r, start=a.start, refresh=refresh, schemes=names, rows=[])
    ref = {}
    for fn in (f"{a.side}.json", f"{a.side}_128_250.json"):
        pth = os.path.join(a.ref_dir, fn)
        if os.path.exists(pth):
            for row in json.load(open(pth))["rows"]:
                ref[row["step"]] = dict(opt_c=row["opt_c"], cv_ac=row["cv_ac"]["score"], topz=row["topz"], polon4=row["polon4"],
                                        topk_at_Dstar=row["structure"]["topk_at_opt_diag"])
    for t in range(1, refresh[-1] + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s < PFIT:
            sim.observe(Z, cb ** (t - last_obs))
            last_obs = t
            seen = seen or bool(Z.abs().max() > 0)
        Uold, Kold = sim.U, sim.K
        if due(t, every, warm) and seen:
            sim.refresh(raws[t - 1], t, T[0], 1.0, False)
        if t == a.start:
            for nm in names:
                states[nm] = dict(U=sim.U.clone(), w0=1.0, w=(1.0 / sim.K - 1.0).clone(), m=torch.ones(d, device=dev))
                logs[nm] = {}
        if t not in refresh:
            continue
        ts = time.time()
        T4p = sum(T[:PFIT]) / PFIT
        tau = T4p.diagonal().amax()
        D = T4p.diagonal() / tau + a.delta_p
        del T4p

        def mt(Tx, mult=None):
            sc = D.rsqrt() if mult is None else (D * mult).rsqrt()
            C = (Tx / tau) * sc.unsqueeze(1) * sc.unsqueeze(0)
            C = 0.5 * (C + C.T)
            C.diagonal().add_(a.delta_t * sc * sc)
            return C

        C464, C564 = mt(T[4]).double(), mt(T[5]).double()
        S = lambda st: jx64(C464, C564, (-st["m"].log(), st["w0"], st["U"], torch.diag(st["w"])))
        us = [u for u in range(prev + 1, t + 1) if u % NS < PFIT]
        om = torch.tensor([cb ** (t - u) for u in us], device=dev)
        pairs = [(2 * i, 2 * i + 1) for i in range(len(us) // 2)]
        Zraw = torch.stack([rows[u - 1].float() / math.sqrt(r) for u in us])
        row = dict(step=t, n_updates=len(us), n_pairs=len(pairs), ref=ref.get(t, {}), J={}, log={})
        one = torch.ones(d, device=dev)
        pol = dict(U=sim.U, w0=1.0, w=1.0 / sim.K - 1.0, m=one)
        row["J"]["polon"] = S(pol)
        # polon + level: the cone (w, κ) fitted on the ending interval for the basis deployed in it, applied to polon's basis
        Rp = Rows(Zraw * (tau * D).rsqrt(), om, pairs)
        frp = Rp.frame(Uold)
        sol = mc.solve_atoms(frp, [(1.0, -torch.ones(k, dtype=torch.float64, device=dev)), (0.0, (1.0 / Kold).double())])
        if bool(sol[0] > 0):
            # sol = (w0, w) with w = -w0 + κ / K  ->  κ = mean((w + w0) K)
            kap = float(((sol[1] + sol[0]) * Kold.double()).mean())
            if kap > 0:
                lv = dict(U=sim.U, w0=float(sol[0]), w=(kap / sim.K - float(sol[0])), m=one)
                row["J"]["polon+level"] = S(lv)
                row["polon_level_ratio"] = float(sol[0]) / kap
        for nm in names:
            backend, blocks, dirvar, diagdir, nsw = SCHEMES[nm]
            st, lg = states[nm], {}
            tt = time.time()
            if backend == "rows":
                stats = Rows(Zraw * (tau * D * st["m"]).rsqrt(), om, pairs)
            else:
                stats = Dense(mt((T[0] + T[1]) / 2, st["m"]), mt((T[2] + T[3]) / 2, st["m"]))
            for _ in range(nsw):
                stats = sweep(st, stats, blocks, dirvar, diagdir, lg)
            del stats
            row["J"][nm] = S(st)
            lg["s"] = time.time() - tt
            lg["m_logstd"] = st["m"].log().std().item()
            row["log"][nm] = lg
            d_ = lg.get("dir", [{}])[-1]
            print(f"  step {t} {nm:34s} J× {row['J'][nm]:.4f}  (dir t {d_.get('t')}, move {d_.get('move')}; wl {[x['sel'] for x in lg.get('wl', [])][-2:]}; "
                  f"diag τ {[x['tau'] for x in lg.get('diag', [])][-1:]}; {lg['s']:.0f}s)", flush=True)
        prev = t
        row["s"] = time.time() - ts
        out["rows"].append(row)
        print(f"## {a.side} step {t}: polon {row['J']['polon']:.4f} polon+level {row['J'].get('polon+level', float('nan')):.4f} | ref {row['ref']} "
              f"[{len(us)} updates, {len(pairs)} pairs, {row['s']:.0f}s]", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        del C464, C564
    out["total_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"CONSISTENT_ALT_OK {a.side} rows {len(out['rows'])} of {len(refresh)} total {out['total_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

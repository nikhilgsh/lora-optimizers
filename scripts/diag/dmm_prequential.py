"""Prequential (forward) unbiased risk estimate of a deployed d-side metric, on captured early-training rows.

A metric X = Q̂⁻¹ fitted from updates <= t is independent of the rows of later updates. With Z̃_u (r x d) the rows of
update u > t in the coordinates of the fit (Z̃ = Z (τ D_t)^-1/2, D_t = diag T0 / τ + δ, τ = max diag T0), the reference
the metric is judged against is C = s0 C* + E:  C* = E[Z̃_uᵀ Z̃_u], s0 = Σ w (the EMA's total weight at t: the EMA starts
at 0), E = δ / D_t the damping (known exactly). From the next m updates:
    N̂ = s0 mean_u tr(Z̃_u X Z̃_uᵀ) + tr(X E)                                          unbiased for tr(X C)
    Q̂ = s0² mean_{u≠v} ‖Z̃_u X Z̃_vᵀ‖_F² + 2 s0 mean_u tr(Z̃_u X E X Z̃_uᵀ) + tr(X E X E)    unbiased for tr(X C X C)
    Ĵ = 1 - N̂ / sqrt(d Q̂)
Only products of DIFFERENT updates enter the quadratic term, so there is no same-sample term; the estimate needs
independence across training steps only (not Gaussian rows, not independent rows within a step). Ĵ is a ratio of
unbiased terms: its bias is second order, (1 - J)(3 Var Q̂ / (8 Q²) - Cov(N̂, Q̂) / (2 N Q)) = O(1/m).

Replay. Steps are split into three streams (t % 3), each an EMA with decay β₂³ per update, as in
scripts/diag/dmm_debiased.py: everything is fitted on stream 0 up to step t, Ĵ reads the NEXT m stream-0 updates, and
the truth is the cross score J× = 1 - tr(X C̄) / sqrt(d tr(X C1 X C2)) on the dense EMAs of streams 1 and 2 at t
(neither has a same-sample term; J is the in-sample score on stream 0's own EMA).
Candidates at each fit step (every one a dense d x d X in the coordinates D_t):
  (a) diag | polon (sketch on stream 0) | polon with level x{1/4, 1/2, 2, 4} | exact top-k' of the sample C0,
      k' = 32, 64, 128, 256 (level 1) | dense sample EMA | R1, R1p, R5 of dmm_debiased.py
  (b) closed-form minimizers of Ĵ over a linear family Σ c_i B_i on polon's (U, K), c = Ψ̂⁻¹φ̂ with φ̂_i = N̂(B_i),
      Ψ̂_ij = Q̂(B_i, B_j) (the bilinear forms of the same estimator) from the first 16 updates:
      fwd_level {P, U K⁻¹ Uᵀ} | fwd_shrink {I, U (1/K - 1) Uᵀ} | fwd_3 {I, U Uᵀ, U K⁻¹ Uᵀ}
  (c) what reweighting cannot reach, each a small set to select from by Ĵ:
      rank    polon truncated to its k' = 32, 64, 128 directions of largest KL score (and 256 = polon)
      coord   exact top-k of D_t^-α/2 M D_t^-α/2 (M = T0 / τ + δ I), α = 0 (unwhitened), 1/2, 1 (polon's diagonal),
              complement at its mean leftover eigenvalue z1 (a linear statistic): Q̂ = D_t^α/2 (z1 P + V λ Vᵀ) D_t^α/2
      profile exact top-k of the stream-0 second moment under another averaging profile, whitened by its own damped
              diagonal, level 1: uniform over all updates so far | EMA β (= coord α=1 at level 1: "top256") | EMA with
              per-step decay 0.995
      damp    polon's U, K with D = x + δ', and the dense metric (T0 / τ + δ' I)⁻¹, δ' = 1e-5 .. 1e-1 (the reference
              keeps δ)
Per candidate: J×, J, Ĵ from the first m = 4, 8, 16, 32 updates (and Ĵ_adj: the same with the m - 1 pairs of
consecutive updates only, the estimator an optimizer keeping ONE previous block of rows can form), its delete-one-update jackknife standard error, and
the spread of Ĵ over the disjoint groups of m updates inside the 32 (m <= 16). Summary per fit and m over the (a)
set: Spearman rank correlation of Ĵ with J×, mean bias, RMS error; per (c) set: the Ĵ-selected member (m = 16), the
J×-best member, and the J× of both against polon's.

    python scripts/diag/dmm_prequential.py --side 3.q_proj.A --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_debiased import Window, family_apply, family_fit, level, sym  # noqa: E402
from dmm_replay import ROWS, dense_c, due  # noqa: E402
from lora_playground.warm_sketch import kl_score, probe_columns, refresh, reseed  # noqa: E402

MS = (4, 8, 16, 32)


def x_low(U, K, s=None):
    """Dense X = s (I + U (1/K - 1) Uᵀ) s."""
    X = (U * (1.0 / K - 1.0)) @ U.T
    X.diagonal().add_(1.0)
    return X if s is None else X * s.unsqueeze(1) * s.unsqueeze(0)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


class Forward:
    """The forward estimator on the next max(MS) updates' rows ZZ (m r x d, already in the fit's coordinates)."""

    def __init__(self, ZZ, m, r, e, s0, d):
        self.ZZ, self.m, self.r, self.e, self.s0, self.d = ZZ, m, r, e, s0, d

    def parts(self, X):
        """Per-update pieces of N̂, Q̂ for one X: n (m,), l (m,), Qb (m, m), and the exact damping terms."""
        A = self.ZZ @ X
        n = (A * self.ZZ).sum(1).view(self.m, self.r).sum(1).double()
        l = (A.square() @ self.e).view(self.m, self.r).sum(1).double()
        Qb = (A @ self.ZZ.T).view(self.m, self.r, self.m, self.r).square().sum((1, 3)).double()
        return dict(n=n, l=l, Qb=Qb, xe=(X.diagonal() * self.e).sum().double().item(),
                    xexe=(self.e @ (X.square() @ self.e)).double().item())

    def jhat(self, pt, idx, adj=False):
        """adj: only pairs of CONSECUTIVE updates in idx (what an optimizer keeping one previous block of rows has)."""
        s0, k = self.s0, len(idx)
        ix = torch.as_tensor(idx, device=pt["n"].device)
        Qs = pt["Qb"].index_select(0, ix).index_select(1, ix)
        cross = Qs.diagonal(1).mean() if adj else (Qs.sum() - Qs.diagonal().sum()) / (k * (k - 1))
        N = s0 * pt["n"].index_select(0, ix).mean() + pt["xe"]
        Q = s0 * s0 * cross + 2.0 * s0 * pt["l"].index_select(0, ix).mean() + pt["xexe"]
        return (1.0 - N / (self.d * Q).sqrt()).item() if bool(Q > 0) else float("nan")

    def summary(self, pt):
        out = dict(Jhat={}, se_jk={}, sd_grp={}, Jhat_adj={})
        for m in MS:
            idx = list(range(m))
            j = self.jhat(pt, idx)
            loo = np.array([self.jhat(pt, idx[:i] + idx[i + 1:]) for i in range(m)])
            out["Jhat"][m] = j
            out["Jhat_adj"][m] = self.jhat(pt, idx, adj=True)
            out["se_jk"][m] = float(np.sqrt((m - 1) / m * ((loo - loo.mean()) ** 2).sum()))
            if 2 * m <= self.m:
                g = np.array([self.jhat(pt, list(range(a, a + m))) for a in range(0, self.m, m)])
                out["sd_grp"][m] = float(g.std(ddof=1))
        return out

    def family(self, Bs, idx):
        """φ̂, Ψ̂ of the dense family Bs from the updates idx."""
        s0, k, m, r = self.s0, len(idx), self.m, self.r
        ix = torch.as_tensor(idx, device=self.ZZ.device)
        As = [self.ZZ @ B for B in Bs]
        Gs = [(A @ self.ZZ.T).view(m, r, m, r) for A in As]
        nb = len(Bs)
        phi = torch.zeros(nb, dtype=torch.float64, device=self.ZZ.device)
        Psi = torch.zeros(nb, nb, dtype=torch.float64, device=self.ZZ.device)
        for i in range(nb):
            n = (As[i] * self.ZZ).sum(1).view(m, r).sum(1).double().index_select(0, ix).mean()
            phi[i] = s0 * n + (Bs[i].diagonal() * self.e).sum().double()
            for j in range(i, nb):
                Qb = (Gs[i] * Gs[j]).sum((1, 3)).double().index_select(0, ix).index_select(1, ix)
                cross = (Qb.sum() - Qb.diagonal().sum()) / (k * (k - 1))
                l = ((As[i] * As[j]) @ self.e).view(m, r).sum(1).double().index_select(0, ix).mean()
                Psi[i, j] = Psi[j, i] = s0 * s0 * cross + 2.0 * s0 * l \
                    + (self.e @ ((Bs[i] * Bs[j]) @ self.e)).double()
        return phi, Psi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--fits", default="64,128,200")
    ap.add_argument("--parts", default="a,b,c")
    ap.add_argument("--long_beta", type=float, default=0.995)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows = f["rows"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    p, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b, bL = cb ** 3, a.long_beta ** 3
    fits = [int(x) for x in a.fits.split(",")]
    parts = set(a.parts.split(","))
    mmax = max(MS)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G = probe_columns(d, p, gen, "rademacher", torch.float32, dev)
    K = torch.ones(k, device=dev)
    Dw = torch.ones(d, device=dev)
    Om = torch.cat([U, G], 1)
    Ny = torch.zeros(d, k + p, device=dev)
    T = [torch.zeros(d, d, device=dev) for _ in range(3)]
    Tu, TL = torch.zeros(d, d, device=dev), torch.zeros(d, d, device=dev)
    win, nref, n0 = None, 0, 0
    out = dict(side=a.side, d=d, k=k, r=r, b=b, fits=[])
    eye_k = lambda kk: torch.ones(kk, device=dev)

    def top(M, kk):
        lam, V = torch.linalg.eigh(sym(M))
        return V[:, -kk:].flip(1).contiguous(), lam[-kk:].flip(0).clamp_min(1e-8), lam

    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        j = t % 3
        T[j].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if j == 0:
            n0 += 1
            Tu.addmm_(Z.T, Z)
            TL.mul_(bL).addmm_(Z.T, Z, alpha=1.0 - bL)
            Zw = Z * Dw.rsqrt()
            Ny.mul_(b).add_(Zw.T @ (Zw @ Om), alpha=1.0 - b)
            if win is not None:
                win.observe(Zw, b)
        if not (due(t, every, warm) and bool(Ny.abs().max() > 0)):
            continue
        raw = T[0].diagonal().clone()
        rawc = raw.clamp_min(raw.max() * 1e-12 + 1e-30)
        Un, Kn = refresh(Ny, Om, Dw, rawc, k, "kl")
        st = win.stats() if (win is not None and nref > 0) else None
        nxt = [s for s in range(t + 1, n + 1) if s % 3 == 0][:mmax]
        if t in fits and len(nxt) == mmax:
            tau = raw.amax()
            Dt = raw / tau + delta
            isq = Dt.rsqrt()
            C0 = dense_c(T[0], delta)
            Cs = []
            for i in (1, 2):
                Ci = sym((T[i] / tau) * isq.unsqueeze(1) * isq.unsqueeze(0))
                Ci.diagonal().add_(delta * isq.square())
                Cs.append(Ci)
            e = delta * isq.square()
            s0 = 1.0 - b ** n0
            wz = (tau * Dt).rsqrt()
            ZZ = torch.cat([rows[s - 1].float() / math.sqrt(r) for s in nxt], 0) * wz
            fw = Forward(ZZ, mmax, r, e, s0, d)
            cands = []

            def add(name, group, X, extra=None):
                XC1, XC2 = X @ Cs[0], X @ Cs[1]
                jx = (1.0 - 0.5 * (XC1.diagonal().sum() + XC2.diagonal().sum()).double()
                      / (d * (XC1 * XC2.T).sum().double()).sqrt()).item()
                del XC1, XC2
                XC0 = X @ C0
                js = (1.0 - XC0.diagonal().sum().double() / (d * (XC0 * XC0.T).sum().double()).sqrt()).item()
                del XC0
                rec = dict(name=name, group=group, Jx=jx, J=js, **fw.summary(fw.parts(X)))
                if extra:
                    rec.update(extra)
                cands.append(rec)

            eye = torch.eye(d, device=dev)
            add("diag", "a", eye)
            add("polon", "a", x_low(Un, Kn))
            lam_all = None
            if "a" in parts:
                for z in (0.25, 0.5, 2.0, 4.0):
                    add(f"polon_lvl{z:g}", "a", x_low(Un, Kn / z))
                V, lam, lam_all = top(C0, k)
                for kk in (32, 64, 128, 256):
                    add(f"top{kk}", "a", x_low(V[:, :kk], lam[:kk]))
                add("dense", "a", torch.linalg.inv(C0.double()).float())
                if st is not None:
                    z_est = level(st, d)
                    add("R1", "a", x_low(Un, Kn if z_est is None else (Kn / z_est).clamp_min(1e-8)),
                        dict(z=z_est))
                    one, Kd = torch.ones(k, dtype=torch.float64, device=dev), K.double().clamp_min(1e-8)
                    fams = {"R1p": lambda kk: [(1.0, -one), (0.0, 1.0 / kk)],
                            "R5": lambda kk: [(1.0, 0.0 * one), (0.0, one), (0.0, 1.0 / kk)]}
                    k1p = None
                    for name, fam in fams.items():
                        c = family_fit(st, fam(Kd))
                        Kf = None if c is None else family_apply(c, fam(Kn.double().clamp_min(1e-8)), Kn)
                        if name == "R1p":
                            k1p = Kf
                        elif Kf is None:
                            Kf = k1p
                        add(name, "a", x_low(Un, Kn if Kf is None else Kf), dict(fallback=Kf is None))
            if "b" in parts:
                UUt = Un @ Un.T
                UKU = (Un / Kn) @ Un.T
                base = [eye, UUt, UKU]
                fit_idx = list(range(16))
                phi, Psi = fw.family(base, fit_idx)
                maps = {"fwd_level": [[1.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
                        "fwd_shrink": [[1.0, 0.0, 0.0], [0.0, -1.0, 1.0]],
                        "fwd_3": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}
                for name, Mm in maps.items():
                    Mt = torch.tensor(Mm, dtype=torch.float64, device=dev)
                    c = torch.linalg.solve(sym(Mt @ Psi @ Mt.T), Mt @ phi) @ Mt          # in the base family
                    X = sum(float(ci) * Bi for ci, Bi in zip(c, base))
                    pd = float(c[0]) > 0 and bool((float(c[0]) + float(c[1]) + float(c[2]) / Kn).min() > 0)
                    add(name, "b", X, dict(c=(c / c.abs().max()).tolist(), pd=pd))
                del UUt, UKU, base
            if "c" in parts:
                order = torch.argsort(kl_score(Kn.clamp_min(1e-8)), descending=True)
                for kk in (32, 64, 128):
                    add(f"rank{kk}", "rank", x_low(Un[:, order[:kk]], Kn[order[:kk]]))
                for al in (0.0, 0.5, 1.0):
                    sa = Dt.pow((1.0 - al) / 2.0)
                    V, lam, la = top(C0 * sa.unsqueeze(1) * sa.unsqueeze(0), k)
                    z1 = ((la.sum() - lam.sum()) / (d - k)).clamp_min(1e-8)
                    add(f"coord{al:g}", "coord", x_low(V, lam / z1, sa), dict(z1=z1.item()))
                for name, Tp in (("prof_uniform", Tu), ("prof_long", TL)):
                    Dp = Tp.diagonal() / Tp.diagonal().amax() + delta
                    V, lam, _ = top(dense_c(Tp, delta), k)
                    add(name, "profile", x_low(V, lam, (Dt / Dp).sqrt()))
                if lam_all is None:
                    V, lam, _ = top(C0, k)
                    add("top256", "profile", x_low(V, lam))
                for dl in (1e-5, 1e-3, 1e-2, 1e-1):
                    add(f"polon_d{dl:g}", "damp", x_low(Un, Kn, (Dt / (raw / tau + dl)).sqrt()))
                    Md = C0.double().clone()
                    Md.diagonal().add_(((dl - delta) * isq.square()).double())
                    add(f"dense_d{dl:g}", "damp", torch.linalg.inv(Md).float())
                    del Md
            out["fits"].append(dict(step=t, n0=n0, s0=s0, cands=cands))
            print(f"fit {t} done at {time.time() - t0:.0f}s ({len(cands)} candidates)", flush=True)
            del C0, Cs, ZZ, fw, eye
        U, K, Dw = Un, Kn, rawc
        G = probe_columns(d, p, gen, "rademacher", U.dtype, dev)
        Om, Ny = reseed(U, K, G)
        win = Window(U, G, K)
        nref += 1
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    report(out)
    print(f"DMM_PREQ_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


def report(out):
    print(f"## {out['side']} d={out['d']} k={out['k']}")
    for ft in out["fits"]:
        cs = ft["cands"]
        get = lambda c, key, m: c[key].get(m, c[key].get(str(m)))
        print(f"fit step {ft['step']} ({ft['n0']} stream-0 updates, s0 = {ft['s0']:.3f})")
        print("  candidate         grp |  J×     J(samp) | " + " ".join(f"Ĵ m={m:<2d} (se) " for m in MS))
        for c in cs:
            print(f"  {c['name']:17s} {c['group']:>4s}| {c['Jx']:6.3f} {c['J']:6.3f}  | "
                  + " ".join(f"{get(c, 'Jhat', m):6.3f} ({get(c, 'se_jk', m):.3f})" for m in MS))
        aset = [c for c in cs if c["group"] == "a"]
        if len(aset) > 3:
            jx = np.array([c["Jx"] for c in aset])
            print("  (a) over %d candidates: m | Spearman(Ĵ, J×) | mean Ĵ - J× | RMS | median jackknife se | "
                  "median sd over disjoint groups | Spearman(J sample, J×) = %.3f" % (
                      len(aset), spearman(np.array([c["J"] for c in aset]), jx)))
            for m in MS:
                jh = np.array([get(c, "Jhat", m) for c in aset])
                sd = [get(c, "sd_grp", m) for c in aset if get(c, "sd_grp", m) is not None]
                print(f"      {m:2d} | {spearman(jh, jx):6.3f} | {np.mean(jh - jx):+.4f} | "
                      f"{np.sqrt(np.mean((jh - jx) ** 2)):.4f} | {np.median([get(c, 'se_jk', m) for c in aset]):.4f} | "
                      + (f"{np.median(sd):.4f}" if sd else "   -"))
        pol = next(c for c in cs if c["name"] == "polon")
        for grp, extra in (("rank", ["polon"]), ("coord", []), ("profile", ["top256"]), ("damp", ["polon", "dense"])):
            mem = [c for c in cs if c["group"] == grp or (c["name"] in extra and any(x["group"] == grp for x in cs))]
            if len(mem) < 2:
                continue
            sel = min(mem, key=lambda c: get(c, "Jhat", 16))
            best = min(mem, key=lambda c: c["Jx"])
            print(f"  (c) {grp:8s}: Ĵ(m=16) selects {sel['name']} (J× {sel['Jx']:.3f}); J×-best {best['name']} "
                  f"({best['Jx']:.3f}); polon {pol['Jx']:.3f}; gain of the selected over polon "
                  f"{pol['Jx'] - sel['Jx']:+.3f}")


if __name__ == "__main__":
    main()

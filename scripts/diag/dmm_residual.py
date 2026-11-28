"""Two tests in the 6-stream cross yardstick (scripts/diag/dmm_derived.py's conventions: sketch on streams 0-2,
J× on streams 4, 5, target T / τ + 1e-8 I, candidates D0 = q / max q + δ, δ = 1e-8).

TEST 1, the residual diagonal. In coordinates whitened by D, with Y = w P + U K⁻¹ Uᵀ and U an invariant subspace
(C U = U K), the diagonal's condition diag(Y C) = diag(Y C Y C) reads w h_j + l_j = w² q_j + l_j, i.e.
    h_j = w q_j,      h = diag(P C P),  q = diag((P C P)²),  l_j = Σ_i U_ji².
If q_j = c h_j² (the leftover's off-diagonal mass relative to its diagonal is the same on every coordinate) the
condition is h_j = 1 / (w c): the leftover's diagonal is uniform. Rescaling D_j <- D_j m_j maps the leftover's diagonal
to h_j / m_j to first order (the basis held fixed), so m_j = h_j makes it 1: the diagonal becomes the RESIDUAL diagonal
diag(T) - diag(low-rank part), with the complement then at level 1, from linear statistics only:
    h_j = C_jj - 2 (U ∘ (C U))_j· 1 + ((U (Uᵀ C U)) ∘ U)_j· 1          (exact for any orthonormal U; = 1 - Σ K_i U_ji²
                                                                        for an invariant U and unit diagonal)
which an optimizer has from its tracked diagonal of the sketched matrix and the sketch's U block.
Candidates, built at each refresh from the fit streams' running average R (dense in the replay) and frozen until the
next one, each (multiplier m of D0, U, K) at level 1:
  pol    polon's sketch (largest λ);          w1   one warm Nyström refresh of R at D0 from polon's U (no D change:
         the control for the refit the next rows use)
  r1, r2, r4   n rounds of [h from the current (D, U); D <- D h; one warm refresh of R in the new coordinates]
  e0     exact top-k of R at D0;              e1, e2, e4   n rounds of [h; D <- D h; exact top-k in the new coordinates]
  h1i_T / h1s_T   HeteroPCA (Zhang, Cai & Wu, arXiv 1810.08316, Algorithm 1) on R at D0, T iterations: (i) the factor
         model diag(Ψ) + Ñ with Ψ = (R - Ñ)_jj (clamped at PSI_FLOOR), re-whitened by Ψ and re-diagonalized;
         (s) its subspace with Rayleigh quotients of R as K at D0
  h2i_T  the same on the unwhitened T / τ + δ I (factor form)
  h3i_T / h3s_T   H1 from polon's sketch products: the matvec with offdiag(R) + diag(n) is Y - diag(R) ∘ Ω + n ∘ Ω for
         Y = R Ω, so each iteration is one elementwise pass and one Nyström solve on the same sketch
Per candidate and scoring step: J× at level 1; the hindsight level (the level family {P, U K⁻¹ Uᵀ} solved with the
held-out pair's own statistics) and J× with it; and, when the basis has at least --min_upd forward updates, the level
fitted from forward statistics (`WindowStats`) and J× with it. z is the level of the complement, 1 for polon.
Assumption check per scoring step, held-out cross form (h from C̄, q = diag(P C4 P C5 P)), off polon's basis and off
the exact top-k basis: Pearson correlation and least-squares slope of log q on log h (the assumption is slope 2), and
of the log of the held-out fixed point's multiplier (8 steps D <- D (b / a)^1/2 with Y at its hindsight level, a, b
in cross form) on log h (the rule is slope 1).

TEST 2, split-sample subspace. The fit streams' updates alternate between two halves with running averages C_a, C_b
(each with half the updates at the same time constant). E[C_a C_b] = C² has no same-sample term, and C² has C's
eigenvectors, so the top-k eigenvectors of sym(C_a C_b) estimate the population's top-k subspace without the noise
directions that are large in one half only. Candidates at D0, level 1 (and with the hindsight level):
  top      top-k of the full running average, K = λ (one sketch, all rows)
  cross    top-k eigenvectors of (C_a C_b + C_b C_a) / 2, K_i = u_iᵀ (C_a + C_b) u_i / 2
  ab       top-k eigenvectors of C_a, K_i = u_iᵀ C_b u_i (direction from one half, weight from the other)
  top_hw / cross_hw   the same bases with level and per-direction weights solved from the held-out pair's statistics
           (hindsight: what the basis could give with ideal weights)
  top4     top-k of the running average of streams 0-3 (one third more rows)

    python scripts/diag/dmm_residual.py --side 3.up_proj.B --out <json>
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
from dmm_debiased import jx_low  # noqa: E402
from dmm_derived import NS, ROWS, Sketch, apply_c, frame64, solve_c  # noqa: E402
from dmm_heldout import whiten  # noqa: E402
from dmm_leftover import eig_desc  # noqa: E402
from dmm_replay import due  # noqa: E402
from lora_playground import metric_conditions as mc  # noqa: E402
from lora_playground.warm_sketch import fa_form, probe_columns, refresh  # noqa: E402

PSI_FLOOR = 1e-3        # the factor model's residual diagonal is clamped at this fraction of the diagonal
FAM = "/mnt/home/nghosh/lora/.claude/worktrees/agent-af15f5e73e5ddd6b3/results/family_cross_optimum"


def scale(C, s):
    return C * s.unsqueeze(1) * s.unsqueeze(0)


def leftover_h(R, U):
    RU = R @ U
    h = R.diagonal() - 2.0 * (U * RU).sum(1) + ((U @ (U.T @ RU)) * U).sum(1)
    return h.clamp_min(1e-6 * h.abs().mean())


def ref_frame(C4, C5, U):
    A4, A5 = C4 @ U, C5 @ U
    G4, G5 = (U.T @ A4).double(), (U.T @ A5).double()
    return dict(t1=0.5 * (C4.diagonal().sum() + C5.diagonal().sum()).double(), t2=(C4 * C5).sum().double(),
                s=0.5 * (G4.diagonal() + G5.diagonal()), zeta=(A4 * A5).sum(0).double(), H=mc.sym(G4 * G5))


def level_of(fr, K):
    """(z, state) of the level family solved on the frame fr; z = c2 / c1 (None when not positive)."""
    c = solve_c(fr, mc.nested_families(K.double())["level"])
    z = (c[1] / c[0]).item() if bool(c[0] > 0) and bool(c[1] > 0) else None
    return z, ("level", c)


def heteropca(C, r, iters, log=None):
    """Zhang, Cai & Wu (arXiv 1810.08316) Algorithm 1 on the symmetric C: N⁰ = offdiag(C); Ñ = best rank-r
    approximation of N (largest |λ|); N <- offdiag(C) + diag(Ñ). Yields (iteration, V (d x r), λ (r), diag Ñ) at the
    iterations in `iters`; log gets the change of the imputed diagonal and of the subspace per iteration."""
    N = C.clone()
    N.diagonal().zero_()
    nd, Vp = torch.zeros(C.shape[0], device=C.device), None
    for it in range(1, max(iters) + 1):
        lam, V = torch.linalg.eigh(mc.sym(N))
        idx = torch.argsort(lam.abs(), descending=True)[:r]
        V, lam = V[:, idx].contiguous(), lam[idx].contiguous()
        dn = (V.square() * lam).sum(1)
        if log is not None:
            log.append(dict(it=it, d_diag=((dn - nd).norm() / math.sqrt(C.shape[0])).item(),
                            d_sub=None if Vp is None else 1.0 - ((Vp.T @ V).square().sum() / r).item(),
                            neg=int((lam < 0).sum())))
        nd, Vp = dn, V
        N.diagonal().copy_(dn)
        if it in iters:
            yield it, V, lam, dn


def factor_cand(V, lam, psi, base):
    """The factor model diag(psi) + V λ₊ Vᵀ (in coordinates whose diagonal multiplier is `base`) as (m, U, K)."""
    D, U, K = fa_form(psi, V * lam.clamp_min(0).sqrt())
    return base * D, U, K.clamp_min(1e-8)


def fit_line(x, y):
    ok = torch.isfinite(x) & torch.isfinite(y)
    x, y = x[ok].double().cpu().numpy(), y[ok].double().cpu().numpy()
    if len(x) < 10:
        return None, None
    sl = np.polyfit(x, y, 1)[0]
    return float(np.corrcoef(x, y)[0, 1]), float(sl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="128,200,250,300")
    ap.add_argument("--min_upd", type=int, default=8)
    ap.add_argument("--delta", type=float, default=1e-8)
    ap.add_argument("--delta_t", type=float, default=1e-8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sk = Sketch(d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + 2), dev, U0, G0, "top")
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    Th = [torch.zeros(d, d, device=dev) for _ in range(2)]            # test 2: the two halves of the fit streams
    cnt = [0, 0, 0]
    one = torch.ones(d, device=dev)
    cands, cand_step = {}, None
    fam = {}
    fj = os.path.join(FAM, f"{a.side}.json")
    if os.path.exists(fj):
        fam = {x["step"]: x for x in json.load(open(fj))["rows"]}
    out = dict(side=a.side, d=d, k=k, seed=a.seed, delta=a.delta, rows=[], refresh=[])

    def coords():
        Tb = sum(T[:3]) / 3
        tau = Tb.diagonal().amax()
        return Tb, tau, Tb.diagonal() / tau + a.delta

    def target(Tm, tau, Dp, dt):
        M = mc.sym(Tm / tau)
        M.diagonal().add_(dt)
        return whiten(M, Dp)

    def warm_ref(R, Us):
        Om = torch.cat([torch.linalg.qr(Us).Q, probe_columns(d, p_, gen, "rademacher", torch.float32, dev)], 1)
        return refresh(R @ Om, Om, one, one, k, "top", cdiag=R.diagonal())

    def exact_top(R):
        lam, V = eig_desc(R)
        return V[:, :k].contiguous(), lam[:k].clamp_min(1e-8).contiguous()

    def build(t):
        Tb, tau, Dp = coords()
        R0 = target(Tb, tau, Dp, a.delta)
        c = {"pol": (one.clone(), sk.U, sk.K), "w1": (one.clone(),) + warm_ref(R0, sk.U)}
        rec = dict(step=t)
        for tag, refit in (("r", lambda R, Us: warm_ref(R, Us)), ("e", lambda R, Us: exact_top(R))):
            m = one.clone()
            U, K = (sk.U, sk.K) if tag == "r" else exact_top(R0)
            if tag == "e":
                c["e0"] = (m.clone(), U, K)
            for it in range(1, 5):
                Rm = scale(R0, m.rsqrt())
                h = leftover_h(Rm, U)
                if it == 1:
                    rec[f"{tag}_h_q"] = [h.quantile(q).item() for q in (0.01, 0.1, 0.5, 0.9, 0.99)]
                m = m * h
                U, K = refit(scale(R0, m.rsqrt()), h.sqrt().unsqueeze(1) * U)
                if it in (1, 2, 4):
                    c[f"{tag}{it}"] = (m.clone(), U, K)
            rec[f"{tag}_m_logstd"] = m.log().std().item()
            rec[f"{tag}_last_h_logstd"] = h.log().std().item()
        # HeteroPCA. H1: on R0 (polon's whitened coordinates, unit diagonal); H2: on the unwhitened T / τ + δ I.
        # (i) the factor model Ψ = (C - Ñ)_jj clamped at PSI_FLOOR of C_jj, low-rank part Ñ; (s) its subspace with
        # Rayleigh quotients of R0 as K, diagonal unchanged.
        iters = (1, 2, 5, 20)
        rec["h1"], rec["h2"], rec["h3"] = [], [], []
        for it, V, lam, dn in heteropca(R0, k, iters, rec["h1"]):
            psi = (R0.diagonal() - dn).clamp_min(PSI_FLOOR * R0.diagonal())
            c[f"h1i_{it}"] = factor_cand(V, lam, psi, one)
            c[f"h1s_{it}"] = (one.clone(), V, (V * (R0 @ V)).sum(0).clamp_min(1e-8))
        Traw = scale(R0, Dp.sqrt())
        for it, V, lam, dn in heteropca(Traw, k, iters, rec["h2"]):
            psi = (Traw.diagonal() - dn).clamp_min(PSI_FLOOR * Traw.diagonal())
            if it in (5, 20):
                c[f"h2i_{it}"] = factor_cand(V, lam, psi, 1.0 / Dp)
        del Traw
        # H3, from sketch products: Y = R0 Ω for polon's probe Ω = [U | G]; the matvec with offdiag(R0) + diag(n) is
        # Y - diag(R0) ∘ Ω + n ∘ Ω; a warm Nyström refresh of that, n <- diag of its rank-k part, repeated on the SAME Y.
        Om = torch.cat([sk.U, probe_columns(d, p_, gen, "rademacher", torch.float32, dev)], 1)
        Y = R0 @ Om
        nvec = (sk.U.square() * sk.K).sum(1).clamp_max(1.0) * R0.diagonal()
        try:
            for it in range(1, 6):
                U3, K3 = refresh(Y + (nvec - R0.diagonal()).unsqueeze(1) * Om, Om, one, one, k, "top", cdiag=nvec)
                nn = (U3.square() * K3).sum(1)
                rec["h3"].append(dict(it=it, d_diag=((nn - nvec).norm() / math.sqrt(d)).item()))
                nvec = nn
                if it in (1, 2, 5):
                    psi = (R0.diagonal() - nvec).clamp_min(PSI_FLOOR * R0.diagonal())
                    c[f"h3i_{it}"] = factor_cand(U3, K3, psi, one)
                    c[f"h3s_{it}"] = (one.clone(), U3, (U3 * (R0 @ U3)).sum(0).clamp_min(1e-8))
        except torch.linalg.LinAlgError as err:
            rec["h3_error"] = str(err)[:80]
        out["refresh"].append(rec)
        return c

    for t in range(1, n + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s < 3:
            sk.observe(Z, t, cb)
            hh = cnt[s] % 2
            cnt[s] += 1
            Th[hh].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)             # 3 streams x every other update: decay b per update
        fresh = False
        if due(t, every, warm) and sk.seen:
            sk.refresh(raws[t - 1], t)
            if 100 <= t <= steps[-1]:
                cands, cand_step, fresh = build(t), t, True
        if t not in steps or not cands:
            continue
        Tb, tau, Dp = coords()
        C4, C5 = target(T[4], tau, Dp, a.delta_t), target(T[5], tau, Dp, a.delta_t)
        us = [u for u in range(cand_step + 1, t + 1) if u % NS < 3]
        row = dict(step=t, fresh=fresh, fit_step=cand_step, n_fwd=len(us), t1={}, t2={}, check={})
        if len(us) >= a.min_upd:
            age, wts = {st: 0 for st in range(3)}, {}
            for u in range(t, 0, -1):
                if u % NS < 3:
                    wts[u] = (1.0 - b) * b ** age[u % NS] / 3
                    age[u % NS] += 1
            s0 = sum(wts.values())
            om = torch.tensor([wts[u] for u in us], device=dev)
            Zr = torch.stack([rows[u - 1].float() / math.sqrt(r) for u in us]) * (tau * Dp).rsqrt()
        _, Vho = eig_desc(0.5 * (C4 + C5))
        Vho = Vho[:, :k].contiguous()                       # the held-out pair's top-k subspace (D0 coordinates)
        Qe0 = cands["e0"][1]
        for name, (m, U, K) in cands.items():
            ms = m.rsqrt()
            C4m, C5m = scale(C4, ms), scale(C5, ms)
            Qd = torch.linalg.qr(m.sqrt().unsqueeze(1) * U).Q      # the candidate's subspace in D0 coordinates
            rec = dict(J=jx_low(C4m, C5m, U, K), m_logstd=m.log().std().item(),
                       ovl_heldout=((Vho.T @ Qd).square().sum() / k).item(),
                       ovl_top=((Qe0.T @ Qd).square().sum() / k).item())
            zh, st = level_of(ref_frame(C4m, C5m, U), K)
            rec.update(z_hind=zh, J_hind=jx_low(C4m, C5m, U, apply_c(st, K)[2]))
            if len(us) >= a.min_upd:
                ws = mc.WindowStats(Zr * ms, om, s0, a.delta_t / (Dp * m))
                zf, st = level_of(frame64(ws, U), K)
                rec.update(z_fwd=zf, J_fwd=jx_low(C4m, C5m, U, apply_c(st, K)[2]))
            row["t1"][name] = rec
            del C4m, C5m
        if t in fam:
            row["family_opt"] = {key: fam[t].get(key) for key in ("polon3", "top1", "opt_c", "mm", "fp")}
        # the assumption: q_j against h_j², and the held-out fixed point's multiplier against h_j
        Cb = 0.5 * (C4 + C5)
        for name in ("pol", "e0"):
            _, U, K = cands[name]
            h = leftover_h(Cb, U)
            A4 = C4 - U @ (U.T @ C4)
            H4 = A4 - (A4 @ U) @ U.T
            A5 = C5 - U @ (U.T @ C5)
            H5 = A5 - (A5 @ U) @ U.T
            q = (H4 * H5).sum(1)
            del A4, A5, H4, H5
            cq, sq = fit_line(h.log(), torch.where(q > 0, q, torch.full_like(q, float("nan"))).log())
            zh, st = level_of(ref_frame(C4, C5, U), K)
            w0, w, _ = apply_c(st, K)
            v = one.clone()
            for _ in range(8):                                  # held-out fixed point, α = 1/2, Y fixed
                Y = mc.y_dense(w0, U, w)
                C4v, C5v = scale(C4, v), scale(C5, v)
                YC4, YC5 = Y @ C4v, Y @ C5v
                aa = 0.5 * (YC4.diagonal() + YC5.diagonal())
                bb = 0.5 * ((YC4 * YC5.T).sum(1) + (YC5 * YC4.T).sum(1))
                ok = (aa > 0) & (bb > 0)
                v = v * torch.where(ok, (aa / bb.clamp_min(1e-30)).pow(0.25), one)
                del Y, C4v, C5v, YC4, YC5
            mfp = v.pow(-2.0)
            cm, sm = fit_line(h.log(), mfp.log())
            Kf = apply_c(st, K)[2]
            row["check"][name] = dict(corr_q_h=cq, slope_q_h=sq, q_nonpos=(q <= 0).float().mean().item(),
                                      corr_mfp_h=cm, slope_mfp_h=sm, mfp_logstd=mfp.log().std().item(),
                                      h_logstd=h.log().std().item(), z_hind=zh,
                                      J_fp=jx_low(scale(C4, v), scale(C5, v), U, Kf),
                                      J_h=jx_low(scale(C4, h.rsqrt()), scale(C5, h.rsqrt()), U, Kf))
        del Cb
        # test 2: split-sample subspace, all at D0
        Cf = target(Tb, tau, Dp, a.delta)
        Ca, Cbh = target(Th[0], tau, Dp, a.delta), target(Th[1], tau, Dp, a.delta)
        Ut, Kt = exact_top(Cf)
        S = Ca @ Cbh
        lam, V = eig_desc(mc.sym(S))
        Uc = V[:, :k].contiguous()
        Kc = (0.5 * ((Uc * (Ca @ Uc)).sum(0) + (Uc * (Cbh @ Uc)).sum(0))).clamp_min(1e-8)
        del S, V
        Ua, _ = exact_top(Ca)
        Kab = (Ua * (Cbh @ Ua)).sum(0).clamp_min(1e-8)
        C4f = target(sum(T[:4]) / 4, tau, Dp, a.delta)
        U4, K4 = exact_top(C4f)
        t2 = {"top": (Ut, Kt), "cross": (Uc, Kc), "ab": (Ua, Kab), "top4": (U4, K4)}
        for name, (U, K) in t2.items():
            fr = ref_frame(C4, C5, U)
            zh, st = level_of(fr, K)
            rec = dict(J=jx_low(C4, C5, U, K), z_hind=zh, J_hind=jx_low(C4, C5, U, apply_c(st, K)[2]))
            if name in ("top", "cross"):
                w0, w = mc.solve_weights(fr)
                if bool(w0 > 0):
                    rec["J_hw"] = jx_low(C4, C5, U, (w0 / (w0 + w).clamp_min(1e-6 * w0)).float())
            if name != "top":
                rec["overlap_top"] = ((Ut.T @ U).square().sum() / k).item()
            row["t2"][name] = rec
        out["rows"].append(row)
        print(f"step {t} done at {time.time() - t0:.0f}s", flush=True)
        del C4, C5, Cf, Ca, Cbh, C4f
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    report(out)
    print(f"DMM_RESIDUAL_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


def report(out):
    F = lambda v, w=5: " " * (w - 1) + "-" if v is None else f"{v:{w}.3f}"
    names = [c for c in ("pol", "w1", "r1", "r2", "r4", "e0", "e1", "e2", "e4", "h1i_1", "h1i_2", "h1i_5", "h1i_20",
                         "h1s_20", "h2i_20", "h3i_1", "h3i_5", "h3s_5") if c in out["rows"][0]["t1"]]
    print(f"## {out['side']} d={out['d']} k={out['k']} seed={out['seed']}")
    print("TEST 1  J× at level 1 / hindsight level / forward level   (z hindsight, z forward)")
    print(" step | " + " | ".join(f"{c:^31s}" for c in names) + " | family optimum (other agent)")
    for x in out["rows"]:
        cells = []
        for c in names:
            r_ = x["t1"][c]
            cells.append(f"{F(r_['J'])} {F(r_['J_hind'])} {F(r_.get('J_fwd'))} ({F(r_['z_hind'], 4)},{F(r_.get('z_fwd'), 4)})")
        fo = x.get("family_opt")
        print(f" {x['step']:4d}{'f' if x['fresh'] else ' '}| " + " | ".join(cells) + " | " + ("" if not fo else f"top1 {F(fo['top1'])} opt {F(fo['opt_c'])}"))
    print("assumption (held-out cross form): basis | corr, slope of log q on log h | corr, slope of log m_fixedpoint on log h | "
          "logstd h, m_fp | J with D·h, with the fixed point (both at the hindsight level of polon's diagonal)")
    for x in out["rows"]:
        for c, r_ in x["check"].items():
            print(f" {x['step']:4d} {c:3s} | {F(r_['corr_q_h'])} {F(r_['slope_q_h'])} | {F(r_['corr_mfp_h'])} {F(r_['slope_mfp_h'])} | "
                  f"{F(r_['h_logstd'])} {F(r_['mfp_logstd'])} | {F(r_['J_h'])} {F(r_['J_fp'])}")
    print("TEST 2  J× level 1 / hindsight level / hindsight weights (overlap with the sample top-k)")
    for x in out["rows"]:
        print(f" {x['step']:4d} | " + " | ".join(
            f"{c}: {F(r_['J'])} {F(r_['J_hind'])} {F(r_.get('J_hw'))}" + (f" ({r_['overlap_top']:.2f})" if "overlap_top" in r_ else "")
            for c, r_ in x["t2"].items()))


if __name__ == "__main__":
    main()

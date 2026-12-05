"""The damping floor and its anchor for polon's d-side diagonal, against the time-averaged population.

Yardstick of scripts/diag/dmm_minor.py: six interleaved step streams; polon's sketch (production settings) on streams
0-2; q = diag of the pooled EMA of streams 0-2, τ = max q, q̄ = q / τ; J× on streams 4, 5.
Target (identical for every candidate): M_s = T_s / τ + δ_t I for s = 4, 5, with δ_t = 1e-4 (the production damping
convention, "damped") and δ_t = 1e-8 ("ridge": the undamped reference with a tiny ridge, so a candidate's own floor is
not scored against the target's).
Item 1, candidates Q̂ = D^1/2 R̂ D^1/2, D = q̄ + δ:
  A  as the optimizer: R̂ = I + U(K - 1)Uᵀ is polon's sketch fit, made in the UNDAMPED coordinates (the sketch is
     whitened by the raw diagonal; the floor enters only through D at the step), the same U, K for every δ
  B  refit: R̂ = exact top-256 (K = λ, complement 1) of the pooled reference whitened by D itself.
Item 2 (A's U, K; nominal δ = 1e-4): the floor relative to max q (production), to mean q, to λ_max of the whole
  undamped metric M0 = D0^1/2 R̂ D0^1/2 as lowrank_floor_ref="lambda_max" applies it (M0 + δ λ_max(M0) I), and the
  best ridge c of M0 + c I in hindsight.
Item 3 (A, damped target): with X = D^-1/2 Y D^-1/2, A = D^-1/2 M D^-1/2, a = diag(Y A), b = diag(Y A Y A), f = Σa,
  q2 = Σb and s = f / q2 (the scale L picks), L_min = d - f² / q2 and for a direction Δ = δ log D (Y fixed):
      dL_min = 2 Σ_j Δ_j (s a_j - s² b_j).
  floor     Δ_j = dδ / D_j:   R_floor = δ Σ_j (s² b_j - s a_j) / D_j / (s f)    (> 0: a larger δ lowers L)
  scale     Δ_j = 1:          R_scale = Σ_j (s² b_j - s a_j) / (s f)             (0 identically)
  level     δY = P:           R_level = tr P (A - s A Y A) / f                   (> 0: more weight on the complement,
                                                                                  i.e. a lower level z, lowers L)
  each from (i) the held-out streams in cross form (the truth), (ii) the pooled fit streams in-sample, (iii) the fit
  streams with lora_playground.metric_conditions.WindowStats (products of different updates only: causal, unbiased).
  `fd`: finite-difference check of R_floor on (ii).

    python scripts/diag/dmm_floor.py --side 3.up_proj.B --out <json>
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_cross import Cross  # noqa: E402
from dmm_leftover import eig_desc  # noqa: E402
from dmm_minor import MSim, parse_cfg  # noqa: E402
from dmm_oracle import jx, pair_stats  # noqa: E402
from dmm_replay import due  # noqa: E402
from lora_playground.metric_conditions import WindowStats  # noqa: E402

ROWS = "/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16_400"
NS = 6
DELTAS = [1e-12, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
TARGETS = {"damped": 1e-4, "ridge": 1e-8}


def whiten_d(T, tau, dt, D):
    s = D.rsqrt()
    C = (T / tau) * s.unsqueeze(1) * s.unsqueeze(0)
    C = 0.5 * (C + C.T)
    C.diagonal().add_(dt * s * s)
    return C


def ab_terms(U, n1, Ca, Cb):
    """a = diag(Y C̄), b = diag(sym(Y Ca Y Cb)), tr P(C̄), tr P(Ca Y Cb) for Y = I + U diag(n1) Uᵀ."""
    YA = Ca + U @ (n1.unsqueeze(1) * (U.T @ Ca))
    YB = YA if Cb is Ca else Cb + U @ (n1.unsqueeze(1) * (U.T @ Cb))
    a = 0.5 * (YA.diagonal() + YB.diagonal()).double()
    b = 0.5 * ((YA * YB.T).sum(1) + (YB * YA.T).sum(1)).double()
    AYA = Ca @ YB                                         # Ca Y Cb
    trE = (0.5 * (Ca.diagonal().sum() + Cb.diagonal().sum()) - 0).double(), AYA.diagonal().sum().double()
    PU = (U * (0.5 * (Ca + Cb) @ U)).sum().double(), (U * (AYA @ U)).sum().double()
    return a, b, trE, PU


def residuals(a, b, D, delta, trA=None, trAYA=None, uAu=None, uAYAu=None):
    f, q2 = a.sum(), b.sum()
    s = f / q2
    g = s * s * b - s * a
    out = dict(floor=(delta * (g / D.double()).sum() / (s * f)).item(), scale=(g.sum() / (s * f)).item(),
               J=(1.0 - f / (a.numel() * q2).sqrt()).item())
    if trA is not None:
        out["level"] = (((trA - uAu) - s * (trAYA - uAYAu)) / f).item()
    return out


def lam_max(D0, U, K, iters=100):
    v = torch.ones_like(D0) / math.sqrt(D0.numel())
    sq = D0.sqrt()
    lam = 0.0
    for _ in range(iters):
        w = sq * v
        w = w + U @ ((K - 1.0) * (U.T @ w))
        w = sq * w
        lam = w.norm().item()
        v = w / lam
    return lam


def ridge_j(c, D0, U, K, T4, T5, tau, dt):
    """J× of (D0^1/2 R̂ D0^1/2 + c I)^-1."""
    Dc = D0 + c
    B = (D0 / Dc).sqrt().unsqueeze(1) * U
    S = (K - 1.0).double()
    BtB = (B.T @ B).double()
    k = K.numel()
    Mm = S.unsqueeze(1) * torch.linalg.inv(torch.eye(k, dtype=torch.float64, device=U.device) + BtB * S.unsqueeze(0))
    Qb, Rb = torch.linalg.qr(B)
    N = torch.eye(k, dtype=torch.float64, device=U.device) - Rb.double() @ Mm @ Rb.double().T
    st = pair_stats(whiten_d(T4, tau, dt, Dc), whiten_d(T5, tau, dt, Dc), Qb)
    return jx(st, 0.5 * (N + N.T), 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="16,64,128,200,250")
    ap.add_argument("--window_steps", default="128,200", help="steps at which the WindowStats estimate is formed")
    ap.add_argument("--no_refit", action="store_true")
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
    k = max(min(f["rank"], d - 16), 1)
    b = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    wsteps = {int(x) for x in a.window_steps.split(",") if x}
    gen = torch.Generator(device=dev).manual_seed(0)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    sim = MSim(parse_cfg(""), d, k, torch.Generator(device=dev).manual_seed(1), dev, U0)
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    out = dict(side=a.side, d=d, k=k, deltas=DELTAS, rows=[])
    for t in range(1, steps[-1] + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s < 3:
            sim.step_observe(Z, t, cb)
        if due(t, every, warm) and sim.seen:
            sim.do_refresh(raws[t - 1], t, None, 1.0)
        if t not in steps:
            continue
        T3 = sum(T[:3]) / 3
        q = T3.diagonal().clone()
        tau = q.max()
        qn = q / tau
        U, K = sim.U, sim.K
        n1 = 1.0 / K - 1.0
        row = dict(step=t, fit_step=sim.fit_step, K_min=K.min().item(), K_max=K.max().item(), item1=[], item3=[],
                   q_quant=torch.quantile(qn.double(), torch.tensor([0.0, 0.01, 0.1, 0.5], dtype=torch.float64, device=dev)).tolist())
        # window blocks of the fit streams (weights as the pooled EMA's)
        ws = None
        if t in wsteps:
            fs = [s_ for s_ in range(1, t + 1) if s_ % NS < 3]
            later = {j: 0 for j in range(3)}
            wts = {}
            for s_ in reversed(fs):
                wts[s_] = (1.0 - b) * b ** later[s_ % NS] / 3.0
                later[s_ % NS] += 1
            wtot = sum(wts.values())
            Zall = torch.stack([rows[s_ - 1].float() / math.sqrt(r) for s_ in fs])
            om = torch.tensor([wts[s_] for s_ in fs], device=dev)
            ws = (Zall, om, wtot)
        for delta in DELTAS:
            D = qn + delta
            rec = dict(delta=delta, min_D=D.min().item(), n_floor=int((qn < delta).sum()))
            for tag, dt in TARGETS.items():
                Ca, Cb = whiten_d(T[4], tau, dt, D), whiten_d(T[5], tau, dt, D)
                rec[f"A_{tag}"] = Cross(Ca, Cb, U).J(1.0 / K, 1.0)[0]
                if tag == "damped":
                    a_, b_, trE, PU = ab_terms(U, n1, Ca, Cb)
                    r3 = dict(delta=delta, held=residuals(a_, b_, D, delta, trE[0], trE[1], PU[0], PU[1]))
                    Ain = whiten_d(T3, tau, dt, D)
                    a_, b_, trE, PU = ab_terms(U, n1, Ain, Ain)
                    r3["insample"] = residuals(a_, b_, D, delta, trE[0], trE[1], PU[0], PU[1])
                    if delta == 1e-4:                    # finite difference of L_min in log δ, Y fixed (in-sample target)
                        Lm = []
                        for dl in (delta * 0.99, delta * 1.01):
                            D2 = qn + dl
                            A2 = whiten_d(T3, tau, dt, D2)
                            a2, b2, _, _ = ab_terms(U, n1, A2, A2)
                            Lm.append((d - a2.sum() ** 2 / b2.sum()).item())
                        s_ = a_.sum() / b_.sum()
                        r3["fd"] = dict(numeric=(Lm[1] - Lm[0]) / 0.02, analytic=(-2.0 * r3["insample"]["floor"] * s_ * a_.sum()).item())
                    if ws is not None:
                        Zall, om, wtot = ws
                        st = WindowStats(Zall * D.rsqrt(), om, s0=wtot / tau.item(), e=dt / D)
                        tm = st.terms(1.0, U, n1)
                        del st
                        r3["window"] = residuals(tm["a"].double(), tm["b"].double(), D, delta)
                        del tm
                    row["item3"].append(r3)
                    del Ain
                if not a.no_refit:
                    if tag == "damped":
                        lam, V = eig_desc(whiten_d(T3, tau, 0.0, D))
                        Ub, lb = V[:, :k].clone(), lam[:k].clamp_min(1e-8)
                        del V
                        rec.update(B_K_max=lb.max().item(), B_K_min=lb.min().item())
                    rec[f"B_{tag}"] = Cross(Ca, Cb, Ub).J(1.0 / lb, 1.0)[0]
                del Ca, Cb
            row["item1"].append(rec)
        # item 2: anchors (A's U, K)
        D0 = qn.clamp_min(1e-30)
        lmax = lam_max(D0, U, K)
        it2 = dict(lam_max_M0=lmax, mean_q=qn.mean().item())
        for tag, dt in TARGETS.items():
            Dm = qn + 1e-4 * qn.mean()
            grid = {c: ridge_j(c, D0, U, K, T[4], T[5], tau, dt) for c in (1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)}
            cbest = min(grid, key=grid.get)
            it2[tag] = dict(max_diag=[x for x in row["item1"] if x["delta"] == 1e-4][0][f"A_{tag}"],
                            mean_diag=Cross(whiten_d(T[4], tau, dt, Dm), whiten_d(T[5], tau, dt, Dm), U).J(1.0 / K, 1.0)[0],
                            lambda_max=ridge_j(1e-4 * lmax, D0, U, K, T[4], T[5], tau, dt),
                            ridge_grid={str(c): v for c, v in grid.items()}, ridge_best=grid[cbest], ridge_best_c=cbest)
        row["item2"] = it2
        out["rows"].append(row)
        del T3
    out["wall_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    F = lambda v: "     -" if v is None else f"{v:6.3f}"
    E = lambda v: "       -" if v is None else f"{v:8.1e}"
    print(f"## {a.side} d={d} k={k}")
    for x in out["rows"]:
        print(f"step {x['step']} (sketch fitted at {x['fit_step']}); K of the sketch in [{x['K_min']:.3g}, {x['K_max']:.3g}]; q/τ quantiles min/1%/10%/50%: "
              + " ".join(f"{v:.1e}" for v in x["q_quant"]))
        print("  item 1   δ      | A damped  A ridge | B damped  B ridge | min D   #coords below floor | B: K range")
        for c in x["item1"]:
            print(f"    {c['delta']:8.0e} | {F(c['A_damped'])}   {F(c['A_ridge'])} | {F(c.get('B_damped'))}   {F(c.get('B_ridge'))} | {c['min_D']:.1e}  {c['n_floor']:5d} | "
                  + (f"[{c['B_K_min']:.3g}, {c['B_K_max']:.3g}]" if "B_K_max" in c else ""))
        print("  item 3   δ      | R_floor held-out, in-sample, window | R_scale held-out | R_level held-out, in-sample")
        for c in x["item3"]:
            w = c.get("window", {}).get("floor")
            print(f"    {c['delta']:8.0e} | {E(c['held']['floor'])} {E(c['insample']['floor'])} {E(w)} | {E(c['held']['scale'])} | {E(c['held']['level'])} {E(c['insample']['level'])}"
                  + (f"   fd of L_min in log δ (in-sample): numeric {c['fd']['numeric']:.3e}, analytic {c['fd']['analytic']:.3e}" if "fd" in c else ""))
        i2 = x["item2"]
        for tag in TARGETS:
            c = i2[tag]
            print(f"  item 2 ({tag} target): floor 1e-4 x max q {F(c['max_diag'])} | x mean q (mean q/τ = {i2['mean_q']:.2e}) {F(c['mean_diag'])} | "
                  f"whole-metric ridge 1e-4 x λ_max(M0) (λ_max = {i2['lam_max_M0']:.3g}) {F(c['lambda_max'])} | best ridge in hindsight {F(c['ridge_best'])} (c = {c['ridge_best_c']:.0e}) | grid "
                  + " ".join(f"{cc}:{v:.3f}" for cc, v in c["ridge_grid"].items()))
    print(f"DMM_FLOOR_OK {a.side} wall {out['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

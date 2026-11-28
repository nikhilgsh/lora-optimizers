"""Attainable minimum of the "diagonal + rank-k" d-side family against the TIME-AVERAGED POPULATION metric, fitted by
the noise-unbiased cross objective and scored on untouched streams.

Streams s = t mod 6 of the captured rows, one dense running average each at decay β^6 per update (scripts/diag/
dmm_pool.py; `metric`, `whiten`, `Sim`, `due`, `dense_cross` are its functions). Coordinates: D = diagonal of the
4-stream pooled damped metric ("polon's diagonal"). C_a, C_b = pooled streams {0, 1} and {2, 3}, C_p = pooled 0-3,
C_4, C_5 = the scoring streams, all whitened by D. A family member is the inverse metric
    X = D^-1/2 Y D^-1/2,   Y = E^1/2 (w I + L M Lᵀ) E^1/2,   e = exp(a) > 0,
with the parametrizations  full: w I + L M Lᵀ = (I + G Gᵀ)^-1 [+ G2 G2ᵀ]  (G d x k; G2 optional directions ABOVE the
level, "from the bottom"),  fixed basis: I + U diag(exp(g) - 1) Uᵀ. All are positive definite for every parameter.
    fit objective (unbiased):  J×_fit(Y) = 1 - tr(Y C̄_ab) / sqrt(d tr(Y C_a Y C_b)),  C̄_ab = (C_a + C_b) / 2
        = the scale-free form of L̂ = d - 2 tr(Y C̄_ab) + tr(Y C_a Y C_b) (min over the scale of Y; the family is a cone)
    biased objective:          J_p(Y)   = 1 - tr(Y C_p) / sqrt(d tr(Y C_p Y C_p))     (the earlier joint_family_ceiling fit)
    score:                     J×(Y)    = 1 - tr(Y C̄_45) / sqrt(d tr(Y C_4 Y C_5))    (never used to fit or to select)
L-BFGS (strong Wolfe, fp32) from several starts; the reported optimum is the start with the LOWEST FIT objective. The
score along each path is recorded every 25 iterations; "path_best" is its minimum (an oracle early stop: it looks at
the scoring streams and is reported only to show how much of the fit is noise).

Item 1 candidates: diag, polon's sketch on streams 0-2 and 0-3, exact top-256 at D (level 1, own level S2/S1, the
score-best level), dense pooled 0-3, opt_c (everything free), biased (same family, biased objective).
Item 2: opt_a (D fixed: only the rank-k part and level), opt_b (top-256 subspace of C_p fixed: diagonal + weights +
level), opt_c; structure of opt_c. Item 3: the residuals of docs/notes/dside_metric_derivation.md Corollary 3 with
the cross-form residual R = C̄ - sym(C_1 Y C_2), on the fit pair (a, b) and on the scoring pair (4, 5), by
lora_playground.metric_conditions._pieces. Item 4: every member fitted at an earlier step scored at later steps
("frozen" = the same matrix, "live" = its multiplier and whitened core on the later diagonal).

PREDICTION (written before running): on the 8192-wide sides the unbiased optimum's score is within 0.02 of exact
top-256 with its own level (the gain is a diagonal re-fit of the kind MM finds, ~0.01-0.03 as the fixed-point steps on
up_proj.B already show: .396 -> .362), the subspace stays the top-256 of the matrix whitened by its own diagonal
(overlap > 0.9), and the fit objective ends far below the score (the d x k factor has ~2M parameters against a few
thousand effective rows, so even the unbiased objective is over-fitted by minimization). On v_proj.B (k = d / 2) the
gain is expected to come from the level and weights (fitted level reached .159). "polon is near the family's best
(within .01)" is predicted FALSE on up_proj.B, q_proj.A and v_proj.B.

    python scripts/diag/family_cross_optimum.py --side 3.up_proj.B --out results/family_cross_optimum/3.up_proj.B.json
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dmm_cross import WGRID, dense_cross  # noqa: E402
from dmm_replay import Sim, due, parse  # noqa: E402
from joint_family_ceiling import eig_desc, mm_iterate, topk_member  # noqa: E402
from lora_playground.metric_conditions import _pieces  # noqa: E402
from lora_playground.warm_sketch import probe_columns  # noqa: E402

ROWS = "/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16_400"
NS = 6
BANDS = ((0, 64), (64, 128), (128, 256), (256, 512), (512, 1024))


def tr2(Ca, Cb, a, w, L, M):
    """(tr(Y C̄), tr(Y Ca Y Cb)) for Y = E^1/2 (w I + L M Lᵀ) E^1/2; Cb may be Ca."""
    se = (0.5 * a).exp()

    def y(C):
        Ch = C * se.unsqueeze(1) * se.unsqueeze(0)
        return w * Ch if L is None else w * Ch + (Ch @ L) @ (M @ L.T)

    Ya = y(Ca)
    Yb = Ya if Cb is Ca else y(Cb)
    return 0.5 * (Ya.diagonal().sum() + Yb.diagonal().sum()), (Ya * Yb.T).sum()


def jx(Ca, Cb, mem):
    lin, quad = tr2(Ca, Cb, *mem)
    return 1.0 - lin / (Ca.shape[0] * quad).sqrt()


def jx64(Ca64, Cb64, mem):
    a, w, L, M = mem
    with torch.no_grad():
        return jx(Ca64, Cb64, (a.double(), w, None if L is None else L.double(), None if M is None else M.double())).item()


def full_member(a, G, G2=None):
    """w I + L M Lᵀ = (I + G Gᵀ)^-1 + G2 G2ᵀ = I - G (I + GᵀG)^-1 Gᵀ + G2 G2ᵀ."""
    k = G.shape[1]
    M = -torch.linalg.inv(torch.eye(k, dtype=G.dtype, device=G.device) + G.T @ G)
    if G2 is None or G2.shape[1] == 0:
        return a, 1.0, G, M
    k2 = G2.shape[1]
    Mb = torch.zeros(k + k2, k + k2, dtype=G.dtype, device=G.device)
    Mb[:k, :k] = M
    Mb[k:, k:] = torch.eye(k2, dtype=G.dtype, device=G.device)
    return a, 1.0, torch.cat([G, G2], 1), Mb


def eig_member(a, V, lam, w):
    """Y core = w P + V diag(1 / lam) Vᵀ (V orthonormal)."""
    return a, w, V, torch.diag(1.0 / lam - w)


def best_level(Ca, Cb, a, V, lam):
    """Grid over the inverse level w (dmm_cross.WGRID) of the cross score of eig_member."""
    with torch.no_grad():
        vals = []
        for w in WGRID:
            vals.append((jx(Ca, Cb, eig_member(a, V, lam, w)).item(), w))
    return min(vals)


def optimize(params, member_fn, fit, held, iters, tol, chunk=25, centre=None):
    """L-BFGS on `params`; returns (history of (fit, score) per chunk, evals). `centre`: a parameter whose mean is
    removed after each chunk (the scale gauge of the diagonal)."""
    n_eval = 0
    with torch.no_grad():
        hist = [(jx(*fit, member_fn()).item(), jx(*held, member_fn()).item())]
    done = 0
    while done < iters:
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=chunk, max_eval=chunk * 2, history_size=20,
                                tolerance_grad=0.0, tolerance_change=0.0, line_search_fn="strong_wolfe")

        def closure():
            nonlocal n_eval
            opt.zero_grad()
            j = jx(*fit, member_fn())
            j.backward()
            n_eval += 1
            return j

        opt.step(closure)
        done += chunk
        with torch.no_grad():
            if centre is not None:
                centre.sub_(centre.mean())
            hist.append((jx(*fit, member_fn()).item(), jx(*held, member_fn()).item()))
        if not math.isfinite(hist[-1][0]) or hist[-2][0] - hist[-1][0] < tol:
            break
    return hist, n_eval


def conditions(C1, C2, mem, dt):
    """Relative residuals of Corollary 3 for the member, in the coordinates of its own diagonal, with the cross-form
    residual R = C̄ - sym(C1 Y C2)."""
    a, w, L, M = mem
    se = (0.5 * a).exp().to(dt)
    A1 = C1.to(dt) * se.unsqueeze(1) * se.unsqueeze(0)
    A2 = A1 if C2 is C1 else C2.to(dt) * se.unsqueeze(1) * se.unsqueeze(0)
    Qr, Rr = torch.linalg.qr(L.to(dt))
    c, Vs = torch.linalg.eigh(Rr @ M.to(dt) @ Rr.T)
    U = Qr @ Vs
    Y = (U * c) @ U.T
    Y.diagonal().add_(w)
    Ah = 0.5 * (A1 + A2)
    AYA = A1 @ Y @ A2
    AYA = 0.5 * (AYA + AYA.T)
    # the conditions are those of L, which also fixes the scale of Y: rescale Y by s = tr(Y C̄) / tr(Y C1 Y C2) first
    # (J does not see the scale; without this every residual carries the same scale offset)
    sc = ((Y * Ah).sum() / (Y * AYA).sum()).item()
    p = _pieces(Ah, sc * AYA, sc * Y, sc * w, U, sc * torch.diag(c))
    c = sc * c
    del AYA, Y
    AU = Ah @ U
    sU = (U * AU).sum(0)
    trPE = p["level"] - p["weights"].diagonal().sum()
    trPA = Ah.diagonal().sum() - sU.sum()
    ok = (p["a"] > 0) & (p["b"] > 0)
    lr = (p["b"][ok] / p["a"][ok]).log()
    return dict(level=(trPE / trPA).item(), weights=(p["weights"].diagonal().norm() / sU.norm()).item(),
                diagonal=((p["a"] - p["b"]).norm() / p["a"].norm()).item(), diag_log_ba_std=lr.std().item(),
                diag_log_ba_mean=lr.mean().item(), basis=(p["basis"].norm() / (AU * c).norm()).item(),
                J=p["J"].item(), scale=sc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="128,200,250")
    ap.add_argument("--score_steps", default="300", help="extra steps: scoring only (transfer)")
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--tol", type=float, default=2e-5)
    ap.add_argument("--delta_t", type=float, default=1e-8, help="ridge of the target T / τ + δ_t I (1e-4: the damped target)")
    ap.add_argument("--delta_p", type=float, default=1e-8, help="floor of polon's diagonal q / τ + δ_p")
    ap.add_argument("--cv_chunks", type=int, default=30, help="chunks of 5 L-BFGS iterations in the validation folds")
    ap.add_argument("--fp_steps", type=int, default=6)
    ap.add_argument("--fp_alpha", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    dev = torch.device(a.device)
    f = torch.load(os.path.join(a.rows, f"rows_{a.side}.pt"), map_location="cpu", weights_only=False)
    rows, raws = f["rows"].to(dev), f["raw"].to(dev)
    n, r, d = rows.shape
    cb, every, warm = f["curvature_beta"], f["refresh_every"], f["refresh_warmup"]
    p_, k = f["oversample"], max(min(f["rank"], d - f["oversample"]), 1)
    b = cb ** NS
    steps = sorted(int(x) for x in a.steps.split(","))
    score_only = sorted(int(x) for x in a.score_steps.split(",") if x.strip() and int(x) not in steps)
    energy = rows.float().square().sum((1, 2))
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sims = {pp: Sim(parse("rule=none"), d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + pp), dev, U0, G0)
            for pp in (3, 4)}
    last_obs, seen, fit_step = {3: 0, 4: 0}, {3: False, 4: False}, {3: None, 4: None}
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    edt = torch.float64 if d <= 2048 else torch.float32
    zero = torch.zeros(d, device=dev)
    out = dict(side=a.side, d=d, k=k, r=r, n_steps=n, steps=steps, delta_t=a.delta_t, delta_p=a.delta_p, rows=[], transfer=[],
               device=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu")
    fits = {}                                             # (step, name) -> (member, log D at fit)

    def process(t):
        ts = time.time()
        T4p = sum(T[:4]) / 4
        tau = T4p.diagonal().amax()
        D = T4p.diagonal() / tau + a.delta_p                # polon's diagonal: raw pooled diagonal + numerical guard

        def mt(Tx):
            """Target in D's coordinates: D^-1/2 (Tx / τ + δ_t I) D^-1/2, one τ for every stream (dmm_floor.whiten_d)."""
            sc = D.rsqrt()
            C = (Tx / tau) * sc.unsqueeze(1) * sc.unsqueeze(0)
            C = 0.5 * (C + C.T)
            C.diagonal().add_(a.delta_t * sc * sc)
            return C

        dp = lambda pp: (sum(T[:pp]) / pp).diagonal() / tau + a.delta_p
        Cp = mt(T4p)
        del T4p
        Ca, Cb = mt((T[0] + T[1]) / 2), mt((T[2] + T[3]) / 2)
        C4, C5 = mt(T[4]), mt(T[5])
        C464, C564 = C4.double(), C5.double()
        logD = D.log()
        med = energy[max(0, t - 100):t].median()
        heavy = [(j + 1, round((energy[j] / med).item(), 1), (j + 1) % NS) for j in range(max(0, t - 100), t)
                 if energy[j] > 2.5 * med]
        S = lambda mem: jx64(C464, C564, mem)
        # transfer of earlier fits
        for (s0, nm), (mem, lD0) in fits.items():
            if s0 < t:
                out["transfer"].append(dict(fit=s0, score=t, name=nm, heavy=heavy,
                                            frozen=S((mem[0] + logD - lD0, *mem[1:])), live=S(mem)))
        if t in score_only:
            for pp in (3, 4):                             # polon as carried by the optimizer (its diagonal is live)
                Dp = dp(pp)
                out["transfer"].append(dict(fit=fit_step[pp], score=t, name=f"polon{pp}_sim", heavy=heavy, frozen=None,
                                            live=S(((D / Dp).log(), 1.0, sims[pp].U, torch.diag(1.0 / sims[pp].K - 1.0)))))
            return
        row = dict(step=t, heavy=heavy, polon_fit_step=dict(fit_step))
        fit, held, biased = (Ca, Cb), (C4, C5), (Cp, Cp)
        F = lambda mem: jx64(Ca.double(), Cb.double(), mem) if d <= 2048 else jx(Ca, Cb, mem).item()
        # ---- item 1 references
        row["diag"] = S((zero, 1.0, None, None))
        for pp in (3, 4):
            Dp = dp(pp)
            mem = ((D / Dp).log(), 1.0, sims[pp].U, torch.diag(1.0 / sims[pp].K - 1.0))
            row[f"polon{pp}"] = S(mem)
            fits[(t, f"polon{pp}")] = (mem, logD)
        lamC, VC = eig_desc(Cp, edt)
        lamC, VC = lamC.float(), VC.float()
        Vk, lk = VC[:, :k].contiguous(), lamC[:k]
        lb = lamC[k:].double().clamp_min(0)
        z = (lb.square().sum() / lb.sum()).item()
        top1, topz = eig_member(zero, Vk, lk, 1.0), eig_member(zero, Vk, lk, 1.0 / z)
        row.update(top1=S(top1), topz=S(topz), own_z=z, topz_fit=F(topz))
        jb_, wb_ = min((S(eig_member(zero, Vk, lk, w)), w) for w in WGRID)
        row.update(top_best=jb_, top_best_z=1.0 / wb_)
        fits[(t, "topz")] = (topz, logD)
        row["dense4"] = dense_cross(Cp, C4, C5)
        Cf = Cp.clone()
        Cf.diagonal().add_(1e-4 / D)                        # the pooled dense metric with the production floor 1e-4
        row["dense4_floor1e-4"] = dense_cross(Cf, C4, C5)
        del Cf
        row["lam_min_pool"], row["D_min"], row["D_median"] = lamC[-1].item(), D.min().item(), D.median().item()
        row["dense4_fit_self"] = 0.0
        # subset choice on the fit pair: top (k - k2) and bottom k2 eigen-directions of C_p, level by the fit pair
        row["subset"] = []
        for k2 in (0, 4, 16, 64):
            Vs = torch.cat([VC[:, :k - k2], VC[:, d - k2:]], 1) if k2 else Vk
            ls = torch.cat([lamC[:k - k2], lamC[d - k2:]]) if k2 else lk
            jf, wf = best_level(Ca, Cb, zero, Vs, ls.clamp_min(1e-12))
            row["subset"].append(dict(k2=k2, fit=jf, z=1.0 / wf, score=S(eig_member(zero, Vs, ls.clamp_min(1e-12), wf))))
        # ---- starts
        Gp = topk_member(lamC, VC, k)[0].contiguous()
        starts = {"polon": (zero, Gp)}
        m, lamM, VM, _ = mm_iterate(Cp, k, 6, edt)
        am, Gm = -m.log().float(), topk_member(lamM, VM, k)[0].contiguous()
        row["mm"] = S(full_member(am - am.mean(), Gm))
        starts["mm"] = (am, Gm)
        del VM
        # cross fixed point on the diagonal: D_j <- D_j (b_j / a_j)^α with a = diag(Y C̄_ab), b = diag(sym(Y C_a Y C_b)),
        # exact top-k of C_p at the new diagonal, level by the fit pair
        afp, traj = zero.clone(), []
        lam_, V_ = lamC, VC
        for it in range(a.fp_steps + 1):
            jf, wf = best_level(Ca, Cb, afp, V_[:, :k], lam_[:k])
            mem = eig_member(afp, V_[:, :k].contiguous(), lam_[:k], wf)
            traj.append(dict(it=it, fit=jf, score=S(mem), z=1.0 / wf))
            if it == a.fp_steps:
                break
            se = (0.5 * afp).exp()
            A1, A2 = Ca * se.unsqueeze(1) * se.unsqueeze(0), Cb * se.unsqueeze(1) * se.unsqueeze(0)
            Y = (mem[2] @ mem[3]) @ mem[2].T
            Y.diagonal().add_(mem[1])
            YA1, YA2 = Y @ A1, Y @ A2
            av = 0.5 * (YA1.diagonal() + YA2.diagonal())
            bv = 0.5 * ((YA1 * YA2.T).sum(1) + (YA2 * YA1.T).sum(1))
            del Y, YA1, YA2, A1, A2
            ok = (av > 0) & (bv > 0)
            afp = afp - a.fp_alpha * torch.where(ok, (bv / av.clamp_min(1e-30)).clamp_min(1e-30).log(), torch.zeros_like(av))
            afp = afp - afp.mean()
            se = (0.5 * afp).exp()
            lam_, V_ = eig_desc(Cp * se.unsqueeze(1) * se.unsqueeze(0), edt)
            lam_, V_ = lam_.float(), V_.float()
        row["fp_traj"] = traj
        row["fp"] = traj[-1]["score"]
        starts["fp"] = (afp, (V_[:, :k] * (lam_[:k] * traj[-1]["z"] ** -1 - 1.0).clamp_min(1e-6).sqrt()).contiguous())
        fits[(t, "fp")] = (eig_member(afp, V_[:, :k].contiguous(), lam_[:k], 1.0 / traj[-1]["z"]), logD)
        del V_
        sD = D.sqrt()
        lamT, VT = eig_desc(Cp * sD.unsqueeze(1) * sD.unsqueeze(0), edt)
        starts["plain"] = (logD - logD.mean(), topk_member(lamT, VT, k)[0].contiguous())
        del VT
        starts["rand"] = (zero, torch.randn(d, k, generator=gen, device=dev) / math.sqrt(d))

        def run(name, a0, G0_, fitpair, free_a=True, G2=None):
            tt = time.time()
            av = a0.clone().float().requires_grad_(free_a)
            Gv = G0_.clone().float().requires_grad_(True)
            ps = ([av] if free_a else []) + [Gv]
            G2v = None
            if G2 is not None:
                G2v = G2.clone().float().requires_grad_(True)
                ps.append(G2v)
            fn = lambda: full_member(av, Gv, G2v)
            hist, nev = optimize(ps, fn, fitpair, held, a.iters, a.tol, centre=av if free_a else None)
            mem = tuple(x.detach() if torch.is_tensor(x) else x for x in fn())
            res = dict(fit0=hist[0][0], fit=hist[-1][0], score0=hist[0][1], score=S(mem), path_best=min(h[1] for h in hist),
                       path_best_chunk=min(range(len(hist)), key=lambda i: hist[i][1]), chunks=len(hist) - 1, evals=nev,
                       path=[h[1] for h in hist], s=time.time() - tt)
            print(f"  step {t} {name:14s} fit {hist[0][0]:.4f} -> {hist[-1][0]:.4f} | score {hist[0][1]:.4f} -> {res['score']:.4f}"
                  f" (path best {res['path_best']:.4f} at chunk {res['path_best_chunk']} of {len(hist) - 1}; {nev} evals, {res['s']:.0f}s)",
                  flush=True)
            return res, mem, (av.detach(), Gv.detach())

        # ---- item 1 / 2: opt_c from every start (selection by the fit objective)
        row["opt_c_starts"] = {}
        best = None
        for nm, (a0, G0_) in starts.items():
            res, mem, pr = run(f"c/{nm}", a0 - a0.mean(), G0_, fit)
            row["opt_c_starts"][nm] = res
            if math.isfinite(res["fit"]) and (best is None or res["fit"] < best[0]["fit"]):
                best = (res, mem, pr, nm)
        res_c, mem_c, (a_c, G_c), nm_c = best
        row.update(opt_c=res_c["score"], opt_c_fit=res_c["fit"], opt_c_start=nm_c, opt_c_path_best=res_c["path_best"],
                   opt_c_score_spread=max(v["score"] for v in row["opt_c_starts"].values()) - min(v["score"] for v in row["opt_c_starts"].values()),
                   opt_c_best_score_any_start=min(v["score"] for v in row["opt_c_starts"].values()))
        fits[(t, "opt_c")] = (mem_c, logD)
        res, mem_a, _ = run("a/fixed-diag", zero, Gp, fit, free_a=False)
        row["opt_a"] = res
        # (b) fixed top-256 subspace of C_p: Y core = I + U diag(exp(g) - 1) Uᵀ
        tt = time.time()
        ab_ = zero.clone().requires_grad_(True)
        gb_ = (z / lk).log().clone().requires_grad_(True)
        fnb = lambda: (ab_, 1.0, Vk, torch.diag(gb_.exp() - 1.0))
        hist, nev = optimize([ab_, gb_], fnb, fit, held, a.iters, a.tol, centre=ab_)
        mem_b = (ab_.detach(), 1.0, Vk, torch.diag(gb_.detach().exp() - 1.0))
        row["opt_b"] = dict(fit0=hist[0][0], fit=hist[-1][0], score0=hist[0][1], score=S(mem_b), path_best=min(h[1] for h in hist),
                            chunks=len(hist) - 1, evals=nev, diag_logstd=ab_.detach().std().item(), s=time.time() - tt)
        print(f"  step {t} b/fixed-basis  fit {hist[0][0]:.4f} -> {hist[-1][0]:.4f} | score {hist[0][1]:.4f} -> {row['opt_b']['score']:.4f}"
              f" (path best {row['opt_b']['path_best']:.4f})", flush=True)
        fits[(t, "opt_b")] = (mem_b, logD)
        # split probe: 16 directions above the level, started on the bottom eigen-directions of C_p
        k2 = 16
        G1s = (VC[:, :k - k2] * (lamC[:k - k2] / z - 1.0).clamp_min(1e-6).sqrt()).contiguous()
        G2s = (VC[:, d - k2:] * (z / lamC[d - k2:].clamp_min(1e-12) - 1.0).clamp(1e-6, 1e4).sqrt()).contiguous()
        res, _, _ = run("c/split16", zero, G1s, fit, G2=G2s)
        row["opt_split16"] = res
        # biased objective on the pooled data (the earlier method), two starts, selection by its own objective
        bb = None
        for nm in ("polon", "mm"):
            a0, G0_ = starts[nm]
            res, mem, _ = run(f"biased/{nm}", a0 - a0.mean(), G0_, biased)
            if bb is None or res["fit"] < bb[0]["fit"]:
                bb = (res, mem, nm)
        row["biased"] = dict(bb[0], start=bb[2])
        fits[(t, "biased")] = (bb[1], logD)
        # ---- cross-validated stopping. The fit objective is unbiased only for a FIXED Y; its minimizer over ~d k
        # parameters still correlates with both fit groups. Fold 1 fits on the single streams (0 | 1) from the top-k of
        # pooled {0, 1} and validates on (2 | 3); fold 2 is the swap. n* = the chunk (5 L-BFGS iterations) with the
        # lowest mean validation score; the reported member is the refit on the full fit pair, n* chunks from polon.
        Cs = [mt(T[i]) for i in range(4)]
        folds = (((Cs[0], Cs[1]), (Cs[2], Cs[3]), Ca), ((Cs[2], Cs[3]), (Cs[0], Cs[1]), Cb))

        def path(a0, G0_, fitpair, valpair, free_a, n_chunks, per=5):
            av = a0.clone().float().requires_grad_(free_a)
            Gv = G0_.clone().float().requires_grad_(True)
            fn = lambda: full_member(av, Gv)
            opt = torch.optim.LBFGS(([av] if free_a else []) + [Gv], lr=1.0, max_iter=per, max_eval=per * 2, history_size=20,
                                    tolerance_grad=0.0, tolerance_change=0.0, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                j = jx(*fitpair, fn())
                j.backward()
                return j

            vals = []
            for i in range(n_chunks + 1):
                if i:
                    opt.step(closure)
                with torch.no_grad():
                    vals.append((jx(*valpair, fn()).item(), jx(*held, fn()).item()))
            return vals, tuple(x.detach() if torch.is_tensor(x) else x for x in fn())

        cvm = {}
        for tag, free_a in (("cv_c", True), ("cv_a", False)):
            tt = time.time()
            vp = []
            for fitp, valp, Cst in folds:
                ls, Vs = eig_desc(Cst, edt)
                G0_ = topk_member(ls.float(), Vs.float(), k)[0].contiguous()
                del Vs
                vp.append([v[0] for v in path(zero, G0_, fitp, valp, free_a, a.cv_chunks)[0]])
            mean = [0.5 * (x + y) for x, y in zip(*vp)]
            nstar = min(range(len(mean)), key=lambda i: mean[i])
            vals, mem = path(zero, Gp, fit, held, free_a, nstar)
            row[tag] = dict(nstar=nstar, val_path=mean, val_folds=vp, score=S(mem), refit_score_path=[v[1] for v in vals],
                            s=time.time() - tt)
            fits[(t, tag)] = (mem, logD)
            cvm[tag] = mem
            print(f"  step {t} {tag}: validation {mean[0]:.4f} -> best {mean[nstar]:.4f} at chunk {nstar} of {a.cv_chunks} "
                  f"(last {mean[-1]:.4f}); refit score {row[tag]['score']:.4f}", flush=True)
        # cv_ac: the rank-k part first (diagonal fixed, n*_a chunks), then everything free: does the diagonal add
        # anything out of sample once the rank-k part is fitted?
        tt = time.time()
        na = row["cv_a"]["nstar"]
        vp = []
        for fitp, valp, Cst in folds:
            ls, Vs = eig_desc(Cst, edt)
            G0_ = topk_member(ls.float(), Vs.float(), k)[0].contiguous()
            del Vs
            Gf = path(zero, G0_, fitp, valp, False, na)[1][2]
            vp.append([v[0] for v in path(zero, Gf, fitp, valp, True, a.cv_chunks)[0]])
        mean = [0.5 * (x + y) for x, y in zip(*vp)]
        nstar = min(range(len(mean)), key=lambda i: mean[i])
        vals, mem = path(zero, cvm["cv_a"][2], fit, held, True, nstar)
        row["cv_ac"] = dict(nstar=nstar, val_path=mean, val_folds=vp, score=S(mem), refit_score_path=[v[1] for v in vals],
                            diag_logstd=mem[0].std().item(), s=time.time() - tt)
        fits[(t, "cv_ac")] = (mem, logD)
        cvm["cv_ac"] = mem
        print(f"  step {t} cv_ac: validation {mean[0]:.4f} -> best {mean[nstar]:.4f} at chunk {nstar} of {a.cv_chunks} "
              f"(last {mean[-1]:.4f}); refit score {row['cv_ac']['score']:.4f}", flush=True)
        del Cs, folds

        # ---- structure of an optimum
        @torch.no_grad()
        def structure(a_c, G_c, mem_c):
            st = {}
            lin, quad = tr2(Ca, Cb, *mem_c)
            lin0, quad0 = tr2(Ca, Cb, *topz)
            # diagonal part of Q = X^-1 with X scaled so that tr(Y C̄) = tr(Y C_a Y C_b) (s = lin / quad):
            # opt_c: Q = (1 / s) D^1/2 E^-1/2 (I + GGᵀ) E^-1/2 D^1/2, diagonal part D / (e s);
            # exact top-k, own level: Q = (1 / s0) D^1/2 (z I + V (λ - z) Vᵀ) D^1/2, diagonal part D z / s0
            lr_ = -a_c - (lin / quad).log() - math.log(z) + (lin0 / quad0).log()
            lev = Vk.square().sum(1)
            # candidate rules for the diagonal: a power of the raw diagonal, and the factor-analysis uniqueness
            # u = diag of the residual after removing the rank-k part, u_j = 1 - Σ_i (λ_i - z) V_ji² (D coordinates)
            uniq = (1.0 - (Vk.square() * (lk - z).clamp_min(0)).sum(1)).clamp_min(1e-6)
            uniq0 = (1.0 - (Vk.square() * lk).sum(1)).clamp_min(1e-6)

            def reg(x):
                xc, yc = x - x.mean(), lr_ - lr_.mean()
                sl = (xc @ yc) / (xc @ xc).clamp_min(1e-30)
                return dict(slope=sl.item(), r2=(1.0 - (yc - sl * xc).square().sum() / yc.square().sum().clamp_min(1e-30)).item())

            st.update(rule_power_of_D=reg(logD), rule_fa_uniqueness=reg(uniq.log()), rule_fa_uniqueness_full=reg(uniq0.log()),
                      rule_mm=reg(-am), rule_fp=reg(-afp), rule_leverage=reg(lev))
            st.update(diag_ratio_gm=lr_.mean().exp().item(), diag_ratio_logstd=lr_.std().item(),
                      diag_ratio_q=torch.quantile(lr_, torch.tensor([.01, .1, .5, .9, .99], device=dev)).exp().tolist(),
                      corr_logD=torch.corrcoef(torch.stack([lr_, logD]))[0, 1].item(),
                      corr_leverage=torch.corrcoef(torch.stack([lr_, lev]))[0, 1].item(),
                      corr_mm=torch.corrcoef(torch.stack([lr_, -am]))[0, 1].item(),
                      corr_fp=torch.corrcoef(torch.stack([lr_, -afp]))[0, 1].item(),
                      mm_logstd=am.std().item(), fp_logstd=afp.std().item())
            se = (0.5 * a_c).exp()
            lj, Vj = eig_desc(Cp * se.unsqueeze(1) * se.unsqueeze(0), edt)
            lj, Vj = lj.float(), Vj.float()
            Uj, sv, _ = torch.linalg.svd(G_c, full_matrices=False)
            cap = (Uj.T @ Vj).square().sum(0)                                     # share of each eigen-direction inside span(G)
            st["overlap_own_topk"] = (cap[:k].sum() / k).item()
            st["captured_by_band"] = {f"{lo}-{hi}": cap[lo:hi].mean().item() for lo, hi in BANDS if hi <= d}
            st["captured_bottom_k"] = cap[d - k:].mean().item()
            st["overlap_polon_topk"] = ((Vk.T @ torch.linalg.qr((-0.5 * a_c).exp().unsqueeze(1) * G_c).Q).square().sum() / k).item()
            # weights: K_i = 1 + s_i² (relative to level 1) against the Rayleigh quotient of the pooled matrix on its own
            # directions; Corollary 4 prescribes K_i = w ρ_i with w = S1 / S2 of the complement
            rho = (Uj * ((Cp * se.unsqueeze(1) * se.unsqueeze(0)) @ Uj)).sum(0)
            ratio = (1.0 + sv.square()) / rho
            lbj = lj[k:].double().clamp_min(0)
            st["w_in_sample"] = (lbj.sum() / lbj.square().sum()).item()
            jf, wf = best_level(Ca, Cb, a_c, Vj[:, :k], lj[:k])
            st["w_cross_fit_topk"] = wf
            st["K_over_rho_q"] = {f"{lo}-{hi}": torch.quantile(ratio[lo:hi], torch.tensor([.1, .5, .9], device=dev)).tolist()
                                  for lo, hi in ((0, k // 4), (k // 4, k // 2), (k // 2, k))}
            xk, yk = rho.clamp_min(1e-30).log(), (1.0 + sv.square()).log()
            xk, yk = xk - xk.mean(), yk - yk.mean()
            slk = (xk @ yk) / (xk @ xk).clamp_min(1e-30)
            st["K_vs_rho_loglog"] = dict(slope=slk.item(), r2=(1.0 - (yk - slk * xk).square().sum() / yk.square().sum().clamp_min(1e-30)).item())
            # is its subspace a better estimate of the top-k of the population? compare with the top-k of the SCORING
            # streams' mean at the same diagonal (diagnostic: looks at streams 4, 5)
            l45, V45 = eig_desc((0.5 * (C4 + C5)) * se.unsqueeze(1) * se.unsqueeze(0), edt)
            V45 = V45[:, :k].float()
            st["overlap_heldout_topk"] = ((V45.T @ Uj).square().sum() / k).item()
            st["overlap_heldout_topk_of_pooled_topk"] = ((V45.T @ Vj[:, :k]).square().sum() / k).item()
            del V45
            st["K_q"] = torch.quantile(1.0 + sv.square(), torch.tensor([0., .1, .5, .9, 1.], device=dev)).tolist()
            # top-k + fit-pair level at the optimum's diagonal (is the gain the diagonal alone?)
            st["topk_at_opt_diag"] = S(eig_member(a_c, Vj[:, :k].contiguous(), lj[:k], wf))
            st["topk_at_opt_diag_fit"] = jf
            del Vj
            return st

        row["structure"] = structure(a_c, G_c, mem_c)
        row["structure_cv_a"] = structure(cvm["cv_a"][0], cvm["cv_a"][2], cvm["cv_a"])
        row["structure_cv_ac"] = structure(cvm["cv_ac"][0], cvm["cv_ac"][2], cvm["cv_ac"])
        # ---- item 3: stationarity residuals, fit pair and scoring pair
        cdt = torch.float64 if d <= 2048 else torch.float32
        row["conditions"] = {}
        for nm, mem in (("polon4", fits[(t, "polon4")][0]), ("topz", topz), ("fp", fits[(t, "fp")][0]), ("opt_b", mem_b),
                        ("opt_c", mem_c), ("cv_a", cvm["cv_a"]), ("cv_c", cvm["cv_c"]), ("cv_ac", cvm["cv_ac"])):
            row["conditions"][nm] = dict(fit=conditions(Ca, Cb, mem, cdt), score=conditions(C4, C5, mem, cdt))
        row["s"] = time.time() - ts
        out["rows"].append(row)
        print(f"## {a.side} step {t} J× on streams 4,5: diag {row['diag']:.3f} | polon sketch p3 {row['polon3']:.3f} p4 {row['polon4']:.3f} | "
              f"exact top-{k} lvl1 {row['top1']:.3f} own {row['topz']:.3f} best {row['top_best']:.3f} | mm {row['mm']:.3f} fp {row['fp']:.3f} | "
              f"dense4 {row['dense4']:.3f} | opt_a {row['opt_a']['score']:.3f} opt_b {row['opt_b']['score']:.3f} "
              f"cv_a {row['cv_a']['score']:.3f} cv_c {row['cv_c']['score']:.3f} cv_ac {row['cv_ac']['score']:.3f} | opt_c {row['opt_c']:.3f} (start {nm_c}, fit {row['opt_c_fit']:.3f}, path best {row['opt_c_path_best']:.3f}) | "
              f"biased {row['biased']['score']:.3f} (its fit {row['biased']['fit']:.3f}) | heavy {heavy}  [{row['s']:.0f}s]", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)

    last = max(steps + score_only)
    for t in range(1, last + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        for pp, sim in sims.items():
            if s < pp:
                sim.observe(Z, cb ** (t - last_obs[pp]))
                last_obs[pp] = t
                seen[pp] = seen[pp] or bool(Z.abs().max() > 0)
            if due(t, every, warm) and seen[pp]:
                sim.refresh(raws[t - 1], t, T[0], 1.0, False)
                fit_step[pp] = t
        if t in steps or t in score_only:
            process(t)
    for tr in out["transfer"]:
        if tr["fit"] == 200:
            print(f"transfer {tr['fit']}->{tr['score']} {tr['name']:12s} frozen "
                  + ("    -" if tr["frozen"] is None else f"{tr['frozen']:.3f}") + f" live {tr['live']:.3f}")
    out["total_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"FAMILY_CROSS_OK {a.side} rows {len(out['rows'])} of {len(steps)} total {out['total_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

"""The batch-16-feasible floor F1 of the diagonal + rank-k d-side family: directions constrained to what an optimizer
can have, everything else free.

F1 = min over D of J×(D^-1/2 [w P⊥ + U_D K^-1 U_Dᵀ] D^-1/2), U_D = the top-k eigenvectors of the POOLED SAMPLE
running average (streams 0-3) whitened by D itself, re-extracted whenever D changes; D (all d entries), the
per-direction weights K and the level w are free and fitted on the fit streams with the noise-unbiased cross objective
of family_cross_optimum.py (pooled {0, 1} | {2, 3}); score J× on streams 4, 5, never used to fit, stop or select.
Target T / τ + 1e-8 I, candidates at δ = 1e-8, coordinates D0 = polon's diagonal (pooled raw diagonal / τ + 1e-8).

Alternation (one start), three states carried in parallel -- "full" (U from pooled 0-3, fit pair {0,1}|{2,3}) and two
validation folds (fold 1: U from pooled {0,1}, fit 0|1, validate 2|3; fold 2 the swap):
  round r:  (1) U <- exact top-k of the state's pooled matrix whitened by its current D, weights started at the
                eigenvalue rule (K = λ / z);
            (2) weights + level with D fixed: L-BFGS in chunks of 5 iterations, n_g = the chunk with the lowest mean
                validation over the folds -> the round's member (U is the top-k at its own D exactly); its mean
                validation v_r is the round's value;
            (3) D + weights + level with U fixed: the same, n_a chunks -> the next D.
  stop when v_r fails to improve by 1e-4, when n_a = 0, or after --rounds; the start's F1 member is the round with the
  lowest v_r. Starts: polon's D; D0 exp(θ p1), p1 = centred log h (h = diag(P⊥ C_p P⊥) at polon's top-k), θ = the
  non-myopic one-direction fit of results/dmm_dirs (d1_nm); D* of the unrestricted joint optimum F0 (recomputed
  here: family_cross_optimum's opt_c, starts polon and mm). The reported F1 is the start with the lowest validation.
Characterization of F1's diagonal against the one-direction diagonal D_alg = D0 exp(θ p1): regression of
log(D_F1 / D_alg) on p1 = log h, p2 = log(1 - l) (l_j = Σ_i U_ji², the basis loading) and p3 = log D0.
Estimability of the per-coordinate quadratic statistic at batch 16: at the member (D_alg, its top-k, fitted weights),
the fixed-point multiplier v_j = log(b_j / a_j) (a = diag(Y C), b = diag(sym Y C Y C)) from the pooled cross statistics
("exact"), and its single-pair estimates from the last --noise_pairs disjoint consecutive pairs of fit-stream updates
(consistent_alt.Rows): N = mean over coordinates of the per-pair variance of b̂_j / b̄_j - â_j / ā_j, S² = the variance of
v over coordinates; the P-pair estimate has R² ≈ S² / (S² + N / P), so R² = 1/2 needs P = N / S² pairs.
Parameters of F1, F0 and D_alg are saved under --save_dir.

    python scripts/diag/family_floor.py --side 3.up_proj.B --out results/family_floor/3.up_proj.B.json
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from consistent_alt import Dense, Rows  # noqa: E402
from dmm_replay import Sim, due, parse  # noqa: E402
from family_cross_optimum import NS, ROWS, full_member, jx, jx64, optimize  # noqa: E402
from joint_family_ceiling import eig_desc, mm_iterate, topk_member  # noqa: E402
from lora_playground import metric_conditions as mc  # noqa: E402
from lora_playground.warm_sketch import probe_columns  # noqa: E402

THETA = {"3.up_proj.B": -1.6, "3.gate_proj.B": -0.7, "3.down_proj.A": -0.3, "3.q_proj.A": 1.0, "3.q_proj.B": 0.95,
         "3.v_proj.B": 0.0}
SAVE = "/mnt/ceph/users/nghosh/dside_kl_fit/family_floor"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="200,128,250", help="processed in increasing order; listed for the record")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--chunks_g", type=int, default=10)
    ap.add_argument("--chunks_a", type=int, default=20)
    ap.add_argument("--pfit", type=int, default=4, help="streams 0..pfit-1 form the pooled average the DIRECTIONS (and polon's "
                    "diagonal, sketch, h) come from; 3 = the data the dmm_dirs algorithm has. D, K, w are still fitted on {0,1}|{2,3}")
    ap.add_argument("--sketch_study", action="store_true", help="one-direction diagonal with sketched instead of exact directions: "
                    "Nyström from [polon's U, p probes] on the pooled average, p in 16/64/256, 1-3 subspace-iteration passes")
    ap.add_argument("--noise_pairs", type=int, default=24)
    ap.add_argument("--dirs_dir", default="results/dmm_dirs")
    ap.add_argument("--save_dir", default=SAVE)
    ap.add_argument("--delta_t", type=float, default=1e-8)
    ap.add_argument("--delta_p", type=float, default=1e-8)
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
    edt = torch.float64 if d <= 2048 else torch.float32
    dirs = {}
    pj = os.path.join(a.dirs_dir, f"{a.side}_s0.json")
    if os.path.exists(pj):
        dirs = {x["step"]: x for x in json.load(open(pj))["rows"]}
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    U0 = torch.linalg.qr(torch.randn(d, k, generator=gen, device=dev)).Q
    G0 = probe_columns(d, p_, gen, "rademacher", torch.float32, dev)
    sim = Sim(parse("rule=none"), d, k, p_, torch.Generator(device=dev).manual_seed(a.seed + (2 if a.pfit == 3 else a.pfit)), dev, U0, G0)
    last_obs, seen = 0, False
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    zero = torch.zeros(d, device=dev)
    out = dict(side=a.side, d=d, k=k, r=r, steps=steps, rows=[])
    os.makedirs(a.save_dir, exist_ok=True)

    def process(t):
        ts = time.time()
        T4p = sum(T[:a.pfit]) / a.pfit
        tau = T4p.diagonal().amax()
        D = T4p.diagonal() / tau + a.delta_p

        def mt(Tx):
            sc = D.rsqrt()
            C = (Tx / tau) * sc.unsqueeze(1) * sc.unsqueeze(0)
            C = 0.5 * (C + C.T)
            C.diagonal().add_(a.delta_t * sc * sc)
            return C

        Cp, Ca, Cb, C4, C5 = mt(T4p), mt((T[0] + T[1]) / 2), mt((T[2] + T[3]) / 2), mt(T[4]), mt(T[5])
        Cs = [mt(T[i]) for i in range(4)]
        del T4p
        C464, C564 = C4.double(), C5.double()
        S = lambda mem: jx64(C464, C564, mem)
        fit, held = (Ca, Cb), (C4, C5)
        logD = D.log()
        dr = dirs.get(t, {})
        row = dict(step=t, dirs=dict(polon3=dr.get("J", {}).get("polon"), polon_level=dr.get("J", {}).get("fam_fwd"),
                                     d1_nm=dr.get("J", {}).get("d1_nm"), d1_ceil=dr.get("J", {}).get("d1_ceil"),
                                     theta_nm=(dr.get("theta", {}).get("d1_nm") or [None])[0]))
        row["polon4"] = S((zero, 1.0, sim.U, torch.diag(1.0 / sim.K - 1.0)))

        def topk(Cm, av):
            se = (0.5 * av).exp()
            lam, V = eig_desc(Cm * se.unsqueeze(1) * se.unsqueeze(0), edt)
            lam, V = lam.float(), V.float()
            lb = lam[k:].double().clamp_min(0)
            z = (lb.square().sum() / lb.sum()).item()
            return V[:, :k].contiguous(), lam[:k].contiguous(), z, lam

        mem_of = lambda av, U, g: (av, 1.0, U, torch.diag(g.exp() - 1.0))

        def path(a0, g0, U, fitpair, valpair, free_a, n_chunks, per=5):
            """Snapshots (a, g) after 0..n_chunks chunks and the validation score of each."""
            av, gv = a0.clone().requires_grad_(free_a), g0.clone().requires_grad_(True)
            fn = lambda: mem_of(av, U, gv)
            opt = torch.optim.LBFGS(([av] if free_a else []) + [gv], lr=1.0, max_iter=per, max_eval=per * 2, history_size=20,
                                    tolerance_grad=0.0, tolerance_change=0.0, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                j = jx(*fitpair, fn())
                j.backward()
                return j

            snaps, vals = [], []
            for i in range(n_chunks + 1):
                if i:
                    opt.step(closure)
                with torch.no_grad():
                    vals.append(jx(*valpair, fn()).item() if valpair is not None else float("nan"))
                snaps.append((av.detach().clone(), gv.detach().clone()))
            return snaps, vals

        # ---- references: exact top-k at polon's D, F0 (unrestricted joint optimum), the one-direction diagonal
        Vk, lk, z, lamC = topk(Cp, zero)
        row["topz"] = S(mem_of(zero, Vk, torch.tensor(z, device=dev).log() - lk.log()))
        X = Cp @ Vk
        h = (Cp.diagonal() - 2.0 * (Vk * X).sum(1) + ((Vk @ (Vk.T @ X)) * Vk).sum(1)).clamp_min(1e-12)
        lev = Vk.square().sum(1)
        p1 = h.log() - h.log().mean()
        p2 = (1.0 - lev).clamp_min(1e-6).log()
        p2 = p2 - p2.mean()
        p3 = logD - logD.mean()
        theta = row["dirs"]["theta_nm"] if row["dirs"]["theta_nm"] is not None else THETA.get(a.side, 0.0)
        a_alg = -theta * p1
        Gp = topk_member(lamC, Vk, k)[0].contiguous()
        m, lamM, VM, _ = mm_iterate(Cp, k, 6, edt)
        am = -m.log().float()
        am = am - am.mean()
        Gm = topk_member(lamM, VM, k)[0].contiguous()
        del VM
        best = None
        for nm, (a0, G0_) in (("polon", (zero, Gp)), ("mm", (am, Gm))):
            av, Gv = a0.clone().requires_grad_(True), G0_.clone().requires_grad_(True)
            fn = lambda: full_member(av, Gv)
            hist, _ = optimize([av, Gv], fn, fit, held, 400, 2e-5, centre=av)
            if best is None or hist[-1][0] < best[0]:
                best = (hist[-1][0], av.detach().clone(), Gv.detach().clone())
        _, a_c, G_c = best
        row["F0"] = S(full_member(a_c, G_c))
        print(f"  step {t}: polon4 {row['polon4']:.4f} top-{k} own level {row['topz']:.4f} F0 {row['F0']:.4f} θ {theta:+.2f} "
              f"[{time.time() - ts:.0f}s]", flush=True)

        # ---- the alternation, per start
        def alternate(name, a_start):
            st = {"full": a_start.clone(), "f1": a_start.clone(), "f2": a_start.clone()}
            cfg = {"full": (Cp, fit, None), "f1": (Ca, (Cs[0], Cs[1]), (Cs[2], Cs[3])), "f2": (Cb, (Cs[2], Cs[3]), (Cs[0], Cs[1]))}
            traj, best_m = [], None
            for rd in range(a.rounds):
                tr_ = time.time()
                ex = {key: topk(cfg[key][0], st[key]) for key in st}
                g0 = {key: math.log(ex[key][2]) - ex[key][1].log() for key in st}
                pg = {key: path(st[key], g0[key], ex[key][0], cfg[key][1], cfg[key][2], False, a.chunks_g) for key in ("f1", "f2")}
                mean = [0.5 * (x + y) for x, y in zip(pg["f1"][1], pg["f2"][1])]
                n_g = min(range(len(mean)), key=lambda i: mean[i])
                v_r = mean[n_g]
                gfull = path(st["full"], g0["full"], ex["full"][0], fit, None, False, n_g)[0][-1][1]
                g = {"full": gfull, "f1": pg["f1"][0][n_g][1], "f2": pg["f2"][0][n_g][1]}
                mem = mem_of(st["full"], ex["full"][0], gfull)
                sc = S(mem)
                rec = dict(round=rd, val=v_r, score=sc, n_g=n_g, diag_logstd=st["full"].std().item(), level_z=ex["full"][2])
                if best_m is None or v_r < best_m[0] - 1e-4:
                    best_m, improved = (v_r, sc, st["full"].clone(), ex["full"][0], gfull, rd), True
                else:
                    improved = False
                n_a = None
                if improved and rd < a.rounds - 1:
                    pa = {key: path(st[key], g[key], ex[key][0], cfg[key][1], cfg[key][2], True, a.chunks_a) for key in ("f1", "f2")}
                    mean = [0.5 * (x + y) for x, y in zip(pa["f1"][1], pa["f2"][1])]
                    n_a = min(range(len(mean)), key=lambda i: mean[i])
                    rec.update(n_a=n_a, val_after_diag=mean[n_a])
                    if n_a > 0:
                        st["f1"], st["f2"] = pa["f1"][0][n_a][0], pa["f2"][0][n_a][0]
                        st["full"] = path(st["full"], g["full"], ex["full"][0], fit, None, True, n_a)[0][-1][0]
                        for key in st:
                            st[key] = st[key] - st[key].mean()
                traj.append(rec)
                print(f"  step {t} start {name:6s} round {rd}: validation {v_r:.4f} score {sc:.4f} (n_g {n_g}, n_a {n_a}, diag log-std "
                      f"{rec['diag_logstd']:.3f}) [{time.time() - tr_:.0f}s]", flush=True)
                del ex
                if not improved or n_a in (None, 0):
                    break
            return dict(traj=traj, val=best_m[0], score=best_m[1], round=best_m[5]), best_m

        row["starts"] = {}
        bestF = None
        for nm, a_st in (("polon", zero), ("theta", a_alg), ("Dstar", a_c - a_c.mean())):
            res, bm = alternate(nm, a_st)
            row["starts"][nm] = res
            if bestF is None or bm[0] < bestF[1][0]:
                bestF = (nm, bm)
        nmF, (vF, sF, aF, UF, gF, rF) = bestF
        scs = [v["score"] for v in row["starts"].values()]
        row.update(F1=sF, F1_start=nmF, F1_val=vF, F1_round=rF, F1_start_spread=max(scs) - min(scs), F1_best_score_any_start=min(scs),
                   alg_member=row["starts"]["theta"]["traj"][0]["score"])
        # ---- F1's diagonal against the one-direction diagonal
        rho = (-aF) - (-a_alg)
        rho = rho - rho.mean()

        def r2(cols):
            Xm = torch.stack(cols, 1).double()
            sol = torch.linalg.lstsq(Xm, rho.double().unsqueeze(1)).solution.squeeze(1)
            res = rho.double() - Xm @ sol
            return (1.0 - res.square().sum() / rho.double().square().sum().clamp_min(1e-30)).item(), sol.tolist()

        row["diag"] = dict(logstd_F1_vs_polon=aF.std().item(), logstd_alg_vs_polon=a_alg.std().item(), logstd_F1_vs_alg=rho.std().item(),
                           r2_logh=r2([p1]), r2_loading=r2([p2]), r2_rawdiag=r2([p3]), r2_all3=r2([p1, p2, p3]),
                           r2_F1_vs_polon_on_logh=None, overlap_F1_basis_with_polon_topk=((Vk.T @ UF).square().sum() / k).item(),
                           overlap_F1_basis_with_F0=((torch.linalg.qr((-0.5 * a_c).exp().unsqueeze(1) * G_c).Q.T
                                                      @ torch.linalg.qr((-0.5 * aF).exp().unsqueeze(1) * UF).Q).square().sum() / k).item())
        full = -aF - (-aF).mean()
        Xm = torch.stack([p1, p2, p3], 1).double()
        sol = torch.linalg.lstsq(Xm, full.double().unsqueeze(1)).solution.squeeze(1)
        row["diag"]["F1_vs_polon_coef_logh_loading_raw"] = sol.tolist()
        row["diag"]["F1_vs_polon_r2_all3"] = (1.0 - (full.double() - Xm @ sol).square().sum() / full.double().square().sum().clamp_min(1e-30)).item()
        sl = (p1.double() @ full.double()) / (p1.double() @ p1.double())
        row["diag"]["r2_F1_vs_polon_on_logh"] = (1.0 - (full.double() - sl * p1.double()).square().sum() / full.double().square().sum().clamp_min(1e-30)).item()
        row["diag"]["F1_vs_polon_slope_logh"] = sl.item()
        # ---- estimability of the fixed-point multiplier at the algorithm's member
        Ual, lal, zal, _ = topk(Cp, a_alg)
        g_al = row["starts"]["theta"]["traj"][0]
        gal = path(a_alg, math.log(zal) - lal.log(), Ual, fit, None, False, g_al["n_g"])[0][-1][1]
        wal = gal.exp() - 1.0
        se = (0.5 * a_alg).exp()
        sc2 = se.unsqueeze(1) * se.unsqueeze(0)
        av_d, bv_d = Dense(Ca * sc2, Cb * sc2).ab(Ual, 1.0, wal)
        ok = (av_d > 0) & (bv_d > 0)
        v_ex = torch.where(ok, (bv_d.clamp_min(1e-30) / av_d.clamp_min(1e-30)).log(), torch.zeros_like(av_d))
        v_ex = v_ex - v_ex[ok].mean()
        us = [u for u in range(1, t + 1) if u % NS < 4][-2 * a.noise_pairs:]
        Zw = torch.stack([rows[u - 1].float() / math.sqrt(r) for u in us]) * ((tau * D).rsqrt() * se)
        om = torch.ones(len(us), device=dev)
        ap_, bp_ = [], []
        for i in range(len(us) // 2):
            aa, bb = Rows(Zw, om, [(2 * i, 2 * i + 1)]).ab(Ual, 1.0, wal)
            ap_.append(aa)
            bp_.append(bb)
        ap_, bp_ = torch.stack(ap_).double(), torch.stack(bp_).double()
        am_, bm_ = ap_.mean(0), bp_.mean(0)
        good = ok & (am_ > 0) & (bm_ > 0)
        rel = (bp_ / bm_.clamp_min(1e-300) - ap_ / am_.clamp_min(1e-300))[:, good]
        Nj = rel.var(0)
        v_hat = (bm_.clamp_min(1e-300) / am_.clamp_min(1e-300)).log()
        v_hat = v_hat - v_hat[good].mean()
        S2 = v_ex[good].double().var().item()
        # the part of the exact multiplier that the three linear directions do not carry
        Xg = torch.stack([p1, p2, p3], 1).double()[good]
        solv = torch.linalg.lstsq(Xg, v_ex[good].double().unsqueeze(1)).solution.squeeze(1)
        v_left = v_ex[good].double() - Xg @ solv
        P = ap_.shape[0]
        cc = lambda x, y: torch.corrcoef(torch.stack([x, y]))[0, 1].item()
        row["noise"] = dict(pairs=P, S2=S2, S2_leftover=v_left.var().item(), N_mean=Nj.mean().item(), N_median=Nj.median().item(),
                            pairs_for_R2_half=Nj.mean().item() / S2, pairs_for_R2_half_median_noise=Nj.median().item() / S2,
                            pairs_for_R2_half_leftover=Nj.mean().item() / max(v_left.var().item(), 1e-30),
                            corr_est_exact=cc(v_hat[good], v_ex[good].double()),
                            corr_est_exact_leftover=cc(v_hat[good] - Xg @ torch.linalg.lstsq(Xg, v_hat[good].unsqueeze(1)).solution.squeeze(1), v_left),
                            corr_exact_with_F1_minus_alg=cc(v_ex[good].double(), rho[good].double()),
                            negative_b_share=(bm_ <= 0).double().mean().item())
        del Zw
        if a.sketch_study:
            Calg = Cp * sc2
            trC, frC = Calg.diagonal().sum().double(), Calg.double().square().sum()
            dn = Dense(Ca * sc2, Cb * sc2)

            def wsolve(Ub):
                """Level + per-direction weights of a FIXED basis by the scale-closed normal equations on the fit pair
                (metric_conditions.solve_weights): the same rule for every basis compared here."""
                w0, w = mc.solve_weights(dn.frame(Ub))
                w0 = float(w0)
                return (a_alg, w0, Ub, torch.diag(w.float().clamp_min(-(1.0 - 1e-4) * w0)))

            row["alg_exact_solved_weights"] = S(wsolve(Ual))
            Uw = sim.U / se.unsqueeze(1)                       # polon's sketched basis carried to D_alg's coordinates (warm start)
            n_g0 = row["starts"]["theta"]["traj"][0]["n_g"]
            row["sketch"] = []
            for pp in (16, 64, 256):
                if k + pp > d:
                    continue
                Gs = torch.randn(d, pp, generator=gen, device=dev)
                Om0 = torch.linalg.qr(torch.cat([Uw, Gs], 1)).Q
                for passes in (1, 2, 3):
                    Om = Om0
                    for _ in range(passes - 1):
                        Om = torch.linalg.qr(Calg @ Om).Q
                    Ysk = (Calg @ Om).double()
                    B = Om.double().T @ Ysk
                    B = 0.5 * (B + B.T)
                    B.diagonal().add_(1e-9 * B.diagonal().mean())
                    Lc = torch.linalg.cholesky(B)
                    Fm = torch.linalg.solve_triangular(Lc, Ysk.T, upper=False).T
                    Uf, Sf, _ = torch.linalg.svd(Fm, full_matrices=False)
                    Usk, lsk = Uf[:, :k].float().contiguous(), Sf[:k].square()
                    zs = ((frC - lsk.square().sum()) / (trC - lsk.sum())).item()
                    g0s = (math.log(zs) - lsk.log()).float()
                    gs = path(a_alg, g0s, Usk, fit, None, False, n_g0)[0][-1][1]
                    rec = dict(p=pp, passes=passes, overlap_exact=((Ual.T @ Usk).square().sum() / k).item(),
                               score_fit_weights=S(wsolve(Usk)), score_cv_weights=S(mem_of(a_alg, Usk, gs)),
                               score_own_weights=S(mem_of(a_alg, Usk, g0s)))
                    row["sketch"].append(rec)
                    print(f"  step {t} sketch p {pp:3d} passes {passes}: overlap with exact top-{k} {rec['overlap_exact']:.3f}  score {rec['score_fit_weights']:.4f} "
                          f"(its own weights and level {rec['score_own_weights']:.4f})", flush=True)
            row["sketch_polon_overlap_exact_at_D0"] = ((Vk.T @ sim.U).square().sum() / k).item()
            # polon's ACTUAL sketch state (U, K written at its last refresh from the streamed sketch of streams 0..pfit-1),
            # kept as the optimizer keeps it (U fixed in whitened coordinates) under the one-direction diagonal
            gk = -sim.K.log()
            gks = path(a_alg, gk, sim.U, fit, None, False, n_g0)[0][-1][1]
            row["polon_sketch_state"] = dict(
                at_D0_own_K=row["polon4"], at_Dalg_own_K=S(mem_of(a_alg, sim.U, gk)), at_Dalg_fit_weights=S(wsolve(sim.U)),
                at_Dalg_cv_weights=S(mem_of(a_alg, sim.U, gks)), at_Dalg_requantized=S(wsolve(torch.linalg.qr(Uw).Q)),
                at_D0_fit_weights=S(mem_of(zero, sim.U, path(zero, gk, sim.U, fit, None, False, n_g0)[0][-1][1])),
                overlap_exact_at_Dalg=((Ual.T @ torch.linalg.qr(Uw).Q).square().sum() / k).item(),
                overlap_exact_at_D0=row["sketch_polon_overlap_exact_at_D0"])
            print(f"  step {t} polon's sketch state: at D0 own K {row['polon4']:.4f}; under the one-direction diagonal, own K "
                  f"{row['polon_sketch_state']['at_Dalg_own_K']:.4f}, weights refit {row['polon_sketch_state']['at_Dalg_fit_weights']:.4f}; "
                  f"overlap with exact top-{k}: at D0 {row['sketch_polon_overlap_exact_at_D0']:.3f}, at D_alg {row['polon_sketch_state']['overlap_exact_at_Dalg']:.3f}", flush=True)
            del Calg
        # ---- save
        torch.save(dict(side=a.side, step=t, tau=tau.item(), D0=D.cpu(), delta_t=a.delta_t,
                        F1=dict(D=(D * (-aF).exp()).cpu(), U=UF.cpu(), K=(-gF).exp().cpu(), w=1.0, a=aF.cpu(), start=nmF, score=sF,
                                note="X = D^-1/2 (w (I - U Uᵀ) + U diag(1/K) Uᵀ) D^-1/2 in units of T / tau; U = top-k of pooled streams 0-3 at D"),
                        F0=dict(D_diag_part=(D * (-a_c).exp()).cpu(), a=a_c.cpu(), G=G_c.cpu(), score=row["F0"],
                                note="X = D0^-1/2 E^1/2 (I + G Gᵀ)^-1 E^1/2 D0^-1/2, e = exp(a)"),
                        alg=dict(theta=theta, D=(D * (-a_alg).exp()).cpu(), U=Ual.cpu(), K=(-gal).exp().cpu(), w=1.0, p1_logh=p1.cpu()),
                        polon=dict(U=Vk.cpu(), lam=lk.cpu(), z=z)),
                   os.path.join(a.save_dir, f"{a.side}_step{t}" + ("" if a.pfit == 4 else f"_p{a.pfit}") + ".pt"))
        row["s"] = time.time() - ts
        out["rows"].append(row)
        dj = row["dirs"]
        fm = lambda v: "   - " if v is None else f"{v:.3f}"
        print(f"## {a.side} step {t}: polon (0-2) {fm(dj['polon3'])} polon4 {row['polon4']:.3f} | polon+level {fm(dj['polon_level'])} | algorithm d1_nm {fm(dj['d1_nm'])} "
              f"(its member here {row['alg_member']:.3f}) | F1 {row['F1']:.3f} (start {nmF}, round {rF}, spread over starts {row['F1_start_spread']:.3f}) | F0 {row['F0']:.3f} | "
              f"alg - F1 {('%+.3f' % (dj['d1_nm'] - row['F1'])) if dj['d1_nm'] is not None else '-'} | F1 - F0 {row['F1'] - row['F0']:+.3f} | "
              f"F1 vs alg diagonal log-std {row['diag']['logstd_F1_vs_alg']:.3f}, R² on (log h, loading, raw) {row['diag']['r2_all3'][0]:.2f} | "
              f"pairs for R²=1/2 of the multiplier {row['noise']['pairs_for_R2_half']:.0f} (leftover part {row['noise']['pairs_for_R2_half_leftover']:.0f}) [{row['s']:.0f}s]",
              flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)

    for t in range(1, steps[-1] + 1):
        Z = rows[t - 1].float() / math.sqrt(r)
        s = t % NS
        T[s].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if s < a.pfit:
            sim.observe(Z, cb ** (t - last_obs))
            last_obs = t
            seen = seen or bool(Z.abs().max() > 0)
        if due(t, every, warm) and seen:
            sim.refresh(raws[t - 1], t, T[0], 1.0, False)
        if t in steps:
            process(t)
    out["total_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"FAMILY_FLOOR_OK {a.side} rows {len(out['rows'])} of {len(steps)} total {out['total_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

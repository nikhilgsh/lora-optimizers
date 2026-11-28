"""Ceiling of the "diagonal + rank-k" metric family under J_T when diagonal and low-rank part are optimized JOINTLY.

Reference: the dense d-side metric of lowrank_dense_ref, rebuilt from captured early-training rows exactly as
scripts/diag/dmm_replay.py does (Z = rows_t / sqrt(r); on sketch steps Td <- b Td + (1 - b) ZᵀZ, b = β₂^stride;
T = Td / τ + δ I, τ = max diag Td). Everything is done in the coordinates of polon's diagonal D = diag(T):
C = D^-1/2 T D^-1/2 (unit diagonal). The family is closed under that congruence and J_T is invariant to it.

Objective (lora_playground.metric_oracle.surrogate_jt): J_T(Q̂; T) = 1 - tr(A) / sqrt(d tr(A²)), A = T^1/2 Q̂^-1 T^1/2.
Family member, in C coordinates: Q = E^-1/2 (I + G Gᵀ) E^-1/2, e = diag E > 0 (d), G (d, k) free: every
"positive diagonal + PSD rank-k" matrix, SPD for all parameter values. With Ĉ = E^1/2 C E^1/2, N = Ĉ G, R = (I + GᵀG)^-1:
  Y = Ĉ - N R Gᵀ = Ĉ (I + GGᵀ)^-1,   tr(A) = tr Y,   tr(A²) = Σ_ij Y_ij Y_ji          (two d x d x k products)
(--check_canon compares this trace form with surrogate_jt on the small sides.)

Per side and step, k = 256 (and 512, 1024 on the wide sides):
  diag_opt   best diagonal alone (L-BFGS on log e)
  polon1 / polonz   exact top-k eigenpairs of C, complement at level 1 / at its best level z = S2 / S1
  mm         6 exact MM iterations on the diagonal (dmm_replay.exact_block = dgrad_fixedpoint --mm), top-k + best level
  joint      L-BFGS on (log e, G) from starts: polon (polonz), mm, fa (top-k of T itself, unwhitened, diagonal =
             residual diagonal), plain (top-k of T, complement at its best level: diagonal = 1), fac (the same as fa
             on C), rand (e = 1, G Gaussian). For k > 256 the starts are polon, mm, fa and "k256": the k = 256 joint
             diagonal with exact top-k + best level at that diagonal. The best start is then refined by up to
             --rounds rounds of (exact top-k + best level at its diagonal, L-BFGS again). --polish64 continues it in
             fp64 (reference check of the fp32 stall).
  structure  of the best joint optimum vs polonz: log-ratio of the diagonal parts (both metrics scaled to
             tr(Q^-1 C) = d), subspace overlap ‖U_pᵀ U_j‖_F² / k of the rank-k column spaces in C coordinates, and
             J of "joint diagonal, exact top-k + best level recomputed at it" (topk_at_joint_diag).
  transfer   each metric fitted at step s scored against the dense reference of every later step s': "frozen" (the
             metric as a matrix) and "live" (its diagonal multiplier and whitened low-rank part re-applied on the
             later step's diag T, which is how the optimizer carries U, K between refreshes).

PREDICTION (written before running): on the wide B sides (d = 8192, k = 256) the joint optimum improves on the 6-step
MM by < 0.02 in J_T: for a fixed diagonal the best rank-k part is expected to be the exact top-k of the whitened
matrix, so the family's only freedom beyond MM is a non-local diagonal, and the leftover after 256 directions has too
many comparable eigenvalues for any diagonal to flatten. On the d = 512 sides (k = d / 2) the gain is expected to be
< 0.01 because MM already sits at .03. The run tests this; a larger gain refutes it.

    python scripts/diag/joint_family_ceiling.py --side 3.up_proj.B --out results/joint_family_ceiling/3.up_proj.B.json
"""
import argparse
import json
import math
import os
import time

import torch

ROWS = "/mnt/ceph/users/nghosh/dside_kl_fit/early_rows_b16"


def dense_c(Td, delta):
    """dmm_replay.dense_c (`_dense_refresh`): C = D^-1/2 (Td / τ + δ I) D^-1/2, unit diagonal; also returns D."""
    dg = Td.diagonal()
    tau = dg.amax()
    D = dg / tau + delta
    isq = D.rsqrt()
    C = (Td / tau) * isq.unsqueeze(1) * isq.unsqueeze(0)
    C = 0.5 * (C + C.T)
    C.diagonal().fill_(1.0)
    return C, D


def replay(side, rows_dir, steps, dev):
    f = torch.load(os.path.join(rows_dir, f"rows_{side}.pt"), map_location="cpu", weights_only=False)
    rows, st = f["rows"], f["steps"].tolist()
    n, r, d = rows.shape
    assert st == list(range(1, n + 1)), st[:3]
    stride = f["sketch_stride"]
    b = f["curvature_beta"] ** stride
    delta = f["delta"] if f.get("rdinv_delta") is None else f["rdinv_delta"]
    Td = torch.zeros(d, d, device=dev)
    out = {}
    for t in range(1, max(steps) + 1):
        if t % stride == 0:
            Z = rows[t - 1].to(dev).float() / math.sqrt(r)
            Td.mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
        if t in steps:
            out[t] = dense_c(Td, delta)
    return out, dict(d=d, r=r, rank=f["rank"], delta=delta, beta=f["curvature_beta"], stride=stride, name=f["name"])


def jt(C, S, a, G):
    """J_T of Q = E^-1/2 (I + G Gᵀ) E^-1/2 (e = exp(a)) against C; S = C∘C. Returns (J, tr(A)).
    With G the matrix Y = Ĉ (I + GGᵀ)^-1 = Ĉ - (Ĉ G) R Gᵀ is formed explicitly (tr(A) = tr Y, tr(A²) = Σ Y∘Yᵀ): the
    three-trace form eᵀSe - 2 tr(R NᵀN) + tr((R GᵀN)²) cancels ‖Ĉ‖_F² against itself and in fp32 is too noisy for a
    line search once the top eigenvalues are ~1e3 times the leftover."""
    d = C.shape[0]
    e = a.exp()
    if G is None or G.shape[1] == 0:
        t1, t2 = e.sum(), e @ (S @ e)
    else:
        se = (0.5 * a).exp()
        Ch = C * se.unsqueeze(1) * se.unsqueeze(0)
        Lc = torch.linalg.cholesky(torch.eye(G.shape[1], dtype=G.dtype, device=G.device) + G.T @ G)
        Y = Ch - (Ch @ G) @ torch.cholesky_solve(G.T, Lc)
        t1, t2 = Y.diagonal().sum(), (Y * Y.T).sum()
    return 1.0 - t1 / (d * t2).sqrt(), t1


def jt64(C64, S64, a, G):
    with torch.no_grad():
        return jt(C64, S64, a.double(), None if G is None else G.double())[0].item()


def canon_jt(C, a, G):
    """surrogate_jt on the same member (fp64, small sides): Q = E^-1/2 (I + GGᵀ) E^-1/2 = ds (I + U (K - 1) Uᵀ) ds."""
    from lora_playground.metric_oracle import surrogate_jt
    U, s, _ = torch.linalg.svd(G.double(), full_matrices=False)
    return surrogate_jt(C.double(), (-0.5 * a.double()).exp(), U, 1.0 + s.square())


def optimize(C, S, a0, G0, iters, tol=1e-7, chunk=25):
    """L-BFGS (strong Wolfe) on (a, G); restarts its memory every `chunk` iterations; stops when a chunk gains < tol."""
    a = a0.clone().requires_grad_(True)
    ps = [a]
    if G0 is not None:
        G = G0.contiguous().clone().requires_grad_(True)
        ps.append(G)
    else:
        G = None
    hist, n_eval = [jt(C, S, a, G)[0].item()], 0
    done = 0
    while done < iters:
        opt = torch.optim.LBFGS(ps, lr=1.0, max_iter=chunk, max_eval=chunk * 2, history_size=20,
                                tolerance_grad=0.0, tolerance_change=0.0, line_search_fn="strong_wolfe")

        def closure():
            nonlocal n_eval
            opt.zero_grad()
            j = jt(C, S, a, G)[0]
            j.backward()
            n_eval += 1
            return j

        opt.step(closure)
        done += chunk
        with torch.no_grad():
            a.sub_(a.mean())
            hist.append(jt(C, S, a, G)[0].item())
        if not math.isfinite(hist[-1]) or hist[-2] - hist[-1] < tol:
            break
    return a.detach(), None if G is None else G.detach(), hist, n_eval


def eig_desc(M, dt):
    lam, V = torch.linalg.eigh(M.to(dt))
    return lam.flip(0), V.flip(1)


def topk_member(lam, V, k, level=True):
    """Exact top-k of a whitened matrix with the complement at its best level z = S2 / S1 (or at 1): returns
    (G in the whitened coordinates, z, L = J_T of that member by the closed form)."""
    d = lam.numel()
    lb = lam[k:].clamp_min(0)
    S1, S2 = lb.sum(), lb.square().sum()
    z = (S2 / S1) if level else torch.ones((), dtype=lam.dtype, device=lam.device)
    G = V[:, :k] * (lam[:k] / z - 1.0).clamp_min(0).sqrt()
    L = 1 - math.sqrt((k + (S1 * S1 / S2).item()) / d) if level else 1 - ((k + S1) / (d * (k + S2)).sqrt()).item()
    return G.float(), z.item(), L


def mm_iterate(C, k, iters, dt):
    """dmm_replay.exact_block: m <- m (q + z² l) / (z (h + z l)), log-mean recentred. Returns (m, lam, V, trajectory)
    with lam, V the eigenpairs at the final m."""
    d = C.shape[0]
    Cd = C.to(dt)
    m = torch.ones(d, dtype=dt, device=C.device)
    traj = []
    for it in range(iters + 1):
        mi = m.rsqrt()
        lam, V = torch.linalg.eigh(Cd * mi.unsqueeze(1) * mi.unsqueeze(0))
        lb = lam[:-k].clamp_min(0)
        S1, S2 = lb.sum(), lb.square().sum()
        z = S2 / S1
        traj.append(1 - math.sqrt((k + (S1 * S1 / S2).item()) / d))
        if it == iters:
            break
        Vb2 = V[:, :-k].square()
        h, q, l = Vb2 @ lb, Vb2 @ lb.square(), V[:, -k:].square().sum(1)
        del Vb2, V
        m = m * (q + z * z * l) / (z * (h + z * l))
        m = m / m.log().mean().exp()
    return m, lam.flip(0), V.flip(1), traj


def col_space(a, G):
    """Orthonormal basis of the rank-k column space of Q = E^-1 + (E^-1/2 G)(E^-1/2 G)ᵀ, in C coordinates."""
    return torch.linalg.qr((-0.5 * a).exp().unsqueeze(1) * G).Q


def diag_part(C, S, a, G):
    """log of the diagonal part of Q scaled so that tr(Q^-1 C) = d."""
    with torch.no_grad():
        t1 = jt(C, S, a, G)[1]
    return (t1 / C.shape[0]).log() - a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--steps", default="64,200,300")
    ap.add_argument("--score_steps", default="210,250", help="extra steps: reference only, for the transfer scores")
    ap.add_argument("--ks", default="auto", help="comma list; auto = 256 (+512,1024 when d >= 2048)")
    ap.add_argument("--mm_iters", type=int, default=6)
    ap.add_argument("--iters", type=int, default=400, help="max L-BFGS iterations per start")
    ap.add_argument("--tol", type=float, default=2e-5, help="stop a start when 25 iterations gain less than this")
    ap.add_argument("--starts", default="polon,mm,fa,plain,fac,rand")
    ap.add_argument("--starts_hi", default="polon,mm,k256,fa", help="starts for k > the first k")
    ap.add_argument("--rounds", type=int, default=3, help="refinement rounds on the best start (see the code)")
    ap.add_argument("--polish64", type=int, default=0, help="reference check: continue the best joint optimum (first k) "
                    "with this many fp64 L-BFGS iterations; reported beside the fp32 optimum, which stalls on fp32 noise")
    ap.add_argument("--check_canon", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(a.device)
    t0 = time.time()
    steps = sorted(int(x) for x in a.steps.split(","))
    score_only = sorted(int(x) for x in a.score_steps.split(",") if x.strip() and int(x) not in steps)
    refs, meta = replay(a.side, a.rows, steps + score_only, dev)
    d = meta["d"]
    ks = [256] + ([512, 1024] if d >= 2048 else []) if a.ks == "auto" else [int(x) for x in a.ks.split(",")]
    edt = torch.float64 if d <= 2048 else torch.float32          # eigh precision, as dmm_replay --exact_dtype auto
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    out = dict(side=a.side, **meta, ks=ks, steps=steps, load_s=time.time() - t0, rows=[], transfer=[],
               device=torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu")
    zero = torch.zeros(d, device=dev)
    fits = {}                                                     # (step, k, name) -> (a, G) in that step's C coords

    def transfer(step, C64, S64, D):
        """Metrics fitted at earlier steps scored against this step's reference."""
        for (s0, k, nm), (af, Gf) in list(fits.items()):
            if s0 >= step:
                continue
            fro = jt64(C64, S64, af + (D / refs[s0][1]).log(), Gf)   # the same matrix in T coordinates
            live = jt64(C64, S64, af, Gf)                         # multiplier and whitened low-rank part on the new diag T
            out["transfer"].append(dict(fit=s0, score=step, k=k, name=nm, frozen=fro, live=live))
        for s0 in steps:                                          # the dense reference of s0 itself, frozen (fp64 solve)
            if s0 >= step:
                continue
            C0, D0 = refs[s0]
            sc = (D0 / D).sqrt().double()
            X = torch.cholesky_solve(C64, torch.linalg.cholesky(C0.double() * sc.unsqueeze(1) * sc.unsqueeze(0)))
            jd = (1.0 - X.diagonal().sum() / (d * (X * X.T).sum()).sqrt()).item()
            out["transfer"].append(dict(fit=s0, score=step, k=d, name="dense", frozen=jd, live=None))
            del X
    for step in sorted(steps + score_only):
        ts = time.time()
        C, D = refs[step]
        S = C.square()
        C64 = C.double()
        S64 = C64.square()
        if step in score_only:
            transfer(step, C64, S64, D)
            out.setdefault("score_only", {})[step] = dict(J_diag1=jt64(C64, S64, zero, None))
            del C64, S64, S
            continue
        row = dict(step=step, k={})
        f64err = 0.0

        def final(name, k, av, Gv, j32=None):
            nonlocal f64err
            j = jt64(C64, S64, av, Gv)
            if j32 is not None:
                f64err = max(f64err, abs(j - j32))
            fits[(step, k, name)] = (av, Gv)
            return j

        # best diagonal alone
        ad, _, hd, _ = optimize(C, S, zero, None, 400, tol=1e-8)
        row["J_diag1"] = jt64(C64, S64, zero, None)
        row["J_diag_opt"] = final("diag_opt", 0, ad, None, hd[-1])
        row["diag_opt_logstd"] = ad.std().item()
        lamC, VC = eig_desc(C, edt)
        row["lam_max"], row["eigh_dtype"] = lamC[0].item(), str(edt).split(".")[-1]
        # T itself (unwhitened): T = D^1/2 C D^1/2
        sD = D.sqrt()
        lamT, VT = eig_desc(C * sD.unsqueeze(1) * sD.unsqueeze(0), edt)
        k0 = ks[0]
        for k in ks:
            rk = {}
            Gp1, _, L1 = topk_member(lamC, VC, k, level=False)
            Gpz, zp, Lz = topk_member(lamC, VC, k)
            rk["polon1"], rk["polonz"] = final("polon1", k, zero, Gp1), final("polonz", k, zero, Gpz)
            rk["polon1_closed"], rk["polonz_closed"], rk["polon_z"] = L1, Lz, zp
            starts = {}
            names = (a.starts if k == k0 else a.starts_hi).split(",")
            if "polon" in names:
                starts["polon"] = (zero, Gpz)
            if True:
                m, lamM, VM, traj = mm_iterate(C, k, a.mm_iters, edt)
                Gm, zm, Lm = topk_member(lamM, VM, k)
                am = -m.log().float()
                rk["mm"], rk["mm_closed"], rk["mm_traj"] = final("mm", k, am, Gm), Lm, traj
                rk["mm_logstd"] = am.std().item()
                if "mm" in names:
                    starts["mm"] = (am, Gm)
                del VM
            if "k256" in names and k != k0:
                aj = fits[(step, k0, "joint")][0]
                sj = (0.5 * aj).exp()
                lj, Vj = eig_desc(C * sj.unsqueeze(1) * sj.unsqueeze(0), edt)
                starts["k256"] = (aj, topk_member(lj, Vj, k)[0])
                del Vj
            if "fa" in names:                                     # T ≈ Ψ + V Λ Vᵀ, Ψ = residual diagonal of T
                B = (VT[:, :k] * lamT[:k].clamp_min(0).sqrt()).float()
                psi = (D - B.square().sum(1)).clamp_min(1e-6 * D)
                starts["fa"] = ((D / psi).log(), B * psi.rsqrt().unsqueeze(1))
            if "plain" in names:                                  # T ≈ z (I - V Vᵀ) + V Λ Vᵀ: diagonal = 1 in T coords
                Gt, zt, _ = topk_member(lamT, VT, k)
                starts["plain"] = (D.log(), Gt)
            if "fac" in names:                                    # the same residual-diagonal start on C
                B = (VC[:, :k] * lamC[:k].clamp_min(0).sqrt()).float()
                psi = (1.0 - B.square().sum(1)).clamp_min(1e-6)
                starts["fac"] = (-psi.log(), B * psi.rsqrt().unsqueeze(1))
            if "rand" in names:
                starts["rand"] = (zero, torch.randn(d, k, generator=gen, device=dev) / math.sqrt(d))
            rk["starts"] = {}
            best = None
            for nm, (a0, G0) in starts.items():
                tt = time.time()
                a0 = a0.float() - a0.float().mean()
                j0 = jt64(C64, S64, a0, G0)
                af, Gf, hist, nev = optimize(C, S, a0, G0.float(), a.iters, tol=a.tol)
                jf = jt64(C64, S64, af, Gf)
                f64err = max(f64err, abs(jf - hist[-1]))
                rk["starts"][nm] = dict(J0=j0, J=jf, evals=nev, chunks=len(hist) - 1, last_gain=hist[-2] - hist[-1],
                                        s=time.time() - tt)
                if a.check_canon and d <= 2048:
                    rk["starts"][nm]["J_canon"] = canon_jt(C, af, Gf)
                print(f"  step {step} k {k} start {nm:6s} J0 {j0:.4f} -> {jf:.4f}  ({nev} evals, {time.time() - tt:.1f}s,"
                      f" last chunk gain {hist[-2] - hist[-1]:.1e})", flush=True)
                if best is None or jf < best[0]:
                    best = (jf, nm, af, Gf)
            jb, nb, ab, Gb = best
            # refinement rounds: exact top-k + best level at the current joint diagonal, then L-BFGS again
            rk["joint_first_pass"], rk["rounds"] = jb, []
            for rd in range(a.rounds):
                sj = (0.5 * ab).exp()
                lj, Vj = eig_desc(C * sj.unsqueeze(1) * sj.unsqueeze(0), edt)
                Gr = topk_member(lj, Vj, k)[0]
                del Vj
                jr = jt64(C64, S64, ab, Gr)
                af, Gf, hist, nev = optimize(C, S, ab, Gr, a.iters, tol=a.tol)
                jf = jt64(C64, S64, af, Gf)
                rk["rounds"].append(dict(J_in=jb, J_topk=jr, J=jf, evals=nev))
                print(f"  step {step} k {k} round {rd}: joint {jb:.4f}, exact top-k at its diagonal {jr:.4f}, re-optimized {jf:.4f}"
                      f" ({nev} evals)", flush=True)
                gain = jb - jf
                if jf < jb:
                    jb, ab, Gb = jf, af, Gf
                if gain < 1e-4:
                    break
            if a.polish64 and k == k0:
                tt = time.time()
                a6, G6, h6, ne6 = optimize(C64, S64, ab.double(), Gb.double(), a.polish64, tol=1e-7)
                rk["polish64"] = dict(J_before=h6[0], J=h6[-1], evals=ne6, chunks=len(h6) - 1, hist=h6, s=time.time() - tt,
                                      move_a_std=(a6 - ab.double()).std().item())
                print(f"  step {step} k {k} fp64 polish of the best start ({nb}): {h6[0]:.5f} -> {h6[-1]:.5f} "
                      f"({ne6} evals, {len(h6) - 1} chunks of 25, last chunk gain {h6[-2] - h6[-1]:.1e}, {time.time() - tt:.0f}s)", flush=True)
                del a6, G6
            fits[(step, k, "joint")] = (ab, Gb)
            js = [v["J"] for v in rk["starts"].values()]
            rk.update(joint=jb, joint_start=nb, start_spread=max(js) - min(js),
                      start_spread_excl_rand=(lambda x: max(x) - min(x))([v["J"] for n_, v in rk["starts"].items() if n_ != "rand"]))
            # structure of the joint optimum
            sj = (0.5 * ab).exp()
            lj, Vj = eig_desc(C * sj.unsqueeze(1) * sj.unsqueeze(0), edt)
            Gr, zr, Lr = topk_member(lj, Vj, k)
            rk["topk_at_joint_diag"] = jt64(C64, S64, ab, Gr)
            rk["topk_at_joint_diag_level1"] = jt64(C64, S64, ab, topk_member(lj, Vj, k, level=False)[0])
            Uj = col_space(ab, Gb)
            Up = VC[:, :k].float()
            rk["overlap_polon"] = ((Up.T @ Uj).square().sum() / k).item()
            rk["overlap_own_topk"] = ((Vj[:, :k].float().T @ torch.linalg.qr(Gb).Q).square().sum() / k).item()
            dp, dj = diag_part(C, S, zero, Gpz), diag_part(C, S, ab, Gb)
            lr_ = dj - dp
            lev = Up.square().sum(1)
            rk.update(diag_ratio_logmean=lr_.mean().item(), diag_ratio_logstd=lr_.std().item(),
                      diag_ratio_q=torch.quantile(lr_, torch.tensor([.01, .1, .5, .9, .99], device=dev)).exp().tolist(),
                      diag_ratio_corr_leverage=torch.corrcoef(torch.stack([lr_, lev]))[0, 1].item())
            if True:
                Um = col_space(am, Gm)
                rk["overlap_mm"] = ((Um.T @ Uj).square().sum() / k).item()
                rk["overlap_mm_polon"] = ((Um.T @ Up).square().sum() / k).item()
                lm_ = diag_part(C, S, am, Gm) - dp
                rk.update(mm_ratio_logmean=lm_.mean().item(), mm_ratio_logstd=lm_.std().item(),
                          joint_vs_mm_logstd=(dj - dp - lm_).std().item(),
                          joint_mm_corr=torch.corrcoef(torch.stack([lr_, lm_]))[0, 1].item())
                del Um
            del Vj, Uj
            row["k"][k] = rk
        row["fp32_vs_fp64_max"] = f64err
        row["s"] = time.time() - ts
        out["rows"].append(row)
        transfer(step, C64, S64, D)
        del C64, S64, S, VC, VT
        print(f"## {a.side} step {step}: J_diag1 {row['J_diag1']:.3f} diag_opt {row['J_diag_opt']:.3f} | "
              + " | ".join(f"k{k}: polon1 {r_['polon1']:.3f} polonz {r_['polonz']:.3f}"
                           + (f" mm {r_['mm']:.3f}" if "mm" in r_ else "")
                           + f" joint {r_['joint']:.3f} ({r_['joint_start']}, spread {r_['start_spread']:.3f})"
                           + f" topk@jointdiag {r_['topk_at_joint_diag']:.3f}" for k, r_ in row["k"].items())
              + f"  [{row['s']:.0f}s, fp32-fp64 {f64err:.1e}]", flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
    if a.check_canon and d <= 2048:
        dev_ = max(abs(v["J"] - v["J_canon"]) for r_ in out["rows"] for rk in r_["k"].values() for v in rk["starts"].values())
        (s0, s1), k = steps[-2:], ks[0]
        af, Gf = fits[(s0, k, "joint")]
        from lora_playground.metric_oracle import surrogate_jt
        C1, D1 = refs[s1]
        T1 = (C1 * D1.sqrt().unsqueeze(1) * D1.sqrt().unsqueeze(0)).double()          # the later reference itself
        U, sv, _ = torch.linalg.svd(Gf.double(), full_matrices=False)
        jc = surrogate_jt(T1, (refs[s0][1].double() / af.double().exp()).sqrt(), U, 1.0 + sv.square())
        jm = [t["frozen"] for t in out["transfer"] if (t["fit"], t["score"], t["k"], t["name"]) == (s0, s1, k, "joint")][0]
        out["canon_check"] = dict(max_dev_fits=dev_, transfer_frozen_canon=jc, transfer_frozen=jm)
        print(f"surrogate_jt check: fits max |ΔJ| {dev_:.1e}; frozen transfer {s0}->{s1} canon {jc:.4f} vs {jm:.4f}")
    for tr in out["transfer"]:
        if tr["fit"] == 200:
            print(f"transfer {tr['fit']}->{tr['score']} k{tr['k']} {tr['name']:8s} frozen {tr['frozen']:.3f} live "
                  + ("-" if tr["live"] is None else f"{tr['live']:.3f}"))
    out["total_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"JOINT_CEILING_OK {a.side} rows {len(out['rows'])} of {len(steps)} total {out['total_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

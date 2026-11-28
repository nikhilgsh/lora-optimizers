"""Is the "joint subspace" gain of scripts/diag/family_cross_optimum.py an artifact of its one-sided weights?

family_cross_optimum.py parametrizes the core as (I + G Gᵀ)^-1: every direction's weight sits at or BELOW the level
of the complement. Here the core is unconstrained in sign and still positive definite:
    Y = E^1/2 (I - Q Qᵀ + Q N Nᵀ Qᵀ) E^1/2,   Q = qr(G_q) (d x k orthonormal),  N (k x k) free
(any "level + rank-k symmetric" positive-definite core has this form; eigenvalues of N Nᵀ above 1 are directions
ABOVE the level). Same streams, target (undamped, ridge 1e-8), fit objective (cross form on {0, 1} | {2, 3}), score
(J× on streams 4, 5) and cross-validated stop as family_cross_optimum.py, whose functions are imported.

Per side at --step:
  con        the one-sided optimum again (starts polon, mm; selected by the fit objective), and how many of its
             directions sit at the boundary (s_i² < 1e-3: weight within 0.1% of the level)
  free       the unconstrained optimum (starts polon, mm, the one-sided optimum, bottom16, rand; selected by fit)
  cv_free    cross-validated stop (folds 0|1 -> 2|3 and the swap; refit from polon on the full fit pair)
  refit      exact top-k of the pooled matrix at the optimum's diagonal D*, full k x k core + level refitted by the
             same objective (D* and the subspace fixed), for D* of `free` and of `con`
  structure  overlap of span(Q) with the top-k at D*; eigenvalues of N Nᵀ above the level; residuals of Corollary 3
             (cross form, L-optimal scale) on the fit pair and on the scoring pair.

    python scripts/diag/family_free_weights.py --side 3.up_proj.B --out results/family_free_weights/3.up_proj.B.json
"""
import argparse
import json
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from family_cross_optimum import NS, ROWS, conditions, full_member, jx, jx64, optimize  # noqa: E402
from joint_family_ceiling import eig_desc, mm_iterate, topk_member  # noqa: E402


def free_member(a, Gq, N):
    Q = torch.linalg.qr(Gq).Q
    return a, 1.0, Q, N @ N.T - torch.eye(N.shape[0], dtype=N.dtype, device=N.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True)
    ap.add_argument("--rows", default=ROWS)
    ap.add_argument("--step", type=int, default=200)
    ap.add_argument("--iters", type=int, default=600)
    ap.add_argument("--tol", type=float, default=2e-5)
    ap.add_argument("--cv_chunks", type=int, default=30)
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
    rows = f["rows"]
    n, r, d = rows.shape
    k = max(min(f["rank"], d - f["oversample"]), 1)
    b = f["curvature_beta"] ** NS
    T = [torch.zeros(d, d, device=dev) for _ in range(NS)]
    for t in range(1, a.step + 1):
        Z = rows[t - 1].to(dev).float() / math.sqrt(r)
        T[t % NS].mul_(b).addmm_(Z.T, Z, alpha=1.0 - b)
    T4p = sum(T[:4]) / 4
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
    del T, T4p
    C464, C564 = C4.double(), C5.double()
    S = lambda mem: jx64(C464, C564, mem)
    fit, held = (Ca, Cb), (C4, C5)
    edt = torch.float64 if d <= 2048 else torch.float32
    cdt = torch.float64 if d <= 2048 else torch.float32
    zero = torch.zeros(d, device=dev)
    eye = torch.eye(k, device=dev)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    out = dict(side=a.side, d=d, k=k, step=a.step)
    lamC, VC = eig_desc(Cp, edt)
    lamC, VC = lamC.float(), VC.float()
    Vk, lk = VC[:, :k].contiguous(), lamC[:k]
    lb = lamC[k:].double().clamp_min(0)
    z = (lb.square().sum() / lb.sum()).item()
    Gp = topk_member(lamC, VC, k)[0].contiguous()
    m, lamM, VM, _ = mm_iterate(Cp, k, 6, edt)
    am = -m.log().float()
    am = am - am.mean()
    Gm = topk_member(lamM, VM, k)[0].contiguous()
    VMk, lMk = VM[:, :k].float().contiguous(), lamM[:k].float()
    lbm = lamM[k:].double().clamp_min(0)
    zm = (lbm.square().sum() / lbm.sum()).item()
    del VM
    out["topz"] = S((zero, 1.0, Vk, torch.diag(z / lk - 1.0)))

    def run_con(name, a0, G0_):
        av, Gv = a0.clone().requires_grad_(True), G0_.clone().requires_grad_(True)
        fn = lambda: full_member(av, Gv)
        hist, nev = optimize([av, Gv], fn, fit, held, a.iters, a.tol, centre=av)
        mem = tuple(x.detach() if torch.is_tensor(x) else x for x in fn())
        print(f"  con/{name:8s} fit {hist[0][0]:.4f} -> {hist[-1][0]:.4f} | score {hist[0][1]:.4f} -> {S(mem):.4f} ({nev} evals)", flush=True)
        return dict(fit=hist[-1][0], score=S(mem), evals=nev), mem, (av.detach(), Gv.detach())

    def run_free(name, a0, Q0, N0, free_a=True, free_q=True):
        av = a0.clone().requires_grad_(free_a)
        Gq = Q0.clone().requires_grad_(free_q)
        Nv = N0.clone().requires_grad_(True)
        fn = (lambda: free_member(av, Gq, Nv)) if free_q else (lambda: (av, 1.0, Gq, Nv @ Nv.T - eye))
        ps = ([av] if free_a else []) + ([Gq] if free_q else []) + [Nv]
        hist, nev = optimize(ps, fn, fit, held, a.iters, a.tol, centre=av if free_a else None)
        mem = tuple(x.detach() if torch.is_tensor(x) else x for x in fn())
        res = dict(fit0=hist[0][0], fit=hist[-1][0], score0=hist[0][1], score=S(mem), path_best=min(h[1] for h in hist), evals=nev)
        print(f"  free/{name:10s} fit {hist[0][0]:.4f} -> {hist[-1][0]:.4f} | score {hist[0][1]:.4f} -> {res['score']:.4f} ({nev} evals)", flush=True)
        return res, mem

    # ---- the one-sided optimum
    best = None
    out["con_starts"] = {}
    for nm, (a0, G0_) in (("polon", (zero, Gp)), ("mm", (am, Gm))):
        res, mem, pr = run_con(nm, a0, G0_)
        out["con_starts"][nm] = res
        if best is None or res["fit"] < best[0]["fit"]:
            best = (res, mem, pr)
    res_c, mem_c, (a_c, G_c) = best
    Uc, sc_, _ = torch.linalg.svd(G_c, full_matrices=False)
    out["con"] = dict(res_c, at_boundary_3=int((sc_.square() < 1e-3).sum()), at_boundary_2=int((sc_.square() < 1e-2).sum()),
                      K_quantiles=torch.quantile(1.0 + sc_.square(), torch.tensor([0., .05, .25, .5, .75, 1.], device=dev)).tolist())
    # ---- the unconstrained optimum
    k2 = 16
    Vb = torch.cat([VC[:, :k - k2], VC[:, d - k2:]], 1).contiguous()
    lbv = torch.cat([lamC[:k - k2], lamC[d - k2:]]).clamp_min(1e-12)
    starts = {"polon": (zero, Vk, torch.diag((z / lk).sqrt())),
              "mm": (am, VMk, torch.diag((zm / lMk).sqrt())),
              "con": (a_c, Uc.contiguous(), torch.diag((1.0 + sc_.square()).rsqrt())),
              "bottom16": (zero, Vb, torch.diag((z / lbv).clamp_max(1e4).sqrt())),
              "rand": (zero, torch.randn(d, k, generator=gen, device=dev) / math.sqrt(d), 0.9 * eye)}
    out["free_starts"] = {}
    best = None
    for nm, (a0, Q0, N0) in starts.items():
        res, mem = run_free(nm, a0 - a0.mean(), Q0, N0)
        out["free_starts"][nm] = res
        if math.isfinite(res["fit"]) and (best is None or res["fit"] < best[0]["fit"]):
            best = (res, mem, nm)
    res_u, mem_u, nm_u = best
    out["free"] = dict(res_u, start=nm_u)

    # ---- cross-validated stop (as family_cross_optimum.py)
    def path(a0, Q0, N0, fitpair, valpair, n_chunks, per=5):
        av, Gq, Nv = a0.clone().requires_grad_(True), Q0.clone().requires_grad_(True), N0.clone().requires_grad_(True)
        fn = lambda: free_member(av, Gq, Nv)
        opt = torch.optim.LBFGS([av, Gq, Nv], lr=1.0, max_iter=per, max_eval=per * 2, history_size=20, tolerance_grad=0.0,
                                tolerance_change=0.0, line_search_fn="strong_wolfe")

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
                vals.append(jx(*valpair, fn()).item())
        return vals, tuple(x.detach() if torch.is_tensor(x) else x for x in fn())

    vp = []
    for fitp, valp, Cst in (((Cs[0], Cs[1]), (Cs[2], Cs[3]), Ca), ((Cs[2], Cs[3]), (Cs[0], Cs[1]), Cb)):
        ls, Vs = eig_desc(Cst, edt)
        ls, Vs = ls.float(), Vs.float()
        lbs = ls[k:].double().clamp_min(0)
        zs = (lbs.square().sum() / lbs.sum()).item()
        vp.append(path(zero, Vs[:, :k].contiguous(), torch.diag((zs / ls[:k]).sqrt()), fitp, valp, a.cv_chunks)[0])
        del Vs
    mean = [0.5 * (x + y) for x, y in zip(*vp)]
    nstar = min(range(len(mean)), key=lambda i: mean[i])
    _, mem_cv = path(zero, Vk, torch.diag((z / lk).sqrt()), fit, held, nstar)
    out["cv_free"] = dict(nstar=nstar, val_path=mean, score=S(mem_cv))
    print(f"  cv_free: validation {mean[0]:.4f} -> {mean[nstar]:.4f} at chunk {nstar} (last {mean[-1]:.4f}); score {out['cv_free']['score']:.4f}", flush=True)
    del Cs

    # ---- structure and the refit at D*
    def describe(tag, mem):
        a_, _, Q_, M_ = mem
        se = (0.5 * a_).exp()
        lj, Vj = eig_desc(Cp * se.unsqueeze(1) * se.unsqueeze(0), edt)
        lj, Vj = lj.float(), Vj.float()
        Qo = torch.linalg.qr(Q_).Q
        cap = (Qo.T @ Vj).square().sum(0)
        ev = torch.linalg.eigvalsh(torch.linalg.qr(Q_).R @ M_ @ torch.linalg.qr(Q_).R.T)          # core - level on its span
        lbj = lj[k:].double().clamp_min(0)
        zj = (lbj.square().sum() / lbj.sum()).item()
        res, _ = run_free(f"refit@{tag}", a_, Vj[:, :k].contiguous(), torch.diag((zj / lj[:k]).sqrt()), free_a=False, free_q=False)
        o = dict(overlap_own_topk=(cap[:k].sum() / k).item(), captured_256_512=cap[k:2 * k].sum().item() / k if d >= 2 * k else None,
                 captured_bottom_k=cap[d - k:].sum().item() / k,
                 above_level=int((ev > 1e-3).sum()), above_level_2=int((ev > 1e-2).sum()), at_level=int((ev.abs() <= 1e-3).sum()),
                 core_minus_level_q=torch.quantile(ev, torch.tensor([0., .05, .25, .5, .75, .95, 1.], device=dev)).tolist(),
                 refit_topk_at_Dstar=res, conditions=dict(fit=conditions(Ca, Cb, mem, cdt), score=conditions(C4, C5, mem, cdt)),
                 diag_logstd=a_.std().item())
        del Vj
        return o

    out["structure_free"] = describe("free", mem_u)
    out["structure_cv_free"] = describe("cv_free", mem_cv)
    out["structure_con"] = describe("con", mem_c)
    out["total_s"] = time.time() - t0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    for tag in ("con", "free", "cv_free"):
        st = out["structure_" + tag]
        sc = out[tag]["score"]
        print(f"## {a.side} step {a.step} {tag:8s} score {sc:.4f} | overlap with top-{k} at its D* {st['overlap_own_topk']:.3f} | top-{k} + core/level refit at D* "
              f"{st['refit_topk_at_Dstar']['score']:.4f} | directions above level {st['above_level']} (>1e-2: {st['above_level_2']}), at level {st['at_level']} | "
              f"weights residual fit {st['conditions']['fit']['weights']:.3f} score {st['conditions']['score']['weights']:.3f} | "
              f"basis residual fit {st['conditions']['fit']['basis']:.3f}")
    print(f"   one-sided optimum: {out['con']['at_boundary_3']} of {k} directions at the boundary (s² < 1e-3), {out['con']['at_boundary_2']} with s² < 1e-2; "
          f"top-{k} own level {out['topz']:.4f}")
    print(f"FREE_WEIGHTS_OK {a.side} total {out['total_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

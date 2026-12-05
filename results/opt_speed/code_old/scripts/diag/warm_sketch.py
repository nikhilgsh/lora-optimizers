"""Steady state of polon's warm-started Nyström sketch on real truth spectra (lora_playground.warm_sketch).

Per side: population T_pop = s T_truth (merged two-pass truth, s aligning its trace with the real gradient-statistic
EMA), n_eff from the real 200-step statistic (gstats, Wishart Frobenius matching, truth noise removed), polon's
estimator simulated for --n_refresh refreshes with Gaussian rows at polon's per-update rate (stride 2, β = 0.99,
refresh every 200 steps, ℓ = k + p). Scored as geomT: T-weighted 1 - cos to the dense step with
Tref = ca T_pop + cb I on the real window momenta, step diagonal D = ca raw + cb ((ca, cb) from polon's D = ca q + cb).

    python scripts/diag/warm_sketch.py --side 3.q_proj.A --out results/warm_sketch/L3_q_proj_A.json [--levers]
"""
import argparse
import json
import math
import os
import sys
import time

import torch

from lora_playground.metric_oracle import cos_err, dense_step, lowrank_step, sym_pow
from lora_playground.warm_sketch import (WarmSketchSim, commutator, ema_neff, fa_form, gap_weighted, neff_frobenius, pick,
                                         probe_columns, refresh, sample_subspace, stationary_var, subspace_overlap)

F32 = torch.float32


def eig32(R):
    """eigh in fp32 (d = 8192 on a GPU), returned in R's dtype, descending."""
    lam, V = torch.linalg.eigh((0.5 * (R + R.T)).to(F32))
    return lam.flip(0).to(R.dtype), V.flip(1).to(R.dtype)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from head_block_score import truth  # noqa: E402

B = "/mnt/ceph/users/nghosh/dside_kl_fit/b16r8"
BETA, STRIDE, EVERY, P_PROD = 0.99, 2, 200, 16          # production flags (ckpt_step8000/meta.json command line)


def side_pays(paths, i, s):
    """Per-pass payloads restricted to this side's accumulator keys, and their merge (dside_kl_fit.merge semantics)."""
    keys = [f"{i}|{x}{s}{h}" for x in "HS" for h in "01"]
    pays = []
    for p in paths:
        full = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        pays.append(dict(meta=full["meta"], acc={k: full["acc"][k].float().clone() for k in keys}))
    meta = dict(pays[0]["meta"])
    meta["M"] = sum(p["meta"]["M"] for p in pays)
    merged = dict(meta=meta, acc={k: sum(p["acc"][k] for p in pays) for k in keys})
    return pays, merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", required=True, help="<layer>.<module>.<A|B>")
    ap.add_argument("--moms", default=f"{B}/moms8000_every10_live.pt")
    ap.add_argument("--acc", default=f"{B}/acc8000_p1.pt,{B}/acc8000_p2.pt")
    ap.add_argument("--gstats", default=f"{B}/gstats8000.pt")
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--n_refresh", type=int, default=14)
    ap.add_argument("--burn", type=int, default=5)
    ap.add_argument("--levers", action="store_true")
    ap.add_argument("--fa", default="", help="comma list of Ψ floors: also run the factor-analysis estimator "
                                            "(WarmSketchSim fa=True) at each floor")
    ap.add_argument("--dmm", action="store_true", help="also run the per-refresh MM diagonal estimator (dmm=True)")
    ap.add_argument("--only_dmm", action="store_true", help="skip levers / theory stages after the dmm stage")
    ap.add_argument("--lever_refresh", type=int, default=9)
    ap.add_argument("--lever_burn", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    dev, dt = torch.device(a.device), torch.float32
    L, mod, side = a.side.split(".")
    L = int(L)
    mm = torch.load(a.moms, map_location="cpu", weights_only=False, mmap=True)
    i = [j for j, nm in mm["names"].items() if nm == (L, mod)][0]
    f = mm["fixed"][(i, side)]
    D_real, q, U_real, K_real = (f[x].to(dev, dt) for x in ("D", "q", "U", "K"))
    d = q.numel()
    k = min(a.k, d // 2)
    ca, cb = torch.linalg.lstsq(torch.stack([q, torch.ones_like(q)], 1).double(),
                                D_real.double().unsqueeze(1)).solution.squeeze(1).tolist()
    win = sorted({o for o, _, _ in mm["moms"]})[1:]
    Ms = torch.stack([mm["moms"][(o, i, side)] for o in win]).to(dev, dt)
    live = mm["live"][(i, side)]

    # truth: two passes and the merge
    pays, merged = side_pays(a.acc.split(","), i, side)
    T1, T2 = (truth(p, i, side, "cpu")[0] for p in pays)
    Tm = truth(merged, i, side, "cpu")[0]
    gs = torch.load(a.gstats, map_location="cpu", weights_only=False, mmap=True)
    S_ema = gs["ema"][(i, side)].double()
    neff = {}
    for n in sorted(gs["mean_at"]):
        ne, _, _ = neff_frobenius(gs["mean_at"][n][(i, side)].double(), T1, T2, Tm)
        neff[f"mean{n}"] = ne
    ne_ema, s_scale, tshare = neff_frobenius(S_ema, T1, T2, Tm)
    neff["ema200"] = ne_ema
    n_w_every, _ = ema_neff(BETA, gs["n"])                  # every-step window EMA: effective steps
    nu = ne_ema / n_w_every                                   # rows-equivalent per step
    b = BETA ** STRIDE
    n_upd = EVERY // STRIDE
    a_prior = b ** n_upd
    nw_u, nf_u = ema_neff(b, n_upd)
    m_rows = max(1, round(nu))
    print(json.dumps(dict(side=a.side, d=d, k=k, s_scale=s_scale, truth_noise_share=tshare, neff=neff, nu=nu,
                          m_rows=m_rows, n_w=nw_u * nu, n_full=nf_u * nu, n_full_over_d=nf_u * nu / d)), flush=True)

    T_pop = (s_scale * Tm).to(dev, torch.float64)
    T_pop = 0.5 * (T_pop + T_pop.T)
    w, V = eig32(T_pop)
    Th = ((V * w.clamp_min(0).sqrt()) @ V.T).to(dt)
    eye = torch.eye(d, dtype=torch.float64, device=dev)
    Tref = (ca * T_pop + cb * eye).to(dt)
    ref = dense_step(Ms, sym_pow(Tref, -0.5))
    score = lambda Dd, U, K: cos_err(lowrank_step(Ms, Dd.sqrt(), U.to(dt), K.to(dt)), ref, Tref).mean().item()
    dpop = T_pop.diagonal()
    sp = dpop.rsqrt()
    R_pop = (T_pop * sp[:, None] * sp[None, :])
    D_pop = (ca * dpop + cb).to(dt)
    lam_pop, V_pop = eig32(R_pop)
    out = dict(side=a.side, d=d, k=k, ca=ca, cb=cb, s_scale=s_scale, neff=neff, nu=nu, m_rows=m_rows, b=b,
               n_upd=n_upd, a_prior=a_prior, n_w=nw_u * m_rows, n_full=nf_u * m_rows, scores={}, overlaps={})
    sc = out["scores"]
    Ut_pop, Kt_pop = pick(lam_pop, V_pop, k, "top")
    Uk_pop, Kk_pop = pick(lam_pop, V_pop, k, "kl")
    sc["pop_top"] = score(D_pop, Ut_pop, Kt_pop)
    sc["pop_kl"] = score(D_pop, Uk_pop, Kk_pop)
    sc["diag"] = score(D_pop, Ut_pop, torch.ones(k, device=dev))
    dsr = D_real.double().rsqrt()    # geomT's eigtop / eigkl (metric_oracle.eig_init), in-sample: polon's D,
    e_ = eig32(Tref.double() * dsr[:, None] * dsr[None, :])     # eigenpairs of D^-1/2 Tref D^-1/2
    for sel in ("top", "kl"):
        sc[f"eig{sel}_polonD"] = score(D_real, *pick(*e_, k, sel))
    sc["polon_real"] = score(D_real, U_real, K_real)
    # polon's real U against the truth's eigenspaces (in polon's q-whitened coordinates), and the truth's own noise
    sq = q.double().rsqrt()
    ov = out["overlaps"]
    Rq = lambda T_: (s_scale * T_.to(dev) * sq[:, None] * sq[None, :])
    tops = {}
    for nm, T_ in (("p1", T1), ("p2", T2), ("merged", Tm)):
        e_ = eig32(Rq(T_))
        tops[nm] = {sel: pick(*e_, k, sel)[0] for sel in ("top", "kl")}
    for sel in ("top", "kl"):
        for nm in ("p1", "p2", "merged"):
            ov[f"polon_vs_{nm}_{sel}"] = subspace_overlap(U_real.double(), tops[nm][sel])
        ov[f"p1_vs_p2_{sel}"] = subspace_overlap(tops["p1"][sel], tops["p2"][sel])
    if len(live) > 1:
        ov["polon_refresh_to_refresh"] = subspace_overlap(live[0][1].to(dev).double(), live[1][1].to(dev).double())
    # the real 200-step EMA estimate: exact top-k / KL-k and a one-shot (Gaussian probe) polon-form sketch of it
    Se = S_ema.to(dev)
    de = Se.diagonal()
    se = de.rsqrt()
    Re = Se * se[:, None] * se[None, :]
    De = (ca * de + cb).to(dt)
    e_ = eig32(Re)
    for sel in ("top", "kl"):
        Ux, Kx = pick(*e_, k, sel)
        sc[f"realema_{sel}"] = score(De, Ux, Kx)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    Om = probe_columns(d, k + P_PROD, gen, "gauss", torch.float64, dev)
    one = torch.ones(d, dtype=torch.float64, device=dev)
    Ux, Kx = refresh(Re @ Om, Om, one, one, k)
    sc["realema_oneshot"] = score(De, Ux, Kx)
    print(json.dumps({"stage": "static", **{kk: round(v, 4) for kk, v in sc.items()},
                      **{kk: round(v, 4) for kk, v in ov.items()}}), flush=True)

    def run(kk, p, select, n_upd_, n_ref, burn, comparators, fa=None, dmm=False):
        sim = WarmSketchSim(Th, kk, p, m_rows, b, n_upd_, gen, select=select, probe="rademacher",
                            track_full=comparators, fa=fa is not None, fa_floor=fa or 0.05, dmm=dmm)
        Ut_k = V_pop[:, :kk]
        traj = []
        for j in range(n_ref):
            Uprev = sim.U
            sim.step()
            Dm = (ca * sim.raw.double() * sim.mlt.double() + cb).to(dt)
            gw = commutator(sim.U.double(), R_pop)
            if fa is not None:       # step metric c_a (Ψ + Λ Λᵀ) + c_b I
                Dm_, Uf_, Kf_ = fa_form(sim.Psi.double(), sim.Lam.double(), ca, cb)
                e_now = score(Dm_.to(dt), Uf_, Kf_)
            else:
                e_now = score(Dm, sim.U, sim.K)
            traj.append(dict(err=e_now, ov_top=subspace_overlap(sim.U.double(), Ut_k), gw=gw,
                             ov_prev=subspace_overlap(sim.U.double(), Uprev.double()) if j else None,
                             K_mean=sim.K.mean().item(), **(sim.mm_log[-1] if dmm else {})))
        st = traj[burn:]
        res = dict(k=kk, p=p, select=select, n_upd=n_upd_, a=b ** n_upd_, traj=traj,
                   err=sum(t["err"] for t in st) / len(st), ov_top=sum(t["ov_top"] for t in st) / len(st),
                   gw=sum(t["gw"] for t in st) / len(st),
                   ov_prev=sum(t["ov_prev"] for t in st) / len(st))
        if comparators:      # exact and one-shot from the same simulated full EMA, at the last refresh
            Rf = sim.whitened_full().double()
            Dm = (ca * sim.raw.double() + cb).to(dt)
            e_ = eig32(Rf)
            for sel in ("top", "kl"):
                Ux, Kx = pick(*e_, kk, sel)
                res[f"noisy_{sel}"] = score(Dm, Ux, Kx)
                res[f"noisy_{sel}_ov_top"] = subspace_overlap(Ux, Ut_k)
                if sel == "top":
                    res["noisy_top_gw"] = commutator(Ux, R_pop)
            Om_ = probe_columns(d, kk + p, gen, "gauss", torch.float64, dev)
            Ux, Kx = refresh(Rf @ Om_, Om_, one, one, kk)
            res["oneshot"] = score(Dm, Ux, Kx)
            res["oneshot_ov_top"] = subspace_overlap(Ux, Ut_k)
        res["pop_top"] = score(D_pop, *pick(lam_pop, V_pop, kk, "top"))
        return res

    prod = run(k, P_PROD, "kl", n_upd, a.n_refresh, a.burn, True)
    out["prod"] = prod
    print(json.dumps({"stage": "prod", **{kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in prod.items()
                                          if kk != "traj"},
                      "traj_err": [round(t["err"], 4) for t in prod["traj"]],
                      "traj_ov": [round(t["ov_top"], 4) for t in prod["traj"]]}), flush=True)

    for fl in (float(x) for x in a.fa.split(",") if x):
        r = run(k, P_PROD, "kl", n_upd, a.n_refresh, a.burn, False, fa=fl)
        out.setdefault("fa", {})[str(fl)] = r
        print(json.dumps({"stage": "fa", "floor": fl, "err": round(r["err"], 4), "prod_err": round(prod["err"], 4),
                          "traj_err": [round(t["err"], 4) for t in r["traj"]]}), flush=True)

    if a.dmm:
        r = run(k, P_PROD, "kl", n_upd, a.n_refresh, a.burn, False, dmm=True)
        out["dmm"] = r
        print(json.dumps({"stage": "dmm", "err": round(r["err"], 4), "prod_err": round(prod["err"], 4),
                          "traj_err": [round(t["err"], 4) for t in r["traj"]],
                          "traj_z": [round(t.get("z", 0), 3) for t in r["traj"]],
                          "traj_step_std": [round(t.get("step_std", 0), 3) for t in r["traj"]],
                          "traj_clamped": [round(t.get("clamped", 0), 4) for t in r["traj"]]}), flush=True)
        if a.only_dmm:
            json.dump(out, open(a.out, "w"), indent=1)
            print("WARM_SKETCH_DMM_OK", flush=True)
            return

    # linearized theory at the production setting (population λ of R_pop, K_i = λ_i)
    warm, exact, c = stationary_var(lam_pop, k, a_prior, nw_u * m_rows)
    gth = torch.Generator(device=dev).manual_seed(a.seed + 1)
    th_err = []
    for _ in range(2):
        Us = sample_subspace(V_pop, k, warm, gth)
        Ks = ((Us.T @ R_pop) * Us.T).sum(1)
        th_err.append(score(D_pop, Us, Ks))
    out["theory"] = dict(sin2_warm=warm.sum().item() / k, sin2_exact_fullema=exact.clamp_max(1).sum().item() / k,
                         gw_warm=gap_weighted(warm, lam_pop, k), gw_exact_fullema=gap_weighted(exact, lam_pop, k),
                         ov_prev_pred=1 - (2 * warm * (1 - c)).sum().item() / k,
                         c_median=c.median().item(), c_top_boundary=c[0, -1].item(),
                         frac_pairs_c_above_0p5=(c > 0.5).double().mean().item(), err_mc=sum(th_err) / len(th_err))
    print(json.dumps({"stage": "theory", **{kk: round(v, 5) for kk, v in out["theory"].items()},
                      "sim_1-ov": round(1 - prod["ov_top"], 5), "sim_gw": round(prod["gw"], 5),
                      "noisy_top_gw": round(prod["noisy_top_gw"], 5)}), flush=True)

    if a.levers:
        lev = []
        specs = [("p", dict(p=p)) for p in (0, 64, 256) if k + p <= d]
        specs += [("select", dict(select="top"))]
        specs += [("cadence", dict(n_upd=nu_)) for nu_ in (50, 200)]
        specs += [("k", dict(k=kk)) for kk in (128, 384, 512) if kk != k and kk + P_PROD <= d]
        for name, kw in specs:
            cfg = dict(kk=k, p=P_PROD, select="kl", n_upd_=n_upd)
            cfg.update({{"k": "kk", "n_upd": "n_upd_"}.get(x, x): v for x, v in kw.items()})
            r = run(cfg["kk"], cfg["p"], cfg["select"], cfg["n_upd_"], a.lever_refresh, a.lever_burn, False)
            r["lever"] = name
            lev.append(r)
            print(json.dumps({"stage": "lever", "lever": name, **{x: r[x] for x in ("k", "p", "select", "n_upd")},
                              "err": round(r["err"], 4), "pop_top": round(r["pop_top"], 4),
                              "ov_top": round(r["ov_top"], 4)}), flush=True)
        out["levers"] = lev
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out["wall"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"WARM_SKETCH_OK {a.side} wall {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

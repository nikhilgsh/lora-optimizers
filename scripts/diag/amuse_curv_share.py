"""Curvature share of the dominant part of the step, gradient and momentum, and the GN spectrum's trace mass
(follow-up to scripts/diag/amuse_rdom.py; same model, 16 contexts, exact GN operator and vector construction).

Symbols. G = exact Gauss-Newton of the token-mean CE on the 16 contexts over all LoRA factors (d = 1.8e8); λ_i, u_i
its eigenpairs (descending); θ_i, y_i the Ritz pairs of one full-reorthogonalisation Lanczos pass (stand-ins for
λ_i, u_i; residuals reported). For a vector v (Δ_identity, Δ_whitened, g, m):

    f_dom(v; k) = Σ_{i≤k} θ_i (y_iᵀ v)² / vᵀ G v          (curvature share of the top-k part; denominator exact)
    r_dom(v; k)² = Σ_{i≤k} (y_iᵀ v)² / |v|²                (norm share, as amuse_rdom.py)

Spectrum mass: tr(G) by Hutchinson (Rademacher probes, SE over probes), Σ_{i≤k} θ_i / tr(G), and from a pooled SLQ
density (nlalib.slq) N_f = number of largest eigenvalues holding a fraction f of tr(G). A Lanczos run started at v
gives the Gauss rule of v's spectral measure; its curvature CDF at a threshold t is the share of vᵀ G v carried by
eigenvalues ≥ t (nlalib.slq.curvature_cdf), which extends f_dom past k = 300 via the SLQ count N(t).

Two modes per checkpoint (one model load each; run concurrently on two GPUs):
  --mode lanczos   vectors, vᵀ G v, Lanczos (m steps, coefficients of every vector) -> f_dom, r_dom, θ
  --mode slq       vectors, vᵀ G v, Hutchinson + SLQ probes, and an m_v-step Lanczos from each vector

    python scripts/diag/amuse_curv_share.py --ckpt wsd_os=/path/ckpt_step562 --mode lanczos --alt_precond product \
        --label_map D_run=identity,D_alt=whitened --out_dir results/amuse_rdom/curv_share
    python scripts/diag/amuse_curv_share.py --summarize_only --out_dir results/amuse_rdom/curv_share
"""
import argparse
import glob
import json
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

from amuse_rdom import checkpoint_vectors, log, setup_env
from lora_playground import dominant_bulk as db

KS = (10, 30, 100, 300)
VEC_ORDER = ("D_identity", "D_whitened", "g", "m")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="", help="label=/path/to/ckpt_stepN")
    ap.add_argument("--mode", choices=("lanczos", "slq"), default="lanczos")
    ap.add_argument("--alt_precond", default="")
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--label_map", default="", help="old=new[,old=new]: D_run=identity -> vector D_identity")
    ap.add_argument("--g_rows", type=int, default=128)
    ap.add_argument("--data_offset", type=int, default=300_000)
    ap.add_argument("--n_ctx", type=int, default=16)
    ap.add_argument("--lanczos", type=int, default=480)
    ap.add_argument("--gpu_rows", type=int, default=60)
    ap.add_argument("--n_probes", type=int, default=30)
    ap.add_argument("--n_slq", type=int, default=3)
    ap.add_argument("--slq_steps", type=int, default=64)
    ap.add_argument("--v_steps", type=int, default=48)
    ap.add_argument("--pin_host", action="store_true", help="pinned host basis rows (rounded up to a power of 2)")
    ap.add_argument("--max_products", type=int, default=0, help="stop the Lanczos / probes after this many (smoke)")
    ap.add_argument("--summarize_only", action="store_true")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    if a.summarize_only:
        print(section(a.out_dir))
        return
    from nlalib import slq
    from nlalib.lanczos import dot64, lanczos_lowmem

    lb, path = a.ckpt.split("=", 1)
    env = setup_env([a.ckpt], a.n_ctx)
    ns = SimpleNamespace(g_rows=a.g_rows, data_offset=a.data_offset, alt_precond=a.alt_precond, arm=a.arm, n_seq=0,
                         time_only=False)
    tc = time.time()
    V, labels, info = checkpoint_vectors(env, path, ns)
    ren = dict(kv.split("=", 1) for kv in a.label_map.split(",") if kv)
    labels = [("D_" + ren[l_]) if l_ in ren else l_ for l_ in labels]
    log(event="vectors", ckpt=lb, step=info["step"], labels=labels, clip_total_norm=info["clip"],
        sec=round(time.time() - tc, 1))
    bare, model, dev, d = env.bare, env.model, env.dev, env.d
    bare.float()
    model.eval()
    op = db.context_operator("gn", bare, env.ctx, env.lora_names)
    assert all(x is y for x, y in zip(op.plist, env.plist)) and op.d == d

    def prod(q):
        return op.gn_into_grad(q)
    Vt = torch.stack(V)
    V.clear()
    tq = time.time()
    quad = [dot64(v, prod(v)) for v in Vt]
    norm2 = [dot64(v, v) for v in Vt]
    log(event="quad", ckpt=lb, quad=dict(zip(labels, quad)), rayleigh=dict(zip(labels, np.divide(quad, norm2).tolist())),
        sec=round(time.time() - tq, 1))
    out = dict(ckpt=lb, path=path, step=info["step"], mode=a.mode, labels=labels, arms=info["arms"],
               label_map=ren, command=info["cmd"], d=d, n_ctx=len(env.ctx), target_tokens=env.ntok,
               clip_total_norm=info["clip"], base_lr=info["ra"].lr, quad=quad, norm2=norm2, args=vars(a))
    if a.mode == "lanczos":
        m = a.lanczos if a.max_products <= 0 else min(a.lanczos, a.max_products)
        lz = db.lanczos_with_coefficients(prod, Vt, m, gpu_rows=a.gpu_rows, seed=0, pin_host=a.pin_host,
                                          log=lambda s: log(event="lanczos", ckpt=lb, msg=s))
        out["lanczos"] = dict(alpha=lz["alpha"].tolist(), beta=lz["beta"].tolist(), beta_last=lz["beta_last"],
                              C=lz["C"].tolist(), norm2=lz["norm2"].tolist(), steps=lz["steps"],
                              seconds=lz["seconds"])
        ks = [k for k in KS if k <= lz["steps"]]
        f = db.curvature_share(lz, ks, quad)
        r = db.r_dom(lz, ks)
        th, res, _ = db.dominant_parts(lz, max(ks))
        log(event="lanczos_done", ckpt=lb, steps=lz["steps"], theta_top=th[:5].tolist(),
            f_dom={k: dict(zip(labels, np.round(f[k], 5).tolist())) for k in ks},
            r_dom={k: dict(zip(labels, np.round(r[k], 5).tolist())) for k in ks}, sec=round(lz["seconds"], 1))
    else:
        n_probes = a.n_probes if a.max_products <= 0 else min(a.n_probes, 2)
        steps = a.slq_steps if a.max_products <= 0 else min(a.slq_steps, a.max_products)
        h = slq.hutchinson_slq(prod, d, n_probes, steps, min(a.n_slq, n_probes), device=dev, seed=0,
                               log=lambda s: log(event="probe", ckpt=lb, msg=s))
        out["hutchinson"] = dict(quad=h["quad"].tolist(), trace=h["trace"], trace_se=h["trace_se"],
                                 rules=[(al.tolist(), be.tolist()) for al, be in h["rules"]], seconds=h["seconds"])
        log(event="hutchinson", ckpt=lb, trace=h["trace"], se=h["trace_se"], mean_eig=h["trace"] / d,
            sec=round(h["seconds"], 1))
        vs = a.v_steps if a.max_products <= 0 else min(a.v_steps, a.max_products)
        out["vrules"] = {}
        for lbl, v in zip(labels, Vt):
            tv = time.time()
            lzv = lanczos_lowmem(lambda j, q: prod(q), v, vs)
            out["vrules"][lbl] = dict(alpha=lzv["alpha"].tolist(), beta=lzv["beta"].tolist())
            log(event="vrule", ckpt=lb, label=lbl, alpha0=float(lzv["alpha"][0]), sec=round(time.time() - tv, 1))
    out["sec"] = time.time() - tc
    out["peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    fn = os.path.join(a.out_dir, f"curvshare_{lb}_step{info['step']}_{a.mode}.json")
    json.dump(out, open(fn, "w"))
    log(event="done", file=fn, sec=round(out["sec"], 1), peak_gb=round(out["peak_gb"], 1))


# ----------------------------------------------------------------------------------------------------------- summary
def _load(out_dir):
    runs = {}
    for f in sorted(glob.glob(os.path.join(out_dir, "curvshare_*.json"))):
        r = json.load(open(f))
        runs.setdefault((r["ckpt"], r["step"]), {})[r["mode"]] = r
    return runs


def _f(x, fmt="{:.4f}"):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt.format(x)


def section(out_dir):
    """Text section (TABLES 6-9) from the curvshare_*.json files in out_dir; '' if none."""
    from nlalib import slq
    runs = _load(out_dir)
    if not runs:
        return ""
    L = ["", "=" * 118,
         "CURVATURE SHARE OF THE DOMINANT PART, AND GN TRACE MASS (scripts/diag/amuse_curv_share.py; same GN, 16 "
         "contexts and vector construction as above)",
         "f_dom(v;k) = Σ_{i≤k} θ_i (y_iᵀv)² / vᵀGv  (θ_i, y_i = top-k Ritz pairs of one full-reorth Lanczos pass from "
         "the same Gaussian start as above; vᵀGv = one exact GN product). r_dom² = Σ_{i≤k}(y_iᵀv)²/|v|² (norm share).",
         "D_identity / D_whitened = the realized step from the SAME checkpoint state fed the same g (run's clip, base "
         "lr, wd 0) with the r-side direction identity (precond one-sided) or whitened (precond product).",
         "Spectrum: tr(G) by Hutchinson (Rademacher probes, ± SE); mean eigenvalue λ̄ = tr(G)/d; N_f = number of "
         "largest eigenvalues holding fraction f of tr(G), from the pooled SLQ density (nlalib.slq.mass_count).",
         ""]
    rows = sorted(runs.items(), key=lambda kv: (kv[1].get("lanczos", kv[1].get("slq"))["path"].split("/ckpt_step")[0],
                                                kv[0][1]))
    # TABLE 6: f_dom vs r_dom²
    L.append("TABLE 6. f_dom(k) (curvature share) and, in brackets, r_dom(k)² (norm share) at k = 10 / 30 / 100 / 300; "
             "R(v) = vᵀGv/|v|² (Rayleigh quotient) next to θ_1 and λ̄")
    for (lb, step), rr in rows:
        lzr = rr.get("lanczos")
        if lzr is None:
            continue
        lz = dict(alpha=np.asarray(lzr["lanczos"]["alpha"]), beta=np.asarray(lzr["lanczos"]["beta"]),
                  beta_last=lzr["lanczos"]["beta_last"], C=np.asarray(lzr["lanczos"]["C"]),
                  norm2=np.asarray(lzr["lanczos"]["norm2"]))
        ks = [k for k in KS if k <= lzr["lanczos"]["steps"]]
        f = db.curvature_share(lz, ks, lzr["quad"])
        r = db.r_dom(lz, ks)
        th, res, _ = db.dominant_parts(lz, max(ks))
        tr = rr["slq"]["hutchinson"]["trace"] if "slq" in rr else None
        L.append(f"  {lb} step {step} (Lanczos m = {lzr['lanczos']['steps']}; θ_1 {th[0]:.4g}, θ_k "
                 + ", ".join(f"{th[k - 1]:.4g}" for k in ks) + "; rel resid |Gy-θy|/θ_k at k: "
                 + ", ".join(f"{res[k - 1] / th[k - 1]:.1e}" for k in ks)
                 + (f"; λ̄ = tr/d {tr / lzr['d']:.3e}" if tr else "") + ")")
        for lbl in [x for x in VEC_ORDER if x in lzr["labels"]] + [x for x in lzr["labels"] if x not in VEC_ORDER]:
            j = lzr["labels"].index(lbl)
            R = lzr["quad"][j] / lzr["norm2"][j]
            L.append(f"    {lbl:11s} " + " | ".join(f"{f[k][j]:.4f} [{r[k][j] ** 2:.1e}]" for k in ks)
                     + f" | R {R:.4g} (R/θ_1 {R / th[0]:.2e}" + (f", R/λ̄ {R / (tr / lzr['d']):.3g}" if tr else "") + ")")
    L.append("")
    # TABLE 7: band split
    L.append("TABLE 7. Curvature energy vᵀGv split by spectral band (Ritz index): top 10 | 11-100 | 101-300 | rest "
             "(= 1 - f_dom(300))")
    for (lb, step), rr in rows:
        lzr = rr.get("lanczos")
        if lzr is None:
            continue
        lz = dict(alpha=np.asarray(lzr["lanczos"]["alpha"]), beta=np.asarray(lzr["lanczos"]["beta"]),
                  beta_last=lzr["lanczos"]["beta_last"], C=np.asarray(lzr["lanczos"]["C"]))
        ks = [k for k in (10, 100, 300) if k <= lzr["lanczos"]["steps"]]
        f = db.curvature_share(lz, ks, lzr["quad"])
        for lbl in [x for x in VEC_ORDER if x in lzr["labels"]]:
            j = lzr["labels"].index(lbl)
            c = [f[k][j] for k in ks]
            bands = [c[0]] + [c[i] - c[i - 1] for i in range(1, len(c))] + [1 - c[-1]]
            L.append(f"  {lb:8s} {step:5d} {lbl:11s} " + " | ".join(f"{b:.4f}" for b in bands))
    L.append("")
    # TABLE 8: trace mass
    L.append("TABLE 8. GN trace mass: tr(G) ± SE (Hutchinson, P probes); Σ_{i≤k} θ_i / tr(G) at k = 10 / 30 / 100 / 300; "
             "N_50, N_90 (SLQ, n probes x m steps) with the eigenvalue λ_f where the mass crosses f; SLQ check: SLQ "
             "mass above θ_100 vs exact Σ_{i≤100} θ_i")
    for (lb, step), rr in rows:
        if "slq" not in rr:
            continue
        s = rr["slq"]
        h = s["hutchinson"]
        d = s["d"]
        nodes, counts = slq.slq_rule([(np.asarray(al), np.asarray(be)) for al, be in h["rules"]], d)
        slq_tot = float((counts * np.clip(nodes, 0, None)).sum())
        (n50, l50), (n90, l90) = slq.mass_count(nodes, counts, (0.5, 0.9))
        line = (f"  {lb} step {step}: tr(G) {h['trace']:.5g} ± {h['trace_se']:.2g} (P = {len(h['quad'])}); "
                f"λ̄ {h['trace'] / d:.3e}; N_50 {n50:.3g} (λ_50 {l50:.3g}), N_90 {n90:.3g} (λ_90 {l90:.3g}) "
                f"[SLQ {len(h['rules'])} x {len(h['rules'][0][0])}, SLQ mass / Hutchinson tr {slq_tot / h['trace']:.3f}]")
        if "lanczos" in rr:
            lzr = rr["lanczos"]
            th, _, _ = db.dominant_parts(dict(alpha=np.asarray(lzr["lanczos"]["alpha"]),
                                              beta=np.asarray(lzr["lanczos"]["beta"]),
                                              beta_last=lzr["lanczos"]["beta_last"],
                                              C=np.asarray(lzr["lanczos"]["C"])), max(KS))
            cs = np.cumsum(th)
            line += ("; Σθ/tr " + " / ".join(f"{cs[k - 1] / h['trace']:.2e}" for k in KS if k <= len(th)))
            above = float((counts * nodes)[nodes >= th[99]].sum())
            line += f"; SLQ mass ≥ θ_100 {above / h['trace']:.2e} vs exact {cs[99] / h['trace']:.2e}"
        L.append(line)
    L.append("")
    # TABLE 9: v-started Gauss rules
    L.append("TABLE 9. Share of vᵀGv carried by eigenvalues ≥ t, Gauss rule of a Lanczos run started at v (m_v steps): "
             "t = θ_10 / θ_100 / θ_300 (compare TABLE 6) / λ_50 / λ_90 (the subspaces holding 50% / 90% of tr G); "
             "N_v50 = SLQ count of eigenvalues ≥ the λ at which v's own curvature CDF crosses 1/2")
    for (lb, step), rr in rows:
        if "slq" not in rr or "lanczos" not in rr:
            continue
        s, lzr = rr["slq"], rr["lanczos"]
        h = s["hutchinson"]
        nodes, counts = slq.slq_rule([(np.asarray(al), np.asarray(be)) for al, be in h["rules"]], s["d"])
        (_, l50), (_, l90) = slq.mass_count(nodes, counts, (0.5, 0.9))
        th, _, _ = db.dominant_parts(dict(alpha=np.asarray(lzr["lanczos"]["alpha"]),
                                          beta=np.asarray(lzr["lanczos"]["beta"]),
                                          beta_last=lzr["lanczos"]["beta_last"], C=np.asarray(lzr["lanczos"]["C"])),
                                     max(KS))
        ts = [th[9], th[99], th[min(299, len(th) - 1)], l50, l90]
        for lbl in [x for x in VEC_ORDER if x in s["vrules"]]:
            vr = s["vrules"][lbl]
            fr, vn, vw = slq.curvature_cdf(vr["alpha"], vr["beta"], ts)
            o = np.argsort(vn)[::-1]
            cm = np.cumsum((vw * np.clip(vn, 0, None))[o])
            lam_half = vn[o][int(np.searchsorted(cm / cm[-1], 0.5))]
            n_half = float(counts[nodes >= lam_half].sum())
            L.append(f"  {lb:8s} {step:5d} {lbl:11s} " + " / ".join(f"{x:.4f}" for x in fr)
                     + f" | N_v50 {n_half:.3g} (λ {lam_half:.3g})")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()

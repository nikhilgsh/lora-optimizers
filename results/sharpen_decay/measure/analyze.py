"""[sharpen_decay/measure/analyze.py] Read-outs of the sharpening-shape measurement (run.py units + overlap.py Gram).

Inputs: units/<arm>_<step>_<kind>.json (lzA/lzB: top-20 Ritz values of the true Hessian on set A/B; lz start vector
and slqP: SLQ probes), overlap.json (Gram of all saved Ritz vectors), and for continuity lam_1..5 at steps 500/1000
from results/t_vs_gn/sharp_merged_{cand,l1}_raw{500,1000,2000}_l1cmp_defl.json (same operator, set A, start vector;
m = 20 fp32 full reorth.).
Writes summary.json and prints the tables. eta(t) = 1 - t/9000: both the long_pair runs and the continuations use
lr 0.12 x (1 - t/9000) (hold_frac 0, max_steps 9000).
"""
import glob
import json
import math
import os

import numpy as np

M = "/mnt/home/nghosh/lora/results/sharpen_decay/measure"
OLD = "/mnt/home/nghosh/lora/results/t_vs_gn/sharp_merged_{arm}_raw{s}_l1cmp_defl.json"
ARMS = ("cand", "l1")
STEPS = (2000, 3000, 4500, 6000, 7500, 9000)
T0 = 2000
K = 20
TOL = 1e-2   # a Ritz pair counts as converged when its relative residual |Hy - θy| / θ is below this


def eta(t):
    return 1 - t / 9000


def load_units():
    U = {}
    for f in glob.glob(f"{M}/units/*.json"):
        r = json.load(open(f))
        U[(r["arm"], r["step"], r["kind"])] = r
    return U


def probes(U, arm, s):
    """{probe id: (zᵀHz, zᵀH²z)} on set A: the lzA start vector (seed 0) and slqP (seeds 1000+P)."""
    out = {}
    for kind, r in U.items():
        if kind[0] != arm or kind[1] != s or not (kind[2] == "lzA" or kind[2].startswith("slq")):
            continue
        a0, b0 = r["alpha"][0], (r["beta"][0] if r["beta"] else 0.0)
        out[kind[2]] = (r["d"] * a0, r["d"] * (a0 ** 2 + b0 ** 2))
    return out


def main():
    U = load_units()
    S = {}
    have = {arm: [s for s in STEPS if (arm, s, "lzA") in U] for arm in ARMS}
    lam = {(arm, s): np.array(U[(arm, s, "lzA")]["ritz"]) for arm in ARMS for s in have[arm]}
    for arm in ARMS:
        for s in (500, 1000):
            p = OLD.format(arm=arm, s=s)
            if os.path.exists(p):
                lam[(arm, s, "old5")] = np.array(json.load(open(p))["sets"]["A"]["lanczos"]["ritz"])
    print("Units present:", sorted(f"{a}_{s}_{k}" for a, s, k in U))
    kc = {}
    for arm in ARMS:
        rr = [np.array(r["rel_resid"]) for (a_, s_, k_), r in U.items() if a_ == arm and k_.startswith("lz")]
        kc[arm] = int(min(np.argmax(np.r_[x, 1.0] >= TOL) for x in rr)) if rr else 0
    S["k_converged"] = kc
    print(f"converged top-k (rel. residual < {TOL} at every step and set): {kc}")

    # ---- 1. lam_1, lam_20 vs step
    print("\nTable 1. lam_1 and lam_20 (top and 20th Ritz value of the Hessian on set A), eta = lr / 0.12 = 1 - t/9000;"
          " max rel. res. = largest Lanczos residual / Ritz value over the top 20; true res. = |Hy - θy| / θ at y_20")
    print(f"{'arm':5} {'step':>5} {'eta':>6} {'lam_1':>8} {'lam_20':>8} {'max rel res':>11} {'true res y20':>12}")
    t1 = []
    for arm in ARMS:
        for s in (500, 1000):
            if (arm, s, "old5") in lam:
                l = lam[(arm, s, "old5")]
                print(f"{arm:5} {s:5d} {eta(s):6.3f} {l[0]:8.2f} {'--':>8} {'(m=20 run)':>11}")
                t1.append(dict(arm=arm, step=s, eta=eta(s), lam1=l[0], source="sharp_merged l1cmp"))
        for s in have[arm]:
            r = U[(arm, s, "lzA")]
            l = lam[(arm, s)]
            tr = r.get("true_resid", {}).get(str(K), {}).get("true_rel_resid", float("nan"))
            print(f"{arm:5} {s:5d} {eta(s):6.3f} {l[0]:8.2f} {l[-1]:8.2f} {max(r['rel_resid']):11.2e} {tr:12.2e}")
            t1.append(dict(arm=arm, step=s, eta=eta(s), lam1=l[0], lam20=l[-1], max_rel_resid=max(r["rel_resid"]),
                           true_resid=r.get("true_resid")))
    S["table1"] = t1

    # ---- continuity check at 2000 vs the m=20 fp32 run
    for arm in ARMS:
        cands = [OLD.format(arm=arm, s=2000), f"/mnt/home/nghosh/lora/results/t_vs_gn/sharp_merged_{arm}_raw2000_defl.json"]
        sets_a = [json.load(open(p))["sets"].get("A") for p in cands if os.path.exists(p)]
        sets_a = [x for x in sets_a if x is not None]
        if sets_a and (arm, 2000) in lam:
            ln = sets_a[0]["lanczos"]
            old = np.array(ln.get("ritz") or [ln["lam1"], ln["lam2"], ln["lam3"]])
            rel = (lam[(arm, 2000)][:len(old)] - old) / old
            print(f"continuity {arm} step 2000: lam_1..5 new / m=20 fp32 run - 1 = {np.array2string(rel, precision=1)}")
            S[f"continuity_{arm}_2000"] = rel.tolist()

    # ---- split-half floor at 6000 (A vs B)
    floor = {}
    for arm in ARMS:
        if (arm, 6000, "lzB") in U and (arm, 6000) in lam:
            la, lb = lam[(arm, 6000)], np.array(U[(arm, 6000, "lzB")]["ritz"])
            floor[arm] = dict(ratio_absdiff=np.abs(la / la[0] - lb / lb[0]).tolist(),
                              loglam_diff=(np.log(la) - np.log(lb)).tolist())
    S["split_half"] = floor

    # ---- 2. scalar test on ratios (index-based) from 3000 to 9000
    print("\nTable 2. r_i = lam_i/lam_1 (index order). drift_i = max over steps 3000..9000 of |r_i(t) - r_i(3000)|; "
          "floor_i = |r_i^A - r_i^B| at step 6000 (two disjoint 16-row sets); x = drift / floor")
    t2 = {}
    pool = [d for arm in floor for d in floor[arm]["ratio_absdiff"][1:kc[arm]]]
    fpool = float(np.sqrt(np.mean(np.square(pool)))) if pool else float("nan")
    S["ratio_floor_pooled"] = fpool
    print(f"pooled floor = RMS of |r_i^A - r_i^B| over converged i >= 2 and both arms = {fpool:.4f} "
          "(one A/B pair per i is a noisy floor; xp = drift / pooled floor)")
    for arm in ARMS:
        st = [s for s in have[arm] if s >= 3000]
        if len(st) < 2:
            continue
        R = np.array([lam[(arm, s)] / lam[(arm, s)][0] for s in st])
        drift = np.abs(R - R[0]).max(0)
        fl = np.array(floor[arm]["ratio_absdiff"]) if arm in floor else np.full(K, np.nan)
        t2[arm] = dict(steps=st, ratios=R.tolist(), drift=drift.tolist(), floor=fl.tolist(), k_conv=kc[arm],
                       max_x_converged=float(np.max(drift[1:kc[arm]] / fl[1:kc[arm]])) if kc[arm] > 1 else None,
                       max_xp_converged=float(np.max(drift[1:kc[arm]]) / fpool) if kc[arm] > 1 else None)
        print(f"{arm}: steps {st}")
        for i in range(1, K):
            if i == kc[arm]:
                print("  -- below: unconverged Ritz values (indicative only) --")
            print(f"  i={i + 1:2d} r(3000) {R[0, i]:.3f} r(last) {R[-1, i]:.3f} drift {drift[i]:.3f} "
                  f"floor {fl[i]:.3f} x {drift[i] / fl[i]:.1f} xp {drift[i] / fpool:.1f}")
    S["table2"] = t2

    # ---- 3. subspace overlaps
    ov = {}
    if os.path.exists(f"{M}/overlap.json"):
        O = json.load(open(f"{M}/overlap.json"))
        idx = {l: n for n, l in enumerate(O["labels"])}
        G = np.array(O["G"])

        def blk(a, b):
            i, j = idx[a] * K, idx[b] * K
            nr = np.sqrt(np.diag(G))
            return G[i:i + K, j:j + K] / np.outer(nr[i:i + K], nr[j:j + K])

        def sov(a, b, k=K):
            return float((blk(a, b)[:k, :k] ** 2).sum() / k)
        print("\nTable 3. subspace overlap ||V_tᵀ V_t'||_F² / 20 of the top-20 Ritz vectors (1 = same subspace)")
        for arm in ARMS:
            st = [s for s in STEPS if f"{arm}_{s}_lzA" in idx]
            rows = {f"{a}->{b}": sov(f"{arm}_{a}_lzA", f"{arm}_{b}_lzA") for a, b in zip(st, st[1:])}
            if 3000 in st and 9000 in st:
                rows["3000->9000"] = sov(f"{arm}_3000_lzA", f"{arm}_9000_lzA")
            if T0 in st and 9000 in st:
                rows["2000->9000"] = sov(f"{arm}_2000_lzA", f"{arm}_9000_lzA")
            if f"{arm}_6000_lzB" in idx:
                rows["A vs B @6000 (floor)"] = sov(f"{arm}_6000_lzA", f"{arm}_6000_lzB")
            ov[arm] = rows
            print(f"{arm} (top 20): " + "; ".join(f"{k} {v:.3f}" for k, v in rows.items()))
            k = kc[arm]
            rk = {}
            for a_, b_ in list(zip(st, st[1:])) + [(3000, 9000), (T0, 9000)]:
                if a_ in st and b_ in st:
                    rk[f"{a_}->{b_}"] = sov(f"{arm}_{a_}_lzA", f"{arm}_{b_}_lzA", k)
            if f"{arm}_6000_lzB" in idx:
                rk["A vs B @6000 (floor)"] = sov(f"{arm}_6000_lzA", f"{arm}_6000_lzB", k)
            ov[arm + f"_top{k}"] = rk
            print(f"{arm} (top {k}, converged): " + "; ".join(f"{k_} {v:.3f}" for k_, v in rk.items()))
        for s in STEPS:
            if f"cand_{s}_lzA" in idx and f"l1_{s}_lzA" in idx:
                ov.setdefault("cross_arm", {})[s] = sov(f"cand_{s}_lzA", f"l1_{s}_lzA")
        if "cross_arm" in ov:
            print("cand vs l1 same step: " + "; ".join(f"{s} {v:.3f}" for s, v in ov["cross_arm"].items()))
        S["blocks"] = {}
    S["table3"] = ov

    # ---- 4. arms
    print("\nTable 4. lam_1(l=1) / lam_1(cand) per step")
    t4 = {}
    for s in (500, 1000) + STEPS:
        a = lam.get(("l1", s)) if s in STEPS else lam.get(("l1", s, "old5"))
        b = lam.get(("cand", s)) if s in STEPS else lam.get(("cand", s, "old5"))
        if a is not None and b is not None:
            t4[s] = float(a[0] / b[0])
            print(f"  {s}: {t4[s]:.3f}")
    S["table4"] = t4

    # ---- 5. shape: per-eigenvalue growth g_i(t) = lam_j(t)/lam_i(T0), matched by overlap, and fit
    print(f"\nTable 5. growth vs t0 = {T0}: fit log g_i = log s + γ log lam_i(t0) over matched pairs "
          "(i at t0 matched to j at t when the largest squared overlap |y_iᵀy_j|² > 0.5, one-to-one; otherwise index i). "
          "σ = per-estimate SD of log lam_i from A vs B at 6000 (RMS over i of |Δlog|/√2); SE(γ) assumes var(log g_i) = 2σ².")
    t5 = {}
    for arm in ARMS:
        if (arm, T0) not in lam:
            continue
        sig = (np.sqrt(np.mean(np.array(floor[arm]["loglam_diff"][:kc[arm]]) ** 2) / 2) if arm in floor else float("nan"))
        x0 = np.log(lam[(arm, T0)])
        rows = {}
        for s in have[arm]:
            if s == T0:
                continue
            lt = lam[(arm, s)]
            match, kind = list(range(K)), "index"
            if os.path.exists(f"{M}/overlap.json") and f"{arm}_{T0}_lzA" in idx and f"{arm}_{s}_lzA" in idx:
                B2 = blk(f"{arm}_{T0}_lzA", f"{arm}_{s}_lzA") ** 2
                mm, ok = [], []
                for i in range(K):
                    j = int(np.argmax(B2[i, :kc[arm] + 2]))
                    mm.append(j)
                    ok.append(B2[i, j] > 0.5)
                clear = [i for i in range(K) if ok[i] and mm.count(mm[i]) == 1]
                match = [mm[i] if i in clear else i for i in range(K)]
                kind = f"overlap ({len(clear)}/20 clear)"
            kk = kc[arm]
            match = [j for j in match[:kk]]
            y = np.log(lt[match]) - x0[:kk]
            xx = x0[:kk]
            X = np.c_[np.ones(kk), xx]
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            resid = y - X @ coef
            sxx = ((xx - xx.mean()) ** 2).sum()
            se_g_floor = math.sqrt(2 * sig ** 2 / sxx) if sig == sig else float("nan")
            se_g_fit = math.sqrt((resid ** 2).sum() / (kk - 2) / sxx)
            rows[s] = dict(match=kind, k=kk, logg=y.tolist(), s=float(math.exp(coef[0] + coef[1] * xx.mean())),
                           log_s0=float(coef[0]), gamma=float(coef[1]), se_gamma_splithalf=se_g_floor,
                           se_gamma_fitresid=se_g_fit, g1=float(math.exp(y[0])), g20=float(math.exp(y[-1])))
            print(f"{arm} {s}: s(at mean log lam) {rows[s]['s']:.3f}  γ {coef[1]:+.3f} ± {se_g_floor:.3f} (split-half) "
                  f"± {se_g_fit:.3f} (fit resid)  g_1 {rows[s]['g1']:.3f} g_k {rows[s]['g20']:.3f}  [{kind}]")
        t5[arm] = dict(sigma_loglam=sig, rows=rows, loglam_t0=x0.tolist())
    S["table5"] = t5

    # ---- 6. trace and bulk
    print(f"\nTable 6. growth vs t0 = {T0} on the same probes (lzA start + slqP, set A): tr = Hutchinson tr H (mean zᵀHz); "
          "tr ratio = mean over shared probes; k = converged top-k; bulk tr = tr - Σ_top-k λ; F² = ‖H‖_F² (mean zᵀH²z), bulk F² = F² - Σ_top-k λ²")
    t6 = {}
    for arm in ARMS:
        p0 = probes(U, arm, T0)
        if not p0:
            continue
        rows = {}
        for s in STEPS:
            ps = probes(U, arm, s)
            sh = sorted(set(p0) & set(ps))
            if not sh or (arm, s) not in lam:
                continue
            tr0 = np.mean([p0[k][0] for k in sh]); tr = np.mean([ps[k][0] for k in sh])
            f0 = np.mean([p0[k][1] for k in sh]); f = np.mean([ps[k][1] for k in sh])
            per = np.array([ps[k][0] / p0[k][0] for k in sh])
            l0, l = lam[(arm, T0)][:kc[arm]], lam[(arm, s)][:kc[arm]]
            rows[s] = dict(n_probes=len(sh), trace=float(tr), trace_ratio=float(tr / tr0),
                           trace_ratio_se=float(per.std(ddof=1) / math.sqrt(len(sh))) if len(sh) > 1 else float("nan"),
                           bulk_trace_ratio=float((tr - l.sum()) / (tr0 - l0.sum())),
                           frob2_ratio=float(f / f0), bulk_frob2_ratio=float((f - (l ** 2).sum()) / (f0 - (l0 ** 2).sum())),
                           lam1_ratio=float(l[0] / l0[0]), lam20_ratio=float(lam[(arm, s)][-1] / lam[(arm, T0)][-1]),
                           lamk_ratio=float(l[-1] / l0[-1]),
                           topk_share_of_trace=float(l.sum() / tr))
            r = rows[s]
            print(f"{arm} {s}: n={len(sh)} tr {tr:.4g} tr/tr0 {r['trace_ratio']:.3f}±{r['trace_ratio_se']:.3f} "
                  f"bulk tr {r['bulk_trace_ratio']:.3f} | λ1 {r['lam1_ratio']:.3f} λk {r['lamk_ratio']:.3f} λ20(unconv) {r['lam20_ratio']:.3f} | "
                  f"F² {r['frob2_ratio']:.3f} bulk F² {r['bulk_frob2_ratio']:.3f} | topk/tr {r['topk_share_of_trace']:.3f}")
        t6[arm] = rows
    S["table6"] = t6
    dens = {}
    for (arm, st, kind), r in U.items():
        if kind == "lzA" or kind.startswith("slq"):
            dens.setdefault(f"{arm}_{st}", []).append(dict(probe=kind, nodes=r["slq_nodes"], weights=r["slq_weights"], d=r["d"]))
    os.makedirs("/mnt/ceph/users/nghosh/lora_ckpt/sharpen_decay/measure", exist_ok=True)
    json.dump(dens, open("/mnt/ceph/users/nghosh/lora_ckpt/sharpen_decay/measure/slq_density.json", "w"))
    json.dump(S, open(f"{M}/summary.json", "w"), indent=1, default=float)
    print(f"\nwrote {M}/summary.json")


if __name__ == "__main__":
    main()

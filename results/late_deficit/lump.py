"""Is the frozen-bulk (z < 1) noise difference d8 - polon real or a Lanczos-lumping artifact?
(1) seed 1000 (40 steps for polon, polon_d8, I): z<1 share of ΔL_noise(T) with the cross-fit rule truncated to m = 10..40.
(2) the z<1 nodes (Ritz value λ, z, weight w, D*w) per metric at m = 20 and 40.
(3) Lanczos-free bound: bulk mean z̄ = zfac * tr_B(bulk)/D (single-probe Hutchinson tr M_B times the cross-fit z<=1 mass
    fraction); Jensen: Σ_bulk z²φ(z) >= D z̄² φ(z̄) (z²φ(z) is convex on [0,1]). Closed-form L at T, c = 1 (no momentum).
usage: python lump.py
"""
import glob, importlib.util, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "..")
_s = importlib.util.spec_from_file_location("nm", os.path.join(R, "nonmyopic", "nm.py"))
nm = importlib.util.module_from_spec(_s); _s.loader.exec_module(nm)
MS = os.path.join(R, "m_spectrum")
F = {"polon": "k64_polon.json", "polon_d8": "k64_polon_d8_s1000.json", "I": "k64_I_s1000.json"}
J = {k: json.load(open(os.path.join(MS, v))) for k, v in F.items()}
meta = J["polon"]; D, ZF, NT, C1 = meta["D"], meta["zfac"], meta["ntok_step"], meta["c1_over_S2"]
K = C1 / (8 * NT)
assert all(J[k]["probes"][0]["seed"] == 1000 and np.array(J[k]["probes"][0]["TB"]).shape == (40, 40) for k in J)


def rule(metric, m):
    e, U = np.linalg.eigh(np.array(J[metric]["probes"][0]["TB"])[:m, :m])
    return np.clip(e, 0, None), U[0] ** 2


def L(metric, m):
    lam, w = rule(metric, m); z = ZF * lam; f = K * D * w * z ** 2 * nm.phi(z)
    return f.sum(), f[z < 1].sum(), f[z >= 1].sum()


out = {"trunc": {}, "nodes": {}, "jensen": {}}
print("== (1) seed 1000: ΔL_noise(T) d8 - polon (c = 1, closed form) by Lanczos steps m")
print("   m | L polon (z<1 part) | L d8 (z<1 part) | ΔL total | ΔL z<1 | z<1 share of ΔL")
for m in (10, 20, 30, 40):
    p, q = L("polon", m), L("polon_d8", m)
    dt, d1 = q[0] - p[0], q[1] - p[1]
    out["trunc"][m] = dict(polon=p, d8=q, dL=dt, dL_lt1=d1, share=d1 / dt)
    print(f"  {m:2d} | {p[0]:.4e} ({p[1]:.4e}) | {q[0]:.4e} ({q[1]:.4e}) | {dt:+.3e} | {d1:+.3e} | {d1/dt:.3f}")

print("\n== (2) z<1 nodes per metric (Ritz λ of T_B, z = zfac λ, weight w, D*w = eigen-count it stands for, loss share)")
for m in (20, 40):
    for metric in ("polon", "polon_d8", "I"):
        lam, w = rule(metric, m); z = ZF * lam; f = K * D * w * z ** 2 * nm.phi(z); tot = f.sum()
        sel = np.where(z < 1)[0]
        rows = [dict(lam=float(lam[i]), z=float(z[i]), w=float(w[i]), Dw=float(D * w[i]), Lshare=float(f[i] / tot)) for i in sel]
        out["nodes"][f"{metric}_m{m}"] = rows
        print(f"  m={m} {metric:8s} n(z<1)={len(sel)}/{m}, Σw(z<1)={w[sel].sum():.4f}, share of L: {f[sel].sum()/tot:.3f}")
        for r_ in sorted(rows, key=lambda r_: -r_["Lshare"])[:6]:
            print(f"      λ {r_['lam']:.3e} z {r_['z']:.3f} w {r_['w']:.3e} D·w {r_['Dw']:.3e} L-share {r_['Lshare']:.3f}")

print("\n== (3) Lanczos-free bulk check: z̄ from Hutchinson tr M_B and cross-fit bulk mass; Jensen lower bound on bulk L")
for metric in ("polon", "polon_d8", "I"):
    vals = []
    for f_ in sorted(glob.glob(os.path.join(MS, "k64_*.json"))):
        r = json.load(open(f_))
        if r.get("metric") != metric or "probes" not in r:
            continue
        for p in r["probes"]:
            trB = p["hutch_B"]; mf = 1 - p["cross"]["massfrac_z_gt_1"]
            zb = ZF * trB * mf / D
            m = p["m"]; lam, w = (lambda e_U: (np.clip(e_U[0], 0, None), e_U[1][0] ** 2))(np.linalg.eigh(np.array(p["TB"])[:20, :20]))
            z = ZF * lam; Lq = (K * D * w * z ** 2 * nm.phi(z))[z < 1].sum()
            vals.append((p["seed"], trB, mf, zb, K * D * zb ** 2 * float(nm.phi(np.array([zb]))[0]), Lq))
    out["jensen"][metric] = vals
    for v in vals:
        print(f"  {metric:8s} seed {v[0]} trM_B {v[1]:.4e} bulk mass {v[2]:.4f} z̄ {v[3]:.4f} | Jensen bulk L {v[4]:.4e} | quadrature z<1 L (20 steps) {v[5]:.4e}")
print("  paired d8 - polon by seed (Jensen bound Δ | quadrature z<1 Δ):")
jp = {v[0]: v for v in out["jensen"]["polon"]}; jd = {v[0]: v for v in out["jensen"]["polon_d8"]}
for s in sorted(set(jp) & set(jd)):
    print(f"    seed {s}: {jd[s][4]-jp[s][4]:+.3e} | {jd[s][5]-jp[s][5]:+.3e}   (trM_B ratio d8/polon {jd[s][1]/jp[s][1]:.4f})")
json.dump(out, open(os.path.join(HERE, "lump.json"), "w"), indent=1, default=float)
print("LUMP_OK")

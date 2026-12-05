"""Numerical audit of the deterministic equivalent (DE, docs/notes/msign_det_equiv.md, results/msign_de/de.py)
against the real-side Monte Carlo (MC, results/msign_mc/mc.py and its L3_*.json).

For each side and level the MC's own construction is re-run (mc.load_side, states.side, S_of; same eigen-ordering,
same clamp), giving c = eig(C_r) and psi = eig(Psi) descending, T = nu*diag(psi). The MC's probe row vector e is
re-drawn from the MC's generator (cuda, seed 1000 + level index, first draw), so a_col = W_rᵀ e is the MC's.
Reconstruction is checked against stored MC scalars (deff, tau, psi_over_mean, c_over_mean, and the linear
denominators g/ratio).

DE weights W_ij = de.first_order_weights(c, nu*psi). Read-outs, same definitions as mc.py:
  col ratio_j   = sum_i a_i^2 W_ij / sum_i a_i^2 (tau c_i)^-1/2
  row ratio_k   = W_{k,j0} (tau c_k)^1/2,  j0 = d // 2
  grid          = W at (kq, jq); sep_kj = W_kj W_k0j0 / (W_kj0 W_k0j) - 1; rank1 residuals.
Pass rule per read-out: |DE - MC| <= 2 SE_MC + 1/d (relative to the linear denominator, i.e. in ratio units).
Sep SE: delta method on the four grid entries, independent errors assumed (se_rel from the json).

run: OMP_NUM_THREADS=4 timeout 900 python results/msign_audit/audit.py > results/msign_audit/audit.log 2>&1
writes results/msign_audit/audit.json
"""
import json
import math
import os
import sys

import numpy as np
import torch

ROOT = "/mnt/home/nghosh/lora"
OUT = os.path.join(ROOT, "results/msign_audit")
# results dirs are not packages (bootstrap): reuse the MC's loaders and the DE's weight solver unchanged
sys.path.insert(0, os.path.join(ROOT, "results/msign_mc"))
sys.path.insert(0, os.path.join(ROOT, "results/msign_de"))
import mc  # noqa: E402
import de  # noqa: E402

f64 = torch.float64


def spectra(stem, level, f, G, Cr, Cd, r, seed):
    dev = mc.dev
    S = mc.S_of(f)
    Psi = mc.sym(S.T @ Cd @ S)
    psi, U = torch.linalg.eigh(Psi)
    psi = psi.flip(0).clamp_min(0)
    c, W = torch.linalg.eigh(mc.sym(Cr))
    c, W = c.flip(0).clamp_min(0), W.flip(1)
    gen = torch.Generator(device=dev).manual_seed(seed)
    e = torch.randn(r, generator=gen, device=dev, dtype=f64); e /= e.norm()
    a_col = W.T @ e
    return c.cpu().numpy(), psi.cpu().numpy(), a_col.cpu().numpy()


def rank1_resid(g):
    sv = np.linalg.svd(g, compute_uv=False)
    return float(np.sqrt((sv[1:] ** 2).sum()) / np.linalg.norm(sv))


def audit_level(x, c, psi, a, nu):
    r, d = len(c), len(psi)
    t = nu * psi
    tau = t.sum()
    out = {"recon": {"deff_mc": x["deff"], "deff_re": float(psi.sum() ** 2 / (psi ** 2).sum()),
                     "tau_mc": x["tau"], "tau_re": float(tau)}}
    Wde, ab = de.first_order_weights(c, t, 256)
    W128, _ = de.first_order_weights(c, t, 128)
    out["quad_rel_128_vs_256"] = float(np.linalg.norm(W128 - Wde) / np.linalg.norm(Wde))
    lin_r = (tau * c) ** -0.5
    lin_col = float((a ** 2 * lin_r).sum())
    tol_d = 1.0 / d
    rows = []
    # column profile
    for cc in x["col"]:
        j = cc["j"]
        pred = float((a ** 2 * Wde[:, j]).sum() / lin_col)
        se = cc["se"] / (cc["g"] / cc["ratio"])
        lin_mc = cc["g"] / cc["ratio"]
        rows.append({"kind": "col", "idx": j, "x_over_mean": cc["psi_over_mean"], "mc": cc["ratio"], "se": se,
                     "de": pred, "lin_check": lin_mc / lin_col - 1})
    for cc in x["row"]:
        k = cc["k"]
        pred = float(Wde[k, d // 2] / lin_r[k])
        lin_mc = cc["g"] / cc["ratio"]
        rows.append({"kind": "row", "idx": k, "x_over_mean": cc["c_over_mean"], "mc": cc["ratio"],
                     "se": cc["se"] / lin_mc, "de": pred, "lin_check": lin_mc / lin_r[k] - 1})
    gr = x["grid"]
    kq, jq = gr["k"], gr["j"]
    Wg = Wde[np.ix_(kq, jq)]
    k0, j0 = 2, 3
    sep_de = Wg * Wg[k0, j0] / np.outer(Wg[:, j0], Wg[k0, :]) - 1
    ser = np.array(gr["se_rel"])
    sep_mc = np.array(gr["sep"])
    for ii in range(5):
        for jj in range(5):
            ratio_de = Wg[ii, jj] / lin_r[kq[ii]]
            rows.append({"kind": "grid", "idx": [kq[ii], jq[jj]], "x_over_mean": [gr["c_over_mean"][ii], gr["psi_over_mean"][jj]],
                         "mc": gr["ratio"][ii][jj], "se": gr["ratio"][ii][jj] * ser[ii, jj], "de": float(ratio_de)})
            if ii != k0 and jj != j0:
                s_se = (1 + sep_mc[ii, jj]) * math.sqrt(ser[ii, jj] ** 2 + ser[k0, j0] ** 2 + ser[ii, j0] ** 2 + ser[k0, jj] ** 2)
                rows.append({"kind": "sep", "idx": [kq[ii], jq[jj]], "x_over_mean": [gr["c_over_mean"][ii], gr["psi_over_mean"][jj]],
                             "mc": float(sep_mc[ii, jj]), "se": s_se, "de": float(sep_de[ii, jj])})
    for rr in rows:
        rr["err"] = rr["de"] - rr["mc"]
        rr["z"] = rr["err"] / rr["se"] if rr["se"] > 0 else float("nan")
        rr["pass"] = bool(abs(rr["err"]) <= 2 * rr["se"] + tol_d * (1 + abs(rr["mc"])))
    lin_ratio = np.array(gr["ratio"])
    out["sep_rms_mc"], out["sep_rms_de"] = gr["sep_rms"], float(np.sqrt((sep_de ** 2).mean()))
    out["rank1_resid_mc"], out["rank1_resid_de"] = gr["rank1_resid"], rank1_resid(Wg)
    out["rank1_resid_ratio_mc"] = gr["rank1_resid_ratio"]
    out["rank1_resid_ratio_de"] = rank1_resid(Wg / lin_r[kq][:, None])
    out["rows"] = rows
    out["n_pass"] = sum(rr["pass"] for rr in rows)
    out["n"] = len(rows)
    # assumption diagnostics
    out["diag"] = {"r_over_d": r / d, "r_over_deff": r * (psi ** 2).sum() / psi.sum() ** 2,
                   "r_tmax_over_tau": float(r * t.max() / tau), "tmax_over_tau": float(t.max() / tau),
                   "psi_max_over_mean": float(psi.max() / psi.mean()), "c_max_over_mean": float(c.max() / c.mean()),
                   "c_min_over_mean": float(c.min() / c.mean()), "psi_min_over_mean": float(psi.min() / psi.mean()),
                   "ab_at_scale": ab[len(ab) // 2].tolist()}
    return out


def main():
    torch.set_num_threads(4)
    ck = mc.Checkpoint(mc.CKPT)
    res = {}
    for stem in mc.SIDES:
        mcj = json.load(open(os.path.join(mc.OUTD, f"{stem}.json")))
        name, s, r, G, G1, G2, Cr, Cd, nb = mc.load_side(stem)
        f = mc.side(ck, mc.pair_index(name), s, "cand", dev=mc.dev)
        fp = dict(f); fp["lam"] = f["K"]
        res[stem] = {}
        for i, (lv, ff) in enumerate((("own", f), ("l1", fp))):
            x = mcj["levels"][lv]
            c, psi, a = spectra(stem, lv, ff, G, Cr, Cd, r, 1000 + i)
            o = audit_level(x, c, psi, a, mc.NU)
            o["spectra"] = {"c": c.tolist(), "psi": psi.tolist(), "a_col": a.tolist()}
            res[stem][lv] = o
            print(f"== {stem} {lv} r={r} d={len(psi)} deff mc/re {o['recon']['deff_mc']:.4f}/{o['recon']['deff_re']:.4f} "
                  f"tau {o['recon']['tau_mc']:.5g}/{o['recon']['tau_re']:.5g} quad {o['quad_rel_128_vs_256']:.1e} "
                  f"PASS {o['n_pass']}/{o['n']}", flush=True)
            print(f"   sep_rms mc {o['sep_rms_mc']:.3f} de {o['sep_rms_de']:.3f} | rank1 mc {o['rank1_resid_mc']:.4f} de {o['rank1_resid_de']:.4f}"
                  f" | rank1(ratio) mc {o['rank1_resid_ratio_mc']:.4f} de {o['rank1_resid_ratio_de']:.4f} | diag {json.dumps({k: round(v, 4) for k, v in o['diag'].items() if k != 'ab_at_scale'})}", flush=True)
            for rr in o["rows"]:
                lc = f" lin_check {rr['lin_check']:+.1e}" if "lin_check" in rr else ""
                print(f"   {rr['kind']:4s} {str(rr['idx']):12s} x/mean {str(np.round(rr['x_over_mean'], 4).tolist()):22s} "
                      f"mc {rr['mc']:+.4f}±{rr['se']:.4f} de {rr['de']:+.4f} err {rr['err']:+.4f} z {rr['z']:+6.1f} "
                      f"{'ok' if rr['pass'] else 'FAIL'}{lc}", flush=True)
            json.dump(res, open(os.path.join(OUT, "audit.json"), "w"))
    print("AUDIT_OK", sum(len(v) for v in res.values()), "levels")


if __name__ == "__main__":
    main()

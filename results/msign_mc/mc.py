"""Monte Carlo response of the polar step to a small signal (polar_step_flow.md §3, Proposition 2 and Remark 3).

Model (Y-whitened column coordinates, one factor side, r x d):
    F(X) = (X Xᵀ)^-1/2 X,   X = M + N,   N = √ν C_r^1/2 Z Ψ^1/2,   Z iid N(0,1) (r x d),
    Ψ = Sᵀ C_d S,  Y = S Sᵀ (S = diag(Dinv) X_trk from states.S_of; any square root of Y gives the same F up to a
        right orthogonal factor, so S stands in for Y^1/2 and M = Ḡ S),  ν = (1-β)/(1+β) = 0.0526 (β = 0.9),
    τ = ν tr Ψ.  C_r, C_d, Ḡ, Ḡ1, Ḡ2 = jfun.moments on shares bar250_s1, bar250_s2 (as results/msign_lin/check.py).
Linear prediction (Prop 2 in the noise-dominated limit): E[F(M)] ≈ (τ C_r)^-1/2 M; with signal, (S² + τ C_r)^-1/2 M,
    S² = PSD part of sym(Ḡ1 Y Ḡ2ᵀ) (split-half, check.py).

Coordinates. F is equivariant: F(Wᵀ X U) = Wᵀ F(X) U for orthogonal W, U. With C_r = W diag(c) Wᵀ and
Ψ = U diag(ψ) Uᵀ (ψ descending), N' = Wᵀ N U = √ν diag(√c) Z' diag(√ψ) with Z' iid N(0,1), so all draws are made in
the (C_r-eigen, Ψ-eigen) basis, where probe e_k u_jᵀ is the unit matrix entry (k, j).

Gain of a probe P = a bᵀ (‖a‖ = ‖b‖ = 1):  g(P) = E_N ⟨P, DF(N)[P]⟩ = lim_ε ⟨P, E[F(εP+N)] - E[F(-εP+N)]⟩ / (2ε).
  Estimator: the exact directional derivative per draw (Daleckii-Krein; R0 = N Nᵀ = Q Λ Qᵀ, â = Qᵀa, v̂ = Qᵀ N b):
      ⟨P, DF[P]⟩ = Σ_i â_i² λ_i^-1/2 + (â²)ᵀ Γ (v̂²) + (â∘v̂)ᵀ Γ (â∘v̂),  Γ_ik = -1 / (√λ_i √λ_k (√λ_i + √λ_k)).
  This is the ε→0 limit of the requested antithetic difference on the same Z; it is CHECKED against the antithetic
  finite difference (η = ε/scale = 1e-4, two eigh per probe) on the first chunk of draws (fd_check in the json).
  No model of the response enters: the estimator is the derivative of F itself, averaged over the simulated N.
Probes (per side, per level):
  col : a = Wᵀe (e a fixed random unit row vector), b = u_j, ~20 j spread over the Ψ spectrum;
        ratio_j = g_j / (aᵀ (τ diag c)^-1/2 a)  vs  ψ_j / mean ψ.
  row : a = e_k (C_r eigvecs, c descending), b = u_{j0}, j0 = the median-ψ column; ratio_k = g_k / (τ c_k)^-1/2.
  grid: a = e_k, b = u_j, k ∈ 5 row quantiles, j ∈ 5 column quantiles; separability residual
        sep_k,j = g_kj g_k0j0 / (g_k j0 g_k0 j) - 1 (k0, j0 = median c, median ψ), and ‖g - rank1(g)‖_F / ‖g‖_F (on g and on g / linear).
  lev : h_j = E[u_jᵀ Nᵀ (N Nᵀ)^-1 N u_j], the share of column u_j inside the noise row space (diagnostic).
  Draws in chunks of 64 until max SE/|g| ≤ 0.05 over all probes (min 256, max 8192 draws).
Real signal: E[F(M)] by MC for M = Ḡ S (all 100 batches) and for M1 = Ḡ1 S, M2 = Ḡ2 S (one share each).
  Draws split in two halves A/B so that MC noise does not inflate norms:
  sig_frac = ⟨Ē_A, Ē_B⟩ / r   (‖F‖_F² = r exactly, so this is the fraction of the step's energy in its mean),
  cos(E F, L) = ⟨Ē, L⟩ / (√⟨Ē_A, Ē_B⟩ ‖L‖) with L = (τC_r)^-1/2 M ("lin0") and (S²+τC_r)^-1/2 M ("lin").
  Cross-share (removes the Ḡ estimation noise of one share): sig_frac_x = ⟨E F(M1), E F(M2)⟩ / r.
Levels: "own" = the candidate's applied Y (states.side(..., "cand")); "l1" = the same with λ := K (ℓ := 1),
  as results/msign_lin/rowside_rules.py.

run:  source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
      OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 900 \
        python results/msign_mc/mc.py run L3_q_proj_A > results/msign_mc/L3_q_proj_A.log 2>&1     (one per side)
      python results/msign_mc/mc.py summary > results/msign_mc/summary.log                       (merges -> mc.json)
writes results/msign_mc/<stem>.json, results/msign_mc/mc.json
"""
import json
import math
import os
import sys
import time

import torch

ROOT = "/mnt/home/nghosh/lora"
OUTD = os.path.join(ROOT, "results/msign_mc")
sys.path.insert(0, os.path.join(ROOT, "results/msign_lin"))   # check.py's loaders (results dir, not a package)
from check import jfun, Checkpoint, pair_index, side, sym, CKPT, SHARES  # noqa: E402
from states import S_of  # noqa: E402  (check.py put results/common on sys.path)

SIDES = ["L3_q_proj_A", "L3_q_proj_B", "L3_down_proj_A", "L3_up_proj_B", "L3_v_proj_B"]
BETA = 0.9
NU = (1 - BETA) / (1 + BETA)
f64 = torch.float64
dev = torch.device("cuda" if torch.cuda.is_available() and
                   os.environ.get("MC_DEVICE", "cuda") == "cuda" else "cpu")
CHUNK, MIN_DRAWS, MAX_DRAWS, SE_TARGET = 64, 256, 8192, 0.05


def spread_idx(n, n_geo=14, n_lin=8):
    g = torch.unique(torch.round(torch.logspace(0, math.log10(n), n_geo, dtype=f64)).long() - 1)
    l = torch.round(torch.linspace(0, n - 1, n_lin, dtype=f64)).long()
    return sorted(set(g.tolist()) | set(l.tolist()))


def load_side(stem):
    parts = []
    for d_ in SHARES:
        o = torch.load(os.path.join(d_, stem + ".pt"), weights_only=False, map_location=dev)
        r = o["zsum_emp"].shape[0]; nh = o["n_half"]
        assert o["step"] == 250
        parts.append({"n": sum(nh), "sG": o["zsum_emp"].to(f64) * r ** 0.5, "sGG": o["rrsum_emp"].to(f64) * r,
                      "sGtG": (o["emp_h0"].to(f64) * nh[0] + o["emp_h1"].to(f64) * nh[1]) * r})
        name, s = o["name"], o["side"]
        del o
    G1 = jfun.moments(parts[:1], r)[0]
    G2 = jfun.moments(parts[1:], r)[0]
    G, Cr, Cd, nb = jfun.moments(parts, r)
    return name, s, r, G, G1, G2, Cr, Cd, nb


def rank1_resid(g):
    """‖g - best rank-1‖_F / ‖g‖_F."""
    sv = torch.linalg.svdvals(g)
    return (sv[1:].pow(2).sum().sqrt() / sv.norm()).item()


def isqrt_eig(lam, Q):
    return (Q * lam.clamp_min(lam.max() * 1e-14).rsqrt().unsqueeze(-2)) @ Q.mT


def gains(N, A, B):
    """Exact ⟨a bᵀ, DF(N)[a bᵀ]⟩ for probe columns A (r x P), B (d x P), batched over draws N (n x r x d)."""
    lam, Q = torch.linalg.eigh(N @ N.mT)
    lam = lam.clamp_min(lam.amax(-1, keepdim=True) * 1e-14)
    sl = lam.sqrt()
    Gam = -1.0 / (sl.unsqueeze(-1) * sl.unsqueeze(-2) * (sl.unsqueeze(-1) + sl.unsqueeze(-2)))   # n x r x r
    Ah = Q.mT @ A                       # n x r x P
    Vh = Q.mT @ (N @ B)                 # n x r x P
    t0 = (Ah ** 2 / sl.unsqueeze(-1)).sum(-2)
    t1 = ((Ah ** 2) * (Gam @ (Vh ** 2))).sum(-2)
    av = Ah * Vh
    t2 = (av * (Gam @ av)).sum(-2)
    lev = ((Vh ** 2) / lam.unsqueeze(-1)).sum(-2)      # bᵀNᵀR⁻¹Nb (b unit)
    return t0 + t1 + t2, lev


def fd_gains(N, A, B, eta=1e-4):
    """Antithetic finite difference with the same N: ⟨P, F(N+εP) - F(N-εP)⟩ / (2ε), P = a bᵀ, ε = η √(mean N²)."""
    eps = eta * N.pow(2).mean().sqrt().item()
    out = []
    for p in range(A.shape[1]):
        P = A[:, p:p + 1] @ B[:, p:p + 1].T
        vals = []
        for sgn in (1, -1):
            X = N + sgn * eps * P
            lam, Q = torch.linalg.eigh(X @ X.mT)
            F = isqrt_eig(lam, Q) @ X
            vals.append((F * P).sum((-2, -1)))
        out.append((vals[0] - vals[1]) / (2 * eps))
    return torch.stack(out, -1)


def polar_mean(M, c_s, psi_s, gen, n_draws, r, d):
    """Mean of F(M + N) over draws, kept as two halves A/B."""
    acc = [torch.zeros(r, d, dtype=f64, device=dev) for _ in range(2)]
    cnt = [0, 0]
    done = 0
    while done < n_draws:
        b = min(16, n_draws - done)
        Z = torch.randn(b, r, d, generator=gen, device=dev, dtype=f64)
        X = M + math.sqrt(NU) * c_s[:, None] * Z * psi_s[None, :]
        lam, Q = torch.linalg.eigh(X @ X.mT)
        F = isqrt_eig(lam, Q) @ X
        h = 0 if done < n_draws // 2 else 1
        acc[h] += F.sum(0); cnt[h] += b
        done += b
    return acc[0] / cnt[0], acc[1] / cnt[1]


def one_level(stem, level, f, G, G1, G2, Cr, Cd, r, seed):
    d = G.shape[1]
    S = S_of(f)                                         # Y = S Sᵀ
    Y = S @ S.T
    Psi = sym(S.T @ Cd @ S)
    psi, U = torch.linalg.eigh(Psi)
    psi, U = psi.flip(0).clamp_min(0), U.flip(1)
    c, W = torch.linalg.eigh(sym(Cr))
    c, W = c.flip(0).clamp_min(0), W.flip(1)
    trPsi = psi.sum().item()
    tau = NU * trPsi
    deff = trPsi ** 2 / (psi ** 2).sum().item()
    c_s, psi_s = c.sqrt(), psi.sqrt()
    gen = torch.Generator(device=dev).manual_seed(seed)
    e = torch.randn(r, generator=gen, device=dev, dtype=f64); e /= e.norm()
    a_col = W.T @ e
    I_r, I_d = torch.eye(r, dtype=f64, device=dev), torch.eye(d, dtype=f64, device=dev)
    j_col = spread_idx(d)
    k_row = spread_idx(r)
    j0 = d // 2
    kq = [round(q * (r - 1)) for q in (0.0, 0.25, 0.5, 0.75, 1.0)]
    jq = [0, round(0.01 * (d - 1)), round(0.1 * (d - 1)), j0, d - 1]
    probes = ([("col", a_col, j) for j in j_col] + [("row", I_r[:, k], j0) for k in k_row] +
              [("grid", I_r[:, k], j) for k in kq for j in jq])
    A = torch.stack([p[1] for p in probes], 1)
    B = torch.stack([I_d[:, p[2]] for p in probes], 1)
    lin_col = (a_col ** 2 / (tau * c).sqrt()).sum().item()
    lin = torch.tensor([lin_col] * len(j_col) + [(tau * c[k]).rsqrt().item() for k in k_row] +
                       [(tau * c[k]).rsqrt().item() for k in kq for j in jq], dtype=f64)

    # FD check on 16 draws for 6 probes (3 col: top / median / bottom psi, 3 row: top / median / bottom c)
    Z = torch.randn(16, r, d, generator=gen, device=dev, dtype=f64)
    N = math.sqrt(NU) * c_s[:, None] * Z * psi_s[None, :]
    sel = [0, len(j_col) // 2, len(j_col) - 1, len(j_col), len(j_col) + len(k_row) // 2, len(j_col) + len(k_row) - 1]
    ga, _ = gains(N, A[:, sel], B[:, sel])
    gf = fd_gains(N, A[:, sel], B[:, sel])
    fd_check = {"max_rel_diff_per_draw": ((ga - gf).abs() / ga.abs()).max().item(), "probes": sel}
    del Z, N

    s1 = torch.zeros(len(probes), dtype=f64, device=dev); s2 = torch.zeros_like(s1)
    l1 = torch.zeros_like(s1)
    n = 0
    t0 = time.perf_counter()
    while True:
        Z = torch.randn(CHUNK, r, d, generator=gen, device=dev, dtype=f64)
        N = math.sqrt(NU) * c_s[:, None] * Z * psi_s[None, :]
        g, lev = gains(N, A, B)
        s1 += g.sum(0); s2 += (g ** 2).sum(0); l1 += lev.sum(0); n += CHUNK
        del Z, N
        mean = s1 / n
        se = ((s2 / n - mean ** 2).clamp_min(0) / (n - 1)).sqrt()
        worst = (se / mean.abs()).max().item()
        if n >= MIN_DRAWS and (worst <= SE_TARGET or n >= MAX_DRAWS):
            break
    t_probe = time.perf_counter() - t0
    mean, se, lev = mean.cpu(), se.cpu(), (l1 / n).cpu()
    ratio = mean / lin
    psin = (psi / psi.mean()).cpu()
    cn = (c / c.mean()).cpu()
    nc, nr = len(j_col), len(k_row)
    col = [{"j": j, "psi_over_mean": psin[j].item(), "g": mean[i].item(), "se": se[i].item(), "ratio": ratio[i].item(),
            "lev": lev[i].item()} for i, j in enumerate(j_col)]
    row = [{"k": k, "c_over_mean": cn[k].item(), "g": mean[nc + i].item(), "se": se[nc + i].item(),
            "ratio": ratio[nc + i].item(), "lev": lev[nc + i].item()} for i, k in enumerate(k_row)]
    gg = mean[nc + nr:].reshape(5, 5)
    gse = se[nc + nr:].reshape(5, 5)
    k0, j0i = 2, 3                                      # kq[2] = median c, jq[3] = j0
    pred = gg[:, j0i:j0i + 1] * gg[k0:k0 + 1, :] / gg[k0, j0i]
    sep = gg / pred - 1
    Usv, sv, Vsv = torch.linalg.svd(gg)
    rank1 = sv[0] * Usv[:, :1] @ Vsv[:1, :]
    grid = {"k": kq, "j": jq, "c_over_mean": [cn[k].item() for k in kq], "psi_over_mean": [psin[j].item() for j in jq],
            "g": gg.tolist(), "se_rel": (gse / gg.abs()).tolist(), "ratio": (gg / lin[nc + nr:].reshape(5, 5)).tolist(),
            "sep": sep.tolist(), "sep_max_abs": sep.abs().max().item(),
            "sep_rms": sep.pow(2).mean().sqrt().item(),
            "rank1_resid": ((gg - rank1).norm() / gg.norm()).item(),
            "rank1_resid_ratio": rank1_resid(gg / lin[nc + nr:].reshape(5, 5))}

    # real signal
    t1 = time.perf_counter()
    Mfull, M1, M2 = [Wt for Wt in (W.T @ (Gx @ S) @ U for Gx in (G, G1, G2))]
    S2 = sym(G1 @ Y @ G2.T)
    ev, EV = torch.linalg.eigh(S2)
    S2p = (EV * ev.clamp_min(0)) @ EV.T
    S2r = W.T @ S2p @ W                                   # in C_r-eigen row coords
    Rh = S2r + tau * torch.diag(c)
    lh, Qh = torch.linalg.eigh(sym(Rh))
    Lmap = isqrt_eig(lh, Qh)
    nd = int(os.environ.get("MC_REAL_DRAWS", 512))
    real = {"n_draws": nd}
    means = {}
    for key, M in (("full", Mfull), ("s1", M1), ("s2", M2)):
        Ea, Eb = polar_mean(M, c_s, psi_s, gen, nd, r, d)
        E = 0.5 * (Ea + Eb)
        means[key] = E
        en2 = (Ea * Eb).sum().item()                        # unbiased ‖E F‖² (MC noise removed)
        L0 = (tau * c).rsqrt()[:, None] * M
        L1 = Lmap @ M
        out = {"sig_frac": en2 / r, "sig_frac_naive": (E * E).sum().item() / r,
               "M_noise_ratio": (M.norm() ** 2 / (tau * c.sum())).item()}
        for nm, L in (("lin0", L0), ("lin", L1)):
            out[f"cos_{nm}"] = ((E * L).sum() / (math.sqrt(max(en2, 1e-300)) * L.norm())).item()
            out[f"norm2_{nm}_over_r"] = (L.norm() ** 2).item() / r
        real[key] = out
    real["sig_frac_x"] = (means["s1"] * means["s2"]).sum().item() / r
    real["cos_x"] = ((means["s1"] * means["s2"]).sum() / (means["s1"].norm() * means["s2"].norm())).item()
    t_real = time.perf_counter() - t1
    return {"stem": stem, "level": level, "l_own": f["l"].item(), "ell_applied": (f["K"] / f["lam"]).mean().item(), "r": r, "d": d, "deff": deff, "deff_over_r": deff / r,
            "tau": tau, "trPsi": trPsi, "psi_max_over_mean": psin[0].item(), "psi_top_share": (psi[0] / psi.sum()).item(),
            "c_max_over_mean": cn[0].item(), "c_min_over_mean": cn[-1].item(),
            "n_draws": n, "max_se_rel": worst, "fd_check": fd_check, "col": col, "row": row, "grid": grid,
            "real": real, "time_probe_s": t_probe, "time_real_s": t_real}


def fmt_level(x):
    out = [f"== {x['stem']} level={x['level']} (ℓ_own={x['l_own']:.4g}) r={x['r']} d={x['d']} deff/r={x['deff_over_r']:.3g} "
           f"ψmax/mean={x['psi_max_over_mean']:.3g} top share={x['psi_top_share']:.3g} draws={x['n_draws']} "
           f"maxSE/g={x['max_se_rel']:.3f} fd_check={x['fd_check']['max_rel_diff_per_draw']:.2e} "
           f"t={x['time_probe_s']:.0f}+{x['time_real_s']:.0f}s"]
    out.append("  col: ψ/mean  ratio  lev   | " + "  ".join(f"{c['psi_over_mean']:.3g}:{c['ratio']:.3f}/{c['lev']:.2f}"
                                                         for c in x["col"]))
    out.append("  row: c/mean  ratio  lev   | " + "  ".join(f"{c['c_over_mean']:.3g}:{c['ratio']:.3f}/{c['lev']:.2f}"
                                                         for c in x["row"]))
    g = x["grid"]
    out.append(f"  grid sep max|.|={g['sep_max_abs']:.3f} rms={g['sep_rms']:.3f} rank1_resid={g['rank1_resid']:.4f} (on ratios {g['rank1_resid_ratio']:.4f})")
    for i, k in enumerate(g["k"]):
        out.append(f"    c/mean {g['c_over_mean'][i]:.3g}: ratio " + " ".join(f"{v:.3f}" for v in g["ratio"][i]) +
                   " | sep " + " ".join(f"{v:+.3f}" for v in g["sep"][i]))
    rl = x["real"]
    for key in ("full", "s1", "s2"):
        o = rl[key]
        out.append(f"  real[{key}] sig_frac={o['sig_frac']:.4f} (naive {o['sig_frac_naive']:.4f}) |M|²/τtrC_r={o['M_noise_ratio']:.4f} "
                   f"cos_lin0={o['cos_lin0']:.4f} cos_lin={o['cos_lin']:.4f} |L0|²/r={o['norm2_lin0_over_r']:.4f} "
                   f"|L|²/r={o['norm2_lin_over_r']:.4f}")
    out.append(f"  real cross-share sig_frac_x={rl['sig_frac_x']:.4f} cos(EF(M1),EF(M2))={rl['cos_x']:.4f}")
    return "\n".join(out)


def run(stem):
    torch.set_num_threads(4)
    ck = Checkpoint(CKPT)
    assert ck.step == 250 and not ck.main_diag
    name, s, r, G, G1, G2, Cr, Cd, nb = load_side(stem)
    f = side(ck, pair_index(name), s, "cand", dev=dev)
    assert f["rule"] == "cand", f["rule"]
    fp = dict(f); fp["lam"] = f["K"]                    # ℓ := 1
    print(f"{stem} {name} side {s} r {r} n_batches {nb} nu {NU:.4f} device {dev}", flush=True)
    res = {"stem": stem, "name": name, "side": s, "ckpt": CKPT, "shares": SHARES, "nu": NU, "levels": {}}
    for i, (lv, ff) in enumerate((("own", f), ("l1", fp))):
        x = one_level(stem, lv, ff, G, G1, G2, Cr, Cd, r, seed=1000 + i)
        res["levels"][lv] = x
        print(fmt_level(x), flush=True)
        json.dump(res, open(os.path.join(OUTD, f"{stem}.json"), "w"), indent=1)
    print("MC_OK", stem, flush=True)


def summary():
    allr = {}
    for stem in SIDES:
        p = os.path.join(OUTD, f"{stem}.json")
        if os.path.exists(p):
            allr[stem] = json.load(open(p))
    json.dump(allr, open(os.path.join(OUTD, "mc.json"), "w"), indent=1)
    for stem, res in allr.items():
        for lv, x in res["levels"].items():
            col = x["col"]
            hi = [c["ratio"] for c in col if c["psi_over_mean"] >= 10]
            md = [c["ratio"] for c in col if 0.3 <= c["psi_over_mean"] <= 3]
            lo = [c["ratio"] for c in col if c["psi_over_mean"] < 0.3]
            mm = lambda v: f"{min(v):.3f}-{max(v):.3f}" if v else "  -  "
            print(f"{stem:15s} {lv:3s} deff/r {x['deff_over_r']:5.2f} ψmax/mean {x['psi_max_over_mean']:7.1f} "
                  f"col ratio top {col[0]['ratio']:.3f} | ψ/m≥10 {mm(hi)} | 0.3-3 {mm(md)} | <0.3 {mm(lo)} | "
                  f"row ratio {mm([c['ratio'] for c in x['row']])} | sep rms {x['grid']['sep_rms']:.3f} "
                  f"| real cos_lin0 {x['real']['full']['cos_lin0']:.3f} cos_lin {x['real']['full']['cos_lin']:.3f} "
                  f"sig_frac {x['real']['full']['sig_frac']:.4f} x {x['real']['sig_frac_x']:.4f}")
    print("SUMMARY_OK", len(allr), "of", len(SIDES))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        summary()

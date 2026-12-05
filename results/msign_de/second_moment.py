"""Second moment of the polar step: E[Π], Π = FᵀF = Xᵀ(XXᵀ)⁻¹X (docs/notes/msign_det_equiv.md §8).

DE (pure noise):   E[Π] ≈ Ψ(Ψ + κ)⁻¹,  Σ_j ψ_j/(ψ_j + κ) = r       (independent of C_r and ν)
DE (with signal):  E[Π_X] ≈ I − G⁻¹,  G = I + δT + Mᵀ(aC)⁻¹M,      (s → 0 limit of Proposition 3)
                   δ = tr(C [aC + M(I+δT)⁻¹Mᵀ]⁻¹),  a = tr(T G⁻¹),  T = νΨ.
All in the joint eigenbasis (rows: C_r, columns: Ψ), where pure-noise E[Π] is exactly diagonal (column sign flips).

Subcommands
  synth                       synthetic cases (full E[Π] matrix by MC; off-diagonal mass; signal correction)
  real <stem>                 one real side of results/msign_mc (both levels "own" and "l1"); MC of diag E[Π] with and
                              without the real signal M = Ḡ S, plus the cost read-outs of §9
  summary                     tables from results/msign_de/second_moment_*.json

run:  source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
      CUDA_VISIBLE_DEVICES="" MC_DEVICE=cpu OMP_NUM_THREADS=4 timeout 900 python results/msign_de/second_moment.py synth
      CUDA_VISIBLE_DEVICES="" MC_DEVICE=cpu OMP_NUM_THREADS=4 timeout 900 python results/msign_de/second_moment.py real L3_q_proj_A
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.optimize import brentq

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = "/mnt/home/nghosh/lora"


# ----------------------------------------------------------------------------- DE
def kappa_of(psi, r):
    """κ with Σ ψ/(ψ+κ) = r; needs #{ψ > 0} > r."""
    assert (psi > 0).sum() > r, "rank Ψ must exceed r"
    f = lambda lk: np.sum(psi / (psi + np.exp(lk))) - r
    lo, hi = np.log(psi[psi > 0].min()) - 40, np.log(psi.max()) + 40
    return float(np.exp(brentq(f, lo, hi, xtol=1e-14)))


def de_pi_noise(psi, r):
    k = kappa_of(psi, r)
    return psi / (psi + k), k


def de_pi_signal(Mp, c, t, iters=5000, tol=1e-13):
    """s→0 DE with signal; Mp in (C-eigen, T-eigen) coordinates. Returns (diag E[Π], G⁻¹ applier pieces, δ, a)."""
    r, d = Mp.shape
    # start from the pure-noise solution: δ = 1/κ_T, a = r/δ
    kT = kappa_of(t, r)
    dl, a = 1.0 / kT, r * kT
    for it in range(iters):
        Dd = 1 + dl * t
        Qr = np.linalg.inv(a * np.diag(c) + (Mp / Dd) @ Mp.T)
        dl_new = float(np.sum(c * np.diag(Qr)))
        # G⁻¹ = D⁻¹ − D⁻¹Mᵀ(aC + M D⁻¹ Mᵀ)⁻¹ M D⁻¹   (Woodbury, K⁻¹ = aC)
        MD = Mp / Dd
        inner = np.linalg.inv(a * np.diag(c) + MD @ Mp.T)
        a_new = float(np.sum(t / Dd) - np.trace(inner @ (MD * t) @ MD.T))
        err = abs(dl_new / dl - 1) + abs(a_new / a - 1)
        dl, a = math.sqrt(dl * dl_new), math.sqrt(a * a_new)
        if err < tol:
            break
    Dd = 1 + dl * t
    MD = Mp / Dd
    inner = np.linalg.inv(a * np.diag(c) + MD @ Mp.T)
    Ginv_diag = 1 / Dd - np.einsum("ij,ik,kj->j", MD, inner, MD)
    full = lambda: np.eye(d) - (np.diag(1 / Dd) - MD.T @ inner @ MD)
    return 1 - Ginv_diag, full, dl, a, it


# ----------------------------------------------------------------------------- synthetic
def synth(draws=int(os.environ.get('SM_DRAWS', 16000)), seed=0):
    import de
    rng = np.random.default_rng(seed)
    rows = []
    for (r, d, kc, kt) in [(32, 48, 10, 10), (32, 96, 10, 10), (32, 320, 10, 10), (32, 48, 10, 100)]:
        C, T, Uc, Ut, c, psi = de.make_case(r, d, kc, kt, rng)
        t = 0.071 * psi
        Ch = (Uc * np.sqrt(c)) @ Uc.T
        # (i) exact C-invariance of Π on one draw
        Z = rng.standard_normal((r, d))
        N1 = Ch @ Z @ np.diag(np.sqrt(t))
        N0 = Z @ np.diag(np.sqrt(psi))
        P1 = N1.T @ np.linalg.solve(N1 @ N1.T, N1)
        P0 = N0.T @ np.linalg.solve(N0 @ N0.T, N0)
        inv_err = float(np.linalg.norm(P1 - P0) / np.linalg.norm(P0))
        pde, kap = de_pi_noise(psi, r)
        G = rng.standard_normal((r, d))
        G *= np.sqrt(t.sum() * c.mean() * r / np.sum(G ** 2))   # ‖G‖² = r τ c̄  (as de.py Table 3)
        for kappa_sig in [0.0, 0.3, 1.0, 3.0]:
            Mp = kappa_sig * G                                   # already in (C-eigen, Ψ-eigen) coordinates
            s1 = np.zeros((d, d)); s2 = np.zeros((d, d))
            done = 0
            while done < draws:
                b = min(max(10, int(2e7 // (d * d))), draws - done)
                X = Mp + np.sqrt(c)[None, :, None] * rng.standard_normal((b, r, d)) * np.sqrt(t)[None, None, :]
                P = np.swapaxes(X, 1, 2) @ np.linalg.solve(X @ np.swapaxes(X, 1, 2), X)
                s1 += P.sum(0); s2 += (P ** 2).sum(0); done += b
            E = s1 / draws
            se = np.sqrt(np.clip(s2 / draws - E ** 2, 0, None) / draws)
            dg, dse = np.diag(E), np.diag(se)
            off = E - np.diag(dg)
            offse = se - np.diag(dse)
            if kappa_sig == 0:
                pred = np.diag(pde)
            else:
                _, full, dl, a, it = de_pi_signal(Mp, c, t)
                pred = full()
            pdg = np.diag(pred)
            z = (dg - pdg) / dse
            row = {"r": r, "d": d, "kappa_C": kc, "kappa_Psi": kt, "r_over_deff": float(r * (psi @ psi) / psi.sum() ** 2),
                   "stable_rank_over_r": float(psi.sum() / psi.max() / r), "kappa_sig": kappa_sig, "draws": draws,
                   "C_invariance_err": inv_err, "trace_DE": float(np.trace(pred)),
                   "diag_rel_err": float(np.linalg.norm(dg - pdg) / np.linalg.norm(dg)),
                   "diag_rel_se": float(np.linalg.norm(dse) / np.linalg.norm(dg)),
                   "diag_max_abs_z": float(np.abs(z).max()), "diag_rms_z": float(np.sqrt(np.mean(z ** 2))),
                   "full_rel_err": float(np.linalg.norm(E - pred) / np.linalg.norm(E)),
                   "full_rel_se": float(np.linalg.norm(se) / np.linalg.norm(E)),
                   "offdiag_mass_MC": float(np.linalg.norm(off) / np.linalg.norm(E)),
                   "offdiag_noise_floor": float(np.linalg.norm(offse) / np.linalg.norm(E)),
                   "offdiag_mass_DE": float(np.linalg.norm(pred - np.diag(pdg)) / np.linalg.norm(pred)),
                   "noise_form_rel_err": float(np.linalg.norm(E - np.diag(pde)) / np.linalg.norm(E)),
                   "trPsiPi_MC": float(np.sum(psi * dg)), "trPsiPi_DE": float(np.sum(psi * pdg)),
                   "trPsiPi_noiseDE": float(np.sum(psi * pde)),
                   "top_dir_MC": float(dg[np.argmax(psi)]), "top_dir_DE": float(pdg[np.argmax(psi)])}
            rows.append(row)
            print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    json.dump(rows, open(os.path.join(OUT, "second_moment_synth.json"), "w"), indent=1)


# ----------------------------------------------------------------------------- real sides
def real(stem, draws=1024, chunk=16):
    import torch
    sys.path.insert(0, os.path.join(ROOT, "results/msign_mc"))
    import mc  # noqa: E402  (reuses mc.load_side, states.side, S_of, as results/msign_audit/audit.py)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 4)))
    f64 = torch.float64
    dev = mc.dev
    ck = mc.Checkpoint(mc.CKPT)
    name, s, r, G, G1, G2, Cr, Cd, nb = mc.load_side(stem)
    f = mc.side(ck, mc.pair_index(name), s, "cand", dev=dev)
    fp = dict(f); fp["lam"] = f["K"]
    mcj = json.load(open(os.path.join(mc.OUTD, f"{stem}.json")))
    res = {"stem": stem, "name": name, "side": s, "levels": {}}
    for i, (lv, ff) in enumerate((("own", f), ("l1", fp))):
        t0 = time.perf_counter()
        S = mc.S_of(ff)
        Psi = mc.sym(S.T @ Cd @ S)
        psi, U = torch.linalg.eigh(Psi)
        psi, U = psi.flip(0).clamp_min(0), U.flip(1)
        c, W = torch.linalg.eigh(mc.sym(Cr))
        c, W = c.flip(0).clamp_min(0), W.flip(1)
        d = psi.shape[0]
        deff = (psi.sum() ** 2 / (psi ** 2).sum()).item()
        assert abs(deff - mcj["levels"][lv]["deff"]) < 1e-6 * deff, "reconstruction differs from the MC"
        t = mc.NU * psi
        Bd = (S @ U).pow(2).sum(0)                       # diag(Uᵀ SᵀS U): Frobenius weight of column j
        Mp = W.T @ (G @ S) @ U                           # real signal in (C-eigen, Ψ-eigen) coordinates
        csn = c / c.mean()
        gen = torch.Generator(device=dev).manual_seed(5000 + i)
        acc = {k: torch.zeros(d, dtype=f64) for k in ("h0", "h0sq", "hM", "hMsq")}
        acc_s = {k: 0.0 for k in ("cr0", "cr0sq", "crM", "crMsq", "fM_mean")}
        FM_sum = torch.zeros(r, d, dtype=f64)
        n = 0
        while n < draws:
            Z = torch.randn(chunk, r, d, generator=gen, dtype=f64, device=dev)
            Nn = c.sqrt()[:, None] * Z * t.sqrt()[None, :]
            for tag, X in (("0", Nn), ("M", Mp + Nn)):
                lam, Q = torch.linalg.eigh(X @ X.mT)
                QX = Q.mT @ X                              # b x r x d
                h = (QX ** 2 / lam[..., None]).sum(-2)     # diag Π
                Fh = QX / lam.sqrt()[..., None]            # F in the Q-rotated row basis: F = Q Fh
                FPsiF = (Fh * psi) @ Fh.mT                 # Fh Ψ Fhᵀ (r x r) in Q basis
                Cq = Q.mT @ torch.diag(csn) @ Q
                cr = (Cq * FPsiF).sum((-2, -1))            # tr(C̃ F Ψ Fᵀ)
                acc["h" + tag] += h.sum(0); acc["h" + tag + "sq"] += (h ** 2).sum(0)
                acc_s["cr" + tag] += cr.sum().item(); acc_s["cr" + tag + "sq"] += (cr ** 2).sum().item()
                if tag == "M":
                    FM_sum += (Q @ Fh).sum(0)
            n += chunk
        h0, hM = acc["h0"] / n, acc["hM"] / n
        se0 = ((acc["h0sq"] / n - h0 ** 2).clamp_min(0) / (n - 1)).sqrt()
        seM = ((acc["hMsq"] / n - hM ** 2).clamp_min(0) / (n - 1)).sqrt()
        cr0 = acc_s["cr0"] / n; cr0se = math.sqrt(max(acc_s["cr0sq"] / n - cr0 ** 2, 0) / (n - 1))
        crM = acc_s["crM"] / n
        EFM = FM_sum / n
        psin, tn = psi.cpu().numpy(), t.cpu().numpy()
        pde, kap = de_pi_noise(psin, r)
        pdM, _, dlM, aM, itM = de_pi_signal(Mp.cpu().numpy(), c.cpu().numpy(), tn)
        h0n, se0n, hMn, seMn, Bdn = h0.numpy(), se0.numpy(), hM.numpy(), seM.numpy(), Bd.cpu().numpy()
        z0 = (h0n - pde) / se0n
        zM = (hMn - pdM) / seMn
        lin = r * psin / psin.sum()                       # linear form's column weights (same trace r)
        # cost proxies per unit squared step norm (merged Frobenius rule, A8b): column-only and row-weighted
        cost = {"pol_DE": float(np.sum(psin * pde) / np.sum(Bdn * pde)),
                "pol_MC": float(np.sum(psin * h0n) / np.sum(Bdn * h0n)),
                "lin": float(np.sum(psin * lin) / np.sum(Bdn * lin)),
                "pol_MC_rowC": float(cr0 / np.sum(Bdn * h0n)),
                "pol_MC_rowC_se": float(cr0se / np.sum(Bdn * h0n))}
        top = {k: {"psi_over_mean": float(psin[k] / psin.mean()), "pol_DE": float(pde[k]), "pol_MC": float(h0n[k]),
                   "lin": float(lin[k])} for k in (0, 1, 4, 9)}
        topk = int(np.sum(psin >= 10 * psin.mean()))
        lv_out = {
            "r": r, "d": d, "deff_over_r": deff / r, "stable_rank_over_r": float(psin.sum() / psin.max() / r),
            "kappa_over_psimean": kap / float(psin.mean()), "draws": n,
            "noise": {"diag_rel_err": float(np.linalg.norm(h0n - pde) / np.linalg.norm(h0n)),
                      "diag_rel_se": float(np.linalg.norm(se0n) / np.linalg.norm(h0n)),
                      "max_abs_z": float(np.abs(z0).max()), "rms_z": float(np.sqrt(np.mean(z0 ** 2))),
                      "trace_MC": float(h0n.sum())},
            "signal": {"sig_frac_MC": float((EFM ** 2).sum().item() / r),
                       "diag_rel_err_DE": float(np.linalg.norm(hMn - pdM) / np.linalg.norm(hMn)),
                       "diag_rel_err_noiseDE": float(np.linalg.norm(hMn - pde) / np.linalg.norm(hMn)),
                       "diag_rel_se": float(np.linalg.norm(seMn) / np.linalg.norm(hMn)),
                       "max_abs_z": float(np.abs(zM).max()), "rms_z": float(np.sqrt(np.mean(zM ** 2))),
                       "rel_shift_MC": float(np.linalg.norm(hMn - h0n) / np.linalg.norm(h0n)),
                       "rel_shift_DE": float(np.linalg.norm(pdM - pde) / np.linalg.norm(pde)),
                       "trPsiPi_shift_MC": float(np.sum(psin * (hMn - h0n)) / np.sum(psin * h0n)),
                       "trPsiPi_shift_DE": float(np.sum(psin * (pdM - pde)) / np.sum(psin * pde)),
                       "rowC_shift_MC": float(crM / cr0 - 1), "de_iters": itM},
            "cost": cost, "top": top, "n_psi_ge_10mean": topk,
            "mass_top10_pol": float(pde[:10].sum() / r), "mass_top10_lin": float(lin[:10].sum() / r),
            "seconds": time.perf_counter() - t0}
        res["levels"][lv] = lv_out
        print(stem, lv, json.dumps(lv_out), flush=True)
        json.dump(res, open(os.path.join(OUT, f"second_moment_{stem}.json"), "w"), indent=1)
    print("SM_OK", stem, flush=True)


# ----------------------------------------------------------------------------- summary
def summary():
    rows = json.load(open(os.path.join(OUT, "second_moment_synth.json")))
    print("| r | d | r/d_eff | srank/r | κ_sig | e_diag | se_diag | max|z| | e_full | se_full | off_MC | off_floor | off_DE | e_noiseform |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for x in rows:
        print(f"| {x['r']} | {x['d']} | {x['r_over_deff']:.2f} | {x['stable_rank_over_r']:.2f} | {x['kappa_sig']} "
              f"| {x['diag_rel_err']:.4f} | {x['diag_rel_se']:.4f} | {x['diag_max_abs_z']:.1f} | {x['full_rel_err']:.4f} "
              f"| {x['full_rel_se']:.4f} | {x['offdiag_mass_MC']:.4f} | {x['offdiag_noise_floor']:.4f} "
              f"| {x['offdiag_mass_DE']:.4f} | {x['noise_form_rel_err']:.4f} |")
    print()
    sides = ["L3_q_proj_A", "L3_q_proj_B", "L3_down_proj_A", "L3_up_proj_B", "L3_v_proj_B"]
    R = {s: json.load(open(os.path.join(OUT, f"second_moment_{s}.json"))) for s in sides
         if os.path.exists(os.path.join(OUT, f"second_moment_{s}.json"))}
    print("| side | level | d | d_eff/r | srank/r | draws | e_diag | se_diag | max|z| | rms z | tr MC |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s, x in R.items():
        for lv, y in x["levels"].items():
            nz = y["noise"]
            print(f"| {s} | {lv} | {y['d']} | {y['deff_over_r']:.2f} | {y['stable_rank_over_r']:.2f} | {y['draws']} "
                  f"| {nz['diag_rel_err']:.4f} | {nz['diag_rel_se']:.4f} | {nz['max_abs_z']:.1f} | {nz['rms_z']:.2f} | {nz['trace_MC']:.2f} |")
    print()
    print("| side | level | χ_MC | shift_MC | shift_DE | e_sigDE | e_noiseDE | se | trΨΠ shift MC | DE | rowC shift MC |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s, x in R.items():
        for lv, y in x["levels"].items():
            g = y["signal"]
            print(f"| {s} | {lv} | {g['sig_frac_MC']:.3f} | {g['rel_shift_MC']:.4f} | {g['rel_shift_DE']:.4f} "
                  f"| {g['diag_rel_err_DE']:.4f} | {g['diag_rel_err_noiseDE']:.4f} | {g['diag_rel_se']:.4f} "
                  f"| {g['trPsiPi_shift_MC']:+.4f} | {g['trPsiPi_shift_DE']:+.4f} | {g['rowC_shift_MC']:+.4f} |")
    print()
    print("| side | level | ψ1/ψ̄ | h1 pol | h1 lin | top-10 mass pol | lin | cost pol DE | pol MC | lin | pol rowC |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for s, x in R.items():
        for lv, y in x["levels"].items():
            tp, cs = y["top"]["0"], y["cost"]
            print(f"| {s} | {lv} | {tp['psi_over_mean']:.1f} | {tp['pol_DE']:.3f} | {tp['lin']:.3f} "
                  f"| {y['mass_top10_pol']:.3f} | {y['mass_top10_lin']:.3f} | {cs['pol_DE']:.4g} | {cs['pol_MC']:.4g} "
                  f"| {cs['lin']:.4g} | {cs['pol_MC_rowC']:.4g} |")
    print()
    print("| side | ratio l1/own: pol DE | pol MC | lin | pol rowC |")
    print("|---|---|---|---|---|")
    for s, x in R.items():
        if len(x["levels"]) == 2:
            a, b = x["levels"]["l1"]["cost"], x["levels"]["own"]["cost"]
            print(f"| {s} | {a['pol_DE']/b['pol_DE']:.4f} | {a['pol_MC']/b['pol_MC']:.4f} | {a['lin']/b['lin']:.4f} "
                  f"| {a['pol_MC_rowC']/b['pol_MC_rowC']:.4f} |")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "synth":
        synth()
    elif cmd == "real":
        real(sys.argv[2], draws=int(os.environ.get("SM_DRAWS", 1024)))
    else:
        summary()

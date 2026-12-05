"""One-step optimal ridge θ* for the d-side preconditioner P̂ = (T̂ + θI)⁻¹ (docs/notes/theta_derivation_onestep.md).

Objective (trace form, g ~ N(0,T), H = T, lr optimal per step):
    D(θ)/d = (tr P̂T)² / (d · tr(P̂TP̂T))   ∈ (0, 1];  = 1 iff P̂ ∝ T⁻¹.
Truth T := T̄ = (T1+T2)/2 (plug-in; T̄ itself carries the noise of 96 blocks).

Arms per side and n_eff scale s ∈ {1, 8} (n = s·n_eff, n_eff = r_eff·(1+β)/(1-β)):
  emp±  : T̂ = T̄ ± a·D, a = sqrt(N_ema/N_half)/√2/√s, D = T1-T2 (measured noise, rescaled; |a| ≤ 1/2 keeps T̂ PSD,
          since T̄ + aD = (1/2+a)T1 + (1/2-a)T2). Two draws (±D); random sign flips in T̄'s eigenbasis leave D(θ)
          unchanged (they commute with T̄), so ±D are the only sign resamples of one D.
  wde   : Wishart deterministic equivalent on eig(T̄) with n samples (rows x ~ N(0,T)), formula in the note.
  wde_T1: same on eig(T1) (truth twice as noisy) -> sensitivity of θ* to the plug-in truth's own noise.
usage: python onestep.py validate | python onestep.py side <out_dir> <side> [<side> ...]
"""
import json
import os
import sys
import time

import numpy as np
import torch

BETA = 0.99
N_BLK = 48
TD = "/mnt/ceph/users/nghosh/theta_origin_T/"
GRID = np.logspace(-6, 1, 141)  # θ/τ̄, 20 points per decade (extended below the requested 1e-4 to bracket)
SCALES = (1, 8)


def de_curve(t, n, kgrid):
    """Wishart deterministic equivalent. t: eigenvalues of T (d,), n: samples, kgrid: κ values.
    Returns θ(κ) and D(κ)/d with D = df1²(1 - df2/n)/df2, θ = κ(1 - df1/n)."""
    t = t[None, :]
    k = kgrid[:, None]
    r = t / (t + k)
    df1 = r.sum(1)
    df2 = (r * r).sum(1)
    theta = kgrid * (1 - df1 / n)
    D = df1 ** 2 * (1 - df2 / n) / df2
    return theta, D / t.shape[1]


def de_opt(t, n, tau):
    """θ*/τ̄ of the deterministic equivalent: maximize over κ on a fine log grid, restricted to θ/τ̄ ∈ [1e-4, 10]."""
    kg = tau * np.logspace(-7, 2, 3601)
    th, D = de_curve(t, n, kg)
    ok = (th >= 1e-6 * tau) & (th <= 10 * tau)
    i = np.argmax(np.where(ok, D, -np.inf))
    return th[i] / tau, D[i], (th / tau, D)


def de_on_grid(t, n, tau, grid=GRID):
    kg = tau * np.logspace(-8, 3, 8001)
    th, D = de_curve(t, n, kg)
    return np.interp(np.log(grid), np.log(th / tau), D)


def emp_curve(lam, C, d, tau, grid=GRID):
    """lam, C: eigvals of T̂ and C = VᵀTV (truth in T̂'s eigenbasis). D/d on θ = grid·τ̄."""
    W = 1.0 / (lam[:, None] + grid[None, :] * tau)  # d x G
    tr1 = (np.diag(C)[:, None] * W).sum(0)
    tr2 = ((C * C) @ W * W).sum(0)
    return tr1 ** 2 / tr2 / d


def wptz_datadriven(lam, y, tau, grid=GRID):
    """R5: Wang-Pan-Tong-Zhu (Stat. Sinica 2015) Thm 4 data-driven loss from the eigenvalues lam of T̂ only.
    a1 = <l/(l+λ)>, a2 = <λl/(l+λ)²>, R̂1 = a1/(1-y a1), R̂2 = a1/(1-y a1)³ - a2/(1-y a1)⁴; 1 - L_n = R̂1²/R̂2,
    the estimate of D/d in (2). Returns (θ*/τ̄ refined, curve of 1 - L_n on grid)."""
    lam = np.clip(lam, 0, None)[:, None]
    lt = grid[None, :] * tau
    a1 = (lam / (lam + lt)).mean(0)
    a2 = (lt * lam / (lam + lt) ** 2).mean(0)
    q = 1 - y * a1
    R1 = a1 / q
    R2 = a1 / q ** 3 - a2 / q ** 4
    cur = R1 ** 2 / R2
    return peak(grid, cur)[0], cur


def peak(grid, D):
    """argmax on the log grid, refined by a parabola in log θ through the 3 points around it."""
    i = int(np.argmax(D))
    if 0 < i < len(grid) - 1:
        x = np.log(grid[i - 1:i + 2]); y = D[i - 1:i + 2]
        a, b, _ = np.polyfit(x, y, 2)
        if a < 0:
            return float(np.exp(-b / (2 * a))), float(D[i]), i
    return float(grid[i]), float(D[i]), i


def validate():
    """Deterministic equivalent vs Wishart Monte Carlo on synthetic spectra (d=512)."""
    rng = np.random.default_rng(0)
    d = 512
    for name, t in [("power1.5", np.arange(1, d + 1) ** -1.5), ("spike16+bulk", np.r_[np.full(16, 100.0), np.ones(d - 16)]),
                    ("power1.0", np.arange(1, d + 1) ** -1.0)]:
        tau = t.mean()
        for n in (2000, 8000):
            Ds = []
            for _ in range(4):
                X = rng.standard_normal((n, d)) * np.sqrt(t)
                Th = X.T @ X / n
                lam, V = np.linalg.eigh(Th)
                C = (V * t) @ V.T  # VᵀTV with T diagonal: C = Vᵀ diag(t) V
                C = V.T @ (t[:, None] * V)
                Ds.append(emp_curve(lam, C, d, tau))
            Dmc = np.mean(Ds, 0)
            Dde = de_on_grid(t, n, tau)
            pm, _, _ = peak(GRID, Dmc)
            pd, _, _ = peak(GRID, Dde)
            sel = slice(0, len(GRID), 20)
            print(f"{name:14s} n={n:5d} γ={d/n:.3f}  θ*/τ̄ MC {pm:.4g}  DE {pd:.4g}   max|ΔD/d| {np.abs(Dmc-Dde).max():.2e}"
                  f"  D/d MC {np.round(Dmc[sel],4)}  DE {np.round(Dde[sel],4)}", flush=True)
            # g-MC check of the trace approximation at the DE optimum
            lam, V = np.linalg.eigh(Th)
            P = (V / (lam + pd * tau)) @ V.T
            g = rng.standard_normal((4000, d)) * np.sqrt(t)
            Pg = g @ P
            ratio = (Pg * g).sum(1) ** 2 / ((Pg * Pg * t).sum(1))
            print(f"    g-MC E[ratio]/d {ratio.mean()/d:.4f}  trace form {emp_curve(lam, V.T @ (t[:, None] * V), d, tau, np.array([pd]))[0]:.4f}")


def side(out_dir, names, dev):
    os.makedirs(out_dir, exist_ok=True)
    for nm in names:
        t0 = time.time()
        TT = torch.load(TD + nm.replace("|", "_") + ".pt", map_location="cpu", weights_only=False)
        T1, T2 = TT["T1"].to(dev, torch.float64), TT["T2"].to(dev, torch.float64)
        d = T1.shape[0]
        Tb = 0.5 * (T1 + T2); D = T1 - T2
        tau = (torch.trace(Tb) / d).item()
        dd = (D * D).sum().item()
        N_half = dd / 2; V_blk = N_BLK * N_half; N_ema = V_blk * (1 - BETA) / (1 + BETA)
        r_eff = ((d * tau) ** 2 + (Tb * Tb).sum().item()) / V_blk
        n_eff = r_eff * (1 + BETA) / (1 - BETA)
        tb = torch.linalg.eigvalsh(Tb)
        t1 = torch.linalg.eigvalsh(T1).clamp_min(0).cpu().numpy()
        tbn = tb.clamp_min(0).cpu().numpy()
        rec = dict(side=nm, d=d, tau=tau, r_eff=r_eff, n_eff=n_eff, lam_max=tbn[-1] / tau, lam_min=tbn[0] / tau,
                   inv_mean=float(np.mean(tau / tbn)), inv2_mean=float(np.mean((tau / tbn) ** 2)),
                   pr=float(tbn.sum() ** 2 / (tbn ** 2).sum()), grid=GRID.tolist(), arms={},
                   # R3 (Granziol-Baskerville (15), target τ̄I): θ = E‖T̂-T‖²_F / tr T = N_ema / tr T; ≡ γτ̄(1 + 1/PR)
                   r3=N_ema / (d * tau) / tau, inv_pr=(Tb * Tb).sum().item() / (d * tau) ** 2)
        a0 = (N_ema / N_half) ** 0.5 / 2 ** 0.5
        for s in SCALES:
            n = s * n_eff
            g = d / n
            de_th, de_D, _ = de_opt(tbn, n, tau)
            de1_th, _, _ = de_opt(t1, n, tau)
            arms = {"wde": dict(theta=de_th, Dmax=de_D, curve=de_on_grid(tbn, n, tau).tolist()),
                    "wde_T1": dict(theta=de1_th)}
            for sg in (+1, -1):
                a = sg * a0 / s ** 0.5
                Th = Tb + a * D
                lam, V = torch.linalg.eigh(Th)
                C = V.T @ Tb @ V
                cur = emp_curve(lam.cpu().numpy(), C.cpu().numpy(), d, tau)
                pth, pD, _ = peak(GRID, cur)
                r5, r5cur = wptz_datadriven(lam.cpu().numpy(), g, tau)
                arms["emp" + ("+" if sg > 0 else "-")] = dict(theta=pth, Dmax=pD, curve=cur.tolist(),
                                                               lam_min=lam[0].item() / tau, r5=r5,
                                                               r5_curve=r5cur.tolist())
                del Th, lam, V, C
            e = np.mean([arms["emp+"]["curve"], arms["emp-"]["curve"]], 0)
            pth, pD, _ = peak(GRID, e)
            arms["emp"] = dict(theta=pth, Dmax=pD)
            # D at the reference rules (emp mean curve)
            arms["emp"]["D_at_gamma"] = float(np.interp(np.log(g), np.log(GRID), e))
            arms["emp"]["r5"] = float(np.exp(np.mean(np.log([arms["emp+"]["r5"], arms["emp-"]["r5"]]))))
            arms["emp"]["D_at_r5"] = float(np.interp(np.log(arms["emp"]["r5"]), np.log(GRID), e))
            arms["emp"]["D_at_r3"] = float(np.interp(np.log(rec["r3"] / s), np.log(GRID), e))
            arms["emp"]["D_at_basin"] = [float(np.interp(np.log(c), np.log(GRID), e)) for c in (0.028, 0.05, 0.1125)]
            rec["arms"][str(s)] = dict(gamma=g, n=n, **arms)
            print(f"SIDE {nm} d={d} s={s} γ={g:.4f} emp θ*/τ̄={pth:.4g} (+{arms['emp+']['theta']:.3g}/-"
                  f"{arms['emp-']['theta']:.3g}) wde={de_th:.4g} wde_T1={de1_th:.4g} R5={arms['emp']['r5']:.4g} R3={rec['r3']/s:.4g} ratio_emp={pth/g:.3g}", flush=True)
        rec["sec"] = time.time() - t0
        json.dump(rec, open(os.path.join(out_dir, nm.replace("|", "_") + ".json"), "w"))
        print(f"SIDE_OK {nm} {rec['sec']:.1f}s", flush=True)
        del T1, T2, Tb, D


if __name__ == "__main__":
    if sys.argv[1] == "validate":
        validate()
    else:
        side(sys.argv[2], sys.argv[4:], sys.argv[3])

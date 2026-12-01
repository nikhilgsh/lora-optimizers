"""Non-perturbative check of l6_analyze's θ shift: exact final loss (theta_derivation (1)-(3), χ = 1, κ_j = τ_j/c_T,
σ̄ = 4e-4) with a full coupled curvature κ = D^½(I + E)D^½ on the side's whole spectrum, E symmetric Gaussian on the
band x band entries with per-entry variance rowmass/(|B|-1) (rowmass from l6_analyze, raw and noise-corrected),
zero elsewhere. A random E is the unstructured case of the measured mass; the real block is PSD with λ_min(ρ) ≈ 0.9.
Exact loss per θ: M = 2S Y^½ κ Y^½ = Q Λ Qᵀ; E m_k² = Σ_l (Qᵀ Y^-½ κ⁻¹)_kl² σ̄ τ_l; ν̃_k = Σ_l Q_lk² y_l τ_l;
L = Σ_k ½ Λ_k/(2S) (E m_k² e^-Λ_k + c₁ ν̃_k φ(Λ_k)). With E = 0 this is l6_analyze.diag_loss (checked).
usage: python l6_surrogate.py [n_sides] ; CPU, d = 2048 sides only (one eigh per θ)."""
import json
import math
import sys

import numpy as np
import torch

sys.path.insert(0, "/mnt/home/nghosh/lora/results/link_L6")      # bootstrap: sibling scratch module, not a package
from l6_analyze import SIG, NU, diag_loss, phi  # noqa: E402


def full_loss(th, tau, cT, S, c1, E):
    y = 1 / (tau + th)
    y = y / math.sqrt(NU * (tau * y * y).sum())
    dk = np.sqrt(tau / cT)
    K = dk[:, None] * (np.eye(len(tau)) + E) * dk[None, :]
    sy = np.sqrt(y)
    M = 2 * S * sy[:, None] * K * sy[None, :]
    lam, Q = np.linalg.eigh(M)
    Kinv = np.linalg.inv(K)
    A = Q.T @ (Kinv / sy[:, None])
    Em2 = (A ** 2) @ (SIG * tau)
    nut = (Q ** 2).T @ (y * tau)
    lam = np.maximum(lam, 1e-300)
    return float((0.5 * lam / (2 * S) * (Em2 * np.exp(-lam) + c1 * nut * phi(lam))).sum()), float(lam.min())


def main(nmax):
    summ = {f"{r['layer']}|{r['module']}|{r['AB']}": r for r in json.load(open(
        "/mnt/home/nghosh/lora/results/link_L6/summary.json"))}
    recs = {}
    for p in sorted(__import__("glob").glob("/mnt/home/nghosh/lora/results/link_L6/s4500_*.pt")):
        for k, rec in torch.load(p, weights_only=False)["sides"].items():
            recs[f"{rec['layer']}|{rec['module']}|{rec['side']}"] = rec
    rng = np.random.default_rng(0)
    done = 0
    for key, rec in recs.items():
        if len(rec["tau"]) != 2048 or key not in summ or done >= nmax:
            continue
        tau = np.asarray(rec["tau"], float)
        tau = np.maximum(tau, tau[tau > 0].min())
        band = np.asarray(rec["band"], int)
        cT, S, thf = rec["c_T"], rec["S"], rec["theta_fam"]
        c1 = 2 * SIG * S ** 2 / rec["Z"]
        grid = thf * np.exp(np.linspace(-math.log(4), math.log(4), 25))
        L0 = np.array([full_loss(t, tau, cT, S, c1, np.zeros((len(tau), len(tau))))[0] for t in grid])
        Ld = np.array([diag_loss(t, tau, cT, S, c1)[0] for t in grid])
        assert np.allclose(L0, Ld, rtol=1e-6), "full_loss(E=0) != diag_loss"

        def amin(arr):
            k = int(arr.argmin())
            if 0 < k < len(grid) - 1:
                cf = np.polyfit(np.log(grid[k - 1:k + 2]), arr[k - 1:k + 2], 2)
                return math.exp(-cf[1] / (2 * cf[0])) if cf[0] > 0 else grid[k]
            return grid[k]
        thd = amin(Ld)
        out = [key]
        for tag in ("rowmass_B", "rowmass_B_xc"):
            rm = summ[key][tag]
            E = np.zeros((len(tau), len(tau)))
            g = rng.standard_normal((len(band), len(band))) * math.sqrt(rm / (len(band) - 1))
            g = (g + g.T) / math.sqrt(2)
            np.fill_diagonal(g, 0)
            E[np.ix_(band, band)] = g
            vals = [full_loss(t, tau, cT, S, c1, E) for t in grid]
            Lf = np.array([v[0] for v in vals])
            out.append(f"{tag} {rm:.3f}: θ_E/θ_diag {amin(Lf) / thd:.3f} (pert. {summ[key].get('theta_ratio_' + ('raw' if tag == 'rowmass_B' else 'xc'), float('nan')):.3f}), "
                       f"λ_min(I+E) {np.linalg.eigvalsh(np.eye(len(band)) + g).min():.2f}")
        print("  ".join(out), flush=True)
        done += 1
    print("SURROGATE_OK")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)

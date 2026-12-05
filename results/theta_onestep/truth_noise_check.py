"""Plug-in truth bias: take S = eig(T̄) as a known spectrum, draw Wishart 'truth estimates' with the noise of T̄
(n_T = 96·r_eff) and of T1 (48·r_eff), and compare the Wishart-DE θ* (n = n_eff) computed on the noisy spectra with the
one on S. Tests whether the plug-in biases θ* and whether ln θ*(0) ≈ 2 ln θ*(T̄) - ln θ*(T1) recovers it.
usage: python truth_noise_check.py <side> [...]"""
import json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])  # bootstrap: sibling script module, not a package
from onestep import de_opt, TD, N_BLK, BETA
import torch
import os
DEV = os.environ.get("DEV", "cpu")
gen = torch.Generator(device=DEV); gen.manual_seed(1)
for nm in sys.argv[1:]:
    TT = torch.load(TD + nm.replace("|", "_") + ".pt", map_location="cpu", weights_only=False)
    T1, T2 = TT["T1"].to(DEV, torch.float64), TT["T2"].to(DEV, torch.float64)
    d = T1.shape[0]; Tb = 0.5 * (T1 + T2); D = T1 - T2
    tau = (torch.trace(Tb) / d).item(); V_blk = N_BLK * (D * D).sum().item() / 2
    r_eff = ((d * tau) ** 2 + (Tb * Tb).sum().item()) / V_blk
    n_eff = r_eff * (1 + BETA) / (1 - BETA)
    S = torch.linalg.eigvalsh(Tb).clamp_min(0).cpu().numpy()
    th_true = de_opt(S, n_eff, tau)[0]
    out = {}
    for lab, nT in (("Tbar", 2 * N_BLK * r_eff), ("T1", N_BLK * r_eff)):
        nT = int(round(nT))
        St = torch.as_tensor(S, device=DEV)
        X = torch.randn(nT, d, device=DEV, dtype=torch.float64, generator=gen) * St.sqrt()
        Sh = torch.linalg.eigvalsh(X.T @ X / nT).clamp_min(0).cpu().numpy()
        del X
        out[lab] = de_opt(Sh, n_eff, Sh.mean())[0]
    x = out["Tbar"] ** 2 / out["T1"]
    print(f"{nm} d={d} θ*/τ̄ true-spectrum {th_true:.4g} | plug-in(T̄-noise) {out['Tbar']:.4g} ({out['Tbar']/th_true:.2f}x) "
          f"| plug-in(T1-noise) {out['T1']:.4g} ({out['T1']/th_true:.2f}x) | extrapolated {x:.4g} ({x/th_true:.2f}x)", flush=True)
    with open(__file__.rsplit("/", 1)[0] + "/truth_noise.jsonl", "a") as f:
        f.write(json.dumps(dict(side=nm, d=d, true=th_true, plug_Tbar=out["Tbar"], plug_T1=out["T1"],
                                cal=th_true / out["Tbar"])) + "\n")

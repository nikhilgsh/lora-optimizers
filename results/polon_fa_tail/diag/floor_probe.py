"""Where does the FA tail's head diagonal h exceed diag T + θ? Hooks LowRankCurvatureWhitenLoRA._refresh_write under
--lowrank_fa_tail and, per store (shape group x side) at each refresh, takes the member with the most negative
unfloored tail (x + θ - h) / θ and records, at its worst coordinate i (all in x units, coordinates of the whitener Ψ_o):

  x_i, θ, Ψ_o,i, h_i;  s_i = x_i / Ψ_o,i + θ / Ψ_o,i  (diag of the whitened target S = Ψ_o^-1/2 Σ* Ψ_o^-1/2);
  c_i = diag(Qg Kfull Qgᵀ)_i  (the span matrix the KL selection sees; split into its sketch part ct_i (Nyström) and
        its θ-projection part cθ_i, against x_i / Ψ_o,i and θ / Ψ_o,i);
  w_i = Σ_kept U_ij² κ_j  (the kept head's whitened diagonal: h_i = Ψ_o,i (w_i - Σ_kept U_ij²));
  ‖P_i‖² = Σ_m Qg_im²  (how much of e_i lies in the sketch span);
  the hand recompute of h_i from the state written by the refresh: diag(Σ̂) - Ψ_new with
  Σ̂ = Ψ_new^1/2 (I + U'(K' - I)U'ᵀ) Ψ_new^1/2 from the stored (dequantized) U', K' and Dw / max q.
For exact eigenpairs of S, w_i <= s_i (so x + θ - h >= 0); w_i >> s_i means the head is the Rayleigh-Ritz compression
of S onto a non-invariant span, not a units error.

Usage: python floor_probe.py <out.json> -- <train_lora.py argv>
"""
import json
import os
import runpy
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)    # bootstrap: patch the package before train_lora.py runs it as __main__
from lora_playground import optim as O  # noqa: E402

out_path, argv = sys.argv[1], sys.argv[sys.argv.index("--") + 1:]
REC = []
_orig = O.LowRankCurvatureWhitenLoRA._refresh_write


@torch.no_grad()
def _hooked(self, idxs, js, side, s, step, jt, Qg, Kfull, raw, floor, d, k, ell, dmm=None, over=None, fa=None):
    if fa is None:
        return _orig(self, idxs, js, side, s, step, jt, Qg, Kfull, raw, floor, d, k, ell, dmm=dmm, over=over)
    Kt, psi_o, th, xr, qmax, _ = (v.clone() for v in fa)     # Kt: the Nyström core (no fill)
    cdiag = xr / psi_o
    lam, V = torch.linalg.eigh(0.5 * (Kfull + Kfull.transpose(-2, -1)))
    lam = lam.clamp_min(1e-8)
    sel = torch.argsort(lam - 1 - lam.log(), dim=-1, descending=True)[:, :k]
    kap = torch.gather(lam, 1, sel)
    U = Qg @ torch.gather(V, 2, sel.unsqueeze(1).expand(-1, V.shape[1], -1))
    h = psi_o * (U.square() * (kap - 1.0).unsqueeze(-2)).sum(-1)
    tail = (xr + th.unsqueeze(-1) - h) / th.unsqueeze(-1)
    t = int(tail.amin(-1).argmin())
    i = int(tail[t].argmin())
    Qt = Qg[t]
    c_full = ((Qt @ Kfull[t]) * Qt).sum(-1)
    c_t = ((Qt @ Kt[t]) * Qt).sum(-1)
    w = (U[t].square() * kap[t]).sum(-1)
    pos = kap[t] > 1
    h_pos = psi_o[t] * (U[t][:, pos].square() * (kap[t][pos] - 1)).sum(-1)
    js_t = js[t]
    _orig(self, idxs, js, side, s, step, jt, Qg, Kfull, raw, floor, d, k, ell, dmm=dmm, over=over, fa=fa)
    Un = self._U(s)[js_t].float()
    Kn = s["K"][js_t].float()
    psi_n = s["Dw"][js_t] / qmax[t]
    h_hand = psi_n * (Un.square() * (Kn - 1)).sum(-1)       # diag(Σ̂) - Ψ_new
    sdiag = cdiag[t] + th[t] / psi_o[t]
    lead = torch.argsort(tail[t])[:8]
    REC.append({
        "step": int(step), "side": side, "d": d, "member": int(idxs[js_t]),
        "worst_tail_over_theta": tail[t, i].item(), "median_tail_over_theta": tail[t].median().item(),
        "frac_tail_below_theta": (tail[t] < 1).float().mean().item(),
        "theta": th[t].item(), "x_i": xr[t, i].item(), "psi_o_i": psi_o[t, i].item(), "h_i": h[t, i].item(),
        "h_pos_i": h_pos[i].item(), "h_hand_i": h_hand[i].item(),
        "s_i": sdiag[i].item(), "c_i": c_full[i].item(), "ct_i": c_t[i].item(), "x_over_psi_i": cdiag[t, i].item(),
        "ctheta_i": (c_full - c_t)[i].item(), "theta_over_psi_i": (th[t] / psi_o[t, i]).item(),
        "w_i": w[i].item(), "P_i": Qt[i].square().sum().item(),
        "w_over_s_max": (w / sdiag).max().item(), "w_over_s_median": (w / sdiag).median().item(),
        "c_over_s_max": (c_full / sdiag).max().item(), "ct_over_x_psi_max": (c_t / cdiag[t]).max().item(),
        "h_hand_vs_h_rel": ((h_hand - h[t]).norm() / h[t].norm()).item(),
        "kept_kappa_max": kap[t].max().item(), "kept_kappa_min": kap[t].min().item(),
        "s_max": sdiag.max().item(), "psi_o_min_over_theta": (psi_o[t] / th[t]).min().item(),
        "worst8": [[int(c), round(tail[t, c].item(), 2), round(w[c].item(), 3), round(sdiag[c].item(), 3)]
                   for c in lead],
    })
    print(json.dumps({"event": "fa_floor_probe", **REC[-1]}), flush=True)


O.LowRankCurvatureWhitenLoRA._refresh_write = _hooked
sys.argv = [os.path.join(ROOT, "train_lora.py")] + argv
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    json.dump(REC, open(out_path, "w"), indent=1)

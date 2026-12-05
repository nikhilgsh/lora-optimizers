"""Input (d) side: would an E[xxᵀ]-based metric move step energy toward higher- or lower-SNR directions than the
gradient-moment metric the Nystrom recipe uses? d-side mirror of scripts/diag/rside_snr.py.

Inputs: the accumulators of scripts/diag/dside_kl_fit.py (one or more disjoint data blocks of one checkpoint, merged),
per pair: M microbatch factor gradients g_i (r x d_in, each 1/accum of a microbatch-mean gradient; B128 = accum
microbatches) through H = Σ g_iᵀ g_i, S = Σ g_i; Sx = E[xxᵀ]; the checkpoint's applied metric (D, U, K).

SNR along a unit direction e ∈ R^{d_in} (rside_snr.StreamSNR with the M microbatches as draws, rescaled to one B128 draw):
    s²  = (eᵀHe − ‖Se‖²/M) / (M − 1)            per-microbatch noise of p = g e ∈ R^r
    μ²  = ‖Se/M‖² − s²/M                        signal (unbiased)
    SNR = accum · μ² / s²                        per-B128-draw SNR (mean x accum, variance x accum)
Basis e_j: eigenvectors of Sx (metric-independent) and, as a check of basis dependence, of Q* = T (dside_kl_fit.ustat_T)
held out: eigenvectors of the even-microbatch half's T, SNR from the odd half (a basis fit to the same gradients selects
noise directions and drives their measured SNR below zero).

Step under metric Mx (one-sided recipe direction, optim.py:2025: D_A = msign(M̂_A Q^-1/2) Q^-1/2, r side identity),
fed the B128 mean gradient Ḡ = accum · S / M, with W = damp(Mx)^-1/2 (structure_kl.damp, δ = precond_delta):
    polar   Δ = msign(Ḡ W) W        linear  Δ = Ḡ W         (both normalized to unit Frobenius; the merged rule
                                                              sets the size, so only the direction matters and the
                                                              scale of Mx cancels)
    Mx ∈ {Q* = T, nys = D^1/2 (I + U(K−I)Uᵀ) D^1/2 from the checkpoint, Sx, I}.
share_j = ‖Δ e_j‖² / ‖Δ‖²;  E_snr = Σ_j share_j SNR_j  (rside_snr's SNR-weighted step energy);
q_top / q_bot = Σ share_j over the top / bottom quartile of directions by SNR_j (uniform: 0.25).

Usage: python scripts/diag/dside_snr.py --acc 562=/a.pt,/b.pt --acc 1125=/c.pt,/d.pt --out_dir results/dside_kl_fit
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge, ustat_T  # noqa: E402
from metric_vs_truth import used_dense  # noqa: E402
from structure_kl import damp  # noqa: E402

SHORT = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o"}


def snr_dirs(H, S, M, accum, E):
    """Per-B128-draw SNR along the columns of E (d x n), from H = Σ g_iᵀg_i (d x d), S = Σ g_i (r x d) over M draws."""
    eHe = (E * (H @ E)).sum(0)
    SE2 = (S @ E).square().sum(0)
    s2 = (eHe - SE2 / M) / (M - 1)
    mu2 = SE2 / M ** 2 - s2 / M
    return accum * mu2 / s2.clamp_min(1e-300)


def inv_sqrt(X):
    lam, V = torch.linalg.eigh(0.5 * (X + X.T))
    return (V * lam.clamp_min(1e-300).rsqrt()) @ V.T


def msign(X):
    U, _, Vt = torch.linalg.svd(X, full_matrices=False)
    return U @ Vt


def energy_stats(Delta, E, snr):
    sh = (Delta @ E).square().sum(0)
    sh = sh / sh.sum()
    q = max(1, E.shape[1] // 4)
    order = torch.argsort(snr, descending=True)
    return dict(E_snr=(sh * snr).sum().item(), q_top=sh[order[:q]].sum().item(), q_bot=sh[order[-q:]].sum().item())


def analyse(pay, pairs, delta):
    meta = pay["meta"]
    M, accum, r = meta["M"], meta["accum"], meta["lora_r"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for i in pairs:
        get = lambda k: pay["acc"][f"{i}|{k}"].to(dev).double()
        H0, H1, S0, S1 = get("HA0"), get("HA1"), get("SA0"), get("SA1")
        H, S = H0 + H1, S0 + S1
        T = ustat_T(H, S, M, accum, r)
        Sx = get("Sx") / meta["tokens_per_module"]
        D, U, K = (None if x is None else x.to(dev).double() for x in pay["used"][f"{i}|A"])
        metrics = {"Qstar": damp(T, delta), "nys": used_dense(D, U, K), "Sx": damp(Sx, delta),
                   "I": torch.eye(T.shape[0], dtype=T.dtype, device=dev)}
        Gbar = accum * S / M
        L, mod = meta["names"][i] if i in meta["names"] else meta["names"][str(i)]
        row = dict(pair=i, layer=L, module=mod, step=meta["step"], M=M)
        # Q* basis held out: eigenvectors of the even-microbatch half's T, SNR from the odd half only (a basis fit
        # to the same gradients selects noise directions and biases their SNR down).
        T0 = ustat_T(H0, S0, (M + 1) // 2, accum, r)
        for bname, B, (Hs, Ss, Ms) in (("Sx", Sx, (H, S, M)), ("Qstar", T0, (H1, S1, M // 2))):
            E = torch.linalg.eigh(0.5 * (B + B.T))[1]
            snr = snr_dirs(Hs, Ss, Ms, accum, E)
            row[f"basis_{bname}"] = dict(snr_median=snr.median().item(), snr_frac_pos=(snr > 0).double().mean().item())
            for mname, Mx in metrics.items():
                W = inv_sqrt(Mx)
                for form, Delta in (("polar", msign(Gbar @ W) @ W), ("linear", Gbar @ W)):
                    row[f"basis_{bname}"][f"{mname}_{form}"] = energy_stats(Delta / Delta.norm(), E, snr)
        rows.append(row)
        print(json.dumps({"event": "pair", "i": i, "layer": L, "module": mod, "step": meta["step"],
                          "ratio_Sx_Q_polar": row["basis_Sx"]["Sx_polar"]["E_snr"] / row["basis_Sx"]["Qstar_polar"]["E_snr"]}),
              flush=True)
    return rows


def summarize(res, out):
    L = []
    w = L.append
    w("DEFINITIONS (scripts/diag/dside_snr.py, d-side mirror of scripts/diag/rside_snr.py). Input side of the LoRA pair, "
      "from the dside_kl_fit accumulators (M microbatch factor gradients g_i, B128 = 32 microbatches). Along a unit "
      "direction e of a basis: s² = (eᵀHe − ‖Se‖²/M)/(M−1), μ² = ‖Se/M‖² − s²/M (H = Σ g_iᵀg_i, S = Σ g_i), "
      "SNR = 32 μ²/s² (per B128 draw; rside_snr.StreamSNR with microbatches as draws). Step under metric Mx: "
      "Δ = msign(Ḡ W) W (polar, the one-sided recipe direction optim.py:2025) or Δ = Ḡ W (linear), W = damp(Mx)^-1/2, "
      "Ḡ = B128 mean gradient, unit Frobenius (scale of Mx cancels). share_j = ‖Δe_j‖²/‖Δ‖², E_snr = Σ share_j SNR_j, "
      "q_top/q_bot = share in the top/bottom SNR quartile of directions (uniform 0.25). Metrics: Q* = truth T_A, "
      "nys = checkpoint's applied metric, Sx = E[xxᵀ], I = identity. ratio = E_snr(Sx)/E_snr(Q*). Basis Qstar is held "
      "out: eigenvectors of the even-microbatch half's T, SNR from the odd half.")
    w("")
    for basis in ("Sx", "Qstar"):
        for form in ("polar", "linear"):
            w(f"TABLE ({form} step, basis = eigenvectors of {basis}). Per step x layer x module: E_snr for Q*, nys, Sx, I; "
              "ratio Sx/Q* and Sx/nys; q_top / q_bot per metric.")
            w(f"{'step':>5} {'L':>3} {'mod':>3} | {'Esnr Q*':>8} {'nys':>8} {'Sx':>8} {'I':>8} | {'Sx/Q*':>6} {'Sx/nys':>6} | "
              f"{'top Q*':>6} {'top Sx':>6} {'top I':>6} | {'bot Q*':>6} {'bot Sx':>6} {'bot I':>6} | {'medSNR':>7}")
            for row in res:
                b = row[f"basis_{basis}"]
                g = lambda m, k: b[f"{m}_{form}"][k]
                w(f"{row['step']:>5} {row['layer']:>3} {SHORT[row['module']]:>3} | {g('Qstar','E_snr'):8.4f} "
                  f"{g('nys','E_snr'):8.4f} {g('Sx','E_snr'):8.4f} {g('I','E_snr'):8.4f} | "
                  f"{g('Sx','E_snr') / g('Qstar','E_snr'):6.3f} {g('Sx','E_snr') / g('nys','E_snr'):6.3f} | "
                  f"{g('Qstar','q_top'):6.3f} {g('Sx','q_top'):6.3f} {g('I','q_top'):6.3f} | {g('Qstar','q_bot'):6.3f} "
                  f"{g('Sx','q_bot'):6.3f} {g('I','q_bot'):6.3f} | {b['snr_median']:7.4f}")
            w("")
    w("RATIO SUMMARY. ratio = E_snr(Sx)/E_snr(Q*), polar step; mean over layers 3, 11 and steps 562, 1125, per module "
      "and basis.")
    for basis in ("Sx", "Qstar"):
        for mod in SHORT:
            xs = [x[f"basis_{basis}"] for x in res if x["module"] == mod]
            rq = [x["Sx_polar"]["E_snr"] / x["Qstar_polar"]["E_snr"] for x in xs]
            rn = [x["Sx_polar"]["E_snr"] / x["nys_polar"]["E_snr"] for x in xs]
            w(f"  basis {basis:>5} {SHORT[mod]:>2}: Sx/Q* mean {sum(rq)/len(rq):.3f} (min {min(rq):.3f}, max {max(rq):.3f})"
              f"; Sx/nys mean {sum(rn)/len(rn):.3f}")
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", action="append", required=True, help="step=/path/a.pt[,/path/b.pt]")
    ap.add_argument("--layers", default="3,11")
    ap.add_argument("--modules", default="q_proj,k_proj,v_proj,o_proj")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    t0 = time.time()
    layers, mods = [int(x) for x in a.layers.split(",")], a.modules.split(",")
    res = []
    for spec in a.acc:
        _, files = spec.split("=", 1)
        pay = merge([torch.load(f, weights_only=False, mmap=True) for f in files.split(",")])
        names = {int(k): v for k, v in pay["meta"]["names"].items()}
        pay["meta"]["names"] = names
        pairs = [i for i, (L, m) in sorted(names.items()) if L in layers and m in mods]
        res += analyse(pay, pairs, pay["meta"]["delta"])
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(dict(args=vars(a), rows=res, seconds=time.time() - t0), open(os.path.join(a.out_dir, "snr.json"), "w"),
              indent=1)
    summarize(res, os.path.join(a.out_dir, "snr_summary.txt"))


if __name__ == "__main__":
    main()

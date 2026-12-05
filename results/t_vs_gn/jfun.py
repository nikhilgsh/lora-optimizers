"""J(Y) of docs/notes/polar_step_flow.md (Proposition 5) per side, from jfun_accum.py's per-share sums (float64).
Per share q (50 batches): ΣG = sqrt(r) zsum, ΣGGᵀ = r rrsum, ΣGᵀG = r (emp_h0 n0 + emp_h1 n1)   (G = r x d rows).
For a set of shares (the full 4, or one half = 2 shares):
  Ḡ1, Ḡ2 = means of the two sub-halves (shares); S² = sym(Ḡ1 Y Ḡ2ᵀ) (split-half), PSD part used; naive S² = Ḡ Y Ḡᵀ.
  ξ_b = G_b - Ḡ: Cr_raw = ΣGGᵀ/n - ḠḠᵀ, Cd_raw = ΣGᵀG/n - ḠᵀḠ (n/(n-1) corrected); C_r = Cr_raw, C_d = Cd_raw / tr Cr_raw.
  ν = (1-β)²[(1+β)² + β⁴/(1-β²)], β = 0.9; τ = ν tr(Y C_d); A = (S² + τ C_r)^-1/2; J = ν tr(A S²) / (τ tr(A C_r)).
  ρ_k = eig((τ C_r)^-1/2 S² (τ C_r)^-1/2); d_eff = (tr Ψ)²/tr Ψ², Ψ = Y^1/2 C_d Y^1/2 (tr Ψ = tr(Y C_d), tr Ψ² = tr((Y C_d)²)).
Metrics Y (checkpoint state; Y = D^-1/2 N^-1 D^-1/2, N = ℓ(I-UUᵀ) + UKUᵀ):
  phi  D = oiD;   cand  D = (q + δ q_max)/q_max, q = polon's Q (A side) / P (B side), δ = 1e-8 (`_rdinv` variant A,
  the D^-1/2 the step falls back to with oiD zeroed: dstep_wrap.py);   I;   qinv  Y = diag(q + δ q_max)^-1.
Split-half error of J: J on shares {1,2} vs on shares {3,4} (each with its own sub-halves).
usage: python jfun.py <J_share dir1,...,dir4> <ckpt dir> <out json>"""
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: analyze.py's helpers
from analyze import ORDER  # noqa: E402

from lora_playground.checkpoint import read_checkpoint  # noqa: E402

B = 0.9
NU = (1 - B) ** 2 * ((1 + B) ** 2 + B ** 4 / (1 - B ** 2))
DELTA = 1e-8
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def psd_sqrt_inv(M):
    e, V = torch.linalg.eigh(0.5 * (M + M.T))
    return (V * e.clamp_min(e.max() * 1e-14).rsqrt()) @ V.T


def metric(st, s, kind, d):
    """Y (d x d, float64) for one side."""
    if kind == "I":
        return torch.eye(d, dtype=torch.float64, device=dev)
    q = st["Q" if s == "A" else "P"].to(dev, torch.float64)
    Dc = (q + DELTA * q.max()) / q.max()
    if kind == "qinv":
        return torch.diag(1.0 / Dc)
    U = torch.linalg.qr(st[f"lroiU_{s}"].to(dev, torch.float64))[0]
    K, l = st[f"lroiK_{s}"].to(dev, torch.float64), st[f"lroil_{s}"].to(dev, torch.float64)
    Ninv = (torch.eye(d, dtype=torch.float64, device=dev) - U @ U.T) / l + (U / K) @ U.T
    D = st[f"lroiD_{s}"].to(dev, torch.float64) if kind == "phi" else Dc
    Di = D.rsqrt()
    return Di[:, None] * Ninv * Di[None, :]


def moments(parts, r):
    n = sum(p["n"] for p in parts)
    G = sum(p["sG"] for p in parts) / n
    Cr = (sum(p["sGG"] for p in parts) / n - G @ G.T) * n / (n - 1)
    Cd = (sum(p["sGtG"] for p in parts) / n - G.T @ G) * n / (n - 1)
    return G, Cr, Cd / Cr.trace(), n


def J_of(sub1, sub2, Y, r):
    """J from two disjoint share groups (their means give the split-half S²), noise from their union."""
    G1, _, _, _ = moments(sub1, r); G2, _, _, _ = moments(sub2, r)
    G, Cr, Cd, n = moments(sub1 + sub2, r)
    S2 = 0.5 * (G1 @ Y @ G2.T + G2 @ Y @ G1.T)
    e, V = torch.linalg.eigh(S2)
    neg = {"n_neg": int((e < 0).sum()), "neg_mass": (-e[e < 0].sum() / e.abs().sum()).item()}
    S2p = (V * e.clamp_min(0)) @ V.T
    tau = NU * (Y @ Cd).trace()
    A = psd_sqrt_inv(S2p + tau * Cr)
    J = (NU * (A @ S2p).trace() / (tau * (A @ Cr).trace())).item()
    S2n = G @ Y @ G.T
    An = psd_sqrt_inv(S2n + tau * Cr)
    Jn = (NU * (An @ S2n).trace() / (tau * (An @ Cr).trace())).item()
    W = psd_sqrt_inv(tau * Cr)
    rho = torch.linalg.eigvalsh(W @ S2p @ W)
    YC = Y @ Cd
    deff = (YC.trace() ** 2 / (YC @ YC).trace()).item()
    return {"J": J, "J_naive": Jn, "S2_neg": neg, "rho_median": rho.median().item(),
            "rho_p90": torch.quantile(rho, 0.9).item(), "rho_max": rho.max().item(),
            "frac_rho_gt1": (rho > 1).double().mean().item(), "deff_over_r": deff / r}


def main():
    dirs, ckpt, out = sys.argv[1].split(","), sys.argv[2], sys.argv[3]
    assert len(dirs) == 4
    ps_all = read_checkpoint(ckpt)["payload"]["pair_state"]
    stems = sorted(os.path.basename(p)[:-3] for p in os.listdir(dirs[0]) if p.startswith("L"))
    stems = [s[:-3] if s.endswith(".pt") else s for s in sorted(os.listdir(dirs[0])) if s.startswith("L")]
    stems.sort(key=lambda t: ("down_proj" in t or "up_proj" in t, t))
    res = []
    for stem in stems:
        parts = []
        for dd in dirs:
            o = torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location=dev)
            r = o["zsum_emp"].shape[0]; nh = o["n_half"]; n = sum(nh)
            parts.append({"n": n, "sG": o["zsum_emp"].to(torch.float64) * r ** 0.5,
                          "sGG": o["rrsum_emp"].to(torch.float64) * r,
                          "sGtG": (o["emp_h0"].to(torch.float64) * nh[0] + o["emp_h1"].to(torch.float64) * nh[1]) * r})
            name, side = o["name"], o["side"]
            del o
        d = parts[0]["sG"].shape[1]
        L = int(re.search(r"layers\.(\d+)", name).group(1)); st = ps_all[7 * L + ORDER.index(name.split(".")[-1])]
        row = {"name": name, "side": side, "d": d, "r": r, "n_batches": sum(p["n"] for p in parts), "nu": NU, "metrics": {}}
        for kind in ("phi", "cand", "I", "qinv"):
            Y = metric(st, side, kind, d)
            full = J_of(parts[:2], parts[2:], Y, r)
            h1 = J_of(parts[:1], parts[1:2], Y, r)
            h2 = J_of(parts[2:3], parts[3:], Y, r)
            full["J_h1"], full["J_h2"], full["J_split_err"] = h1["J"], h2["J"], abs(h1["J"] - h2["J"])
            row["metrics"][kind] = full
            del Y
        res.append(row)
        M = row["metrics"]
        print(f"== {stem} d={d} J phi {M['phi']['J']:.4g} cand {M['cand']['J']:.4g} I {M['I']['J']:.4g} qinv {M['qinv']['J']:.4g} "
              f"| err phi {M['phi']['J_split_err']:.2g} cand {M['cand']['J_split_err']:.2g} | rho med/p90/max/frac>1 phi "
              f"{M['phi']['rho_median']:.3g}/{M['phi']['rho_p90']:.3g}/{M['phi']['rho_max']:.3g}/{M['phi']['frac_rho_gt1']:.2f} "
              f"cand {M['cand']['rho_median']:.3g}/{M['cand']['rho_p90']:.3g}/{M['cand']['rho_max']:.3g}/{M['cand']['frac_rho_gt1']:.2f} "
              f"| deff/r phi {M['phi']['deff_over_r']:.3g} cand {M['cand']['deff_over_r']:.3g} | S2neg phi {M['phi']['S2_neg']}", flush=True)
        json.dump(res, open(out, "w"), indent=1)
        del parts
        torch.cuda.empty_cache()
    print("JFUN_OK", len(res))


if __name__ == "__main__":
    main()

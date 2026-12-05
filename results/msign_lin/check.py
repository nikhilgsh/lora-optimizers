"""Proposition 2 of docs/notes/polar_step_flow.md (§3) on the REAL stored momentum of one checkpoint.

Proposition 2: the polar step f(n) = (n Y nᵀ)^-1/2 n Y is linear in n because its Gram is deterministic,
    R := n Y nᵀ  ≈  R̂ := S² + τ C_r,    S² = Ḡ Y Ḡᵀ,  τ = ν tr(Y C_d).

Per side (A: rows of A, r x d_in; B: rows of Bᵀ, r x d_out, as results/t_vs_gn/jfun_accum.py and results/common/states.py):
  n      = the stored momentum m (`m_A`, `m_Bᵀ`; EMA m ← β m + (1-β) g of the RAW factor gradient, optim.py:4100, no bias
           correction). The Nesterov input β m + (1-β) g needs the last g, which is not stored: n ≈ m.
           The bias factor 1/(1-β^250) = 1 + 2e-12 (reported, not applied: it cannot move any number below).
  Y      = the applied d-side metric of rule "cand" (states.side / states.Y_of: Y = Dinv X² Dinv), the rule this run steps.
  Ḡ1, Ḡ2, C_r, C_d = jfun.moments on the two shares bar250_s1, bar250_s2 (50 B16 batches each at w̄ of steps 251-290;
           G = r x d raw-gradient rows, same units as m). S² = PSD part of sym(Ḡ1 Y Ḡ2ᵀ) (split-half, as jfun.J_of).
  τ      = ν tr(Y C_d) with two ν:
             ν_nest = (1-β)²[(1+β)² + β⁴/(1-β²)] = 0.0711 (Prop 2's Nesterov input, jfun.NU)
             ν_ema  = (1-β)/(1+β) = 0.0526 (the noise reduction of m itself, the input actually fed here)
           tr(τ C_r) = ν tr(Y C_d_raw) holds without the Kronecker assumption (C_d = C_d_raw / tr C_r_raw).
           A third, "fit": τ_fit chosen so tr(S² + τ_fit C_r) = tr R (noise level read off the actual momentum).
Reported (per side, per τ variant):
  rel_err  = ‖R - R̂‖_F / ‖R‖_F;  tr_ratio = tr R / tr R̂.
  spectra of R, R̂ (top 5, median, bottom 5); E = eig(R̂^-1/2 R R̂^-1/2) median/min/max, with Marchenko-Pastur edges
           (1 ± √(r/d_eff))², d_eff = (tr YC_d)² / tr((YC_d)²) as jfun.
  cosines in the metric Y⁻¹: cos(W1, W2) = ⟨W1 Y⁻¹, W2⟩ / (‖·‖‖·‖). With W = M n Y this is
           tr(M1 R M2ᵀ) / √(tr(M1 R M1ᵀ) tr(M2 R M2ᵀ)) (no Y⁻¹ needed), for
           W_true = R^-1/2 n Y, W_lin = R̂^-1/2 n Y, W_noise = (τ C_r)^-1/2 n Y, W_raw = n Y.
  ρ_model = eig((τC_r)^-1/2 S² (τC_r)^-1/2) (jfun), ρ_meas = eig((τC_r)^-1/2 (R - τC_r) (τC_r)^-1/2).
  null    = the same numbers for n_sim = Ḡ + √ν_fit C_r^1/2 Z C_d^1/2 (Prop 2's Kronecker-Gaussian model, 4 draws, mean):
           what Prop 2's own model gives at this r/d_eff, the calibrator for "≈ 1" and for ρ_meas > 1.
  grad_mean_vs_m_cos = cos_Y(m, Ḡ) = tr(m Y Ḡᵀ)/√(tr(mYmᵀ) tr(ḠYḠᵀ)).

run:  source ~/miniforge3/etc/profile.d/conda.sh && conda activate ffcv-pl
      OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 timeout 900 \
        python results/msign_lin/check.py > results/msign_lin/check.log 2>&1
writes results/msign_lin/check.json
"""
import glob
import json
import math
import os
import sys

import torch

ROOT = "/mnt/home/nghosh/lora"
# results dirs are not packages (bootstrap): jfun.moments (the moment estimator to reuse) and states (applied metric)
sys.path.insert(0, os.path.join(ROOT, "results/t_vs_gn"))
sys.path.insert(0, os.path.join(ROOT, "results/common"))
import jfun  # noqa: E402
from states import Checkpoint, pair_index, side, Y_of  # noqa: E402

RUN = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12"
CKPT, SHARES = f"{RUN}/ckpt250", [f"{RUN}/bar250_s1", f"{RUN}/bar250_s2"]
OUT = os.path.join(ROOT, "results/msign_lin/check.json")
BETA = 0.9
NU = {"nest": jfun.NU, "ema": (1 - BETA) / (1 + BETA)}
dev = jfun.dev
f64 = torch.float64


def sym(M):
    return 0.5 * (M + M.T)


def isqrt(M):
    return jfun.psd_sqrt_inv(M)


def spec(e):
    e = e.sort(descending=True).values
    return {"top5": e[:5].tolist(), "median": e.median().item(), "bottom5": e[-5:].tolist()}


def cos_tab(Ms, R):
    keys = list(Ms)
    out = {}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            Ma, Mb = Ms[a], Ms[b]
            num = (Ma @ R @ Mb.T).trace()
            den = ((Ma @ R @ Ma.T).trace() * (Mb @ R @ Mb.T).trace()).sqrt()
            out[f"{a}|{b}"] = (num / den).item()
    return out


def rho_stats(x):
    return {"median": x.median().item(), "p90": torch.quantile(x, 0.9).item(), "max": x.max().item(),
            "min": x.min().item(), "frac_gt1": (x > 1).double().mean().item(),
            "top5": x.sort(descending=True).values[:5].tolist()}


def one_side(ck, stem):
    parts = []
    for d_ in SHARES:
        o = torch.load(os.path.join(d_, stem + ".pt"), weights_only=False, map_location=dev)
        r = o["zsum_emp"].shape[0]; nh = o["n_half"]; n = sum(nh)
        assert o["step"] == 250
        parts.append({"n": n, "sG": o["zsum_emp"].to(f64) * r ** 0.5, "sGG": o["rrsum_emp"].to(f64) * r,
                      "sGtG": (o["emp_h0"].to(f64) * nh[0] + o["emp_h1"].to(f64) * nh[1]) * r})
        name, s = o["name"], o["side"]
        del o
    G1 = jfun.moments(parts[:1], r)[0]
    G2 = jfun.moments(parts[1:], r)[0]
    G, Cr, Cd, nb = jfun.moments(parts, r)
    del parts
    idx = pair_index(name)
    f = side(ck, idx, s, "cand", dev=dev)
    assert f["rule"] == "cand", f["rule"]
    Y = sym(Y_of(f))
    st = ck.ps[idx]
    m = (st["m_A"] if s == "A" else st["m_B"].T).to(dev, f64)
    assert m.shape == G.shape, (m.shape, G.shape)
    d = m.shape[1]

    S2 = sym(G1 @ Y @ G2.T)
    e, V = torch.linalg.eigh(S2)
    S2p = (V * e.clamp_min(0)) @ V.T
    YC = Y @ Cd
    trYC = YC.trace()
    deff = (trYC ** 2 / (YC @ YC).trace()).item()
    R = sym(m @ Y @ m.T)
    eR = torch.linalg.eigvalsh(R)
    Rih = isqrt(R)
    q = r / deff
    row = {"name": name, "side": s, "stem": stem, "d": d, "r": r, "n_batches": nb, "deff": deff, "deff_over_r": deff / r,
           "MP_edges": [(1 - math.sqrt(q)) ** 2 if q < 1 else 0.0, (1 + math.sqrt(q)) ** 2],
           "trR": R.trace().item(), "trS2": S2p.trace().item(), "trCr": Cr.trace().item(), "trYCd": trYC.item(),
           "S2_neg_mass": (-e[e < 0].sum() / e.abs().sum()).item(),
           "grad_mean_vs_m_cos": (lambda a, b: ((a * (Y @ b.T).T).sum() / ((a * (Y @ a.T).T).sum() *
                                   (b * (Y @ b.T).T).sum()).sqrt()).item())(m, G),
           "spec_R": spec(eR), "variants": {}}
    tau_fit = ((R.trace() - S2p.trace()) / Cr.trace()).item()
    taus = {k: (v * trYC).item() for k, v in NU.items()}
    taus["fit"] = tau_fit
    row["tau"] = taus
    row["nu_fit"] = tau_fit / trYC.item()
    for k, tau in taus.items():
        v = {"tau": tau}
        if tau <= 0:
            v["invalid"] = "tau_fit <= 0 (tr S² > tr R)"
            row["variants"][k] = v
            continue
        Rh = S2p + tau * Cr
        Rhih = isqrt(Rh)
        Wn = isqrt(tau * Cr)
        v["rel_err"] = ((R - Rh).norm() / R.norm()).item()
        v["tr_ratio"] = (R.trace() / Rh.trace()).item()
        v["spec_Rhat"] = spec(torch.linalg.eigvalsh(Rh))
        E = torch.linalg.eigvalsh(sym(Rhih @ R @ Rhih))
        v["E"] = {"median": E.median().item(), "min": E.min().item(), "max": E.max().item(),
                  "p10": torch.quantile(E, 0.1).item(), "p90": torch.quantile(E, 0.9).item()}
        v["cos"] = cos_tab({"true": Rih, "lin": Rhih, "noise": Wn,
                            "raw": torch.eye(r, dtype=f64, device=dev)}, R)
        v["rho_model"] = rho_stats(torch.linalg.eigvalsh(sym(Wn @ S2p @ Wn)))
        v["rho_meas"] = rho_stats(torch.linalg.eigvalsh(sym(Wn @ (R - tau * Cr) @ Wn)))
        row["variants"][k] = v
    row["null"] = null_draws(G, Cr, Cd, Y, S2p, taus["fit"] / trYC.item(), taus["fit"], r) if taus["fit"] > 0 else None
    return row


def psd_sqrt(M):
    e, V = torch.linalg.eigh(sym(M))
    return (V * e.clamp_min(0).sqrt()) @ V.T


def null_draws(G, Cr, Cd, Y, S2p, nu, tau, r, n_draws=4):
    """Prop 2's own model as a calibrator: n_sim = Ḡ + √ν C_r^1/2 Z C_d^1/2 (Z iid N(0,1), Kronecker Gaussian noise
    with the side's estimated C_r, C_d, ν = ν_fit so tr matches), scored against the same R̂ = S² + τ_fit C_r."""
    gen = torch.Generator(device=dev).manual_seed(0)
    Crh, Cdh = psd_sqrt(Cr), psd_sqrt(Cd)
    Rh = S2p + tau * Cr
    Rhih, Wn = isqrt(Rh), isqrt(tau * Cr)
    out = []
    for _ in range(n_draws):
        Z = torch.randn(G.shape, generator=gen, device=dev, dtype=f64)
        n = G + nu ** 0.5 * Crh @ Z @ Cdh
        R = sym(n @ Y @ n.T)
        E = torch.linalg.eigvalsh(sym(Rhih @ R @ Rhih))
        c = cos_tab({"true": isqrt(R), "lin": Rhih, "noise": Wn}, R)
        out.append({"rel_err": ((R - Rh).norm() / R.norm()).item(), "tr_ratio": (R.trace() / Rh.trace()).item(),
                    "E_median": E.median().item(), "E_min": E.min().item(), "E_max": E.max().item(),
                    "cos_true_lin": c["true|lin"], "cos_true_noise": c["true|noise"],
                    "rho_meas_max": torch.linalg.eigvalsh(sym(Wn @ (R - tau * Cr) @ Wn)).max().item()})
    return {k: sum(o[k] for o in out) / n_draws for k in out[0]} | {"n_draws": n_draws}


def main():
    torch.set_num_threads(4)
    ck = Checkpoint(CKPT)
    assert ck.step == 250 and not ck.main_diag, "expected the candidate rule's own checkpoint"
    stems = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(SHARES[0], "L*.pt")))
    assert len(stems) == 38, len(stems)
    print(f"ckpt {CKPT} step {ck.step} delta {ck.delta} device {dev}; nu {NU}; bias factor 1/(1-b^250) = "
          f"{1 / (1 - BETA ** 250):.15f}", flush=True)
    res = {"ckpt": CKPT, "shares": SHARES, "nu": NU, "bias_factor": 1 / (1 - BETA ** 250), "sides": []}
    for stem in stems:
        row = one_side(ck, stem)
        res["sides"].append(row)
        V = row["variants"]
        msg = f"{stem:20s} deff/r {row['deff_over_r']:.3g} nu_fit {row['nu_fit']:.4f}"
        for k in ("nest", "ema", "fit"):
            if "rel_err" not in V[k]:
                msg += f" | {k}: invalid"; continue
            x = V[k]
            msg += (f" | {k}: relerr {x['rel_err']:.3f} trR/trRh {x['tr_ratio']:.3f} Emed {x['E']['median']:.3f} "
                    f"[{x['E']['min']:.2f},{x['E']['max']:.2f}] cos(t,l) {x['cos']['true|lin']:.4f} "
                    f"cos(t,n) {x['cos']['true|noise']:.4f} cos(t,raw) {x['cos']['true|raw']:.4f} "
                    f"rho mod/meas max {x['rho_model']['max']:.3g}/{x['rho_meas']['max']:.3g}")
        if row["null"]:
            nl = row["null"]
            msg += (f" | NULL(fit): relerr {nl['rel_err']:.3f} Emed {nl['E_median']:.3f} [{nl['E_min']:.2f},{nl['E_max']:.2f}] "
                    f"cos(t,l) {nl['cos_true_lin']:.4f} rho_meas max {nl['rho_meas_max']:.3g}")
        print(msg, flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    print("CHECK_OK", len(res["sides"]), "of 38 sides", flush=True)


if __name__ == "__main__":
    main()

"""Shape of J (polar_step_flow.md Prop. 5) along the level family, candidate's own lr-0.12 states (as level_rho.py).
Family: Y(t) = Dinv (P + t U K^-1 Uᵀ) Dinv, t = the deployed level ℓ (t = ℓ_own: candidate; t = 1: polon's pin;
t -> inf: span only). J is scale-free, so t is the only free parameter of the family.
Linear regime (ρ_k << 1, A ≈ (τ C_r)^-1/2):  J ≈ ν (a_b + t a_s) / (τ_b + t τ_s) · 1/tr C_r^1/2, with
  a_x = tr(C_r^-1/2 sym(Ḡ1 Y_x Ḡ2ᵀ)),  τ_x = ν tr(Y_x C_d),  Y_b = Dinv P Dinv,  Y_s = Dinv U K^-1 Uᵀ Dinv,
a linear-fractional function of t: monotone, increasing iff a_s/τ_s > a_b/τ_b (span SNR above bulk SNR).
Reported per side: exact J(t) / J(ℓ_own) on a grid, monotone flag, the two SNRs.
usage: python results/t_vs_gn/level_jcurve.py <step> <out json>"""
import json, os, sys
import torch
sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: jfun's split-half J
from states import Checkpoint, pair_index, side  # noqa: E402
from jfun import J_of, moments, psd_sqrt_inv, NU, dev  # noqa: E402
st = int(sys.argv[1]); outp = sys.argv[2]
F = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12/"
ck = Checkpoint(F + f"ckpt{st}")
dirs = [F + f"bar{st}_s{i}" for i in (1, 2)]
TS = [0.1, 0.3, 1.0, 3.0, 10.0, 100.0, 1e4]
res = []
for stem in sorted(s[:-3] for s in os.listdir(dirs[0]) if s.startswith("L")):
    parts = []
    for dd in dirs:
        o = torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location=dev)
        r = o["zsum_emp"].shape[0]; nh = o["n_half"]
        parts.append({"n": sum(nh), "sG": o["zsum_emp"].to(torch.float64) * r ** 0.5, "sGG": o["rrsum_emp"].to(torch.float64) * r,
                      "sGtG": (o["emp_h0"].to(torch.float64) * nh[0] + o["emp_h1"].to(torch.float64) * nh[1]) * r})
        name, s = o["name"], o["side"]; del o
    f = side(ck, pair_index(name), s, "cand", dev=dev)
    Uo = torch.linalg.qr(f["U"])[0]; Di = f["Dinv"]; d = Di.shape[0]
    Yb = Di[:, None] * (torch.eye(d, dtype=torch.float64, device=dev) - Uo @ Uo.T) * Di[None, :]
    DU = Di[:, None] * Uo
    Ys = (DU / f["K"]) @ DU.T
    G1 = moments(parts[:1], r)[0]; G2 = moments(parts[1:], r)[0]
    _, Cr, Cd, _ = moments(parts, r)
    W = psd_sqrt_inv(Cr)
    a = lambda Y: (W * (0.5 * (G1 @ Y @ G2.T + G2 @ Y @ G1.T))).sum().item()
    snr_b = a(Yb) / (Yb * Cd).sum().item(); snr_s = a(Ys) / (Ys * Cd).sum().item()
    l = f["l"].item()
    J = {t: J_of(parts[:1], parts[1:], Yb + t * Ys, r)["J"] for t in sorted(set(TS + [l]))}
    J0 = J[l]
    curve = {str(t): J[t] / J0 for t in sorted(J)}
    vals = [J[t] for t in sorted(J)]
    mono = all(b >= a_ for a_, b in zip(vals, vals[1:])) or all(b <= a_ for a_, b in zip(vals, vals[1:]))
    tmax = max(J, key=J.get)
    res.append({"name": name, "side": s, "d": d, "l_own": l, "J_rel": curve, "monotone": mono, "t_argmax_grid": tmax,
                "snr_span": snr_s, "snr_bulk": snr_b})
    print(f"{stem:16s} ℓ={l:.3f} snr span/bulk {snr_s/snr_b:.2f} | J/J(ℓ) " + " ".join(f"{t:g}:{J[t]/J0:.3f}" for t in sorted(J))
          + f" | mono {mono} argmax {tmax:g}", flush=True)
    json.dump(res, open(outp, "w"), indent=1)
    del parts; torch.cuda.empty_cache()
print("LEVEL_JCURVE_OK", st, len(res))

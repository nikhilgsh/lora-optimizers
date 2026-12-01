"""Re-run v5_signal.py's head term (results/theta_derivation/v5_signal.py) at polon s4500 with the measured cross-fit
head inputs from head_xf.py: R_j = b_head c_T / (2 m_head) in place of b = 2.5e-2 and m = 56.
Variants: (global) one pooled b and one m over all measured sides; (module) b and m per module type, applied to every
side of that type. m pooled as Σ_j a_j κ_j / Σ_j a_j τ_j/c_T (a_j = noise-step energy along j; per-direction m_j can be ≤ 0 from sampling, so no harmonic mean), and the median.
Total ΔL(δ = 1e-8 − polon) = signal term + noise term NOISE = −6.3e-3 (results/m_spectrum/ cross-fit, model_checks.py).
# SPLIT: b_head from batches [96,192), disjoint from the basis [0,48) and τ/head selection [48,96); m_head from GN on eval contexts disjoint from all noise batches; v5's own head mask uses the fx file's in-sample τ (unchanged)
usage: python v5_head_xf.py attn.json mlp.json"""
import json, math, sys
import numpy as np
import torch
NT, T, BL, OMEGA, NU_RUN, NU, NOISE = 32768, 9000, 30, 0.79, 0.0526, 0.0706, -6.3e-3
S_T = np.array([0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000, 4500, 6000, 7500, 8500, 9000])
S_LN = np.array([0, 0, .196, .280, .342, .390, .432, .451, .477, .580, .593, .604, .586, .586])
GAM, step = 0.5772156649, 4500
per = {}
for f in sys.argv[1:]:
    per.update(json.load(open(f))["per_side"])
mods = sorted({v["module"] for v in per.values()})


def pool(vs):
    m = np.concatenate([np.asarray(v["m_head"]) for v in vs])
    t = np.concatenate([np.asarray(v["tau_head"]) for v in vs]); e = np.concatenate([np.asarray(v["step_energy_head"]) for v in vs])
    s2 = sum(v["s2_xf"] for v in vs); n = sum(v["n_xf"] for v in vs)
    s2i = sum(v["s2_in"] for v in vs); ni = sum(v["n_in"] for v in vs)
    return {"m_harm": float((e * m * t).sum() / (e * t).sum()), "m_med": float(np.median(m)),
            "m_q": [float(np.quantile(m, .25)), float(np.quantile(m, .75))], "n_dir": int(len(m)),
            "m_neg": int((m <= 0).sum()), "b_xf": s2 / n, "b_in": s2i / ni, "n_sides": len(vs)}


P = {md: pool([v for v in per.values() if v["module"] == md]) for md in mods}
P["ALL"] = pool(list(per.values()))
for k, v in P.items():
    print(f"{k:9s} sides {v['n_sides']:2d} dirs {v['n_dir']:5d}: m_head median {v['m_med']:.2f} [{v['m_q'][0]:.2f}, "
          f"{v['m_q'][1]:.2f}], pooled {v['m_harm']:.2f}, m<=0 {v['m_neg']} | b_head xf {v['b_xf']:.3e}, in-sample {v['b_in']:.3e}")

d = torch.load("/mnt/home/nghosh/lora/results/polon_spectra/fx_s4500_polon.pt", map_location="cpu", weights_only=False)
names = d["names"]
eta_s = 1 - step / T; tb = np.arange(0, T, BL) + BL / 2; eta = 1 - tb / T
s_rel = np.exp(np.interp(tb, S_T, S_LN) - np.interp(step, S_T, S_LN))


def run(bm):
    """bm(module) -> (b, m). Returns signal ΔL(d8 − polon) and the reservoir."""
    tot = {"polon": 0.0, "polon_d8": 0.0}; res = 0.0
    for key, s in d["side_stats"]["raw"].items():
        b, m = bm(names[key[0]].split(".")[-1])
        tau = s["tau"].double().numpy(); ok = tau > 0; tau = tau[ok]
        cT = s["r"] / NT; sp_peak = s["s_p"] / eta_s; S = s["s_p"] * T / (2 * eta_s)
        th0 = cT / S * math.sqrt(NU * s["trace"] / (math.log(s["d"]) + GAM))
        R0 = np.where(tau >= 9 * th0, b * cT / (2 * m), 0.0); res += R0.sum()
        for R in tot:
            y = np.abs(np.asarray(s["y"][R], dtype=np.float64)[:-1][ok]); y /= math.sqrt(NU_RUN * float((tau * y ** 2).sum()))
            Z = sum(2 * BL * OMEGA * sp_peak * eta[k] * y * tau * s_rel[k] / cT for k in range(len(tb)))
            tot[R] += float((R0 * np.exp(-Z)).sum())
    return tot["polon_d8"] - tot["polon"], res


rows = [("assumed b=2.5e-2, m=56 (v5_signal.py)", lambda md: (2.5e-2, 56.0)),
        ("global measured b_xf, m pooled", lambda md: (P["ALL"]["b_xf"], P["ALL"]["m_harm"])),
        ("global measured b_xf, m median", lambda md: (P["ALL"]["b_xf"], P["ALL"]["m_med"])),
        ("per-module b_xf, m pooled", lambda md: (P.get(md, P["ALL"])["b_xf"], P.get(md, P["ALL"])["m_harm"])),
        ("per-module b_xf, m median", lambda md: (P.get(md, P["ALL"])["b_xf"], P.get(md, P["ALL"])["m_med"])),
        ("in-sample b, measured m pooled (global)", lambda md: (P["ALL"]["b_in"], P["ALL"]["m_harm"])),
        ("b=2.5e-2, m=8.6 (the bound)", lambda md: (2.5e-2, 8.6))]
for lab, f in rows:
    sig, res = run(f)
    print(f"{lab:44s} reservoir {res:.4g} nats | signal dL(d8-polon) {sig:+.3e} | total with noise {NOISE:+.1e}: {sig + NOISE:+.3e}")
print("V5_HEAD_XF_OK")

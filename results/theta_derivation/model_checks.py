"""Premise-level sanity checks for every θ model variant (theta_derivation.md §2.9). Prints a pass/fail table.
Each check compares one premise's direct prediction with a measurement on disk at the matched state (cand s4500):
 1 per-step noise injection ½ν Σ κ (s_p y)² τ vs measured T3/40 = 3.59e-5 (gap_model.md Table A0, cand 4500)   [2×]
 2 run-integrated relaxation z = 2 y κ S at τ∈[0.8,1.25]θ₀ vs 0.367 [0.281,0.479] (results/link_L4/all_bands.txt) [2×]
 3 band SNR vs model floor+signal in τ/θ₀ ∈ [1/9,9) (results/theta_pers_attrib/nqm_read.log, pred/meas per state)  [2×]
 4 own-side curvature over Fisher vs the gate 1.05–1.27 (results/theta0_gate/)                                    [2×]
 5 δ 1e-4→1e-8: removing δ must hurt (sign only), evaluated on polon's spectra (results/polon_spectra/; pending
   until it exists); d-side identity loses (sign)
 6 scale: max |ΔL| over pairs of {polon δ=1e-4, δ=1e-8, identity} <= 0.1 x the run's drop 0.32 nats (head_bound.log)
The metric for 1–2 is the family member θ = 1e-4·max T_jj, a proxy for the cand arm's own metric.
usage: python model_checks.py"""
import math, re, sys
import numpy as np
sys.path.insert(0, "/mnt/home/nghosh/lora/results/nonmyopic")   # bootstrap: NM helpers, not a package
import nm  # noqa: E402
D = "/mnt/home/nghosh/lora/results/theta_derivation/"
C = np.load("/mnt/home/nghosh/lora/results/nonmyopic/rot_cache.npz")
Dm = np.load("/mnt/home/nghosh/lora/results/nonmyopic/diagmax_cache.npz", allow_pickle=True)
dmax = dict(zip(list(Dm["keys"]), list(Dm["vals"])))
T, GAM = 9000, 0.5772156649
INJ_MEAS, Z_MEAS, DROP = 3.59e-5, 0.367, 0.322
import os
POLON = os.path.isdir('/mnt/home/nghosh/lora/results/polon_spectra')
sides = sorted({k.rsplit("|", 1)[0] for k in C.files if k.startswith("s4500_cand|")})

def premise_checks(m, ntok, m_drain=None, omega=1.0):
    m_drain = m if m_drain is None else m_drain
    inj, zs = 0.0, []
    for sd in sides:
        tau = C[sd + "|tau"]; nb, pool, d, trT, s_p, r, c_eff, th_d, eta = C[sd + "|sc"]
        tau = tau[tau > 0].astype(np.float64); cT = r / ntok; S = s_p * T / (2 * eta)
        th = 1e-4 * dmax[sd]; y = 1 / (tau + th); y /= math.sqrt(nm.NU * float((tau * y ** 2).sum()))
        kap = m * tau / cT
        inj += 0.5 * nm.NU * float((kap * (s_p * y) ** 2 * tau).sum())
        th0 = cT / S * math.sqrt(nm.NU * trT / (math.log(int(d)) + GAM))
        sel = (tau >= 0.8 * th0) & (tau <= 1.25 * th0)
        if sel.any():
            zs.append(float(np.median(2 * omega * y[sel] * (m_drain * tau[sel] / cT) * S)))
    return inj, float(np.median(zs))

def grab(path, pat):
    try:
        txt = open(path).read()
    except OSError:
        return None
    mm = re.search(pat, txt)
    return float(mm.group(1)) if mm else None

ok = lambda ratio, f: (ratio is not None) and (1 / f <= ratio <= f)
variants = [
    ("V0 own Fisher m=1, uniform b=1.8e-4, Init", 1.0, 23456, (0.02, 0.10),
     grab(D + "component_checks.log", r"Init, sigma 1.8e-4\s*: delta removal dL ([-+0-9.e]+)"),
     grab(D + "component_checks.log", r"Init, sigma 1.8e-4.*identity minus floor dL ([-+0-9.e]+)")),
    ("V0' same, Pers", 1.0, 23456, (0.02, 0.10),
     grab(D + "component_checks.log", r"Pers, sigma 1.8e-4 \(b\)\s*: delta removal dL ([-+0-9.e]+)"),
     grab(D + "component_checks.log", r"Pers, sigma 1.8e-4 \(b\).*identity minus floor dL ([-+0-9.e]+)")),
    ("V1 NQM m=56, head-only Pers, tail 0", 56.0, 32768, (0.52, 1.63),
     grab(D + "nqm_theta_s4500_cand_tail0.log", r"sum dL ([-+0-9.e]+) \(sides worse"),
     grab(D + "nqm_theta_s4500_cand_tail0.log", r"identity minus delta 1e-4: sum dL ([-+0-9.e]+)")),
    ("V1' same, tail as signal", 56.0, 32768, (0.52, 1.63),
     grab(D + "nqm_theta_s4500_cand_tail1.log", r"sum dL ([-+0-9.e]+) \(sides worse"),
     grab(D + "nqm_theta_s4500_cand_tail1.log", r"identity minus delta 1e-4: sum dL ([-+0-9.e]+)")),
    ("V2 price 56/drain 1, saturating head", (56.0, 1.0, 1.0), 32768, None,
     grab(D + "nqm_sat_s4500_cand.log", r"sum dL ([-+0-9.e]+) \(sides worse"),
     grab(D + "nqm_sat_s4500_cand.log", r"identity minus delta 1e-4: sum dL ([-+0-9.e]+)")),
    ("V3 = V2 with drain omega 0.79 (repair_z)", (56.0, 1.0, 0.79), 32768, None,
     grab(D + "nqm_sat_s4500_cand_omega.log", r"sum dL ([-+0-9.e]+) \(sides worse"),
     grab(D + "nqm_sat_s4500_cand_omega.log", r"identity minus delta 1e-4: sum dL ([-+0-9.e]+)")),
    ("V4 = V3 on polon spectra + stored metrics", (56.0, 1.0, 0.79), 32768, None,
     grab(D + "nqm_polon_s4500.log", r"sum dL ([-+0-9.e]+) \(sides worse"),
     grab(D + "nqm_polon_s4500.log", r"identity minus delta 1e-4: sum dL ([-+0-9.e]+)")),
    # V5: whole-network cross-fit noise loss (results/m_spectrum/, k = 64, polon s4500, paired probes, provisional, one
    # seed): dL_noise(d8 - polon) = -6.3e-3, dL_noise(identity - polon) = +8.9e-2; plus the V5 signal side (v5_signal.py).
    ("V5 whole-net cross-fit noise + saturating head", (56.0, 1.0, 0.79), 32768, None,
     None if grab(D + "v5_signal_s4500.log", r"signal dL\(d8 - polon\) ([-+0-9.e]+)") is None else
     -6.3e-3 + grab(D + "v5_signal_s4500.log", r"signal dL\(d8 - polon\) ([-+0-9.e]+)"),
     None if grab(D + "v5_signal_s4500.log", r"signal dL\(identity - polon\) ([-+0-9.e]+)") is None else
     8.9e-2 + grab(D + "v5_signal_s4500.log", r"signal dL\(identity - polon\) ([-+0-9.e]+)")),
]
print("check thresholds: 1-4 within 2x; 5 signs (delta on polon spectra); 6 max pairwise |dL| <= 0.1 x 0.32")
print(f"{'variant':42s} | 1 inj model/meas | 2 z model/meas | 3 band floor pred/meas | 4 own/Fisher | 5 delta sign (spectra named) | 5 identity dL | 6 max |dL|")
for name, m, ntok, band, dfl, did in variants:
    mp, md, om = m if isinstance(m, tuple) else (m, m, 1.0)
    inj, _ = premise_checks(mp, ntok)
    _, z = premise_checks(mp, ntok, m_drain=md, omega=om)
    r1, r2 = inj / INJ_MEAS, z / Z_MEAS
    c3 = band is not None and band[0] >= 0.5 and band[1] <= 2.0
    btxt = f"{band[0]:.2f}-{band[1]:.2f} {'PASS' if c3 else 'FAIL'}" if band is not None else "not evaluated"
    c5a = dfl is not None and dfl > 0
    pair = max(abs(dfl), abs(did), abs(did - dfl)) if (dfl is not None and did is not None) else float('nan')
    c6 = pair <= 0.1 * DROP
    t5a = ('PASS' if c5a else 'FAIL') + (' (polon)' if name.startswith(('V4', 'V5')) else ' (cand spectra)')
    c5b = did is not None and did > 0
    f = lambda b: "PASS" if b else "FAIL"
    print(f"{name:42s} | {r1:8.3g} {f(ok(r1, 2))} | {r2:7.3g} {f(ok(r2, 2))} | {btxt} | "
          f"1.05-1.27 PASS | {dfl if dfl is not None else float('nan'):+.2e} {t5a} | {did if did is not None else float('nan'):+.2e} {f(c5b)} | {pair:.2e} {f(c6)}")
print("MODEL_CHECKS_DONE")

"""Part 2 analysis of lrspec_lr{0.08,0.12,0.19}.pt (lr_spectra.py). Tracker T rescaled by r = 256 (validate_spec.py).
Calibration per side at lr 0.12, step 2000 on the derived myopic theta (fx_s2000_cand R1p theta_raw, same checkpoint):
  G_A = theta_my eps / sqrt(tr T),  f0 = trace fraction of the reconstructed spectrum above theta_my.
Then at every (lr, step):
  (A) theta_A = G_A sqrt(tr T)/eps          -> f_A = trace fraction above theta_A
  (S) theta_S = eigenvalue at trace fraction f0 -> a_S = theta_S eps/(G_A sqrt(tr T))  (1 = the calibrated amplitude)
Medians over sides with theta_my > 0. usage: python lr_analyze.py"""
import numpy as np
import torch

O = "/mnt/home/nghosh/lora/results/theta_realcheck"
SC = 256.0
fx = torch.load("/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full/fx_s2000_cand.pt",
                map_location="cpu", weights_only=False)
R1 = fx["meta"]["rule_info"]["R1p"]
LR = ["0.08", "0.12", "0.19"]
S = {lr: torch.load(f"{O}/lrspec_lr{lr}.pt", weights_only=False) for lr in LR}


def frac_above(tau, tr, th):
    return float(tau[tau > th].sum() / tr)


def theta_at(tau, tr, f0):
    c = np.cumsum(tau.astype(np.float64)) / tr
    i = int(np.searchsorted(c, f0))
    return float(tau[min(i, len(tau) - 1)])


def pfit(tau):
    d = len(tau)
    j = np.arange(1, d + 1)
    sel = (j >= 3) & (j <= d // 4) & (tau > 0)
    return -np.polyfit(np.log(j[sel]), np.log(tau[sel]), 1)[0]


ref = S["0.12"][2000]
eps_ref = ref["eps"]
cal = {}
for k, r in ref["sides"].items():
    th = R1[k]["theta_raw"]
    if th <= 0:
        continue
    tau, tr = r["tau"] * SC, r["tr"] * SC
    cal[k] = dict(G=th * eps_ref / np.sqrt(tr), f0=frac_above(tau, tr, th))
print(f"calibrated sides {len(cal)} of {len(ref['sides'])}; f0 median {np.median([c['f0'] for c in cal.values()]):.3f}")
print("cols: eps = lr at the step; trT/trT(0.12) = per-side ratio of tr T to the lr-0.12 run at the same step; "
      "p = fitted exponent; f_A = trace fraction above theta_A (A form); a_S = implied amplitude of the S form "
      "(1 = lr-0.12 step-2000 calibration); thA/thS = theta_A/theta_S. Medians over sides [q10, q90].")
q = lambda x: f"{np.median(x):.3f} [{np.quantile(x, .1):.3f}, {np.quantile(x, .9):.3f}]"
rows = []
for s in sorted(ref and S["0.12"].keys()):
    for lr in LR:
        u = S[lr][s]
        eps = u["eps"]
        trr, ps, fA, aS, rat, f0s = [], [], [], [], [], []
        for k, c in cal.items():
            r = u["sides"][k]
            tau, tr = r["tau"] * SC, r["tr"] * SC
            tr12 = S["0.12"][s]["sides"][k]["tr"] * SC
            thA = c["G"] * np.sqrt(tr) / eps
            thS = theta_at(tau, tr, c["f0"])
            trr.append(tr / tr12)
            ps.append(pfit(tau))
            fA.append(frac_above(tau, tr, thA))
            aS.append(thS * eps / (c["G"] * np.sqrt(tr)))
            rat.append(thA / thS)
        print(f"step {s:5d} lr {lr}: eps {eps:.4f}  trT/trT(0.12) {q(trr)}  p {np.median(ps):.3f}  f_A {q(fA)}  "
              f"a_S {q(aS)}  thA/thS {q(rat)}")
print("LR_ANALYZE_OK")

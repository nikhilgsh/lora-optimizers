"""Does the per-side d-side gradient spectrum drift late in training so that polon's floor δ = 1e-4 governs more noise
energy in the tail? CPU, reads stored per-side raw-T spectra (fx_*.pt), no model.

Per side (224 = 112 pairs x {A, B}) and state:
  tau_j      eigenvalues of the raw side second moment T = E[xᵀx] over 48 B16 noise gradients (d-1 directions, fp32 eigh)
  x_j        tau_j / max tau (clamped >= 0)
  bind_n     fraction of directions with x_j < 1e-4 (where polon's floor δ·max dominates the diagonal)
  bind_tr    fraction of tr T carried by those directions
  res_n      fraction with x_j < 1e-7 (below fp32-eigh resolution ~ eps·‖T‖; their tau is unreliable)
  dG_diag    Σ tau_j (y8² - y4²) / Σ tau_j y4², with the diagonal-floor gain y(δ) = 1/(x_j + δ), δ4 = 1e-4, δ8 = 1e-8
             (polon's D = q/max q + δ applied to the T spectrum: q -> tau in T's eigenbasis)
  dG_stored  the same ratio with the stored applied-metric gains y_j = u_jᵀ Y u_j (complement direction dropped):
             cand/l1 states: y4 = rule polon4 (polon-like metric rebuilt from the noise T at δ = 1e-4),
                             y8 = rule polon8 (same at the run's δ = 1e-8; U, K re-fit per δ)
             polon states:   y4 = polon's own metric (δ = 1e-4), y8 = polon_d8 (same U, K; Dinv at δ = 1e-8)
  PR         participation ratio (Σ tau)² / Σ tau²;  trT = Σ tau;  tmax = max tau
  p          power-law exponent: least-squares slope of -log tau_j vs log j over ranks j in [10, d/4]
# SPLIT: no selection step. All quantities are descriptive statistics of the stored spectra; nothing is chosen on one
#        sample and evaluated on it. Note: the stored y (polon4/polon8) were built from the same 48 noise batches as tau.
usage: python results/spectrum_drift/drift.py  -> results/spectrum_drift/{per_side.npz, summary.txt}
"""
import numpy as np
import torch

WT = "/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full/fx_{}.pt"
PO = "/mnt/home/nghosh/lora/results/polon_spectra/fx_{}.pt"
OUT = "/mnt/home/nghosh/lora/results/spectrum_drift"
STATES = {f"s{s}_{a}": WT.format(f"s{s}_{a}") for a in ("cand", "l1") for s in (2000, 4500, 7500, 8500)}
STATES.update({f"s{s}_polon": PO.format(f"s{s}_polon") for s in (4000, 4500)})
D4, D8 = 1e-4, 1e-8
Q = ["bind_n", "bind_tr", "res_n", "dG_diag", "dG_stored", "PR", "trT", "tmax", "p"]


def side_q(tau, y4, y8):
    t = np.clip(tau, 0, None)
    x = t / t.max()
    b = x < D4
    ya, yb = 1 / (x + D4), 1 / (x + D8)
    d = len(t) + 1
    j = np.arange(1, len(t) + 1)
    m = (j >= 10) & (j <= d // 4) & (t > 0)
    p = -np.polyfit(np.log(j[m]), np.log(t[m]), 1)[0]
    return dict(bind_n=b.mean(), bind_tr=t[b].sum() / t.sum(), res_n=(x < 1e-7).mean(),
                dG_diag=(t * (yb ** 2 - ya ** 2)).sum() / (t * ya ** 2).sum(),
                dG_stored=(t * (y8 ** 2 - y4 ** 2)).sum() / (t * y4 ** 2).sum(),
                PR=t.sum() ** 2 / (t ** 2).sum(), trT=t.sum(), tmax=t.max(), p=p)


per = {}
for st, path in STATES.items():
    u = torch.load(path, map_location="cpu", weights_only=False)
    r4, r8 = ("polon", "polon_d8") if st.endswith("polon") else ("polon4", "polon8")
    rows = []
    for (i, s), dd in sorted(u["side_stats"]["raw"].items()):
        tau = dd["tau"].double().numpy()
        y4 = np.asarray(dd["y"][r4], dtype=np.float64)[:-1]
        y8 = np.asarray(dd["y"][r8], dtype=np.float64)[:-1]
        assert len(y4) == len(tau), (st, i, s, len(y4), len(tau))
        q = side_q(tau, y4, y8)
        rows.append((u["names"][i].split(".")[-1], i, s, q))
    per[st] = rows
    print(st, len(rows), "sides", flush=True)
    del u

mods = sorted({r[0] for r in per["s4500_cand"]})
np.savez_compressed(f"{OUT}/per_side.npz", **{f"{st}|{k}": np.array([r[3][k] for r in rows])
                                               for st, rows in per.items() for k in Q},
                    **{f"{st}|key": np.array([f"{r[1]}{r[2]}|{r[0]}" for r in rows]) for st, rows in per.items()})


def fmt(v):
    return f"{np.median(v):.3g} [{np.quantile(v, .1):.3g}, {np.quantile(v, .9):.3g}]"


L = []
L.append("median [q10, q90] over sides; per module and 'all'. States: cand/l1 runs at δ=1e-8 (lr 0.12, Nesterov); "
         "polon run at δ=1e-4 (lr 0.19, no Nesterov).")
for k in Q:
    L.append(f"\n## {k}")
    L.append(f"{'state':12s} " + " | ".join(f"{m}" for m in ["all"] + mods))
    for st, rows in per.items():
        cells = [fmt(np.array([r[3][k] for r in rows]))]
        for m in mods:
            cells.append(f"{np.median([r[3][k] for r in rows if r[0] == m]):.3g}")
        L.append(f"{st:12s} " + " | ".join(cells))
L.append("\n## paired per-side ratio (later / earlier state, same side): median [q10, q90] over 224 sides")
pairs = [(a + "_" + arm, b + "_" + arm) for arm in ("cand", "l1") for a, b in
         (("s2000", "s4500"), ("s4500", "s7500"), ("s4500", "s8500"), ("s7500", "s8500"))] + [("s4000_polon", "s4500_polon")]
for k in Q:
    for a, b in pairs:
        va = np.array([r[3][k] for r in per[a]])
        vb = np.array([r[3][k] for r in per[b]])
        ok = np.abs(va) > 0
        L.append(f"{k:10s} {b}/{a}: {fmt(vb[ok] / va[ok])}  (n={ok.sum()})")
txt = "\n".join(L)
open(f"{OUT}/summary.txt", "w").write(txt + "\n")
print(txt)

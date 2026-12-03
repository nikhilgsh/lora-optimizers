"""Net-SNR profile vs τ from results/ckpt_signal/ckpt_signal.json (definitions fixed before the data arrived).

Per side, directions pooled in bins of log10(τ_j / mean τ) (edges -2, -1.5, ..., 1; bins with ≥ 8 directions):
  raw   s2(4500)  = Σ_bin C(4500,4500)                       (single checkpoint, includes the noise-floor gradient)
  net   s2_net    = Σ_bin ½[C(2000,4500) + C(4500,7000)]      (cross-checkpoint: floor-free, persistent signal only)
  noise n(4500)   = Σ_bin noise_j(4500)
  SNR_raw = raw / n, SNR_net = net / n;  floor share = 1 - net / raw (pooled over the side)
Slope β of log10 SNR vs log10 median τ per side, weighted by polon's step-energy share τ_j y_j² of the bin
(y = polon's gains from results/matched_states/fx_s4500_polon.pt), using bins with positive numerator.
Decision (model_hierarchy_audit F2): optimal shape SNR_j/(τ_j + θ) is the damped inverse iff β_net ≈ 0;
otherwise τ^β/(τ + θ). Also: persistence ratio C(4500,8500)/C(4500,7000) by band (signal decay over the run).
# SPLIT: inherited from ckpt_signal.py (basis, measurement halves disjoint)
"""
import json, sys
import numpy as np
import torch

j = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "/mnt/home/nghosh/lora/results/ckpt_signal/ckpt_signal.json"))
fx = torch.load("/mnt/home/nghosh/lora/results/matched_states/fx_s4500_polon.pt", map_location="cpu", weights_only=False)
raw_fx, names = fx["side_stats"]["raw"], fx["names"]
edges = np.array([-np.inf, -2, -1.5, -1, -0.5, 0, 0.5, 1, np.inf])
res = {"raw": [], "net": []}; floor = []; pers = []; bandrows = []
for key, s in j["sides"].items():
    t = np.array(s["tau"]); C = {k: np.array(v) for k, v in s["C"].items()}; n = np.array(s["noise"]["4500"])
    raw = C["4500_4500"]; net = 0.5 * (C["2000_4500"] + C["4500_7000"])
    y = np.asarray(raw_fx[(names.index(s["name"]), s["side"])]["y"]["polon"], dtype=np.float64)[: len(t)]
    m = min(len(t), len(y)); t, raw, net, n, y = t[:m], raw[:m], net[:m], n[:m], y[:m]
    ok = t > 0; e = t * y * y; e = e / e[ok].sum()
    lt = np.log10(t / t[ok].mean()); b = np.digitize(lt, edges) - 1
    floor.append(1 - net[ok].sum() / raw[ok].sum())
    p7, p85 = C["4500_7000"], C["4500_8500"]
    for nm, num in (("raw", raw), ("net", net)):
        c_, v_, w_ = [], [], []
        for q in range(len(edges) - 1):
            sel = ok & (b == q)
            if sel.sum() >= 8 and num[sel].sum() > 0 and n[sel].sum() > 0:
                c_.append(np.log10(np.median(t[sel]))); v_.append(np.log10(num[sel].sum() / n[sel].sum())); w_.append(e[sel].sum())
        if len(c_) >= 3:
            res[nm].append(np.polyfit(c_, v_, 1, w=np.sqrt(np.array(w_) + 1e-6))[0])
    row = []
    for q in range(len(edges) - 1):
        sel = ok & (b == q)
        row.append((net[sel].sum() / raw[sel].sum() if sel.sum() >= 8 and raw[sel].sum() > 0 else np.nan,
                    p85[sel].sum() / p7[sel].sum() if sel.sum() >= 8 and p7[sel].sum() > 0 else np.nan, e[sel].sum()))
    bandrows.append(row)
B = np.array(bandrows)
lab = ["<-2", "-2..-1.5", "-1.5..-1", "-1..-0.5", "-0.5..0", "0..0.5", "0.5..1", ">1"]
print(f"{len(j['sides'])} sides")
print("Columns: SNR definition | slope β (SNR ∝ τ^β), median over sides | q10 | q90 | n sides")
for k, v in res.items():
    v = np.array(v); print(f"  {k:4s} | {np.median(v):+.2f} | {np.quantile(v,.1):+.2f} | {np.quantile(v,.9):+.2f} | {len(v)}")
print(f"floor share 1 - net/raw, pooled per side: median {np.median(floor):.2f} (q10 {np.quantile(floor,.1):.2f}, q90 {np.quantile(floor,.9):.2f}); model predicted 0.31-0.61")
print("Columns: log10 τ/τ̄ band | median net/raw | median C(4500,8500)/C(4500,7000) | median step-energy share")
for q, l in enumerate(lab):
    print(f"  {l:9s} | {np.nanmedian(B[:, q, 0]):6.2f} | {np.nanmedian(B[:, q, 1]):6.2f} | {np.median(B[:, q, 2]):.3f}")
print("ANALYZE_DONE")

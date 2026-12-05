"""Shape test for the d-side metric. Under the one-step objective (optimal_metric.md (2')) the optimal gain is
p_j ∝ SNR_j / (tau_j + theta'); the damped inverse 1/(tau_j + theta) needs SNR_j uniform. Measure SNR(tau) per side from
the per-direction cross-fit (results/head_xf/dir_*.json: s2dir_xf, ndir_xf bias-corrected on a disjoint batch set,
tau_dir out of sample), pooled in log-tau bins relative to the side's mean tau: SNR_bin = sum s2 / sum n.
Reports per bin: median over sides of SNR_bin / SNR_side (SNR_side = pooled over all directions), the step-energy
share of the bin under polon's gains (tau_j y_j^2, from fx_s4500_polon.pt), and a power-law slope a of SNR ∝ tau^a.
# SPLIT: SNR from the disjoint 'xf' set; tau from the 'tau' set; selects nothing
"""
import json, numpy as np, torch
d = torch.load("/mnt/home/nghosh/lora/results/matched_states/fx_s4500_polon.pt", map_location="cpu", weights_only=False)
raw, names = d["side_stats"]["raw"], d["names"]
edges = np.array([-np.inf, -6, -4, -2, -1, 0, 1, 2, np.inf])   # log10(tau / mean tau)
rel, share, slopes = [], [], []
for f in ["dir_attn", "dir_mlp"]:
    j = json.load(open(f"/mnt/home/nghosh/lora/results/head_xf/{f}.json"))
    for rec in j["per_side"].values():
        key = (names.index(rec["name"]), rec["side"]); s = raw[key]
        t = np.array(rec["tau_dir"]); s2 = np.array(rec["s2dir_xf"]); n = np.array(rec["ndir_xf"])
        y = np.asarray(s["y"]["polon"], dtype=np.float64)[: len(t)]; m = min(len(t), len(y)); t, s2, n, y = t[:m], s2[:m], n[:m], y[:m]
        ok = t > 0; lt = np.log10(t[ok] / t[ok].mean()); b = np.digitize(lt, edges) - 1
        snr_side = s2[ok].sum() / n[ok].sum(); e = (t * y * y)[ok]; e = e / e.sum()
        rel.append([s2[ok][b == k].sum() / n[ok][b == k].sum() / snr_side if (b == k).sum() >= 8 else np.nan for k in range(len(edges) - 1)])
        share.append([e[b == k].sum() for k in range(len(edges) - 1)])
        cen = [np.log10(np.median(t[ok][b == k])) for k in range(len(edges) - 1) if (b == k).sum() >= 8 and s2[ok][b == k].sum() > 0]
        val = [np.log10(s2[ok][b == k].sum() / n[ok][b == k].sum()) for k in range(len(edges) - 1) if (b == k).sum() >= 8 and s2[ok][b == k].sum() > 0]
        if len(cen) >= 3: slopes.append(np.polyfit(cen, val, 1)[0])
rel, share = np.array(rel), np.array(share)
lab = ["<1e-6", "1e-6..1e-4", "1e-4..1e-2", "1e-2..0.1", "0.1..1", "1..10", "10..100", ">100"]
print(f"{len(rel)} sides. Columns: tau/mean-tau bin | median over sides of bin SNR / side SNR | median step-energy share under polon")
for k, l in enumerate(lab):
    print(f"  {l:11s} | {np.nanmedian(rel[:, k]):9.3g} | {np.median(share[:, k]):.3f}")
print(f"power-law slope a (SNR ∝ tau^a) over bins: median {np.median(slopes):.2f}, q10 {np.quantile(slopes,.1):.2f}, q90 {np.quantile(slopes,.9):.2f}")
print("SNR_PROFILE_DONE")

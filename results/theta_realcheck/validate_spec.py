"""Tracker-reconstructed T (lrspec_lr0.12.pt, step 2000) vs measured raw-T spectrum of fx_s2000_cand.pt (same ckpt)."""
import numpy as np, torch
O = "/mnt/home/nghosh/lora/results/theta_realcheck"
fx = torch.load("/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full/fx_s2000_cand.pt", map_location="cpu", weights_only=False)
rec = torch.load(f"{O}/lrspec_lr0.12.pt", weights_only=False)[2000]["sides"]
raw = fx["side_stats"]["raw"]; R1 = fx["meta"]["rule_info"]["R1p"]
rt, rtop, rf, dm = [], [], [], 0
SC = 256.0  # global scale: rec tr / meas tr = 1/r (r = 256), constant across sides (first run of this check)
for k, st in raw.items():
    r = rec[k]
    if r["d"] != st["d"]:
        dm += 1; continue
    tau_m = np.concatenate([st["tau"].numpy(), [max(st["trace"] - float(st["tau"].sum()), 0)]])
    r = dict(r, tr=r["tr"] * SC, tau=r["tau"] * SC)
    rt.append(r["tr"] / st["trace"])
    rtop.append(r["tau"][:16].sum() / tau_m[:16].sum())
    th = R1[k]["theta_raw"]
    if th > 0:
        fm = tau_m[tau_m > th].sum() / tau_m.sum(); fr = r["tau"][r["tau"] > th].sum() / r["tau"].sum()
        rf.append((fm, fr))
rf = np.array(rf)
q = lambda x: f"med {np.median(x):.3f} q10 {np.quantile(x,.1):.3f} q90 {np.quantile(x,.9):.3f}"
print(f"d mismatches {dm}; tr T rec/meas {q(rt)} (after x{SC:g}); top-16 eig sum rec/meas {q(rtop)}")
print(f"f at derived theta: measured {q(rf[:,0])}; reconstructed {q(rf[:,1])}; diff rec-meas {q(rf[:,1]-rf[:,0])}; n={len(rf)}")

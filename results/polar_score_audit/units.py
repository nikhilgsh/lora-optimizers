"""Per-side unit checks at a scored state (CPU): q floor coverage, θ conversion factor, tracker trace units,
polon4's deployed λ = c τ vs the cand tracker's K, and the ḡ-estimation noise in the scorer's momentum input."""
import sys, numpy as np, torch
sys.path.insert(0, "/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3")   # audit of the worktree's code
from lora_playground.applied_metric import Checkpoint, side, rdinv
ck_path, unit = sys.argv[1], sys.argv[2]
D = "/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full/"
ck = Checkpoint(ck_path)
u = torch.load(D + unit + ".pt", weights_only=False, map_location="cpu")
raw = u["side_stats"]["raw"]
info = u["meta"]["rule_info"]
rows = []
for (i, s), st in raw.items():
    f = side(ck, i, s, "cand")
    q = f["Dinv"].pow(-2)  # D = (q + δ qmax)/qmax at δ_run
    qq = ck.ps[i]["Q" if s == "A" else "P"].double()
    qr = qq / qq.max()
    d, k = qq.shape[0], f["K"].shape[0]
    trN = ((d - k) * f["l"].item() + f["K"].sum().item())
    p4 = st.get("polon4_stats")
    lam4 = (p4["K_units_c"] * p4["tau"]).numpy() if p4 is not None else None
    # raw-T (Dinv = 1) noise trace and unbiased signal power on this side
    nj, s2 = st["n"].numpy() if torch.is_tensor(st["n"]) else st["n"], st["s2"].numpy() if torch.is_tensor(st["s2"]) else st["s2"]
    trS = float(np.sum(nj) + float(st["n_bulk"]) * (d - len(nj)))
    sig = float(np.sum(s2) + float(st["s2_bulk"]) * (d - len(s2)))
    rows.append(dict(frac_q_lt_1e4=float((qr < 1e-4).float().mean()), frac_q_lt_1e6=float((qr < 1e-6).float().mean()),
                     conv=float(q.mean() * (1 / q).mean()), trN_over_d=trN / d, ell=f["l"].item(),
                     K_med=float(f["K"].median()), K_max=float(f["K"].max()),
                     lam4_med=float(np.median(lam4)) if lam4 is not None else np.nan,
                     lam4_max=float(np.max(lam4)) if lam4 is not None else np.nan,
                     lam4_min=float(np.min(lam4)) if lam4 is not None else np.nan,
                     c4=p4["K_units_c"] if p4 is not None else np.nan, trS=trS, sig=sig))
def med(k):
    return np.median([r[k] for r in rows])
def q_(k, p):
    return np.percentile([r[k] for r in rows], p)
print(f"{unit} ({len(rows)} sides)")
for k in ("frac_q_lt_1e4", "frac_q_lt_1e6", "conv", "trN_over_d", "ell", "K_med", "K_max", "lam4_med", "lam4_max", "lam4_min"):
    print(f"  {k:14s} median {med(k):.4g}  [p10 {q_(k,10):.4g}, p90 {q_(k,90):.4g}]")
trS = sum(r["trS"] for r in rows); sig = sum(r["sig"] for r in rows)
print(f"  network: tr Σ_B16 {trS:.4e}, unbiased ‖ḡ‖² {sig:.4e}, SNR ‖ḡ‖²/trΣ {sig/trS:.4f}; nu {u['meta']['nu']:.4f}; "
      f"1/48 {1/48:.4f}; 1/24 {1/24:.4f}")
print(f"  input noise (units of trΣ): true stationary ν = {u['meta']['nu']:.4f}; scorer N-input ν+1/48 = {u['meta']['nu']+1/48:.4f}; "
      f"π-input ν+1/24 = {u['meta']['nu']+1/24:.4f}")
for R in ("R1p", "R1pq", "R1ph"):
    if R in info and info[R]:
        tw = [v["theta_w"] for v in info[R].values()]
        print(f"  {R}: θ_w median {np.median(tw):.3g}")

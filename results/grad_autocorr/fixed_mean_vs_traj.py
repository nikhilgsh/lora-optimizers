"""Trajectory rows Z_t (snr_dir blocks, steps 200-400) against the fixed-weight mean gradient μ at the step-400
checkpoint of the same recipe (t_vs_gn T_share1..4, 200 B16 batches): μ = Σ zsum_emp / n.
Prints: tr T_fix (mean per-batch ‖Z‖², fixed weights), ‖μ‖²/tr T_fix (mean share), trajectory mean ‖Z_t‖² over
the last 20 steps, and a_t = ⟨Z_t, μ⟩/‖μ‖² (projection coefficient; = 1 on average if μ is Z_t's mean),
cos_t = ⟨Z_t, μ⟩/(‖Z_t‖‖μ‖), averaged over step bands; split-half check: ⟨μ_h0, μ_h1⟩/(‖μ_h0‖‖μ_h1‖)
from shares (1,2) vs (3,4)."""
import glob, os, sys
import torch
CK = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn"; BL = "/mnt/home/nghosh/lora/results/snr_dir/blocks"
for stem in ["L11_v_proj_B", "L3_v_proj_B", "L11_q_proj_A", "L11_q_proj_B", "L3_q_proj_A", "L3_q_proj_B",
             "L11_down_proj_A", "L11_up_proj_B", "L3_down_proj_A", "L3_up_proj_B"]:
    parts = [torch.load(f"{CK}/T_share{i}/{stem}.pt", weights_only=False, map_location="cpu") for i in (1, 2, 3, 4)]
    if not all("zsum_emp" in p for p in parts): print(stem, "missing zsum"); continue
    n = [sum(p["n_half"]) for p in parts]
    zs = [p["zsum_emp"].double() for p in parts]
    mu = sum(zs) / sum(n); m0 = (zs[0] + zs[1]) / (n[0] + n[1]); m1 = (zs[2] + zs[3]) / (n[2] + n[3])
    trT = sum(sum(p["tr_emp"]) for p in parts) / sum(n)
    L, m, s = stem.split("_")[0][1:], "_".join(stem.split("_")[1:3]), stem[-1]
    sub = "mlp" if m in ("down_proj", "up_proj") else "self_attn"
    rec = torch.load(f"{BL}/layers_{L}_{sub}_{m}_{s}.pt", weights_only=False, map_location="cpu")
    Z = rec["Z"].double(); st = rec["steps"]
    F = Z.reshape(Z.shape[0], -1); mf = mu.reshape(-1)
    a = F @ mf / mf.square().sum(); cs = F @ mf / (F.norm(dim=1) * mf.norm())
    sh = mf.square().sum().item() / trT
    split = (m0.reshape(-1) @ m1.reshape(-1) / (m0.norm() * m1.norm())).item()
    bands = {"200-299": slice(0, 100), "300-379": slice(100, 180), "380-400": slice(180, 201), "400": slice(200, 201)}
    print(f"{stem}: n={sum(n)} trT_fix={trT:.3e} traj‖Z‖²(381-400)={F[-20:].square().sum(1).mean():.3e} "
          f"share_fix={sh:.3f} split-half cos(μ0,μ1)={split:.3f} | " +
          " ".join(f"{b}: a={a[sl].mean():+.3f} cos={cs[sl].mean():+.3f}" for b, sl in bands.items()), flush=True)

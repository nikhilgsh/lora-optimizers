"""Does curvature explain the ramp in R_t = -<G, Δw_t> over the 39-step window? (candidate, lr 0.12, redo shares)
Local quadratic per side: g(w) ≈ G + (w - w̄) H_d (row form), H_d = N_TOK (T_fish - z̄ᵀz̄) the d-side Gauss-Newton with
identity r-side (as lag_an.py); cross-factor (A-B) and cross-side terms are NOT in it.
  R_t   = -<G, Δw_t>                                   first-order progress at the fixed mean gradient
  C_t   = <(w_t^mid - w̄) H_d, Δw_t>,  w_t^mid = (w_t + w_{t+1})/2     the curvature correction
  d_t   = R_t - C_t                                    descent at the step's own point (quadratic model)
Summed over the 38 sides. If H_d explains the ramp, d_t is flat while R_t ramps.
usage: python ramp_curv.py <step>"""
import os, sys, torch
from safetensors import safe_open
STEP = int(sys.argv[1]); F = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12/"
dev, N_TOK = "cuda", 23401.0
itd = F + f"iter{STEP}"; files = sorted(os.listdir(itd), key=lambda f: int(f.split("step")[1].split(".")[0]))
hs = [safe_open(os.path.join(itd, f), "pt", device="cpu") for f in files]
dirs = [F + f"bar{STEP}_s{i}" for i in (1, 2)]
R = torch.zeros(39, dtype=torch.float64, device=dev); C = torch.zeros_like(R)
for stem in sorted(s[:-3] for s in os.listdir(dirs[0]) if s.startswith("L")):
    P = [torch.load(os.path.join(d, stem + ".pt"), weights_only=False, map_location=dev) for d in dirs]
    name, s = P[0]["name"], P[0]["side"]; r = P[0]["zsum_emp"].shape[0]; n = sum(sum(p["n_half"]) for p in P)
    G = sum(p["zsum_emp"].double() for p in P) * r ** 0.5 / n
    Tf = sum(p["fish_h0"].double() * p["n_half"][0] + p["fish_h1"].double() * p["n_half"][1] for p in P) / n
    zf = sum(p["zsum_fish"].double() for p in P) / n
    H = N_TOK * (Tf - zf.T @ zf)
    W = torch.stack([h.get_tensor(f"_orig_mod.base_model.model.{name}[default].{s}").to(dev).double() for h in hs])
    if s == "B": W = W.transpose(1, 2)
    dW = W[1:] - W[:-1]; mid = 0.5 * (W[1:] + W[:-1]) - W.mean(0)
    R += -(dW * G).sum((1, 2)); C += ((mid @ H) * dW).sum((1, 2))
d = R - C
t = torch.arange(39, dtype=torch.float64, device=dev); t = t - t.mean()
sl = lambda x: ((x * t).sum() / t.square().sum()).item()
print(f"step {STEP}: slope(R) {sl(R):.2e}  slope(C) {sl(C):.2e}  slope(d) {sl(d):.2e} per step")
print(f"  mean R {R.mean().item():.2e}  mean C {C.mean().item():.2e}  mean d {d.mean().item():.2e}")
print("  d_t x1e6:", " ".join(f"{x*1e6:.0f}" for x in d.tolist()))

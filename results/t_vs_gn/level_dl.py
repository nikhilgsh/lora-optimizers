"""Level that minimizes the expected one-step loss change of a normalized, noise-dominated step, vs the step size along
the lr decay. Candidate's own lr-0.12 run (redo shares at w̄, tracker state at the checkpoint, the 40 saved iterates).
Per side, raw coordinates, Y(x) = Dinv (Uo K⁻¹ Uoᵀ + x P) Dinv (x = 1/ℓ), momentum m = ḡ + noise with per-element
variance factor κ = (1−β1)/(1+β1) = 0.0526 of the per-batch noise C = T − ḡᵀḡ/r (rows convention, T = E[ZᵀZ], Z = g/√r):
  N(x)²  = ‖ḡ Y‖² + κ r tr(Y C Y)                       step norm² of W = m Y (expected)
  ΔL(x; s) = − s ⟨ḡ, ḡ Y⟩ / N  +  (s²/2) [‖ḡ Y H^½‖² + κ r tr(H Y C Y)] / N²       (step Δ = −s W/‖W‖, second order)
  H = N_TOK · T_fish (per-row d-side Gauss–Newton, as lag_an.py), s = the measured per-side step norm ‖w_{t+1} − w_t‖_F
  (mean over the 39 saved steps after the checkpoint) times f, f = lr(t)/lr(checkpoint) ∈ {1, 0.5, 0.25, 0.1, 0.03}.
Reported per side and f: ℓ_opt = 1/argmin_x ΔL over a log grid ℓ ∈ [1e-2, 1e3], and ΔL at ℓ_opt, the PPCA ℓ and ℓ = 1.
usage: python level_dl.py <step> <out json>"""
import json, os, sys
import torch
from safetensors import safe_open
sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
from states import Checkpoint, pair_index, side  # noqa: E402
dev = "cuda" if torch.cuda.is_available() else "cpu"
st, outp = int(sys.argv[1]), sys.argv[2]
F = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12/"
N_TOK, KAPPA, FR = 23401.0, (1 - 0.9) / (1 + 0.9), (1.0, 0.5, 0.25, 0.1, 0.03)
ck = Checkpoint(F + f"ckpt{st}")
dirs = [F + f"bar{st}_s{i}" for i in (1, 2)]
itd = F + f"iter{st}"
files = sorted(os.listdir(itd), key=lambda f: int(f.split("step")[1].split(".")[0]))
hs = [safe_open(os.path.join(itd, f), "pt", device="cpu") for f in files]
grid = torch.logspace(-2, 3, 121, dtype=torch.float64, device=dev)        # ℓ values
res = []
for stem in sorted(s[:-3] for s in os.listdir(dirs[0]) if s.startswith("L")):
    P = [torch.load(os.path.join(d, stem + ".pt"), weights_only=False, map_location=dev) for d in dirs]
    name, sd = P[0]["name"], P[0]["side"]
    r = P[0]["zsum_emp"].shape[0]
    n = sum(sum(p["n_half"]) for p in P)
    G = sum(p["zsum_emp"].double() for p in P) * r ** 0.5 / n
    T = sum(p["emp_h0"].double() * p["n_half"][0] + p["emp_h1"].double() * p["n_half"][1] for p in P) / n
    C = T - G.T @ G / r
    Tf = sum(p["fish_h0"].double() * p["n_half"][0] + p["fish_h1"].double() * p["n_half"][1] for p in P) / n
    zf = sum(p["zsum_fish"].double() for p in P) / n
    H = N_TOK * (Tf - zf.T @ zf)
    key = f"_orig_mod.base_model.model.{name}[default].{sd}"
    W = torch.stack([h.get_tensor(key).to(dev).double() for h in hs])
    if sd == "B":
        W = W.transpose(1, 2)
    s0 = (W[1:] - W[:-1]).flatten(1).norm(dim=1).mean().item()
    f = side(ck, pair_index(name), sd, "cand", dev=dev)
    Di, K = f["Dinv"], f["K"]
    Uo, _ = torch.linalg.qr(f["U"])
    A = Di[:, None] * Uo                      # Dinv Uo
    Ysp = (A / K) @ A.T                       # Dinv Uo K⁻¹ Uoᵀ Dinv
    Pd = torch.diag(Di.square()) - A @ A.T    # Dinv P Dinv
    # every term is a polynomial in x of degree <= 2: compute its coefficients once
    g0, g1 = G @ Ysp, G @ Pd
    CS, CP = C @ Ysp, C @ Pd
    def tr(Xa, Xb):
        return (Xa * Xb.T).sum().item()          # tr(Xa Xb)
    lin_c = ((G * g0).sum().item(), (G * g1).sum().item())
    N2_c = (g0.square().sum().item() + KAPPA * r * tr(Ysp, CS),
            2 * (g0 * g1).sum().item() + KAPPA * r * 2 * tr(Pd, CS),
            g1.square().sum().item() + KAPPA * r * tr(Pd, CP))
    HY, HP = H @ Ysp, H @ Pd
    q_c = ((g0 @ H * g0).sum().item() + KAPPA * r * tr(HY, CS),
           2 * (g0 @ H * g1).sum().item() + KAPPA * r * (tr(HY, CP) + tr(HP, CS)),
           (g1 @ H * g1).sum().item() + KAPPA * r * tr(HP, CP))
    def terms(x):
        return (lin_c[0] + lin_c[1] * x, q_c[0] + q_c[1] * x + q_c[2] * x * x, N2_c[0] + N2_c[1] * x + N2_c[2] * x * x)
    tab = [terms(1.0 / l.item()) for l in grid]
    out = {"name": name, "side": sd, "step_norm": s0, "l_ppca": f["l"].item(), "by_f": {}}
    for fr in FR:
        s = s0 * fr
        dl = torch.tensor([-s * a / N2 ** 0.5 + 0.5 * s * s * q / N2 for a, q, N2 in tab])
        i = int(dl.argmin())
        def at(l):
            a, q, N2 = terms(1.0 / l)
            return -s * a / N2 ** 0.5 + 0.5 * s * s * q / N2
        out["by_f"][str(fr)] = {"l_opt": grid[i].item(), "dl_opt": dl[i].item(), "dl_ppca": at(f["l"].item()), "dl_one": at(1.0)}
    res.append(out)
json.dump(res, open(outp, "w"), indent=1)
print("LEVEL_DL_OK", st, len(res))

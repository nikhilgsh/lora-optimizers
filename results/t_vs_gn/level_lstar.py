"""Finite-horizon tuned loss L*_T (polar_step_flow.md §5b, Prop. 7; lstar.variant) along the level family, on the
candidate's own lr-0.12 states and redo shares (as level_rho.py / level_jcurve.py).
Family Y(t) = Dinv (P + t U K^-1 Uᵀ) Dinv = S Sᵀ with S = Dinv (P + √t U K^-1/2 Uᵀ); t = deployed level
(t = ℓ_own candidate, t = 1 polon's pin, large t span-heavy). Unlike J (degenerate maximizer t -> ∞), L*_T charges
the bulk's unrealised progress over the horizon T, so it can have an interior optimum.
Per side: L*_T(t) (per-factor tuned ε, c-free units, lower is better) on a grid of t, at T in lstar.TS; signal
split-half from shares s1 vs s2, noise from both.
usage: python results/t_vs_gn/level_lstar.py <step> <out json>"""
import json, os, sys
import torch
sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: lstar's per-factor L*
from states import Checkpoint, pair_index, side  # noqa: E402
from lstar import variant, TS  # noqa: E402
from jfun import dev  # noqa: E402
st = int(sys.argv[1]); outp = sys.argv[2]
F = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_cand_lr0.12/"
ck = Checkpoint(F + f"ckpt{st}")
dirs = [F + f"bar{st}_s{i}" for i in (1, 2)]
GRID = [0.1, 0.3, 1.0, 3.0, 10.0, 100.0]
res = []
for stem in sorted(s[:-3] for s in os.listdir(dirs[0]) if s.startswith("L")):
    parts = []
    for dd in dirs:
        o = torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location=dev)
        r = o["zsum_emp"].shape[0]; nh = o["n_half"]
        parts.append({"n": sum(nh), "sG": o["zsum_emp"].to(torch.float64) * r ** 0.5, "sGG": o["rrsum_emp"].to(torch.float64) * r,
                      "sGtG": (o["emp_h0"].to(torch.float64) * nh[0] + o["emp_h1"].to(torch.float64) * nh[1]) * r})
        name, s = o["name"], o["side"]; del o
    f = side(ck, pair_index(name), s, "cand", dev=dev)
    Uo = torch.linalg.qr(f["U"])[0]; Di = f["Dinv"]; d = Di.shape[0]
    P = torch.eye(d, dtype=torch.float64, device=dev) - Uo @ Uo.T
    l = f["l"].item()
    row = {"name": name, "side": s, "d": d, "l_own": l, "L": {}}
    for t in sorted(set(GRID + [l])):
        Sm = Di[:, None] * (P + (Uo * (t / f["K"]).sqrt()) @ Uo.T)
        v = variant(parts[:1], parts[1:], parts, Sm, r)
        row["L"][str(t)] = {str(T): {k: v[f"T{T}"][k] for k in ("L", "eps_lam_max", "edge_grid", "sat_frac_signed")} for T in TS}
        del Sm; torch.cuda.empty_cache()
    res.append(row)
    msg = []
    for T in TS:
        Ls = {float(t): row["L"][t][str(T)]["L"] for t in row["L"]}
        tb = min(Ls, key=Ls.get); L0 = Ls[l]
        msg.append(f"T{T}: argmin t {tb:g}, L(1)/L(ℓ) {Ls[1.0]/L0:.3f}, L(best)/L(ℓ) {Ls[tb]/L0:.3f}")
    print(f"{stem:16s} ℓ={l:.3f} | " + " | ".join(msg), flush=True)
    json.dump(res, open(outp, "w"), indent=1)
    del parts, P
print("LEVEL_LSTAR_OK", st, len(res))

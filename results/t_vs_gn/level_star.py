"""Progress-maximizing level of a normalized, noise-dominated step, on real states (own lr-0.12 runs, redo shares).
In the rule's coordinates (C̃ = Dinv C Dinv, g̃ = ḡ Dinv rows) with Uo = orth(U), K the rule's stored K, P = I − Uo Uoᵀ,
family Y = Uo K⁻¹ Uoᵀ + x P (x = 1/ℓ):
  a = Σ_rows Σ_i (g̃¹u_i)(g̃²u_i)/K_i   b = Σ_rows <g̃¹P, g̃²P>   (split-half: unbiased signal; ¹,² = the two share dirs)
  c = Σ_i u_iᵀ C̃ u_i / K_i²            d = tr(P C̃ P)            (C = T − ḡḡᵀ, noise)
  π(x) ∝ (a + b x)/√(c + d x²)  is maximized at x* = b c/(a d), i.e.  ℓ* = a d/(b c).
Reported per side: ℓ*, the rule's own ℓ (oil; Φ: its ℓ), and π at ℓ*, ℓ_own, ℓ = 1 relative to π(ℓ*).
usage: python level_star.py <rule> <step> <out json>"""
import json, os, sys
import torch
sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
from states import Checkpoint, pair_index, side  # noqa: E402
dev = "cuda" if torch.cuda.is_available() else "cpu"
rule, st, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
F = f"/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/lin_{rule}_lr0.12/"
ck = Checkpoint(F + f"ckpt{st}")
dirs = [F + f"bar{st}_s{i}" for i in (1, 2)]
res = []
for stem in sorted(s[:-3] for s in os.listdir(dirs[0]) if s.startswith("L")):
    P = [torch.load(os.path.join(d, stem + ".pt"), weights_only=False, map_location=dev) for d in dirs]
    r = P[0]["zsum_emp"].shape[0]
    G = [p["zsum_emp"].double() * r ** 0.5 / sum(p["n_half"]) for p in P]
    n = sum(sum(p["n_half"]) for p in P)
    T = sum(p["emp_h0"].double() * p["n_half"][0] + p["emp_h1"].double() * p["n_half"][1] for p in P) / n
    Gm = (G[0] + G[1]) / 2
    C = T - Gm.T @ Gm / r          # noise covariance per row (Z = g/√r convention: T = E[ZᵀZ])
    f = side(ck, pair_index(P[0]["name"]), P[0]["side"], rule, dev=dev)
    Di = f["Dinv"]; Uo, _ = torch.linalg.qr(f["U"]); K = f["K"]
    Ct = Di[:, None] * C * Di[None, :]
    g1, g2 = G[0] * Di[None, :], G[1] * Di[None, :]
    p1, p2 = g1 @ Uo, g2 @ Uo
    a = ((p1 * p2) / K).sum().item()
    b = ((g1 * g2).sum() - (p1 * p2).sum()).item()
    CU = torch.einsum("di,de,ei->i", Uo, Ct, Uo)
    c = (CU / K.square()).sum().item()
    d = (torch.trace(Ct) - CU.sum()).item()
    pi = lambda x: (a + b * x) / (c + d * x * x) ** 0.5
    ls = a * d / (b * c) if b > 0 and a > 0 else float("nan")
    lo = f["l"].item()
    res.append({"name": P[0]["name"], "side": P[0]["side"], "l_star": ls, "l_own": lo,
                "pi_own_rel": pi(1 / lo) / pi(1 / ls) if ls == ls else None, "pi_one_rel": pi(1.0) / pi(1 / ls) if ls == ls else None})
json.dump(res, open(outp, "w"), indent=1)
print("LEVEL_STAR_OK", rule, st, len(res))

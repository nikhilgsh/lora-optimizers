"""Share s of the implicit curvature penalty ⟨H, Y⟩ (∝ ½⟨H, Σ⟩ with Σ = (εc/2) Y under C = cH) carried by each
rule's tracked span, on real states (own lr-0.12 runs, steps 250 / 500) with H ≈ T/c, T = held-out true-target second
moment at w̄ (redo shares, both batch sets pooled). Applied metric (results/common/states.py) with Uo = orth(U):
  Y = Dinv (P + Uo diag(1/λ) Uoᵀ) Dinv,  λ = K/ℓ,  P = I − Uo Uoᵀ       (scale is irrelevant: s is a ratio)
  s = tr(T Dinv Uo diag(1/λ) Uoᵀ Dinv) / tr(T Y)
Versions: "own" (the rule's λ), and "pinned" (the same state with ℓ := 1, i.e. λ = K: polon's level).
Prediction (derivation, polar_step_flow.md §5g): s(pinned) > s(cand) > s(Φ); in the two-block model s = k/(k+(d−k)ρ).
usage: python penalty_share.py <out json>"""
import json, os, re, sys
import torch
sys.path.insert(0, "/mnt/home/nghosh/lora/results/common")      # shared results helper dir, not a package
from states import Checkpoint, pair_index, side  # noqa: E402
dev = "cuda" if torch.cuda.is_available() else "cpu"
F = "/mnt/ceph/users/nghosh/lora_ckpt/t_vs_gn/redo/"
res = []
for rule in ("phi", "cand"):
    for st in (250, 500):
        ck = Checkpoint(F + f"lin_{rule}_lr0.12/ckpt{st}")
        dirs = [F + f"lin_{rule}_lr0.12/bar{st}_s{i}" for i in (1, 2)]
        for stem in sorted(s[:-3] for s in os.listdir(dirs[0]) if s.startswith("L")):
            P = [torch.load(os.path.join(d, stem + ".pt"), weights_only=False, map_location=dev) for d in dirs]
            n = sum(sum(p["n_half"]) for p in P)
            T = sum(p["emp_h0"].double() * p["n_half"][0] + p["emp_h1"].double() * p["n_half"][1] for p in P) / n
            f = side(ck, pair_index(P[0]["name"]), P[0]["side"], rule, dev=dev)
            Uo, _ = torch.linalg.qr(f["U"])
            Di = f["Dinv"]
            C = Di[:, None] * T * Di[None, :]
            CU = torch.einsum("di,de,ei->i", Uo, C, Uo)
            bulk = torch.trace(C) - CU.sum()
            out = {"rule": rule, "step": st, "name": P[0]["name"], "side": P[0]["side"], "l": f["l"].item()}
            for tag, lam in (("own", f["lam"]), ("pinned", f["K"])):
                span = (CU / lam).sum()
                out[f"s_{tag}"] = (span / (span + bulk)).item()
            res.append(out)
json.dump(res, open(sys.argv[1], "w"), indent=1)
print("PENALTY_SHARE_OK", len(res))

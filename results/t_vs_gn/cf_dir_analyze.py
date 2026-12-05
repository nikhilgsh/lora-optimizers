"""Read cf_dir.py's output: uᵀHu for subsets of (module, factor) entries vs the measured loss gap.
q(u; S) = mean_b (Σ_{(m,f) in S} s_b(u)_{m,f})² / κ_b   (= uᵀ H_SS u, the GN quadratic restricted to S).
Reported for the oscillation directions δ_k: ½ mean_k q(δ_k; S) for S = all, attention, MLP, A only, B only, the A-B
cross part (all - A - B), and the 10 sides of the tables; and for the applied steps Δ_t the same quadratic.
Measured: gap = mean_b L(w_k) - L(w̄), gap_attn = mean_b L(w̄ + δ_k on attention) - L(w̄), gap_mlp likewise.
usage: python cf_dir_analyze.py <cf_dir out .pt> <out json>"""
import json
import sys

import torch

d = torch.load(sys.argv[1], weights_only=False)
S, kap, LV, mods, dirs = d["S"], d["kappa"], d["LV"], d["mods"], d["dirs"]
nb = S.shape[0]
attn = torch.tensor([".self_attn." in m for m in mods])
SIDES = [(L, m, s) for L in (3, 11) for m, s in (("q_proj", "A"), ("q_proj", "B"), ("v_proj", "B"),
                                                 ("down_proj", "A"), ("up_proj", "B"))]


def q(mask_m, mask_f):            # (U,) quadratic per direction, with a bootstrap-free SE over batches
    x = (S * mask_m[None, None, :, None] * mask_f[None, None, None, :]).sum((2, 3))     # nb x U
    v = x.square() / kap[:, None]
    return v.mean(0), v.std(0) / nb ** 0.5


allm = torch.ones(len(mods), dtype=torch.bool)
fA, fB, fAB = torch.tensor([1., 0.]), torch.tensor([0., 1.]), torch.tensor([1., 1.])
osc = torch.tensor([t == "osc" for t, _ in dirs]); stp = ~osc
out = {"n_batches": nb, "dirs": dirs}
gap = (LV["iter"] - LV["bar"]); ga = (LV["attn"] - LV["bar"]); gm = (LV["mlp"] - LV["bar"])
out["measured"] = {k: {"mean": v.mean().item(), "se": (v.std() / nb ** 0.5).item()}
                   for k, v in (("gap_all", gap), ("gap_attn_only", ga), ("gap_mlp_only", gm))}
res = {}
for name, mm, ff in (("all", allm, fAB), ("attn", attn, fAB), ("mlp", ~attn, fAB), ("A_only", allm, fA),
                     ("B_only", allm, fB)):
    m_, se = q(mm.double(), ff.double())
    res[name] = {"half_q_osc": (0.5 * m_[osc]).mean().item(), "half_q_osc_se": (0.5 * se[osc]).mean().item(),
                 "q_step": m_[stp].mean().item()}
res["AB_cross"] = {k: res["all"][k] - res["A_only"][k] - res["B_only"][k] for k in ("half_q_osc", "q_step")}
for L, m, s in SIDES:
    nm = f"model.layers.{L}.{'mlp' if m in ('down_proj', 'up_proj') else 'self_attn'}.{m}"
    mm = torch.tensor([x == nm for x in mods]).double()
    m_, _ = q(mm, fA.double() if s == "A" else fB.double())
    res[f"L{L}_{m}_{s}"] = {"half_q_osc": (0.5 * m_[osc]).mean().item(), "q_step": m_[stp].mean().item()}
out["quadratic"] = res
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out["measured"], indent=1))
for k, v in res.items():
    print(f"{k:20s} ½δᵀHδ {v['half_q_osc']:.3e}   ΔᵀHΔ(step) {v['q_step']:.3e}")

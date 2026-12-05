"""Read cf_pair.py: per rule, -ḡ·Δ, ΔᵀHΔ and its split, R = ΔᵀHΔ / (-ḡ·Δ); paired bootstrap over batches.
Split of ΔᵀHΔ (q(X) = mean_b X_b² / κ_b):
  blocks      Σ_(m,f) q(s_mf)                       (each factor's own d x d block: what one d-side rule sees)
  AB_within   Σ_m q(s_mA + s_mB) - blocks            (A-B cross term inside each module)
  cross_mod   q(Σ s) - Σ_m q(s_mA + s_mB)            (between modules), of which
  attn_mlp    q(Σ s) - q(Σ_attn s) - q(Σ_mlp s)      (between the attention and MLP groups)
usage: python cf_pair_analyze.py <cf_pair.pt> <out json>"""
import json
import sys

import torch

d = torch.load(sys.argv[1], weights_only=False)
St, Sf, kap, mods, rules = d["S_true"], d["S_fish"], d["kappa"], d["mods"], d["rules"]
nb = St.shape[0]
attn = torch.tensor([".self_attn." in m for m in mods]).double()


def stats(idx):
    out = {}
    for u, r in enumerate(rules):
        f = Sf[idx, u]                                    # b x M x 2
        k = kap[idx]
        q = lambda x: (x.square() / k).mean().item()
        tot = q(f.sum((1, 2)))
        blocks = sum(q(f[:, m, j]) for m in range(f.shape[1]) for j in (0, 1))
        modsum = sum(q(f[:, m].sum(1)) for m in range(f.shape[1]))
        am = tot - q((f.sum(2) * attn).sum(1)) - q((f.sum(2) * (1 - attn)).sum(1))
        c1 = -St[idx, u].sum((1, 2)).mean().item()
        out[r] = {"c1": c1, "dHd": tot, "R": tot / c1, "blocks": blocks, "AB_within": modsum - blocks,
                  "cross_mod": tot - modsum, "attn_mlp": am,
                  "dL_pred": -c1 + 0.5 * tot}
    return out


full = stats(torch.arange(nb))
g = torch.Generator().manual_seed(0)
boot = {r: [] for r in rules}; dR = []
for _ in range(400):
    idx = torch.randint(0, nb, (nb,), generator=g)
    s = stats(idx)
    for r in rules:
        boot[r].append(s[r]["R"])
    dR.append(s["phi"]["R"] - s["cand"]["R"])
q = lambda v: torch.quantile(torch.tensor(v), torch.tensor([0.05, 0.95])).tolist()
out = {"n_batches": nb, "full": full, "R_ci90": {r: q(boot[r]) for r in rules}, "R_phi_minus_cand_ci90": q(dR)}
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps(out, indent=1))

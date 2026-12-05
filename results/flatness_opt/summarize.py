"""Verdict table from flatness.json: per side, cand<Φ at ℓ×1 and ℓ×0.5<ℓ×1 (for Φ and cand), per metric; optima."""
import json, sys
R = json.load(open(sys.argv[1]))
R.sort(key=lambda o: (o["d"], o["name"], o["side"]))
for key in ("F", "FS", "FS2"):
    n_i = n_iiP = n_iiC = 0
    print(f"### {key}: side | Φ x1 | cand x1 | cand<Φ | Φ x.5<x1 | cand x.5<x1 | argmin ℓ (Φ, cand) | opt p s t | val | cand | Φ")
    for o in R:
        L = o["ladder"]
        g = lambda nm, f: L[f"{nm}_x{f}"][key]
        i = g("cand", 1.0) < g("phi", 1.0); iiP = g("phi", 0.5) < g("phi", 1.0); iiC = g("cand", 0.5) < g("cand", 1.0)
        n_i += i; n_iiP += iiP; n_iiC += iiC
        am = lambda nm: min([0.25, 0.5, 1.0, 2.0, 4.0], key=lambda f: g(nm, f))
        op = o["F_opt"] if key == "F" else o[key + "_opt"]
        val = op["F"] if key == "F" else op["val"]
        sname = o["name"].replace("base_model.model.model.", "").replace("[default]", "") + "_" + o["side"]
        print(f"{sname:28s} d={o['d']:5d} {g('phi',1.0):.4f} {g('cand',1.0):.4f} {'Y' if i else 'n'} {'Y' if iiP else 'n'} {'Y' if iiC else 'n'} "
              f"({am('phi')},{am('cand')}) p={op['p']:+.2f} s={op['s']:+.2f} t={op['t']:+.2f} {val:.4f} {g('cand',1.0):.4f} {g('phi',1.0):.4f}")
    print(f"TOTAL {key}: cand<Φ {n_i}/{len(R)}; lower ℓ (x.5<x1) Φ {n_iiP}/{len(R)}, cand {n_iiC}/{len(R)}\n")

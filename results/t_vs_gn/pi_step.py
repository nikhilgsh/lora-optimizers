"""Progress per unit applied step, π, for Y_Φ (shadow), Y_cand and I built at t0 = 250 on long_cand (saved share sums).
π(a, b) = tr(A Ḡ_a Y Ḡ_bᵀ) / ‖f‖_F, A = (τ C_r)^-1/2, τ = ν tr(Y C_d), ‖f‖_F² = r tr(Y² C_d) / tr(Y C_d)   (the noise-dominated polar step's Frobenius
norm, Prop. 2 with A ≈ (τ C_r)^-1/2; Cd = bias-corrected Cd_raw at t0. Its constant factors cancel in π_cand/π_Φ.)
Pairs: cross-checkpoint (independent batches; fast modes' restoring force decorrelated) and within-checkpoint split
halves (contaminated by the restoring force).
Splits of the numerator: Φ's tracked span vs complement (oblique split Y = Y_U + Y_⊥ of each rule's own family is not
used here; the split is by the projector Π_Φ onto Φ's tracked span in raw coordinates, Π_Φ = orthogonal projector on
span(oiD^1/2 U_Φ), applied to the gradients: tr(Ḡ_a Π Y Π Ḡ_bᵀ) and with I - Π);
fast half: the projector on the top half of Cd's eigenvectors (high curvature under (A6)), likewise.
usage: python pi_step.py <ckpt250 copy> <fut dir> <out json>"""
import json
import os
import re
import statistics as S
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: helpers
from fut import rule_state  # noqa: E402
from jfun import NU, ORDER, dev, moments  # noqa: E402
from jfun_bar import load  # noqa: E402

from lora_playground.checkpoint import read_checkpoint  # noqa: E402

TS = (250, 500, 750, 1000)
PAIRS = [(250, 500), (250, 1000), (500, 750), (750, 1000)]


def main():
    ck0, fd, outp = sys.argv[1:4]
    ps_all = read_checkpoint(ck0)["payload"]["pair_state"]
    dirs = {t: [os.path.join(fd, f"step{t}_s1"), os.path.join(fd, f"step{t}_s2")] for t in TS}
    stems = sorted(s[:-3] for s in os.listdir(dirs[250][0]) if s.startswith("L"))
    res = []
    for stem in stems:
        P = {t: load(dirs[t], stem) for t in TS}
        name, side, r = P[250][1]
        P = {t: v[0] for t, v in P.items()}
        n0 = sum(p["n"] for p in P[250]); G0 = moments(P[250], 0)[0]
        Cd = (sum(p["sGtG"] for p in P[250]) / n0 - G0.T @ G0) * n0 / (n0 - 1)
        d = Cd.shape[0]
        Cr = (sum(p["sGG"] for p in P[250]) / n0 - G0 @ G0.T) * n0 / (n0 - 1)
        ec, Vc = torch.linalg.eigh(0.5 * (Cr + Cr.T))
        Crih = (Vc * ec.clamp_min(ec.max() * 1e-12).rsqrt()) @ Vc.T            # C_r^-1/2
        Gm = {t: moments(P[t], 0)[0] for t in TS}
        Gh = {t: (moments(P[t][:1], 0)[0], moments(P[t][1:], 0)[0]) for t in TS}
        L = int(re.search(r"layers\.(\d+)", name).group(1)); st = ps_all[7 * L + ORDER.index(name.split(".")[-1])]
        # Φ's tracked span in raw coordinates and the fast half of Cd
        pre = "lrsh" if f"lrshoiU_{side}" in st else "lr"
        Uq = torch.linalg.qr(st[f"{pre}oiD_{side}"].to(dev, torch.float64).sqrt()[:, None]
                             * torch.linalg.qr(st[f"{pre}oiU_{side}"].to(dev, torch.float64))[0])[0]
        Pspan = Uq @ Uq.T
        I = torch.eye(d, dtype=torch.float64, device=dev)
        e, V = torch.linalg.eigh(0.5 * (Cd + Cd.T))
        Vf = V[:, d // 2:]
        Pfast = Vf @ Vf.T
        row = {"name": name, "side": side, "d": d, "rules": {}}
        for rule in ("phi", "cand", "I"):
            if rule == "I":
                Y = I.clone()
            else:
                YU, Yp, _ = rule_state(st, side, rule, d); Y = YU + Yp; del YU, Yp
            # A ≈ (τ C_r)^-1/2 in the numerator too (Prop. 2): π = tr(A Ḡ_a Y Ḡ_bᵀ) / ‖f‖_F, invariant to Y -> aY
            # (the brief's tr(Ḡ Y Ḡᵀ)/‖f‖ scales as a^1/2, and Y_Φ (raw oiD) and Y_cand (unit-max D) differ in scale)
            Cdg = Cd / Cr.trace()
            tau = NU * (Y * Cdg).sum()
            fn = (r * ((Y @ Y) * Cdg).sum() / (Y * Cdg).sum()).sqrt().item()       # ‖f‖² = ν tr(A² C_r) tr(Y² C_d)
            Aop = Crih / tau.sqrt()
            out = {}
            for proj_name, Pj in (("all", None), ("span", Pspan), ("comp", I - Pspan), ("fast", Pfast)):
                M = Y if Pj is None else Pj @ Y @ Pj
                o = {f"cross_{a}x{b}": (Aop @ Gm[a] @ M @ Gm[b].T).trace().item() / fn for a, b in PAIRS}
                o.update({f"within_{t}": (Aop @ Gh[t][0] @ M @ Gh[t][1].T).trace().item() / fn for t in TS})
                out[proj_name] = o
            row["rules"][rule] = out
            del Y
        res.append(row)
        print(f"== {stem} " + " ".join(f"{k}: {row['rules']['cand']['all'][k] / row['rules']['phi']['all'][k]:.3f}"
                                       for k in row["rules"]["phi"]["all"]), flush=True)
        json.dump(res, open(outp, "w"), indent=1)
        torch.cuda.empty_cache()
    groups = {"q_proj A (16)": lambda r: r["name"].endswith("q_proj") and r["side"] == "A",
              "q_proj B (16)": lambda r: r["name"].endswith("q_proj") and r["side"] == "B",
              "v_proj B (2)": lambda r: r["name"].endswith("v_proj"),
              "down_proj A (2)": lambda r: r["name"].endswith("down_proj"),
              "up_proj B (2)": lambda r: r["name"].endswith("up_proj")}
    keys = [f"cross_{a}x{b}" for a, b in PAIRS] + [f"within_{t}" for t in (250, 1000)]
    for proj in ("all", "span", "comp", "fast"):
        print(f"\n[{proj}] median π_cand/π_Φ (sides cand>Φ); last column median π_I/π_Φ on cross 250x1000")
        print("| group | " + " | ".join(keys) + " | I/Φ 250x1000 |")
        print("|---" * (len(keys) + 2) + "|")
        for g, f in groups.items():
            sel = [r for r in res if f(r)]
            cells = []
            for k in keys:
                rat = [r["rules"]["cand"][proj][k] / r["rules"]["phi"][proj][k] for r in sel]
                cells.append(f"{S.median(rat):.3f} ({sum(x > 1 for x in rat)})")
            ri = S.median(r["rules"]["I"][proj]["cross_250x1000"] / r["rules"]["phi"][proj]["cross_250x1000"] for r in sel)
            print(f"| {g} | " + " | ".join(cells) + f" | {ri:.3f} |")


if __name__ == "__main__":
    main()

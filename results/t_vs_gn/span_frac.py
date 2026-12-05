"""Where the clean drift lives: fraction of the cross-checkpoint drift energy tr(Ḡ(250) X Ḡ(1000)ᵀ) in a tracked span.
Spans (raw coordinates): Φ's = span(oiD_Φ^1/2 U_Φ) (shadow state), cand's = span(Dc^1/2 U_cand) (main state); Π the
orthogonal projector. Frobenius: X = Π (vs I - Π). In a rule's metric Y = Y_U + Y_⊥ (its own family split, as fut.py):
the span share is tr(Ḡa Y_U Ḡbᵀ)/tr(Ḡa Y Ḡbᵀ). Reference: the random share k/d. Ḡ = 100-batch means at long_cand 250 / 1000.
usage: python span_frac.py <ckpt250 copy> <fut dir> <out json>"""
import json
import os
import re
import statistics as S
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: helpers
from fut import rule_state  # noqa: E402
from jfun import DELTA, ORDER, dev, moments  # noqa: E402
from jfun_bar import load  # noqa: E402

from lora_playground.checkpoint import read_checkpoint  # noqa: E402

ck0, fd, outp = sys.argv[1:4]
ps_all = read_checkpoint(ck0)["payload"]["pair_state"]
dirs = {t: [os.path.join(fd, f"step{t}_s1"), os.path.join(fd, f"step{t}_s2")] for t in (250, 1000)}
stems = sorted(s[:-3] for s in os.listdir(dirs[250][0]) if s.startswith("L"))
res = []
for stem in stems:
    (Pa, (name, side, r)), (Pb, _) = load(dirs[250], stem), load(dirs[1000], stem)
    Ga, Gb = moments(Pa, 0)[0], moments(Pb, 0)[0]
    d = Ga.shape[1]
    L = int(re.search(r"layers\.(\d+)", name).group(1)); st = ps_all[7 * L + ORDER.index(name.split(".")[-1])]
    q = st["Q" if side == "A" else "P"].to(dev, torch.float64); Dc = (q + DELTA * q.max()) / q.max()
    spans = {"phi": st[f"lrshoiD_{side}"].to(dev, torch.float64).sqrt()[:, None] * torch.linalg.qr(st[f"lrshoiU_{side}"].to(dev, torch.float64))[0],
             "cand": Dc.sqrt()[:, None] * torch.linalg.qr(st[f"lroiU_{side}"].to(dev, torch.float64))[0]}
    tot = (Ga * Gb).sum().item()
    row = {"name": name, "side": side, "d": d, "k": spans["phi"].shape[1], "frob_total": tot}
    for sp, Bm in spans.items():
        Q = torch.linalg.qr(Bm)[0]
        row[f"frob_share_in_{sp}_span"] = ((Ga @ Q) * (Gb @ Q)).sum().item() / tot
    for rule in ("phi", "cand"):
        YU, Yp, _ = rule_state(st, side, rule, d)
        row[f"metric_{rule}_own_span_share"] = (Ga @ YU @ Gb.T).trace().item() / (Ga @ (YU + Yp) @ Gb.T).trace().item()
        del YU, Yp
    res.append(row)
json.dump(res, open(outp, "w"), indent=1)
groups = {"q_proj A (16)": lambda r: r["name"].endswith("q_proj") and r["side"] == "A",
          "q_proj B (16)": lambda r: r["name"].endswith("q_proj") and r["side"] == "B",
          "v_proj B (2)": lambda r: r["name"].endswith("v_proj"), "down_proj A (2)": lambda r: r["name"].endswith("down_proj"),
          "up_proj B (2)": lambda r: r["name"].endswith("up_proj")}
print("| group | k/d | Frobenius share in Φ span | Frobenius share in cand span | Y_Φ metric: own-span share | Y_cand metric: own-span share |")
print("|---|---|---|---|---|---|")
for g, f in groups.items():
    sel = [r for r in res if f(r)]
    m = lambda k: S.median(r[k] for r in sel)
    print(f"| {g} | {S.median(r['k'] / r['d'] for r in sel):.3f} | {m('frob_share_in_phi_span'):.3f} | {m('frob_share_in_cand_span'):.3f} | "
          f"{m('metric_phi_own_span_share'):.3f} | {m('metric_cand_own_span_share'):.3f} |")

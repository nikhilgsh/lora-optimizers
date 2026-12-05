"""J at the averaged iterate w̄ (jfun.py's estimator on the w̄ shares), and how much of the w400 signal was restoring force.
Per side and metric Y (from the step-400 state, as jfun.py):
  J(w̄) with split err, ρ summary, d_eff/r (exactly jfun.J_of on the J_bar_share dirs);
  ΔḠ = Ḡ(w400) - Ḡ(w̄) (same 200 batches, paired); r400 = tr(ΔḠ Y ΔḠᵀ) / tr S²_split(w400), rbar = ... / tr S²_split(w̄);
  span(U) share (whitened by D = oiD: rows of Ḡ D^-1/2 projected on the tracker's U) of Ḡ(w400), Ḡ(w̄), ΔḠ.
usage: python jfun_bar.py <w400 share dirs (4, comma)> <w̄ share dirs (4, comma)> <ckpt> <out json>"""
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: jfun.py's estimator
from jfun import ORDER, J_of, dev, metric, moments  # noqa: E402

from lora_playground.checkpoint import read_checkpoint  # noqa: E402


def load(dirs, stem):
    parts = []
    for dd in dirs:
        o = torch.load(os.path.join(dd, stem + ".pt"), weights_only=False, map_location=dev)
        r = o["zsum_emp"].shape[0]; nh = o["n_half"]
        parts.append({"n": sum(nh), "sG": o["zsum_emp"].double() * r ** 0.5, "sGG": o["rrsum_emp"].double() * r,
                      "sGtG": (o["emp_h0"].double() * nh[0] + o["emp_h1"].double() * nh[1]) * r})
        meta = (o["name"], o["side"], r)
    return parts, meta


def split_S2_trace(parts, Y):
    G1 = moments(parts[:2], 0)[0]; G2 = moments(parts[2:], 0)[0]
    return (G1 @ Y @ G2.T).trace().item()


def span_share(G, U, Di):
    X = G * Di[None, :]
    return ((X @ U).square().sum() / X.square().sum()).item()


def main():
    d4, db, ckpt, out = sys.argv[1].split(","), sys.argv[2].split(","), sys.argv[3], sys.argv[4]
    ps_all = read_checkpoint(ckpt)["payload"]["pair_state"]
    stems = sorted(s[:-3] for s in os.listdir(db[0]) if s.startswith("L"))
    stems.sort(key=lambda t: ("down_proj" in t or "up_proj" in t, t))
    res = []
    for stem in stems:
        P4, (name, side, r) = load(d4, stem)
        Pb, _ = load(db, stem)
        d = P4[0]["sG"].shape[1]
        L = int(re.search(r"layers\.(\d+)", name).group(1)); st = ps_all[7 * L + ORDER.index(name.split(".")[-1])]
        G4, Gb = moments(P4, r)[0], moments(Pb, r)[0]
        dG = G4 - Gb
        U = torch.linalg.qr(st[f"lroiU_{side}"].to(dev, torch.float64))[0]
        Di = st[f"lroiD_{side}"].to(dev, torch.float64).rsqrt()
        row = {"name": name, "side": side, "d": d,
               "span_U_share": {"G400": span_share(G4, U, Di), "Gbar": span_share(Gb, U, Di), "dG": span_share(dG, U, Di)},
               "metrics": {}}
        for kind in ("phi", "cand", "I", "qinv"):
            Y = metric(st, side, kind, d)
            full = J_of(Pb[:2], Pb[2:], Y, r)
            h1 = J_of(Pb[:1], Pb[1:2], Y, r); h2 = J_of(Pb[2:3], Pb[3:], Y, r)
            full["J_h1"], full["J_h2"], full["J_split_err"] = h1["J"], h2["J"], abs(h1["J"] - h2["J"])
            dY = (dG @ Y @ dG.T).trace().item()
            full["restoring_over_S2_400"] = dY / split_S2_trace(P4, Y)
            full["restoring_over_S2_bar"] = dY / split_S2_trace(Pb, Y)
            row["metrics"][kind] = full
            del Y
        res.append(row)
        M = row["metrics"]
        print(f"== {stem} J(w̄) phi {M['phi']['J']:.5f} cand {M['cand']['J']:.5f} I {M['I']['J']:.5f} qinv {M['qinv']['J']:.5f} "
              f"| err {M['phi']['J_split_err']:.5f}/{M['cand']['J_split_err']:.5f} | restoring/S2(400) phi "
              f"{M['phi']['restoring_over_S2_400']:.3f} cand {M['cand']['restoring_over_S2_400']:.3f} I {M['I']['restoring_over_S2_400']:.3f} "
              f"| spanU G400 {row['span_U_share']['G400']:.3f} Gbar {row['span_U_share']['Gbar']:.3f} dG {row['span_U_share']['dG']:.3f}",
              flush=True)
        json.dump(res, open(out, "w"), indent=1)
        torch.cuda.empty_cache()
    print("JFUN_BAR_OK", len(res))


if __name__ == "__main__":
    main()

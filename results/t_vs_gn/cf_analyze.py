"""Analysis of cf.py: how much of T (at the iterates) is oscillation, T_raw - T_bar?

Per side, float64, T_kind = average over shares and halves; centred T_kind,c = (T_kind - Z̄ᵀZ̄) n/(n-1).
  osc share         = tr(T_raw - T_bar) / tr T_raw, overall and on T_raw's top-k eigenvectors U_k (k = 16, 256):
                      tr(U_kᵀ(T_raw - T_bar)U_k) / tr(U_kᵀ T_raw U_k); also for the centred pair; each also per
                      half (h0 = even batches of every share, h1 = odd) as a noise read.
  cosines           = principal cosines (mean c², min c) of the top-16 / top-256 eigenspaces, T_raw vs T_bar, with the
                      split-half floor T_raw h0 vs h1.
  flatness F        = Var(a)/E[a²] of eig(Y^1/2 T Y^1/2) for Y_Φ / Y_cand (tracker state of the step-400 checkpoint,
                      D = oiD / oim as analyze.py), under T_raw, T_bar, T_fish(w̄), T_bar centred.
usage: python cf_analyze.py --tdir <dir1,dir2,...> --ckpt <ckpt dir> --out <json> [--only stems]
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # this results dir: analyze.py's helpers
from analyze import ORDER, eigh_desc, flat, tracker_Y  # noqa: E402

from lora_playground.checkpoint import read_checkpoint  # noqa: E402

KINDS = ("raw", "bar", "fbar")


def osc(Tr, Tb, U):
    out = {"all": ((Tr - Tb).trace() / Tr.trace()).item()}
    for k in (16, 256):
        Uk = U[:, :k]
        out[f"top{k}"] = (torch.einsum("di,de,ei->", Uk, Tr - Tb, Uk) / torch.einsum("di,de,ei->", Uk, Tr, Uk)).item()
    return out


def cosines(Ua, Ub):
    o = {}
    for k in (16, 256):
        c = torch.linalg.svdvals(Ua[:, :k].T @ Ub[:, :k])
        o[f"cos2_mean_k{k}"] = c.square().mean().item(); o[f"cos_min_k{k}"] = c.min().item()
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tdir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    dev = torch.device("cuda"); t0 = time.time()
    ps_all = read_checkpoint(a.ckpt)["payload"]["pair_state"]
    tdirs = a.tdir.split(",")
    stems = sorted(os.path.basename(p)[:-3] for p in glob.glob(os.path.join(tdirs[0], "L*.pt")))
    stems.sort(key=lambda t: ("down_proj" in t or "up_proj" in t, t))
    if a.only:
        stems = [t for t in stems if t in a.only.split(",")]
    res = []
    for stem in stems:
        parts = [torch.load(os.path.join(td, stem + ".pt"), weights_only=False, map_location=dev) for td in tdirs]
        n, s = parts[0]["name"], parts[0]["side"]
        H, nh = {}, [sum(q["n_half"][h_] for q in parts) for h_ in (0, 1)]
        for kind in KINDS:
            for h_ in (0, 1):
                H[f"{kind}_h{h_}"] = sum(q[f"{kind}_h{h_}"].to(dev, torch.float64) * q["n_half"][h_] for q in parts) / nh[h_]
        nb = sum(nh)
        zs = {k: sum(q[f"zsum_{k}"].to(dev, torch.float64) for q in parts) / nb for k in KINDS}
        del parts
        T = {k: (H[f"{k}_h0"] * nh[0] + H[f"{k}_h1"] * nh[1]) / nb for k in KINDS}
        Tc = {k: (T[k] - zs[k].T @ zs[k]) * (nb / (nb - 1)) for k in ("raw", "bar")}
        d = T["raw"].shape[0]
        er, Ur = eigh_desc(T["raw"]); eb, Ub = eigh_desc(T["bar"])
        _, Urc = eigh_desc(Tc["raw"])
        _, Ur0 = eigh_desc(H["raw_h0"]); _, Ur1 = eigh_desc(H["raw_h1"])
        row = {"name": n, "side": s, "d": d, "n_batches": nb,
               "tr_raw_over_bar": (T["raw"].trace() / T["bar"].trace()).item(),
               "tr_bar_over_fish_bar": (T["bar"].trace() / T["fbar"].trace()).item(),
               "mean_share_raw": ((zs["raw"].T @ zs["raw"]).trace() / T["raw"].trace()).item(),
               "mean_share_bar": ((zs["bar"].T @ zs["bar"]).trace() / T["bar"].trace()).item(),
               "osc": osc(T["raw"], T["bar"], Ur), "osc_centred": osc(Tc["raw"], Tc["bar"], Urc),
               "osc_h0": osc(H["raw_h0"], H["bar_h0"], Ur), "osc_h1": osc(H["raw_h1"], H["bar_h1"], Ur),
               "cos_raw_bar": cosines(Ur, Ub), "cos_floor_raw_h0_h1": cosines(Ur0, Ur1)}
        L = int(re.search(r"layers\.(\d+)", n).group(1)); st = ps_all[7 * L + ORDER.index(n.split(".")[-1])]
        ps = {k: st[f"lroi{k}_{s}"].to(dev, torch.float64) for k in ("U", "K", "l")}
        assert ps["U"].shape[0] == d
        row["flat"] = {}
        for rule, key in (("phi", "D"), ("cand", "m")):
            S = tracker_Y(ps, st[f"lroi{key}_{s}"].to(dev, torch.float64))
            row["flat"][rule] = {"raw": flat(S, T["raw"]), "bar": flat(S, T["bar"]), "fish_bar": flat(S, T["fbar"]),
                                 "bar_centred": flat(S, Tc["bar"]), "raw_centred": flat(S, Tc["raw"])}
        res.append(row)
        print(f"== {stem} osc all {row['osc']['all']:.3f} top16 {row['osc']['top16']:.3f} top256 {row['osc']['top256']:.3f} "
              f"| centred {row['osc_centred']['all']:.3f} {row['osc_centred']['top16']:.3f} | cos2 k16 "
              f"{row['cos_raw_bar']['cos2_mean_k16']:.3f} (floor {row['cos_floor_raw_h0_h1']['cos2_mean_k16']:.3f}) | F phi/cand "
              + " ".join(f"{t}:{row['flat']['phi'][t]['F']:.4f}/{row['flat']['cand'][t]['F']:.4f}" for t in ("raw", "bar", "fish_bar"))
              + f" {time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        del H, T, Tc, Ur, Ub, Urc, Ur0, Ur1
        torch.cuda.empty_cache()
    print("CF_ANALYZE_OK", len(res), f"wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

"""Merge split U1 captures (distinct loader seeds, or disjoint batch ranges of one seed) into one: per half, S and m are sums over batches, n adds.
usage: python merge_parts.py <out_dir> <part_dir> [<part_dir> ...]
"""
import glob
import os
import shutil
import sys

import torch

out, parts = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
names = sorted(os.path.basename(f) for f in glob.glob(os.path.join(parts[0], "model.*.pt")))
for p in parts[1:]:
    assert sorted(os.path.basename(f) for f in glob.glob(os.path.join(p, "model.*.pt"))) == names, p
offs = []
for nm in names:
    zs = [torch.load(os.path.join(p, nm), map_location="cpu", weights_only=False) for p in parts]
    rngs = sorted((z.get("seed", 3), z["offset"], z["offset"] + 2 * z["n"]) for z in zs)
    assert all(a[0] != b[0] or a[2] <= b[1] for a, b in zip(rngs, rngs[1:])), f"overlapping batch ranges {rngs}"
    m = {k: sum(z[k].double() for z in zs).float() for k in ("S0", "S1", "m0", "m1")}
    torch.save({**m, "n": sum(z["n"] for z in zs), "offset": None, "ranges": rngs, "pair": zs[0]["pair"],
                "side": zs[0]["side"], "name": zs[0]["name"]}, os.path.join(out, nm))
shutil.copy(os.path.join(parts[0], "polon_state.pt"), os.path.join(out, "polon_state.pt"))
print("MERGED", len(names), "sides, n per half", sum(z["n"] for z in zs))

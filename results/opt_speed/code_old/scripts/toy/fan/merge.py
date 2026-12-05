"""Merge per-rank fan-out JSONs results/toy/fan/<name>_r{16,256}.json into <name>.json (same layout as `toy.py nonlinear_h2` output)."""
import json, sys
for name in sys.argv[1:]:
    p = [json.load(open(f"results/toy/fan/{name}_r{r}.json")) for r in (16, 256)]
    out = {"args": {**p[0]["args"], "ranks": "16,256"}, "lrs": p[0]["lrs"], "res": {**p[0]["res"], **p[1]["res"]}}
    json.dump(out, open(f"results/toy/fan/{name}.json", "w"))

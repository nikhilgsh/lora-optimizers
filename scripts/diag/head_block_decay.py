"""Does the head-block base's d-side KL advantage persist late in a B16 decay? (head_block_base gave no final loss gain.)

Scores one checkpoint of a head_block_base=off recipe run with head_block_score.score_one: truth T̃ from
head_block_score.py gpu passes (merged over disjoint data blocks with dside_kl_fit.merge; T is the run's own
batch target, ustat_T with its accum), oracles diagT / head / orc256 / head_r256 from T̃, and the realized Nyström
metric nys (the metric the checkpoint's next step applies). No realized head-block metric: the run has none.

Read-out per head side: closed(M) = 1 - KL(T̃‖M)/KL(T̃‖diag T̃); gap = closed(head_r256) - closed(orc256), the
oracle gain of swapping the diagonal base for head blocks at rank 256. Compared with the same rows of a reference json
(head_block_score score output, truth "off"), e.g. the B128 step-600 one the head-block run was approved on.

    python scripts/diag/head_block_decay.py --acc p1.pt,p2.pt --ref results/head_block_base/step600.json --out <json>
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge  # noqa: E402
from head_block_score import SIDES, score_one, truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", required=True)
    ap.add_argument("--ref", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pays = [torch.load(p, map_location="cpu", weights_only=False) for p in a.acc.split(",")]
    assert all(p["meta"]["head_block_base"] == "off" for p in pays)
    realized = pays[0]["realized"]
    pay = merge(pays) if len(pays) > 1 else pays[0]
    names = {int(i): tuple(v) for i, v in pay["meta"]["names"].items()}
    ref = {}
    if a.ref:
        for r in json.load(open(a.ref))["rows"]:
            if r["truth"] == "off":
                ref[(r["layer"], r["module"], r["side"])] = {n: v["closed"] for n, v in r["scores"].items()}
    rows = []
    print(f"step {pay['meta']['step']}  M {pay['meta']['M']}  accum {pay['meta']['accum']}")
    print(f"{'L':>3} {'side':>8} | closed: {'head':>6} {'orc256':>7} {'head_r256':>9} {'nys':>6} | gap | ref gap")
    for i, (L, mod) in sorted(names.items()):
        for m_, s in SIDES:
            if mod != m_:
                continue
            T, Gbar = truth(pay, i, s, dev)
            sc = score_one(T, Gbar, s, pay["meta"]["delta"], {"nys": realized[f"{i}|{s}"].to(dev).double()})
            c = {n: v["closed"] for n, v in sc.items()}
            gap = c["head_r256"] - c["orc256"]
            rc = ref.get((L, mod, s))
            rgap = rc["head_r256"] - rc["orc256"] if rc else float("nan")
            rows.append(dict(layer=L, module=mod, side=s, step=pay["meta"]["step"], M=pay["meta"]["M"],
                             scores=sc, gap=gap, ref_gap=rgap, ref_closed=rc))
            print(f"{L:3d} {mod[0]}_{s:>6} | {c['head']:14.3f} {c['orc256']:7.3f} {c['head_r256']:9.3f} "
                  f"{c['nys']:6.3f} | {gap:+.3f} | {rgap:+.3f}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    meta = {k: v for k, v in pay["meta"].items() if k not in ("names", "gnorms")}
    json.dump({"meta": meta, "acc": a.acc, "ref": a.ref, "rows": rows}, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()

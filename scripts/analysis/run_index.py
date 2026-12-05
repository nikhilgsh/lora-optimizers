"""Index every training run log under results/ and logs/ into one table.

One row per log that carries a config line ('{"_cli_args": ...}'): path, optimizer, rank, learning rate,
lr schedule, imposed step-size schedule (--cw_step_schedule, None when S is measured rather than set),
max steps, grad accumulation, model, final eval step and loss. Use it to find runs by what they did,
e.g. every run that sets S directly:

    python scripts/analysis/run_index.py                       # -> results/run_index.jsonl
    python scripts/analysis/run_index.py --query S_set         # print runs with an imposed S schedule
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
OUT = os.path.join(ROOT, "results/run_index.jsonl")
KEYS = ("optimizer", "lora_r", "lr", "lr_scheduler_type", "max_steps", "grad_accum", "batch_size",
        "model_name", "seed", "cw_step_schedule")


def scan(path):
    cfg, last = None, None
    try:
        with open(path, errors="replace") as fh:
            for line in fh:
                if cfg is None and line.startswith('{"_cli_args"'):
                    try:
                        cfg = json.loads(line)["_cli_args"]
                    except json.JSONDecodeError:
                        pass
                elif '"event": "eval"' in line:
                    try:
                        e = json.loads(line)
                        last = (e["step"], e["eval_loss"])
                    except (json.JSONDecodeError, KeyError):
                        pass
    except OSError:
        return None
    if cfg is None:
        return None
    row = {"path": os.path.relpath(path, ROOT)}
    row.update({k: cfg.get(k) for k in KEYS})
    row["S_set"] = bool(cfg.get("cw_step_schedule"))
    row["final_step"], row["final_eval_loss"] = last if last else (None, None)
    return row


def walk():
    for top in ("results", "logs"):
        base = os.path.join(ROOT, top)
        for dp, dn, fn in os.walk(base):
            if dp[len(base):].count(os.sep) >= 7:
                dn[:] = []
            for f in fn:
                if f.endswith((".out", ".log")):
                    yield os.path.join(dp, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", choices=["S_set"], default=None)
    a = ap.parse_args()
    if a.query:
        for line in open(OUT):
            r = json.loads(line)
            if r["S_set"]:
                print(r["path"], r["optimizer"], "r%s" % r["lora_r"], "steps", r["max_steps"], r["cw_step_schedule"],
                      r["final_eval_loss"])
        return
    paths = list(walk())
    with ProcessPoolExecutor(max_workers=16) as ex:
        rows = [r for r in ex.map(scan, paths, chunksize=32) if r]
    with open(OUT, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print("scanned", len(paths), "logs;", len(rows), "runs with a config;",
          sum(r["S_set"] for r in rows), "with an imposed S schedule ->", OUT)
    assert rows, "no runs indexed"


if __name__ == "__main__":
    main()

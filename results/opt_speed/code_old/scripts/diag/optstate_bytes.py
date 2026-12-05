"""Per-tensor byte audit of an optimizer's persistent state, built from a recorded train_lora.py command.

Builds the model and optimizer exactly as the command does, takes --steps real steps (plus a forced low-rank refresh
when the optimizer has one), then walks every tensor reachable from the optimizer object (pair_state, _lr_store,
buffers, caches), deduplicated by storage and excluding the model's own parameters. Groups bytes by key name and
reports torch.cuda.memory_allocated deltas as a cross-check.

  python scripts/diag/optstate_bytes.py --cmd_from <log_k.out> --out results/timing/optstate_bytes/<name>.json [--extra "..."]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shlex

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

from lora_playground.data import PackingCollator


def recorded_command(log):
    for line in open(log):
        if line.startswith("{") and '"config"' in line:
            e = json.loads(line)
            if e.get("event") == "config":
                return e["command"]
    raise SystemExit(f"no config event in {log}")


def walk(obj, path, seen_obj, out):
    if id(obj) in seen_obj:
        return
    seen_obj.add(id(obj))
    if isinstance(obj, torch.Tensor):
        out.append((path, obj))
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            walk(v, f"{path}[{k!r}]" if not isinstance(k, torch.Tensor) else f"{path}[tensor]", seen_obj, out)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            walk(v, f"{path}[{i}]", seen_obj, out)
    elif hasattr(obj, "__dict__") and not isinstance(obj, (torch.nn.Module, type)) and obj.__class__.__module__.startswith(("lora_playground", "torch.optim")):
        for k, v in vars(obj).items():
            walk(v, f"{path}.{k}", seen_obj, out)


def leaf_key(path):
    """Last string key or attribute, e.g. opt._lr_store['q_proj.A']['Ny'] -> _lr_store.Ny."""
    import re
    keys = re.findall(r"\['([^']+)'\]|\.(\w+)", path)
    names = [a or b for a, b in keys]
    top = names[0] if names else path
    return f"{top}.{names[-1]}" if len(names) > 1 else top


def main(argv=None):
    from lora_playground.train import build_model, build_optimizer_from_args, resolve_effective_optimizer, make_parser
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd_from", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", default="")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--no_refresh", action="store_true", help="skip the forced low-rank refresh after the steps")
    a = ap.parse_args(argv)
    cmd = recorded_command(a.cmd_from)
    ra = make_parser().parse_args(shlex.split(cmd)[1:] + shlex.split(a.extra))
    ra.compile = False
    ra.checkpoint_dir = ra.resume_from = None
    dev = torch.device("cuda")
    peft, _, svd_rank = build_model(ra, device=dev, dtype=torch.bfloat16, world_size=1, local_rank=0)
    bare = peft.bare_model
    param_ptrs = {p.untyped_storage().data_ptr() for p in bare.parameters()}
    torch.cuda.synchronize()
    m0 = torch.cuda.memory_allocated()
    eff, _ = resolve_effective_optimizer(ra)
    opt, _ = build_optimizer_from_args(ra, bare, eff, peft.dense_targets, svd_rank)
    torch.cuda.synchronize()
    m_built = torch.cuda.memory_allocated()
    ds = load_from_disk(os.path.join(ra.data_dir, "train"))
    rows = ds.select(range(300_000, 300_000 + ra.batch_size * ra.grad_accum_steps * a.steps))
    coll = PackingCollator(seq_length=ra.max_seq_length, mask_dtype=torch.bfloat16)
    it = iter(DataLoader(rows, batch_size=ra.batch_size, shuffle=False, num_workers=0, collate_fn=coll))
    bare.train()
    for _ in range(a.steps):
        for _ in range(ra.grad_accum_steps):
            b = {k: v.to(dev) for k, v in next(it).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                (bare(**b).loss / ra.grad_accum_steps).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    if hasattr(opt, "_lowrank_refresh") and not a.no_refresh:
        opt._lowrank_refresh(force=True)
    torch.cuda.synchronize()
    m_after = torch.cuda.memory_allocated()

    found = []
    walk(opt, "opt", set(), found)
    seen_st, rows_out = set(), []
    for path, t in found:
        if not t.is_cuda:
            continue
        sp = t.untyped_storage().data_ptr()
        if sp in param_ptrs or sp in seen_st:
            continue
        seen_st.add(sp)
        rows_out.append((path, str(t.dtype).replace("torch.", ""), tuple(t.shape), t.untyped_storage().nbytes()))
    by = collections.defaultdict(lambda: [0, 0, set(), set()])
    for path, dt, shp, nb in rows_out:
        g = by[leaf_key(path)]
        g[0] += nb; g[1] += 1; g[2].add(dt); g[3].add(shp[-2:] if len(shp) >= 2 else shp)
    total = sum(r[3] for r in rows_out)
    print(f"{'key':40s} {'MB':>9s} {'n':>5s}  dtype  example trailing shape")
    for k, (nb, n, dts, shps) in sorted(by.items(), key=lambda kv: -kv[1][0]):
        if nb < 1e5:
            continue
        print(f"{k:40s} {nb / 2**20:9.1f} {n:5d}  {','.join(sorted(dts))}  {sorted(shps)[:2]}")
    print(f"walked tensor total {total / 2**20:.1f} MB; memory_allocated: after build +{(m_built - m0) / 2**20:.1f} MB, "
          f"after {a.steps} steps + refresh +{(m_after - m0) / 2**20:.1f} MB (incl. grads freed: set_to_none)")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"cmd_from": a.cmd_from, "extra": a.extra, "total_mb": total / 2**20,
               "alloc_delta_mb": (m_after - m0) / 2**20,
               "groups": {k: {"mb": v[0] / 2**20, "n": v[1], "dtypes": sorted(v[2])} for k, v in by.items()},
               "tensors": rows_out}, open(a.out, "w"), indent=0)


if __name__ == "__main__":
    main()

"""Groups at Llama-3.2-1B / OpenMath / r256 / 9000 steps whose command lines differ only in --seed (CPU, logs only).

Schedule is read from the cfg field lr_scheduler_type, else from the --lr_scheduler_type token of the logged command.
Grouping key: the command line with seed and output/checkpoint/resume/logging paths removed, plus data_pipeline_version.
"""
import re, shlex, warnings, collections, sys
import numpy as np
warnings.filterwarnings("ignore")
from lora_playground.loader import load_records

DROP = {"--seed", "--output_dir", "--log_file", "--run_name", "--wandb_run_name", "--resume_from", "--checkpoint_dir",
        "--checkpoint_every", "--checkpoint_keep_last", "--checkpoint_keep_fracs", "--log_dir", "--attempt_id",
        "--checkpoint_identity", "--wandb_project"}

def parse(cmd):
    toks = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
    toks = [t for t in toks if not t.endswith("train_lora.py") and t not in ("python", "-u")]
    out, i = {}, 0
    while i < len(toks):
        t = toks[i]
        if t.startswith("--"):
            if "=" in t: k, v = t.split("=", 1); i += 1
            elif i + 1 < len(toks) and not toks[i + 1].startswith("--"): k, v = t, toks[i + 1]; i += 2
            else: k, v = t, True; i += 1
            out[k] = v
        else: i += 1
    return out

recs = load_records(equals=dict(model_name="meta-llama/Llama-3.2-1B", lora_r=256, max_steps=9000))
rows = []
for r in recs:
    cfg = dict(r.cfg) if hasattr(r, "cfg") else dict(r.raw_config)
    if "openmath" not in str(cfg.get("data_dir")).lower(): continue
    if cfg.get("global_batch_size") != 16: continue
    ev = {h["step"]: h["eval_loss"] for h in r.history if h.get("event") == "eval" and "eval_loss" in h}
    if 9000 not in ev: continue
    a = parse(cfg.get("command", ""))
    sched = cfg.get("lr_scheduler_type") or a.get("--lr_scheduler_type")
    warm = cfg.get("warmup_steps") if cfg.get("warmup_steps") is not None else a.get("--warmup_steps")
    key = (cfg.get("data_pipeline_version"), cfg.get("data_dir"),
           tuple(sorted((k, str(v)) for k, v in a.items() if k not in DROP)))
    grp = getattr(r, "terminal_group", None) or getattr(r, "group", None)
    rows.append(dict(cfg=cfg, a=a, ev=ev, key=key, sched=sched, warm=warm, grp=grp, seed=cfg.get("seed")))
print(f"{len(rows)} completed runs at cell (B16, openmath, r256, T=9000)")
print("schedules:", collections.Counter((x["sched"], str(x["warm"])) for x in rows))

g = collections.defaultdict(list)
for x in rows: g[x["key"]].append(x)
for k, m in g.items():
    seeds = {x["seed"] for x in m}
    if len(seeds) < 2: continue
    c = m[0]
    print(f"\n== optimizer={c['cfg'].get('optimizer')} lr={c['cfg'].get('lr')} sched={c['sched']} warmup={c['warm']} "
          f"pipeline={k[0]} n_runs={len(m)} seeds={sorted(seeds)}")
    for x in sorted(m, key=lambda x: x["seed"]):
        print(f"   seed={x['seed']} final={x['ev'][9000]:.5f} group={x['grp']} commit={x['cfg'].get('git_commit')}")
    # one run per seed (first) for sigma
    per = {}
    for x in m: per.setdefault(x["seed"], x)
    f = np.array([x["ev"][9000] for x in per.values()])
    print(f"   σ(final, ddof=1, n={len(f)}) = {f.std(ddof=1):.2e}; range = {f.max()-f.min():.2e}")
    steps = sorted(set.intersection(*[set(x["ev"]) for x in per.values()]))
    E = np.array([[x["ev"][s] for s in steps] for x in per.values()])
    sd = E.std(axis=0, ddof=1)
    print("   σ by step: " + " ".join(f"{s}:{v:.1e}" for s, v in zip(steps, sd) if s % 1500 == 0 or s == 250))

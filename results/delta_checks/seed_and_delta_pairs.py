"""Find completed runs at the canonical cell differing only in seed, or only in precond_delta (CPU, logs only)."""
import json, sys, warnings, collections
import numpy as np
warnings.filterwarnings("ignore")
from lora_playground.loader import load_records

CELL = dict(model_name="meta-llama/Llama-3.2-1B", lora_r=256, max_steps=9000)
IGNORE = {"seed", "precond_delta", "resume_from", "output_dir", "run_name", "checkpoint_dir", "checkpoint_keep_fracs",
          "checkpoint_keep_last", "checkpoint_every", "wandb_run_name", "log_file", "command", "attempt_id",
          "checkpoint_identity", "git_commit", "git_dirty", "hostname", "slurm_job_id", "eval_every_override"}

recs = load_records(equals=CELL)
rows = []
for r in recs:
    cfg = dict(getattr(r, "cfg", None) or getattr(r, "effective_config", None) or r.raw_config)
    if "openmath" not in str(cfg.get("data_dir")): continue
    if (r.raw_config.get("lr_scheduler_type") or cfg.get("lr_scheduler_type")) != "linear": continue
    if cfg.get("batch_size", 0) * cfg.get("grad_accum_steps", 1) != 16: continue
    ev = {h["step"]: h["eval_loss"] for h in r.history if h.get("event") == "eval" and "eval_loss" in h}
    if 9000 not in ev: continue
    grp = getattr(r, "terminal_group", None) or getattr(r, "group", None)
    rows.append((cfg, ev, grp))
print(f"{len(recs)} records at cell filter; {len(rows)} openmath B16 completed to 9000", file=sys.stderr)

def key(cfg, drop):
    return tuple(sorted((k, json.dumps(v, sort_keys=True, default=str)) for k, v in cfg.items()
                        if k not in IGNORE - {drop} and not k.startswith("_") and k != drop and "dir" not in k or k == "data_dir"))

def keyf(cfg, vary):
    out = []
    for k, v in cfg.items():
        if k.startswith("_") or k == vary or k in IGNORE: continue
        if k != "data_dir" and ("dir" in k or "path" in k or k.endswith("_out") or "wandb" in k): continue
        out.append((k, json.dumps(v, sort_keys=True, default=str)))
    return tuple(sorted(out))

for vary in ["seed", "precond_delta"]:
    print(f"\n===== groups differing only in {vary} =====")
    g = collections.defaultdict(list)
    for cfg, ev, grp in rows:
        g[keyf(cfg, vary)].append((cfg, ev, grp))
    for k, members in g.items():
        vals = {json.dumps(m[0].get(vary)) for m in members}
        if len(vals) < 2: continue
        c0 = members[0][0]
        print(f"\n-- optimizer={c0.get('optimizer')} lr={c0.get('lr')} seed={c0.get('seed') if vary!='seed' else '*'} "
              f"delta={c0.get('precond_delta') if vary!='precond_delta' else '*'} pipeline={c0.get('data_pipeline_version')}")
        for cfg, ev, grp in sorted(members, key=lambda m: str(m[0].get(vary))):
            print(f"   {vary}={cfg.get(vary)}  final={ev[9000]:.5f}  group={grp}  commit={str(cfg.get('git_commit'))[:8]}")
        if vary == "seed":
            steps = sorted(set.intersection(*[set(m[1]) for m in members]))
            E = np.array([[m[1][s] for s in steps] for m in members])
            sd = E.std(axis=0, ddof=1)
            print("   seed sd of eval loss by step: " + " ".join(f"{s}:{x:.1e}" for s, x in zip(steps, sd) if s % 1000 == 0 or s == 250))
            if len(members) >= 2:
                d = E[1] - E[0]
                print("   seed-pair gap trajectory (seed b − seed a): " + " ".join(f"{s}:{x:+.1e}" for s, x in zip(steps, d) if s % 1000 == 0 or s in (250, 500)))

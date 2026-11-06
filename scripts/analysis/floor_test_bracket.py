"""Floor test (results/floor_test/<name>.out): an eta* checkpoint resumed at lr/10, eval every 25-50 steps.
The reference is the run the checkpoint came from (meta.json attempt_id -> logs/<group>/run_info/logs/log_<task>.out),
never a different run at the same lr: two un-swapped AdamW runs at 7.6e-5 differ by 0.0002 at step 6000.
With floor(t) the lr/10 run, ref the source run, t0 the resume step, F(t) the floor drained by step t:
    upper(t) = ref(t0) - floor(t)      (F plus the lr/10 run's own descent)
    lower(t) = ref(t)  - floor(t)      (minus the reference's descent too; only at the reference's eval steps)
Usage: python scripts/analysis/floor_test_bracket.py  -> results/floor_test/bracket.json
"""
import glob, json, os, re


def evals(path):
    ev = {}
    for line in open(path):
        if line.startswith("{"):
            d = json.loads(line)
            if d.get("event") == "eval":
                ev[d["step"]] = d["eval_loss"]
    return ev


def config(path):
    for line in open(path):
        if line.startswith("{") and '"config"' in line:
            d = json.loads(line)
            if d.get("event") == "config":
                return d
    return None


out = {}
for path in sorted(glob.glob("results/floor_test/*.out")):
    name = os.path.basename(path)[:-4]
    cfg = config(path)
    if cfg is None:
        print(f"== {name}: no config event (not started or crashed at argparse)"); continue
    src = cfg["_cli_args"]["resume_from"]
    meta = json.load(open(os.path.join(src, "meta.json")))
    group, task = meta["attempt_id"].split(":")[:2]
    t0 = meta.get("step") or int(re.search(r"ckpt_step(\d+)", src).group(1))
    ref = {}
    for f in sorted(glob.glob(f"logs/{group}/run_info/logs/log_{task.split('_')[1]}.out*"), key=lambda f: (not f.endswith(".out"), f)):
        ref = {**evals(f), **ref} if f.endswith(".out") else {**ref, **evals(f)}
    fl = evals(path)
    rows = []
    print(f"== {name}: resumed {src} (source {group}/{task}, t0={t0}, ref(t0)={ref[t0]:.4f}, lr {cfg['lr']:.3g})")
    for t in sorted(fl):
        r = {"step": t, "floor": fl[t], "upper": ref[t0] - fl[t], "lower": ref[t] - fl[t] if t in ref else None}
        rows.append(r)
        print(f"   {t:5d} floor {fl[t]:.4f} upper {r['upper']:+.4f}" + (f" lower {r['lower']:+.4f} (ref {ref[t]:.4f})" if t in ref else ""))
    out[name] = {"resume_from": src, "source_group": group, "source_task": task, "t0": t0, "ref_t0": ref[t0], "lr": cfg["lr"],
                 "ref": {str(k): v for k, v in sorted(ref.items()) if t0 <= k <= max(fl, default=t0) + 250}, "rows": rows}
json.dump(out, open("results/floor_test/bracket.json", "w"), indent=1)

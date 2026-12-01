"""Eval/train-loss gap trajectories for the polon δ ablation (CPU, reads logs only)."""
import json, sys
import numpy as np

def parse(path):
    cfg, ev, tr = None, {}, {}
    for line in open(path):
        if not line.startswith("{"): continue
        try: d = json.loads(line)
        except Exception: continue
        if "_cli_args" in d and cfg is None: cfg = d["_cli_args"]
        e = d.get("event")
        if e == "eval": ev[d["step"]] = d["eval_loss"]          # newest-wins on resume
        elif e == "train_step": tr[d["step"]] = d["train_loss"]
    return cfg, ev, tr

def diffcfg(a, b):
    skip = {"output_dir", "run_name", "checkpoint_dir", "log_file", "wandb_run_name"}
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k) and k not in skip}

def report(ref, alt, label):
    ca, ea, ta = parse(ref); cb, eb, tb = parse(alt)
    print(f"### {label}\nref={ref}\nalt={alt}\ncfg diff (ref, alt): {diffcfg(ca, cb)}")
    steps = sorted(set(ea) & set(eb))
    st = np.array(sorted(set(ta) & set(tb))); g = np.array([tb[s] - ta[s] for s in st])
    print("step  eval_ref  eval_alt  Δeval  Δtrain(200-step mean ending at step)")
    for s in steps:
        m = (st > s - 200) & (st <= s)
        print(f"{s:5d} {ea[s]:.5f} {eb[s]:.5f} {eb[s]-ea[s]:+.2e} {g[m].mean() if m.any() else float('nan'):+.2e}")
    for lo, hi in [(0, 2000), (2000, 4500), (4500, 7000), (7000, 9001)]:
        m = (st > lo) & (st <= hi)
        print(f"train Δ mean steps ({lo},{hi}]: {g[m].mean():+.2e}  (n={m.sum()}, sem={g[m].std()/np.sqrt(m.sum()):.1e})")
    print()

if __name__ == "__main__":
    R = "/mnt/home/nghosh/lora/results/"
    report(R + "polon_ablate/run0.out", R + "polon_ablate/run1.out", "run1 (δ=1e-8) − run0 (polon)")
    report(R + "long_pair/lin_cand_l1_lr0.12.out", R + "polon_ablate/run2.out", "run2 (ℓ=1, δ=1e-4) − ℓ=1 ref")
    report(R + "polon_ablate/run0.out", R + "polon_ablate/run3.out", "run3 (refresh 25) − run0")

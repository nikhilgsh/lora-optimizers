"""Compare ROCm smoke train_step losses vs the CUDA (H100) reference, and derive timings from the .ts files."""
import json, sys
REF = "/mnt/home/nghosh/lora/logs/e4_reduce_qwen05_pretrained/run_info/logs/log_02.out"  # r16 lr6e-3, H100
D = "/mnt/home/nghosh/lora/results/rocm_smoke_qwen/"
def ev(path):
    out = []
    for l in open(path):
        try: out.append(json.loads(l))
        except Exception: pass
    return out
ref = {e["step"]: e["train_loss"] for e in ev(REF) if e.get("event") == "train_step"}
for name in sys.argv[1:]:
    es = ev(D + name + ".out")
    tr = {e["step"]: e["train_loss"] for e in es if e.get("event") == "train_step"}
    print(f"== {name}")
    for s in sorted(tr):
        r = ref.get(s)
        rel = (tr[s] - r) / r * 100 if r else float("nan")
        print(f"  step {s:3d} rocm {tr[s]:.4f} cuda {r if r is None else round(r,4)} rel {rel:+.2f}%")
    for e in es:
        if e.get("event") == "eval":
            print("  eval", {k: round(e[k], 4) if isinstance(e[k], float) else e[k] for k in ("step","eval_loss","tokens_per_sec","train_elapsed_sec","eval_sec","peak_memory_mb")})
    # timings from wall timestamps (1 s resolution): first line = config event
    stamps = [int(l.split(" ", 1)[0]) for l in open(D + name + ".ts") if '"event": "train_step"' in l]
    cfg = [int(l.split(" ", 1)[0]) for l in open(D + name + ".ts") if '"event": "config"' in l or '"_cli_args"' in l]
    if stamps and cfg:
        print(f"  config->step10 wall {stamps[0]-cfg[0]} s (load+compile+10 steps)")
    if len(stamps) >= 3:
        print(f"  step10->step20 {(stamps[1]-stamps[0])/10:.2f} s/step; step20->30 {(stamps[2]-stamps[1])/10:.2f} s/step")

"""Read-out of the e4 base-model reduction (docs/notes/shared_step_size.md §1.3): PoLoRA on Qwen2.5-0.5B / OpenMathInstruct-2,
2000 steps, pretrained and random-init base, r16 vs r256.
Same rule as scripts/analysis/e5_modsplit_readout.py: S̄ = run mean of lr * median over pairs of merged_tangent_over_lr
(event merged_step), g = S̄/lr, t* = -a/(2b) from event loss_delta over steps >= 1000, S̄* = vertex of a quadratic in
log S̄ through the 3 runs around the lowest final loss. Rows are pooled across groups (e4b + e4c form one r256 ladder per
base) and filtered by lora_r (the e4_reduce groups hold the r16 rows next to discarded pre-39700c3 r256 rows).
Jitter range: the 3 fitted losses get N(0, sigma) noise, sigma = 0.0017 (packed_v1 AdamW anchor), 20000 draws, seed 0;
the 16-84% range of the vertex over draws with a convex fit.
Usage: python scripts/analysis/e4_topdown_readout.py"""
import glob, json, statistics
import numpy as np

SIGMA, DRAWS = 0.0017, 20000
LADDERS = {
    "pretrained r16": (["e4_reduce_qwen05_pretrained"], 16),
    "pretrained r256": (["e4b_qwen05_pretrained_r256", "e4c_qwen05_pretrained_r256"], 256),
    "random-init r16": (["e4_reduce_qwen05_randinit"], 16),
    "random-init r256": (["e4b_qwen05_randinit_r256", "e4c_qwen05_randinit_r256"], 256),
}


def read_row(f):
    segs = sorted(glob.glob(f + ".resume_*"), key=lambda p: int(p.rsplit("_", 1)[1])) + [f]
    lr, r, S, ev, a, b = None, None, {}, {}, {}, {}
    for line in (l for p in segs for l in open(p)):
        if not line.startswith("{"):
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        e = d.get("event")
        if e == "config":
            c = d.get("_cli_args", d); lr = c.get("lr"); r = c.get("lora_r")
        elif e == "eval":
            ev[d["step"]] = d["eval_loss"]
        elif e == "merged_step" and d.get("merged_tangent_over_lr"):
            S[d["step"]] = d["lr"] * statistics.median(d["merged_tangent_over_lr"])
        elif e == "loss_delta" and d["step"] >= 1000:
            a[d["step"]] = d["first_order_mean"]; b[d["step"]] = d["second_order_mean"]
    if lr is None or not ev:
        return None
    last = max(ev)
    return {"lr": lr, "r": r, "step": last, "loss": ev[last],
            "Sbar": float(np.mean(list(S.values()))) if S else float("nan"),
            "t_star": -np.mean(list(a.values())) / (2 * np.mean(list(b.values()))) if a else float("nan")}


def vertex(x, y):
    c = np.polyfit(x, y, 2)
    return float(np.exp(-c[1] / (2 * c[0]))) if c[0] > 0 else float("nan")


for name, (groups, want_r) in LADDERS.items():
    rows = [row for g in groups for f in sorted(glob.glob(f"logs/{g}/run_info/logs/log_*.out"))
            if (row := read_row(f)) and row["r"] == want_r]
    rows.sort(key=lambda x: x["lr"])
    done = [x for x in rows if x["step"] == 2000 and np.isfinite(x["loss"])]
    print(f"== {name}: {len(done)}/{len(rows)} finite at step 2000")
    for x in rows:
        print(f"   lr={x['lr']:<8g} step={x['step']:<5} loss={x['loss']:.4f} Sbar={x['Sbar']:.4g} g={x['Sbar'] / x['lr']:.3g} t*={x['t_star']:.3f}")
    if len(done) < 3:
        continue
    i = min(range(len(done)), key=lambda j: done[j]["loss"])
    if not 0 < i < len(done) - 1:
        print(f"   best lr={done[i]['lr']} at grid EDGE; S̄ there={done[i]['Sbar']:.4g}")
        continue
    x = np.log([done[j]["Sbar"] for j in (i - 1, i, i + 1)]); y = np.array([done[j]["loss"] for j in (i - 1, i, i + 1)])
    rng = np.random.default_rng(0)
    draws = np.array([vertex(x, y + rng.normal(0, SIGMA, 3)) for _ in range(DRAWS)])
    ok = np.isfinite(draws)
    lo, hi = np.percentile(draws[ok], [16, 84])
    print(f"   best lr={done[i]['lr']}  S̄*={vertex(x, y):.4g}  t*={done[i]['t_star']:.2f}  "
          f"jitter 16-84% {lo:.4g}-{hi:.4g} (convex fit in {ok.mean():.0%} of draws; the 3 losses span {np.ptp(y) / SIGMA:.1f} sigma)")

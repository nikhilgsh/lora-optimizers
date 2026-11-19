"""Verdict for the cw_merged_fro LLM smoke: reference arm (standard Nystrom, lr 0.1) vs merged-fro arm (lr 0.2),
same seed, same launcher. Checks: loss decreases in both and the traces are comparable point by point; every
pair's merged_tangent_over_lr ~= 1/(alpha/r) in the mfro arm; no NaN; floor hits ~0; marginal step time within 10%.

usage: python .tmp_launch/mfro_llm/smoke_verdict.py <ref.out> <mfro.out>
"""
import json
import math
import sys


def events(path):
    out = []
    for line in open(path):
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def by(ev, name):
    return [e for e in ev if e.get("event") == name]


ref, mf = events(sys.argv[1]), events(sys.argv[2])
fails = []
# 1. loss traces
rl = {e["step"]: e["train_loss"] for e in by(ref, "train_step")}
ml = {e["step"]: e["train_loss"] for e in by(mf, "train_step")}
steps = sorted(set(rl) & set(ml))
print("step | train_loss ref (lr 0.1) | train_loss mfro (lr 0.2)")
for s in steps:
    print(f"{s} | {rl[s]:.4f} | {ml[s]:.4f}")
if len(steps) < 3:
    fails.append(f"only {len(steps)} shared train_step points")
else:
    for tag, d in (("ref", rl), ("mfro", ml)):
        if not d[steps[-1]] < d[steps[0]] - 0.1:
            fails.append(f"{tag} loss did not decrease: {d[steps[0]]:.4f} -> {d[steps[-1]]:.4f}")
    worst = max(abs(ml[s] - rl[s]) / rl[s] for s in steps[1:])
    print(f"max relative train-loss gap after step {steps[0]}: {worst:.3f}")
    if worst > 0.25:
        fails.append(f"traces not comparable (max rel gap {worst:.3f})")
re_ = {e["step"]: e["eval_loss"] for e in by(ref, "eval")}
me = {e["step"]: e["eval_loss"] for e in by(mf, "eval")}
print("eval_loss ref", re_, "mfro", me)
# 2. merged tangent / lr in the mfro arm
ms = by(mf, "merged_step")
if not ms:
    fails.append("no merged_step events in mfro arm")
lo, hi, n = math.inf, -math.inf, 0
for e in ms:
    target = 1.0 / e["lora_scaling"]
    r = [x / target for x in e["merged_tangent_over_lr"]]
    lo, hi, n = min(lo, min(r)), max(hi, max(r)), n + len(r)
    print(f"mfro merged_step {e['step']}: lr {e['lr']:.4g}, merged/lr over pairs min {min(r):.5f} max {max(r):.5f}; "
          f"floor_hits {e.get('merged_fro_floor_hits')} of {e.get('merged_fro_pair_steps')} pair-steps "
          f"({e.get('merged_fro_floor_hit_pairs')} pairs)")
if ms and (lo < 0.98 or hi > 1.02):
    fails.append(f"merged/lr range [{lo:.4f}, {hi:.4f}] not within 2% of 1")
for e in by(ref, "merged_step"):
    print(f"ref merged_step {e['step']}: merged/lr median {e['merged_tangent_over_lr_median']:.3f}")
hits = ms[-1].get("merged_fro_floor_hits") if ms else None
steps_cnt = ms[-1].get("merged_fro_pair_steps") if ms else None
if hits is None:
    fails.append("floor-hit counters not logged")
elif hits > 0.01 * max(steps_cnt, 1):
    fails.append(f"floor hit {hits} of {steps_cnt} pair-steps")
# 3. NaN
for tag, ev in (("ref", ref), ("mfro", mf)):
    vals = [e.get("train_loss") for e in by(ev, "train_step")] + [e.get("eval_loss") for e in by(ev, "eval")]
    if any(v is None or not math.isfinite(v) for v in vals):
        fails.append(f"{tag}: non-finite loss")
# 4. marginal step time between the two evals
def marginal(ev):
    e = by(ev, "eval")
    if len(e) < 2:
        return None, e[-1].get("tokens_per_sec") if e else None
    a, b = e[-2], e[-1]
    return (b["train_elapsed_sec"] - a["train_elapsed_sec"]) / (b["step"] - a["step"]), b.get("tokens_per_sec")
tr, trt = marginal(ref)
tm, tmt = marginal(mf)
print(f"marginal s/step (between last two evals): ref {tr}, mfro {tm}; cumulative tok/s ref {trt}, mfro {tmt}")
if tr is None or tm is None:
    fails.append("step time not measurable")
elif abs(tm / tr - 1) > 0.10:
    fails.append(f"mfro step time {tm:.2f} vs ref {tr:.2f} s/step ({tm / tr - 1:+.1%})")
else:
    print(f"step-time ratio mfro/ref {tm / tr:.3f}")
cl = [e for e in mf if e.get("event") == "checkpoints_cleaned"]
print("mfro checkpoints_cleaned events:", len(cl))
print("SMOKE_VERDICT: " + ("PASS" if not fails else "FAIL: " + "; ".join(fails)))

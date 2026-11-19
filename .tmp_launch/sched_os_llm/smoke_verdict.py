"""Verdict for the hold_power / cosine / one-sided Nystrom LLM smoke (40 steps of the real 1125-step schedule).

Checks per arm: logged lr at each train_step equals the schedule formula; config records the intended
lr_scheduler_type / hold_frac / decay_power / precond / cw_merged_fro; train loss finite and decreasing; loss
trace vs the reference (logs/mfro_lowrank_lin0_k256_llama32_openmath_r256_b128 task 2, lr 0.34 linear, same
seed / data / launcher): hsq and cos within 2% (their lr is within 0.4% of it over steps 0-40), os within 25%
and NOT identical (a different r side must move the trace); merged/lr in [0.98, 1.02]; marginal s/step.

usage: python .tmp_launch/sched_os_llm/smoke_verdict.py <smoke_out dir>
"""
import json
import math
import sys
from pathlib import Path

REF = Path("logs/mfro_lowrank_lin0_k256_llama32_openmath_r256_b128/run_info/logs/log_2.out")
T, PEAK = 1125, 0.34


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


def sched(arm, t):
    if arm == "hsq":
        H = 0.25 * T
        return PEAK if t < H else PEAK * (1 - (t - H) / (T - H)) ** 2
    if arm == "cos":
        return PEAK * 0.5 * (1 + math.cos(math.pi * t / T))
    return PEAK * (T - t) / T


def cfg_get(c, k):
    if k in c:
        return c[k]
    return (c.get("_cli_args") or {}).get(k)


ref = {e["step"]: e["train_loss"] for e in by(events(REF), "train_step") if e["step"] <= 40}
out = Path(sys.argv[1])
fails = []
want = {"hsq": dict(lr_scheduler_type="hold_power", hold_frac=0.25, decay_power=2.0, precond="product"),
        "cos": dict(lr_scheduler_type="cosine", hold_frac=None, decay_power=None, precond="product"),
        "os": dict(lr_scheduler_type="linear", hold_frac=None, decay_power=None, precond="one-sided")}
print("step | ref (lin, product) | " + " | ".join(want))
traces = {}
for arm in want:
    f = out / f"{arm}.out"
    if not f.exists():
        fails.append(f"{arm}: no output"); continue
    ev = events(f)
    cfg = by(ev, "config")
    if not cfg:
        fails.append(f"{arm}: no config event"); continue
    c = cfg[0]
    for k, v in {**want[arm], "cw_merged_fro": True, "lr": PEAK, "max_steps": T}.items():
        got = cfg_get(c, k)
        if got != v:
            fails.append(f"{arm}: config {k}={got!r}, want {v!r}")
    print(f"{arm} config: precond={cfg_get(c, 'precond')!r} sched={cfg_get(c, 'lr_scheduler_type')!r} "
          f"hold_frac={cfg_get(c, 'hold_frac')} decay_power={cfg_get(c, 'decay_power')} mfro={cfg_get(c, 'cw_merged_fro')}")
    ts = by(ev, "train_step")
    traces[arm] = {e["step"]: e["train_loss"] for e in ts}
    for e in ts:   # train_step lr = scheduler lr after `step` updates (the lr the next update uses)
        w = sched(arm, e["step"])
        if abs(e["lr"] - w) > 1e-9 * PEAK:
            fails.append(f"{arm}: lr at step {e['step']} {e['lr']:.9g} != schedule {w:.9g}")
    print(f"{arm} lr trace (logged | formula): " + ", ".join(f"{e['step']}: {e['lr']:.6f}|{sched(arm, e['step']):.6f}" for e in ts))
    tl = traces[arm]
    if len(tl) < 4 or any(not math.isfinite(v) for v in tl.values()):
        fails.append(f"{arm}: {len(tl)} train_step points / non-finite")
    elif not tl[max(tl)] < tl[min(tl)] - 0.1:
        fails.append(f"{arm}: loss not decreasing {tl[min(tl)]:.4f} -> {tl[max(tl)]:.4f}")
    ms = by(ev, "merged_step")
    if not ms:
        fails.append(f"{arm}: no merged_step events")
    else:
        rr = [x * e["lora_scaling"] for e in ms for x in e["merged_tangent_over_lr"]]
        print(f"{arm} merged/lr over {len(ms)} events x pairs: min {min(rr):.5f} max {max(rr):.5f}; "
              f"floor hits {ms[-1].get('merged_fro_floor_hits')} of {ms[-1].get('merged_fro_pair_steps')}")
        if min(rr) < 0.98 or max(rr) > 1.02:
            fails.append(f"{arm}: merged/lr range [{min(rr):.4f}, {max(rr):.4f}]")
    evs = by(ev, "eval")
    print(f"{arm} eval: " + ", ".join(f"{e['step']}: {e['eval_loss']:.5f}" for e in evs))
    if len(evs) >= 2:
        a, b = evs[-2], evs[-1]
        print(f"{arm} marginal s/step (evals {a['step']}->{b['step']}): "
              f"{(b['train_elapsed_sec'] - a['train_elapsed_sec']) / (b['step'] - a['step']):.2f}")
for s in sorted(ref):
    print(f"{s} | {ref[s]:.4f} | " + " | ".join(f"{traces.get(a, {}).get(s, float('nan')):.4f}" for a in want))
for arm, tol in (("hsq", 0.02), ("cos", 0.02), ("os", 0.25)):
    tl = traces.get(arm, {})
    sh = [s for s in ref if s in tl]
    if not sh:
        fails.append(f"{arm}: no shared steps with reference"); continue
    gap = max(abs(tl[s] - ref[s]) / ref[s] for s in sh)
    print(f"{arm}: max relative train-loss gap vs reference {gap:.4f} (tol {tol})")
    if gap > tol:
        fails.append(f"{arm}: gap {gap:.4f} > {tol}")
    if arm == "os" and gap < 1e-4:
        fails.append("os: trace identical to the product reference -- one-sided path not active")
print("SMOKE_VERDICT: " + ("PASS" if not fails else "FAIL: " + "; ".join(fails)))

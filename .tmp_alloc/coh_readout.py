"""Read-out of the coherent-rule arms (results/dmm_short/coh_*.out) against the on-disk references.
    python .tmp_alloc/coh_readout.py
"""
import json
import statistics as S

R = "/mnt/home/nghosh/lora/results/dmm_short/"


def load(tag):
    out = []
    try:
        for l in open(R + tag + ".out"):
            if l.startswith("{"):
                try:
                    out.append(json.loads(l))
                except json.JSONDecodeError:
                    pass
    except FileNotFoundError:
        pass
    return out


arms = {"polon": "dgf_polon", "lvl(r1p)": "dgf_lvl", "K1": "kl_k1", "K1f": "kl_k1f", "K3": "kl_k3",
        "T1": "coh_t1", "T2": "coh_t2", "T3": "coh_t3", "T5": "coh_t5", "T6": "coh_t6", "L0.5": "coh_l05", "L2.0": "coh_l20"}
ev = {a: load(t) for a, t in arms.items()}
steps = [100, 200, 300, 400, 500, 600]
evals = {a: {e["step"]: e for e in ev[a] if e.get("event") == "eval"} for a in arms}
reruns = {t: {e["step"]: e["eval_loss"] for e in load(t) if e.get("event") == "eval"}
          for t in ("clean_polon", "dgf_polon", "w_polon", "w_polon_fe")}
print("== eval loss (same seed everywhere); rerun range = max - min over the same-seed polon reruns at that step")
print("step  " + " ".join(f"{a:>8s}" for a in arms) + "   polon reruns min..max (range, n)")
for s in steps:
    rr = [reruns[t][s] for t in reruns if s in reruns[t]]
    print(f"{s:4d}  " + " ".join(f"{evals[a][s]['eval_loss']:8.4f}" if s in evals[a] else "       -" for a in arms)
          + (f"   {min(rr):.4f}..{max(rr):.4f} ({max(rr) - min(rr):.4f}, n={len(rr)})" if rr else ""))
print("== elapsed s at each eval | last train step | stderr lines that are not the inductor FutureWarning")
for a, t in arms.items():
    last = max((e["step"] for e in ev[a] if e.get("event") == "train_step"), default=None)
    try:
        bad = sum(1 for l in open(R + t + ".err") if "FutureWarning" not in l and l.strip() != "check(")
    except FileNotFoundError:
        bad = None
    print(f"{a:9s}", " ".join(f"{evals[a][s]['train_elapsed_sec']:.0f}" for s in steps if s in evals[a]), "|", last, "|", bad)

kinds = ["q_proj.A", "q_proj.B", "k_proj.A", "k_proj.B", "v_proj.A", "v_proj.B", "o_proj.A", "o_proj.B",
         "gate_proj.A", "gate_proj.B", "up_proj.A", "up_proj.B", "down_proj.A", "down_proj.B"]
tr = {a: {e["step"]: e for e in ev[a] if e.get("event") == "track_oi"} for a in ("T1", "T2", "T3", "T5", "T6")}
stats = [("level", "T1 T2 T3 T5 T6"), ("heldout_scale", "T1 T2 T3 T5 T6"), ("K_min_over_level", "T1 T3"),
         ("n_below_level", "T1 T2 T3 T6"), ("n_clipped", "T5"), ("n_clipped_mean", "T5"), ("scan_swaps", "T1 T3"),
         ("scan_nbot", "T1"), ("guard_frac", "T2"), ("dlog_rms", "T2"), ("rebase_rms_log_s_centred", "T6"),
         ("rebase_rms_log_s", "T6")]
for step in steps:
    if not any(step in tr[a] for a in tr):
        continue
    print(f"== track_oi at step {step}: median by module kind (per-side values are in the event)")
    cols = [(st, a) for st, who in stats for a in who.split()]
    print("   kind         " + " ".join(f"{a}:{st[:9]:9s}" for st, a in cols))
    for kd in kinds:
        vals = [tr[a].get(step, {}).get(f"{st}_med_{kd}") for st, a in cols]
        print(f"   {kd:12s} " + " ".join("           -" if v is None else f"{v:12.4g}" for v in vals))
    for st, a in cols:
        allv = [v for v in tr[a].get(step, {}).get(st, {}).values() if v is not None]
        if allv and st in ("n_below_level", "n_clipped", "scan_swaps", "guard_frac", "dlog_rms", "heldout_scale",
                           "rebase_rms_log_s_centred"):
            print(f"   all sides {a}:{st}: min {min(allv):.4g} median {S.median(allv):.4g} max {max(allv):.4g} "
                  f"(nonzero on {sum(1 for v in allv if v)}/{len(allv)})")
fe = {a: {e["step"]: e for e in ev[a] if e.get("event") == "forward_est"} for a in arms}
for step in (200, 400, 600):
    print(f"== forward_est tick {step}: deployed level median by kind (ladder: the scaled level) | Jhat_deployed mean over sides")
    lad = ("lvl(r1p)", "K1", "L0.5", "L2.0", "K3", "T1", "T2", "T3", "T5", "T6")
    print("   kind         " + " ".join(f"{a:>8s}" for a in lad))
    for kd in kinds:
        vals = [fe[a].get(step, {}).get(f"level_med_{kd}") for a in lad]
        print(f"   {kd:12s} " + " ".join("       -" if v is None else f"{v:8.3f}" for v in vals))
    row = []
    for a in arms:
        v = [x for x in fe[a].get(step, {}).get("Jhat_deployed", {}).values() if x is not None]
        row.append(f"{a} {S.mean(v):.4f}" if v else f"{a} -")
    print("   Jhat_deployed mean: " + "; ".join(row))

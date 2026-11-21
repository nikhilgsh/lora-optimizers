"""B16 WSD50 + linear smoke verdict: lr traces, tokens/step vs B16 reference, merged-rule / one-sided fields, s/step."""
import json
from pathlib import Path

O = Path("/mnt/home/nghosh/lora/.tmp_launch/mfro_wsd50_b16/smoke_out")
REF = Path("/mnt/home/nghosh/lora/logs/lowrank_linear_llama32_openmath_r256_k256/run_info/logs/log_1.out")
ok = True


def ev(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.startswith("{")]


def cfg(E):
    return next(e for e in E if "_cli_args" in e)


def lr_check(E, peak, T, want_fn, name):
    # train_step lr = get_last_lr() after scheduler.step() = lr used by step s+1
    logged = {e["step"]: e["lr"] for e in E if e.get("event") == "train_step"}
    used = {s: (peak if s == 1 else logged[s - 1]) for s in range(1, T + 1)}
    bad = [s for s in used if abs(used[s] - want_fn(s)) > 1e-9]
    print(f"{name} lr used by step s:", ", ".join(f"{s}:{used[s]:.4g}" for s in range(1, T + 1)))
    print(f"{name} LR_CHECK", "PASS" if not bad else f"FAIL at {bad}")
    return not bad


W, L, R = ev(O / "smoke.out"), ev(O / "lin.out"), None
ok &= lr_check(W, 0.2, 40, lambda s: 0.2 * (1.0 if s - 1 < 20 else (40 - (s - 1)) / 20), "WSD50")
ok &= lr_check(L, 0.3, 10, lambda s: 0.3 * (10 - (s - 1)) / 10, "LINEAR")

ref = cfg([json.loads(l) for l in open(REF) if '"_cli_args"' in l][:1])
for name, E in (("WSD50", W), ("LINEAR", L)):
    c = cfg(E)
    tok = c["global_batch_size"] * c["max_seq_length"]
    rtok = ref["global_batch_size"] * ref["max_seq_length"]
    f = {k: c["_cli_args"].get(k) for k in ("cw_merged_fro", "precond", "cw_rside_estimator", "cw_rside_direction",
                                             "cw_rside_switch_frac", "lr_scheduler_type", "hold_frac", "decay_power",
                                             "warmup_steps", "checkpoint_keep_fracs", "persist_probe_modules",
                                             "keep_checkpoints", "curvature_beta", "grad_accum_steps", "batch_size")}
    oc = c["optimizer_config"]
    print(f"{name} tokens/step {tok} (gbs {c['global_batch_size']} x seq {c['max_seq_length']}) vs ref {rtok}:",
          "PASS" if tok == rtok else "FAIL")
    print(f"{name} fields {f}; optimizer_config precond={oc.get('precond')} cw_merged_fro={oc.get('cw_merged_fro')} "
          f"class={oc.get('_optim_class')}")
    good = (tok == rtok and f["cw_merged_fro"] is True and f["precond"] == "one-sided" and oc.get("precond") == "one-sided"
            and oc.get("cw_merged_fro") is True and f["checkpoint_keep_fracs"] in (None, "")
            and f["persist_probe_modules"] in (None, ""))
    print(f"{name} FIELDS", "PASS" if good else "FAIL")
    ok &= good
    hits = [e for e in E if "merged_fro_floor_hits" in e]
    print(f"{name} merged_fro diag events: {len(hits)}", hits[-1].get("merged_fro_pair_steps") if hits else None)

v = {e["step"]: e for e in W if e.get("event") == "eval"}
s_step = (v[40]["train_elapsed_sec"] - v[20]["train_elapsed_sec"]) / 20
print(f"TIME WSD50 s/step steps 21-40 (train_elapsed, excl eval) = {s_step:.3f}; evals at {sorted(v)}; "
      f"eval_loss {[round(v[s]['eval_loss'], 4) for s in sorted(v)]}")
tl = [round(e["train_loss"], 3) for e in W if e.get("event") == "train_step"]
print("train_loss WSD50:", tl)
print("SMOKE_VERDICT", "PASS" if ok else "FAIL")

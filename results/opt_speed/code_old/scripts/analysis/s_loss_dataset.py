"""Dataset for a loss model L[S(.)]: PoLoRA eval loss against the merged step-size schedule S(t).

Setting: optimizer `kl-diag-polar-lora` (the paper's PoLoRA arm, `plotting.arms.PROTO` minus its schedule
pins), Llama-3.2-1B, OpenMathInstruct-2 packed, seed 0, ranks 16/32/64/128/256.

    S(t) = lr(t) * product_tangent_over_lr_median(t)      (optim_step every 100 steps; lr from train_step)

For runs driven by --cw_step_schedule the logged product is the step BEFORE the schedule's global
multiplier (optim.py _apply_step_schedule; the step_schedule event logs it as `unscaled`), so S(t) is the
schedule's target, linearly interpolated between knots and clamped at the ends (as the optimizer does).
Before the first knot the step is PoLoRA's own, and lr*product is used there.

Sources: every run the loader returns (`load_runs(where=...)`), plus the constant-S runs
(results/frob_step/*.log) and the S replays (results/s_replay/*.out), which were launched outside the
sweep framework and so are not under logs/ (the loader cannot see them); those are read directly.

Exclusions: rank outside {16,32,64,128,256}; horizon < 2000 (1000-step pilots); target_modules other than
all-linear (module-split probes); lora_init_b != zero (symmetric-init ablation); execution_source_dirty
true; non-finite or > 0.6 last eval (diverged); no S log.

Output: results/s_loss_model/dataset.json and dataset.parquet, one row per run, with S on its logged grid
(`S_steps`, `S`) -- expand to every step with `s_per_step(row)` -- and eval steps/losses. Runs that log the
per-pair merged step (event merged_step) also carry the ELR-normalized rate (`S_elr_steps`, `S_elr`),
lr * median_i ||Delta W_i||_F / ||W0_i||_F (Liu et al. 2608.24814 eq. 1); `s_per_step(row, "S_elr")`.

    python scripts/analysis/s_loss_dataset.py
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
from collections import Counter

import numpy as np

from lora_playground.loader import load_runs
from lora_playground.plotting import arms as A
from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
OUT = os.path.join(ROOT, "results/s_loss_model")
RANKS = (16, 32, 64, 128, 256)
DATA = "data/openmath_instruct_2_2m_packed_seq2048_llama32"
# (glob, source flag, minimum horizon). assumption_tests: constant-S horizon scan (T = 1000/4000; train_* and
# cont_* are separate runs of the same config) and the 20k-step constant-S long runs (read up to their current
# eval); added as held-out horizon tests. Names containing smoke/timeout are aborted attempts and skipped.
OFFLOADER_GLOBS = (("results/frob_step/r*_S*.log", "results_dir", 2000), ("results/s_replay/*.out", "results_dir", 2000),
                   ("results/assumption_tests/llama_S0.036/tscan/train_r*_T*.log", "assumption_tests", 1000),
                   ("results/assumption_tests/llama_S0.036/tscan/cont_r*_T*.log", "assumption_tests", 1000),
                   ("results/assumption_tests/long_run/train_r*_S*.log", "assumption_tests", 1000))


def _segments(path):
    """A run's log segments in time order: log_N.out.resume_0, _1, ..., then log_N.out (the latest)."""
    segs = sorted(glob.glob(path + ".resume_*"), key=lambda p: int(p.rsplit("_", 1)[1]))
    return segs + [path]


def read_events(path):
    """cfg, {step: lr}, {step: product median}, {step: schedule target}, {step: eval loss}; later
    segments override earlier ones at the same step (a resume recomputes from its checkpoint)."""
    cfg, lr, med, tgt, ev = None, {}, {}, {}, {}
    for seg in _segments(path):
        for line in open(seg):
            if not line.startswith("{"):
                continue
            if '"event": "config"' in line:
                cfg = cfg or json.loads(line)
            elif '"event": "train_step"' in line:
                e = json.loads(line); lr[e["step"]] = e["lr"]
            elif '"event": "optim_step"' in line:
                e = json.loads(line)
                if "product_tangent_over_lr_median" in e:
                    med[e["step"]] = e["product_tangent_over_lr_median"]
            elif '"event": "step_schedule"' in line:
                e = json.loads(line)
                if e.get("target") is not None:
                    tgt[e["step"]] = e["target"]
            elif '"event": "eval"' in line:
                e = json.loads(line)
                if "eval_loss" in e:
                    ev[e["step"]] = e["eval_loss"]
    return cfg, lr, med, tgt, ev


def schedule_target(sched_path, steps):
    """Target S at `steps` exactly as optim.py _apply_step_schedule computes it (NaN before the first knot)."""
    sch = json.load(open(os.path.join(ROOT, sched_path)))
    st, S = np.asarray(sch["steps"], float), np.asarray(sch["S"], float)
    out = np.interp(steps, st, S)
    return np.where(np.asarray(steps) < st[0], np.nan, out), sch["stat"]


def family(cfg):
    sched = cfg.get("cw_step_schedule")
    if sched:
        if "frob_step/sched_S" in sched:
            return "constS"
        if "shared_step_size/schedules/cosine" in sched:
            return "prescribedS_cosine"
        return "S_replay"
    t = cfg.get("lr_scheduler_type")
    if t == "constant":
        return "constant"
    if t == "cosine":
        return "cosine"
    if t == "warmup_stable_decay":
        return {1.0: "lin0", 0.5: "wsd50"}.get(cfg.get("lr_decay_frac"), f"wsd{cfg.get('lr_decay_frac')}")
    if t == "linear":
        return "warmup_linear" if cfg.get("warmup_steps") else "linear"
    return str(t)


def build_row(path, cfg, ev, lr, med, tgt, source):
    T = int(cfg["max_steps"])
    st = np.array(sorted(s for s in med if s in lr and s <= T))
    prod = np.array([lr[s] * med[s] for s in st])
    fam = family(cfg)
    S, stat = prod.copy(), None
    if cfg.get("cw_step_schedule"):
        target, stat = schedule_target(cfg["cw_step_schedule"], st)
        S = np.where(np.isnan(target), prod, target)
        logged = np.array([tgt.get(s, np.nan) for s in st])
        ok = np.isfinite(logged)
        if ok.any():  # the optimizer's own logged target must equal our reconstruction
            assert np.allclose(logged[ok], S[ok], rtol=1e-6), path
    ks = sorted(ev)
    peak = float(np.max(S)) if len(S) else float("nan")
    est, eS = elr_series(path)
    return dict(
        run_id=f"{cfg.get('log_group') or os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}",
        log_path=os.path.relpath(path, ROOT), source=source, rank=int(cfg["lora_r"]), family=fam,
        lr=float(cfg["lr"]), lr_scheduler_type=cfg.get("lr_scheduler_type"),
        cw_step_schedule=cfg.get("cw_step_schedule"), schedule_stat=stat, horizon=T,
        peak_S=peak, S_steps=st.tolist(), S=S.tolist(), S_product=prod.tolist(),
        eval_steps=ks, eval_loss=[ev[k] for k in ks], final_step=ks[-1] if ks else None,
        final_loss=ev[ks[-1]] if ks else None, complete=bool(ks) and ks[-1] == T,
        S_elr_steps=[s for s in est if s <= T], S_elr=[v for s, v in zip(est, eS) if s <= T],
        git_commit=cfg.get("git_commit"), execution_source_dirty=cfg.get("execution_source_dirty"),
    )


BASE_MODEL = "meta-llama/Llama-3.2-1B"
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_W0 = None


def w0_fro():
    """||W0_i||_F of the 112 adapted base weights in the optimizer-pair order of the merged_step event
    (train.py: collect_lora_pairs_named = model.named_modules order: layer-major, q,k,v,o,gate,up,down).
    Cached to results/s_loss_model/w0_fro.json."""
    global _W0
    if _W0 is not None:
        return _W0
    cache = os.path.join(OUT, "w0_fro.json")
    if os.path.exists(cache):
        _W0 = np.array(json.load(open(cache))["fro"])
        return _W0
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    d = snapshot_download(BASE_MODEL, allow_patterns=["model.safetensors"], local_files_only=True)
    names = [f"model.layers.{l}.{'self_attn' if m in PROJ[:4] else 'mlp'}.{m}.weight" for l in range(16) for m in PROJ]
    with safe_open(os.path.join(d, "model.safetensors"), "pt") as fh:
        _W0 = np.array([float(fh.get_tensor(n).float().norm()) for n in names])
    os.makedirs(OUT, exist_ok=True)
    json.dump({"model": BASE_MODEL, "names": names, "fro": _W0.tolist()}, open(cache, "w"))
    return _W0


def elr_series(path):
    """S_ELR(t) = lr * median_i(merged_tangent_over_lr_i / ||W0_i||_F) from merged_step events (realized
    ||Delta W_i||_F, after any schedule multiplier); ([], []) when the run logs no per-pair merged step."""
    w0 = None
    out = {}
    for seg in _segments(path):
        for line in open(seg):
            if '"event": "merged_step"' in line:
                e = json.loads(line)
                v = np.asarray(e["merged_tangent_over_lr"], float)
                if w0 is None:
                    w0 = w0_fro()
                if len(v) != len(w0):
                    return [], []
                out[e["step"]] = float(e["lr"] * np.median(v / w0))
    st = sorted(out)
    return st, [out[k] for k in st]


S_SCHED = "results/s_sched"


def s_sched_tags(name):
    """name -> {name, family, shape} for an s_sched run: ref_r16 / ref_r256_l40s (linear-lr reference),
    A_r16 (linear S), B_r16 (S replay of Ref), r1_<shape>_r16 (round-1 family shapes)."""
    m = re.match(r"(ref|A|B|r1_(.+))_r(\d+)(_l40s)?$", name)
    kind = m.group(1)
    shape = m.group(2) if kind.startswith("r1_") else kind
    fam = {"ref": "s_sched_ref", "A": "s_sched_A", "B": "S_replay"}.get(kind, "s_sched_r1")
    return dict(name=name, family=fam, shape=shape)


GPU_BY_PEAK = {312.0: "A100", 181.0: "L40S", 251.9: "Blackwell"}  # train.py's mfu_peak_tflops per GPU class


def gpu_class(path):
    """GPU class from the first eval event's mfu_peak_tflops (the logs carry no GPU name)."""
    for seg in _segments(path):
        for line in open(seg):
            if '"event": "eval"' in line:
                pk = json.loads(line).get("mfu_peak_tflops")
                return GPU_BY_PEAK.get(pk, str(pk))
    return None


def s_per_step(row, key="S"):
    """S at every step 1..horizon: linear interpolation of the logged grid, constant beyond its ends."""
    k = np.arange(1, row["horizon"] + 1)
    return np.interp(k, row[f"{key}_steps"], row[key])


def admit(cfg, proto, min_steps=2000):
    return (cfg and cfg.get("optimizer") == "kl-diag-polar-lora" and cfg.get("seed") == 0
            and cfg.get("model_name") == "meta-llama/Llama-3.2-1B" and cfg.get("data_dir") == DATA
            and cfg.get("lora_r") in RANKS and (cfg.get("max_steps") or 0) >= min_steps
            and cfg.get("target_modules") == "all-linear" and cfg.get("lora_init_b", "zero") == "zero"
            and cfg.get("execution_source_dirty") is not True and A.pred_matches(cfg, proto))


def main():
    # PoLoRA arm with the schedule axes unpinned (this dataset spans schedules).
    proto = {k: v for k, v in A.PROTO.items()
             if k not in ("cw_step_schedule", "lr_scheduler_type", "max_steps", "warmup_steps")}
    rows, drop = [], Counter()
    runs = load_runs(where={"optimizer": "kl-diag-polar-lora", "model_name": "meta-llama/Llama-3.2-1B",
                            "data_dir": DATA, "seed": 0})
    for cfg, hist in runs:
        if not admit(cfg, proto):
            drop["config"] += 1
            continue
        path = os.path.join(ROOT, "logs", cfg["log_group"], "run_info/logs", cfg["_log_filename"])
        path = re.sub(r"\.resume_\d+$", "", path)
        _, lr, med, tgt, ev_seg = read_events(path)
        ev = {e["step"]: e["eval_loss"] for e in hist if e.get("event") == "eval" and "eval_loss" in e}
        rows.append(build_row(path, cfg, ev or ev_seg, lr, med, tgt, "loader"))
    for pat, source, min_steps in OFFLOADER_GLOBS:
        for path in sorted(glob.glob(os.path.join(ROOT, pat))):
            if "smoke" in path or "timeout" in path:
                continue
            raw, lr, med, tgt, ev = read_events(path)
            # the raw config line keeps the CLI flags under _cli_args (the loader flattens them)
            cfg = {**(raw or {}).get("_cli_args", {}), **{k: v for k, v in (raw or {}).items() if v is not None}}
            if not admit(cfg, proto, min_steps):
                drop["config_offloader"] += 1
                continue
            rows.append(build_row(path, cfg, ev, lr, med, tgt, source))
    # 4000-step S-schedule runs (results/s_sched; latest job per run name). ab_split is DiMuon: not read.
    latest = {}
    for path in glob.glob(os.path.join(ROOT, S_SCHED, "*_[0-9]*.out")):
        m = re.match(r"(.+)_(\d+)\.out$", os.path.basename(path))
        if m and (m.group(1) not in latest or int(m.group(2)) > latest[m.group(1)][0]):
            latest[m.group(1)] = (int(m.group(2)), path)
    for name, (_, path) in sorted(latest.items()):
        raw, lr, med, tgt, ev = read_events(path)
        cfg = {**(raw or {}).get("_cli_args", {}), **{k: v for k, v in (raw or {}).items() if v is not None}}
        if not admit(cfg, proto, 2000):
            drop["config_s_sched"] += 1
            continue
        row = build_row(path, cfg, ev, lr, med, tgt, "s_sched")
        row.update(s_sched_tags(name), gpu=gpu_class(path))
        rows.append(row)
    keep = []
    for r in rows:
        if not r["S"]:
            drop["no_S_log"] += 1
        elif not r["eval_loss"] or not all(math.isfinite(x) for x in r["eval_loss"]) or r["final_loss"] > 0.6:
            drop["diverged"] += 1
        else:
            keep.append(r)
    keep.sort(key=lambda r: (r["rank"], r["family"], r["horizon"], r["peak_S"]))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "dataset.json"), "w") as fh:
        json.dump(keep, fh)
    import pandas as pd
    pd.DataFrame(keep).to_parquet(os.path.join(OUT, "dataset.parquet"))
    print(f"{len(keep)} runs kept; dropped {dict(drop)}")
    tab = Counter((r["rank"], r["family"] + ("" if r["complete"] else "*")) for r in keep)
    fams = sorted({f for _, f in tab})
    print(f"{'rank':>5} " + " ".join(f"{f:>19}" for f in fams))
    for rk in RANKS:
        print(f"{rk:>5} " + " ".join(f"{tab.get((rk, f), 0):>19}" for f in fams))
    print("(* = incomplete: last eval before max_steps)")
    hz = Counter((r["family"], r["horizon"]) for r in keep)
    print("family x horizon:", dict(sorted(hz.items())))


if __name__ == "__main__":
    main()

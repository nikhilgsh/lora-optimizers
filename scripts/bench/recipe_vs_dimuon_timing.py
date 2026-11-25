"""Per-step wall time and optimizer.step share: Nystrom recipe vs DiMuon, B16 / B128, one GPU.

Each cell re-runs its PRODUCTION command (read from the `config` event of the production log,
so every flag is copied, not retyped) through train_lora.py, with only these overrides:
  * --checkpoint_dir / --resume_from / --checkpoint_keep_last / --checkpoint_every dropped
    (no checkpoint is written or resumed; production writes none in the timed window either);
  * --halt_after_step N  (max_steps, hence the linear lr schedule, stays the production one);
  * --optim_step_timing (+ optional --optim_step_profile_steps) -- lora_playground/optim_step_timing.py.
Cells run sequentially in one process tree, never concurrently on the card.

  python scripts/bench/recipe_vs_dimuon_timing.py run --out_dir results/timing/raw
  python scripts/bench/recipe_vs_dimuon_timing.py report --out_dir results/timing/raw
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
from pathlib import Path

from ml_utils.rootdir import setup_root

ROOT = Path(setup_root(__file__))

# (cell, production log, halt step, profiled optimizer steps)
CELLS = [
    ("dimuon_b16", "logs/lin0_dimuon_llama32_openmath_r256/run_info/logs/log_1.out", 60, "30,31"),
    ("adamw_b16", "logs/e2_adamw_seeds_llama32_openmath_r256_gpuxl/run_info/logs/log_0.out", 60, "30,31"),
    ("recipe_b16", "logs/mfro_lowrank_lin0_onesided_k256_llama32_openmath_r256_b16/run_info/logs/log_0.out",
     210, "30,31"),
    ("recipe_b128", "logs/mfro_lowrank_lin0_onesided_k256_llama32_openmath_r256_b128/run_info/logs/log_0.out",
     45, "30"),
    ("dimuon_b128", "logs/bsz_dimuon_lin0_llama32_openmath_r256_b128/run_info/logs/log_1.out", 45, "30"),
]
DROP_WITH_VALUE = {"--checkpoint_dir", "--resume_from", "--checkpoint_keep_last", "--checkpoint_every"}
WARMUP_STEPS = 5          # steps 1..5 carry compile / autotune; excluded
# The timer wraps `_lowrank_refresh`, which is CALLED every step and returns at once when no pair is
# due; that call plus its two syncs reads ~0.06 ms. A step is a refresh step when it reads > 5 ms.
REFRESH_MIN_SEC = 5e-3


def events(path):
    out = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def production_argv(log):
    cfg = next(e for e in events(ROOT / log) if e.get("event") == "config")
    toks = shlex.split(cfg["command"])
    assert toks[0].endswith("train_lora.py"), toks[0]
    argv, i = [], 1
    while i < len(toks):
        if toks[i] in DROP_WITH_VALUE:
            i += 2
            continue
        argv.append(toks[i])
        i += 1
    return argv, cfg


def run(out_dir: Path, only: list[str], halt_override=None, prof_override=None, tag="", extra=()):
    """tag: suffix of the output files (a repeat or profile-only run of a cell). extra: argv appended
    after the production argv (argparse: last occurrence wins), e.g. a new logging cadence."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, log, halt, prof in CELLS:
        if only and name not in only:
            continue
        halt = halt if halt_override is None else halt_override
        prof = prof if prof_override is None else prof_override
        name = name + tag
        argv, _ = production_argv(log)
        argv += list(extra)
        argv += ["--halt_after_step", str(halt), "--optim_step_timing",
                 "--optim_step_profile_steps", prof,
                 "--optim_step_profile_out", str(out_dir / f"{name}.profile.txt")]
        (out_dir / f"{name}.profile.txt").unlink(missing_ok=True)
        cmd = [sys.executable, "-u", "train_lora.py", *argv]
        print(f"[{name}] {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
        # BENCH_INDUCTOR_CACHE: reuse a named cache (a warm-cache rerun); default a fresh per-cell cache
        cache = os.environ.get("BENCH_INDUCTOR_CACHE") or f"/tmp/inductor_{os.environ.get('USER', 'u')}_{name}"
        env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=cache)
        with open(out_dir / f"{name}.out", "w") as fo, open(out_dir / f"{name}.err", "w") as fe:
            rc = subprocess.call(cmd, cwd=ROOT, stdout=fo, stderr=fe, env=env)
        print(f"[{name}] exit {rc}", flush=True)
        if rc != 0:
            raise SystemExit(rc)


def cell_stats(out_dir: Path, name: str, log: str, prof: str):
    ev = events(out_dir / f"{name}.out")
    cfg = next((e for e in ev if e.get("event") == "config"), None)
    if cfg is None:
        # recipe_b128.out lost its head (config event) when a cancelled duplicate launch truncated the
        # path; the argv is deterministic (production_argv), so read the cadences from production.
        cfg = production_argv(log)[1]
    a = cfg["_cli_args"]
    prof_steps = {int(s) for s in prof.split(",") if s}
    t = [e for e in ev if e.get("event") == "optim_step_time"]

    def periodic(s):  # steps that pay production's periodic diagnostics / logging
        return (s % a["optim_diagnostics_every"] == 0 or s % a["merged_step_every"] == 0)

    steady = [e for e in t if e["step"] > WARMUP_STEPS and e["step"] not in prof_steps
              and not periodic(e["step"]) and e["refresh_sec"] <= REFRESH_MIN_SEC]
    refresh = [e for e in t if e["refresh_sec"] > REFRESH_MIN_SEC]
    diag = [e for e in t if e["step"] > WARMUP_STEPS and periodic(e["step"]) and e["refresh_sec"] <= REFRESH_MIN_SEC]
    med = lambda xs: statistics.median(xs) if xs else float("nan")
    # train loss windows (steps 1-10, 11-20, ...) vs production, same seed / data order / lr schedule
    # A production log that resumed continues with a different data order, so compare only windows whose
    # cumulative token count matches; the pre-resume segment lives in <log>.resume_<k>.
    tl = {e["step"]: (e["train_loss"], e["tokens"]) for e in ev if e.get("event") == "train_step"}
    prod_files = [ROOT / log] + sorted((ROOT / log).parent.glob(Path(log).name + ".resume_*"))
    prod = {}
    for f in prod_files:
        for e in events(f):
            if e.get("event") == "train_step":
                prod.setdefault(e["step"], []).append((e["train_loss"], e["tokens"]))
    tl_prod = {s: next((l for l, tok in prod.get(s, []) if tok == tl[s][1]), None) for s in tl}
    tl = {s: v[0] for s, v in tl.items()}
    return {
        "cell": name, "n_steady": len(steady),
        "step_s": med([e["step_sec"] for e in steady]),
        "step_s_mean": statistics.fmean([e["step_sec"] for e in steady]) if steady else float("nan"),
        "optim_ms": 1e3 * med([e["optim_sec"] for e in steady]),
        "optim_ms_min_max": ((1e3 * min(e["optim_sec"] for e in steady), 1e3 * max(e["optim_sec"] for e in steady))
                             if steady else None),
        "refresh_events": [(e["step"], e["optim_sec"], e["refresh_sec"], e["step_sec"]) for e in refresh],
        "diag_events": [(e["step"], e["optim_sec"], e["step_sec"]) for e in diag],
        "loss": [(s, tl[s], tl_prod.get(s)) for s in sorted(tl)],
        "a": a,
    }


# Production steady-state s/step on the SAME GPU class (RTX PRO 6000 Blackwell), from
# timing.steady_state_s_per_step(log, 250, max_steps) on the production logs (eval-exclusive,
# includes periodic diagnostics and checkpoint saves). Cells whose production ran on H100 have none.
PROD_BW_LOGS = {
    "recipe_b16": [("logs/mfro_lowrank_lin0_onesided_k256_llama32_openmath_r256_b16/run_info/logs/log_%d.out" % k,
                    250, 9000) for k in (0, 1, 2)],
    "dimuon_b128": [("logs/bsz_dimuon_lin0_llama32_openmath_r256_b128/run_info/logs/log_%d.out" % k, 250, 1125)
                    for k in (0, 1, 2)],
}
PROD_HW = {"recipe_b16": "Blackwell", "dimuon_b128": "Blackwell", "recipe_b128": "H100 (tmpl_h100_6h)",
           "dimuon_b16": "H100 (workergpu205/151/154)"}
# Measured per-step speedups of the recipe over DiMuon (steps to DiMuon's final loss), from the brief.
STEP_SPEEDUP = {16: (1.09, 1.12), 128: (1.06, 1.09)}


def report(out_dir: Path, txt: Path | None, diag_ref: Path | None = None):
    from lora_playground.leaderboard import wall_speedup_from_frac  # noqa: F401  (form used below)
    from lora_playground.timing import steady_state_s_per_step
    S = {n: cell_stats(out_dir, n, log, prof) for n, log, _, prof in CELLS if (out_dir / f"{n}.out").exists()
         and any(e.get("event") == "optim_step_time" for e in events(out_dir / f"{n}.out"))}
    S = {n: r for n, r in S.items() if r["n_steady"] > 0}
    # Nystrom refresh cost: measured once (recipe_b16 reaches step 200). The refresh acts on optimizer
    # state only (sketch Ny, diag metric), whose shapes do not depend on the batch, so it is reused at B128.
    ref = S.get("recipe_b16", {}).get("refresh_events", [])
    refresh_s = ref[0][2] if ref else float("nan")
    # Diagnostics excess (optim diagnostics + merged-step logging, every 100 steps) acts on optimizer
    # state / adapters only, so it is measured once per arm (B16 run reaching step 100) and reused at B128.
    diag_src = dict(S)
    for ddir in [out_dir] + ([diag_ref] if diag_ref is not None else []):
        d100 = ddir / "dimuon_b16_d100.out"
        if d100.exists() and "dimuon_b16_d100" not in diag_src:
            diag_src["dimuon_b16_d100"] = cell_stats(ddir, "dimuon_b16_d100", CELLS[0][1], "")
    if diag_ref is not None:
        # the diagnostics step's own cost, measured where the cells reached a diagnostics step
        # (cadence 100); reused when this run's cadence is longer than its halt step
        for n, log, _, prof in CELLS:
            if n not in diag_src or not diag_src[n]["diag_events"]:
                if (diag_ref / f"{n}.out").exists():
                    r = cell_stats(diag_ref, n, log, prof)
                    if r["diag_events"]:
                        diag_src[n + "_ref"] = r

    def arm_diag_excess(arm):
        xs = [st - r["step_s"] for n, r in diag_src.items() if n.startswith(arm) for _, _, st in r["diag_events"]]
        return statistics.median(xs) if xs else float("nan")
    L = []
    w = L.append
    w("Per-step wall time and optimizer.step share: Nystrom recipe vs DiMuon, Llama-3.2-1B OpenMath r256 packed_v1")
    w("Hardware: 1x NVIDIA RTX PRO 6000 Blackwell Server Edition (exclusive card), cells run back to back.")
    w("Driver: scripts/bench/recipe_vs_dimuon_timing.py (argv = production config event; overrides: checkpoint")
    w("args dropped, --halt_after_step N, --optim_step_timing [+profile steps]); raw logs in " + str(out_dir.relative_to(ROOT)))
    w("")
    w("Definitions")
    w("  s/step      median synced wall between consecutive step ends, steps > %d, excluding profiled steps," % WARMUP_STEPS)
    w("              diagnostics/merged-step logging steps (step % D == 0) and Nystrom refresh steps")
    w("  opt ms      median synced optimizer.step() time on the same steps")
    w("  opt share   opt ms / s/step")
    w("  refresh s   extra optimizer time of one Nystrom refresh (every 200 steps; measured in recipe_b16 at")
    w("              step 200, reused at B128); amortized = refresh s / 200")
    w("  diag excess step_sec of a step-%100 step (optimizer diagnostics + merged-step logging) minus s/step;")
    w("              measured per arm in a B16 run reaching step 100, reused at B128")
    w("  amort s/step  s/step + (diag excess)/D + refresh s/200, D = the cell's --optim_diagnostics_every")
    w("              (= its merged_step cadence)  -- the production-comparable rate")
    w("  cadence D: " + ", ".join(f"{n} {r['a']['optim_diagnostics_every']}/{r['a']['merged_step_every']}"
                                  for n, r in S.items()))
    w("")
    hdr = f"{'arm':<8} {'B':>4} {'n':>4} {'s/step':>8} {'opt ms':>8} {'opt share':>9} {'refresh s':>9} {'refr/step ms':>12} {'diag excess s':>13} {'amort s/step':>12}"
    w(hdr)
    w("-" * len(hdr))
    amort = {}
    for name in ("recipe_b16", "dimuon_b16", "recipe_b128", "dimuon_b128"):
        if name not in S:
            continue
        r = S[name]
        arm, B = name.split("_")
        B = int(B[1:])
        rs = refresh_s if arm == "recipe" else 0.0
        diag_ex = arm_diag_excess(arm)
        cad = r["a"]["optim_diagnostics_every"]
        diag_term = diag_ex / cad if diag_ex == diag_ex else 0.0
        amort[name] = r["step_s"] + diag_term + rs / 200
        w(f"{arm:<8} {B:>4} {r['n_steady']:>4} {r['step_s']:>8.3f} {r['optim_ms']:>8.1f} {r['optim_ms'] / 1e3 / r['step_s']:>9.1%} "
          f"{rs:>9.2f} {1e3 * rs / 200:>12.1f} {diag_ex:>13.3f} {amort[name]:>12.3f}")
    w("")
    w("Nystrom refresh step(s) observed (step, optim_sec, refresh_sec, step_sec):")
    for name in ("recipe_b16", "recipe_b128"):
        if name in S:
            w(f"  {name}: {[(s, round(a, 3), round(b, 3), round(c, 3)) for s, a, b, c in S[name]['refresh_events']]}")
    w("Diagnostics/merged-step logging steps (step, optim_sec, step_sec):")
    for name, r in diag_src.items():
        w(f"  {name}: {[(s, round(a, 3), round(c, 3)) for s, a, c in r['diag_events']]}")
    w("")
    w("Wall speedup of the recipe over DiMuon implied by the measured per-step speedups")
    w("  wall = step_speedup * s_dimuon / s_recipe   (leaderboard.wall_speedup_from_frac form, DiMuon as reference)")
    for B in (16, 128):
        if f"recipe_b{B}" in amort and f"dimuon_b{B}" in amort:
            ratio = amort[f"dimuon_b{B}"] / amort[f"recipe_b{B}"]
            lo, hi = STEP_SPEEDUP[B]
            w(f"  B{B}: s_dimuon/s_recipe = {amort[f'dimuon_b{B}']:.3f}/{amort[f'recipe_b{B}']:.3f} = {ratio:.3f}; "
              f"step speedup {lo:.2f}-{hi:.2f}x -> wall speedup {lo * ratio:.3f}-{hi * ratio:.3f}x")
    w("  Same-card model (forward/backward identical across arms, so the arms differ only by optimizer work):")
    w("    s_recipe = s_dimuon + (opt_recipe - opt_dimuon) + diag_recipe/D_recipe - diag_dimuon/D_dimuon + refresh/200")
    for B in (16, 128):
        rn, dn = f"recipe_b{B}", f"dimuon_b{B}"
        if rn in S and dn in S:
            extra = ((S[rn]["optim_ms"] - S[dn]["optim_ms"]) / 1e3
                     + arm_diag_excess("recipe") / S[rn]["a"]["optim_diagnostics_every"]
                     - arm_diag_excess("dimuon") / S[dn]["a"]["optim_diagnostics_every"] + refresh_s / 200)
            sr = amort[dn] + extra
            lo, hi = STEP_SPEEDUP[B]
            w(f"    B{B}: s_recipe = {amort[dn]:.3f} + {extra:.3f} = {sr:.3f} (measured {amort[rn]:.3f}); ratio {amort[dn] / sr:.3f} "
              f"-> wall speedup {lo * amort[dn] / sr:.3f}-{hi * amort[dn] / sr:.3f}x")
    w("")
    w("SANITY 1: train loss windows vs production (same seed, data order, lr schedule; window = last 10 steps)")
    for name, r in S.items():
        w(f"  {name}: " + "; ".join(f"step {s}: {a:.5f} vs {b:.5f} (d={a - b:+.5f})"
                                    for s, a, b in r["loss"] if b is not None and s <= 40)
          + "  [windows with differing token counts (resumed production) omitted]")
    w("SANITY 2: s/step vs production logs on the same GPU class (timing.steady_state_s_per_step, 250..max_steps)")
    for name in ("recipe_b16", "dimuon_b16", "recipe_b128", "dimuon_b128"):
        if name not in S:
            continue
        if name in PROD_BW_LOGS:
            prod = [steady_state_s_per_step(ROOT / lg, lo, hi) for lg, lo, hi in PROD_BW_LOGS[name]]
            w(f"  {name}: bench amort {amort[name]:.3f} vs production {', '.join(f'{x:.3f}' for x in prod)} "
              f"(bench/prod median = {amort[name] / statistics.median(prod):.3f})")
        else:
            w(f"  {name}: production ran on {PROD_HW[name]}; no same-GPU production rate to compare")
    w("")
    w("Placement (cell, node, slurm job, GPU index/uuid/name at launch); timed cells never shared a card")
    pl = out_dir / "placement.txt"
    for line in (pl.read_text().splitlines() if pl.exists() else []):
        w("  " + line)
    rep = out_dir / "dimuon_b16_rep180.out"
    if rep.exists() and "dimuon_b16" in S:
        log16 = next(lg for n, lg, _, _ in CELLS if n == "dimuon_b16")
        r2 = cell_stats(out_dir, "dimuon_b16_rep180", log16, "")
        r1 = S["dimuon_b16"]
        w(f"Node-to-node spread (dimuon_b16, workergpu178 vs workergpu180 repeat, {r2['n_steady']} steady steps): "
          f"s/step {r1['step_s']:.3f} vs {r2['step_s']:.3f} ({r2['step_s'] / r1['step_s'] - 1:+.1%}); "
          f"opt ms {r1['optim_ms']:.1f} vs {r2['optim_ms']:.1f}")
    text = "\n".join(L) + "\n"
    print(text)
    if txt is not None:
        txt.parent.mkdir(parents=True, exist_ok=True)
        txt.write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--out_dir", default="results/timing/raw")
    ap.add_argument("--only", default="")
    ap.add_argument("--txt", default=None)
    ap.add_argument("--halt", type=int, default=None)
    ap.add_argument("--profile_steps", default=None, help='override; "" = no profiled step')
    ap.add_argument("--tag", default="")
    ap.add_argument("--extra", "--extra_args", default="", help="argv appended to every cell's production argv (shell-quoted)")
    ap.add_argument("--diag_ref", default=None, help="raw dir with cadence-100 runs: diagnostics-step excess "
                    "for cells whose run never reached a diagnostics step")
    args = ap.parse_args()
    out = ROOT / args.out_dir
    if args.cmd == "run":
        run(out, [s for s in args.only.split(",") if s], args.halt, args.profile_steps, args.tag,
            shlex.split(args.extra))
    else:
        report(out, ROOT / args.txt if args.txt else None, ROOT / args.diag_ref if args.diag_ref else None)


if __name__ == "__main__":
    main()

"""Nystrom recipe timing at lowrank_rank 512 vs 256 (B16 wsd50 production config), with a per-refresh split.

Each cell re-runs the production command of the B16 wsd50 recipe (config event of its log, every flag
copied; recipe_vs_dimuon_timing.production_argv drops the checkpoint args) through
scripts/bench/refresh_split_entry.py, with these overrides only:
  --step_compile --step_compile_mode reduce-overhead      (the matched-effort execution of the final table)
  --optim_diagnostics_every 100000 --merged_step_every 100000   (no diagnostics step in the window)
  --eval_every 100000                                      (no eval in the window; identical across arms)
  --lowrank_rank K   --halt_after_step 610   --optim_step_timing
Refreshes (every 200 steps, stagger 1: all pairs at once) land at steps 200, 400, 600.

  python scripts/bench/k512_vs_k256_timing.py run --cell k512_g0 --rank 512 --out_dir results/timing/raw_k512
  python scripts/bench/k512_vs_k256_timing.py report --out_dir results/timing/raw_k512 --txt results/timing/k512_vs_k256.txt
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
sys.path.insert(0, str(ROOT / "scripts" / "bench"))  # sibling bench module (scripts/ is not a package)
from recipe_vs_dimuon_timing import cell_stats, events, production_argv  # noqa: E402

PROD_LOG = "logs/mfro_lowrank_wsd50_onesided_k256_llama32_openmath_r256_b16/run_info/logs/log_0.out"
HALT = 610
REFRESH_EVERY = 200
OVERRIDES = ["--step_compile", "--step_compile_mode", "reduce-overhead",
             "--optim_diagnostics_every", "100000", "--merged_step_every", "100000",
             "--eval_every", "100000"]
# B128 DiMuon s/step (results/timing/recipe_vs_dimuon_final.txt, amort column), the B128 reference step
S_DIMUON_B128 = 11.455
S_DIMUON_B16 = 1.458


def run(out_dir: Path, cell: str, rank: int, halt: int, extra=()):
    out_dir.mkdir(parents=True, exist_ok=True)
    argv, _ = production_argv(PROD_LOG)
    argv += OVERRIDES + ["--lowrank_rank", str(rank), "--halt_after_step", str(halt), "--optim_step_timing", *extra]
    cmd = [sys.executable, "-u", str(ROOT / "scripts/bench/refresh_split_entry.py"), *argv]
    split = out_dir / f"{cell}.refresh.jsonl"
    split.unlink(missing_ok=True)
    env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=f"/tmp/inductor_{os.environ.get('USER', 'u')}_{cell}",
               REFRESH_SPLIT_OUT=str(split))
    print(f"[{cell}] CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')} "
          f"{' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    with open(out_dir / f"{cell}.out", "w") as fo, open(out_dir / f"{cell}.err", "w") as fe:
        rc = subprocess.call(cmd, cwd=ROOT, stdout=fo, stderr=fe, env=env)
    print(f"[{cell}] exit {rc}", flush=True)
    raise SystemExit(rc)


def report(out_dir: Path, txt: Path | None, s_b16_ref: float):
    cells = sorted(p.stem for p in out_dir.glob("*.out"))
    S, R = {}, {}
    for c in cells:
        if not any(e.get("event") == "optim_step_time" for e in events(out_dir / f"{c}.out")):
            continue
        S[c] = cell_stats(out_dir, c, PROD_LOG, "")
        f = out_dir / f"{c}.refresh.jsonl"
        R[c] = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    pl = {}
    plf = out_dir / "placement.txt"
    for line in (plf.read_text().splitlines() if plf.exists() else []):
        p = line.split()
        if p:
            pl[p[0]] = " ".join(p[1:])
    L = []
    w = L.append
    w("Nystrom recipe timing, lowrank_rank k=512 vs k=256: Llama-3.2-1B OpenMath r256 B16 packed_v1.1 (wsd50 production config)")
    w(f"Driver: scripts/bench/k512_vs_k256_timing.py (argv = {PROD_LOG} config event, checkpoint args dropped)")
    w("  overrides: " + " ".join(OVERRIDES) + f" --lowrank_rank K --halt_after_step {HALT} --optim_step_timing")
    w("  entry: scripts/bench/refresh_split_entry.py (instruments the eager Nystrom refresh only); raw: "
      + str(out_dir.relative_to(ROOT)))
    w("Hardware: RTX PRO 6000 Blackwell, one cell per card, two cells concurrently on two cards of one node;")
    w("  wave 1 k256 on card A / k512 on card B, wave 2 swapped.")
    w("")
    w("Definitions")
    w("  s/step      median synced wall between consecutive step ends, steps > 5, refresh steps excluded")
    w("  opt ms      median synced optimizer.step() on the same steps (CUDA-graph replay of the static step)")
    w("  refresh s   refresh_sec of a refresh step = synced wall of _lowrank_refresh (all 112 pairs x 2 sides)")
    w(f"  refr ms/step  mean refresh s / {REFRESH_EVERY}  (amortized over the refresh cadence)")
    w("  amort s/step  s/step + refr ms/step   (no diagnostics/eval term: none fell in the window, and both are")
    w("              identical across k except the diagnostics step, which production runs every 100 steps)")
    w("")
    hdr = (f"{'cell':<10} {'k':>4} {'card':<26} {'n':>4} {'s/step':>7} {'opt ms':>7} {'opt min-max':>13} "
           f"{'refresh s (200/400/600)':>24} {'refr ms/step':>12} {'amort s/step':>12}")
    w(hdr)
    w("-" * len(hdr))
    by_k = {}
    for c, r in S.items():
        k = r["a"]["lowrank_rank"]
        ev = r["refresh_events"]
        rs = [x[2] for x in ev]
        rm = statistics.fmean(rs) if rs else float("nan")
        am = r["step_s"] + rm / REFRESH_EVERY
        by_k.setdefault(k, []).append({"cell": c, "step_s": r["step_s"], "opt_ms": r["optim_ms"], "refresh": rs, "amort": am})
        mm = r["optim_ms_min_max"]
        w(f"{c:<10} {k:>4} {pl.get(c, '?')[:26]:<26} {r['n_steady']:>4} {r['step_s']:>7.3f} {r['optim_ms']:>7.1f} "
          f"{mm[0]:>6.1f}-{mm[1]:<6.1f} {' / '.join(f'{x:.2f}' for x in rs):>24} {1e3 * rm / REFRESH_EVERY:>12.1f} {am:>12.3f}")
    w("")
    if 256 in by_k and 512 in by_k:
        m = lambda k, f: statistics.fmean(x[f] for x in by_k[k])
        mref = lambda k: statistics.fmean(y for x in by_k[k] for y in x["refresh"])
        d_opt = m(512, "opt_ms") - m(256, "opt_ms")
        d_ref = 1e3 * (mref(512) - mref(256)) / REFRESH_EVERY
        d_tot = d_opt + d_ref
        d_wall = 1e3 * (m(512, "step_s") - m(256, "step_s"))
        w("k512 - k256 overhead (means over the cells of each k)")
        w(f"  optimizer step (graph replay)       {d_opt:+7.2f} ms/step   (k256 {m(256, 'opt_ms'):.1f}, k512 {m(512, 'opt_ms'):.1f} ms)")
        w(f"  refresh, amortized /{REFRESH_EVERY}             {d_ref:+7.2f} ms/step   (k256 {mref(256):.2f} s, k512 {mref(512):.2f} s per refresh)")
        w(f"  total (opt + refresh)               {d_tot:+7.2f} ms/step")
        w(f"    = {d_tot / 1e3 / S_DIMUON_B16:+.2%} of the B16 DiMuon step ({S_DIMUON_B16} s), {d_tot / 1e3 / s_b16_ref:+.2%} of the "
          f"B16 k256 recipe step ({s_b16_ref:.3f} s, mean here), {d_tot / 1e3 / S_DIMUON_B128:+.2%} of the B128 DiMuon step ({S_DIMUON_B128} s)")
        st = lambda k: statistics.fmean(y for x in by_k[k] for y in x["refresh"][1:])
        fx = lambda k: [x["refresh"][0] - statistics.fmean(x["refresh"][1:]) for x in by_k[k]]
        d_st = 1e3 * (st(512) - st(256)) / REFRESH_EVERY
        w(f"  steady refresh only (steps 400/600; the step-200 one-time excess below is per PROCESS, not per 200 steps):")
        w(f"    refresh k256 {st(256):.2f} s, k512 {st(512):.2f} s -> {d_st:+.2f} ms/step; total opt + steady refresh "
          f"{d_opt + d_st:+.2f} ms/step = {(d_opt + d_st) / 1e3 / S_DIMUON_B16:+.2%} of B16 DiMuon, "
          f"{(d_opt + d_st) / 1e3 / S_DIMUON_B128:+.2%} of B128 DiMuon")
        w(f"    first-refresh excess over the cell's steady refresh, s: k256 {', '.join(f'{v:.2f}' for v in fx(256))}; "
          f"k512 {', '.join(f'{v:.2f}' for v in fx(512))}")
        w(f"  measured s/step difference          {d_wall:+7.2f} ms/step   (card-to-card noise included; the opt+refresh "
          "sum is the estimate, forward/backward being identical)")
    w("")
    w("Per-refresh split (instrumented: synced wall per bucket, seconds)")
    w("  matmul     every Tensor @ inside the refresh (Nystrom core Om^T(Y+nu Om), F^T F, G^T G, Qg^T res Qg, Qg V,")
    w("             and the per-pair re-seed products U(U^T On))")
    w("  chol_trsm  torch.linalg.cholesky / cholesky_ex / solve_triangular (Nystrom core + the two Cholesky-QRs)")
    w("  eigh       torch.linalg.eigh(Kfull), one batched call per (shape group, side), ell x ell")
    w("  probe_rng  _U/_G/_probe/_gen_columns/_set_U (probe assembly, per-pair Gaussian re-seed columns)")
    w("  due_check  _lowrank_refresh outside _refresh_members: per-pair `.abs().max() > 0` host syncs")
    w("  other      the rest (stack/index_select/cat/copies, the per-pair Python write-back loop, bool() syncs)")
    w("  n_sync     syncs the instrumentation added (bounds its own cost)")
    keys = ["matmul", "chol_trsm", "eigh", "probe_rng", "due_check", "other"]
    hdr2 = f"{'cell':<10} {'step':>5} {'refresh_sec':>11} {'instr wall':>10} " + " ".join(f"{k:>9}" for k in keys) + f" {'n_sync':>6} {'allocs':>6}"
    w(hdr2)
    w("-" * len(hdr2))
    for c in S:
        rsec = {x[0]: x[2] for x in S[c]["refresh_events"]}
        for e in R[c]:
            b = e["buckets"]
            w(f"{c:<10} {e['step']:>5} {rsec.get(e['step'], float('nan')):>11.3f} {e['wall']:>10.3f} "
              + " ".join(f"{b.get(k, 0.0):>9.3f}" for k in keys) + f" {e['n_sync']:>6} {e['mem']['num_device_alloc']:>6}")
    w("")
    w("eigh(Kfull) per call (cell, step: group(d_in,d_out)/side n x ell -> s)")
    for c in S:
        for e in R[c]:
            w(f"  {c} {e['step']}: " + "; ".join(f"{g}/{sd} {n}x{ell} {t:.3f}" for g, sd, n, ell, _, _, t in e["per_call"]))
    text = "\n".join(L) + "\n"
    print(text)
    if txt is not None:
        txt.write_text(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--out_dir", default="results/timing/raw_k512")
    ap.add_argument("--cell", default="")
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--halt", type=int, default=HALT)
    ap.add_argument("--txt", default=None)
    ap.add_argument("--extra", default="", help="argv appended (shell-quoted); smoke only")
    ap.add_argument("--s_b16_ref", type=float, default=None, help="B16 step for the % column (default: mean k256 s/step)")
    args = ap.parse_args()
    out = ROOT / args.out_dir
    if args.cmd == "run":
        run(out, args.cell, args.rank, args.halt, shlex.split(args.extra))
    else:
        ref = args.s_b16_ref
        if ref is None:
            xs = [cell_stats(out, p.stem, PROD_LOG, "")["step_s"] for p in out.glob("k256*.out")]
            ref = statistics.fmean(xs)
        report(out, ROOT / args.txt if args.txt else None, ref)


if __name__ == "__main__":
    main()

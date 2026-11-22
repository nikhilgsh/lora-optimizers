"""Summarize the eager vs static-step compiled optimizer.step timing runs in results/timing/raw_step_compile
(written by scripts/bench/recipe_vs_dimuon_timing.py run ... --tag _eager / _ro / _default).

Definitions (synced per step, lora_playground/optim_step_timing.py):
  opt ms      median optimizer.step() wall over steady steps: step > 5, step % 100 != 0 (eager diagnostics
              steps), refresh_sec <= 5 ms (no Nystrom refresh)
  step s      median wall between consecutive step ends over the same steps
  overhead s  one-time cost of the compiled path: sum over steps 1..10 of (optim_sec - steady optim_sec)
              for the compiled run minus the same sum for the eager run (compile + CUDA-graph capture)
  amort ms    overhead s / 9000 steps
  post-event  optim ms of the first normal step after a diagnostics step (101) and after a refresh (201):
              a re-record or recompile there would show as a spike

  python scripts/bench/step_compile_report.py [--txt results/timing/step_compile.txt]
"""
import argparse
import json
import statistics
from pathlib import Path

from ml_utils.rootdir import setup_root

ROOT = Path(setup_root(__file__))
RAW = ROOT / "results/timing/raw_step_compile"
HORIZON = 9000


def events(p):
    out = []
    for line in Path(p).read_text().splitlines():
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def stats(name):
    if not (RAW / f"{name}.out").exists():
        return None
    ev = [e for e in events(RAW / f"{name}.out") if e.get("event") == "optim_step_time"]
    if not ev:
        return None
    steady = [e for e in ev if e["step"] > 5 and e["step"] % 100 != 0 and e["refresh_sec"] <= 5e-3]
    if len(steady) < 2:
        return None
    opt = statistics.median(e["optim_sec"] for e in steady)
    by = {e["step"]: e for e in ev}
    head = sum(by[s]["optim_sec"] - opt for s in range(1, 11) if s in by)
    loss = {e["step"]: e["train_loss"] for e in events(RAW / f"{name}.out") if e.get("event") == "train_step"}
    return dict(n=len(steady), opt_ms=1e3 * opt, step_s=statistics.median(e["step_sec"] for e in steady),
                opt_iqr=(1e3 * statistics.quantiles([e["optim_sec"] for e in steady], n=4)[0],
                         1e3 * statistics.quantiles([e["optim_sec"] for e in steady], n=4)[2]),
                head=head, by=by, loss=loss, last=max(by))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--txt", default=None)
    a = ap.parse_args()
    L = []
    w = L.append
    w(__doc__.split("\n\n  python")[0])
    w("")
    w(f"{'cell':<20} {'n':>4} {'opt ms':>8} {'opt IQR ms':>15} {'step s':>8} {'overhead s':>10} {'amort ms':>9} "
      f"{'d opt ms':>9} {'d step %':>8}")
    for B in (16, 128):
        base = stats(f"recipe_b{B}_eager")
        for tag in ("eager", "default", "ro", "ro_warm"):
            s = stats(f"recipe_b{B}_{tag}")
            if s is None:
                continue
            ov = s["head"] - (base["head"] if base else 0.0) if tag != "eager" else 0.0
            d = s["opt_ms"] - base["opt_ms"] if base else float("nan")
            ds = 100 * (s["step_s"] / base["step_s"] - 1) if base else float("nan")
            w(f"recipe_b{B}_{tag:<9} {s['n']:>4} {s['opt_ms']:>8.1f} {s['opt_iqr'][0]:>7.1f}-{s['opt_iqr'][1]:<7.1f} "
              f"{s['step_s']:>8.3f} {ov:>10.1f} {1e3 * ov / HORIZON:>9.2f} {d:>+9.1f} {ds:>+8.2f}")
            for ev_step in (100, 101, 200, 201):
                if ev_step in s["by"]:
                    e = s["by"][ev_step]
                    w(f"    step {ev_step}: optim {1e3 * e['optim_sec']:.1f} ms, refresh {1e3 * e['refresh_sec']:.1f} ms")
            if base and tag != "eager":
                common = sorted(set(s["loss"]) & set(base["loss"]))
                w("    train loss vs eager (same seed/data): " + "; ".join(
                    f"step {k}: {s['loss'][k]:.5f} vs {base['loss'][k]:.5f}" for k in common))
    text = "\n".join(L) + "\n"
    print(text)
    if a.txt:
        (ROOT / a.txt).write_text(text)


if __name__ == "__main__":
    main()

"""Summary of the batched-runner momentum test (sweep A, momentum_v2): β1 ∈ {0.5, 0.9} sensitivity per optimizer, per
problem config (a, beta, m) -- cal_a1 plus the validation points picked from the abmap v2 map.

Definitions are those of scripts/toy/ce_momentum_summary.py (its tune() is reused unchanged): per (opt, β1, B) the
seed-mean final KL per lr; lr* = argmin of the seed mean; bracketed = lr* not at a grid edge; η* = parabola vertex in
ln lr through lr* and its neighbours. Δ(0.5−0.9) = L*(β1=0.5) − L*(β1=0.9), each at its own lr*; paired per seed
(same init and data stream), SE = sd of the per-seed differences / √n. d1 = −⟨ḡ, Δθ⟩/‖Δθ‖ (realized update against
the population gradient, lora_teacher_ce.probe_record), mean over the 4-step window ending at T/2 and over seeds, at
lr*.

    PYTHONPATH=scripts/toy python scripts/toy/ce_momentum_v2_summary.py "<gpu>" v2 results/lora_teacher_ce/momentum_v2_runs.jsonl \
        > results/lora_teacher_ce/momentum_v2_summary.txt
    PYTHONPATH=scripts/toy python scripts/toy/ce_momentum_v2_summary.py "<gpu>" v2b results/lora_teacher_ce/momentum_v2_runs.jsonl \
        results/lora_teacher_ce/momentum_v2b_runs.jsonl > results/lora_teacher_ce/momentum_v2b_summary.txt
"""
import collections
import json
import math
import os
import sys

import ce_momentum_summary as base

PREREG_V2B = """# Pre-registered readings, sweep A2 / momentum_v2b (written before any v2b run; this commit precedes the runs):
#   P1 a variant whose B128 |Δ(0.5−0.9)| < 2 SE has lost the momentum sensitivity => the component it removes carries
#      it (polora_onesided: the partner-Gram rank-side slots C_B = BᵀPB, C_A = AQAᵀ; polora_onesided_nonest: those
#      slots and Nesterov; polora_unpinned: the operator-norm magnitude rule; polora_noradius: the adaptive radius
#      ρ = lr/(σmax(A)+σmax(B))).
#   P2 if polora_onesided_nonest still has Δ > 0 (> 2 SE) at B128, the diagonal KL whitening itself (P, Q) is the cause.
#   Reference rows: polora, polora_nonest, nys from momentum_v2_runs.jsonl (same config, same seeds)."""

PREREG = """# Pre-registered readings (written before any v2 result; commit of this script precedes the runs it reads):
#   R1 conditioner SOURCE is the cause    => dimuon_ema and dimuon_ema_p2 (DiMuon conditioner from a lagged β-EMA of
#      gradient energies, β1-independent like CW's metric) show Δ(0.5−0.9) > 0 like polora / nys.
#   R2 Nesterov is the cause              => polora_nonest shows Δ ≈ 0 (|Δ| < 2 SE) or Δ < 0.
#   R3 neither (ema arms Δ <= 0 and polora_nonest Δ > 0) => the remaining candidate is the r×r whitening itself.
#   Consistency: v2 dimuon / polora / nys B128 Δ at cal_a1 m=32 agree with momentum_summary.json (old runner) within
#   ~2 combined SE."""


def cfg_of(r):
    k = r["knobs"]
    return (r["m"], k["a"], k["beta"], k["N"])


def main():
    gpu, tag, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
    keep = None
    if tag == "v2b":                                  # A2: variants + reference rows from v2
        keep = {"polora", "polora_nonest", "nys", "polora_onesided", "polora_onesided_nonest", "polora_unpinned",
                "polora_noradius"}
    rows = [json.loads(l) for p in paths for l in open(p)]
    rows = [r for r in rows if "beta1" in r and "knobs" in r and (keep is None or r["opt"] in keep)]
    print(f"# CE LoRA toy momentum test v2 (batched runner scripts/toy/lora_teacher_ce_batched.py, code snapshot of "
          f"b1ecfed9), GPU {gpu}.\n# Cells: opts x beta1 {{0.5,0.9}} x B {{16,128}} x seeds 0-3 x lr grid, linear decay, "
          f"base_scale 1, delta_scale 0.3, d1 probe window 4 at T/2.\n# Runs: {' '.join(paths)}")
    print(PREREG_V2B if tag == "v2b" else PREREG)
    print("# " + __doc__.split("\n\n")[1].replace("\n", "\n# "))
    old = json.load(open(os.path.join(base.R, "momentum_summary.json")))["delta"]
    by_cfg = collections.defaultdict(list)
    for r in rows:
        by_cfg[cfg_of(r)].append(r)
    js = {}
    for cfg in sorted(by_cfg):
        m, a, b, N = cfg
        rs = by_cfg[cfg]
        tt = base.tune(rs)
        print(f"\n## config m={m} a={a:g} beta={b:g} N={N}" + ("  (cal_a1)" if (a, b) == (1.0, 0.15) else ""))
        print("# tuned final KL (seed mean) per (opt, beta1, B); * = lr* at grid edge; d1 at lr*")
        d1 = collections.defaultdict(list)
        for r in rs:
            for p in r.get("probes", []):
                if p["kind"] == "d1":
                    d1[(r["opt"], r["beta1"], r["B"], r["lr"])].append(p["d1"])
        for key in sorted(tt):
            t = tt[key]
            seeds = list(t["per_seed"].values())
            se = base.sd(seeds) / math.sqrt(len(seeds)) if len(seeds) > 1 else float("nan")
            dd = d1.get(key + (t["lr"],))
            grid = "  ".join(f"{lr:g}:{mm:.4f}(n{n})" for lr, (mm, n) in t["grid"].items())
            print(f"{key[0]:14s} b1={key[1]:.1f} B={key[2]:4d}  L* {t['best']:.4f} ± {se:.4f} @ {t['lr']:g}"
                  f"{'' if t['bracketed'] else '*'}  eta*~{t['eta_star']:.3g}  d1 "
                  f"{'n/a' if not dd else format(sum(dd) / len(dd), '.5f')}  | {grid}")
        print("# Delta(0.5-0.9), paired over seeds; [UNBRACKETED] = an arm's lr* at a grid edge (then Delta is a bound)")
        for opt, B in sorted({(k[0], k[2]) for k in tt}):
            if (opt, 0.5, B) not in tt or (opt, 0.9, B) not in tt:
                continue
            x, y = tt[(opt, 0.5, B)], tt[(opt, 0.9, B)]
            common = sorted(set(x["per_seed"]) & set(y["per_seed"]))
            diffs = [x["per_seed"][s] - y["per_seed"][s] for s in common]
            pm = sum(diffs) / len(diffs)
            se = base.sd(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else float("nan")
            br = x["bracketed"] and y["bracketed"]
            dx = d1.get((opt, 0.5, B, x["lr"]))
            dy = d1.get((opt, 0.9, B, y["lr"]))
            d1r = (sum(dx) / len(dx)) / (sum(dy) / len(dy)) if dx and dy else None
            line = (f"{opt:14s} B={B:4d}  Delta {pm:+.4f} ± {se:.4f} (SE, n={len(diffs)})  Delta/SE {pm / se:+.1f}  "
                    f"lr* {x['lr']:g} vs {y['lr']:g}  d1(0.5)/d1(0.9) {'n/a' if d1r is None else format(d1r, '.3f')}"
                    f"{'' if br else '  [UNBRACKETED]'}")
            o = old.get(f"{opt}_B{B}")
            if o and (m, a, b, N) == (32, 1.0, 0.15, 64000):
                comb = math.sqrt(se ** 2 + o["paired_se"] ** 2)
                line += f"  | old {o['paired_mean']:+.4f} ± {o['paired_se']:.4f}: (v2-old)/SE {(pm - o['paired_mean']) / comb:+.1f}" + (
                    "" if o.get("bracketed", True) else " (old UNBRACKETED: not a comparison)")
            print(line)
            js[f"m{m}_a{a:g}_b{b:g}_N{N}_{opt}_B{B}"] = dict(delta=pm, se=se, n=len(diffs), bracketed=br,
                                                              lr05=x["lr"], lr09=y["lr"], L05=x["best"], L09=y["best"],
                                                              d1_ratio=d1r)
    out = os.path.join(base.R, f"momentum_{tag}_summary.json")
    json.dump(js, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()

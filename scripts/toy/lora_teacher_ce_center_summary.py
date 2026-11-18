"""Summary of the centering test in the CE LoRA toy (nys vs nys_c = nys + --cw_center_stats).

Q1: final held-out KL per (opt, B, lr), seed mean; tuned lr with bracketing; paired per-lr deltas nys_c - nys.
Q2: realized first-order descent d1 = -⟨ḡ, Δ⟩/‖Δ‖ (ḡ = population train-loss gradient at θ_t, Δ = the step's
realized update), averaged over the probe window ending at each rec step and over seeds; centered/uncentered ratio.

    python scripts/toy/lora_teacher_ce_center_summary.py results/lora_teacher_ce/center_runs.jsonl [--tuned 16:0.3,128:1]
"""
import argparse
import json
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--tuned", default="", help="B:lr pairs for Q2; default = nys's best lr per B in the file")
    a = ap.parse_args()
    runs = [json.loads(l) for l in open(a.runs)]
    fin = defaultdict(dict)                                   # (opt, B, lr) -> {seed: final}
    for r in runs:
        fin[(r["opt"], r["B"], r["lr"])][r["seed"]] = r["final"]
    Bs = sorted({r["B"] for r in runs})
    opts = sorted({r["opt"] for r in runs})
    print("# Q1. final held-out KL, seed mean ± sd over seeds; * = best lr at a grid edge (unbracketed)")
    best = {}
    for opt in opts:
        for B in Bs:
            lrs = sorted(lr for (o, b, lr) in fin if o == opt and b == B)
            m = {lr: np.mean(list(fin[(opt, B, lr)].values())) for lr in lrs}
            lb = min(m, key=m.get)
            best[(opt, B)] = lb
            edge = "*" if lb in (lrs[0], lrs[-1]) else ""
            cells = "  ".join(f"{lr:g}:{m[lr]:.4f}±{np.std(list(fin[(opt, B, lr)].values()), ddof=1):.4f}"
                              f"(n{len(fin[(opt, B, lr)])})" for lr in lrs)
            print(f"{opt:6s} B={B:4d} best {m[lb]:.4f} @ {lb:g}{edge} | {cells}")
    print("\n# Q1. paired delta nys_c - nys per lr (same seed): mean, sd over seeds, per-seed values")
    for B in Bs:
        for lr in sorted(lr for (o, b, lr) in fin if o == "nys" and b == B):
            s0, s1 = fin.get(("nys", B, lr), {}), fin.get(("nys_c", B, lr), {})
            seeds = sorted(set(s0) & set(s1))
            if not seeds:
                continue
            d = np.array([s1[s] - s0[s] for s in seeds])
            sd_nys = np.std([s0[s] for s in seeds], ddof=1)
            print(f"B={B:4d} lr={lr:g}: Δ={d.mean():+.4f} sd={d.std(ddof=1):.4f} seeds=[{', '.join(f'{x:+.4f}' for x in d)}]"
                  f"  (nys seed sd {sd_nys:.4f})")
    tuned = ({int(k): float(v) for k, v in (p.split(":") for p in a.tuned.split(","))} if a.tuned
             else {B: best[("nys", B)] for B in Bs})
    print("\n# Q2. d1 = -<gbar,Δ>/||Δ|| (window mean, then seed mean); ratio = nys_c / nys of the seed means; "
          "paired = per-seed ratio range; cos = -cos(gbar,Δ)")
    for B in Bs:
        lr = tuned[B]
        rr = {o: {r["seed"]: r["probes"] for r in runs if r["opt"] == o and r["B"] == B and r["lr"] == lr
                  and r.get("probes")} for o in ("nys", "nys_c")}
        seeds = sorted(set(rr["nys"]) & set(rr["nys_c"]))
        if not seeds:
            continue
        T = next(r["T"] for r in runs if r["B"] == B)
        print(f"B={B} lr={lr:g} T={T} seeds={seeds}")
        recs = sorted({p["step"] for p in rr["nys"][seeds[0]]})
        win = {}
        for o in rr:
            for s in seeds:
                for p in rr[o][s]:
                    win.setdefault((o, s), []).append(p)
        ends = [int(round(T * f)) for f in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)]
        for e in ends:
            def agg(o, key, s):
                v = [p[key] for p in win[(o, s)] if e - 8 < p["step"] <= e]
                return np.mean(v)
            d = {o: np.array([agg(o, "d1", s) for s in seeds]) for o in rr}
            c = {o: np.array([agg(o, "cos", s) for s in seeds]) for o in rr}
            pr = d["nys_c"] / d["nys"]
            last = {o: [p for p in win[(o, seeds[0])] if p["step"] <= e][-1] for o in rr}
            K = {o: last[o].get("K_m1A", [])[:3] for o in rr}
            print(f"  step {e:5d}: d1 nys {d['nys'].mean():.5f} nys_c {d['nys_c'].mean():.5f} "
                  f"ratio {d['nys_c'].mean() / d['nys'].mean():.3f} paired [{pr.min():.3f},{pr.max():.3f}] | "
                  f"cos {c['nys'].mean():.4f} / {c['nys_c'].mean():.4f} | "
                  f"K_m1A top3 (seed {seeds[0]}) {K['nys']} / {K['nys_c']}")
        allr = {o: np.mean([p["d1"] for s in seeds for p in win[(o, s)] if p["step"] > T // 8]) for o in rr}
        print(f"  pooled after T/8: ratio {allr['nys_c'] / allr['nys']:.3f}")


if __name__ == "__main__":
    main()

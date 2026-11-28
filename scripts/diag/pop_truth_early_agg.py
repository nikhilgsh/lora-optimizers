"""Side-type tables (mean of layers 3 and 11) from scripts/diag/pop_truth_early.py results; all entries Jx unless named.

    python scripts/diag/pop_truth_early_agg.py --dir results/pop_truth_early [--tag _msq]
"""
import argparse
import glob
import json
import os
import re

ORDER = ["up_proj.B", "gate_proj.B", "down_proj.A", "q_proj.B", "o_proj.B", "down_proj.B", "q_proj.A", "up_proj.A",
         "v_proj.B", "k_proj.B"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/pop_truth_early")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    R = {}
    for p in glob.glob(os.path.join(a.dir, f"*.[AB]{a.tag}.json")):
        m = re.match(r"(\d+)\.(\w+\.[AB])" + re.escape(a.tag) + r"\.json$", os.path.basename(p))
        if m:
            R.setdefault(m.group(2), []).append(json.load(open(p)))

    def val(st, spec):
        if spec.startswith("@"):
            v = st
            for k in spec[1:].split("/"):
                v = v.get(k) if isinstance(v, dict) else None
            return v
        nm, _, key = spec.partition(":")
        return st["cand"].get(nm, {}).get(key or "Jx")

    def table(title, cols):
        print(title)
        print(f"{'side type':>12} {'d':>5} {'t':>4} n | " + " ".join(f"{c[0]:>8}" for c in cols))
        for ty in ORDER:
            if ty not in R:
                continue
            steps = sorted({st["step"] for r in R[ty] for st in r["steps"]})
            for t in steps:
                sts = [st for r in R[ty] for st in r["steps"] if st["step"] == t]
                cells = []
                for _, spec in cols:
                    if callable(spec):
                        v = [spec(st) for st in sts]
                    else:
                        v = [val(st, spec) for st in sts]
                    v = [x for x in v if x is not None and x == x]
                    cells.append(f"{sum(v) / len(v):8.3f}" if v else f"{'-':>8}")
                print(f"{ty:>12} {R[ty][0]['d']:>5} {t:>4} {len(sts)} | " + " ".join(cells))
        print()

    c = lambda st, nm, k="Jx": st["cand"].get(nm, {}).get(k)
    table("A1 (Q1). diag | polon fresh / deployed | exact top-256 of the EMA (own level) | dense EMA fresh / deployed | "
          "population top-256 at polon's diagonal (own level) | population diagonal",
          [("diag", "diag"), ("pol_f", "polon_fresh"), ("pol_dep", "polon_dep"), ("ex256", "ex0.99_ls"),
           ("dense", "dense0.99"), ("dns_dep", "dense_dep"), ("orc256", "orc_k256_ls"), ("orc128", "orc_k128_ls"),
           ("orc64", "orc_k64_ls"), ("orc_diag", "orc_diag")])
    table("A2 (Q2). against the sample EMA (Js) vs the population (Jx): polon fresh, polon deployed, dense deployed, "
          "exact top-256; naive population J of polon / dense (Jbar, J1); se of Jx; truth-vs-truth naive floor",
          [("polf:Js", "polon_fresh:Js"), ("polf:Jx", "polon_fresh"), ("pold:Js", "polon_dep:Js"),
           ("pold:Jx", "polon_dep"), ("dnsd:Js", "dense_dep:Js"), ("dnsd:Jx", "dense_dep"), ("ex:Js", "ex0.99_ls:Js"),
           ("ex:Jx", "ex0.99_ls"), ("pol:Jbar", "polon_fresh:Jbar"), ("pol:J1", "polon_fresh:J1"),
           ("dns:Jbar", "dense0.99:Jbar"), ("dns:J1", "dense0.99:J1"), ("dns:Jx", "dense0.99"),
           ("se_pol", "polon_fresh:se"), ("se_dns", "dense0.99:se"), ("floor", "@floor_naive")])
    table("A3 (Q3). dense EMA by decay; zero-lag truth samples (U-statistic) of n draws; Kish updates of the 0.99 EMA",
          [("b.98", "dense0.98"), ("b.99", "dense0.99"), ("b.995", "dense0.995"), ("b.998", "dense0.998"),
           ("own.99", "dense_own"), ("smp24", "smp24"), ("smp48", "smp48"), ("smp96", "smp96"), ("smp192", "smp192"),
           ("smp384", "smp384"), ("kish", "@neff_updates/0.99")])
    table("A4 (Q4). exact top-k' of the sample EMA at its own level (k' = 32..256) and at the best population level; "
          "shrink s of the top-256 weights toward the level; exact top-256 by decay",
          [("k32", "ex0.99_k32_ls"), ("k64", "ex0.99_k64_ls"), ("k128", "ex0.99_k128_ls"), ("k256", "ex0.99_ls"),
           ("k256_l1", "ex0.99_l1"), ("k256_lp", "ex0.99_lp"), ("s.5", "ex0.99_shr0.5"), ("s.75", "ex0.99_shr0.75"),
           ("s1.5", "ex0.99_shr1.5"), ("s2", "ex0.99_shr2"), ("ex.98", "ex0.98_ls"), ("ex.995", "ex0.995_ls"),
           ("ex.998", "ex0.998_ls")])
    table("A5 (Q4, polon's own fit, fresh). as is | best population level | shrink K - 1 by s | keep k' pairs",
          [("as_is", "polon_fresh"), ("poplvl", "polon_fresh_poplvl"), ("s.5", "polon_fresh_shr0.5"),
           ("s.75", "polon_fresh_shr0.75"), ("s1.5", "polon_fresh_shr1.5"), ("s2", "polon_fresh_shr2"),
           ("k64", "polon_fresh_k64"), ("k128", "polon_fresh_k128")])
    table("A6 (second statistic). 1 - cos_T* of step directions vs the T* step (checkpoint momentum)",
          [("diag", "@step_stat/diag"), ("pol_f", "@step_stat/polon_fresh"), ("pol_dep", "@step_stat/polon_dep"),
           ("dense", "@step_stat/dense0.99"), ("dns_dep", "@step_stat/dense_dep"),
           ("floor", "@step_stat/truth_vs_truth")])


if __name__ == "__main__":
    main()

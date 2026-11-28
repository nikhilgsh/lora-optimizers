"""Tables from scripts/diag/pop_truth_early.py results (results/pop_truth_early/<side><tag>.json).

    python scripts/diag/pop_truth_early_summary.py --dir results/pop_truth_early [--tag _msq] [--sides a,b] > summary.txt
"""
import argparse
import glob
import json
import os
import re

ORDER = ["up_proj.B", "gate_proj.B", "down_proj.A", "q_proj.B", "o_proj.B", "down_proj.B", "q_proj.A", "up_proj.A",
         "v_proj.B", "k_proj.B"]


def key(side):
    L, rest = side.split(".", 1)
    return (ORDER.index(rest), int(L))


def f(v, w=6):
    return " " * (w - 1) + "-" if v is None or v != v else f"{v:{w}.3f}"


def table(R, title, cols, getter, defs):
    print(title)
    for d in defs:
        print("  " + d)
    print(f"{'side':>15} {'d':>5} {'t':>4} | " + " ".join(f"{c:>9}" for c in cols))
    for side in sorted(R, key=key):
        for st in R[side]["steps"]:
            print(f"{side:>15} {R[side]['d']:>5} {st['step']:>4} | "
                  + " ".join(f"{f(getter(st, c), 9)}" for c in cols))
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/pop_truth_early")
    ap.add_argument("--tag", default="")
    ap.add_argument("--sides", default="")
    a = ap.parse_args()
    R = {}
    for p in glob.glob(os.path.join(a.dir, f"*.[AB]{a.tag}.json")):
        m = re.match(r"(\d+\.\w+\.[AB])" + re.escape(a.tag) + r"\.json$", os.path.basename(p))
        if m and (not a.sides or m.group(1) in a.sides.split(",")):
            R[m.group(1)] = json.load(open(p))
    if not R:
        raise SystemExit("no results")
    part = next(iter(R.values())).get("part", "full")
    c = lambda st, nm, k="Jx": st["cand"].get(nm, {}).get(k)
    print(f"POPULATION TARGET part = {part}; pop_delta = {next(iter(R.values()))['pop_delta']}; sides {len(R)}\n")
    table(R, "TABLE Q1. Jx (cross form, against the population) of the deployed-convention candidates.",
          ["diag", "pol_fresh", "pol_dep", "pol_ckpt", "ex256_l1", "ex256_ls", "dense", "dense_dep", "dns-pol", "dep:d-p"],
          lambda st, col: {"diag": c(st, "diag"), "pol_fresh": c(st, "polon_fresh"), "pol_dep": c(st, "polon_dep"),
                           "pol_ckpt": c(st, "polon_ckpt"), "ex256_l1": c(st, "ex0.99_l1"),
                           "ex256_ls": c(st, "ex0.99_ls"), "dense": c(st, "dense0.99"), "dense_dep": c(st, "dense_dep"),
                           "dns-pol": (c(st, "dense0.99") or 0) - (c(st, "polon_fresh") or 0),
                           "dep:d-p": (c(st, "dense_dep") or 0) - (c(st, "polon_dep") or 0)}[col],
          ["pol_fresh / pol_dep: replayed polon refit at t / the fit of the last refresh before t; pol_ckpt: the run's own "
           "state after step t; ex256: exact top-256 of the sample EMA (level 1 / its own leftover level); dense: the "
           "dense sample EMA fresh; dense_dep: frozen at the last refresh; dns-pol = dense - pol_fresh, dep:d-p = "
           "dense_dep - pol_dep (negative: dense closer to the population)."])
    table(R, "TABLE Q2. Noise bias: the same candidate against the sample EMA (Js), the population naive (J1: pass 1 "
             "alone, Jbar: mean of the passes) and the cross form (Jx); se of Jx; truth-vs-truth naive floor.",
          ["diag:Js", "diag:Jx", "pol:Js", "pol:J1", "pol:Jbar", "pol:Jx", "pol:se", "dns:Js", "dns:J1", "dns:Jbar",
           "dns:Jx", "dns:se", "floor"],
          lambda st, col: st["floor_naive"] if col == "floor" else c(
              st, {"diag": "diag", "pol": "polon_fresh", "dns": "dense0.99"}[col.split(":")[0]], col.split(":")[1]),
          ["pol = polon_fresh, dns = dense sample EMA (Js of the dense EMA against itself is 0 by construction)."])
    table(R, "TABLE Q3. The dense sample EMA against the population by memory, and zero-lag samples of the population "
             "of n B16 draws (noise only).",
          ["b.98", "b.99", "b.995", "b.998", "own.99", "dep", "smp24", "smp48", "smp96", "smp192", "smp384", "neff.99"],
          lambda st, col: (st["neff_updates"]["0.99"] if col == "neff.99" else c(
              st, {"b.98": "dense0.98", "b.99": "dense0.99", "b.995": "dense0.995", "b.998": "dense0.998",
                   "own.99": "dense_own", "dep": "dense_dep"}.get(col, col))),
          ["b.<β>: dense EMA at decay β per step (stride 2) with the live diagonal; own.99: with its own diagonal; "
           "smp<n>: the truth of n draws at θ_t as the metric, scored on the other pass; neff.99: Kish effective number "
           "of sketch updates (each one B16 step) of the β = 0.99 EMA at t."])
    table(R, "TABLE Q4a. Within diagonal + rank 256 of the sample EMA (β = 0.99): rank and level.",
          ["k32_ls", "k64_ls", "k128_ls", "k256_ls", "k32_lp", "k64_lp", "k128_lp", "k256_lp", "k256_l1", "z_ls",
           "z_lp"],
          lambda st, col: (c(st, "ex0.99_ls", "z") if col == "z_ls" else c(st, "ex0.99_lp", "z") if col == "z_lp" else
                           c(st, "ex0.99_" + col.replace("k256_", "") if col.startswith("k256") else "ex0.99_" + col)),
          ["k<k'>_ls: exact top-k' of the sample EMA, complement at the sample leftover level z = S2/S1; _lp: at the "
           "best population level; _l1: level 1; z_ls / z_lp: the two levels at k' = 256."])
    table(R, "TABLE Q4b. Shrinking the top-256 weights toward the level (λ -> z + s(λ - z), level z) and memory of the "
             "exact top-256 (level: own sample leftover).",
          ["s.25", "s.5", "s.75", "s1", "s1.5", "s2", "ex.98", "ex.99", "ex.995", "ex.998", "exlp.995", "exlp.998"],
          lambda st, col: c(st, {"s.25": "ex0.99_shr0.25", "s.5": "ex0.99_shr0.5", "s.75": "ex0.99_shr0.75",
                                 "s1": "ex0.99_ls", "s1.5": "ex0.99_shr1.5", "s2": "ex0.99_shr2", "ex.98": "ex0.98_ls",
                                 "ex.99": "ex0.99_ls", "ex.995": "ex0.995_ls", "ex.998": "ex0.998_ls",
                                 "exlp.995": "ex0.995_lp", "exlp.998": "ex0.998_lp"}[col]), [])
    table(R, "TABLE Q4c. Polon's own fit (fresh): population level, shrink K -> 1 + s(K - 1), truncation.",
          ["as_is", "poplvl", "w", "s.25", "s.5", "s.75", "s1.5", "s2", "k32", "k64", "k128"],
          lambda st, col: (c(st, "polon_fresh_poplvl", "w") if col == "w" else c(
              st, {"as_is": "polon_fresh", "poplvl": "polon_fresh_poplvl", "s.25": "polon_fresh_shr0.25",
                   "s.5": "polon_fresh_shr0.5", "s.75": "polon_fresh_shr0.75", "s1.5": "polon_fresh_shr1.5",
                   "s2": "polon_fresh_shr2", "k32": "polon_fresh_k32", "k64": "polon_fresh_k64",
                   "k128": "polon_fresh_k128"}[col])), ["w: the best population level of the complement (1 / z)."])
    if part == "full":
        table(R, "TABLE E. Oracles built from one truth pass and scored on the other (cross form).",
              ["orc_diag", "k64_ls", "k128_ls", "k256_ls", "k256_lp", "k256_l1", "pol_fresh", "dense"],
              lambda st, col: c(st, {"orc_diag": "orc_diag", "k64_ls": "orc_k64_ls", "k128_ls": "orc_k128_ls",
                                     "k256_ls": "orc_k256_ls", "k256_lp": "orc_k256_lp", "k256_l1": "orc_k256_l1",
                                     "pol_fresh": "polon_fresh", "dense": "dense0.99"}[col]),
              ["orc_diag: the population's own diagonal alone; k<k>: exact top-k of the population at polon's diagonal, "
               "complement at the builder's leftover level (_ls), the best level on the scoring pass (_lp), 1 (_l1)."])
        table(R, "TABLE S (second statistic). 1 - cos in the T* inner product between the step direction under a metric "
                 "and under T* (T* step built from one pass, inner products from the other), checkpoint momentum.",
              ["diag", "polon_fresh", "polon_dep", "dense0.99", "dense_dep", "truth_vs_truth"],
              lambda st, col: (st.get("step_stat") or {}).get(col), [])
    print("META per side and step: truth draws per block, clip draws, median gnorm, D_t vs checkpoint diagonal, "
          "corr(log D_t, log diag T*), τ_pop / τ_ema")
    for side in sorted(R, key=key):
        for st in R[side]["steps"]:
            m = st["meta"]
            print(f"{side:>15} {st['step']:>4} | N {m['N_block']} clip {m['clip_draws']} gnorm {m['gnorm_median']:.3f} "
                  f"| Dt_vs_ckpt {st['Dt_vs_ckpt']:.1e} | diag_logcorr {st['diag_logcorr']:.3f} | "
                  f"tau_pop/tau_ema {st['tau_pop'] / st['tau_ema']:.3f} | dep fit {st['dep_fit_step']}")


if __name__ == "__main__":
    main()

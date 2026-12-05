"""Horizon summary for batched-runner sweeps (sweep C): the tables of scripts/toy/lora_teacher_ce_horizon_summary.py
(reused unchanged: tuned KL per (opt, B, N), tuned gaps, lr exponents, equal-lr survival) plus per adjacent N pair
the slope s = ln(L(N2)/L(N1)) / ln(N2/N1) at each N's tuned lr, and the token speedups of nys over polora and over
dimuon with the definition of results/alignment/scorecard.md row 10:
    sp(nys over ref; N) = exp( ln(L_ref(N) / L_nys(N)) / |α_ref(N)| ),
    α_ref(N) = slope of the ref arm from N to the next N (from the previous N to N at the largest N).

    PYTHONPATH=scripts/toy python scripts/toy/lora_teacher_ce_horizon_v2_summary.py "<header line>" \
        src=<runs.jsonl>[+<runs2.jsonl>][@m=128,a=2,beta=0.5] ...
"""
import math
import sys

import collections
import json

import lora_teacher_ce_horizon_summary as base


def load(specs):
    """src=path1+path2[@m=128,a=2,beta=0.5]: rows of the listed files whose m / knobs match the filter, rows with a
    beta1 other than 0.9 (the default) dropped, seeds 0-2 only (the horizon summary's tune uses 3 seeds)."""
    R = collections.defaultdict(lambda: collections.defaultdict(dict))
    for spec in specs:
        src, rest = spec.split("=", 1)
        paths, _, filt = rest.partition("@")
        want = {k: float(v) for k, v in (kv.split("=") for kv in filt.split(","))} if filt else {}
        for path in paths.split("+"):
            for line in open(path):
                d = json.loads(line)
                kn = d.get("knobs")
                if kn is None or d.get("beta1", 0.9) != 0.9 or d["seed"] not in (0, 1, 2) or d["opt"] not in base.OPTS:
                    continue
                if any((d["m"] if k == "m" else kn[k]) != v for k, v in want.items()):
                    continue
                R[(src, kn["N"], d["opt"], d["B"])][d["lr"]][d["seed"]] = d
    return R


def at(row, frac):
    """KL after round(frac T) steps; batched-runner curve points are (t, KL, lr_t)."""
    return {r[0]: r[1] for r in row["curve"]}[int(round(row["T"] * frac))]


def main():
    head, specs = sys.argv[1], sys.argv[2:]
    print(head)
    sys.argv = [sys.argv[0]] + specs
    base.load, base.at = load, at
    base.main()
    R = load(specs)
    best = {k: base.tune(v) for k, v in R.items()}
    srcs = sorted({k[0] for k in R})
    print("\n# slope s = ln(L(N2)/L(N1))/ln(N2/N1) between adjacent N, each N at its own tuned lr (3-seed mean);"
          " * = an endpoint's lr* unbracketed")
    for src in srcs:
        Ns = sorted({k[1] for k in R if k[0] == src})
        for B in (16, 128):
            for o in ("dimuon", "polora", "nys"):
                parts = []
                for N1, N2 in zip(Ns, Ns[1:]):
                    t1, t2 = best.get((src, N1, o, B)), best.get((src, N2, o, B))
                    if t1 and t2:
                        s = math.log(t2["loss"] / t1["loss"]) / math.log(N2 / N1)
                        parts.append(f"{N1 // 1000}k->{N2 // 1000}k {s:+.3f}{'' if t1['interior'] and t2['interior'] else '*'}")
                print(f"{src:6s} B={B:3d} {o:6s} " + "  ".join(parts))
    print("\n# token speedup of nys over ref per N: exp(ln(L_ref/L_nys)/|alpha_ref|), alpha_ref = ref slope N -> next N"
          " (previous -> N at the largest N); * = any of the three tuned points unbracketed")
    for src in srcs:
        Ns = sorted({k[1] for k in R if k[0] == src})
        for B in (16, 128):
            for ref in ("polora", "dimuon"):
                parts = []
                for i, N in enumerate(Ns):
                    j = i + 1 if i + 1 < len(Ns) else i - 1
                    if j < 0:
                        continue
                    tn, tr, tr2 = best.get((src, N, "nys", B)), best.get((src, N, ref, B)), best.get((src, Ns[j], ref, B))
                    if not (tn and tr and tr2):
                        continue
                    al = math.log(tr2["loss"] / tr["loss"]) / math.log(Ns[j] / N)
                    sp = math.exp(math.log(tr["loss"] / tn["loss"]) / abs(al))
                    br = tn["interior"] and tr["interior"] and tr2["interior"]
                    parts.append(f"N={N // 1000}k {sp:.3f}{'' if br else '*'}")
                print(f"{src:6s} B={B:3d} nys/{ref:6s} " + "  ".join(parts))


if __name__ == "__main__":
    main()

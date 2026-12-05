"""Compiled-vs-eager readout for the CE LoRA toy's optimizer step (lora_playground/step_compile.py).

Equivalence: the 90-cell m32 grid run twice by scripts/toy/lora_teacher_ce_batched.py, --no-step_compile (eager) and
--step_compile (compiled). Per cell dKL = final_compiled - final_eager; sd = the eager seed sd of final KL over the
cell's (opt, B, lr) seed triple; ratio = |dKL| / sd. Written to results/step_compile/equivalence.json.

    python scripts/toy/step_compile_readout.py <eager_runs.jsonl> <compiled_runs.jsonl> <out.json>
"""
import json
import statistics as st
import sys
from collections import defaultdict


def load(path):
    return {(r["opt"], r["B"], r["m"], r["lr"], r["seed"]): r for r in map(json.loads, open(path))}


def main(eager_path, comp_path, out):
    E, Cp = load(eager_path), load(comp_path)
    assert set(E) == set(Cp), "the two grids hold different cells"
    finals = defaultdict(list)
    for k, r in E.items():
        if r["final"] is not None:
            finals[k[:4]].append(r["final"])
    sd = {k: st.stdev(v) for k, v in finals.items() if len(v) >= 2}
    rows = []
    for k in sorted(E):
        e, c = E[k], Cp[k]
        row = dict(opt=k[0], B=k[1], m=k[2], lr=k[3], seed=k[4], final_eager=e["final"], final_compiled=c["final"],
                   compiled_mode=c.get("step_compiled"), eager_mode=e.get("step_compiled"))
        if e["final"] is not None and c["final"] is not None:
            row["dKL"] = c["final"] - e["final"]
            row["seed_sd"] = sd.get(k[:4])
            row["ratio"] = abs(row["dKL"]) / row["seed_sd"] if row["seed_sd"] else None
        rows.append(row)
    per_opt = {}
    for o in sorted({r["opt"] for r in rows}):
        rs = [r for r in rows if r["opt"] == o and r.get("ratio") is not None]
        per_opt[o] = dict(cells=len([r for r in rows if r["opt"] == o]), compared=len(rs),
                          ratio_median=st.median(r["ratio"] for r in rs),
                          ratio_max=max(r["ratio"] for r in rs),
                          absdKL_max=max(abs(r["dKL"]) for r in rs),
                          diverged_eager=sum(r["final_eager"] is None for r in rows if r["opt"] == o),
                          diverged_compiled=sum(r["final_compiled"] is None for r in rows if r["opt"] == o))
    res = dict(eager_runs=eager_path, compiled_runs=comp_path, per_opt=per_opt, cells=rows)
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(per_opt, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])

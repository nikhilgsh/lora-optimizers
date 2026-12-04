"""Tables from score.jsonl: max / median of e over sides, per (d, arm, ref, step)."""
import json, statistics as st, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
cells = {}
for r in rows:
    cells.setdefault((r["d"], r["arm"], r["ref"], r["step"]), []).append(r["err"])
for d, steps in ((512, (20, 40, 60, 80, 160, 240)), (8192, (20, 40, 60, 80))):
    print(f"== d={d}  e = ||aY - Y_ref|| / ||Y_ref||, max / median over sides; steps {steps}")
    for arm, ref in (("known_answer_deployed_vs_explicit", "explicit"), ("cand_bf16", "cand_fp32"), ("cand_int8", "cand_fp32"),
                     ("cand_int4sr", "cand_fp32"), ("cand_fp32", "dense"), ("cand_bf16", "dense"), ("cand_int8", "dense"),
                     ("cand_int4sr", "dense"), ("fa_fp32", "dense"), ("cand_fp32", "fa_fp32")):
        c = [f"{max(v):.3g} / {st.median(v):.3g}" if (v := cells.get((d, arm, ref, t))) else "-" for t in steps]
        print(f"{arm} vs {ref} | " + " | ".join(c))

"""Power-law fit in rank of the per-direction structure of progress P and floor D (results/real_river/perdir/r{r}_{P,D}_b*.json),
with S-bar at the lower rate from each run's phase-1 log. Prints per rank and the log-log slope (exponent) of each quantity."""
import glob, json, statistics as st, numpy as np
SLOG = {16: "logs/e9_drained_adapters_qwen05/run_info/logs/log_0.out.resume_0", 256: "logs/e9_drained_adapters_qwen05/run_info/logs/log_2.out.resume_0",
        32: "logs/e9b_drained_adapters_qwen05_r32r64/run_info/logs/log_0.out", 64: "logs/e9b_drained_adapters_qwen05_r32r64/run_info/logs/log_2.out",
        128: "logs/e9b_drained_adapters_qwen05_r128/run_info/logs/log_0.out"}
def sbar(f):
    cands = sorted(glob.glob(f + "*")); ms = []
    for c in cands:
        for line in open(c):
            if line.startswith("{") and '"merged_step"' in line:
                d = json.loads(line)
                if d.get("merged_tangent_over_lr") and d["step"] <= 2000: ms.append(d["lr"] * st.median(d["merged_tangent_over_lr"]))
        if ms: break
    return float(np.mean(ms))
rows = {}
for r in (16, 32, 64, 128, 256):
    rec = {"S": sbar(SLOG[r])}
    for X in ("P", "D"):
        parts = [json.load(open(f))[str(r)][X] for f in sorted(glob.glob(f"results/real_river/perdir/r{r}_{X}_b*.json"))]
        p = parts[0]; kw = sum(q["k_within"] for q in parts)
        rec[X] = dict(neff=p["n_eff_median"], fro=p["fro"], nuc=p["nuclear"], dL=p["L_full"], per_nuc=p["L_full"] / p["nuclear"], k=p["k_full"], cross=(p["k_full"] - kw) / p["k_full"])
    rows[r] = rec
R = np.array(sorted(rows)); lr_ = np.log(R)
def slope(v): return np.polyfit(lr_, np.log(np.abs(v)), 1)[0]
cols = [("n_eff P", lambda x: x["P"]["neff"]), ("n_eff D", lambda x: x["D"]["neff"]), ("|P|_F/S", lambda x: x["P"]["fro"] / x["S"]),
        ("|D|_F/S", lambda x: x["D"]["fro"] / x["S"]), ("gain/|P|_*", lambda x: -x["P"]["per_nuc"]), ("floor/|D|_*", lambda x: x["D"]["per_nuc"]),
        ("k_P", lambda x: x["P"]["k"]), ("k_D", lambda x: x["D"]["k"]), ("S", lambda x: x["S"])]
print("rank  " + "  ".join(f"{c:>11s}" for c, _ in cols))
for r in R: print(f"{r:<5d} " + "  ".join(f"{f(rows[r]):11.4g}" for _, f in cols))
print("slope " + "  ".join(f"{slope([f(rows[r]) for r in R]):11.2f}" for _, f in cols))
print("cross-block share D: " + " ".join(f"{rows[r]['D']['cross']:.2f}" for r in R) + " | P: " + " ".join(f"{rows[r]['P']['cross']:.2f}" for r in R))
json.dump({int(k): v for k, v in rows.items()}, open("results/real_river/perdir_powerlaw.json", "w"), indent=1)

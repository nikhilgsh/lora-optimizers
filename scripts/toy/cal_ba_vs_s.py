"""Readout for the calibrated mse_lora_toy (results/toy/cal/F*.json): per seed and horizon, the r256/r16 ratios of
S* and ||BA||* and c = ||BA||*/S*, plus r1. Writes results/toy/cal/summary_ba_vs_s.json."""
import glob, json, os
import numpy as np

D = os.path.join(os.path.dirname(__file__), "../../results/toy/cal")
rows = []
for f in sorted(glob.glob(f"{D}/F[013]_*.json")):
    j = json.load(open(f)); res = j["res"]
    for T in sorted({int(t) for r in res for t in res[r]}):
        g = lambda r, k: res[str(r)][str(T)][k]
        row = {"file": os.path.basename(f), "seed": j["args"]["seed"], "T": T}
        for r in (1, 16, 256, 512):
            if str(r) in res:
                row[f"S_{r}"], row[f"BA_{r}"] = g(r, "S_star"), g(r, "BA_star")
                row[f"c_{r}"] = row[f"BA_{r}"] / row[f"S_{r}"]
        row["S_ratio"] = row["S_256"] / row["S_16"]; row["BA_ratio"] = row["BA_256"] / row["BA_16"]
        row["c_ratio"] = row["c_256"] / row["c_16"]
        rows.append(row)
        print(f"{row['file']:<22} T{T:<5} S256/S16 {row['S_ratio']:.2f}  BA256/BA16 {row['BA_ratio']:.2f}  c256/c16 {row['c_ratio']:.3f}"
              f"  | S1/S16 {row.get('S_1', np.nan) / row['S_16']:.2f} BA1/BA16 {row.get('BA_1', np.nan) / row['BA_16']:.2f}")
for T in (1000, 2000):
    sel = [r for r in rows if r["T"] == T]
    lr = lambda k: np.log([r[k] for r in sel])
    print(f"T{T} over {len(sel)} seeds: geo-mean S ratio {np.exp(lr('S_ratio').mean()):.2f} (log-sd {lr('S_ratio').std(ddof=1):.2f}),"
          f" BA ratio {np.exp(lr('BA_ratio').mean()):.2f} (log-sd {lr('BA_ratio').std(ddof=1):.2f}),"
          f" c ratio {np.exp(lr('c_ratio').mean()):.3f} (log-sd {lr('c_ratio').std(ddof=1):.3f})")
json.dump(rows, open(f"{D}/summary_ba_vs_s.json", "w"), indent=1)

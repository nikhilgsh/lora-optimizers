"""Compare the tangent-space gradient statistics of scripts/analysis/tangent_noise_spectrum.py with the measured
noise floor and progress of the drain sweeps (logs/e9*_drained_adapters_qwen05*).

Measured, per run, from its training log:
  S      mean of lr * merged_tangent_over_lr_median over steps 1000..2000 (step length in merged-weight space)
  F      eval loss at step 2000 minus eval loss after the 500-step drain at lr/10 (noise floor)
  beta   (drained loss at the lower rate - drained loss at the upper rate) / ln(S_hi / S_lo), per rank
Predicted from the tangent statistics, in the normalized-momentum-step model of
docs/notes/shared_step_size_central_flow.md section 4 (s_m = (1-beta1)/(1+beta1), T = horizon):
  ell      = S / sqrt(s_m * sigma2 + signal2)          effective learning rate
  lam_T    = 1 / (2 * ell * T)                         curvature resolved by the horizon
  w_res    = share of the noise's Lanczos weight on Ritz values above lam_T
  F_pred   = ell * sigma2 * w_res / 4
  beta_pred = T * ell * signal2
Usage: python scripts/analysis/tangent_noise_table.py [--suffix hi] [--out results/tangent_noise/table.json]"""
import argparse
import glob
import json
import math
import statistics as st


def drain_runs():
    """{(rank, lr): dict(S, L_pre, L_drained)} merged over the phase-1 and drain logs of each task."""
    runs = {}
    # e9 / e9b: two rates per rank; results/qwen_drain3: a third rate per rank, twice the upper one (same task script)
    for f in sorted(glob.glob("logs/e9*_drained_adapters_qwen05*/run_info/logs/log_*.out*") + glob.glob("results/qwen_drain3/r*.out")):
        S, ev, cfg = [], {}, None
        for line in open(f):
            if not line.startswith("{"):
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = e.get("event")
            if t == "config" and cfg is None:
                cfg = e
            elif t == "eval" and "eval_loss" in e:
                ev[e["step"]] = e["eval_loss"]
            elif t == "merged_step" and 1000 <= e.get("step", 0) <= 2000:
                S.append(e["lr"] * e["merged_tangent_over_lr_median"])
        if cfg is None:
            continue
        task = (f.split("/")[1], f.split("/")[-1].split(".")[0])      # (group, log_i): both phases share it
        r = runs.setdefault(task, {"rank": cfg["lora_r"]})
        if S:
            r["S"], r["lr"] = st.mean(S), cfg["lr"]
        if 2000 in ev:
            r["L_pre"] = ev[2000]
        if 2500 in ev:
            r["L_drained"] = ev[2500]
    out = {}
    for r in runs.values():
        if {"S", "L_pre", "L_drained"} <= set(r):
            out[(r["rank"], r["lr"])] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="hi", help="results/tangent_noise/r<rank>_<suffix>.json; hi = upper rate of each pair")
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--out", default="results/tangent_noise/table.json")
    a = ap.parse_args()
    s_m = (1 - a.beta1) / (1 + a.beta1)
    runs = drain_runs()
    ranks = sorted({k[0] for k in runs})
    rows = []
    for rk in ranks:
        lo, hi = sorted((v for k, v in runs.items() if k[0] == rk), key=lambda v: v["lr"])[:2]
        beta = (lo["L_drained"] - hi["L_drained"]) / math.log(hi["S"] / lo["S"])
        row = dict(rank=rk, S_lo=lo["S"], S_hi=hi["S"], F_lo=lo["L_pre"] - lo["L_drained"], F_hi=hi["L_pre"] - hi["L_drained"], beta=beta)
        row["nu"] = math.log(row["F_hi"] / row["F_lo"]) / math.log(hi["S"] / lo["S"])
        row["phi"] = 0.5 * (row["F_lo"] / lo["S"] + row["F_hi"] / hi["S"])
        row["S_star_nu1"] = beta / row["phi"]
        run = hi if a.suffix == "hi" else lo
        S, F = run["S"], run["L_pre"] - run["L_drained"]
        try:
            d = json.load(open(f"results/tangent_noise/r{rk}_{a.suffix}.json"))
        except FileNotFoundError:
            rows.append(row)
            continue
        sigma2, signal2 = d["sigma2"], d["signal2"]
        if "gram" in d:
            g = d["gram"]; n = len(g)
            off = [g[i][j] for i in range(n) for j in range(n) if i != j]
            signal2 = st.mean(off)
            jk = []
            for o in range(n):
                jk.append(st.mean(g[i][j] for i in range(n) for j in range(n) if i != j and o not in (i, j)))
            row["signal2_se"] = math.sqrt((n - 1) / n * sum((x - st.mean(jk)) ** 2 for x in jk))
        ell = S / math.sqrt(s_m * sigma2 + max(signal2, 0.0))
        lam_T = 1 / (2 * ell * a.T)
        nz = [v for k, v in d["lanczos"].items() if k.startswith("noise")]
        w_res = st.mean(sum(w for x, w in zip(L["ritz"], L["weight"]) if x > lam_T) for L in nz)
        lam_C = st.mean(L["alpha"][0] for L in nz)
        lam_max = max(max(L["ritz"]) for L in d["lanczos"].values())
        row.update(sigma2=sigma2, signal2=signal2, snr2=signal2 / sigma2, ell=ell, lam_T=lam_T, w_res=w_res,
                   lam_C=lam_C, lam_signal=d["lanczos"]["signal"]["alpha"][0], lam_max=lam_max, ell_lam_max=ell * lam_max,
                   F_meas=F, F_pred=ell * sigma2 * w_res / 4, beta_pred=a.T * ell * signal2,
                   tangent_dim=d["tangent_dim"], hvp_check=d["hvp_check"])
        rows.append(row)

    def show(cols, fmt):
        print(" ".join(f"{c:>11s}" for c in cols))
        for r in rows:
            print(" ".join(f"{format(r[c], f) if c in r else '-':>11s}" for c, f in zip(cols, fmt)))
        print()
    show(["rank", "S_lo", "S_hi", "F_lo", "F_hi", "nu", "phi", "beta", "S_star_nu1"],
         ["d", ".5f", ".5f", ".5f", ".5f", ".2f", ".3f", ".5f", ".4f"])
    show(["rank", "sigma2", "signal2", "signal2_se", "snr2", "lam_C", "lam_signal", "lam_max", "w_res"],
         ["d", ".4g", ".3g", ".2g", ".3g", ".3g", ".3g", ".3g", ".3f"])
    show(["rank", "ell", "lam_T", "ell_lam_max", "F_meas", "F_pred", "beta", "beta_pred"],
         ["d", ".4g", ".3g", ".3g", ".5f", ".5f", ".5f", ".5f"])
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

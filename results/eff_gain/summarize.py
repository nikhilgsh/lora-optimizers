"""Summarize results/eff_gain/raw/*.json: per (arm, step, δ) medians over pairs of u, ‖Δ‖, ε per side, per module type,
and the ratio ε(δ=1e-8)/ε(δ=1e-4) at matched state (same checkpoint, δ swapped) and on own states (d8 own / polon own).
Ratios are per pair, then the median over pairs.
Usage: python results/eff_gain/summarize.py [--out results/eff_gain/summary.json]
"""
import argparse
import glob
import json
import re
import statistics as st

RAW = "/mnt/home/nghosh/lora/results/eff_gain/raw"


def load():
    out = {}
    for p in sorted(glob.glob(f"{RAW}/*.json")):
        d = json.load(open(p))
        per = {}
        for c in d["calls"]:
            for j, i in enumerate(c["idxs"]):
                per[d["names"][i]] = {k: c[k][j] for k in ("uA", "uB", "dA", "dB", "s", "hit", "merged")}
                per[d["names"][i]]["lr"] = c["lr"]
        out[(d["arm"], d["ckpt_step"], d["delta"])] = per
    return out


def mtype(name):
    m = re.search(r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)", name)
    return m.group(1) if m else "other"


def med(xs):
    return st.median(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/mnt/home/nghosh/lora/results/eff_gain/summary.json")
    a = ap.parse_args()
    D = load()
    rows = []
    for (arm, step, delta), per in sorted(D.items()):
        names = sorted(per)
        lr = per[names[0]]["lr"]
        r = {"arm": arm, "step": step, "delta": delta, "lr": lr, "n": len(names),
             "floor_hits": sum(bool(per[n]["hit"]) for n in names),
             "merged_over_lr_med": med([per[n]["merged"] / lr for n in names])}
        for side in "AB":
            r[f"u{side}"] = med([per[n][f"u{side}"] for n in names])
            r[f"d{side}"] = med([per[n][f"d{side}"] for n in names])
            r[f"eps{side}"] = med([per[n][f"d{side}"] / per[n][f"u{side}"] for n in names])
            r[f"eps{side}_over_lr"] = r[f"eps{side}"] / lr
        rows.append(r)
    print(f"{'arm':6}{'step':>6}{'δ':>8}{'lr':>9}{'‖u_A‖':>10}{'‖ΔA‖':>10}{'ε_A':>10}{'ε_A/lr':>9}"
          f"{'‖u_B‖':>10}{'‖ΔB‖':>10}{'ε_B':>10}{'ε_B/lr':>9}{'hits':>6}")
    for r in rows:
        print(f"{r['arm']:6}{r['step']:>6}{r['delta']:>8.0e}{r['lr']:>9.4f}{r['uA']:>10.3g}{r['dA']:>10.3g}"
              f"{r['epsA']:>10.3g}{r['epsA_over_lr']:>9.3g}{r['uB']:>10.3g}{r['dB']:>10.3g}{r['epsB']:>10.3g}"
              f"{r['epsB_over_lr']:>9.3g}{r['floor_hits']:>6}")

    def ratio(k8, k4):
        if k8 not in D or k4 not in D:
            return None
        p8, p4 = D[k8], D[k4]
        names = sorted(set(p8) & set(p4))
        res = {}
        for side in "AB":
            rr = {n: (p8[n][f"d{side}"] / p8[n][f"u{side}"]) / (p4[n][f"d{side}"] / p4[n][f"u{side}"]) for n in names}
            res[side] = med(list(rr.values()))
            for t in sorted({mtype(n) for n in names}):
                res[f"{side}.{t}"] = med([v for n, v in rr.items() if mtype(n) == t])
        return res

    ratios = []
    steps = sorted({k[1] for k in D})
    for step in steps:
        ratios.append({"step": step, "kind": "matched_polon_state",
                       "r": ratio(("polon", step, 1e-8), ("polon", step, 1e-4))})
        ratios.append({"step": step, "kind": "matched_d8_state",
                       "r": ratio(("d8", step, 1e-8), ("d8", step, 1e-4))})
        ratios.append({"step": step, "kind": "own_states",
                       "r": ratio(("d8", step, 1e-8), ("polon", step, 1e-4))})
    print("\nratio ρ = ε(δ=1e-8)/ε(δ=1e-4), per pair then median; per module type")
    types = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    for side in "AB":
        print(f"\nside {side}: {'kind':22}{'step':>6}{'all':>8}" + "".join(f"{t[:6]:>8}" for t in types))
        for x in ratios:
            if x["r"] is None:
                continue
            print(f"{'':8}{x['kind']:22}{x['step']:>6}{x['r'][side]:>8.3f}"
                  + "".join(f"{x['r'].get(side + '.' + t, float('nan')):>8.3f}" for t in types))
    json.dump({"rows": rows, "ratios": ratios}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

"""Gather every loss-vs-step-size grid behind the rank invariance of S* into one JSON.

S(t) = median over adapted matrices of ||B dA + dB A||_F; Sbar = mean of S(t) over logged steps.
Per family (model, optimizer, schedule, batch, horizon, how S is set) and rank: the runs (eta, Sbar, final eval
loss), the optimum in eta and in Sbar (vertex of a quadratic in log x through the k runs nearest the minimum),
and the zero-shot transfer regret: loss at the target rank when it uses the source rank's optimum, minus the
target's own optimum, both read off the target's quadratic.

    python scripts/analysis/sstar_evidence.py   # -> results/sstar_evidence/evidence.json
"""
from __future__ import annotations

import json
import os

import numpy as np

from lora_playground import sstar_collapse as sc
from lora_playground import sstar_powerlaw as sp
from ml_utils.rootdir import setup_root

ROOT = setup_root(__file__)
OUT = os.path.join(ROOT, "results/sstar_evidence/evidence.json")
DIVERGED = 0.6  # final eval loss above this is a diverged run; base-model loss on this data is ~0.5


def local_quad(x, L, k):
    """Quadratic in ln x through the k runs nearest the minimum; returns (vertex, f)."""
    x, L = np.asarray(x, float), np.asarray(L, float)
    i = int(np.argmin(L))
    lo = max(0, min(i - k // 2, len(L) - k))
    j = slice(lo, lo + k)
    c = np.polyfit(np.log(x[j]), L[j], 2)
    f = lambda v: float(np.polyval(c, np.log(v)))
    interior = bool(0 < i < len(L) - 1 and c[0] > 0)
    return (float(np.exp(-c[1] / (2 * c[0]))) if interior else None), f, interior


def family(name, desc, s_set, ranks, k=3):
    """ranks: {r: [(eta or None, Sbar, loss), ...]} sorted by Sbar."""
    out = {"name": name, "desc": desc, "S_set_directly": s_set, "k": k, "ranks": {}}
    fits = {}
    for r, rows in sorted(ranks.items()):
        rows = sorted([w for w in rows if w[2] < DIVERGED], key=lambda w: w[1])
        S = [w[1] for w in rows]; L = [w[2] for w in rows]
        Ss, fS, okS = local_quad(S, L, k)
        e = {"Sbar": S, "loss": L, "Sstar": Ss, "Sstar_interior": okS, "n": len(rows)}
        if rows[0][0] is not None:
            eta = [w[0] for w in rows]
            o = np.argsort(eta)
            es, fe, oke = local_quad(np.array(eta)[o], np.array(L)[o], k)
            e.update(eta=eta, eta_star=es, eta_star_interior=oke)
            fits[r] = (Ss, fS, es, fe)
        else:
            fits[r] = (Ss, fS, None, None)
        out["ranks"][str(r)] = e
    reg = []
    for a in fits:
        for b in fits:
            if a == b or fits[a][0] is None or fits[b][0] is None:
                continue
            row = {"source": a, "target": b,
                   "regret_S": fits[b][1](fits[a][0]) - fits[b][1](fits[b][0])}
            eb = out["ranks"][str(b)]
            row["extrapolated_S"] = not (min(eb["Sbar"]) <= fits[a][0] <= max(eb["Sbar"]))
            if fits[a][2] is not None and fits[b][2] is not None:
                row["regret_eta"] = fits[b][3](fits[a][2]) - fits[b][3](fits[b][2])
                row["extrapolated_eta"] = not (min(eb["eta"]) <= fits[a][2] <= max(eb["eta"]))
            reg.append(row)
    out["transfer"] = reg
    return out


def main():
    fams = []
    # Llama, PoLoRA, constant eta, 9000 steps, batch 16 (ga 4)
    g = sc.load_grid()
    rk = {}
    for (r, lr), run in g.items():
        rk.setdefault(r, []).append((lr, sc.s_bar(run, 9000), run["eval"][9000]))
    fams.append(family("llama_polora_const_9000", "Llama-3.2-1B, PoLoRA, constant learning rate, 9000 steps, batch 16",
                       False, rk))
    # Llama, PoLoRA, S set directly (constant), 2000 steps
    og = sp.observed_grid(ROOT)
    fams.append(family("llama_polora_Sset_2000", "Llama-3.2-1B, PoLoRA, S held constant by rescaling each step, 2000 steps, batch 16",
                       True, {r: [(None, float(s), float(l)) for s, l in zip(S, L)] for r, (S, L) in og.items()}, k=5))
    # Qwen dense grid, 2000 steps
    q = json.load(open(os.path.join(ROOT, "results/e15/sstar_readout.json")))
    fams.append(family("qwen_polora_const_2000", "Qwen2.5-0.5B, PoLoRA, constant learning rate, 2000 steps, batch 16",
                       False, {int(r): list(zip(q[r]["lr"], q[r]["Sbar"], q[r]["L_pre"]["loss"])) for r in ("16", "256")}, k=5))
    # Optimizer / schedule / batch grids of shared_step_size.md §1.1
    tab = json.load(open(os.path.join(ROOT, "results/shared_step_size/table.json")))
    labels = {("kl-diag-polar-lora", "cosine", 4): "Llama-3.2-1B, PoLoRA, cosine decay, 9000 steps, batch 16",
              ("kl-diag-polar-lora", "constant", 1): "Llama-3.2-1B, PoLoRA, constant learning rate, 9000 steps, batch 4",
              ("dimuon-lora", "constant", 4): "Llama-3.2-1B, Dimuon, constant learning rate, 9000 steps, batch 16",
              ("dimuon-lora", "cosine", 4): "Llama-3.2-1B, Dimuon, cosine decay, 9000 steps, batch 16",
              ("adamw", "constant", 4): "Llama-3.2-1B, AdamW, constant learning rate, 9000 steps, batch 16",
              ("adamw", "cosine", 4): "Llama-3.2-1B, AdamW, cosine decay, 9000 steps, batch 16"}
    groups = {}
    for e in tab:
        key = (e["optimizer"], e["sched"], e["ga"])
        if key in labels and e["n_lr"] >= 3:
            groups.setdefault(key, {})[e["r"]] = [(w["lr"], w["Sbar"], w["loss"]) for w in e["runs"]]
    for key, rk in groups.items():
        fams.append(family("llama_%s_%s_ga%d" % key, labels[key], False, rk))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump({"families": fams}, open(OUT, "w"), indent=1)
    for f in fams:
        print(f["name"], {r: (e["n"], e["Sstar"] and round(e["Sstar"], 4), e.get("eta_star") and round(e["eta_star"], 5))
                          for r, e in f["ranks"].items()})
        for t in f["transfer"]:
            print("   %s->%s regret_S %.4f regret_eta %s" % (t["source"], t["target"], t["regret_S"],
                                                             "%.4f" % t["regret_eta"] if "regret_eta" in t else "-"))
    n = sum(len(f["ranks"]) for f in fams)
    print("families", len(fams), "rank ladders", n)
    assert len(fams) >= 8, "expected 8 families"


if __name__ == "__main__":
    main()

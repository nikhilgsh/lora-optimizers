"""Step-level error of each d-side metric M against the truth T: the step uses M^-1/2, so measure that operator directly.

Inputs: scripts/diag/dside_kl_fit.py accumulators of one checkpoint (merged data blocks; T = ustat_T, damped T̃ as there)
and, optionally, a short pass saved with --keep_mb (single microbatch factor gradients g_i). Metrics M as dside_kl_fit:
nys (checkpoint's applied metric), nys_D (its diagonal D), diagT, orc256 (structure_kl.lowrank), I.

  operator error  E = T̃^1/4 M^-1/2 T̃^1/4  (I when M ∝ T̃), eigenvalues ε_j > 0 (asserted), at the best scalar scale
                  (log ε centred at its mean):  sd_log = std_j log ε_j,  out2 = fraction of j with |log ε_j − mean| > log 2.
  step agreement  A side (r x d_in):  Δ_M = Ḡ_A M^-1/2,   B side (d_out x r): Δ_M = M^-1/2 Ḡ_B,  Ḡ = B128 mean gradient;
                  cos_M = <Δ_M, Δ_T> / (‖Δ_M‖‖Δ_T‖) (the merged rule fixes ‖Δ‖, so only the direction counts), reported as
                  1 − cos for Ḡ (mean) and the median of 1 − cos over single microbatch gradients g_i (mb), linear;
                  and polar = the recipe direction msign(Ḡ W) W (A; B: W msign(W Ḡ)), W = M^-1/2, against the same with T̃.
All in float64 via eigh.

Usage: python scripts/diag/dside_step_err.py --acc 1125=/a.pt,/b.pt --mb 1125=/m.pt [...] --out_dir results/dside_kl_fit
"""
import argparse
import json
import math
import os
import statistics as st
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # bootstrap: sibling diagnostic helpers
from dside_kl_fit import merge, ustat_T  # noqa: E402
from metric_vs_truth import used_dense  # noqa: E402
from structure_kl import damp, lowrank  # noqa: E402

SHORT = {"q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "o", "gate_proj": "gate", "up_proj": "up",
         "down_proj": "down"}
MET = ("nys", "nys_D", "diagT", "orc256", "I")


def psd_pow(X, p):
    lam, V = torch.linalg.eigh(0.5 * (X + X.T))
    assert lam.min() > 0, f"non-positive eigenvalue {lam.min().item():.3e}"
    return (V * lam.pow(p)) @ V.T


def op_error(T14, W):
    eps = torch.linalg.eigvalsh(0.5 * ((T14 @ W @ T14) + (T14 @ W @ T14).T))
    assert eps.min() > 0, f"non-positive eigenvalue of E {eps.min().item():.3e}"
    le = eps.log()
    le = le - le.mean()
    return dict(sd_log=le.std().item(), out2=(le.abs() > math.log(2)).double().mean().item())


def cos(a, b):
    return ((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-300)).item()


def msign(X):
    U, _, Vt = torch.linalg.svd(X, full_matrices=False)
    return U @ Vt


def side_rows(pay, mb, i, s, dev, k=256):
    meta = pay["meta"]
    M, accum, r, delta = meta["M"], meta["accum"], meta["lora_r"], meta["delta"]
    get = lambda key: pay["acc"][f"{i}|{key}"].to(dev).double()
    H, S = get(f"H{s}0") + get(f"H{s}1"), get(f"S{s}0") + get(f"S{s}1")
    St = S if s == "A" else S.T                   # r x d for ustat_T
    Tt = damp(ustat_T(H, St, M, accum, r), delta)
    D, U, K = (None if x is None else x.to(dev).double() for x in pay["used"][f"{i}|{s}"])
    mets = {"nys": used_dense(D, U, K), "nys_D": torch.diag(D), "diagT": torch.diag(Tt.diagonal()),
            "orc256": lowrank(Tt, k), "I": torch.eye(Tt.shape[0], dtype=Tt.dtype, device=dev)}
    T14, WT = psd_pow(Tt, 0.25), psd_pow(Tt, -0.5)
    Gbar = accum * S / M                          # A: r x d_in, B: d_out x r
    ap = (lambda G, W: G @ W) if s == "A" else (lambda G, W: W @ G)
    pol = (lambda G, W: msign(G @ W) @ W) if s == "A" else (lambda G, W: W @ msign(W @ G))
    gs = None if mb is None else mb[f"{i}|{s}"].to(dev).double()
    out = {}
    for name, Mx in mets.items():
        W = psd_pow(Mx, -0.5)
        row = op_error(T14, W)
        row["1mcos"] = 1 - cos(ap(Gbar, W), ap(Gbar, WT))
        row["1mcos_polar"] = 1 - cos(pol(Gbar, W), pol(Gbar, WT))
        if gs is not None:
            row["1mcos_mb_med"] = st.median([1 - cos(ap(g, W), ap(g, WT)) for g in gs])
        out[name] = row
    return out


def summarize(res, kl, out):
    L = []
    w = L.append
    w("DEFINITIONS (scripts/diag/dside_step_err.py). T̃ = damped truth of dside_kl_fit (summary.txt). The step applies "
      "M^-1/2, so: operator error E = T̃^1/4 M^-1/2 T̃^1/4 at the best scalar scale, sd_log = std of log eig(E) (0 iff "
      "M ∝ T̃), out2 = fraction of eig(E) outside [1/2, 2] after centring; step agreement 1−cos between Δ_M and Δ_T "
      "(A: Ḡ_A M^-1/2, B: M^-1/2 Ḡ_B; merged rule fixes the norm), Ḡ = B128 mean gradient (mean), median over single "
      "microbatch gradients (mb), and the recipe's polar direction msign(ḠW)W (polar). KL = KL(T̃‖M) from summary.txt. "
      "Metrics: nys = Nystrom applied, nys_D = its diagonal, diagT = diag(T̃), orc256 = diag + rank-256 oracle, I.")
    w("")
    w("TABLE S1. Nystrom against diag T̃ by measure: medians over the 14 matrices of a side (layers 3, 11). Each cell "
      "nys / diagT; ratio = nys/diagT.")
    w(f"{'step':>5} {'s':>2} | {'KL':>15} {'ratio':>6} | {'sd_log':>13} {'ratio':>6} | {'out2':>11} | "
      f"{'1-cos mean':>15} {'ratio':>6} | {'1-cos mb':>15} {'ratio':>6} | {'1-cos polar':>15}")
    for step in sorted({x["step"] for x in res}):
        for s in "AB":
            xs = [x for x in res if x["step"] == step and x["side"] == s]
            md = lambda m, q: st.median([x[m][q] for x in xs])
            kx = [kl[(step, x["pair"], s)] for x in xs]
            kn, kd = st.median([k_["kl_nys"] for k_ in kx]), st.median([k_["kl_diagT"] for k_ in kx])
            mbn = md("nys", "1mcos_mb_med") if "1mcos_mb_med" in xs[0]["nys"] else float("nan")
            mbd = md("diagT", "1mcos_mb_med") if "1mcos_mb_med" in xs[0]["nys"] else float("nan")
            w(f"{step:>5} {s:>2} | {kn:7.0f}/{kd:7.0f} {kn / kd:6.3f} | {md('nys','sd_log'):6.3f}/{md('diagT','sd_log'):6.3f} "
              f"{md('nys','sd_log') / md('diagT','sd_log'):6.3f} | {md('nys','out2'):5.3f}/{md('diagT','out2'):5.3f} | "
              f"{md('nys','1mcos'):7.4f}/{md('diagT','1mcos'):7.4f} {md('nys','1mcos') / md('diagT','1mcos'):6.3f} | "
              f"{mbn:7.4f}/{mbd:7.4f} {mbn / mbd:6.3f} | {md('nys','1mcos_polar'):7.4f}/{md('diagT','1mcos_polar'):7.4f}")
    w("")
    w("TABLE S2. All metrics, medians per step x side: sd_log | 1-cos mean | 1-cos mb.")
    w(f"{'step':>5} {'s':>2} | " + " | ".join(f"{m:>23}" for m in MET))
    for step in sorted({x["step"] for x in res}):
        for s in "AB":
            xs = [x for x in res if x["step"] == step and x["side"] == s]
            md = lambda m, q: st.median([x[m].get(q, float("nan")) for x in xs])
            w(f"{step:>5} {s:>2} | " + " | ".join(
                f"{md(m,'sd_log'):6.3f} {md(m,'1mcos'):7.4f} {md(m,'1mcos_mb_med'):7.4f}" for m in MET))
    w("")
    last = max(x["step"] for x in res)
    w(f"TABLE S3 (step {last}). Per module type x side, mean of layers 3 and 11: KL ratio nys/diagT, sd_log nys/diagT/orc, "
      "1-cos mean nys/diagT/orc, 1-cos mb nys/diagT.")
    w(f"{'mod':>5} {'s':>2} | {'KLratio':>7} | {'sd_log n/d/o':>20} | {'1-cos mean n/d/o':>23} | {'1-cos mb n/d':>15}")
    for mod in SHORT:
        for s in "AB":
            xs = [x for x in res if x["step"] == last and x["module"] == mod and x["side"] == s]
            mn = lambda m, q: sum(x[m].get(q, float("nan")) for x in xs) / len(xs)
            kr = sum(kl[(last, x["pair"], s)]["kl_nys"] / kl[(last, x["pair"], s)]["kl_diagT"] for x in xs) / len(xs)
            w(f"{SHORT[mod]:>5} {s:>2} | {kr:7.3f} | {mn('nys','sd_log'):6.3f} {mn('diagT','sd_log'):6.3f} "
              f"{mn('orc256','sd_log'):6.3f} | {mn('nys','1mcos'):7.4f} {mn('diagT','1mcos'):7.4f} {mn('orc256','1mcos'):7.4f} | "
              f"{mn('nys','1mcos_mb_med'):7.4f} {mn('diagT','1mcos_mb_med'):7.4f}")
    w("")
    # ordering agreement: per side row, does the measure rank the 5 metrics as KL does?
    agree = {q: 0 for q in ("sd_log", "1mcos", "1mcos_mb_med")}
    n = 0
    for x in res:
        kr = kl[(x["step"], x["pair"], x["side"])]
        kord = sorted(MET, key=lambda m: kr[f"kl_{m}"])
        n += 1
        for q in agree:
            agree[q] += sorted(MET, key=lambda m: x[m].get(q, float("nan"))) == kord
    w(f"ORDERING. Fraction of the {n} sides on which a measure ranks the five metrics exactly as KL does: "
      + ", ".join(f"{q} {v / n:.2f}" for q, v in agree.items()))
    pairs = [(m1, m2) for j, m1 in enumerate(MET) for m2 in MET[j + 1:] if {m1, m2} != {"nys_D", "diagT"}]
    conc = {q: sum((kl[(x["step"], x["pair"], x["side"])][f"kl_{m1}"] < kl[(x["step"], x["pair"], x["side"])][f"kl_{m2}"])
                   == (x[m1][q] < x[m2][q]) for x in res for m1, m2 in pairs) / (n * len(pairs))
            for q in ("sd_log", "1mcos", "1mcos_mb_med")}
    w(f"Pairwise concordance with KL over the {len(pairs)} metric pairs other than (nys_D, diagT) (near-ties): "
      + ", ".join(f"{q} {v:.2f}" for q, v in conc.items()))
    nysd = {q: sum(x["nys"][q] < x["diagT"][q] for x in res) / n for q in ("sd_log", "1mcos", "1mcos_polar")}
    nysd["1mcos_mb_med"] = sum(x["nys"].get("1mcos_mb_med", 1) < x["diagT"].get("1mcos_mb_med", 0) for x in res) / n
    nysd["KL"] = sum(kl[(x["step"], x["pair"], x["side"])]["kl_nys"] < kl[(x["step"], x["pair"], x["side"])]["kl_diagT"]
                     for x in res) / n
    w("Fraction of sides on which nys beats diagT: " + ", ".join(f"{q} {v:.2f}" for q, v in nysd.items()))
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acc", action="append", default=[], help="step=/a.pt[,/b.pt]")
    ap.add_argument("--combine", default="", help="comma list of earlier --out_dir's: merge their step_err.json")
    ap.add_argument("--mb", action="append", default=[], help="step=/path with --keep_mb microbatch gradients")
    ap.add_argument("--kl_dir", default="results/dside_kl_fit")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mbs = dict(x.split("=", 1) for x in a.mb)
    res, kl = [], {}
    if a.combine:
        for d in a.combine.split(","):
            res += json.load(open(os.path.join(d, "step_err.json")))["rows"]
        for f in os.listdir(a.kl_dir):
            if f.startswith("step") and f[4:5].isdigit() and f.endswith(".json"):
                for x in json.load(open(os.path.join(a.kl_dir, f)))["rows"]:
                    kl[(x["step"], x["pair"], x["side"])] = x
        os.makedirs(a.out_dir, exist_ok=True)
        json.dump(dict(args=vars(a), rows=res), open(os.path.join(a.out_dir, "step_err.json"), "w"), indent=1)
        return summarize(res, kl, os.path.join(a.out_dir, "step_err_summary.txt"))
    for spec in a.acc:
        step, files = spec.split("=", 1)
        pay = merge([torch.load(f, weights_only=False, mmap=True) for f in files.split(",")])
        mb = torch.load(mbs[step], weights_only=False, mmap=True)["mb"] if step in mbs else None
        for x in json.load(open(os.path.join(a.kl_dir, f"step{step}.json")))["rows"]:
            kl[(x["step"], x["pair"], x["side"])] = x
        for i, (L, mod) in sorted(((int(k), v) for k, v in pay["meta"]["names"].items())):
            for s in "AB":
                row = dict(step=pay["meta"]["step"], pair=i, layer=L, module=mod, side=s)
                row.update(side_rows(pay, mb, i, s, dev))
                res.append(row)
                print(json.dumps({"event": "side", "step": row["step"], "i": i, "s": s,
                                  "sd_log nys/diagT": [round(row["nys"]["sd_log"], 3), round(row["diagT"]["sd_log"], 3)],
                                  "sec": round(time.time() - t0)}), flush=True)
                torch.cuda.empty_cache()
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(dict(args=vars(a), rows=res, seconds=time.time() - t0), open(os.path.join(a.out_dir, "step_err.json"), "w"),
              indent=1)
    summarize(res, kl, os.path.join(a.out_dir, "step_err_summary.txt"))


if __name__ == "__main__":
    main()

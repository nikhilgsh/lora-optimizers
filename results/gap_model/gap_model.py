"""Parts B and C of docs/notes/gap_model.md: realized mean-path progress per 40-step window and the end-to-end gap
prediction gap(t) = sum_{s<t} [pi_l1(s) - pi_cand(s)] + Delta F(t).

pi(s) = per-step mean-path loss change of an arm at its own state s (negative = progress), from the three-term split of
40-step windows (results/decay_split, results/step_decomp): T1 = 40 <g(w_bar), D_bar> (signal first order) and
T2_sh = split-half signal curvature; variants pi = T1/40 and pi = (T1 + T2_sh)/40. pi is interpolated linearly in t
between the measured states and held constant outside them. Delta F(t) = F_l1 - F_cand from floor_model.json.
Measured target: eval-loss gap l1 - cand (results/long_pair/*.out) and its fit a + b eta over steps 4000-9000.
usage: python results/gap_model/gap_model.py [--floor floor_model.json]
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

O = os.path.dirname(os.path.abspath(__file__))
R = "/mnt/home/nghosh/lora/results"
T_END = 9000
EVAL_FIT = np.arange(4000, 9001, 500)       # m0_fit.py's B16 steps
UNITS = {("cand", 250): [f"{R}/step_decomp/iter250.pt"], ("l1", 250): [f"{R}/step_decomp/iter250_l1.pt"]}
for tag, run in (("cand", "lin_cand_lr0.12"), ("l1", "lin_cand_l1_lr0.12")):
    for s in (4500, 6000, 7500, 8500):
        UNITS[(tag, s)] = [f"{R}/decay_split/{run}_{s}.pt"] + sorted(glob.glob(f"{R}/decay_split/{run}_{s}_p*.pt"))


def eta(t):
    return 1.0 - np.asarray(t, float) / T_END


def load_unit(paths):
    """decay_split.split.merge in memory (no file written): the full unit, or the parts concatenated."""
    if os.path.exists(paths[0]):
        return torch.load(paths[0], weights_only=False)
    parts = [p for p in paths[1:] if os.path.exists(p)]
    if not parts:
        return None
    rs = [torch.load(p, weights_only=False) for p in parts]
    m = {k: rs[0][k] for k in ("step", "N", "D_norm")}
    for k in ("kind", "idx", "L", "L_tok", "gnorm", "gD"):
        m[k] = sum((r[k] for r in rs), [])
    return m if len(m["kind"]) >= 42 else None


def terms(r):
    """results/decay_split/split.py:terms."""
    key = {(k, i): j for j, (k, i) in enumerate(zip(r["kind"], r["idx"]))}
    M = np.stack([r["gD"][key[("w", s)]].double().numpy() for s in range(41)])
    a = r["gD"][key[("wbar", -1)]].double().numpy()
    L = np.array([r["L"][key[("w", s)]] for s in range(41)])
    K = M[1:41] - M[0:40]; K = 0.5 * (K + K.T)
    n = 40
    sig = K.sum() / n
    sig_sh = n * K[0:20, 20:40].sum() / 400
    T1 = a.sum(); T2 = 0.5 * sig; T3 = 0.5 * (np.trace(K) - sig); T4 = (np.diag(M[:40]) - a).sum()
    return dict(step=int(r["step"]), dL=float(L[40] - L[0]), T1=float(T1), T2=float(T2), T2_sh=float(0.5 * sig_sh),
                T3=float(T3), T4=float(T4), L_w0=float(L[0]), L_wbar=float(r["L"][key[("wbar", -1)]]))


def eval_curve(path):
    out = {}
    for line in open(path):
        if '"event": "eval"' in line:
            try:
                e = json.loads(line); out[e["step"]] = e["eval_loss"]
            except json.JSONDecodeError:
                pass
    return out


def fit_ab(t, d):
    X = np.stack([np.ones(len(t)), eta(t)], 1)
    (a, b), *_ = np.linalg.lstsq(X, np.asarray(d, float), rcond=None)
    return float(a), float(b), float(np.abs(X @ [a, b] - d).max())


def progress_path(split, arm, kind):
    st = sorted(s for (a, s) in split if a == arm)
    st = [s for s in st if (("cand", s) in split and ("l1", s) in split)]
    v = []
    for s in st:
        d = split[(arm, s)]
        v.append(d["T1"] / 40 if kind == "T1" else (d["T1"] + d["T2_sh"]) / 40)
    return np.interp(np.arange(T_END + 1), st, v), st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", default="floor_model.json")
    a = ap.parse_args()
    split = {}
    for k, paths in UNITS.items():
        r = load_unit(paths)
        if r is not None:
            split[k] = terms(r)
    A = eval_curve(f"{R}/long_pair/lin_cand_l1_lr0.12.out"); B = eval_curve(f"{R}/long_pair/lin_cand_lr0.12.out")
    steps = sorted(set(A) & set(B))
    gap = np.array([A[s] - B[s] for s in steps])
    a_m, b_m, r_m = fit_ab(np.array(EVAL_FIT), [A[s] - B[s] for s in EVAL_FIT])
    out = {"split": {f"{k[0]}_{k[1]}": v for k, v in split.items()}, "measured": dict(steps=steps, gap=gap.tolist(),
                                                                                       a=a_m, b=b_m, maxres=r_m)}
    print(f"measured gap fit (steps 4000-9000): a {a_m * 1e3:+.2f}e-3 b {b_m * 1e3:+.2f}e-3 max|res| {r_m * 1e3:.2f}e-3")

    print("\nTable B1. Realized 40-step window terms (x1e-3) at each arm's own state. T1 = 40<g(w_bar),D_bar> (signal "
          "first order); T2_sh = split-half signal curvature; T3 + T4 = net noise (injection + restoring); dL = measured "
          "window loss change; ratio = l1 / cand of T1")
    for s in sorted({k[1] for k in split}):
        if ("cand", s) in split and ("l1", s) in split:
            c, l = split[("cand", s)], split[("l1", s)]
            print(f"  step {s:5d} eta {eta(s):.3f} | T1 {c['T1'] * 1e3:+.3f} / {l['T1'] * 1e3:+.3f}  ratio "
                  f"{l['T1'] / c['T1']:.2f} | T2_sh {c['T2_sh'] * 1e3:+.3f} / {l['T2_sh'] * 1e3:+.3f} | noise "
                  f"{(c['T3'] + c['T4']) * 1e3:+.3f} / {(l['T3'] + l['T4']) * 1e3:+.3f} | dL {c['dL'] * 1e3:+.3f} / "
                  f"{l['dL'] * 1e3:+.3f}")
    print("\nTable B2. Per-step l1 - cand difference of window terms (x1e-6 per step) against the eval-gap slope. "
          "d(T1)/40, d(T1+T4)/40 (signal first order plus restoring), d(dL)/40 (whole window); slope_fwd = eval gap "
          "change over [s, s+250] / 250 (s = 250: [250, 500]), slope_ctr = over [s-250, s+250] / 500")
    out["B2"] = {}
    for s in sorted({k[1] for k in split}):
        if ("cand", s) in split and ("l1", s) in split:
            c, l = split[("cand", s)], split[("l1", s)]
            gp = lambda t: A[t] - B[t]
            fwd = (gp(s + 250) - gp(s)) / 250 if s + 250 in A else float("nan")
            ctr = (gp(s + 250) - gp(s - 250)) / 500 if (s - 250 in A and s + 250 in A) else float("nan")
            row = dict(dT1=(l["T1"] - c["T1"]) / 40, dT1T4=(l["T1"] + l["T4"] - c["T1"] - c["T4"]) / 40,
                       ddL=(l["dL"] - c["dL"]) / 40, slope_fwd=fwd, slope_ctr=ctr)
            out["B2"][s] = row
            print(f"  step {s:5d}: dT1 {row['dT1'] * 1e6:+7.2f}  d(T1+T4) {row['dT1T4'] * 1e6:+7.2f}  ddL "
                  f"{row['ddL'] * 1e6:+7.2f} | slope_fwd {fwd * 1e6:+6.2f}  slope_ctr {ctr * 1e6:+6.2f}")
    # the eval curve's own per-step gap slope near each state, for scale
    print("  eval-gap slope (per step, x1e-6), central difference over +-250 steps: " + ", ".join(
        f"{s}: {(A[s + 250] - B[s + 250] - (A[s - 250] - B[s - 250])) / 500 * 1e6:+.2f}"
        for s in (500, 4500, 7500) if s + 250 in A and s - 250 in A))

    fl = json.load(open(os.path.join(O, a.floor)))
    out["pred"] = {}
    print("\nTable C1. Predicted gap = cumulative progress difference + Delta F. Columns: progress variant, floor "
          "pipeline/family; P(t) = sum_{s<t} (pi_l1 - pi_cand) at steps 2000 / 9000; gap_pred at 2000 / 9000; fitted "
          "a, b over 4000-9000 of gap_pred and of each term (x1e-3); measured gap 2000 / 9000 = "
          f"{(A[2000] - B[2000]) * 1e3:+.2f} / {(A[9000] - B[9000]) * 1e3:+.2f}")
    for kind in ("T1", "T1+T2sh", "none"):
        if kind != "none":
            pc, st = progress_path(split, "cand", kind)
            pl, _ = progress_path(split, "l1", kind)
            P = np.concatenate([[0.0], np.cumsum((pl - pc)[:-1])])          # P[t] = sum_{s<t}
        else:
            P, st = np.zeros(T_END + 1), []
        for key, d in fl["delta"].items():
            t = np.array(d["t"]); dF = np.array(d["dF"])
            dFt = np.interp(np.arange(T_END + 1), t, dF)
            pred = P + dFt
            ap_, bp_, _ = fit_ab(EVAL_FIT, pred[EVAL_FIT])
            aP, bP, _ = fit_ab(EVAL_FIT, P[EVAL_FIT])
            aF, bF, _ = fit_ab(EVAL_FIT, dFt[EVAL_FIT])
            out["pred"][f"{kind}|{key}"] = dict(states=st, a=ap_, b=bp_, aP=aP, bP=bP, aF=aF, bF=bF,
                                                 pred_eval=pred[steps].tolist(), P_eval=P[steps].tolist(),
                                                 dF_eval=dFt[steps].tolist())
            print(f"  {kind:8s} {key:20s} P {P[2000] * 1e3:+8.2f} {P[9000] * 1e3:+8.2f} | pred {pred[2000] * 1e3:+8.2f} "
                  f"{pred[9000] * 1e3:+8.2f} | a {ap_ * 1e3:+8.2f} b {bp_ * 1e3:+8.2f} | (P: a {aP * 1e3:+8.2f} b "
                  f"{bP * 1e3:+8.2f}; dF: a {aF * 1e3:+6.2f} b {bF * 1e3:+6.2f})")
    json.dump(out, open(os.path.join(O, "gap_model.json"), "w"), indent=1)
    print("GAP_MODEL_OK")


if __name__ == "__main__":
    main()

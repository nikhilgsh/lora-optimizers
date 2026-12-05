"""Two-block sign model of the LoRA A/B step split (docs/notes/ab_split_theory.md).

Block k in {A, B} has n modes (n = 1: the two-scalar model) with curvatures c_{k,i}, errors x_{k,i}:
    F(x) = 1/2 sum_{k,i} c_{k,i} x_{k,i}^2
    g    = c x + sigma z,  z ~ N(0, I) iid over steps          (aligned noise sigma_{k,i}^2 = gamma c_{k,i}, assumed)
    m   <- beta m + (1 - beta) g                                (beta = 0: plain sign model; 0.9: DiMuon's EMA)
    x_{k,i} <- x_{k,i} - (a_k(t) / sqrt n) sign(m_{k,i})        (coordinatewise sign; block step norm = a_k)
    a_A = S(t) sqrt(1 - w(t)),  a_B = S(t) sqrt(w(t)),  S(t) = S0 (1 - t/T)
Objective: E F(x_T). All (parameter point P) x (schedule C) x (seed R) runs are one float32 tensor; the noise is
shared across schedules (common random numbers), so schedule differences at one point are paired, like the
measured runs (same seed and data order).

Signal fraction (operational; update_noise.py's omega with momentum off): at state x the expected step direction over
fresh noise is E sign(g_{k,i}) = erf(c x / (sqrt 2 sigma)) and E sign^2 = 1, so
    omega_k = || erf(c_k x_k / (sqrt 2 sigma_k)) ||_2 / sqrt(n).

Stages (python scripts/analysis/ab_split_nqm.py; writes results/ab_split/nqm_sign_toy.json):
  scalar   n = 1 grid over (gamma, x_A0, x_B0): reproduction check.
  spectral n = 64, curvature shape lam_i = i^-alpha (mean-normalized, c_{k,i} = c_k lam_i), errors
           x_{k,i}(0) = X_k lam_i^-nu; grid over (alpha, nu, gamma, X_B, X_A/X_B): reproduction check.
  analyse  on the points that pass: w sweep at every S0, jointly tuned (S0, w), two-piece w(t), fw75 prediction.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import time

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(ROOT, "results", "ab_split")
T = 4000
S0S = {"lo": 0.0382, "mid": 0.054, "hi": 0.0764, "xhi": 0.108}
C_A, C_B = 2.55, 1.0   # c_A / c_B: results/ab_split/curvature.json summary.ratio (whole step, mean step)
OMEGA_WINDOW = (0.06, 0.18)   # momentum-off omega at step 1000: 0.088 (grad_accum 2) / 0.112 (4), w_star.json
MEASURED = {  # final eval loss, results/ab_split/final.json
    ("bal", "lo"): 0.38111, ("bal", "mid"): 0.37887, ("bal", "hi"): 0.37987,
    ("pf", "lo"): 0.38131, ("pf", "mid"): 0.37775, ("pf", "hi"): 0.37675, ("pf", "xhi"): 0.37812}


def w_traj(run: str) -> torch.Tensor:
    """DiMuon's natural median split w(t), t = 1..T, from the run's step_schedule events (every 100 steps)."""
    st, w = [], []
    for line in open(os.path.join(RES, run + ".out")):
        if '"event": "step_schedule"' not in line:
            continue
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        st.append(d["step"]); w.append(d["w_natural_median"])
    st = torch.tensor([1.0] + st + [float(T)]); w = torch.tensor([0.99] + w + [w[-1]])  # step 1: B = 0, w -> 1
    t = torch.arange(1, T + 1, dtype=torch.float32)
    idx = torch.searchsorted(st, t).clamp(1, len(st) - 1)
    a = (t - st[idx - 1]) / (st[idx] - st[idx - 1])
    return (1 - a) * w[idx - 1] + a * w[idx]


def linear_S(S0: float) -> torch.Tensor:
    return S0 * (1 - torch.arange(T, dtype=torch.float32) / T)


@torch.no_grad()
def simulate(c, sigma, x0, S, w, *, R=8, beta=0.9, seed=0, device="cuda", probe_t=None, chunk=None):
    """c, sigma, x0: [P, 2, n]; S, w: [C, T]. Returns E F(x_T) [P, C] and, if probe_t, omega_k at step probe_t
    [P, C, 2] (seed mean). `chunk` splits P to bound memory."""
    P = c.shape[0]
    if chunk and P > chunk:
        outs = [simulate(c[i:i + chunk], sigma[i:i + chunk], x0[i:i + chunk], S, w, R=R, beta=beta, seed=seed + i,
                         device=device, probe_t=probe_t) for i in range(0, P, chunk)]
        return torch.cat([o[0] for o in outs]), (torch.cat([o[1] for o in outs]) if probe_t else None)
    gen = torch.Generator(device=device).manual_seed(seed)
    n, C = c.shape[-1], S.shape[0]
    cc = c.to(device).view(P, 1, 1, 2, n)
    sg = sigma.to(device).view(P, 1, 1, 2, n)
    x = x0.to(device).view(P, 1, 1, 2, n).expand(P, C, R, 2, n).clone()
    m = torch.zeros_like(x)
    S, w = S.to(device), w.to(device)
    a = (torch.stack([(1 - w).sqrt() * S, w.sqrt() * S], -1) / math.sqrt(n)).view(1, C, 1, T, 2, 1)
    probe = None
    for t in range(T):
        g = cc * x + sg * torch.randn((P, 1, R, 2, n), generator=gen, device=device)
        if beta > 0:
            m.mul_(beta).add_(g, alpha=1 - beta)
        else:
            m = g
        x.sub_(a[:, :, :, t] * torch.sign(m))
        if probe_t is not None and t + 1 == probe_t:
            probe = torch.erf(cc * x / (math.sqrt(2) * sg)).square().mean(-1).sqrt().mean(2).cpu()
    return (0.5 * cc * x.square()).sum((-1, -2)).mean(-1).cpu(), probe


def measured_configs():
    """The measured schedules plus the omega-probe anchor (constant S = 0.054, DiMuon's split)."""
    cf = []
    for key, S0 in S0S.items():
        cf.append((("pf", key), linear_S(S0), w_traj("pf_" + key)))
        if ("bal", key) in MEASURED:
            cf.append((("bal", key), linear_S(S0), torch.full((T,), 0.5)))
    cf.append((("probe", "const"), torch.full((T,), 0.054), w_traj("pf_mid")))
    return cf


def checks(L):
    """Validation targets: paired DiMuon-split wins at mid and hi; the gap grows with S0 (lo gap below the mid gap,
    sign at lo not required); each split's best S0 on the run grid (balanced: mid; DiMuon: hi)."""
    d = {k: L[("bal", k)] - L[("pf", k)] for k in ("lo", "mid", "hi")}       # > 0: DiMuon's split better
    bal_arg = min(("lo", "mid", "hi"), key=lambda k: L[("bal", k)])
    pf_arg = min(("lo", "mid", "hi", "xhi"), key=lambda k: L[("pf", k)])
    ok = {"pf_wins_mid": d["mid"] > 0, "pf_wins_hi": d["hi"] > 0, "gap_grows": d["lo"] < d["mid"] < d["hi"],
          "bal_best_mid": bal_arg == "mid", "pf_best_hi": pf_arg == "hi"}
    return ok, d, bal_arg, pf_arg


def blocks(points, n):
    """points: list of dicts (alpha, nu, gamma, XA, XB). Returns c, sigma, x0 [P, 2, n]."""
    i = torch.arange(1, n + 1, dtype=torch.float32)
    cs, ss, xs = [], [], []
    for p in points:
        lam = i ** (-p["alpha"]); lam = lam / lam.mean()
        c = torch.stack([C_A * lam, C_B * lam])
        cs.append(c); ss.append((p["gamma"] * c).sqrt())
        xs.append(torch.stack([p["XA"] * lam ** (-p["nu"]), p["XB"] * lam ** (-p["nu"])]))
    return torch.stack(cs), torch.stack(ss), torch.stack(xs)


def fit(points, n, beta, device, R):
    cf = measured_configs()
    names = [k for k, _, _ in cf]; S = torch.stack([s for _, s, _ in cf]); W = torch.stack([w for _, _, w in cf])
    c, sg, x0 = blocks(points, n)
    t0 = time.time()
    L, probe = simulate(c, sg, x0, S, W, R=R, beta=beta, device=device, probe_t=1000, chunk=2048)
    sec = time.time() - t0
    rows, ip = [], names.index(("probe", "const"))
    for p, pt in enumerate(points):
        Lp = {names[j]: L[p, j].item() for j in range(len(names))}
        ok, d, ba, pa = checks(Lp)
        om = probe[p, ip].tolist()
        ok["omega_anchor"] = all(OMEGA_WINDOW[0] <= o <= OMEGA_WINDOW[1] for o in om)
        rows.append({**pt, "ok": ok, "n_ok": sum(ok.values()), "d": d, "bal_best": ba, "pf_best": pa,
                     "omega_probe": om, "L": {f"{a}|{b}": v for (a, b), v in Lp.items()}})
    return rows, sec


def analyse(points, n, beta, device, R):
    """Per point: L at fixed w (grid) for a finer S0 grid, balanced and DiMuon split at the run S0's, two-piece w(t)."""
    wg = [0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    s0g = [0.0382 * 2 ** (k / 4) for k in range(-4, 13)]           # 0.019 .. 0.30, finer than the run grid
    cf = []
    for s0 in s0g:
        for wf in wg:
            cf.append((("w", s0, wf), linear_S(s0), torch.full((T,), wf)))
    for key, s0 in S0S.items():
        cf.append((("pf", s0, None), linear_S(s0), w_traj("pf_" + key)))
    for w1, w2 in itertools.product([0.5, 0.65, 0.8, 0.95], [0.5, 0.6, 0.7, 0.8]):   # two-piece at S0 = hi
        cf.append((("w12", w1, w2), linear_S(S0S["hi"]), torch.cat([torch.full((T // 2,), w1), torch.full((T - T // 2,), w2)])))
    s0x = S0S["xhi"]   # shifted mapping: the toy's S0 optima sit one sqrt-2 step above the measured ones
    cf.append((("pf_hi_traj", s0x, None), linear_S(s0x), w_traj("pf_hi")))
    ag = [0.005 * 2 ** (k / 4) for k in range(29)]                  # per-block peak step a_k0: 0.005 .. 0.6
    for a0 in ag:                                                   # separable: block A alone (w=0), B alone (w=1)
        cf.append((("blockA", a0, None), linear_S(a0), torch.zeros(T)))
        cf.append((("blockB", a0, None), linear_S(a0), torch.ones(T)))
    names = [k for k, _, _ in cf]; S = torch.stack([s for _, s, _ in cf]); W = torch.stack([w for _, _, w in cf])
    c, sg, x0 = blocks(points, n)
    L, _ = simulate(c, sg, x0, S, W, R=R, beta=beta, device=device, chunk=48)
    out = []
    for p, pt in enumerate(points):
        Lp = {names[j]: L[p, j].item() for j in range(len(names))}
        grid = {(s0, wf): Lp[("w", s0, wf)] for s0 in s0g for wf in wg}
        w_star_S = {f"{s0:.4f}": min(wg, key=lambda wf: grid[(s0, wf)]) for s0 in s0g}
        (s0b, wb) = min(grid, key=grid.get)
        hi = S0S["hi"]
        s0hi = min(s0g, key=lambda s: abs(s - hi))
        Lpf, Lbal, Lfw75 = Lp[("pf", hi, None)], grid[(s0hi, 0.5)], grid[(s0hi, 0.75)]
        w12 = {f"{a}|{b}": Lp[("w12", a, b)] for a, b in itertools.product([0.5, 0.65, 0.8, 0.95], [0.5, 0.6, 0.7, 0.8])}
        s0xg = min(s0g, key=lambda s: abs(s - s0x))
        sh = {"pf": Lp[("pf_hi_traj", s0x, None)], "bal": grid[(s0xg, 0.5)], "fw75": grid[(s0xg, 0.75)],
              "by_w": {str(wf): grid[(s0xg, wf)] for wf in wg}}
        sh["r_fw75"] = (sh["fw75"] - sh["pf"]) / (sh["bal"] - sh["pf"]) if sh["bal"] != sh["pf"] else float("nan")
        aA = min(ag, key=lambda a0: Lp[("blockA", a0, None)]); aB = min(ag, key=lambda a0: Lp[("blockB", a0, None)])
        sep = {"aA": aA, "aB": aB, "w_star": aB ** 2 / (aA ** 2 + aB ** 2), "S0_star": (aA ** 2 + aB ** 2) ** 0.5,
               "edge": aA in (ag[0], ag[-1]) or aB in (ag[0], ag[-1])}
        out.append({**pt, "w_star_by_S0": w_star_S, "joint_opt": {"S0": s0b, "w": wb, "L": grid[(s0b, wb)]},
                    "L_hi": {"pf": Lpf, "bal": Lbal, "fw75": Lfw75,
                             "by_w": {str(wf): grid[(s0hi, wf)] for wf in wg}},
                    "r_fw75": (Lfw75 - Lpf) / (Lbal - Lpf) if Lbal != Lpf else float("nan"),
                    "w12": w12, "w12_best": min(w12, key=w12.get), "shifted_hi": sh, "separable": sep})
    return out


def wstar_scan(base, n, beta, device, R=32, ratios=(0.3, 0.45, 0.626, 0.8, 1.0, 1.25)):
    """Exact-in-model w* of the jointly tuned (S0, w) for one shape, as the initial-error ratio X_A/X_B varies.
    The blocks are independent, so tuning (S0, w) = tuning a_A0 and a_B0 separately; fine a-grid (2^(1/16))."""
    ag = [0.005 * 2 ** (k / 16) for k in range(112)]
    pts = [{**base, "XA": base["XB"] * rr, "XA_over_XB": rr} for rr in ratios]
    cf = []
    for a0 in ag:
        cf.append((("A", a0), linear_S(a0), torch.zeros(T)))
        cf.append((("B", a0), linear_S(a0), torch.ones(T)))
    names = [k for k, _, _ in cf]; S = torch.stack([s for _, s, _ in cf]); W = torch.stack([w for _, _, w in cf])
    c, sg, x0 = blocks(pts, n)
    L, _ = simulate(c, sg, x0, S, W, R=R, beta=beta, device=device, chunk=8)
    out = []
    for p, pt in enumerate(pts):
        Lp = {names[j]: L[p, j].item() for j in range(len(names))}
        aA = min(ag, key=lambda a0: Lp[("A", a0)]); aB = min(ag, key=lambda a0: Lp[("B", a0)])
        YA_over_YB = pt["XA_over_XB"] * (C_A / C_B) ** 0.5   # Y_k = sqrt(c_k) X_k: sqrt(2 x initial loss) per mode
        out.append({"XA_over_XB": pt["XA_over_XB"], "YA_over_YB": YA_over_YB, "aA": aA, "aB": aB,
                    "w_star": aB ** 2 / (aA ** 2 + aB ** 2), "w_eq": C_A / (C_A + C_B),
                    "edge": aA in (ag[0], ag[-1]) or aB in (ag[0], ag[-1])})
    return out


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = {}
    # ---- scalar model ----
    gam = (10 ** torch.linspace(-3, 3, 13)).tolist(); xs = (10 ** torch.linspace(-1.5, 3.0, 19)).tolist()
    for beta in (0.0, 0.9):
        pts = [{"alpha": 0.0, "nu": 0.0, "gamma": g, "XA": xa, "XB": xb} for g, xa, xb in itertools.product(gam, xs, xs)]
        rows, sec = fit(pts, 1, beta, dev, R=512)
        out[f"scalar_beta{beta}"] = {"sec": sec, "rows": rows}
        print(f"scalar beta={beta}: {len(rows)} pts {sec:.1f}s; omega-anchored: {sum(r['ok']['omega_anchor'] for r in rows)};"
              f" all 6: {sum(r['n_ok'] == 6 for r in rows)}")
    # ---- spectral model ----
    gam = (10 ** torch.linspace(-4, 1, 11)).tolist(); XB = (10 ** torch.linspace(-1.0, 2.0, 7)).tolist()
    pts = [{"alpha": al, "nu": nu, "gamma": g, "XA": xb * rr, "XB": xb, "XA_over_XB": rr}
           for al, nu, g, xb, rr in itertools.product([1.0, 1.5, 2.0], [0.0, 0.5, 0.75, 1.0], gam, XB,
                                                     [1 / 3, 3 ** -0.5, 1.0, 3 ** 0.5, 3.0])]
    rows, sec = fit(pts, 64, 0.9, dev, R=4)
    out["spectral_wide"] = {"sec": sec, "rows": rows}
    print(f"spectral wide: {len(rows)} pts {sec:.1f}s; omega-anchored: {sum(r['ok']['omega_anchor'] for r in rows)};"
          f" all 6: {sum(r['n_ok'] == 6 for r in rows)}")
    # finer grid in the region where the wide grid has omega-anchored points with an interior S0 optimum
    # (steep curvature spectrum, error concentrated in slow modes)
    gam = (10 ** torch.linspace(0.0, 1.5, 9)).tolist(); XB = (10 ** torch.linspace(-1.5, 0.5, 9)).tolist()
    pts = [{"alpha": al, "nu": nu, "gamma": g, "XA": xb * rr, "XB": xb, "XA_over_XB": rr}
           for al, nu, g, xb, rr in itertools.product([1.5, 2.0, 2.5], [0.5, 0.75, 1.0], gam, XB,
                                                     [0.33, 0.45, 0.58, (C_B / C_A) ** 0.5, 0.75, 0.9])]   # (c_B/c_A)^1/2: equal initial loss
    rows, sec = fit(pts, 64, 0.9, dev, R=8)
    out["spectral_fine"] = {"sec": sec, "rows": rows}
    order = {"lo": 0, "mid": 1, "hi": 2, "xhi": 3}
    for r in rows:   # S0 optima in the measured relation (DiMuon's one sqrt-2 step above balanced's), position free
        r["ok_shifted"] = (r["ok"]["omega_anchor"] and r["ok"]["pf_wins_mid"] and r["ok"]["pf_wins_hi"]
                           and r["ok"]["gap_grows"] and order[r["pf_best"]] == order[r["bal_best"]] + 1)
    good = [r for r in rows if r["ok_shifted"]]
    print(f"spectral fine: {len(rows)} pts {sec:.1f}s; omega-anchored: {sum(r['ok']['omega_anchor'] for r in rows)};"
          f" all 6: {sum(r['n_ok'] == 6 for r in rows)}; anchored + paired + S0-optima one step apart: {len(good)}")
    if good:
        keys = ("alpha", "nu", "gamma", "XA", "XB", "XA_over_XB")
        an = analyse([{k: r[k] for k in keys} for r in good], 64, 0.9, dev, R=8)
        out["analysis"] = an
        base = {k: good[0][k] for k in ("alpha", "nu", "gamma", "XB")}
        reps = [{"alpha": 2.0, "nu": 0.75, "gamma": 5.6234, "XB": 0.3162}, {"alpha": 2.5, "nu": 0.5, "gamma": 1.4997, "XB": 0.3162}]
        out["wstar_scan"] = [{"base": b_, "rows": wstar_scan(b_, 64, 0.9, dev)} for b_ in [base] + reps]
        for sc in out["wstar_scan"]:
            print("w* scan", sc["base"], [(round(r["YA_over_YB"], 2), round(r["w_star"], 3)) for r in sc["rows"]])
    json.dump(out, open(os.path.join(RES, "nqm_sign_toy.json"), "w"))


if __name__ == "__main__":
    main()

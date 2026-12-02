"""e15 chain: docs/notes/sstar_rank_invariance.md (3)-(5) on the Qwen2.5-0.5B dense S grid (r16, r256), at a shared S.

Mirrors scripts/analysis/llama_floor_chain.py, with every quantity measured per run on the 9-point ladders and
interpolated to a shared S (log-log), instead of drains at one or two S:
  S      = S-bar of the run (results/e15/sstar_readout.json, phase-1 mean merged step)
  F      = L(2000) - L(2500), the drained floor;  nu = local d ln F / d ln S (quadratic in ln S over the ladder)
  c      = F / ((S/4) N)            N, m: probe at the 0.99 weight average + step-2000 optimizer state
                                     (results/assumption_tests/e15/<group>_t<i>_ema.json, 128 draws)
  slope  = -dLbar/dlnS = nu F - dL/dlnS, dL/dlnS from a quadratic in ln S fitted to the pre-drain loss L(2000)
  lambda = slope / m;   kappa = -d ln slope / d ln S
  S* exponent = (r[m/N] + r[lambda] - r[c] - r[nu]) / (kappa + nu)
Usage: python scripts/analysis/e15_chain.py -> results/e15/chain.json"""
import json
import numpy as np
G = {16: "e15a_qwen_sstar_r16", 256: "e15b_qwen_sstar_r256"}
R = json.load(open("results/e15/sstar_readout.json"))


def ladder(r):
    d = R[str(r)]
    S = np.array(d["Sbar"]); Lp = np.array(d["L_pre"]["loss"]); Ld = np.array(d["L_drain"]["loss"])
    pr = [json.load(open(f"results/assumption_tests/e15/{G[r]}_t{i}_ema.json"))["summary"] for i in range(9)]
    m = np.array([p["m"] for p in pr]); N = np.array([p["N"] for p in pr])
    x = np.log(S); F = Lp - Ld
    nu = np.polyval(np.polyder(np.polyfit(x, np.log(F), 2)), x)
    i = int(np.argmin(Lp)); sl = slice(max(0, i - 2), min(9, i + 3))
    dL = np.polyval(np.polyder(np.polyfit(x[sl], Lp[sl], 2)), x)
    slope = nu * F - dL
    kappa = -np.polyval(np.polyder(np.polyfit(x, np.log(slope), 2)), x)
    return dict(S=S, F=F, nu=nu, c=F / (S / 4 * N), slope=slope, lam=slope / m, mN=m / N, m=m, N=N, kappa=kappa)


D = {r: ladder(r) for r in G}
at = lambda r, k, s0: float(np.exp(np.interp(np.log(s0), np.log(D[r]["S"]), np.log(D[r][k]))))
out = {}
for s0 in (0.006, 0.008, 0.010, 0.012):
    e = {k: np.log(at(256, k, s0) / at(16, k, s0)) / np.log(16) for k in ("mN", "lam", "c", "nu", "m", "N", "F", "slope")}
    kn = np.mean([at(r, "kappa", s0) + at(r, "nu", s0) for r in G])
    pred = (e["mN"] + e["lam"] - e["c"] - e["nu"]) / kn
    out[s0] = {**{f"r[{k}]": float(v) for k, v in e.items()}, "kappa+nu": float(kn), "Sstar_exponent_chain": float(pred),
               "Sstar_exponent_mN_only": float(e["mN"] / kn),
               **{f"{k}_r{r}": at(r, k, s0) for r in G for k in ("mN", "lam", "c", "nu", "kappa", "F")}}
    print(f"S {s0}: r[m/N] {e['mN']:+.3f} r[lam] {e['lam']:+.3f} r[c] {e['c']:+.3f} r[nu] {e['nu']:+.3f} | kappa+nu {kn:.2f} "
          f"| S* exp: chain {pred:+.3f}, m/N only {e['mN']/kn:+.3f}")
    print("   " + "  ".join(f"r{r}: lam {at(r,'lam',s0):.3f} c {at(r,'c',s0):.2f} nu {at(r,'nu',s0):.2f} kappa {at(r,'kappa',s0):.2f}" for r in G))
json.dump(out, open("results/e15/chain.json", "w"), indent=1)

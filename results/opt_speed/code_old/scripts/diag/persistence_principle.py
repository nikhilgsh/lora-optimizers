"""Summary of scripts/diag/persistence_replay.py: does a conditioner move step energy toward persistent directions?

Per arm, pair i, side/basis k (rA, rB: C_B / C_A eigenbasis; dA, dB: Q̂ / P̂ eigenbasis), base windows of W steps:
  e_t,j            step energy along direction j at step t
  E_j(w) = Σ_{t∈w} e_t,j,   N_j(w) = ||net displacement over w along j||²   (window w of n steps)
  π_j = Σ_w N_j(w) / (n Σ_w E_j(w))                 pooled persistence (= llm_persist.py's π_j = N_j/(n E_j), pooled
                                                     over the aligned windows of length n); ≈ 1/n random walk, 1 straight
  P_own(arm) = Σ_j Σ_w N_j / (n Σ_j Σ_w E_j)          the arm's own total persistence (basis-free)
  P_x(arm | π) = Σ_j π_j ē_j^arm / Σ_j ē_j^arm        cross-fitted persistence-weighted energy, ē = total replay energy;
                                                     π from a REFERENCE trajectory, not the arm's own (own π makes
                                                     P_x = P_own and the basis drops out)
References: "pool" = π from both arms' windows pooled; "other" = π from the other arm only; "time" (n = W only) =
π from the arm's even windows weighting energies of its odd windows and vice versa.
Ratios per matrix: ratio = P_x(arm1 | π) / P_x(arm2 | π); median over matrices, 95% bootstrap CI over matrices.

    python scripts/diag/persistence_principle.py --dir results/persistence_principle
"""
import argparse
import glob
import json
import os
import re

import numpy as np
from scipy.stats import spearmanr

COMPARE = {"r": ("recipe", "rwhite", ("rA", "rB")), "d": ("recipe", "diag", ("dA", "dB"))}


def windows(nb, m):
    """Aligned windows of m base windows over boundaries 0..nb-1: list of (s, e)."""
    return [(s, s + m) for s in range(0, nb - m, m)]


def window_stats(e, Nd, win, m):
    """e: T x J step energies; Nd: {(s, e): J} projected displacements; m base windows per window.
    Returns (N, E) arrays of shape n_windows x J."""
    T = e.shape[0]
    nb = T // win + 1
    ws = windows(nb, m)
    N = np.stack([Nd[(s, t)] for s, t in ws])
    E = np.stack([e[s * win:t * win].sum(0) for s, t in ws])
    return N, E


def pooled_pi(N, E, n):
    return N.sum(0) / np.maximum(n * E.sum(0), 1e-300)


def p_x(pi, ebar):
    return float((pi * ebar).sum() / ebar.sum())


def p_own(N, E, n):
    return float(N.sum() / (n * E.sum()))


def boot_median_ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = np.median(x[rng.integers(0, len(x), (n_boot, len(x)))], axis=1)
    return float(np.median(x)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def load_arm(path):
    z = np.load(path, allow_pickle=True)
    meta = json.load(open(path.replace(".npz", ".json")))
    Nd = {}
    for k in z.files:
        mm = re.match(r"N_(\w\w)_(\d+)_(\d+)_(\d+)$", k)
        if mm:
            Nd.setdefault((mm.group(1), int(mm.group(2))), {})[(int(mm.group(3)), int(mm.group(4)))] = z[k]
    return z, meta, Nd


def energies(z, k, i):
    return z[f"E_{k}"][:, i, :] if k in ("rA", "rB") else z[f"E_{k}_{i}"]


def compare(a1, a2, keys, win, T, low_frac=0.25):
    """Per-matrix statistics of arm a1 vs a2 (each (z, meta, Nd)). Returns {(key, n): list of row dicts}."""
    z1, _, N1 = a1
    z2, _, N2 = a2
    pairs = sorted({i for (k, i) in N1 if k == keys[0]})
    out = {}
    nb = T // win
    for k in keys:
        for m in [x for x in (1, 2, 4, 8) if x <= nb]:
            n = m * win
            rows = []
            for i in pairs:
                e1, e2 = energies(z1, k, i), energies(z2, k, i)
                Na, Ea = window_stats(e1, N1[(k, i)], win, m)
                Nb, Eb = window_stats(e2, N2[(k, i)], win, m)
                lam = z1[f"lam_{k}_{i}"]
                eb1, eb2 = e1.sum(0), e2.sum(0)
                pi1, pi2 = pooled_pi(Na, Ea, n), pooled_pi(Nb, Eb, n)
                pip = (Na.sum(0) + Nb.sum(0)) / np.maximum(n * (Ea.sum(0) + Eb.sum(0)), 1e-300)
                r = dict(pair=i, own1=p_own(Na, Ea, n), own2=p_own(Nb, Eb, n),
                         pool1=p_x(pip, eb1), pool2=p_x(pip, eb2),
                         oth1=p_x(pi2, eb1), oth2=p_x(pi1, eb2))
                if m == 1 and Na.shape[0] >= 2:          # time cross-fit: even windows' π on odd windows' energy
                    ev, od = slice(0, None, 2), slice(1, None, 2)

                    def tx(N, E):
                        pe, po = pooled_pi(N[ev], E[ev], n), pooled_pi(N[od], E[od], n)
                        return 0.5 * (p_x(pe, E[od].sum(0)) + p_x(po, E[ev].sum(0)))
                    r.update(time1=tx(Na, Ea), time2=tx(Nb, Eb))
                J = len(lam)
                lo = np.argsort(lam)[: max(1, int(low_frac * J))]          # lowest-eigenvalue quarter
                hi = np.argsort(lam)[::-1][: max(1, int(low_frac * J))]
                r.update(low1=float(eb1[lo].sum() / eb1.sum()), low2=float(eb2[lo].sum() / eb2.sum()),
                         pi_lo=float(np.median(pip[lo])), pi_hi=float(np.median(pip[hi])),
                         rho_pi_lam=float(spearmanr(pip, lam)[0]))
                rows.append(r)
            out[(k, n)] = rows
    return out


def fmt_ci(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def summarize(d):
    arms = {}
    for f in sorted(glob.glob(os.path.join(d, "replay_s*_*.npz"))):
        mm = re.search(r"replay_s(\d+)_(\w+)\.npz$", f)
        arms[(int(mm.group(1)), mm.group(2))] = load_arm(f)
    L = ["# DEFINITIONS: per direction j of a fixed basis at the start state, step energy e_t,j; over a window of n steps "
         "E_j = Σ_t e_t,j, N_j = ||net displacement along j||², π_j = ΣN_j/(n ΣE_j) pooled over aligned windows "
         "(≈1/n random walk, 1 straight line; llm_persist.py definition). P_own = ΣN/(nΣE) over all j (basis-free). "
         "Cross-fitted P_x(arm|π) = Σ_j π_j ē_j/Σ_j ē_j with ē the arm's total replay step energy and π from a reference: "
         "pool (both arms pooled), other (the other arm), time (n = 8: even windows' π on odd windows' energy, same arm). "
         "ratio = P_x(arm1|π)/P_x(arm2|π) per matrix; median over matrices, [95% bootstrap CI over matrices].",
         "# Bases: r side = eigvecs of C_B = BᵀP̂B (A) / C_A = AQ̂Aᵀ (B), all 112 matrices; d side = eigvecs of Nyström's "
         "Q̂ (A, d_in) / P̂ (B, d_out), layers 3 and 11 (14 matrices). low_q = share of ē in the lowest-eigenvalue quarter "
         "of the basis; pi_lo/pi_hi = median pooled π in the lowest/highest quarter; rho = Spearman(π_pool, eigenvalue).",
         "# Arms replayed from the SAME checkpoint state with the same B128 batches (train tail), run lr schedule and clip, "
         "low-rank refresh frozen: recipe = one-sided (identity r), rwhite = product (whitened r), diag = one-sided with "
         "the Nyström rank-k part off (K = 1). Run: mfro_lowrank_wsd50_onesided_k256_..._b128 task_1 (lr 0.20). "
         "Script scripts/diag/persistence_replay.py, summary scripts/diag/persistence_principle.py.",
         "",
         "PREDICTION (stated before the run): r side ratio(identity/whitened) > 1; d side ratio(Nyström/diag) > 1.",
         ""]
    verdict = {}
    for step in sorted({s for s, _ in arms}):
        for side, (a1, a2, keys) in COMPARE.items():
            if (step, a1) not in arms or (step, a2) not in arms:
                continue
            m1, m2 = arms[(step, a1)][1], arms[(step, a2)][1]
            T, win = m1["steps"], m1["win"]
            res = compare(arms[(step, a1)], arms[(step, a2)], keys, win, T)
            L.append(f"## step {step}, {side} side: {a1} (1) vs {a2} (2); {T} steps, base window {win}; "
                     f"mean replay loss {np.mean(arms[(step, a1)][0]['losses']):.4f} / {np.mean(arms[(step, a2)][0]['losses']):.4f}; "
                     f"lr {m1['lr_base']}x[{arms[(step, a1)][0]['lrs'][0] / m1['lr_base']:.3f}..{arms[(step, a1)][0]['lrs'][-1] / m1['lr_base']:.3f}]")
            L.append("   key  n  | n·P_own 1 / 2 | ratio own      | ratio pool             | ratio other            | "
                     "ratio time             | low_q 1 / 2  | pi_lo / pi_hi (×n) | rho(π,λ)")
            for (k, n), rows in res.items():
                g = lambda f: np.array([r[f] for r in rows])
                own = boot_median_ci(g("own1") / g("own2"))
                pool = boot_median_ci(g("pool1") / g("pool2"))
                oth = boot_median_ci(g("oth1") / g("oth2"))
                tim = boot_median_ci(g("time1") / g("time2")) if "time1" in rows[0] else None
                L.append(f"   {k}  {n:2d} | {n * np.median(g('own1')):.3f} / {n * np.median(g('own2')):.3f} | "
                         f"{own[0]:.3f}          | {fmt_ci(pool)} | {fmt_ci(oth)} | "
                         f"{fmt_ci(tim) if tim else '         --            '} | "
                         f"{np.median(g('low1')):.3f} / {np.median(g('low2')):.3f} | "
                         f"{n * np.median(g('pi_lo')):.2f} / {n * np.median(g('pi_hi')):.2f}       | {np.median(g('rho_pi_lam')):+.2f}")
                verdict[(step, side, k, n)] = dict(own=own, pool=pool, other=oth, time=tim)
            L.append("")
    return "\n".join(L), verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/persistence_principle")
    a = ap.parse_args()
    txt, _ = summarize(a.dir)
    open(os.path.join(a.dir, "summary.txt"), "w").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

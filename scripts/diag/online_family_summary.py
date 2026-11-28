"""Tables of results/online_family/<side>.json (scripts/diag/online_family.py) -> results/online_family/summary.txt.

    python scripts/diag/online_family_summary.py
"""
import json
import os

R = "results/online_family"
SIDES = ["3.up_proj.B", "3.q_proj.B", "3.gate_proj.B", "3.down_proj.A", "3.q_proj.A", "3.v_proj.B"]
F = lambda v: "   - " if v is None else f"{v:.3f}"


def main():
    L = []
    data = {s: json.load(open(f"{R}/{s}.json")) for s in SIDES if os.path.exists(f"{R}/{s}.json")}
    L += ["### J× on streams 4, 5 (undamped target); fits on streams 0-2. Online variants start at step 128 from the algorithm's member",
          "    (D = D0 exp(θ p1), U = exact top-256 of the sample average there) unless marked @64 (polon's state at step 64).",
          "    top = exact top-256 of the sample average at the algorithm's D re-extracted at the score step (the fallback), dense-solved scalars;",
          "    frozen = U of step 128 kept, online scalars; L = 1/L direction step at gain γ; S = per-column direction at gain γ / 64;",
          "    best = lowest over the whole gain ladder and both partners at that step (hindsight, [variant]); all = every block online.",
          "side          step | polon   alg    F1'    F1  |  top  frozen | buf: L     S   | lag1: L     S   | best online U [variant]          | all@64 buf  lag1  S/64 | all@128 |   F0"]
    for s, o in data.items():
        for row in o["rows"]:
            t, J = row["step"], row["J"]
            f1p = None
            pj = f"results/family_floor/p3/{s}_{t}.json"
            if os.path.exists(pj):
                f1p = json.load(open(pj))["rows"][0]["F1"]
            lad = {k: v for k, v in J.items() if (k.startswith("dirs") or k.startswith("Uonly")) and "|" not in k and v is not None}
            best = min(lad, key=lad.get) if lad and t > 128 else None
            rp = row.get("ref_pt", {})
            L.append(f"{s:13s} {t:4d} | {F(J['polon'])} {F(row['ref_json']['d1_nm'])} {F(f1p)} {F(rp.get('F1'))} | {F(J.get('top_algD'))} {F(J.get('scal_buf'))} | "
                     f"{F(J.get('dirs_buf_g1'))} {F(J.get('dirsS_buf_g0.016'))} | {F(J.get('dirs_lag1_g1'))} {F(J.get('dirsS_lag1_g0.016'))} | "
                     f"{F(lad[best]) if best else '   - '} [{best or '-':22s}] | {F(J.get('all_buf_64'))} {F(J.get('all_lag1_64'))} {F(J.get('allS_buf_64_g0.016'))} | {F(J.get('all_buf_128'))}   | {F(rp.get('F0'))}")
    L += ["", "### Gain ladder of the direction step (multiplier of γ), J× at 200 / 250 / 300; partner buf | lag1. S = per-column direction, L = 1/L direction, N = per-column Newton",
          "    Uonly: scalars frozen at their dense-solved start; dirs: scalars online"]
    for s, o in data.items():
        rows = {r["step"]: r["J"] for r in o["rows"]}
        L.append(f"{s}: frozen U {' / '.join(F(rows[t].get('scal_buf')) for t in (200, 250, 300))}; re-extracted top-256 {' / '.join(F(rows[t].get('top_algD')) for t in (200, 250, 300))}")
        for pre in ("dirsS", "UonlyS", "dirs"):
            for part in ("buf", "lag1"):
                ks = [k for k in rows[300] if k.startswith(f"{pre}_{part}_g") and "|" not in k and "newton" not in k]
                L.append(f"   {pre:6s} {part:4s} " + "  ".join(f"g{k.split('_g')[1]}: " + "/".join(F(rows[t].get(k)) for t in (200, 250, 300)) for k in ks))
        ks = [k for k in rows[300] if "newton" in k and "|" not in k]
        L.append("   Newton      " + "  ".join(f"{k}: " + "/".join(F(rows[t].get(k)) for t in (200, 250, 300)) for k in ks))
    L += ["", "### Subspace overlap ‖U1ᵀ U2‖² / k at step 250 (300 for the first two columns): online U with the exact top-256 of the dense sample average at the same D | with F0's subspace",
          "side          | frozen: top(300) | L buf: top(300) | S/64 buf: top(300) | at 250, with F0: top  frozen  L buf  S/64 buf  all@64 | polon vs exact top-256 at D0 (250)"]
    for s, o in data.items():
        r3 = {r["step"]: r for r in o["rows"]}
        a, b = r3[300]["ov"], r3[250]["ov"]
        L.append(f"{s:13s} | {F(a.get('scal_buf|top'))}            | {F(a.get('dirs_buf_g1|top'))}           | {F(a.get('dirsS_buf_g0.016|top'))}              | "
                 f"{F(b.get('top_algD|F0'))} {F(b.get('scal_buf|F0'))} {F(b.get('dirs_buf_g1|F0'))} {F(b.get('dirsS_buf_g0.016|F0'))} {F(b.get('all_buf_64|F0'))} | {F(b.get('polon|top_D0'))}")
    L += ["", "### Directions gradient at the algorithm's member of step 128, from later updates only (independent of the member). Out-of-span part, raw.",
          "    signal = ‖g‖² from inner products of independent estimates; var = variance of one estimate built from all pairs of n updates;",
          "    n* = updates whose all-pairs estimate has SNR 1, from var ≈ B / (n (n - 1) / 2) fitted at n = 43 and the signal of the halves (held-out norm² in brackets);",
          "    one update's Newton displacement and the gain that keeps its accumulated noise below 1% of a column over one memory (50 updates): γ_max = sqrt(.01 / (50 σ²))",
          "side          | signal (halves) | var: n=43   n=22    n=11   one pair | SNR(43)  cos(held-out) | pairs for SNR 1  n* | per-update Newton ‖·‖²/col: buf  lag1 | γ_max buf  lag1 (γ ≈ .02)"]
    for s, o in data.items():
        if "snr" not in o:
            continue
        sn = o["snr"]
        sig = sn["halves"]["raw"]["signal"]
        v = [sn[k]["raw"]["var"] for k in ("halves", "quarters", "eighths", "pairs")]
        npair = 43 * 42 / 2
        need = v[0] * npair / sig if sig > 0 else float("inf")
        nstar = (2 * need) ** 0.5 if sig > 0 else float("inf")
        r3 = {r["step"]: r for r in o["rows"]}[300]["info"]
        nb, nl = r3.get("dirs_buf_newton_g1", {}).get("newton_sq_mean"), r3.get("dirs_lag1_newton_g1", {}).get("newton_sq_mean")
        gm = lambda x: (0.01 / (50 * x)) ** 0.5 if x else float("nan")
        L.append(f"{s:13s} | {sig:10.3e}      | {v[0]:.2e} {v[1]:.2e} {v[2]:.2e} {v[3]:.2e} | {sig / v[0]:7.4f}  {sn['halves']['raw']['cos_mean_heldout']:+.3f}         | {need:10.0f} {nstar:8.0f} | "
                 f"{nb:.2e} {nl:.2e} | {gm(nb):.1e} {gm(nl):.1e}")
    L += ["", "### Lag dependence of the cross statistic Q^ = ‖Z_s Y Z_s+lᵀ‖² at the same member: mean ± s.e., relative to lag 1"]
    for s, o in data.items():
        if "lag" in o:
            q1 = o["lag"][0]["Q"]
            L.append(f"{s:13s} | " + "  ".join(f"l={x['lag']}(≈{x['mean_gap_steps']:.0f} steps): {x['Q'] / q1:.2f}±{x['Q_se'] / q1:.2f}" for x in o["lag"]))
    L += ["", "### In-memory limit (erm): from the exact top-256 at step 300 (algorithm's D), line-searched sweeps on the all-pairs objective of the last n fit updates.",
          "    J× with the sweep's own scalars after sweep 0 / 1 / 3 / 10 / 30 (overlap with the starting top-256 after the last sweep); S = per-column direction, L = 1/L direction"]
    for s, o in data.items():
        for n_e, e in o.get("erm", {}).items():
            for kind in ("scaled", "L"):
                if kind in e:
                    d_ = {x["sweep"]: x for x in e[kind]}
                    last = e[kind][-1]
                    L.append(f"{s:13s} n={int(n_e):3d} ({e['pairs']:5d} pairs) {kind:6s} | " + " / ".join(F(d_[k]["Jx_own"]) if k in d_ else "  -  " for k in (0, 1, 3, 10, 30))
                             + f" | last sweep {last['sweep']}: J× {F(last['Jx_own'])} (dense scalars {F(last['Jx_solved'])}), in-sample J^ {d_[0]['J_in']:.3f} -> {last['J_in']:.3f}, overlap {last['overlap_top']:.3f}")
    L += ["", "### Batch with held-out acceptance (drop must exceed its s.e.): share of the subspace moved from the member of step 128 using all later updates to 200 / 250 / 300"]
    for s, o in data.items():
        if "batch" in o:
            L.append(f"{s:13s} | " + " / ".join(f"{b['moved']:.4f} ({len(b['sweeps'])} sweeps)" for b in o["batch"]))
    L += ["", "### Guards hit by step 300 (counts over all updates): κ clamps / level clamps / diagonal clips, and seconds per update"]
    for s, o in data.items():
        inf = {r["step"]: r for r in o["rows"]}[300]["info"]
        L.append(f"{s:13s} | " + "  ".join(f"{k}: {inf[k].get('n_kclamp')}/{inf[k].get('n_wclamp')}/{inf[k].get('n_dclip')} {o['timing'].get(k, 0):.3f}s"
                                         for k in ("scal_buf", "dirs_buf_g1", "dirs_lag1_g1", "all_buf_64", "all_lag1_64") if k in inf and not inf[k].get("diverged")))
    open(f"{R}/summary.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

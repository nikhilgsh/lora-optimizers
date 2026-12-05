"""Paired polar-step (nl P) comparisons vs polon4 from the metric_score_full units; sample-identity check across units."""
import glob, os, torch, numpy as np
D = "/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full/"
units = ["s2000_cand", "s2000_l1", "s4500_cand", "s4500_l1", "r1_s2000_cand", "r1_s2000_l1", "r1_s4500_cand",
         "r1_s4500_l1", "r1m_s2000_cand", "r1m_s2000_l1", "r1m_s4500_cand", "r1m_s4500_l1"]
store = {}
for t in units:
    u = torch.load(D + t + ".pt", weights_only=False, map_location="cpu")
    nl = u.get("nl", {})
    store[t] = {R: {k: {"pi": np.array(v["pi"]), "N": np.array(v["N"]) * v["N_corr"], "Nraw": np.array(v["N"]),
                        "D": v["D_norm"], "sn": v["side_norm"]} for k, v in ks.items()} for R, ks in nl.items()}
    print(f"== {t}: step {u['meta']['step']} lr_eff {u['meta']['lr_eff']}  rules nl {[(R, list(k), len(next(iter(k.values()))['pi'])) for R, k in nl.items()]}")
    if "polon4" not in nl or "P" not in nl["polon4"]:
        continue
    ref = store[t]["polon4"]["P"]
    for R, ks in store[t].items():
        for k, d in ks.items():
            if R == "polon4" and k == "P":
                continue
            n = min(len(d["pi"]), len(ref["pi"]))
            dp, dn = d["pi"][:n] - ref["pi"][:n], d["N"][:n] - ref["N"][:n]
            sp, sn = dp.std(ddof=1) / np.sqrt(n), dn.std(ddof=1) / np.sqrt(n)
            # unpaired SE for contrast
            up = np.sqrt(d["pi"][:n].var(ddof=1) / n + ref["pi"][:n].var(ddof=1) / n)
            un = np.sqrt(d["N"][:n].var(ddof=1) / n + ref["N"][:n].var(ddof=1) / n)
            pm, nm = ref["pi"][:n].mean(), ref["N"][:n].mean()
            print(f"   {R:7s}{k:3s} n={n:2d} Δπ {dp.mean()/pm:+7.2%} ±{sp/pm:.2%} (unpaired ±{up/pm:.2%})  ΔN {dn.mean()/nm:+7.2%} ±{sn/nm:.2%} "
                  f"(unpaired ±{un/nm:.2%})  z_π {dp.mean()/sp:+6.1f} z_N {dn.mean()/sn:+6.1f}  sign-agree π {np.mean(dp>0):.2f} N {np.mean(dn<0):.2f}")
# sample identity across units at the same state: polon4 P per-sample π (raw, not centered) for the first 16
print("\n== sample identity (polon4 P π_b, first 16) across units at the same state")
for st in ("s2000_cand", "s2000_l1", "s4500_cand", "s4500_l1"):
    ts = [t for t in units if t.endswith(st) and "polon4" in store[t] and "P" in store[t]["polon4"]]
    base = store[ts[0]]["polon4"]["P"]["pi"][:16]
    for t in ts[1:]:
        o = store[t]["polon4"]["P"]["pi"][:16]
        print(f"   {st}: {ts[0]} vs {t}: max rel diff π_b {np.max(np.abs(o-base))/np.abs(base).mean():.2e}; corr {np.corrcoef(o, base)[0,1]:.4f}")

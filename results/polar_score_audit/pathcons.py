"""Path consistency: linR (scorer's linear form, per-sample noise step) vs polar (nl P) ratios to polon4, same unit."""
import sys, numpy as np, torch
D = "/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full/"
for unit in sys.argv[1:]:
    u = torch.load(D + unit + ".pt", weights_only=False, map_location="cpu")
    pr, cb = u["prog_raw"], u["cbar_all"]
    if unit == sys.argv[1]:
        k0 = next(iter(pr)); print("prog_raw key", k0, type(pr[k0])); s0 = next(iter(u["samples"].values())); print("sample keys", list(s0)[:3], list(next(iter(s0.values())).keys()))
    lin = {}
    for (R, kind), d in pr.items():
        if kind != "linR":
            continue
        c = cb[(R, kind)]
        pi = sum(c[k] * v for k, v in d.items())
        Ns = [u["samples"][b][(R, kind)]["N"] for b in u["samples"] if (R, kind) in u["samples"][b]]
        lin[R] = (pi, np.array(Ns))
    nl = u.get("nl", {})
    print(f"== {unit}")
    p0, N0 = lin["polon4"]
    q0 = nl["polon4"]["P"]
    for R in lin:
        if R == "polon4":
            continue
        pl, Nl = lin[R]
        line = f"   {R:6s} linR: π/π_polon4 {pl/p0:6.3f}  N/N_polon4 {np.mean(Nl/N0):6.3f} (n={len(Nl)})"
        if R in nl and "P" in nl[R]:
            q = nl[R]["P"]
            line += f"   polar: π ratio {np.mean(q['pi'])/np.mean(q0['pi']):6.3f}  N ratio {np.mean(q['N'])*q['N_corr']/(np.mean(q0['N'])*q0['N_corr']):6.3f}"
        print(line)

"""Inspect step-250 shard outputs: rule fallback counts, Jensen gap of per-sample c_b vs c̄, π components."""
import glob, sys, statistics, torch
sys.path.insert(0, "/mnt/home/nghosh/lora/.claude/worktrees/agent-a9ff541596e3e2169")  # review-only: read the branch under review without installing it
from lora_playground.metric_score import summarize
d = sys.argv[1]
sh = [torch.load(p, weights_only=False) for p in sorted(glob.glob(d + "/shard*.pt"))]
print("rule_info", sh[0]["meta"]["rule_info"])
# cbar identical across shards?
k0 = list(sh[0]["cbar_all"])[0]
for s in sh[1:]:
    a = sh[0]["cbar_all"][k0]; b = s["cbar_all"][k0]
    print("cbar shard diff max rel", max(abs(a[k] - b[k]) / abs(a[k]) for k in a))
    pa = sh[0]["prog_raw"][k0]; pb = s["prog_raw"][k0]
    print("prog_raw shard diff max rel", max(abs(pa[k] - pb[k]) / (abs(pa[k]) + 1e-30) for k in pa))
# Jensen gap: E[c_b^2] / cbar^2 per side, mean over sides (N uses per-sample c_b, P uses cbar)
S = {}
for s in sh:
    S.update(s["samples"])
for key in sh[0]["cbar_all"]:
    cb = sh[0]["cbar_all"][key]
    gaps = []
    for side in cb:
        cs = [S[b][key]["cs"][side] for b in S]
        m2 = sum(c * c for c in cs) / len(cs)
        gaps.append(m2 / cb[side] ** 2 - 1)
    print(key, "Jensen gap E[c^2]/cbar^2-1: median %.2e max %.2e" % (statistics.median(gaps), max(gaps)))
    pr = sh[0]["prog_raw"][key]
    neg = [k for k in pr if pr[k] < 0]
    tot = sum(cb[k] * pr[k] for k in pr)
    print("   pi %.4e, sides with negative split-half progress %d/%d, their sum %.3e" % (tot, len(neg), len(pr), sum(cb[k] * pr[k] for k in neg)))
rows = summarize(sh)
for k, r in rows.items():
    print(k, {f: r.get(f) for f in ("N_ratio", "chi", "pi_ratio", "pi_cs_ratio", "F_ratio", "qa_ratio")})

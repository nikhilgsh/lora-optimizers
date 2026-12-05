import sys, torch, numpy as np
D="/mnt/home/nghosh/lora/.claude/worktrees/agent-aa1141f5a2cd097b3/results/metric_score_full/"
u=torch.load(D+sys.argv[1]+".pt",weights_only=False,map_location="cpu")
print(list(u.keys()))
print("meta keys", list(u["meta"].keys()))
print("nl", {R:list(k) for R,k in u.get("nl",{}).items()})
R=list(u["nl"])[0]; k=list(u["nl"][R])[0]; rec=u["nl"][R][k]
print({kk:(type(v).__name__, len(v) if hasattr(v,'__len__') else v) for kk,v in rec.items()})
ss=u["side_stats"]; print("side_stats keys sample", list(ss)[:5]); raw=ss.get("raw",{}); key=list(raw)[0]; print(key, list(raw[key].keys()))
print("samples", type(u.get("samples")), len(u.get("samples",{})))

"""e4d probe variance: per run (steps >= 1000), bootstrap CI of t* = -a/(2b) from loss_delta probes (a = first_order_mean, b = second_order_mean, 32 fixed eval examples),
and the precise alternative P = b - slope, where slope = linear fit of eval_loss over steps 1000..2000 (a + b = per-step held-out loss change exactly).
Usage: python scripts/analysis/e4d_probe_variance.py"""
import glob, json, statistics, numpy as np
rng=np.random.default_rng(0)
def load(g):
    out={}
    for f in sorted(glob.glob(f"logs/{g}/run_info/logs/log_*.out")):
        lr=None; P=[]
        for l in open(f):
            if not l.startswith("{"): continue
            d=json.loads(l)
            if d.get("event")=="config": lr=d.get("_cli_args",d).get("lr")
            if d.get("event")=="loss_delta" and d["step"]>=1000:
                P.append((d["step"],d["first_order_mean"],d["second_order_mean"],d["first_order_rms"],d["n_examples"],d["floor_rms"]))
        out[lr]=np.array(P)
    return out
for g,best in [("e4d_qwen05_pretrained_r16",0.006),("e4d_qwen05_pretrained_r256",0.003)]:
    D=load(g)
    print(g)
    for lr,P in sorted(D.items()):
        a,b=P[:,1],P[:,2]
        t=-a.mean()/(2*b.mean())
        bs=[]
        for _ in range(4000):
            i=rng.integers(0,len(a),len(a)); bs.append(-a[i].mean()/(2*b[i].mean()))
        lo,hi=np.percentile(bs,[16,84])
        print(f"  lr={lr:<7g} K={len(a)} n_ex={int(P[0,4])} a={a.mean():.2e}±{a.std(ddof=1)/np.sqrt(len(a)):.1e} b={b.mean():.2e}±{b.std(ddof=1)/np.sqrt(len(a)):.1e} t*={t:.2f} [{lo:.2f},{hi:.2f}] cv_a={a.std()/abs(a.mean()):.1f} cv_b={b.std()/abs(b.mean()):.1f} ex_rms_a/sqrt(n)/|a|={np.mean(P[:,3])/np.sqrt(P[0,4])/abs(a.mean()):.2f}")

for g,best in [("e4d_qwen05_pretrained_r16",0.006),("e4d_qwen05_pretrained_r256",0.003)]:
    print(g)
    for f in sorted(glob.glob(f"logs/{g}/run_info/logs/log_*.out")):
        lr=None; ev={}; A=[]; B=[]; DL=[]; S=[]
        for l in open(f):
            if not l.startswith("{"): continue
            d=json.loads(l); e=d.get("event")
            if e=="config": lr=d.get("_cli_args",d).get("lr")
            elif e=="eval": ev[d["step"]]=d["eval_loss"]
            elif e=="loss_delta" and d["step"]>=1000: A.append(d["first_order_mean"]); B.append(d["second_order_mean"]); DL.append(d["delta_mean"])
            elif e=="merged_step" and d["step"]>=1000 and d.get("merged_tangent_over_lr"): S.append(d["lr"]*statistics.median(d["merged_tangent_over_lr"]))
        st=sorted(s for s in ev if s>=1000); y=[ev[s] for s in st]
        slope=np.polyfit(st,y,1)[0]
        b=np.mean(B); P_probe=-np.mean(A); P_slope=b-slope
        print(f"  lr={lr:<7g} evals {st[0]}..{st[-1]} slope={slope:.2e}/step  probe dl={np.mean(DL):.2e}±{np.std(DL,ddof=1)/np.sqrt(len(DL)):.1e}  b={b:.2e}  P_probe={P_probe:.2e} P_slope={P_slope:.2e}  t*_slope={P_slope/(2*b):.3f}  vertex S={P_slope/(2*b)*np.mean(S):.4g}{'  <-best' if lr==best else ''}")

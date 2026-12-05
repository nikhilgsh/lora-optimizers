"""Curvature-weighted lag correlation of consecutive steps from the saved 40-step windows.
K[s,t] = M[s+1,t] - M[s,t] ~ Delta_s^T H Delta_t (M[s,t] = <g(w_s), Delta_t>, results/decay_split/split.py:48).
r_k = mean_t K[t,t+k] / mean_t K[t,t]. A period-2 flip on sharp directions -> r_1 strongly negative.
Reference: for a stationary EMA-Nesterov (beta=0.9) step of white noise, the plain lag-k correlation of the steps."""
import glob, torch
def corr_white(b=0.9, T=200000, k=4):
    g=torch.randn(T,dtype=torch.float64); m=0; u=torch.empty(T,dtype=torch.float64)
    for t in range(T): m=b*m+(1-b)*g[t]; u[t]=b*m+(1-b)*g[t]
    u=u[1000:]; return [((u[:-j]*u[j:]).mean()/(u*u).mean()).item() for j in range(1,k+1)]
print("white-noise EMA-Nesterov step lag corr r1..r4:", [round(x,3) for x in corr_white()])
for f in sorted(glob.glob("results/decay_split/lin_cand*_lr0.12_[0-9][0-9][0-9][0-9].pt")):
    d=torch.load(f,weights_only=False); M=torch.stack([torch.as_tensor(x,dtype=torch.float64) for x in d["gD"][:41]])
    K=M[1:41]-M[0:40]; dia=K.diagonal().mean()
    rs=[(K.diagonal(k).mean()+K.diagonal(-k).mean())/2/dia for k in range(1,5)]
    print(f.split("/")[-1], "r1..r4 =", [round(r.item(),3) for r in rs], " diag mean", f"{dia:.3e}")

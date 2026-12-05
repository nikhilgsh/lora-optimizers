"""Normalized EMA-Nesterov step on a noisy quadratic: one sharp direction + bulk.
u = beta*m + (1-beta)*g (m EMA of g), step = -lr * u/||u||. Linear edge for eps*lam: z_c = 2(1+b)/((1-b)(1+2b)).
z0 = lam1 * lr/||u||_0, with ||u||_0 the no-oscillation norm (noise only).
Measures: does x1 diverge, its rms, and f = rms share of u's norm carried by the sharp coordinate."""
import torch
torch.manual_seed(0)
b=0.9; zc=2*(1+b)/((1-b)*(1+2*b))
d=2000; R=64; T=4000
sig=1.0
# u-noise norm for pure noise: EMA-Nesterov of white noise, per coord variance
# compute empirically
g=torch.randn(R,d); m=torch.zeros(R,d)
for _ in range(200):
    g=torch.randn(R,d)*sig; m=b*m+(1-b)*g
u=b*m+(1-b)*g; n0=u.norm(dim=1).mean().item()
lr=1.0
print(f"z_c={zc:.2f}  ||u||_0={n0:.3f}")
print("z0/zc   diverged  rms_x1   f_rms(sharp share of ||u||)  f_pred=sqrt(1-(zc/z0)^2)")
for ratio in [0.5,0.9,1.1,1.25,1.5,2.0,4.0]:
    lam=ratio*zc*n0/lr
    x=torch.zeros(R); m=torch.zeros(R,d); xs=[]; fs=[]
    for t in range(T):
        gn=torch.randn(R,d)*sig
        gn[:,0]+=lam*x
        m=b*m+(1-b)*gn
        u=b*m+(1-b)*gn
        nu=u.norm(dim=1)
        x=x-lr*u[:,0]/nu
        if t>T//2: xs.append(x.abs()); fs.append((u[:,0]/nu)**2)
    xs=torch.stack(xs); fs=torch.stack(fs)
    div=bool((~torch.isfinite(xs)).any() or xs.max()>1e6)
    fp=max(0,1-(1/ratio)**2)**0.5
    print(f"{ratio:5.2f}   {div!s:8} {xs.pow(2).mean().sqrt().item():8.3f}   {fs.mean().sqrt().item():.3f}                       {fp:.3f}")

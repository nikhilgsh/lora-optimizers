"""Matrix toy: polar (msign) EMA-Nesterov step, loss lam/2 * X_00^2 plus pure-noise bulk.
z0 = lam*lr*g0, g0 = noise-averaged d msign(u)_00 / d u_00 (what a noise-statistics mean map sees).
Question: above z_c in z0, does X_00 diverge or does msign saturation stop it, and what gain does the step actually
apply at the stationary state (g_eff = E[-dX/lr] / E[u_00]-weighted)?"""
import torch
torch.manual_seed(0); torch.set_default_dtype(torch.float64)
b=0.9; zc=2*(1+b)/((1-b)*(1+2*b))
n=48; R=32; T=3000
def msign(u):
    U,S,Vh=torch.linalg.svd(u); return U@Vh
# g0 by finite differences on stationary noise momentum
m=torch.zeros(R,n,n)
for _ in range(200):
    g=torch.randn(R,n,n); m=b*m+(1-b)*g
u=b*m+(1-b)*g; h=1e-5; E=torch.zeros(n,n); E[0,0]=1
g0=((msign(u+h*E)-msign(u-h*E))[:,0,0]/(2*h)).mean().item()
lr=1.0
print(f"z_c={zc:.2f} g0={g0:.4f} (noise rms of u_00={u[:,0,0].std():.3f})")
print("z0/zc  diverged  rms X00   z_eff/zc (=lam*lr*E[gain at state])  top singular value share")
for ratio in [0.5,0.9,1.1,1.25,1.5,2,4,8]:
    lam=ratio*zc/(lr*g0)
    X=torch.zeros(R); m=torch.zeros(R,n,n); xs=[]; gs=[]
    for t in range(T):
        g=torch.randn(R,n,n); g[:,0,0]+=lam*X
        m=b*m+(1-b)*g; u=b*m+(1-b)*g
        F=msign(u); X=X-lr*F[:,0,0]
        if t>T//2 and t%10==0:
            ge=((msign(u+h*E)-msign(u-h*E))[:,0,0]/(2*h)).mean()
            xs.append(X.abs()); gs.append(ge)
    xs=torch.stack(xs); ge=torch.stack(gs).mean().item()
    div=bool(xs.max()>1e6)
    print(f"{ratio:5.2f}  {div!s:8} {xs.pow(2).mean().sqrt().item():8.3f}   {lam*lr*ge/zc:6.3f}")

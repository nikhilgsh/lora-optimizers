"""Bending-valley toy for the level question.
L(x, y) = sum_j 1/2 lam_j (x_j - kap_j y)^2 + 1/2 mu (y - Y)^2  (a river y, sharp walls x_j whose minimum moves with y)
Gradient noise: N(0, c * diag H) per step (C = cH on the diagonal). EMA-Nesterov (beta 0.9), linear preconditioner
P = diag(p_y, p_x ...) with contrast r = p_x / p_y, step norm fixed per step (merged-Frobenius-like): step = -eps_t *
P u / ||P u|| * sqrt(d); eps_t = eps0 * (1 - t/T). Two arms differ only in r. Reports the loss gap
g(t) = L_hi_r(t) - L_lo_r(t) (arm with more gain on the walls minus the other), its fit a + b*eta over t > T/2,
and the decomposition of each arm's final loss into wall-lag, wall-noise and river terms."""
import torch, json, sys
torch.manual_seed(0); dt=torch.float64
d=64; R=256; T=9000; beta=0.9
lam=torch.logspace(0,2,d,dtype=dt)              # wall curvatures 1..100
kap=torch.randn(d,dtype=dt)*0.5                 # coupling of each wall's minimum to the river
mu=float(sys.argv[3]) if len(sys.argv)>3 else 0.02; Y=float(sys.argv[4]) if len(sys.argv)>4 else 30.0; c=float(sys.argv[1]) if len(sys.argv)>1 else 1e-2; eps0=float(sys.argv[2]) if len(sys.argv)>2 else 0.02
def run(r):
    p=torch.cat([torch.ones(1,dtype=dt), r*torch.ones(d,dtype=dt)])
    y=torch.zeros(R,dtype=dt); x=torch.zeros(R,d,dtype=dt); m=torch.zeros(R,d+1,dtype=dt)
    hd=torch.cat([(mu+(lam*kap**2).sum()).reshape(1), lam])
    Ls=[]; parts=None
    for t in range(T):
        e=x-kap*y[:,None]
        gx=lam*e; gy=mu*(y-Y)-(gx*kap).sum(1)
        g=torch.cat([gy[:,None],gx],1)+torch.randn(R,d+1,dtype=dt)*(c*hd).sqrt()
        m=beta*m+(1-beta)*g; u=beta*m+(1-beta)*g
        s=p*u; s=s/s.norm(dim=1,keepdim=True)*(d+1)**0.5
        eps=eps0*(1-t/T)
        y=y-eps*s[:,0]; x=x-eps*s[:,1:]
        if t%100==99:
            e=x-kap*y[:,None]
            Lw=(0.5*lam*e**2).sum(1); Lr=0.5*mu*(y-Y)**2
            Ls.append((t+1,(Lw+Lr).mean().item()))
            parts=dict(wall=Lw.mean().item(), wall_meanlag=(0.5*lam*e.mean(0)**2).sum().item(), river=Lr.mean().item())
    return Ls, parts
out={}
for r in (0.3,0.6):
    out[r]=run(r)
tt=torch.tensor([a for a,_ in out[0.3][0]],dtype=dt); g=torch.tensor([b for _,b in out[0.6][0]],dtype=dt)-torch.tensor([b for _,b in out[0.3][0]],dtype=dt)
eta=1-tt/T; sel=tt>T/2
A=torch.stack([torch.ones_like(eta[sel]),eta[sel]],1); a,b=torch.linalg.lstsq(A,g[sel,None]).solution.flatten().tolist()
print(f"c={c} eps0={eps0}  arms: r=0.3 (high contrast, 'cand'), r=0.6 (more gain on walls, 'l1')")
for k in (5,20,45,60,75,89):
    print(f"  t={int(tt[k])}: L_cand={out[0.3][0][k][1]:.5f} L_l1={out[0.6][0][k][1]:.5f} gap(l1-cand)={g[k].item():+.2e}")
print(f"  fit over t>T/2: a={a:+.3e}  b={b:+.3e}   (measured run: a=-0.98e-3, b=+5.66e-3)")
for r in (0.3,0.6): print(f"  final parts r={r}:", {k:f'{v:.3e}' for k,v in out[r][1].items()})

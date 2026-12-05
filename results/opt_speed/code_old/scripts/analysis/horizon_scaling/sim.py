import numpy as np
from scipy.optimize import least_squares
rng=np.random.default_rng(2); SIG=0.0017
# truth anchored to observed lin0 at T=6000,9000 for a given Linf
def truth(Linf):
    e6,e9=0.3615-Linf,0.3477-Linf; q=np.log(e6/e9)/np.log(1.5); A=e9*(9)**q; return A,q
def fitq(T,v):
    r=lambda p: (v-(p[0]+np.exp(p[1])*(T/1000)**(-p[2])))/SIG
    best=None
    for L0 in (0.1,0.25,0.3,0.33):
        L0=min(L0,v.min()-2e-3); s=least_squares(r,[L0,np.log(0.1),0.5],bounds=([0,-20,0],[v.min()-1e-4,5,6]))
        if best is None or s.cost<best.cost: best=s
    return best.x
for Linf in (0.25,0.30,0.32):
    A,q=truth(Linf)
    for name,T in [('existing 6k/7.5k/9k',[6000,7500,9000]),('+1k,2k,3k,4.5k',[1000,2000,3000,4500,6000,7500,9000]),('+2k,3k,4.5k + 18k',[2000,3000,4500,6000,7500,9000,18000])]:
        T=np.array(T,float); qs=[];Ls=[]
        for b in range(300):
            v=Linf+A*(T/1000)**(-q)+rng.normal(0,SIG,len(T)); x=fitq(T,v); qs.append(x[2]); Ls.append(x[0])
        print(f'true Linf={Linf} q={q:.2f} | {name:22s} q 95%=[{np.percentile(qs,2.5):.2f},{np.percentile(qs,97.5):.2f}] Linf 95%=[{np.percentile(Ls,2.5):.3f},{np.percentile(Ls,97.5):.3f}]')

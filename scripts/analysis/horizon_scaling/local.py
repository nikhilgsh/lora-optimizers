import sys; sys.path.insert(0,'/tmp/claude-2635/-mnt-home-nghosh-lora/8d09fb9c-f2c2-4ced-817d-dfa2c250de87/scratchpad')  # scratch helper
import fitlib
from fitlib import *
rng=np.random.default_rng(1)
fitlib.TMIN=6000
def qloc(LL,f,Linf):
    T=np.array(sorted(LL[f]),float); v=np.array([LL[f][t] for t in T]); return -np.polyfit(np.log(T),np.log(v-Linf),1)[0]
print('local q over T in [6000,9000]; median [2.5,97.5] from parametric bootstrap (decay finals +-0.0017 per run; constant runs +-0.0017 per-run offset + 0.0005 per point)')
for Linf in [0.0,0.20,0.25,0.30,0.32,0.33]:
    Q={f:[] for f in ['constant','lin0','cosine']}; D1=[];D2=[]
    for b in range(2000):
        dv={k:v+rng.normal(0,SIG) for k,v in dec.items()}
        cv={lr:{s:v+off+rng.normal(0,0.0005) for s,v in dd.items()} for lr,dd in cs.items() for off in [rng.normal(0,SIG)]}
        LL=build(dv,cv); q={f:qloc(LL,f,Linf) for f in Q}
        for f in Q: Q[f].append(q[f])
        D1.append(q['lin0']-q['constant']); D2.append(q['lin0']-q['cosine'])
    pr=lambda x:'%.2f[%.2f,%.2f]'%(np.median(x),*np.percentile(x,[2.5,97.5]))
    print(' Linf=%.2f'%Linf,' '.join(f'{f}={pr(v)}' for f,v in Q.items()),' lin0-const=%s P>0=%.2f'%(pr(D1),np.mean(np.array(D1)>0)),' lin0-cos=%s'%pr(D2))
# simulate: add lin0/cos horizons 1500,3000 -> q interval at fixed Linf (decays alone, with Linf free)

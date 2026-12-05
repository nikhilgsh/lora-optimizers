import json, numpy as np, collections
from scipy.optimize import least_squares
rng=np.random.default_rng(0)
SP='/tmp/claude-2635/-mnt-home-nghosh-lora/8d09fb9c-f2c2-4ced-817d-dfa2c250de87/scratchpad/'
d=json.load(open('/mnt/home/nghosh/lora/results/s_loss_model/dataset.json'))
SIG=0.0017; TMIN=1000
# raw data
dec=collections.defaultdict(list)
for r in d:
    if r['rank']==256 and r['family'] in ('lin0','cosine','wsd50') and r['complete']:
        dec[(r['family'],r['horizon'],r['lr'])].append(r['final_loss'])
dec={k:np.mean(v) for k,v in dec.items()}
cs=collections.defaultdict(lambda: collections.defaultdict(list))
for r in d:
    if r['rank']==256 and r['family']=='constant' and r['horizon']==9000:
        for s,l in zip(r['eval_steps'],r['eval_loss']): cs[r['lr']][s].append(l)
cs={lr:{s:np.mean(v) for s,v in dd.items()} for lr,dd in cs.items()}
def build(decv, csv):
    L={}
    for (f,T,lr),v in decv.items():
        if f not in L: L[f]={}
        L[f][T]=min(L[f].get(T,9),v)
    Ts=sorted({s for lr in csv for s in csv[lr] if s>=TMIN})
    L['constant']={T:min(csv[lr][T] for lr in csv if T in csv[lr]) for T in Ts}
    return L
FAMS=['constant','lin0','cosine','wsd50']
def fit(L, shared_dec_q=False, wc=None):
    Nc=len(L['constant']); wc = wc if wc is not None else np.sqrt(3/Nc)
    fq=['constant','lin0','cosine'] if not shared_dec_q else ['constant','dec']
    def unpack(p):
        Linf=p[0]; out={}; i=1
        for f in FAMS:
            key = f if (f=='constant' or not shared_dec_q) else 'dec'
            if f=='wsd50' and not shared_dec_q: continue
            out[f]=[np.exp(p[i]),None]; i+=1
        qs={}
        for k in fq: qs[k]=p[i]; i+=1
        for f in out: out[f][1]= qs[f if (f=='constant' or not shared_dec_q) else 'dec']
        return Linf,out
    def res(p):
        Linf,out=unpack(p); r=[]
        for f,(A,q) in out.items():
            for T,v in L[f].items():
                w = wc if f=='constant' else 1.0
                r.append(w*(v-(Linf+A*(T/1000)**(-q)))/SIG)
        return np.array(r)
    nA = 3 if not shared_dec_q else 4
    p0=[0.30]+[np.log(0.1)]*nA+[0.5]*len(fq)
    lo=[0.0]+[-20]*nA+[0.0]*len(fq); hi=[min(min(L[f].values()) for f in L if f in FAMS)-1e-4]+[5]*nA+[6]*len(fq)
    best=None
    for L0 in [0.15,0.25,0.30,0.32,0.335]:
        p0[0]=min(L0,hi[0]-1e-3)
        s=least_squares(res,p0,bounds=(lo,hi))
        if best is None or s.cost<best.cost: best=s
    Linf,out=unpack(best.x)
    return Linf,out,2*best.cost
L=build(dec,cs)
for shared in (False,True):
    Linf,out,chi2=fit(L,shared)
    print('shared_dec_q' if shared else 'free q', 'Linf=%.4f chi2=%.2f'%(Linf,chi2), {f:('A=%.4f'%a,'q=%.3f'%q) for f,(a,q) in out.items()})
# profile over Linf: per-family q by log-log regression at fixed Linf
print('profile q(Linf):')
for Linf in [0.20,0.25,0.28,0.30,0.31,0.32,0.33,0.335,0.34]:
    row=[]
    for f in ['constant','lin0','cosine']:
        T=np.array(sorted(L[f])); v=np.array([L[f][t] for t in T])
        if f=='cosine': T=T  # include 8000 single-lr point
        q=-np.polyfit(np.log(T),np.log(v-Linf),1)[0]; row.append('%s q=%.2f'%(f,q))
    print(' Linf=%.3f'%Linf,row)
# parametric bootstrap
def boot(B=1000, shared=False):
    Ls=[];Q=collections.defaultdict(list)
    for b in range(B):
        dv={k:v+rng.normal(0,SIG) for k,v in dec.items()}
        cv={lr:{s:v+off+rng.normal(0,0.0005) for s,v in dd.items()} for lr,dd in cs.items() for off in [rng.normal(0,SIG)]}
        Linf,out,_=fit(build(dv,cv),shared)
        Ls.append(Linf)
        for f,(a,q) in out.items(): Q[f].append(q)
        Q['diff_lin0_const'].append(out['lin0'][1]-out['constant'][1])
        if not shared: Q['diff_lin0_cos'].append(out['lin0'][1]-out['cosine'][1])
    pr=lambda x: '%.3f [%.3f, %.3f]'%(np.median(x),*np.percentile(x,[2.5,97.5]))
    print('BOOT shared=%s Linf'%shared, pr(Ls)); 
    for k,v in Q.items(): print('   ',k,pr(v), 'P(>0)=%.2f'%np.mean(np.array(v)>0))
boot(400,False); boot(400,True)
# weight sensitivity
for wc in (1.0, np.sqrt(1/len(L['constant']))):
    Linf,out,chi2=fit(L,False,wc); print('wc=%.2f Linf=%.4f'%(wc,Linf),{f:round(q,3) for f,(a,q) in out.items()})
TM=TMIN
json.dump({'L':{f:{str(T):v for T,v in dd.items()} for f,dd in L.items()}},open(SP+'L.json','w'))

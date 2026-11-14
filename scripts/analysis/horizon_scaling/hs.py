import json, numpy as np, collections, sys
from scipy.optimize import least_squares
d=json.load(open('/mnt/home/nghosh/lora/results/s_loss_model/dataset.json'))
RANK=int(sys.argv[1]) if len(sys.argv)>1 else 256
SIG=0.0017
# ---- decays: final loss per (family,T,lr), mean over duplicates
dec=collections.defaultdict(list)
for r in d:
    if r['rank']==RANK and r['family'] in ('lin0','cosine','wsd50','warmup_linear') and r['complete']:
        dec[(r['family'],r['horizon'],r['lr'])].append(r['final_loss'])
dec={k:np.mean(v) for k,v in dec.items()}
Ld={}  # family -> {T: (best, lr, edge, lrs, interp)}
for fam in ('lin0','cosine','wsd50','warmup_linear'):
    Ts=sorted({k[1] for k in dec if k[0]==fam})
    for T in Ts:
        pts=sorted((lr,v) for (f,t,lr),v in dec.items() if f==fam and t==T)
        lrs=[p[0] for p in pts]; vs=[p[1] for p in pts]
        i=int(np.argmin(vs)); edge = i in (0,len(vs)-1)
        interp=None
        if not edge:
            x=np.log([lrs[i-1],lrs[i],lrs[i+1]]); c=np.polyfit(x,vs[i-1:i+2],2)
            interp=c[2]-c[1]**2/(4*c[0])
        Ld.setdefault(fam,{})[T]=(vs[i],lrs[i],edge,list(zip(lrs,np.round(vs,4))),interp)
# ---- constant envelope: mean over duplicate runs per (lr, step)
cs=collections.defaultdict(lambda: collections.defaultdict(list))
for r in d:
    if r['rank']==RANK and r['family']=='constant' and r['horizon']==9000:
        for s,l in zip(r['eval_steps'],r['eval_loss']): cs[r['lr']][s].append(l)
lrsC=sorted(cs)
env={}
for T in sorted({s for lr in cs for s in cs[lr]}):
    c=[(np.mean(cs[lr][T]),lr) for lr in lrsC if T in cs[lr]]
    v,lr=min(c); avail=[l for _,l in c]
    env[T]=(v,lr, lr in (avail[0],avail[-1]))
print(f'== rank {RANK}')
for fam,dd in Ld.items():
    for T,(v,lr,e,g,ip) in dd.items(): print(f'{fam:14s} T={T} best={v:.4f} lr={lr} edge={e} interp={ip if ip is None else round(ip,4)} grid={g}')
print('const env:', {T:(round(v,4),lr,'EDGE' if e else '') for T,(v,lr,e) in env.items() if T%500==0})
json.dump({'Ld':{f:{str(T):v[:3]+(v[4],) for T,v in dd.items()} for f,dd in Ld.items()},'env':{str(T):v for T,v in env.items()}},open(f'/tmp/claude-2635/-mnt-home-nghosh-lora/8d09fb9c-f2c2-4ced-817d-dfa2c250de87/scratchpad/Lstar_r{RANK}.json','w'),default=float)

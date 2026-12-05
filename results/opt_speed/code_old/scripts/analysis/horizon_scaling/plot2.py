import sys; sys.path.insert(0,'/tmp/claude-2635/-mnt-home-nghosh-lora/8d09fb9c-f2c2-4ced-817d-dfa2c250de87/scratchpad')  # scratch helper
import fitlib
from fitlib import *
from prof import famfit
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
rng=np.random.default_rng(3)
fitlib.TMIN=1000; L=build(dec,cs)
col={'constant':'#444444','lin0':'#1f77b4','cosine':'#d62728','wsd50':'#2ca02c'}
lab={'constant':'constant (envelope over lr)','lin0':'linear decay (WSD c=1)','cosine':'cosine','wsd50':'WSD c=0.5 (T=9000 only)'}
fig,axs=plt.subplots(1,2,figsize=(12,4.3))
ax=axs[0]; LF=0.30
for f in FAMS:
    T=np.array(sorted(L[f]),float); v=np.array([L[f][t] for t in T])
    ax.plot(T,v-LF,'o',ms=3.5 if f=='constant' else 6,color=col[f])
    if f!='wsd50':
        c,A,q=famfit(T,v,LF); Tg=np.geomspace(T.min(),T.max(),50)
        ax.plot(Tg,LF+A*(Tg/1000)**(-q)-LF,'-',color=col[f],lw=1.2,label=f'{lab[f]}: q={q:.2f}')
    else: ax.plot([],[],'o',color=col[f],label=lab[f])
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('horizon T (steps)'); ax.set_ylabel(r'$L^*(T)-L_\infty$')
ax.set_title(r'(a) excess loss at an assumed $L_\infty=0.30$ (not identified by data)',fontsize=9.5)
ax.legend(loc='upper center',bbox_to_anchor=(0.5,-0.16),fontsize=8,frameon=False,ncol=2)
ax=axs[1]; Lg=np.array([0,0.1,0.15,0.2,0.25,0.28,0.30,0.31,0.32,0.33,0.335])
fitlib.TMIN=6000
for f in ['constant','lin0','cosine']:
    qs=np.zeros((300,len(Lg)))
    for b in range(300):
        dv={k:v+rng.normal(0,SIG) for k,v in dec.items()}
        cv={lr:{s:v+off+rng.normal(0,0.0005) for s,v in dd.items()} for lr,dd in cs.items() for off in [rng.normal(0,SIG)]}
        LL=build(dv,cv); T=np.array(sorted(LL[f]),float); v=np.array([LL[f][t] for t in T])
        qs[b]=[-np.polyfit(np.log(T),np.log(v-x),1)[0] for x in Lg]
    lo,md,hi=np.percentile(qs,[2.5,50,97.5],axis=0)
    ax.plot(Lg,md,'-',color=col[f],label=lab[f]); ax.fill_between(Lg,lo,hi,color=col[f],alpha=0.18,lw=0)
ax.set_yscale('log'); ax.set_xlabel(r'assumed $L_\infty$'); ax.set_ylabel('fitted q over T in [6000, 9000]')
ax.set_title('(b) q depends on the unidentified floor (95% bootstrap bands)',fontsize=9.5)
ax.legend(loc='upper left',fontsize=8,frameon=False)
fig.suptitle('PoLoRA, Llama-3.2-1B / OpenMathInstruct-2, r=256: best-over-lr loss vs horizon',fontsize=10)
fig.tight_layout(); fig.savefig('/mnt/home/nghosh/lora/previews/horizon_scaling.png',dpi=130,bbox_inches='tight')
